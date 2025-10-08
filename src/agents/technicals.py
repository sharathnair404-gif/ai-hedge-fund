import json
import pandas as pd
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta

from langchain_core.messages import HumanMessage
from src.graph.state import AgentState, show_agent_reasoning
from src.utils.api_key import get_api_key_from_state
from src.tools.api import get_prices, prices_to_df
from src.utils.progress import progress

# =============================================
# Helper & Utility Functions
# =============================================

def _safe_division(numerator, denominator, default=0.0):
    """Safely divide, returning a default value on error (e.g., division by zero)."""
    if numerator is None or denominator is None:
        return default
    try:
        result = numerator / denominator
        if isinstance(result, pd.Series):
            return result.replace([np.inf, -np.inf], default).fillna(default)
        if np.isinf(result) or np.isnan(result):
            return default
        return result
    except (ValueError, TypeError, ZeroDivisionError):
        return default

def _percentile_rank(values: pd.Series, score: float) -> float:
    """Return percentile ranking (0-100) matching scipy.stats.percentileofscore(kind='rank')."""
    if values is None:
        return 50.0
    arr = pd.Series(values).dropna().to_numpy()
    if arr.size == 0 or score is None or pd.isna(score):
        return 50.0
    count = arr.size
    less = np.sum(arr < score)
    equal = np.sum(arr == score)
    percentile = (less + 0.5 * equal) / count * 100
    return float(percentile)

def _normalize_to_score(series: pd.Series, lookback: int = 252) -> float:
    """
    Normalizes the latest value of a series to a score from -1.0 to 1.0
    based on its percentile rank over a lookback period.
    """
    if series is None or len(series.dropna()) < 20:
        return 0.0

    history = series.tail(lookback).dropna()
    if history.empty:
        return 0.0
    latest_value = history.iloc[-1]
    
    percentile = _percentile_rank(history, latest_value)
    
    score = (percentile - 50) / 50.0
    return score

# =============================================
# Technical Indicator Calculations
# =============================================

def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a comprehensive set of technical indicators to the prices DataFrame."""
    # Adjusted EMAs for a shorter horizon
    df['ema_10'] = df['close'].ewm(span=10, adjust=False).mean()
    df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()

    # MACD
    df['macd_line'] = df['close'].ewm(span=12, adjust=False).mean() - df['close'].ewm(span=26, adjust=False).mean()
    df['macd_signal'] = df['macd_line'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd_line'] - df['macd_signal']

    # Corrected RSI with zero-loss edge case handling
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df['rsi'] = 100 - (100 / (1 + rs))
    df.loc[avg_loss == 0, 'rsi'] = 100
    df.loc[(avg_gain == 0) & (avg_loss == 0), 'rsi'] = 50

    # Bollinger Bands with capping
    df['bb_mid'] = df['close'].rolling(window=20).mean()
    std_dev = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_mid'] + (std_dev * 2)
    df['bb_lower'] = df['bb_mid'] - (std_dev * 2)
    bb_width = _safe_division(df['bb_upper'] - df['bb_lower'], df['bb_mid'])
    df['bb_width'] = np.clip(bb_width, 0, np.nanpercentile(bb_width.dropna(), 99))
    bb_percent = _safe_division(df['close'] - df['bb_lower'], df['bb_upper'] - df['bb_lower'])
    df['bb_percent'] = np.clip(bb_percent, 0, 1)
    
    # Proper Wilder's ADX
    up = df['high'].diff()
    down = -df['low'].diff()
    dm_plus = np.where((up > down) & (up > 0), up, 0.0)
    dm_minus = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs()
    ], axis=1).max(axis=1)

    n = 14
    tr_s = tr.ewm(alpha=1/n, adjust=False).mean()
    dmp_s = pd.Series(dm_plus, index=df.index).ewm(alpha=1/n, adjust=False).mean()
    dmm_s = pd.Series(dm_minus, index=df.index).ewm(alpha=1/n, adjust=False).mean()

    di_plus = 100 * _safe_division(dmp_s, tr_s)
    di_minus = 100 * _safe_division(dmm_s, tr_s)
    dx = 100 * _safe_division(abs(di_plus - di_minus), (di_plus + di_minus))
    df['adx'] = dx.ewm(alpha=1/n, adjust=False).mean()
    
    # ATR (relies on TR from ADX calculation)
    df['atr'] = tr_s
    df['atr_percent'] = _safe_division(df['atr'], df['close'])

    return df

# =============================================
# Regime Detection
# =============================================

def detect_market_regime(df: pd.DataFrame) -> dict:
    """Identifies the current market regime based on trend and volatility."""
    latest = df.iloc[-1]
    
    is_trending_up = latest['ema_10'] > latest['ema_20'] > latest['ema_50']
    is_trending_down = latest['ema_10'] < latest['ema_20'] < latest['ema_50']
    
    volatility_percentile = _percentile_rank(df['atr_percent'].dropna(), latest['atr_percent'])
    
    regime = "Sideways"
    if is_trending_up:
        regime = "Bull Trend"
    elif is_trending_down:
        regime = "Bear Trend"
        
    volatility = "Low"
    if volatility_percentile > 75:
        volatility = "High"
    elif volatility_percentile > 25:
        volatility = "Normal"
        
    return {
        "trend_regime": regime,
        "volatility_regime": volatility,
        "adx": latest['adx']
    }

# =============================================
# Strategy Scoring Functions (Horizon Aligned)
# =============================================

def calculate_trend_score(df: pd.DataFrame) -> dict:
    """Scores trend strength using MACD histogram."""
    score = _normalize_to_score(df['macd_hist'], lookback=63)
    metrics = {
        "ema_10_vs_50_ratio": _safe_division(df.iloc[-1]['ema_10'], df.iloc[-1]['ema_50']),
        "macd_histogram": df.iloc[-1]['macd_hist']
    }
    return {"score": score, "metrics": metrics}

def calculate_reversion_score(df: pd.DataFrame) -> dict:
    """Scores mean reversion potential using RSI and Bollinger Bands."""
    score = -1 * _normalize_to_score(df['bb_percent'], lookback=63)
    metrics = {
        "bollinger_band_percent": df.iloc[-1]['bb_percent'],
        "rsi_14": df.iloc[-1]['rsi']
    }
    return {"score": score, "metrics": metrics}

def calculate_momentum_score(df: pd.DataFrame) -> dict:
    """Scores short-term momentum over 5/10/20 days."""
    r = df["close"].pct_change()
    mom_5 = r.rolling(5).sum()
    mom_10 = r.rolling(10).sum()
    mom_20 = r.rolling(20).sum()
    
    momentum_series = (0.5 * mom_5 + 0.3 * mom_10 + 0.2 * mom_20)
    score = _normalize_to_score(momentum_series, lookback=63)
    
    volume_ma = df["volume"].rolling(21).mean()
    volume_confirmation = df["volume"].iloc[-1] > volume_ma.iloc[-1]
    
    metrics = {
        "momentum_score_raw": momentum_series.iloc[-1],
        "volume_confirmation": bool(volume_confirmation)
    }
    return {"score": score if volume_confirmation else score * 0.5, "metrics": metrics}

def calculate_volatility_score(df: pd.DataFrame) -> dict:
    """Scores volatility, incorporating gap risk."""
    overnight_ret = _safe_division(df["open"], df["close"].shift(1)) - 1
    gap_vol = overnight_ret.rolling(21).std()
    
    score = -1 * _normalize_to_score(df['bb_width'], lookback=63)
    metrics = {
        "bollinger_band_width": df.iloc[-1]['bb_width'],
        "atr_percent": df.iloc[-1]['atr_percent'],
        "gap_risk_stdev": gap_vol.iloc[-1]
    }
    return {"score": score, "metrics": metrics}

# =============================================
# Main Agent Logic
# =============================================

def technical_analyst_agent(state: AgentState, agent_id: str = "technical_analyst_agent"):
    data = state["data"]
    api_key = get_api_key_from_state(state, "FINANCIAL_DATASETS_API_KEY")
    technical_analysis = {}

    end_date_str = data["end_date"]
    end_date_obj = datetime.strptime(end_date_str, "%Y-%m-%d")
    start_date_obj = end_date_obj - relativedelta(months=12)
    start_date_str = start_date_obj.strftime("%Y-%m-%d")

    for ticker in data["tickers"]:
        progress.update_status(agent_id, ticker, "Fetching and preparing data")
        
        prices = get_prices(
            ticker=ticker, start_date=start_date_str, end_date=end_date_str, api_key=api_key
        )

        if not prices or len(prices) < 200:
            progress.update_status(agent_id, ticker, "Failed: Insufficient price data")
            continue

        prices_df = prices_to_df(prices)
        prices_df_with_indicators = _add_indicators(prices_df)

        if len(prices_df_with_indicators) < 63:
             progress.update_status(agent_id, ticker, "Failed: Not enough data for scoring")
             continue

        progress.update_status(agent_id, ticker, "Detecting market regime")
        regime = detect_market_regime(prices_df_with_indicators)

        # Stricter, regime-aware weights with ADX gate
        weights = { "trend": 0.3, "reversion": 0.5, "momentum": 0.2, "volatility": 0.0 }
        if "Trend" in regime["trend_regime"] and regime.get('adx', 0) >= 20:
             weights = { "trend": 0.6, "reversion": 0.1, "momentum": 0.3, "volatility": 0.0 }
        elif "Sideways" in regime["trend_regime"] and "High" in regime["volatility_regime"]:
            weights = { "trend": 0.1, "reversion": 0.7, "momentum": 0.1, "volatility": 0.1 }
        
        progress.update_status(agent_id, ticker, f"Regime: {regime['trend_regime']} / {regime['volatility_regime']}")

        # Calculate scores
        trend = calculate_trend_score(prices_df_with_indicators)
        reversion = calculate_reversion_score(prices_df_with_indicators)
        momentum = calculate_momentum_score(prices_df_with_indicators)
        volatility = calculate_volatility_score(prices_df_with_indicators)
        
        final_score = (
            trend['score'] * weights['trend'] +
            reversion['score'] * weights['reversion'] +
            momentum['score'] * weights['momentum'] +
            volatility['score'] * weights['volatility']
        )
        
        scaled_score = round(max(0, min(100, 50 + (final_score * 50))), 1)
        signal = "neutral"
        if scaled_score >= 70:
            signal = "bullish"
        elif scaled_score <= 30:
            signal = "bearish"
        confidence = int(abs(scaled_score - 50) / 50 * 100)

        # Hard gates for bad entries
        latest = prices_df_with_indicators.iloc[-1]
        overbought = (latest['rsi'] > 80) and (latest['bb_percent'] > 0.95)
        oversold = (latest['rsi'] < 20) and (latest['bb_percent'] < 0.05)
        if signal == "bullish" and overbought:
            signal, confidence = "neutral", min(confidence, 40)
        if signal == "bearish" and oversold:
            signal, confidence = "neutral", min(confidence, 40)
        
        latest_atr = prices_df_with_indicators['atr'].iloc[-1]
        execution_hints = {
            "holding_period_days": 10,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 2.0,
            "atr": float(latest_atr),
            "atr_percent": _safe_division(latest_atr, latest['close'])
        }

        technical_analysis[ticker] = {
            "signal": signal,
            "confidence": confidence,
            "score": scaled_score,
            "reasoning": {
                "market_regime": regime,
                "strategy_weights": weights,
                "trend_analysis": trend,
                "mean_reversion_analysis": reversion,
                "momentum_analysis": momentum,
                "volatility_analysis": volatility,
            },
            "execution": execution_hints,
            "meta": {
                "timeframe": "1D",
                "asof": prices_df_with_indicators.index[-1].strftime("%Y-%m-%d")
            }
        }
        progress.update_status(agent_id, ticker, f"Done - Score: {scaled_score} ({signal})")

    message = HumanMessage(content=json.dumps(technical_analysis), name=agent_id)

    if state["metadata"]["show_reasoning"]:
        show_agent_reasoning(technical_analysis, "Technical Analyst")

    state["data"]["analyst_signals"][agent_id] = technical_analysis
    progress.update_status(agent_id, None, "Done")

    return {"messages": [message], "data": data}