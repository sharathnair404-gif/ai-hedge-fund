# sentiment.py — integrated, drop-in sentiment_analyst_agent
from __future__ import annotations
import os
import time
import math
import json
import requests
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np

from langchain_core.messages import HumanMessage
from src.graph.state import AgentState, show_agent_reasoning
from src.utils.api_key import get_api_key_from_state
from src.utils.progress import progress

# -------------------- helpers --------------------
def _now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def _dstr(d: Optional[str]) -> Optional[str]:
    if not d:
        return None
    try:
        return pd.to_datetime(d).strftime("%Y-%m-%d")
    except Exception:
        return None

def _retry_get(url, headers=None, params=None, max_retries=2, backoff=1.5, timeout=20):
    headers = headers or {}
    params = params or {}
    for attempt in range(max_retries + 1):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=timeout)
        except Exception as e:
            if attempt == max_retries:
                return {"error": str(e), "status": None, "text": None}
            time.sleep(backoff ** attempt)
            continue
        if r.status_code in (200, 201):
            try:
                return {"json": r.json(), "status": r.status_code}
            except Exception:
                return {"text": r.text, "status": r.status_code}
        if r.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
            time.sleep(backoff ** attempt)
            continue
        return {"error": f"status_{r.status_code}", "status": r.status_code, "text": r.text[:1000]}
    return {"error": "max_retries_exceeded"}

def _exp_decay(days: float, half_life_days: float = 7.0) -> float:
    if days <= 0:
        return 1.0
    lam = math.log(2) / max(1e-6, half_life_days)
    return math.exp(-lam * days)

def _role_weight(title: Optional[str]) -> float:
    if not title:
        return 1.0
    t = title.lower()
    if "chief executive" in t or "ceo" in t or "chief financial" in t or "cfo" in t:
        return 2.0
    if "10%" in t or "% owner" in t or "founder" in t:
        return 1.6
    if "president" in t or "vp" in t:
        return 1.3
    if "director" in t:
        return 1.0
    return 1.0

def _std_news(item: Dict[str, Any], provider: str) -> Dict[str, Any]:
    return {
        "provider": provider,
        "id": item.get("id") or item.get("guid") or item.get("url"),
        "published_utc": item.get("published_utc") or item.get("publish_date") or item.get("updated_at"),
        "headline": item.get("headline") or item.get("title") or item.get("summary") or "",
        "summary": item.get("summary") or item.get("description") or "",
        "url": item.get("url") or item.get("article_url"),
        "source": item.get("source") or item.get("publisher") or item.get("source_name"),
        "sentiment": item.get("sentiment"),
    }

def _dedupe_news(news: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for n in news:
        key = (n.get("headline") or "").strip().lower()
        if not key:
            key = (n.get("url") or "")[:200]
        if key in seen:
            continue
        seen.add(key)
        out.append(n)
    return out

def _parse_date(s: Optional[str]):
    # This function now ensures all parsed dates are timezone-aware (UTC)
    if not s:
        return None
    try:
        dt = pd.to_datetime(s)
        if dt.tzinfo is None:
            return dt.tz_localize('UTC')
        return dt.tz_convert('UTC')
    except Exception:
        return None

# -------------------- data fetchers --------------------
def fd_insider_trades(ticker: str, fd_key: str, end_date: Optional[str], limit: int = 500) -> List[Dict[str, Any]]:
    if not fd_key:
        return []
    url = "https://api.financialdatasets.ai/insider-trades/"
    params = {"ticker": ticker, "limit": limit}
    if end_date:
        params["filing_date_lte"] = _dstr(end_date)
    resp = _retry_get(url, headers={"X-API-KEY": fd_key}, params=params)
    if "json" in resp and resp["json"]:
        return resp["json"].get("results", []) or resp["json"].get("insider_trades", []) or []
    return []

def fd_news(ticker: str, fd_key: str, start: Optional[str], end: Optional[str], limit: int = 200) -> List[Dict[str, Any]]:
    if not fd_key:
        return []
    url = "https://api.financialdatasets.ai/news/"
    params = {"ticker": ticker, "limit": max(1, min(limit, 500))}
    if start: params["start_date"] = _dstr(start)
    if end: params["end_date"] = _dstr(end)
    resp = _retry_get(url, headers={"X-API-KEY": fd_key}, params=params)
    if "json" in resp and resp["json"]:
        return resp["json"].get("results", []) or resp["json"].get("news", []) or []
    return []

def alpaca_news(ticker: str, start_iso: Optional[str], end_iso: Optional[str], apca_key: str, apca_secret: str, limit: int = 50) -> List[Dict[str, Any]]:
    if not apca_key or not apca_secret:
        return []
    url = "https://data.alpaca.markets/v1beta1/news"
    headers = {"APCA-API-KEY-ID": apca_key, "APCA-API-SECRET-KEY": apca_secret}
    params = {"symbols": ticker, "limit": max(1, min(limit, 50))}
    if start_iso: params["start"] = start_iso
    if end_iso: params["end"] = end_iso
    resp = _retry_get(url, headers=headers, params=params)
    if "json" in resp and resp["json"]:
        body = resp["json"]
        items = body.get("news") or body.get("data") or body.get("items") or []
        return items
    return []

# -------------------- scoring --------------------
def _score_insiders(insiders: List[Dict[str, Any]], asof: datetime, days_half_life: float = 30.0) -> Dict[str, Any]:
    bullish = 0.0
    bearish = 0.0
    total_trades = 0
    details = []
    for row in insiders:
        total_trades += 1
        shares = row.get("transaction_shares")
        price = row.get("transaction_price") or row.get("share_price") or row.get("transaction_amount")
        try:
            shares_f = float(shares) if shares is not None else 0.0
        except Exception:
            shares_f = 0.0
        try:
            price_f = float(price) if price is not None else 0.0
        except Exception:
            price_f = 0.0
        dollar = abs(shares_f * price_f) if price_f and shares_f else abs(shares_f)
        role = row.get("officer_title") or row.get("relationship") or ""
        weight_role = _role_weight(role)
        tdate = _parse_date(row.get("transaction_date") or row.get("filing_date") or row.get("report_date"))
        days = (asof - tdate).days if tdate is not None else 0
        decay = _exp_decay(days, half_life_days=days_half_life)
        mag = math.log1p(dollar)
        w = weight_role * mag * decay
        code = (row.get("transaction_code") or "").upper()
        sign = "neutral"
        if shares_f > 0 or ("P" in code and "S" not in code):
            sign = "buy"
        elif shares_f < 0 or ("S" in code and "P" not in code):
            sign = "sell"
        if sign == "buy":
            bullish += w
        elif sign == "sell":
            bearish += w
        details.append({"sign": sign, "dollar": dollar, "role": role, "weight": w, "date": str(tdate)})
    return {"bullish": bullish, "bearish": bearish, "total_trades": total_trades, "details": details}

def _score_news(news: List[Dict[str, Any]], asof: datetime, source_weights: Dict[str, float], half_life_days: float = 7.0) -> Dict[str, Any]:
    bullish = 0.0
    bearish = 0.0
    neutral = 0.0
    total = 0
    details = []
    for n in news:
        total += 1
        prov = (n.get("provider") or "other").lower()
        src_w = source_weights.get(prov, 0.8)
        sent = (n.get("sentiment") or "").lower() if n.get("sentiment") else None
        if not sent or sent == "unknown":
            hl = (n.get("headline") or "").lower()
            if any(k in hl for k in ["downgrade", "cut", "lawsuit", "recall", "miss", "delay", "investigation", "warning"]):
                sent = "negative"
            elif any(k in hl for k in ["upgrade", "raise", "beats", "beat", "acquire", "acquisition", "settlement", "buyback", "record"]):
                sent = "positive"
            else:
                sent = "neutral"
        pub = _parse_date(n.get("published_utc") or n.get("published_at") or n.get("publish_date"))
        days = (asof - pub).days if pub is not None else 0
        decay = _exp_decay(days, half_life_days)
        w = src_w * decay
        if sent == "positive":
            bullish += w
        elif sent == "negative":
            bearish += w
        else:
            neutral += w
        details.append({"provider": prov, "sentiment": sent, "headline": n.get("headline")[:200], "weight": w, "date": str(pub)})
    return {"bullish": bullish, "bearish": bearish, "neutral": neutral, "total": total, "details": details}

# -------------------- main agent --------------------
def sentiment_analyst_agent(state: AgentState, agent_id: str = "sentiment_analyst_agent"):
    data = state.get("data", {})
    tickers = data.get("tickers", []) or []
    end_date = data.get("end_date")
    start_date = data.get("start_date")
    
    # FIX: Ensure 'asof' is timezone-aware (UTC) to match API data
    if end_date:
        asof = pd.to_datetime(end_date, utc=True)
    else:
        # FIX: Replaced deprecated utcnow() with timezone-aware now()
        asof = datetime.now(timezone.utc)
    
    fd_key = get_api_key_from_state(state, "FINANCIAL_DATASETS_API_KEY") or os.environ.get("FINANCIAL_DATASETS_API_KEY")
    apca_key = get_api_key_from_state(state, "APCA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID")
    apca_secret = get_api_key_from_state(state, "APCA_API_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    polygon_key = get_api_key_from_state(state, "POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY")
    
    state.setdefault("data", {}).setdefault("analyst_signals", {})
    aggregated_signals = {}
    source_weights = {"financialdatasets": 1.0, "alpaca": 0.9, "polygon": 0.8}

    for ticker in tickers:
        progress.update_status(agent_id, ticker, "fetching insiders")
        insiders = fd_insider_trades(ticker, fd_key, end_date=end_date, limit=500)

        progress.update_status(agent_id, ticker, "fetching news")
        start_iso = None if not start_date else pd.to_datetime(start_date).strftime("%Y-%m-%dT00:00:00Z")
        end_iso = None if not end_date else (pd.to_datetime(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
        
        fdnews_raw = fd_news(ticker, fd_key, start=start_date, end=end_date, limit=200)
        alpaca_raw = alpaca_news(ticker, start_iso, end_iso, apca_key, apca_secret, limit=50)
        
        polygon_raw = []
        if polygon_key:
            try:
                r = _retry_get("https://api.polygon.io/v2/reference/news", params={"ticker": ticker, "apiKey": polygon_key, "limit": 50})
                if "json" in r and r["json"]:
                    polygon_raw = r["json"].get("results", []) or []
            except Exception:
                polygon_raw = []

        fd_news_norm = [_std_news(x, "financialdatasets") for x in fdnews_raw]
        alp_news_norm = [_std_news(x, "alpaca") for x in (alpaca_raw or [])]
        poly_news_norm = [_std_news(x, "polygon") for x in polygon_raw]
        
        combined_news = _dedupe_news(fd_news_norm + alp_news_norm + poly_news_norm)

        progress.update_status(agent_id, ticker, "scoring insiders & news")
        # Pass the timezone-aware 'asof' datetime object directly
        asof_datetime = asof.to_pydatetime() if hasattr(asof, 'to_pydatetime') else asof
        ins_score = _score_insiders(insiders, asof_datetime)
        news_score = _score_news(combined_news, asof_datetime, source_weights)
        
        w_insider = 0.35
        w_news = 0.65
        weighted_bullish = ins_score["bullish"] * w_insider + news_score["bullish"] * w_news
        weighted_bearish = ins_score["bearish"] * w_insider + news_score["bearish"] * w_news

        if weighted_bullish > weighted_bearish * 1.02:
            overall = "bullish"
        elif weighted_bearish > weighted_bullish * 1.02:
            overall = "bearish"
        else:
            overall = "neutral"

        total = weighted_bullish + weighted_bearish
        if total <= 0:
            confidence = 0.0
        else:
            margin = abs(weighted_bullish - weighted_bearish) / total
            conf = (margin ** 0.7) * 100
            confidence = round(max(0.0, min(100.0, conf)), 2)

        reasoning = {
            "asof": _now_iso(),
            "insider": {
                "total_trades": ins_score["total_trades"],
                "weighted_bullish": ins_score["bullish"],
                "weighted_bearish": ins_score["bearish"],
                "details_sample": ins_score["details"][:8],
                "weight_applied": w_insider,
            },
            "news": {
                "total_articles": news_score["total"],
                "weighted_bullish": news_score["bullish"],
                "weighted_bearish": news_score["bearish"],
                "weighted_neutral": news_score["neutral"],
                "details_sample": news_score["details"][:8],
                "weight_applied": w_news,
                "sources_used": source_weights,
            },
            "combined": {
                "total_weighted_bullish": round(weighted_bullish, 6),
                "total_weighted_bearish": round(weighted_bearish, 6),
                "signal": overall,
                "confidence_pct": confidence,
            },
            "coverage": {
                "fd_insiders_count": len(insiders),
                "fd_news_count": len(fdnews_raw),
                "alpaca_news_count": len(alpaca_raw),
                "polygon_news_count": len(polygon_raw),
            },
        }

        aggregated_signals[ticker] = {
            "signal": overall,
            "confidence": confidence,
            "reasoning": reasoning,
        }
        progress.update_status(agent_id, ticker, "done", analysis=json.dumps(reasoning, default=str, indent=2))

    state["data"]["analyst_signals"][agent_id] = aggregated_signals
    message = HumanMessage(content=json.dumps(aggregated_signals, default=str), name=agent_id)
    
    if state.get("metadata", {}).get("show_reasoning"):
        show_agent_reasoning(aggregated_signals, "Sentiment Analysis Agent")
        
    progress.update_status(agent_id, None, "done")
    return {"messages": [message], "data": state["data"]}