from __future__ import annotations

"""Valuation Agent (final, integrated revisions)

- Defensive accessors and coercion.
- Fetches price snapshot (price, market_cap) from FinancialDatasets.
- Obtains TTM statements for EBITDA denominator.
- calculate_rigorous_wacc returns (wacc, details).
- calculate_ev_multiple_value accepts overrides.
- Normalizes capex signs and avoids double-counting SBC.
"""

import json
import statistics
import requests
import numpy as np
from typing import Any
from langchain_core.messages import HumanMessage
from src.graph.state import AgentState, show_agent_reasoning
from src.utils.progress import progress
from src.utils.api_key import get_api_key_from_state
from src.tools.api import (
    get_financial_metrics,
    get_market_cap,
    search_line_items,
)


def _safe_get(obj: Any, *keys, default=None):
    if obj is None:
        return default
    for k in keys:
        try:
            if hasattr(obj, k):
                val = getattr(obj, k)
                if val is not None:
                    return val
            if isinstance(obj, dict) and k in obj and obj[k] is not None:
                return obj[k]
        except Exception:
            continue
    return default


def _first_not_none(*values):
    for v in values:
        if v is not None:
            return v
    return None


def _to_number(x):
    if x is None:
        return None
    try:
        if isinstance(x, (int, float, np.number)):
            return float(x)
        if isinstance(x, str):
            s = x.strip().replace(",", "").replace("%", "")
            s = s.replace("(", "-").replace(")", "")
            return float(s)
    except Exception:
        return None
    return None


def _get_price_snapshot(ticker: str, api_key: str):
    try:
        url = f"https://api.financialdatasets.ai/prices/snapshot?ticker={ticker}"
        r = requests.get(url, headers={"X-API-KEY": api_key}, timeout=10)
        j = r.json() if r.status_code == 200 else {}
        snap = j.get("snapshot") or {}
        return _to_number(snap.get("price")), _to_number(snap.get("market_cap"))
    except Exception:
        return None, None


# --- Main Agent Logic ---
def valuation_analyst_agent(state: AgentState, agent_id: str = "valuation_analyst_agent"):
    data = state["data"]
    end_date = data["end_date"]
    tickers = data["tickers"]
    api_key = get_api_key_from_state(state, "FINANCIAL_DATASETS_API_KEY")
    valuation_analysis: dict[str, dict] = {}

    RISK_FREE_RATE = 0.045
    EQUITY_RISK_PREMIUM = 0.055

    for ticker in tickers:
        progress.update_status(agent_id, ticker, "Fetching comprehensive financial data")

        annual_line_items = search_line_items(
            ticker=ticker,
            line_items=[
                "revenue", "ebit", "depreciation_and_amortization", "capital_expenditure",
                "working_capital", "total_debt", "cash_and_equivalents",
                "interest_expense", "income_tax_expense", "research_and_development",
                "share_based_compensation", "outstanding_shares", "weighted_average_shares",
                "weighted_average_shares_diluted",
            ],
            end_date=end_date,
            period="annual",
            limit=5,
            api_key=api_key,
        )

        # TTM statements to compute EBITDA if missing in metrics
        ttm_line_items = search_line_items(
            ticker=ticker,
            line_items=["ebit", "depreciation_and_amortization", "capital_expenditure", "total_debt", "cash_and_equivalents"],
            end_date=end_date,
            period="ttm",
            limit=1,
            api_key=api_key,
        )

        ttm_metrics = get_financial_metrics(
            ticker=ticker, end_date=end_date, period="ttm", limit=1, api_key=api_key
        )

        if not annual_line_items or not ttm_metrics:
            progress.update_status(agent_id, ticker, "Failed: Insufficient historical or TTM data")
            continue

        current_metrics = ttm_metrics[0]

        # price snapshot (price might not be in metrics)
        snapshot_price, snapshot_market_cap = _get_price_snapshot(ticker, api_key)
        market_cap = _to_number(_safe_get(current_metrics, "market_cap")) or snapshot_market_cap
        if not market_cap:
            progress.update_status(agent_id, ticker, "Failed: Market cap unavailable")
            continue

        adjusted_inputs = get_adjusted_financials(annual_line_items, current_metrics)

        wacc_inputs = {
            "market_cap": market_cap,
            "total_debt": adjusted_inputs["total_debt"],
            "cash": adjusted_inputs["cash_and_equivalents"],
            "interest_expense": adjusted_inputs["interest_expense"],
            "tax_rate": adjusted_inputs["tax_rate"],
            "risk_free_rate": RISK_FREE_RATE,
            "equity_risk_premium": EQUITY_RISK_PREMIUM,
            "beta": _first_not_none(_to_number(_safe_get(current_metrics, "beta")), 1.2),
        }
        wacc, wacc_details = calculate_rigorous_wacc(**wacc_inputs)

        dcf_results = calculate_dcf_scenarios(
            adjusted_inputs=adjusted_inputs,
            wacc=wacc,
            scenarios={
                'bear': {'growth_adj': 0.75, 'margin_adj': 0.9, 'wacc_adj': 1.15},
                'base': {'growth_adj': 1.0, 'margin_adj': 1.0, 'wacc_adj': 1.0},
                'bull': {'growth_adj': 1.25, 'margin_adj': 1.1, 'wacc_adj': 0.9},
            }
        )
        dcf_intrinsic_value_per_share = dcf_results["expected_value"]

        implied_ev = _to_number(_safe_get(current_metrics, "enterprise_value")) or (market_cap + adjusted_inputs["net_debt"])
        implied_growth = calculate_reverse_dcf(
            enterprise_value=implied_ev,
            adjusted_inputs=adjusted_inputs,
            wacc=wacc
        )

        # compute TTM EBITDA if available
        ebitda_ttm = None
        if ttm_line_items:
            li = ttm_line_items[0]
            ebit_ttm = _to_number(_safe_get(li, "ebit", "operating_income")) or 0.0
            da_ttm = _to_number(_safe_get(li, "depreciation_and_amortization")) or 0.0
            ebitda_ttm = ebit_ttm + da_ttm

        # prepare overrides
        current_price = _first_not_none(snapshot_price, _to_number(_safe_get(current_metrics, "price")))
        ev_ebitda_val_per_share = calculate_ev_multiple_value(
            current_metrics=current_metrics,
            multiple_name="enterprise_value_to_ebitda_ratio",
            override_denominator=ebitda_ttm,
            override_price=current_price,
            override_shares=adjusted_inputs["shares_outstanding"],
        )

        dcf_gap = (dcf_intrinsic_value_per_share / current_price) - 1 if current_price and current_price > 0 else 0

        signal = "neutral"
        if dcf_gap > 0.20:
            signal = "bullish"
        elif dcf_gap < -0.20:
            signal = "bearish"

        confidence = abs(dcf_gap) / 0.5 * 100
        if (dcf_gap > 0 and implied_growth < adjusted_inputs["revenue_cagr"] * 0.8) or \
           (dcf_gap < 0 and implied_growth > adjusted_inputs["revenue_cagr"] * 1.2):
            confidence += 10
        if (dcf_gap > 0 and ev_ebitda_val_per_share > current_price) or \
           (dcf_gap < 0 and ev_ebitda_val_per_share < current_price):
            confidence += 5
        confidence = round(min(confidence, 100))

        reasoning = {
            "dcf_valuation": {
                "intrinsic_value": f"${dcf_intrinsic_value_per_share:.2f}",
                "current_price": f"${current_price:.2f}" if current_price else "N/A",
                "upside_gap": f"{dcf_gap:.1%}",
                "bear_case": f"${dcf_results['scenarios']['bear']:.2f}",
                "bull_case": f"${dcf_results['scenarios']['bull']:.2f}",
            },
            "sanity_checks": {
                "reverse_dcf_implied_growth": f"{implied_growth:.2%}",
                "historical_revenue_cagr": f"{adjusted_inputs['revenue_cagr']:.2%}",
                "ev_ebitda_relative_value": f"${ev_ebitda_val_per_share:.2f}"
            },
            "wacc_components": {
                "final_wacc": f"{wacc:.2%}",
                "cost_of_equity": f"{wacc_details.get('cost_of_equity', 0):.2%}",
                "after_tax_cost_of_debt": f"{wacc_details.get('after_tax_cost_of_debt', 0):.2%}",
                "equity_weight": f"{wacc_details.get('weight_equity', 0):.1%}",
                "debt_weight": f"{wacc_details.get('weight_debt', 0):.1%}",
            }
        }

        valuation_analysis[ticker] = {
            "signal": signal,
            "confidence": confidence,
            "reasoning": reasoning,
        }
        progress.update_status(agent_id, ticker, "Done", analysis=json.dumps(reasoning, indent=2))

    msg = HumanMessage(content=json.dumps(valuation_analysis), name=agent_id)
    if state["metadata"].get("show_reasoning"):
        show_agent_reasoning(valuation_analysis, "Valuation Analysis Agent")
    state["data"]["analyst_signals"][agent_id] = valuation_analysis
    progress.update_status(agent_id, None, "Done")
    return {"messages": [msg], "data": data}


################################################
# Helper functions (adjusted financials, WACC, DCF, multiples)
################################################

def _pick_shares_from_inputs(annual_line_items: list, current_metrics) -> float:
    v = _to_number(_safe_get(current_metrics, "shares_outstanding", "weighted_average_shares", "weighted_average_shares_diluted"))
    if v:
        return v
    try:
        for li in sorted(annual_line_items, key=lambda x: _safe_get(x, "report_period", default=""), reverse=True):
            candidate = _to_number(_safe_get(li, "outstanding_shares", "weighted_average_shares", "weighted_average_shares_diluted"))
            if candidate:
                return candidate
    except Exception:
        pass
    market_cap = _to_number(_safe_get(current_metrics, "market_cap"))
    price = _to_number(_safe_get(current_metrics, "price"))
    if market_cap and price and price > 0:
        try:
            return market_cap / price
        except Exception:
            pass
    return 0.0


def _pick_sbc_from_inputs(annual_line_items: list) -> float:
    try:
        for li in sorted(annual_line_items, key=lambda x: _safe_get(x, "report_period", default=""), reverse=True):
            val = _to_number(_safe_get(li, "share_based_compensation", default=None))
            if val is not None:
                return val
    except Exception:
        pass
    return 0.0


def get_adjusted_financials(annual_line_items: list, current_metrics) -> dict:
    history = sorted(annual_line_items, key=lambda x: _safe_get(x, "report_period", default=""))
    recent_history = history[-3:] if len(history) >= 3 else history
    latest = recent_history[-1]

    ebit_margins = []
    for li in recent_history:
        rev = _to_number(_safe_get(li, "revenue"))
        ebit = _to_number(_safe_get(li, "ebit", "operating_income"))
        if rev and ebit is not None:
            ebit_margins.append(ebit / rev)
    avg_ebit_margin = statistics.mean(ebit_margins) if ebit_margins else 0.15

    tax_rates = []
    for li in recent_history:
        ebit = _to_number(_safe_get(li, "ebit", "operating_income")) or 0
        tax = _to_number(_safe_get(li, "income_tax_expense"))
        if ebit and ebit > 0:
            tax_rates.append((tax or (ebit * 0.21)) / ebit)
    avg_tax_rate = float(np.clip(statistics.mean(tax_rates) if tax_rates else 0.21, 0.05, 0.6))

    wc_list = [_to_number(_safe_get(li, "working_capital", default=0)) for li in recent_history]
    wc_list = [w if w is not None else 0 for w in wc_list]
    delta_wc = (wc_list[-1] - wc_list[-2]) if len(wc_list) >= 2 else 0

    nopat_values = []
    reinvestment_values = []
    for i in range(1, len(recent_history)):
        li = recent_history[i]
        prev = recent_history[i - 1]
        ebit = _to_number(_safe_get(li, "ebit", "operating_income")) or 0
        d_and_a = _to_number(_safe_get(li, "depreciation_and_amortization")) or 0
        capex_raw = _to_number(_safe_get(li, "capital_expenditure"))
        capex = -capex_raw if capex_raw is not None and capex_raw < 0 else (capex_raw or 0)
        nopat = ebit * (1 - avg_tax_rate)
        reinvestment = capex - d_and_a + (_to_number(_safe_get(li, "working_capital", default=0)) - _to_number(_safe_get(prev, "working_capital", default=0)))
        nopat_values.append(nopat)
        reinvestment_values.append(reinvestment)

    avg_reinvestment_rate = 0.20
    try:
        rates = [r / n for r, n in zip(reinvestment_values, nopat_values) if n and n > 0]
        if rates:
            avg_reinvestment_rate = statistics.mean(rates)
    except Exception:
        avg_reinvestment_rate = 0.20
    avg_reinvestment_rate = float(max(0.0, min(avg_reinvestment_rate, 1.0)))

    shares = _pick_shares_from_inputs(annual_line_items, current_metrics) or 0.0
    sbc = _pick_sbc_from_inputs(annual_line_items)

    total_debt = _to_number(_safe_get(latest, "total_debt", "current_debt")) or 0.0
    cash_and_equivalents = _to_number(_safe_get(latest, "cash_and_equivalents")) or 0.0
    net_debt = total_debt - cash_and_equivalents

    revenue_cagr = 0.0
    try:
        if len(history) >= 3 and _to_number(_safe_get(history[0], "revenue")) and _to_number(_safe_get(history[-1], "revenue")):
            periods = len(history) - 1
            revenue_cagr = (_to_number(_safe_get(history[-1], "revenue")) / _to_number(_safe_get(history[0], "revenue"))) ** (1 / periods) - 1
        else:
            revenue_cagr = _to_number(_safe_get(current_metrics, "revenue_growth", default=0.05)) or 0.05
    except Exception:
        revenue_cagr = _to_number(_safe_get(current_metrics, "revenue_growth", default=0.05)) or 0.05

    return {
        "revenue": _to_number(_safe_get(latest, "revenue", default=0)) or 0,
        "ebit": _to_number(_safe_get(latest, "ebit", default=0)) or 0,
        "d_and_a": _to_number(_safe_get(latest, "depreciation_and_amortization", default=0)) or 0,
        "capex": (lambda x: -x if x is not None and x < 0 else (x or 0))(_to_number(_safe_get(latest, "capital_expenditure", default=0))),
        "change_in_wc": float(delta_wc),
        "shares_outstanding": float(shares),
        "total_debt": float(total_debt),
        "cash_and_equivalents": float(cash_and_equivalents),
        "net_debt": float(net_debt),
        "interest_expense": float(_to_number(_safe_get(latest, "interest_expense", default=0)) or 0),
        "tax_rate": float(avg_tax_rate),
        "revenue_cagr": float(revenue_cagr),
        "ebit_margin": float(avg_ebit_margin),
        "reinvestment_rate": float(avg_reinvestment_rate),
        "share_based_compensation": float(sbc),
    }


def calculate_rigorous_wacc(**kwargs):
    cost_of_equity = kwargs["risk_free_rate"] + kwargs["beta"] * kwargs["equity_risk_premium"]
    cost_of_debt = (kwargs["interest_expense"] / kwargs["total_debt"]) if (kwargs.get("total_debt") and kwargs["total_debt"] > 0 and kwargs.get("interest_expense") is not None) else (kwargs["risk_free_rate"] + 0.03)
    after_tax_cost_of_debt = cost_of_debt * (1 - kwargs["tax_rate"])

    equity_value = kwargs["market_cap"]
    debt_value = kwargs["total_debt"]
    total_value = equity_value + debt_value

    if total_value == 0:
        details = {"cost_of_equity": cost_of_equity, "after_tax_cost_of_debt": after_tax_cost_of_debt, "weight_equity": 1.0, "weight_debt": 0.0}
        return float(np.clip(cost_of_equity, 0.07, 0.20)), details

    weight_equity = equity_value / total_value
    weight_debt = debt_value / total_value
    wacc = (weight_equity * cost_of_equity) + (weight_debt * after_tax_cost_of_debt)

    details = {"cost_of_equity": cost_of_equity, "after_tax_cost_of_debt": after_tax_cost_of_debt, "weight_equity": weight_equity, "weight_debt": weight_debt}
    return float(np.clip(wacc, 0.07, 0.20)), details


def calculate_professional_dcf(adjusted_inputs: dict, wacc: float, growth_rate: float, margin: float) -> float:
    projected_fcf = []
    current_revenue = adjusted_inputs["revenue"]

    for year in range(1, 6):
        revenue = current_revenue * (1 + growth_rate) ** year
        ebit = revenue * margin
        nopat = ebit * (1 - adjusted_inputs["tax_rate"])
        reinvestment = nopat * adjusted_inputs["reinvestment_rate"]
        fcff = nopat - reinvestment
        projected_fcf.append(fcff / (1 + wacc) ** year)

    pv_forecast_fcf = sum(projected_fcf)

    terminal_growth_rate = 0.025
    final_year_nopat = (current_revenue * (1 + growth_rate) ** 5 * margin) * (1 - adjusted_inputs["tax_rate"])

    if wacc <= terminal_growth_rate:
        terminal_growth_rate = max(terminal_growth_rate, wacc - 0.01)

    terminal_value = (final_year_nopat * (1 + terminal_growth_rate)) / max((wacc - terminal_growth_rate), 1e-6)
    pv_terminal_value = terminal_value / (1 + wacc) ** 5

    enterprise_value = pv_forecast_fcf + pv_terminal_value
    equity_value = enterprise_value - adjusted_inputs["net_debt"]

    shares = adjusted_inputs.get("shares_outstanding", 0) or 0
    return float(equity_value / shares) if shares and shares > 0 else 0.0


def calculate_dcf_scenarios(adjusted_inputs: dict, wacc: float, scenarios: dict) -> dict:
    results = {}
    base_growth = adjusted_inputs["revenue_cagr"]
    base_margin = adjusted_inputs["ebit_margin"]

    for name, adj in scenarios.items():
        results[name] = calculate_professional_dcf(
            adjusted_inputs=adjusted_inputs,
            wacc=wacc * adj["wacc_adj"],
            growth_rate=base_growth * adj["growth_adj"],
            margin=base_margin * adj["margin_adj"]
        )

    expected_value = (results['bear'] * 0.25 + results['base'] * 0.50 + results['bull'] * 0.25)
    return {"scenarios": results, "expected_value": expected_value}


def calculate_reverse_dcf(enterprise_value: float, adjusted_inputs: dict, wacc: float) -> float:
    try:
        nopat = adjusted_inputs["ebit"] * (1 - adjusted_inputs["tax_rate"])
        fcff1 = nopat * (1 - adjusted_inputs["reinvestment_rate"])
        if not enterprise_value or enterprise_value <= 0 or fcff1 <= 0:
            return -0.99
        implied_growth = wacc - (fcff1 / enterprise_value)
        return float(np.clip(implied_growth, -0.5, 0.5))
    except Exception:
        return 0.0


def calculate_ev_multiple_value(current_metrics, multiple_name: str,
                                override_denominator: float = None,
                                override_price: float = None,
                                override_shares: float = None) -> float:
    raw_multiple = _safe_get(current_metrics, multiple_name, default=None)
    ev_raw = _safe_get(current_metrics, "enterprise_value", default=None)
    market_cap_raw = _safe_get(current_metrics, "market_cap", default=None)
    price_raw = _safe_get(current_metrics, "price", default=None)

    multiple = _to_number(raw_multiple)
    ev = _to_number(ev_raw)
    market_cap = _to_number(market_cap_raw)
    price = _first_not_none(_to_number(price_raw), override_price)

    shares = _to_number(_safe_get(current_metrics, "shares_outstanding", "weighted_average_shares", "weighted_average_shares_diluted", default=None))
    if not shares and market_cap and price and price > 0:
        try:
            shares = market_cap / price
        except Exception:
            shares = None
    if not shares and override_shares:
        shares = _to_number(override_shares)

    if multiple is None or ev is None:
        return 0.0

    denom = _to_number(override_denominator)
    if denom is None:
        if multiple_name == "enterprise_value_to_ebitda_ratio":
            ebitda = _to_number(_safe_get(current_metrics, "ebitda"))
            if ebitda is None:
                ebit = _to_number(_safe_get(current_metrics, "ebit", "operating_income"))
                da = _to_number(_safe_get(current_metrics, "depreciation_and_amortization"))
                ebitda = (ebit or 0) + (da or 0)
            denom = ebitda
        elif multiple_name == "enterprise_value_to_ebit_ratio":
            denom = _to_number(_safe_get(current_metrics, "ebit", "operating_income"))

    if denom is None or denom <= 0:
        return 0.0

    implied_ev = denom * multiple
    net_debt = ev - (market_cap or 0)
    equity_value = implied_ev - net_debt

    if not shares or shares <= 0:
        if price and price > 0:
            try:
                shares = equity_value / price
            except Exception:
                shares = None

    if not shares or shares <= 0:
        return 0.0

    try:
        return float(equity_value / shares)
    except Exception:
        return 0.0
