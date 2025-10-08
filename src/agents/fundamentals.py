from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage

from src.graph.state import AgentState, show_agent_reasoning
from src.utils.api_key import get_api_key_from_state
from src.utils.progress import progress

from src.tools.api import (
    get_financial_metrics,
    search_line_items,
    get_price_data,
    get_market_cap,
)

# -------------------------
# Serialization helpers
# -------------------------
def _as_float(x):
    try:
        if x is None:
            return None
        if isinstance(x, (int, float)):
            v = float(x)
        else:
            v = float(str(x))
        return v if math.isfinite(v) else None
    except Exception:
        return None

def _get(obj, *names, default=None):
    if obj is None:
        return default
    for n in names:
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
        if isinstance(obj, dict) and n in obj and obj[n] is not None:
            return obj[n]
    return default

def _to_primitive(obj: Any):
    """
    Convert API responses / objects into JSON-serializable primitives for debug output.
    Tries .dict() for pydantic, falls back to __dict__, list/dict recursion, else str().
    """
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _to_primitive(v) for k, v in obj.items()}
    if isinstance(obj, list) or isinstance(obj, tuple):
        return [_to_primitive(v) for v in obj]
    # pydantic style
    if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
        try:
            return _to_primitive(obj.dict())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        try:
            return _to_primitive(vars(obj))
        except Exception:
            pass
    # fallback
    try:
        return str(obj)
    except Exception:
        return None

def _safe_json(obj: Any):
    """Return JSON string for debugging (compact)."""
    try:
        return json.dumps(_to_primitive(obj), default=str)
    except Exception:
        return json.dumps(str(obj))

# -------------------------
# Numeric & series helpers
# -------------------------
def _pct(a, b):
    a = _as_float(a); b = _as_float(b)
    if a is None or b in (None, 0):
        return None
    return a / b

def _latest(items, key="report_period"):
    items = [it for it in (items or []) if _get(it, key)]
    if not items:
        return None
    return sorted(items, key=lambda m: str(_get(m, key)), reverse=True)[0]

def _sort_by_period(items, key="report_period"):
    return sorted([m for m in (items or []) if _get(m, key)], key=lambda m: str(_get(m, key)))

def _cagr(first_value, last_value, years):
    f = _as_float(first_value); l = _as_float(last_value)
    if f is None or l is None or f <= 0 or years <= 0:
        return None
    try:
        return (l / f) ** (1 / years) - 1
    except Exception:
        return None

def _slope(series):
    xy = [(i, v) for i, v in enumerate(series) if v is not None]
    if len(xy) < 2:
        return None
    xs, ys = zip(*xy)
    n = len(xs); sx = sum(xs); sy = sum(ys)
    sxx = sum(i * i for i in xs); sxy = sum(i * v for i, v in xy)
    denom = n * sxx - sx * sx
    if denom == 0:
        return None
    return (n * sxy - sx * sy) / denom

def _sum_q_from_metrics(q_arr, *aliases, n=4):
    if not q_arr or len(q_arr) < n:
        return None
    tail = q_arr[-n:]
    vals = []
    for q in tail:
        v = None
        for a in aliases:
            vv = _as_float(_get(q, a))
            if vv is not None:
                v = vv
                break
        if v is None:
            return None
        vals.append(v)
    return sum(vals)

# -------------------------
# FD fields and safe fetch
# -------------------------
FD_REQUEST_FIELDS = [
    "revenue", "operating_income", "shareholders_equity",
    "total_assets", "total_liabilities", "current_assets", "current_liabilities",
    "retained_earnings", "cash_and_equivalents", "total_debt",
    "net_cash_flow_from_operations", "capital_expenditure", "ebit",
]

def _fetch_line_items_safe(ticker, period, limit, end_date, api_key):
    try:
        resp = search_line_items(
            ticker=ticker,
            line_items=FD_REQUEST_FIELDS,
            end_date=end_date,
            period=period,
            limit=limit,
            api_key=api_key,
        ) or {}
    except Exception as e:
        # return empty and surface error to caller via debug
        raise RuntimeError(f"search_line_items_failed: {e}")

    # normalize possible wrapper shapes
    if isinstance(resp, dict):
        items = resp.get("search_results") or resp.get("data") or []
    elif isinstance(resp, list):
        items = resp
    else:
        items = []

    by_period = defaultdict(dict)
    for item in items:
        rp = _get(item, "report_period", "period_end") or _get(item, "period")
        if not rp:
            continue
        rp_s = str(rp)[:10]
        # copy snake_case fields if present
        for k in FD_REQUEST_FIELDS:
            v = _get(item, k)
            if v is not None:
                by_period[rp_s][k] = _as_float(v)
    return sorted(by_period.items(), key=lambda kv: kv[0])

def _pick(d, keys):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return None

def _sum_last_n_quarters(series_q, keys, n=4):
    if not series_q or len(series_q) < n:
        return None
    tail = series_q[-n:]
    vals = []
    for _, d in tail:
        v = _pick(d, keys)
        vals.append(v if v is not None else None)
    if any(v is None for v in vals):
        return None
    return sum(vals)

def _annual_series_values(series_a, keys):
    return [_pick(d, keys) for _, d in series_a]

# -------------------------
# Piotroski-like
# -------------------------
def _piotroski_from_metrics(annual_metrics_sorted):
    if len(annual_metrics_sorted) < 2:
        return None
    last = annual_metrics_sorted[-1]
    prev = annual_metrics_sorted[-2]
    def g(m, *names): return _as_float(_get(m, *names))
    roa_now = g(last, "return_on_assets") or _pct(_get(last, "net_income"), _get(last, "total_assets"))
    roa_prev = g(prev, "return_on_assets") or _pct(_get(prev, "net_income"), _get(prev, "total_assets"))
    cfo_now = g(last, "cash_from_operations", "net_cash_flow_from_operations")
    accrual_flag = None
    if cfo_now is not None and _get(last, "net_income") is not None:
        accrual_flag = 1 if cfo_now > _as_float(_get(last, "net_income")) else 0
    score = 0
    if roa_now is not None and roa_now > 0: score += 1
    if cfo_now is not None and cfo_now > 0: score += 1
    if None not in (roa_now, roa_prev) and roa_now > roa_prev: score += 1
    if accrual_flag == 1: score += 1
    curr_now = g(last, "current_ratio"); curr_prev = g(prev, "current_ratio")
    if curr_now is not None and curr_prev is not None and curr_now > curr_prev: score += 1
    shares_now = g(last, "shares_outstanding"); shares_prev = g(prev, "shares_outstanding")
    if shares_now is not None and shares_prev is not None and shares_now <= shares_prev: score += 1
    gross_now = g(last, "gross_margin"); gross_prev = g(prev, "gross_margin")
    if gross_now is not None and gross_prev is not None and gross_now > gross_prev: score += 1
    return score

# -------------------------
# WACC proxy and beta
# -------------------------
def _beta_vs_benchmark(ticker, end_date, api_key, bench="SPY"):
    try:
        end_dt = pd.to_datetime(end_date)
        start_dt = end_dt - pd.DateOffset(years=2)
        start = start_dt.strftime("%Y-%m-%d")
        df1 = get_price_data(ticker, start, end_date, api_key=api_key)
        dfm = get_price_data(bench, start, end_date, api_key=api_key)
        if df1 is None or dfm is None or df1.empty or dfm.empty:
            return None
        r1 = df1["close"].pct_change().dropna()
        rm = dfm["close"].pct_change().dropna()
        aligned = pd.concat([r1, rm], axis=1).dropna()
        aligned.columns = ["r1", "rm"]
        var_m = aligned["rm"].var()
        if var_m == 0:
            return None
        cov = aligned.cov().iloc[0, 1]
        return cov / var_m
    except Exception:
        return None

def _wacc_proxy(beta, metrics_latest):
    rf = 0.04
    erp = 0.055
    beta = 1.0 if beta is None else float(beta)
    ke = rf + beta * erp
    debt = _as_float(_get(metrics_latest, "total_debt", "debt")) or 0.0
    equity = _as_float(_get(metrics_latest, "total_equity"))
    if equity is None or (debt + equity) == 0:
        return ke
    kd = _as_float(_get(metrics_latest, "interest_expense_rate"))
    if kd is None:
        ie = _as_float(_get(metrics_latest, "interest_expense"))
        if ie is not None and debt > 0:
            kd = abs(ie) / debt
        else:
            kd = 0.05
    tax_rate = _as_float(_get(metrics_latest, "effective_tax_rate")) or 0.21
    we = equity / (debt + equity)
    wd = debt / (debt + equity)
    return we * ke + wd * kd * (1 - tax_rate)

# -------------------------
# Main agent
# -------------------------
def fundamentals_analyst_agent(state: AgentState, agent_id: str = "fundamentals_analyst_agent"):
    data = state["data"]
    end_date = data["end_date"]
    tickers = data["tickers"]
    api_key = get_api_key_from_state(state, "FINANCIAL_DATASETS_API_KEY")

    fundamental_analysis = {}

    for ticker in tickers:
        # containers to capture debug for each ticker
        raw_debug = {}
        inputs_debug = {}
        try:
            progress.update_status(agent_id, ticker, "Fetch metrics TTM/QTR/ANN")
            ttm = get_financial_metrics(ticker=ticker, end_date=end_date, period="ttm", limit=1, api_key=api_key) or []
            qtr = get_financial_metrics(ticker=ticker, end_date=end_date, period="quarterly", limit=12, api_key=api_key) or []
            ann = get_financial_metrics(ticker=ticker, end_date=end_date, period="annual", limit=10, api_key=api_key) or []

            raw_debug["financial_metrics_ttm"] = _to_primitive(ttm)
            raw_debug["financial_metrics_quarterly"] = _to_primitive(qtr)
            raw_debug["financial_metrics_annual"] = _to_primitive(ann)

            if not ttm and not qtr and not ann:
                progress.update_status(agent_id, ticker, "No metrics found; skipping")
                continue

            m_now = _latest(ttm) or _latest(qtr) or _latest(ann)

            progress.update_status(agent_id, ticker, "Fetch market cap and beta")
            mcap_resp = get_market_cap(ticker, end_date, api_key=api_key)
            raw_debug["market_cap_raw"] = _to_primitive(mcap_resp)
            if isinstance(mcap_resp, dict):
                mktcap = _as_float(mcap_resp.get("market_cap") or mcap_resp.get("marketCap"))
            else:
                mktcap = _as_float(mcap_resp)
            if mktcap is None:
                mktcap = _as_float(_get(m_now, "market_cap"))

            beta = _beta_vs_benchmark(ticker, end_date, api_key=api_key)
            raw_debug["beta_2y"] = _to_primitive(beta)

            # core metrics
            roe = _as_float(_get(m_now, "return_on_equity", "roe"))
            roa = _as_float(_get(m_now, "return_on_assets", "roa"))
            gross_margin = _as_float(_get(m_now, "gross_margin"))
            operating_margin = _as_float(_get(m_now, "operating_margin"))
            net_margin = _as_float(_get(m_now, "net_margin"))

            A = _sort_by_period(ann)
            Q = _sort_by_period(qtr)
            gm_trend = _slope([_as_float(_get(m, "gross_margin")) for m in A[-6:]]) if A else None
            opm_trend = _slope([_as_float(_get(m, "operating_margin")) for m in A[-6:]]) if A else None

            # line-items
            series_a = []
            series_q = []
            try:
                progress.update_status(agent_id, ticker, "Requesting line-items")
                series_a = _fetch_line_items_safe(ticker, period="annual", limit=10, end_date=end_date, api_key=api_key)
                series_q = _fetch_line_items_safe(ticker, period="quarterly", limit=12, end_date=end_date, api_key=api_key)
            except Exception as e:
                raw_debug["line_items_error"] = str(e)
                series_a = []
                series_q = []

            raw_debug["line_items_annual"] = _to_primitive(series_a)
            raw_debug["line_items_quarterly"] = _to_primitive(series_q)

            latest_a = series_a[-1][1] if series_a else {}

            # Compute TTM values using either line-items or quarterly METRICS
            ttm_oper_income = _sum_last_n_quarters(series_q, ["operating_income", "ebit"], 4) if series_q else None
            ttm_cfo = _sum_last_n_quarters(series_q, ["net_cash_flow_from_operations"], 4) if series_q else None
            ttm_capex = _sum_last_n_quarters(series_q, ["capital_expenditure"], 4) if series_q else None

            if ttm_oper_income is None:
                ttm_oper_income = _sum_q_from_metrics(Q, "operating_income", "ebit")
            if ttm_cfo is None:
                ttm_cfo = _sum_q_from_metrics(Q, "net_cash_flow_from_operations", "cash_from_operations", "operating_cash_flow")
            if ttm_capex is None:
                ttm_capex = _sum_q_from_metrics(Q, "capital_expenditure", "capex", "capital_expenditures")

            ttm_fcf = (ttm_cfo - ttm_capex) if (ttm_cfo is not None and ttm_capex is not None) else _as_float(_get(m_now, "free_cash_flow", "fcf"))

            # Balance sheet snapshot
            ta = _pick(latest_a, ["total_assets"]) or _as_float(_get(m_now, "total_assets"))
            tl = _pick(latest_a, ["total_liabilities"]) or _as_float(_get(m_now, "total_liabilities"))
            ca = _pick(latest_a, ["current_assets"]) or _as_float(_get(m_now, "current_assets"))
            cl = _pick(latest_a, ["current_liabilities"]) or _as_float(_get(m_now, "current_liabilities"))
            re_val = _pick(latest_a, ["retained_earnings"]) or _as_float(_get(m_now, "retained_earnings"))
            eq = _pick(latest_a, ["shareholders_equity"]) or _as_float(_get(m_now, "total_equity", "shareholders_equity"))
            cash_bs = _pick(latest_a, ["cash_and_equivalents"]) or _as_float(_get(m_now, "cash_and_cash_equivalents", "cash"))

            # debt selection and derived
            debt_metrics = _as_float(_get(m_now, "total_debt", "debt"))
            if debt_metrics is not None:
                debt = debt_metrics
            elif tl is not None and cl is not None:
                debt = max(tl - cl, 0)
            else:
                debt = None

            fcf = _as_float(_get(m_now, "free_cash_flow", "fcf")) or ttm_fcf
            ni = _as_float(_get(m_now, "net_income"))
            fcf_conv = _pct(fcf, ni) if (fcf is not None and ni not in (None, 0)) else None
            d2e = _as_float(_get(m_now, "debt_to_equity", "debt_equity"))

            # Piotroski
            fscore = None
            if ann:
                try:
                    ann_sorted = _sort_by_period(ann)
                    fscore = _piotroski_from_metrics(ann_sorted)
                except Exception:
                    fscore = None

            # Sloan accruals
            accr = None
            if len(series_a) >= 2:
                assets_vals = [_pick(series_a[-1][1], ["total_assets"]), _pick(series_a[-2][1], ["total_assets"])]
                avg_assets = statistics.mean([v for v in assets_vals if v is not None]) if all(v is not None for v in assets_vals) else None
                ni_v = _pick(series_a[-1][1], ["net_income"]) or _as_float(_get(m_now, "net_income"))
                cfo_v = _pick(series_a[-1][1], ["net_cash_flow_from_operations"]) or _as_float(_get(m_now, "operating_cash_flow", "cash_from_operations"))
                accr = (ni_v - cfo_v) / avg_assets if None not in (ni_v, cfo_v, avg_assets) and avg_assets != 0 else None

            # Altman Z'
            zscore = None
            if (ta is not None and tl is not None and mktcap is not None):
                wc = None if None in (ca, cl) else (ca - cl)
                ebit_for_z = _pick(latest_a, ["operating_income", "ebit"]) or ttm_oper_income
                sales_for_z = _pick(latest_a, ["revenue"]) or _as_float(_get(m_now, "revenue"))
                if wc is not None and re_val is not None and ebit_for_z is not None and sales_for_z is not None and tl not in (None, 0):
                    X1 = wc / ta
                    X2 = re_val / ta
                    X3 = ebit_for_z / ta
                    X4 = mktcap / tl
                    zscore = 6.56 * X1 + 3.26 * X2 + 6.72 * X3 + 1.05 * X4

            # ROIC & WACC
            wacc = _wacc_proxy(beta, m_now)
            roic = None
            roic_minus_wacc = None
            ic_avg = None
            ic_now = None
            ic_prev = None
            nopat = None
            if ttm_oper_income is not None:
                if len(series_a) >= 2:
                    eq_prev = _pick(series_a[-2][1], ["shareholders_equity", "equity"]) or 0
                    cash_prev = _pick(series_a[-2][1], ["cash_and_equivalents"]) or 0
                    tl_prev = _pick(series_a[-2][1], ["total_liabilities"])
                    cl_prev = _pick(series_a[-2][1], ["current_liabilities"])
                    debt_prev = max((tl_prev - cl_prev), 0) if (tl_prev is not None and cl_prev is not None) else (debt or 0)
                    ic_now = (debt or 0) + (eq or 0) - (cash_bs or 0)
                    ic_prev = (debt_prev or 0) + (eq_prev or 0) - (cash_prev or 0)
                    if ic_now and ic_prev and ic_now > 0 and ic_prev > 0:
                        ic_avg = (ic_now + ic_prev) / 2
                else:
                    ic_now = (debt or 0) + (eq or 0) - (cash_bs or 0)
                    ic_avg = ic_now if ic_now and ic_now > 0 else None
                tax_rate = _as_float(_get(m_now, "effective_tax_rate")) or 0.21
                nopat = ttm_oper_income * (1 - tax_rate)
                if ic_avg and ic_avg > 0:
                    roic = nopat / ic_avg
                    roic_minus_wacc = roic - wacc if wacc is not None else None

            # EV & valuation
            ev_ebit = None
            ev_fcf_yield = None
            ev_from_metric = _as_float(_get(m_now, "enterprise_value", "ev", "enterprise_value_usd"))
            if ev_from_metric is not None:
                ev = ev_from_metric
            elif mktcap is not None:
                ev = mktcap + (debt or 0) - (cash_bs or 0)
            else:
                ev = None
            if ev is not None and ev > 0:
                if ttm_oper_income not in (None, 0):
                    ev_ebit = ev / ttm_oper_income
                if ttm_fcf not in (None, 0):
                    ev_fcf_yield = ttm_fcf / ev

            # Growth CAGRs
            rev_series = _annual_series_values(series_a, ["revenue"]) if series_a else [_as_float(_get(a, "revenue")) for a in A]
            rev_cagr_5y = _cagr(rev_series[-6], rev_series[-1], 5) if len(rev_series) >= 6 and rev_series[-6] and rev_series[-1] else None
            fcf_series = []
            for _, d in series_a:
                cfo_v = _pick(d, ["net_cash_flow_from_operations"])
                cap_v = _pick(d, ["capital_expenditure"])
                fcf_series.append((cfo_v - cap_v) if (cfo_v is not None and cap_v is not None) else None)
            if not fcf_series and A:
                fcf_series = [_as_float(_get(a, "free_cash_flow", "fcf")) for a in A]
            fcf_cagr_5y = _cagr(fcf_series[-6], fcf_series[-1], 5) if len(fcf_series) >= 6 and fcf_series[-6] and fcf_series[-1] and fcf_series[-6] > 0 else None

            # Forward
            eps_now = _as_float(_get(m_now, "eps_ntm_now", "eps_ntm", "eps_forward"))
            eps_30 = _as_float(_get(m_now, "eps_ntm_30d"))
            eps_60 = _as_float(_get(m_now, "eps_ntm_60d"))
            est_revision = None
            base = eps_60 if eps_60 is not None else eps_30
            if eps_now is not None and base not in (None, 0):
                est_revision = (eps_now - base) / abs(base)

            # Scoring (unchanged)
            reasons = []
            qual = 0
            if fscore is not None:
                if fscore >= 7:
                    qual += 2; reasons.append(f"Piotroski F={fscore} strong")
                elif fscore >= 5:
                    qual += 1; reasons.append(f"Piotroski F={fscore} ok")
                else:
                    reasons.append(f"Piotroski F={fscore} weak")
            if accr is not None:
                if accr < 0.10:
                    qual += 1; reasons.append(f"Sloan accruals={accr:.2f} low")
                elif accr > 0.25:
                    qual -= 1; reasons.append(f"Sloan accruals={accr:.2f} high")
            if gm_trend is not None and gm_trend > 0:
                qual += 1; reasons.append("Gross margin trend up")

            prof = 0
            if roic_minus_wacc is not None:
                if roic_minus_wacc >= 0.03:
                    prof += 2; reasons.append(f"ROIC−WACC={roic_minus_wacc:.2%} positive")
                elif roic_minus_wacc >= 0:
                    prof += 1; reasons.append("ROIC≈WACC")
                else:
                    reasons.append(f"ROIC−WACC={roic_minus_wacc:.2%} negative")

            bs = 0
            if d2e is not None:
                if d2e < 0.5:
                    bs += 1; reasons.append(f"D/E={d2e:.2f} low")
                elif d2e > 2.0:
                    bs -= 1; reasons.append(f"D/E={d2e:.2f} high")
            if zscore is not None:
                if zscore < 1.8:
                    bs -= 2; reasons.append(f"Altman Z'={zscore:.2f} distress risk")
                elif zscore > 3.0:
                    bs += 1; reasons.append(f"Altman Z'={zscore:.2f} safe")

            gr = 0
            if rev_cagr_5y is not None:
                if rev_cagr_5y > 0.10:
                    gr += 1; reasons.append(f"Revenue CAGR5y={rev_cagr_5y:.2%}")
                elif rev_cagr_5y < 0:
                    gr -= 1; reasons.append("Revenue shrinking")
            if fcf_cagr_5y is not None:
                if fcf_cagr_5y > 0.10:
                    gr += 1; reasons.append(f"FCF CAGR5y={fcf_cagr_5y:.2%}")
                elif fcf_cagr_5y < 0:
                    gr -= 1; reasons.append("FCF shrinking")

            val = 0
            if ev_fcf_yield is not None:
                if ev_fcf_yield > 0.06:
                    val += 2; reasons.append(f"EV/FCF yield={ev_fcf_yield:.2%} attractive")
                elif ev_fcf_yield > 0.03:
                    val += 1; reasons.append("EV/FCF yield fair")
                else:
                    reasons.append("EV/FCF yield tight")
            if ev_ebit is not None:
                if ev_ebit < 12:
                    val += 1; reasons.append(f"EV/EBIT={ev_ebit:.1f}")
                elif ev_ebit > 25:
                    val -= 1; reasons.append("EV/EBIT rich")

            fwd = 0
            if est_revision is not None:
                if est_revision > 0.05:
                    fwd += 1; reasons.append(f"EPS NTM revisions +{est_revision:.1%}")
                elif est_revision < -0.05:
                    fwd -= 1; reasons.append(f"EPS NTM revisions {est_revision:.1%}")

            raw = (
                25 * max(-2, min(3, qual)) / 3
                + 20 * max(-2, min(2, prof)) / 2
                + 20 * max(-2, min(2, bs)) / 2
                + 15 * max(-2, min(2, gr)) / 2
                + 15 * max(-2, min(2, val)) / 2
                + 5 * max(-1, min(1, fwd)) / 1
            )
            score = round(max(0, min(100, 50 + raw)), 1)
            verdict = "Invest" if score >= 70 else "Hold" if score >= 45 else "Avoid"

            # Build debug inputs snapshot (numbers used)
            inputs_debug.update({
                "ttm_oper_income": _as_float(ttm_oper_income),
                "ttm_cfo": _as_float(ttm_cfo),
                "ttm_capex": _as_float(ttm_capex),
                "ttm_fcf": _as_float(ttm_fcf),
                "debt": _as_float(debt),
                "cash_bs": _as_float(cash_bs),
                "eq": _as_float(eq),
                "total_assets": _as_float(ta),
                "total_liabilities": _as_float(tl),
                "ic_now": _as_float(ic_now),
                "ic_prev": _as_float(ic_prev),
                "ic_avg": _as_float(ic_avg),
                "nopat": _as_float(nopat),
                "roic": _as_float(roic),
                "wacc": _as_float(wacc),
                "roic_minus_wacc": _as_float(roic_minus_wacc),
                "ev": _as_float(ev),
                "ev_ebit": _as_float(ev_ebit),
                "ev_fcf_yield": _as_float(ev_fcf_yield),
                "rev_cagr_5y": _as_float(rev_cagr_5y),
                "fcf_cagr_5y": _as_float(fcf_cagr_5y),
                "piotroski_f": fscore,
                "sloan_accruals": accr,
            })

            reasoning_obj = {
                "quality": {"piotroski_f": fscore, "accruals_sloan": accr, "gross_margin_trend_slope": gm_trend},
                "profitability_vs_wacc": {"roic": roic, "wacc_proxy": wacc, "roic_minus_wacc": roic_minus_wacc},
                "balance_sheet": {"debt_to_equity": d2e, "net_debt": (debt - (cash_bs or 0)) if debt is not None else None, "altman_z_prime": zscore},
                "growth": {"rev_cagr_5y": rev_cagr_5y, "fcf_cagr_5y": fcf_cagr_5y, "op_margin_trend_slope": opm_trend},
                "valuation": {"ev_ebit": ev_ebit, "ev_fcf_yield": ev_fcf_yield},
                "forward": {"eps_ntm_now": eps_now, "eps_ntm_rev_60_or_30d": est_revision},
                "notes": reasons[:12],
            }

            # attach debug block
            debug_block = {
                "raw_api": raw_debug,
                "inputs_used": inputs_debug,
            }
            reasoning_obj["debug"] = debug_block

            fundamental_analysis[ticker] = {
                "asof": end_date,
                "score": score,
                "verdict": verdict,
                "reasoning": reasoning_obj,
                "key_metrics": {
                    "roe": roe, "roa": roa, "gross_margin": gross_margin, "operating_margin": operating_margin, "net_margin": net_margin,
                    "market_cap": mktcap, "beta_2y": beta
                },
            }

            progress.update_status(agent_id, ticker, "Done", analysis=_safe_json(reasoning_obj))

        except Exception as e:
            progress.update_status(agent_id, ticker, f"Error (fallback): {str(e)[:140]}")
            fundamental_analysis.setdefault(ticker, {
                "asof": end_date,
                "score": 50.0,
                "verdict": "Hold",
                "reasoning": {"notes": [f"fallback_due_to_error: {str(e)[:120]}"], "debug": {"raw_api": _to_primitive(raw_debug), "inputs_used": _to_primitive(inputs_debug)}},
                "key_metrics": {},
            })
            continue

    message = HumanMessage(content=json.dumps(fundamental_analysis), name=agent_id)

    if state["metadata"].get("show_reasoning"):
        show_agent_reasoning(fundamental_analysis, "Fundamentals Agent")

    state["data"]["analyst_signals"][agent_id] = fundamental_analysis
    progress.update_status(agent_id, None, "Done")
    return {"messages": [message], "data": state["data"]}
