"""Research layer: 100-point score, trade filter, final conclusion and the 20-section stock report.
The score measures how strongly independent evidence lines up. It is NOT a probability of profit."""
import datetime as dt
import numpy as np
import indicators as I
import analysis as A
import options as op
import models as M
import data_sources as ds
from engine import wavg, plan_for_side
import ist

MAXPTS = {"technical": 20, "volume": 15, "news": 7.5, "fundamental": 7.5, "market": 15, "derivatives": 15,
          "risk": 10, "model": 10}
DIRECTIONAL = ("technical", "volume", "news", "fundamental", "market", "derivatives")
FRAME_W = {"5m": 0.10, "15m": 0.15, "1h": 0.20, "1d": 0.35, "1w": 0.20}


def _c(x, lo=-1.0, hi=1.0):
    return float(max(lo, min(hi, x)))


# ---------------- component views (each returns dict with "align" in [-1, 1] or None) ----------------
def technical_view(frames, idx_daily=None):
    states = {}
    for k, df in frames.items():
        s = I.trend_state(df, intraday=k in ("5m", "15m", "1h")) if df is not None else None
        if s:
            states[k] = s
    if "1d" not in states:
        return None
    tw = sum(FRAME_W[k] for k in states)
    base = sum(FRAME_W[k] * states[k]["score"] for k in states) / tw
    d = frames["1d"]
    c = d["close"]
    pat = I.patterns(d)
    bonus = 0.1 * {"HH-HL": 1, "LH-LL": -1}.get(pat["structure"], 0)
    bonus += 0.1 * (1 if pat["breakout"] else -1 if pat["breakdown"] else 0)
    bonus += 0.1 * (1 if pat["retest_up"] else -1 if pat["retest_down"] else 0)
    bonus += 0.1 * (-1 if pat["double_top"] else 1 if pat["double_bottom"] else 0)
    rs = I.relative_strength(c, idx_daily["close"], 20) if idx_daily is not None and len(idx_daily) > 25 else None
    if rs is not None:
        bonus += 0.1 * _c(rs / 10)
    rsi_d = states["1d"]["rsi"]
    caution = -0.1 if rsi_d > 75 else (0.1 if rsi_d < 25 else 0.0)
    m, s, h = I.macd(c)
    mid, ub, lb, pb, bw = I.bollinger(c)
    st_line, st_dir = I.supertrend(d)
    ind = {"ema": {n: float(I.ema(c, n).iloc[-1]) for n in (9, 20, 50, 200)},
           "sma": {n: float(I.sma(c, n).iloc[-1]) for n in (20, 50, 200)},
           "rsi": rsi_d, "macd": float(m.iloc[-1]), "macd_signal": float(s.iloc[-1]), "macd_hist": float(h.iloc[-1]),
           "adx": states["1d"]["adx"], "supertrend": float(st_line.iloc[-1]), "supertrend_dir": int(st_dir.iloc[-1]),
           "bb_upper": float(ub.iloc[-1]), "bb_lower": float(lb.iloc[-1]), "bb_pctb": float(pb.iloc[-1]),
           "atr_d": float(I.atr(d).iloc[-1]), "vwap": I.vwap_session(frames["5m"]) if frames.get("5m") is not None else None,
           "fib": I.fib_levels(d), "sr": I.sr_levels(d), "rs_vs_index_20d": rs}
    align = _c(base + bonus + caution)
    return {"align": align, "label": "BULLISH" if align > 0.3 else "BEARISH" if align < -0.3 else "SIDEWAYS",
            "frames": {k: {"label": v["label"], "score": v["score"], "rsi": v["rsi"], "adx": v["adx"]} for k, v in states.items()},
            "patterns": pat, "ind": ind}


def market_view(market, sector):
    if not market:
        return None
    a = wavg([(0.6, market["score"] / 100), (0.4, sector[0] / 100 if sector and sector[0] is not None else None)])
    return {"align": _c(a), "market": market, "sector": sector}


def news_view(items, score, move5=None, atr_pct=None):
    if score is None:
        return None
    return {"align": _c(score / 100 * 0.7), "score": score, "headlines": (items or [])[:5], "move5": move5, "atr_pct": atr_pct}


def fund_view(f, ext, sector=None):
    if not f and not ext:
        return None
    base = ds.fundamental_score(f, sector) if f else None
    adj = 0.0
    if ext:
        for k in ("revenueGrowth", "earningsQuarterlyGrowth"):
            v = ext.get(k)
            if v is not None:
                adj += 0.15 if v > 0.1 else (-0.15 if v < 0 else 0.0)
    if base is None and adj == 0 and not (ext and ext.get("heldPercentInsiders") is not None):
        return None
    return {"align": _c((base or 0) / 100 + adj), "f": f, "ext": ext, "promoter_pledge": None}


def _atm_iv(chain, spot, now):
    win, live, exp = chain["win"], chain["live"], chain["expiry"]
    strikes = sorted({c["strike"] for c in win})
    if not strikes:
        return None
    k = min(strikes, key=lambda s: abs(s - spot))
    T = (dt.datetime(exp.year, exp.month, exp.day, 15, 30, tzinfo=ist.IST) - now).total_seconds() / (365 * 86400)
    if T <= 0:
        return None
    out = {}
    for c in win:
        if c["strike"] == k:
            ltp = live.get(c["token"], {}).get("ltp", 0)
            if ltp > 0:
                iv = A.implied_vol(ltp, spot, k, T, c["type"] == "CE")
                if iv:
                    out["iv_call" if c["type"] == "CE" else "iv_put"] = iv * 100
    out["strike"] = k
    return out


def derivatives_view(spot, chain, fut, daily, now):
    subs, facts = [], {}
    if chain:
        facts.update({"pcr": chain["pcr"], "support": chain["support"], "resistance": chain["resistance"],
                      "expiry": chain["expiry"]})
        subs.append((0.30, _c(op.pcr_score(chain["pcr"]) / 40)))
        mp = op.max_pain(chain["win"], chain["live"])
        dte = (chain["expiry"] - now.date()).days
        facts["dte"] = dte
        if mp:
            facts["max_pain"] = mp
            subs.append((0.15 if dte <= 7 else 0.05, _c((mp - spot) / spot * 100 / 2)))
        iv = _atm_iv(chain, spot, now)
        if iv:
            facts["atm"] = iv
            if "iv_call" in iv and "iv_put" in iv:
                subs.append((0.10, _c(-(iv["iv_put"] - iv["iv_call"]) / 6)))
        facts["top_call_oi"] = op.top_oi(chain["win"], chain["live"], "CE")
        facts["top_put_oi"] = op.top_oi(chain["win"], chain["live"], "PE")
    if fut:
        facts["fut_ltp"], facts["fut_oi"] = fut.get("ltp"), fut.get("oi")
        if fut.get("ltp") and spot:
            facts["fut_premium_pct"] = (fut["ltp"] - spot) / spot * 100
        hist = fut.get("hist") or []
        facts["buildup"] = None
        if len(hist) >= 2 and hist[-2][1] > 0 and daily is not None and len(daily) >= 3:
            oi_chg = (hist[-1][1] / hist[-2][1] - 1) * 100
            px = (float(daily["close"].iloc[-1]) / float(daily["close"].iloc[-2]) - 1) * 100
            b = op.buildup(px, oi_chg)
            if b:
                facts["buildup"] = {"label": b[0], "oi_chg_pct": oi_chg, "price_chg_pct": px}
                subs.append((0.35, b[1]))
    if not subs:
        return None
    return {"align": _c(wavg(subs)), "facts": facts}


def event_risk(next_earnings, today):
    if next_earnings is None:
        return {"days": None, "level": "unknown"}
    n = (next_earnings - today).days
    return {"days": n, "date": next_earnings, "level": "high" if n <= 3 else "medium" if n <= 7 else "low"}


def risk_view(plan, daily, atr_d, ev, cfg, opt=None):
    entry, risk = plan["entry"], plan["risk_per_share"]
    gaps = (daily["open"] / daily["close"].shift() - 1).dropna().iloc[-120:]
    gap_std = float(gaps.std()) if len(gaps) > 20 else None
    atr_pct_series = (I.atr(daily) / daily["close"]).dropna()
    atr_pct = float(atr_pct_series.iloc[-1])
    vol_pct = float((atr_pct_series.iloc[-250:] <= atr_pct).mean())
    mult = risk / atr_d if atr_d else None
    q = {"rr": 1.0 if abs(plan["t1"] - entry) / risk >= 1.5 - 1e-6 else 0.5,
         "stop": 1.0 if mult and 0.35 <= mult <= 2.5 else (0.4 if mult and mult < 0.35 else 0.6),
         "gap": (1.0 if gap_std is not None and 2 * gap_std * entry < risk else 0.5) if gap_std is not None else 0.7,
         "event": {"high": 0.0, "medium": 0.5, "low": 1.0, "unknown": 0.8}[ev["level"]],
         "volatility": 0.5 if vol_pct > 0.85 else 1.0}
    exposure = plan["qty_equiv"] * entry
    return {"quality": float(np.mean(list(q.values()))), "components": q, "atr_stop_mult": mult, "stop": plan["sl"],
            "rr_t1": abs(plan["t1"] - entry) / risk, "rr_t2": abs(plan["t2"] - entry) / risk, "gap_std_pct": gap_std * 100 if gap_std else None,
            "atr_pct": atr_pct * 100, "vol_percentile": vol_pct * 100, "event": ev,
            "max_loss": plan["max_loss"], "qty": plan["qty_equiv"], "exposure": exposure,
            "exposure_pct": exposure / cfg["capital"] * 100 if cfg.get("capital") else None}


def prediction_view(bundle, row, close, sr, atr_d):
    if not bundle or row is None:
        return None
    sigma_d = float(row["sigma20"].iloc[0]) if not np.isnan(row["sigma20"].iloc[0]) else atr_d / close * 0.8
    out = {}
    for h in M.HORIZONS:
        r = M.predict(bundle, row, h)
        if not r:
            continue
        p = r["p"][0]
        sg = sigma_d * np.sqrt(h)
        ctr = close * np.exp((p[2] - p[0]) * 0.5 * sg)
        out[h] = {"p_bear": float(p[0]), "p_side": float(p[1]), "p_bull": float(p[2]), "sigma": float(sg),
                  "range68": (float(ctr * np.exp(-sg)), float(ctr * np.exp(sg))),
                  "range90": (float(ctr * np.exp(-1.645 * sg)), float(ctr * np.exp(1.645 * sg))),
                  "per_model": {n: [round(float(x), 3) for x in v[0]] for n, v in r["per_model"].items()}}
    if not out:
        return None
    sup = sr["support"][0] if sr and sr.get("support") else None
    res = sr["resistance"][0] if sr and sr.get("resistance") else None
    out["bull_invalidation"] = (sup - 0.25 * atr_d) if sup else close - 1.5 * atr_d
    out["bear_invalidation"] = (res + 0.25 * atr_d) if res else close + 1.5 * atr_d
    return out


# ---------------- scoring, filter, conclusion ----------------
def model_points(pred, metrics, d):
    if not pred or not metrics:
        return None, None
    ps = [pred[h] for h in M.HORIZONS if h in pred]
    if not ps:
        return None, None
    lean = float(np.mean([(p["p_bull"] - p["p_bear"]) for p in ps]))
    q = M.model_quality(metrics)
    agree = _c(0.5 + 2.5 * lean * d, 0, 1)
    return MAXPTS["model"] * q * agree, {"lean": lean, "quality": q, "agree": agree}


def score_100(aligns, d, risk_q, model_pts):
    pts, avail = {}, {}
    for k in DIRECTIONAL:
        a = aligns.get(k)
        if a is not None:
            pts[k] = MAXPTS[k] * _c(0.5 + 0.5 * a * d, 0, 1)
            avail[k] = MAXPTS[k]
    if risk_q is not None:
        pts["risk"], avail["risk"] = MAXPTS["risk"] * risk_q, MAXPTS["risk"]
    if model_pts is not None:
        pts["model"], avail["model"] = model_pts, MAXPTS["model"]
    tot = sum(avail.values())
    return {"points": pts, "available": avail, "score": 100 * sum(pts.values()) / tot if tot else 0.0,
            "data_quality": tot / 100.0}


def trade_filter(aligns, d, sc, vv, risk, ev, model_lean, plan):
    checks = []
    present = [k for k in DIRECTIONAL if aligns.get(k) is not None]
    agree = [k for k in present if aligns[k] * d >= 0.15]
    if model_lean is not None:
        present.append("model")
        if model_lean * d >= 0.05:
            agree.append("model")
    ok1 = len(agree) >= 4 and len(agree) >= 0.6 * len(present)
    checks.append(("Alag alag signals sahmat", ok1, f"{len(agree)}/{len(present)} signals direction sathe: {', '.join(agree) or 'koi nahi'}."))
    m, s = aligns.get("market"), aligns.get("market")
    ok2 = m is not None and m * d >= -0.1
    checks.append(("Market ane sector support", ok2, "Market/sector direction sathe chhe." if ok2 else "Market/sector direction ni virudh ke data nathi."))
    va = (vv or {}).get("align")
    brk = (vv or {}).get("breakout_volume_confirmed")
    ok3 = va is not None and (va * d >= 0.1 or bool(brk))
    checks.append(("Volume confirm kare", ok3, "Volume price ni sathe chhe." if ok3 else "Volume price ne support nathi karti."))
    ok4 = risk is not None and risk["rr_t1"] >= 1.5 - 1e-6 and risk["quality"] >= 0.5
    checks.append(("Risk-reward barabar", ok4, f"RR T1 {risk['rr_t1']:.1f}, T2 {risk['rr_t2']:.1f}, risk quality {risk['quality']:.2f}." if risk else "Risk data nathi."))
    ok5 = ev["level"] != "high"
    checks.append(("Mota event no risk nathi", ok5, "Nazdik ma earnings/event nathi." if ok5 else f"Earnings {ev['days']} divas ma - event risk."))
    return checks


def conclusion(score, d, passed, data_ok, cfg):
    if not data_ok:
        return "INSUFFICIENT DATA"
    if passed and score >= cfg.get("min_score", 60):
        strong = score >= cfg.get("strong_score", 72)
        if d == 1:
            return "STRONG BULLISH SETUP" if strong else "BULLISH SETUP"
        return "STRONG BEARISH SETUP" if strong else "BEARISH SETUP"
    return "NEUTRAL / WAIT"


# ---------------- full report ----------------
def build_report(ctx):
    now = ctx.get("now") or ist.now()
    cfg = ctx["cfg"]
    frames = dict(ctx["frames"])
    daily = frames.get("1d")
    if daily is None or len(daily) < 120 or frames.get("5m") is None:
        return {"conclusion": "INSUFFICIENT DATA", "signal": None, "score": None, "reasons": ["Candle data purato nathi."],
                "name": ctx["name"], "kind": ctx["kind"]}
    frames["1w"] = I.weekly(daily)
    sc = ctx["sc"]
    spot = sc["close"]
    tv = technical_view(frames, ctx.get("idx_daily"))
    vv = I.volume_view(daily, frames["5m"], ctx.get("delivery_pct"))
    mv = market_view(ctx.get("market"), ctx.get("sector"))
    atr_d = tv["ind"]["atr_d"]
    atr_pct = atr_d / spot * 100
    move5 = float((daily["close"].iloc[-1] / daily["close"].iloc[-6] - 1) * 100) if len(daily) > 6 else None
    nv = news_view(ctx.get("news_items"), ctx.get("news_score"), move5, atr_pct)
    fv = fund_view(ctx.get("fund"), ctx.get("fund_ext"), ctx.get("sector_name"))
    dv = derivatives_view(spot, ctx.get("chain"), ctx.get("fut"), daily, now)
    models = ctx.get("models") or {}
    pred = prediction_view(models.get("bundle"), models.get("row"), spot, tv["ind"]["sr"], atr_d)
    m_metrics = ((models.get("bundle") or {}).get(1) or {}).get("metrics") if models.get("bundle") else None

    aligns = {"technical": tv["align"], "volume": vv["align"] if vv else None, "news": nv["align"] if nv else None,
              "fundamental": fv["align"] if fv else None, "market": mv["align"] if mv else None,
              "derivatives": dv["align"] if dv else None}
    lean_all = None
    if pred:
        lean_all = float(np.mean([(pred[h]["p_bull"] - pred[h]["p_bear"]) for h in M.HORIZONS if h in pred]))
    direction = wavg([(MAXPTS[k], aligns[k]) for k in DIRECTIONAL] + [(5.0, _c(lean_all * 3) if lean_all is not None else None)])
    d = 1 if (direction or 0) >= 0 else -1
    side = "CALL" if d == 1 else "PUT"

    # news "already priced in" check
    if nv and move5 is not None:
        if np.sign(nv["score"]) == d and move5 * d > 2.0 * atr_pct:
            nv["priced_in"] = True
            aligns["news"] = nv["align"] * 0.4
        else:
            nv["priced_in"] = False

    plan = plan_for_side(sc, side, cfg["capital"], cfg["risk_pct"])
    ev = event_risk((ctx.get("fund_ext") or {}).get("next_earnings"), now.date())
    rk = risk_view(plan, daily, atr_d, ev, cfg)
    mp, mp_info = model_points(pred, m_metrics, d)
    sc100 = score_100(aligns, d, rk["quality"], mp)
    checks = trade_filter(aligns, d, sc, vv, rk, ev, mp_info["lean"] if mp_info else None, plan)
    present = sc100["available"]
    critical_ok = all(k in present for k in ("technical", "volume", "market"))
    data_ok = critical_ok and sc100["data_quality"] >= 0.70
    passed = all(ok for _, ok, _ in checks)
    concl = conclusion(sc100["score"], d, passed, data_ok, cfg)
    signal = {"STRONG BULLISH SETUP": "CALL", "BULLISH SETUP": "CALL", "STRONG BEARISH SETUP": "PUT", "BEARISH SETUP": "PUT"}.get(concl)

    sr = tv["ind"]["sr"]
    res_ = sr["resistance"][0] if sr["resistance"] else None
    sup_ = sr["support"][0] if sr["support"] else None
    d_ = (dv or {}).get("facts", {})
    levels = {"support": sup_, "resistance": res_, "pivot_levels": None, "oi_support": d_.get("support"),
              "oi_resistance": d_.get("resistance"), "max_pain": d_.get("max_pain"), "fib": tv["ind"]["fib"],
              "bull_invalidation": (pred or {}).get("bull_invalidation", (sup_ - 0.25 * atr_d) if sup_ else spot - 1.5 * atr_d),
              "bear_invalidation": (pred or {}).get("bear_invalidation", (res_ + 0.25 * atr_d) if res_ else spot + 1.5 * atr_d)}
    plan_bull = plan if d == 1 else plan_for_side(sc, "CALL", cfg["capital"], cfg["risk_pct"])
    plan_bear = plan if d == -1 else plan_for_side(sc, "PUT", cfg["capital"], cfg["risk_pct"])
    scen = {"bullish": {"trigger": f"Close/hold {res_:.2f} ni uper (volume 1.5x sathe) ke {sup_:.2f} par retest hold." if res_ and sup_ else "Resistance upar volume sathe breakout.",
                        "targets": [plan_bull["t1"], plan_bull["t2"]], "invalid_below": levels["bull_invalidation"],
                        "p_1d": pred[1]["p_bull"] if pred and 1 in pred else None, "p_5d": pred[5]["p_bull"] if pred and 5 in pred else None},
            "bearish": {"trigger": f"Close {sup_:.2f} ni niche (volume sathe) ke {res_:.2f} par rejection." if res_ and sup_ else "Support niche volume sathe breakdown.",
                        "targets": [plan_bear["t1"], plan_bear["t2"]], "invalid_above": levels["bear_invalidation"],
                        "p_1d": pred[1]["p_bear"] if pred and 1 in pred else None, "p_5d": pred[5]["p_bear"] if pred and 5 in pred else None}}
    last5 = frames["5m"].iloc[-1]
    rep = {
        "name": ctx["name"], "kind": ctx["kind"], "conclusion": concl, "signal": signal, "direction": d, "score": sc100["score"],
        "score_detail": sc100, "filter": checks, "filter_passed": passed, "data_ok": data_ok,
        "price": {"last": float(last5["close"]), "time": last5["ts"], "prev_close": float(daily["close"].iloc[-2]),
                  "sources": "Angel One SmartAPI (price/volume/OI), Yahoo Finance (global, fundamentals), NSE (FII/DII, delivery), Google News (headlines)"},
        "technical": tv, "volume": vv, "news": nv, "fundamental": fv, "market": mv, "derivatives": dv,
        "risk": rk, "plan": plan, "prediction": pred, "model": {"metrics": m_metrics, "points": mp_info, "regime": models.get("regime")},
        "levels": levels, "scenarios": scen, "aligns": aligns, "missing": [k for k in DIRECTIONAL if aligns.get(k) is None] + ([] if pred else ["model"]),
        "reasons": [t for _, ok, t in checks if not ok],
        "entry_conditions": {"long": ["5m/15m ma price VWAP ane EMA20 uparna", "Daily trend bearish na hoy", f"{res_:.2f} uper volume sathe breakout ke {sup_:.2f} par retest hold" if res_ and sup_ else "Resistance breakout/retest", "Market ane sector support kare"],
                             "short": ["5m/15m ma price VWAP ane EMA20 niche", "Daily trend bullish na hoy", f"{sup_:.2f} niche volume sathe breakdown ke {res_:.2f} par rejection" if res_ and sup_ else "Support breakdown/rejection", "Market ane sector support kare"]},
    }
    return rep
