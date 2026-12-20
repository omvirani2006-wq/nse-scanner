"""Deep per-idea report: history of the same signal, Monte Carlo scenarios, levels, option repricing.
All numbers are probabilities from past data - not predictions."""
import datetime as dt
import numpy as np
import pandas as pd
from engine import ema, rsi, atr, clip
import ist

RATE = 0.07


# ---------------- history of the same signal ----------------
def daily_score_series(df):
    """Vectorised twin of engine.score_daily (same rules, every day)."""
    c = df["close"]
    e20, e50 = ema(c, 20), ema(c, 50)
    trend = np.where((c > e20) & (e20 > e50), 35, np.where((c < e20) & (e20 < e50), -35, np.where(c > e20, 10, -10)))
    r = rsi(c)
    rs = np.where((r >= 55) & (r < 75), 20, np.where((r > 25) & (r <= 45), -20, 0))
    avgv = df["volume"].shift(1).rolling(20).mean()
    vr = df["volume"] / avgv
    up = df["close"] >= df["open"]
    vs = np.where(vr > 1.5, np.where(up, 20, -20), 0)
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    pos = ((df["close"] - df["low"]) / rng).fillna(0.5)
    ps = np.where(pos >= 0.7, 15, np.where(pos <= 0.3, -15, 0))
    mom = ((c / c.shift(5) - 1) * 300).clip(-10, 10).fillna(0)
    return pd.Series(np.clip(trend + rs + vs + ps + mom, -100, 100), index=df.index)


def backtest(df, side, t1_pct, sl_pct, thr=50, warmup=50):
    sign = 1 if side == "CALL" else -1
    s = daily_score_series(df).values
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    n_all = len(df)
    allidx = np.arange(warmup, n_all - 1)
    idx = allidx[(s[allidx] * sign) >= thr]

    def stats(ix):
        if len(ix) == 0:
            return None
        r1 = sign * (c[ix + 1] / c[ix] - 1)
        fav = (h[ix + 1] / c[ix] - 1) if sign == 1 else (1 - l[ix + 1] / c[ix])
        adv = (1 - l[ix + 1] / c[ix]) if sign == 1 else (h[ix + 1] / c[ix] - 1)
        wins, losses = r1[r1 > 0], r1[r1 <= 0]
        ix3 = ix[ix < n_all - 3]
        r3 = sign * (c[ix3 + 3] / c[ix3] - 1) if len(ix3) else np.array([])
        return {"n": int(len(ix)), "win_rate": float((r1 > 0).mean()), "avg_ret": float(r1.mean()),
                "median_ret": float(np.median(r1)),
                "avg_win": float(wins.mean()) if len(wins) else 0.0,
                "avg_loss": float(losses.mean()) if len(losses) else 0.0,
                "t1_touch": float((fav >= t1_pct).mean()), "sl_touch": float((adv >= sl_pct).mean()),
                "avg_ret_3d": float(r3.mean()) if len(r3) else None, "win_rate_3d": float((r3 > 0).mean()) if len(r3) else None}

    return {"signal": stats(idx), "baseline": stats(allidx), "days": int(n_all)}


# ---------------- Monte Carlo ----------------
def monte_carlo(entry, sl, t1, t2, side, sigma_d, drift_d, days, steps_per_day=75, n=4000, seed=7, df_t=4):
    rng = np.random.default_rng(seed)
    steps = days * steps_per_day
    z = rng.standard_t(df_t, size=(n, steps)) / np.sqrt(df_t / (df_t - 2))
    rets = drift_d / steps_per_day + (sigma_d / np.sqrt(steps_per_day)) * z
    paths = entry * np.exp(np.cumsum(rets, axis=1))
    sign = 1 if side == "CALL" else -1
    big = steps + 1

    def first(mask):
        return np.where(mask.any(axis=1), mask.argmax(axis=1), big)

    if sign == 1:
        i_sl, i_t1, i_t2 = first(paths <= sl), first(paths >= t1), first(paths >= t2)
    else:
        i_sl, i_t1, i_t2 = first(paths >= sl), first(paths <= t1), first(paths <= t2)
    risk = abs(entry - sl)
    r_t2 = abs(t2 - entry) / risk
    end_r = sign * (paths[:, -1] - entry) / risk
    pnl = np.where(i_t2 < i_sl, r_t2, np.where(i_sl < i_t2, -1.0, end_r))
    term = paths[:, -1]
    return {"p_t1": float((i_t1 < i_sl).mean()), "p_t2": float((i_t2 < i_sl).mean()),
            "p_sl": float((i_sl < i_t1).mean()), "p_none": float(((i_sl == big) & (i_t1 == big)).mean()),
            "ev_r": float(pnl.mean()), "p_profit_end": float((end_r > 0).mean()),
            "price_p5": float(np.percentile(term, 5)), "price_p50": float(np.percentile(term, 50)),
            "price_p95": float(np.percentile(term, 95)), "_term": term}


# ---------------- Black-Scholes (for option scenarios) ----------------
def _ndtr(x):
    x = np.asarray(x, float)
    t = 1 / (1 + 0.2316419 * np.abs(x))
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    cdf = 1 - np.exp(-x * x / 2) / np.sqrt(2 * np.pi) * poly
    return np.where(x >= 0, cdf, 1 - cdf)


def bs_price(S, K, T, sigma, call):
    S = np.asarray(S, float)
    T = max(T, 1e-8)
    d1 = (np.log(S / K) + (RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if call:
        return S * _ndtr(d1) - K * np.exp(-RATE * T) * _ndtr(d2)
    return K * np.exp(-RATE * T) * _ndtr(-d2) - S * _ndtr(-d1)


def implied_vol(price, S, K, T, call):
    lo, hi = 0.02, 4.0
    if price <= 0 or T <= 0:
        return None
    if float(bs_price(S, K, T, hi, call)) < price or float(bs_price(S, K, T, lo, call)) > price:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(bs_price(S, K, T, mid, call)) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _stats(a):
    return {"mean": float(np.mean(a)), "p_profit": float((a > 0).mean()), "p5": float(np.percentile(a, 5)),
            "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95))}


def option_report(opt, spot, now, mc_terms):
    call = opt.get("type", "CE") == "CE"
    exp = opt["expiry"]
    exp_dt = dt.datetime(exp.year, exp.month, exp.day, 15, 30, tzinfo=ist.IST)
    T = (exp_dt - now).total_seconds() / (365 * 86400)
    if T <= 0:
        return {"ok": False, "why": "Expiry nikli gai chhe."}
    K, prem, lot, lots = opt["strike"], opt["entry"], opt["lot"], max(opt.get("lots", 0), 1)
    iv = implied_vol(prem, spot, K, T, call)
    if iv is None:
        return {"ok": False, "why": "Premium par thi IV nathi nikdi (premium stale ke illiquid hoy shake)."}
    d = 1 / 365
    ds = spot * 0.001
    delta = float((bs_price(spot + ds, K, T, iv, call) - bs_price(spot - ds, K, T, iv, call)) / (2 * ds))
    theta = float(bs_price(spot, K, max(T - d, 1e-8), iv, call) - bs_price(spot, K, T, iv, call))
    moves = [-2, -1, -0.5, 0, 0.5, 1, 2]
    times = {"Atyare": 0, "+1 divas": 1, "+3 divas": 3}
    grid = []
    for m in moves:
        row = {"Underlying %": m}
        for lbl, days in times.items():
            px = bs_price(spot * (1 + m / 100), K, T - days * d, iv, call)
            row[lbl] = float((px - prem) * lot * lots)
        grid.append(row)
    lo_, hi_ = spot * 0.85, spot * 1.15
    for _ in range(60):
        mid = (lo_ + hi_) / 2
        v = float(bs_price(mid, K, T - d, iv, call))
        if (v < prem) == call:
            lo_ = mid
        else:
            hi_ = mid
    be = (lo_ + hi_) / 2
    be_move = (be / spot - 1) * 100 * (1 if call else -1)
    mc = {}
    for key, term in mc_terms.items():
        px = bs_price(term, K, T - d, iv, call)
        mc[key] = _stats((px - prem) * lot * lots)
    return {"ok": True, "iv": iv * 100, "delta": delta, "theta_day": theta * lot * lots,
            "theta_pct": theta / prem * 100, "breakeven_move_1d": be_move, "grid": grid, "mc": mc,
            "days_to_expiry": T * 365}


# ---------------- levels ----------------
def levels(daily, entry, now_date, chain=None):
    d = daily
    last_date = d["ts"].iloc[-1].date()
    ref = d.iloc[-2] if (last_date >= now_date and len(d) > 2) else d.iloc[-1]
    H, L, C = float(ref["high"]), float(ref["low"]), float(ref["close"])
    P = (H + L + C) / 3
    cand = {"Pivot R1": 2 * P - L, "Pivot R2": P + (H - L), "Pichla din high": H,
            "20d high": float(d["high"].iloc[-20:].max()), "52w high": float(d["high"].iloc[-250:].max()),
            "Pivot S1": 2 * P - H, "Pivot S2": P - (H - L), "Pichla din low": L,
            "20d low": float(d["low"].iloc[-20:].min()), "52w low": float(d["low"].iloc[-250:].min())}
    if chain:
        cand["OI resistance"], cand["OI support"] = float(chain["resistance"]), float(chain["support"])
    res = {k: v for k, v in cand.items() if v > entry * 1.0005}
    sup = {k: v for k, v in cand.items() if v < entry * 0.9995}
    nr = min(res.items(), key=lambda kv: kv[1]) if res else None
    ns = max(sup.items(), key=lambda kv: kv[1]) if sup else None
    return {"pivot": P, "nearest_res": nr, "nearest_sup": ns, "atr_d": float(atr(d).iloc[-1]),
            "all": dict(sorted(cand.items(), key=lambda kv: kv[1]))}


# ---------------- verdict ----------------
def verdict(checks):
    bad = sum(1 for _, s, _ in checks if s == "bad")
    warn = sum(1 for _, s, _ in checks if s == "warn")
    if bad:
        return "SKIP"
    return "GO" if warn <= 1 else "WAIT"


def deep_report(side, plan, sc, daily, opt, chain, final, min_score, news_score=None, now=None):
    now = now or ist.now()
    entry, sl, t1, t2 = plan["entry"], plan["sl"], plan["t1"], plan["t2"]
    sign = 1 if side == "CALL" else -1
    t1_pct, sl_pct = abs(t1 - entry) / entry, abs(entry - sl) / entry
    rep = {"side": side, "notes": []}
    if daily is None or len(daily) < 120:
        return {"verdict": "WAIT", "checks": [("History", "warn", "Lamba daily data nathi malyo - analysis adhuro chhe.")],
                "side": side, "notes": []}
    bt = backtest(daily, side, t1_pct, sl_pct)
    rep["hist"] = bt
    sig = bt["signal"]
    lr = np.log(daily["close"]).diff().dropna()
    sigma_d = float(lr.iloc[-30:].std())
    edge = 0.0
    if sig and sig["n"] >= 15:
        edge = 0.5 * sig["avg_ret"]          # shrink historical edge by half
    rep["sigma_d"] = sigma_d
    mc, terms = {}, {}
    for key, days, drift in (("neutral1", 1, 0.0), ("edge1", 1, sign * edge),
                             ("neutral3", 3, 0.0), ("edge3", 3, sign * edge)):
        out = monte_carlo(entry, sl, t1, t2, side, sigma_d, drift, days)
        terms[key] = out.pop("_term")
        mc[key] = out
    rep["mc"] = mc
    rep["levels"] = lv = levels(daily, entry, now.date(), chain)
    rep["option"] = None
    if opt and opt.get("lots", 0) > 0:
        rep["option"] = option_report(opt, sc["close"], now, {"neutral1": terms["neutral1"], "edge1": terms["edge1"]})

    checks = []
    checks.append(("Score", "ok" if final * sign >= min_score else "warn",
                   f"Final score {final:+d} (minimum {min_score})."))
    if not sig or sig["n"] < 15:
        checks.append(("History", "warn", f"Aa jeva signal na past ma ocha namuna (n={sig['n'] if sig else 0}) - bharoso ocho."))
    elif sig["avg_ret"] <= 0:
        checks.append(("History", "bad", f"Aa stock ma aava signal pachhi bija divase average {sig['avg_ret']*100:+.2f}% (n={sig['n']}) - past ma edge nathi."))
    elif sig["win_rate"] < 0.5 or sig["avg_ret"] < 0.001:
        checks.append(("History", "warn", f"Edge nabalo: win rate {sig['win_rate']*100:.0f}%, average {sig['avg_ret']*100:+.2f}% (n={sig['n']})."))
    else:
        checks.append(("History", "ok", f"Past ma {sig['n']} var aavu signal: win rate {sig['win_rate']*100:.0f}%, average {sig['avg_ret']*100:+.2f}%."))
    e1 = mc["edge1"]
    if e1["ev_r"] <= 0:
        checks.append(("Scenario", "bad", f"Signal-edge scenario ma expected result {e1['ev_r']:+.2f}R (negative)."))
    elif e1["p_sl"] > 0.6:
        checks.append(("Scenario", "warn", f"SL pehla aavvani sambhavna {e1['p_sl']*100:.0f}% chhe."))
    else:
        checks.append(("Scenario", "ok", f"1 session: T1 pehla {e1['p_t1']*100:.0f}%, SL pehla {e1['p_sl']*100:.0f}%, expected {e1['ev_r']:+.2f}R."))
    near = lv["nearest_res"] if side == "CALL" else lv["nearest_sup"]
    tgt = t2
    if near and ((side == "CALL" and near[1] < tgt) or (side == "PUT" and near[1] > tgt)):
        checks.append(("Levels", "warn", f"T2 pehla {near[0]} ({near[1]:.2f}) aave chhe - tya rukavat thai shake."))
    else:
        checks.append(("Levels", "ok", "T2 sudhi koi mota level nathi dekhata."))
    o = rep["option"]
    if opt and opt.get("lots", 0) > 0:
        if not o or not o.get("ok"):
            checks.append(("Option", "warn", (o or {}).get("why", "Option analysis na thayo.")))
        else:
            atr_pct = lv["atr_d"] / entry * 100
            be = o["breakeven_move_1d"]
            if be > 1.5 * atr_pct:
                checks.append(("Option", "bad", f"Kal sudhi breakeven mate {be:.2f}% move joiye, daily ATR {atr_pct:.2f}% - theta bhari padse."))
            elif be > atr_pct:
                checks.append(("Option", "warn", f"Breakeven move {be:.2f}% (daily ATR {atr_pct:.2f}%)."))
            else:
                checks.append(("Option", "ok", f"Breakeven move {be:.2f}% (daily ATR {atr_pct:.2f}%), theta {o['theta_pct']:.1f}%/divas."))
        if opt.get("oi", 1) < 500 or opt.get("vol", 1) <= 0:
            checks.append(("Liquidity", "warn", f"Option liquidity ochi (OI {opt.get('oi', 0):.0f}, volume {opt.get('vol', 0):.0f}) - spread vadhu hoy shake."))
    if news_score is not None and news_score * sign < -30:
        checks.append(("News", "warn", f"News sentiment ({news_score:+d}) idea ni opposite chhe."))
    rep["checks"] = checks
    rep["verdict"] = verdict(checks)
    rep["notes"].append("Aa past data par aadharit probability chhe, future ni guarantee nathi. Costs/slippage ganya nathi.")
    return rep
