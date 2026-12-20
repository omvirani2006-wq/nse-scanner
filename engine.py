"""Scoring engine - pure pandas/numpy (no network). Rule-based, NOT a profit guarantee."""
import numpy as np
import pandas as pd


def to_df(rows):
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c])
    return df.sort_values("ts").reset_index(drop=True)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def vwap_today(df):
    last = df[df["ts"].dt.date == df["ts"].dt.date.iloc[-1]]
    tp = (last["high"] + last["low"] + last["close"]) / 3
    vol = last["volume"].sum()
    if vol <= 0:
        return float(last["close"].iloc[-1])
    return float((tp * last["volume"]).sum() / vol)


def score_symbol(intra, daily):
    """Returns dict(score -100..+100, reasons, close, atr5) or None if not enough data."""
    if intra is None or daily is None or len(intra) < 30 or len(daily) < 30:
        return None
    s, reasons = 0, []
    c = float(intra["close"].iloc[-1])

    d = daily["close"]
    e20, e50, dc = float(ema(d, 20).iloc[-1]), float(ema(d, 50).iloc[-1]), float(d.iloc[-1])
    if dc > e20 > e50:
        s += 35; reasons.append("Daily trend UP (price > EMA20 > EMA50)")
    elif dc < e20 < e50:
        s -= 35; reasons.append("Daily trend DOWN (price < EMA20 < EMA50)")
    elif dc > e20:
        s += 10; reasons.append("Daily price above EMA20")
    else:
        s -= 10; reasons.append("Daily price below EMA20")

    vw = vwap_today(intra)
    if c > vw:
        s += 25; reasons.append("Price above today's VWAP")
    else:
        s -= 25; reasons.append("Price below today's VWAP")

    if float(ema(intra["close"], 9).iloc[-1]) > float(ema(intra["close"], 21).iloc[-1]):
        s += 15; reasons.append("5m EMA9 > EMA21")
    else:
        s -= 15; reasons.append("5m EMA9 < EMA21")

    r = float(rsi(intra["close"]).iloc[-1])
    if 55 <= r < 75:
        s += 15; reasons.append(f"RSI {r:.0f} (bullish momentum)")
    elif 25 < r <= 45:
        s -= 15; reasons.append(f"RSI {r:.0f} (bearish momentum)")
    elif r >= 75:
        reasons.append(f"RSI {r:.0f} overbought - no points")
    elif r <= 25:
        reasons.append(f"RSI {r:.0f} oversold - no points")

    avg_vol = float(intra["volume"].iloc[-21:-1].mean())
    if avg_vol > 0 and float(intra["volume"].iloc[-1]) / avg_vol > 1.5:
        up = intra["close"].iloc[-1] >= intra["open"].iloc[-1]
        s += 10 if up else -10
        reasons.append("Volume surge on " + ("green" if up else "red") + " candle")

    return {"score": int(max(-100, min(100, s))), "reasons": reasons,
            "close": c, "atr5": float(atr(intra).iloc[-1])}


def market_bias(sc):
    if sc is None:
        return "UNKNOWN", 0
    v = sc["score"]
    return ("BULLISH" if v >= 30 else "BEARISH" if v <= -30 else "NEUTRAL"), v


def score_daily(daily):
    """Fast first-pass score from daily candles only (1 API call per stock)."""
    if daily is None or len(daily) < 30:
        return None
    d = daily["close"]
    c, prev = float(d.iloc[-1]), float(d.iloc[-2])
    e20, e50 = float(ema(d, 20).iloc[-1]), float(ema(d, 50).iloc[-1])
    s = 0
    if c > e20 > e50:
        s += 35
    elif c < e20 < e50:
        s -= 35
    elif c > e20:
        s += 10
    else:
        s -= 10
    r = float(rsi(d).iloc[-1])
    if 55 <= r < 75:
        s += 20
    elif 25 < r <= 45:
        s -= 20
    last = daily.iloc[-1]
    avgv = float(daily["volume"].iloc[-21:-1].mean())
    vr = float(last["volume"]) / avgv if avgv > 0 else 1.0
    if vr > 1.5:
        s += 20 if last["close"] >= last["open"] else -20
    rng = float(last["high"] - last["low"])
    pos = float(last["close"] - last["low"]) / rng if rng > 0 else 0.5
    s += 15 if pos >= 0.7 else (-15 if pos <= 0.3 else 0)
    if len(d) >= 6:
        s += max(-10, min(10, (c / float(d.iloc[-6]) - 1) * 100 * 3))
    return {"score": int(max(-100, min(100, s))), "close": c, "chg": (c / prev - 1) * 100,
            "vol_ratio": vr, "rsi": r, "above20": bool(c > e20)}


WEIGHTS = {"technical": 0.45, "market": 0.20, "sector": 0.10, "options": 0.10, "news": 0.10, "fundamental": 0.05}


def wavg(pairs):
    """pairs = [(weight, value_or_None)] -> weighted average over available values, or None."""
    av = [(w, v) for w, v in pairs if v is not None]
    tw = sum(w for w, _ in av)
    return None if tw == 0 else sum(w * v for w, v in av) / tw


def clip(x, lo=-100, hi=100):
    return max(lo, min(hi, x))


def composite(parts):
    """parts: name -> score (-100..100) or None. Missing data is ignored, not treated as 0."""
    v = wavg([(WEIGHTS[k], s) for k, s in parts.items()])
    return 0 if v is None else int(round(v))


def make_plan(sc, final, mkt, capital, risk_pct, min_score=45):
    """CALL / PUT / NO TRADE on the underlying stock, from the composite score."""
    tech, c = sc["score"], sc["close"]
    risk = max(3 * sc["atr5"], c * 0.003)  # SL distance, at least 0.3%
    if final >= min_score and tech >= 20 and mkt > -40:
        side = "CALL"
    elif final <= -min_score and tech <= -20 and mkt < 40:
        side = "PUT"
    else:
        return {"signal": "NO TRADE", "note": "Composite score weak, technical sathe match nathi, ke market opposite chhe."}
    sign = 1 if side == "CALL" else -1
    max_risk = capital * risk_pct / 100
    qty = int(max_risk // risk)
    return {"signal": side, "entry": c, "sl": c - sign * risk, "t1": c + sign * risk * 1.5,
            "t2": c + sign * risk * 2.5, "risk_per_share": risk, "qty_equiv": qty,
            "max_loss": qty * risk, "gain_t2": qty * risk * 2.5, "max_risk": max_risk}


def plan_for_side(sc, side, capital, risk_pct):
    """Entry/SL/targets for an already-decided side (CALL = bullish, PUT = bearish)."""
    c = sc["close"]
    risk = max(3 * sc["atr5"], c * 0.003)
    sign = 1 if side == "CALL" else -1
    max_risk = capital * risk_pct / 100
    qty = int(max_risk // risk)
    return {"signal": side, "entry": c, "sl": c - sign * risk, "t1": c + sign * risk * 1.5,
            "t2": c + sign * risk * 2.5, "risk_per_share": risk, "qty_equiv": qty,
            "max_loss": qty * risk, "gain_t2": qty * risk * 2.5, "max_risk": max_risk}
