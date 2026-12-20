"""Technical, pattern and volume indicators. Pure pandas/numpy. df columns: ts, open, high, low, close, volume."""
import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n, min_periods=max(2, n // 2)).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=max(2, n // 3)).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def macd(c, fast=12, slow=26, sig=9):
    m = ema(c, fast) - ema(c, slow)
    s = m.ewm(span=sig, adjust=False).mean()
    return m, s, m - s


def tr(df):
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return tr(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n).replace(0, np.nan)
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0), pdi.fillna(0), mdi.fillna(0)


def supertrend(df, n=10, mult=3.0):
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    a = atr(df, n).bfill().values
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fub, flb, d = ub.copy(), lb.copy(), np.ones(len(df))
    for i in range(1, len(df)):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if d[i - 1] == -1 and c[i] > fub[i - 1]:
            d[i] = 1
        elif d[i - 1] == 1 and c[i] < flb[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
    return pd.Series(np.where(d == 1, flb, fub), index=df.index), pd.Series(d, index=df.index)


def bollinger(c, n=20, k=2.0):
    mid = sma(c, n)
    sd = c.rolling(n, min_periods=max(2, n // 2)).std()
    up, lo = mid + k * sd, mid - k * sd
    return mid, up, lo, (c - lo) / (up - lo).replace(0, np.nan), (up - lo) / mid


def vwap_session(df):
    """VWAP of the latest session in an intraday frame."""
    last = df[df["ts"].dt.date == df["ts"].dt.date.iloc[-1]]
    v = last["volume"].sum()
    tp = (last["high"] + last["low"] + last["close"]) / 3
    return float((tp * last["volume"]).sum() / v) if v > 0 else float(last["close"].iloc[-1])


def swing_points(df, k=3):
    h, l = df["high"].values, df["low"].values
    hi, lo = [], []
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max():
            hi.append(i)
        if l[i] == l[i - k:i + k + 1].min():
            lo.append(i)
    return hi, lo


def structure(df, k=3):
    hi, lo = swing_points(df.tail(150).reset_index(drop=True), k)
    t = df.tail(150).reset_index(drop=True)
    if len(hi) < 2 or len(lo) < 2:
        return "mixed"
    hh = t["high"].iloc[hi[-1]] > t["high"].iloc[hi[-2]]
    hl = t["low"].iloc[lo[-1]] > t["low"].iloc[lo[-2]]
    if hh and hl:
        return "HH-HL"
    if (not hh) and (not hl):
        return "LH-LL"
    return "mixed"


def fib_levels(df, lookback=60):
    t = df.tail(lookback).reset_index(drop=True)
    ih, il = int(t["high"].values.argmax()), int(t["low"].values.argmin())
    hi, lo = float(t["high"].iloc[ih]), float(t["low"].iloc[il])
    rng = hi - lo
    if rng <= 0:
        return None
    ratios = (0.236, 0.382, 0.5, 0.618, 0.786)
    if il > ih:   # downswing, retracement measured up from the low
        lv = {f"{r:g}": lo + r * rng for r in ratios}
        kind = "downswing"
    else:         # upswing, retracement measured down from the high
        lv = {f"{r:g}": hi - r * rng for r in ratios}
        kind = "upswing"
    return {"high": hi, "low": lo, "kind": kind, "levels": lv}


def sr_levels(df, lookback=120, k=3, tol_atr=0.5):
    t = df.tail(lookback).reset_index(drop=True)
    a = float(atr(df).iloc[-1])
    hi, lo = swing_points(t, k)
    pts = [float(t["high"].iloc[i]) for i in hi] + [float(t["low"].iloc[i]) for i in lo]
    pts.sort()
    clusters = []
    for p in pts:
        if clusters and abs(p - np.mean(clusters[-1])) <= tol_atr * a:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    c = float(df["close"].iloc[-1])
    levels = sorted([(float(np.mean(x)), len(x)) for x in clusters])
    res = [l for l in levels if l[0] > c]
    sup = [l for l in levels if l[0] < c]
    return {"support": sup[-1] if sup else None, "resistance": res[0] if res else None, "all": levels}


def patterns(df):
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    a = float(atr(df).iloc[-1])
    out = {"breakout": False, "breakdown": False, "retest_up": False, "retest_down": False,
           "double_top": False, "double_bottom": False, "structure": structure(df)}
    if len(df) < 30:
        return out
    hh20 = pd.Series(h).shift(1).rolling(20).max().values
    ll20 = pd.Series(l).shift(1).rolling(20).min().values
    out["breakout"] = bool(c[-1] > hh20[-1])
    out["breakdown"] = bool(c[-1] < ll20[-1])
    for j in range(len(c) - 8, len(c) - 1):          # broke out recently, now retesting the level
        if j > 20 and c[j] > hh20[j] and c[j - 1] <= hh20[j - 1]:
            lvl = hh20[j]
            if l[j + 1:].min() <= lvl + 0.3 * a and c[-1] > lvl:
                out["retest_up"] = True
        if j > 20 and c[j] < ll20[j] and c[j - 1] >= ll20[j - 1]:
            lvl = ll20[j]
            if h[j + 1:].max() >= lvl - 0.3 * a and c[-1] < lvl:
                out["retest_down"] = True
    t = df.tail(60).reset_index(drop=True)
    hi, lo = swing_points(t, 3)
    if len(hi) >= 2 and hi[-1] - hi[-2] >= 5:
        a1, a2 = t["high"].iloc[hi[-2]], t["high"].iloc[hi[-1]]
        if abs(a1 - a2) / a1 < 0.007 and c[-1] < max(a1, a2) * 0.995:
            out["double_top"] = True
    if len(lo) >= 2 and lo[-1] - lo[-2] >= 5:
        b1, b2 = t["low"].iloc[lo[-2]], t["low"].iloc[lo[-1]]
        if abs(b1 - b2) / b1 < 0.007 and c[-1] > min(b1, b2) * 1.005:
            out["double_bottom"] = True
    return out


def trend_state(df, intraday=False):
    """Signed trend score in [-1, 1] with label, from EMA stack, MACD, Supertrend, RSI, ADX."""
    if df is None or len(df) < 30:
        return None
    c = df["close"]
    e9, e20, e50 = ema(c, 9), ema(c, 20), ema(c, 50)
    m, s, hist = macd(c)
    st_line, st_dir = supertrend(df)
    r = float(rsi(c).iloc[-1])
    ad, pdi, mdi = adx(df)
    stack = 1.0 if e9.iloc[-1] > e20.iloc[-1] > e50.iloc[-1] else (-1.0 if e9.iloc[-1] < e20.iloc[-1] < e50.iloc[-1] else 0.3 * np.sign(e20.iloc[-1] - e50.iloc[-1]))
    parts = [stack, float(np.sign(c.iloc[-1] - e20.iloc[-1])), float(np.sign(hist.iloc[-1])),
             float(st_dir.iloc[-1]), float(np.clip((r - 50) / 25, -1, 1))]
    if intraday:
        parts.append(float(np.sign(c.iloc[-1] - vwap_session(df))))
    score = float(np.mean(parts))
    label = "BULLISH" if score > 0.35 else "BEARISH" if score < -0.35 else "SIDEWAYS"
    if float(ad.iloc[-1]) < 18 and abs(score) < 0.6:
        label = "SIDEWAYS"
    return {"score": score, "label": label, "rsi": r, "adx": float(ad.iloc[-1]), "supertrend": int(st_dir.iloc[-1]),
            "macd_hist": float(hist.iloc[-1]), "ema9": float(e9.iloc[-1]), "ema20": float(e20.iloc[-1]), "ema50": float(e50.iloc[-1])}


def weekly(daily):
    d = daily.set_index("ts")
    w = d.resample("W").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return w.reset_index()


# ---------------- volume ----------------
def obv(df):
    return (np.sign(df["close"].diff().fillna(0)) * df["volume"]).cumsum()


def ad_line(df):
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    mfm = (((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng).fillna(0)
    return (mfm * df["volume"]).cumsum(), mfm


def cmf(df, n=20):
    _, mfm = ad_line(df)
    return (mfm * df["volume"]).rolling(n).sum() / df["volume"].rolling(n).sum().replace(0, np.nan)


def rvol_intraday(df5):
    """Volume so far today vs the average of previous sessions at the same time of day."""
    d = df5["ts"].dt.date
    days = sorted(d.unique())
    if len(days) < 3:
        return None
    today = df5[d == days[-1]]
    k = len(today)
    prev = []
    for day in days[:-1]:
        x = df5[d == day]
        if len(x) >= k:
            prev.append(x["volume"].iloc[:k].sum())
    if not prev or np.mean(prev) <= 0:
        return None
    return float(today["volume"].sum() / np.mean(prev))


def volume_view(daily, df5=None, delivery_pct=None):
    """Returns dict with alignment in [-1,1] (bullish +) and the facts behind it."""
    if daily is None or len(daily) < 30:
        return None
    v, c = daily["volume"], daily["close"]
    avg20 = float(v.iloc[-21:-1].mean())
    vr = float(v.iloc[-1] / avg20) if avg20 > 0 else 1.0
    z = float((v.iloc[-1] - v.iloc[-61:-1].mean()) / (v.iloc[-61:-1].std() + 1e-9)) if len(v) > 61 else 0.0
    rv = rvol_intraday(df5) if df5 is not None else None
    last_up = bool(daily["close"].iloc[-1] >= daily["open"].iloc[-1])
    o, a_line, cm = obv(daily), ad_line(daily)[0], cmf(daily)
    slope = lambda s: float(np.sign(s.iloc[-1] - s.iloc[-20]))
    obv_s, ad_s, cmf_v = slope(o), slope(a_line), float(cm.iloc[-1]) if not np.isnan(cm.iloc[-1]) else 0.0
    pat = patterns(daily)
    brk_conf = None
    if pat["breakout"] or pat["breakdown"]:
        brk_conf = bool((rv or vr) >= 1.5)
    # price-volume divergence
    hi20 = float(daily["high"].iloc[-21:-1].max())
    lo20 = float(daily["low"].iloc[-21:-1].min())
    v5, v20 = float(v.iloc[-5:].mean()), avg20
    bear_div = bool(c.iloc[-1] >= hi20 * 0.995 and v5 < 0.8 * v20)
    bull_div = bool(c.iloc[-1] <= lo20 * 1.005 and v5 < 0.8 * v20)
    s = 0.4 * np.mean([obv_s, ad_s, float(np.clip(cmf_v * 4, -1, 1))])
    eff = rv if rv is not None else vr
    s += 0.3 * (1 if last_up else -1) * float(np.clip((eff - 1) , -1, 1)) if eff > 1.0 else 0.0
    if brk_conf is not None:
        s += 0.2 * (1 if pat["breakout"] else -1) * (1 if brk_conf else -0.5)
    s += 0.1 * (-1 if bear_div else 1 if bull_div else 0)
    if delivery_pct is not None:
        s += 0.1 * (1 if last_up else -1) * float(np.clip((delivery_pct - 45) / 25, -1, 1))
    return {"align": float(np.clip(s, -1, 1)), "vol_vs_avg20": vr, "rvol_intraday": rv, "zscore": z, "unusual": bool(abs(z) > 2),
            "obv_slope": obv_s, "ad_slope": ad_s, "cmf": cmf_v, "breakout_volume_confirmed": brk_conf,
            "bearish_divergence": bear_div, "bullish_divergence": bull_div, "delivery_pct": delivery_pct,
            "last_candle": "green" if last_up else "red"}


def relative_strength(stock_close, index_close, n=20):
    if len(stock_close) <= n or len(index_close) <= n:
        return None
    return float((stock_close.iloc[-1] / stock_close.iloc[-1 - n] - 1) * 100 - (index_close.iloc[-1] / index_close.iloc[-1 - n] - 1) * 100)
