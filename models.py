"""Research models: pooled across all F&O stocks, walk-forward validated, calibrated, ensembled.
Models: Random Forest, XGBoost, LightGBM, MLP neural net (LSTM substitute) and an AR/EWMA statistical model."""
import time
import numpy as np
import pandas as pd
import indicators as I
from analysis import _ndtr

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    HAVE_SK = True
except Exception:  # pragma: no cover
    HAVE_SK = False
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:  # pragma: no cover
    HAVE_XGB = False
try:
    from lightgbm import LGBMClassifier
    HAVE_LGB = True
except Exception:  # pragma: no cover
    HAVE_LGB = False

HORIZONS = (1, 2, 5)
CACHE = {}   # (date, profile) -> trained bundle info; models are trained once per trading day
PROFILES = {
    "fast": {"rf": 40, "xgb": 60, "lgb": 60, "mlp": (16, 8), "mlp_iter": 40, "cap": 25000, "starts": (0.62, 0.81)},
    "full": {"rf": 100, "xgb": 150, "lgb": 150, "mlp": (32, 16), "mlp_iter": 120, "cap": 60000, "starts": (0.60, 0.73, 0.86)},
}
COST = 0.001                      # round-trip brokerage + slippage assumption (0.10%)
FEATURES = ["r1", "r2", "r5", "r10", "r20", "rsi", "macd", "adx", "di_diff", "pctb", "bbw", "atr_pct", "d_ema20",
            "d_ema50", "d_ema100", "vol_ratio", "vol_z", "cmf", "obv_slope", "cpos", "gap", "sigma20",
            "idx_r1", "idx_r5", "idx_trend", "idx_vol_pct", "rs5", "rs20"]


def available():
    return {"RandomForest": HAVE_SK, "XGBoost": HAVE_XGB, "LightGBM": HAVE_LGB,
            "MLP (neural net)": HAVE_SK, "AR-EWMA (statistical)": True}


# ---------------- features ----------------
def index_features(idx_df):
    c = idx_df["close"]
    dates = idx_df["ts"].dt.date.values
    out = pd.DataFrame({"idx_r1": c.pct_change().values, "idx_r5": c.pct_change(5).values,
                        "idx_r20": c.pct_change(20).values}, index=dates)
    e50 = I.ema(c, 50)
    slope = ((e50 - e50.shift(10)) / e50.shift(10)).values
    trend = np.where((c.values > e50.values) & (slope > 0.003), 1, np.where((c.values < e50.values) & (slope < -0.003), -1, 0))
    pct = (I.atr(idx_df) / c).rolling(250, min_periods=60).rank(pct=True).fillna(0.5).values
    out["idx_trend"], out["idx_vol_pct"] = trend, pct
    out["regime"] = [f"{['Downtrend', 'Sideways', 'Uptrend'][t + 1]} / {'High vol' if p > 0.7 else 'Low vol' if p < 0.3 else 'Normal vol'}"
                     for t, p in zip(trend, pct)]
    return out[~out.index.duplicated(keep="last")]


def stock_features(df, idxf):
    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]
    f = pd.DataFrame(index=df.index)
    for n in (1, 2, 5, 10, 20):
        f[f"r{n}"] = c.pct_change(n)
    f["rsi"] = I.rsi(c) / 100
    f["macd"] = I.macd(c)[2] / c
    ad, pdi, mdi = I.adx(df)
    f["adx"], f["di_diff"] = ad / 100, (pdi - mdi) / 100
    _, _, _, pb, bw = I.bollinger(c)
    f["pctb"], f["bbw"] = pb, bw
    a = I.atr(df)
    f["atr_pct"] = a / c
    for n in (20, 50, 100):
        f[f"d_ema{n}"] = (c - I.ema(c, n)) / a
    f["vol_ratio"] = (v / v.shift(1).rolling(20).mean()).clip(0, 10)
    f["vol_z"] = ((v - v.shift(1).rolling(60).mean()) / (v.shift(1).rolling(60).std() + 1e-9)).clip(-5, 5)
    f["cmf"] = I.cmf(df)
    ob = I.obv(df)
    f["obv_slope"] = ((ob - ob.shift(10)) / (v.rolling(10).sum() + 1)).clip(-1, 1)
    f["cpos"] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f["gap"] = o / c.shift() - 1
    lr = np.log(c).diff()
    f["sigma20"] = lr.rolling(20).std()
    dates = df["ts"].dt.date.values
    for col in ("idx_r1", "idx_r5", "idx_r20", "idx_trend", "idx_vol_pct", "regime"):
        f[col] = idxf[col].reindex(dates).values
    f["rs5"], f["rs20"] = f["r5"] - f["idx_r5"], f["r20"] - f["idx_r20"]
    f["date"], f["close"] = dates, c.values
    for hz in HORIZONS:
        ret = c.shift(-hz) / c - 1
        thr = 0.5 * f["sigma20"] * np.sqrt(hz)
        f[f"ret{hz}"] = ret
        f[f"y{hz}"] = np.where(ret.isna() | thr.isna(), np.nan, np.where(ret > thr, 2, np.where(ret < -thr, 0, 1)))
    return f


def build_panel(daily_map, idx_df, rows_per_stock=420):
    idxf = index_features(idx_df)
    frames = []
    for name, df in daily_map.items():
        if df is None or len(df) < 160:
            continue
        f = stock_features(df, idxf).tail(rows_per_stock)
        f["stock"] = name
        frames.append(f)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


# ---------------- model zoo ----------------
def _make(name, pf):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=pf["rf"], max_depth=7, min_samples_leaf=80, max_samples=0.25,
                                      n_jobs=2, random_state=0)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=pf["xgb"], max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=2, objective="multi:softprob", verbosity=0, random_state=0)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=pf["lgb"], num_leaves=8, learning_rate=0.1, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, min_child_samples=100, verbose=-1, n_jobs=2, random_state=0)
    if name == "MLP (neural net)":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=pf["mlp"], max_iter=pf["mlp_iter"],
                                                             early_stopping=True, random_state=0))
    raise KeyError(name)


def _align(proba, classes):
    out = np.zeros((proba.shape[0], 3))
    for j, cl in enumerate(classes):
        out[:, int(cl)] = proba[:, j]
    return out


class ArEwma:
    """Statistical time-series model: AR(1) drift on returns + EWMA/rolling volatility -> normal class probabilities."""
    def __init__(self, h):
        self.h, self.phi = h, 0.0

    def fit(self, X, y=None):
        # pooled AR(1) coefficient between r1 and the next-session return stored in ret1 when available
        if "ret1" in X:
            m = ~np.isnan(X["ret1"].values) & ~np.isnan(X["r1"].values)
            if m.sum() > 100:
                self.phi = float(np.clip(np.polyfit(X["r1"].values[m], X["ret1"].values[m], 1)[0], -0.3, 0.3))
        return self

    def predict_proba(self, X):
        sig = X["sigma20"].fillna(X["sigma20"].median()).clip(lower=1e-4).values
        z = (self.h * self.phi * X["r1"].fillna(0).values) / (sig * np.sqrt(self.h))
        p_up = 1 - _ndtr(0.5 - z)
        p_dn = _ndtr(-0.5 - z)
        return np.column_stack([p_dn, np.clip(1 - p_up - p_dn, 0, 1), p_up])


def _fit_predict(name, Xtr, ytr, Xte, h, pf=None):
    pf = pf or PROFILES["fast"]
    cap = pf["cap"]
    if len(Xtr) > cap:
        s = Xtr.sample(cap, random_state=0).index
        Xtr, ytr = Xtr.loc[s], ytr.loc[s]
    if name == "AR-EWMA (statistical)":
        m = ArEwma(h).fit(Xtr)
        return m, m.predict_proba(Xte)
    X = Xtr[FEATURES].fillna(0).values.astype("float32")
    if len(set(ytr.values)) < 3:
        prior = np.array([(ytr == k).mean() for k in range(3)])
        return None, np.tile(prior, (len(Xte), 1))
    m = _make(name, pf)
    m.fit(X, ytr.astype(int).values)
    return m, _align(m.predict_proba(Xte[FEATURES].fillna(0).values.astype("float32")), m.classes_)


def _calibrate(raw, cals):
    if not cals:
        return raw
    out = np.column_stack([cals[k].predict(raw[:, k]) for k in range(3)])
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / s, raw)


def _fit_cals(raw, y):
    if not HAVE_SK or len(y) < 300:
        return None
    cals = {}
    for k in range(3):
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
        ir.fit(raw[:, k], (y == k).astype(float))
        cals[k] = ir
    return cals


# ---------------- metrics / backtest ----------------
def _ece(p, hit, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    tot, n = 0.0, len(p)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.sum():
            tot += m.sum() / n * abs(p[m].mean() - hit[m].mean())
    return float(tot)


def oos_metrics(oos, thr_p=0.42, thr_gap=0.10):
    o = oos.dropna(subset=["y", "ret"])
    if len(o) < 200:
        return None
    y = o["y"].values.astype(int)
    P = o[["p_dn", "p_sd", "p_up"]].values
    prior = np.array([(y == k).mean() for k in range(3)])
    ll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))))
    ll0 = float(-np.mean(np.log(prior[y])))
    brier = float(np.mean(((P - np.eye(3)[y]) ** 2).sum(axis=1)))
    bull = (o["p_up"] >= thr_p) & (o["p_up"] - o["p_dn"] >= thr_gap)
    bear = (o["p_dn"] >= thr_p) & (o["p_dn"] - o["p_up"] >= thr_gap)
    sig = bull | bear
    direction = np.where(bull, 1, np.where(bear, -1, 0))
    res = {"n_predictions": int(len(o)), "n_signals": int(sig.sum()), "base_up": float(prior[2]), "base_dn": float(prior[0]),
           "logloss": ll, "logloss_baseline": ll0, "brier": brier,
           "ece_up": _ece(P[:, 2], (y == 2).astype(float))}
    res["bullish_precision"] = float((y[bull.values] == 2).mean()) if bull.sum() else None
    res["bearish_precision"] = float((y[bear.values] == 0).mean()) if bear.sum() else None
    if sig.sum() >= 30:
        s = o[sig].copy()
        d = direction[sig.values]
        net = d * s["ret"].values - COST
        res["directional_accuracy"] = float((np.sign(s["ret"].values) == d).mean())
        res["win_rate"] = float((net > 0).mean())
        w, lo = net[net > 0], net[net <= 0]
        res["avg_win"], res["avg_loss"] = float(w.mean()) if len(w) else 0.0, float(lo.mean()) if len(lo) else 0.0
        res["profit_factor"] = float(w.sum() / abs(lo.sum())) if len(lo) and lo.sum() != 0 else None
        res["avg_net_return"] = float(net.mean())
        s["net"] = net
        daily = s.groupby("date")["net"].mean().sort_index()
        eq = (1 + daily).cumprod()
        res["max_drawdown"] = float((eq / eq.cummax() - 1).min())
        reg = {}
        for rg, g in s.groupby("regime"):
            if len(g) >= 20:
                reg[rg] = {"n": int(len(g)), "win_rate": float((g["net"] > 0).mean()), "avg_net": float(g["net"].mean())}
        res["by_regime"] = reg
    return res


# ---------------- training ----------------
def train(panel, models=None, horizons=HORIZONS, progress=lambda f, m: None, profile="fast"):
    """Walk-forward (expanding window, purged) training; returns bundle per horizon."""
    names = [n for n, ok in available().items() if ok]
    if models:
        names = [n for n in names if n in models]
    dates = np.sort(panel["date"].unique())
    nd = len(dates)
    rank = {d: i for i, d in enumerate(dates)}
    didx = panel["date"].map(rank).values
    pf = PROFILES[profile]
    starts = [int(nd * x) for x in pf["starts"]] + [nd]
    nfold = len(pf["starts"])
    bundle, total, done = {}, len(horizons) * len(names) * (nfold + 1), 0
    for h in horizons:
        ycol = f"y{h}"
        lab = ~panel[ycol].isna().values
        oos_parts, raw_oos, y_oos = [], [], []
        cals_prev = None
        for fold in range(nfold):
            tr = lab & (didx < starts[fold] - h)
            te = lab & (didx >= starts[fold]) & (didx < starts[fold + 1])
            if tr.sum() < 2000 or te.sum() < 200:
                continue
            Xtr, ytr, Xte = panel[tr], panel.loc[tr, ycol], panel[te]
            probs = []
            for n in names:
                _, p = _fit_predict(n, Xtr, ytr, Xte, h, pf)
                probs.append(p)
                done += 1
                progress(done / total, f"{n} h={h} fold {fold + 1}")
            raw = np.mean(probs, axis=0)
            cal = _calibrate(raw, cals_prev) if cals_prev else raw
            part = Xte[["date", "stock", f"ret{h}"]].rename(columns={f"ret{h}": "ret"}).copy()
            part["regime"], part["y"] = Xte["regime"].values, panel.loc[te, ycol].values
            part[["p_dn", "p_sd", "p_up"]] = cal
            part["calibrated"] = cals_prev is not None
            part["fold"] = fold + 1
            oos_parts.append(part)
            raw_oos.append(raw)
            y_oos.append(panel.loc[te, ycol].values.astype(int))
            cals_prev = _fit_cals(np.vstack(raw_oos), np.concatenate(y_oos))
        if not oos_parts:
            bundle[h] = None
            continue
        oos = pd.concat(oos_parts, ignore_index=True)
        final_cals = cals_prev
        # final models on all labelled rows
        fitted, trm = {}, lab
        for n in names:
            m, _ = _fit_predict(n, panel[trm], panel.loc[trm, ycol], panel.iloc[:1], h, pf)
            fitted[n] = m
            done += 1
            progress(done / total, f"{n} h={h} final")
        cal_oos = oos[oos["calibrated"]]
        bundle[h] = {"models": fitted, "cals": final_cals, "oos": oos,
                     "metrics": oos_metrics(cal_oos if len(cal_oos) > 500 else oos),
                     "names": names, "phi": getattr(fitted.get("AR-EWMA (statistical)"), "phi", 0.0)}
    return bundle


def predict(bundle, feat_rows, h):
    """feat_rows: DataFrame with FEATURES (+ r1). Returns calibrated ensemble probs (n,3) as [down, side, up] + per-model probs."""
    b = bundle.get(h)
    if not b:
        return None
    probs, per = [], {}
    for n, m in b["models"].items():
        if n == "AR-EWMA (statistical)":
            p = m.predict_proba(feat_rows)
        elif m is None:
            continue
        else:
            p = _align(m.predict_proba(feat_rows[FEATURES].fillna(0).values.astype("float32")), m.classes_)
        probs.append(p)
        per[n] = p
    if not probs:
        return None
    raw = np.mean(probs, axis=0)
    return {"p": _calibrate(raw, b["cals"]), "raw": raw, "per_model": per}


def model_quality(metrics):
    """0..1 reliability score from out-of-sample lift. Not a probability of profit."""
    if not metrics or metrics["n_signals"] < 100:
        return 0.3
    lifts = []
    if metrics.get("bullish_precision") is not None:
        lifts.append(metrics["bullish_precision"] - metrics["base_up"])
    if metrics.get("bearish_precision") is not None:
        lifts.append(metrics["bearish_precision"] - metrics["base_dn"])
    if not lifts:
        return 0.3
    q = float(np.clip(0.5 + 4 * np.mean(lifts), 0, 1))
    return min(q, 0.4) if metrics["logloss"] >= metrics["logloss_baseline"] else q


def latest_features(daily_map, idx_df, names):
    idxf = index_features(idx_df)
    rows, regime = {}, None
    for n in names:
        df = daily_map.get(n)
        if df is None or len(df) < 160:
            continue
        f = stock_features(df, idxf)
        rows[n] = f.iloc[[-1]]
    if len(idxf):
        regime = idxf["regime"].iloc[-1]
    return rows, regime
