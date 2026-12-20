"""Full-market scan: F&O universe -> AI models -> intraday on strongest -> deep research -> plans -> reports."""
import time
import datetime as dt
import numpy as np
import data_sources as ds
import options as op
import analysis as A
import research as RS
import models as M
import ist
from engine import to_df, score_symbol, score_daily, composite, wavg, clip, plan_for_side

CANDLE_GAP = 0.6  # Angel One historical limit ~120/min -> stay well under
_last = [0.0]
NO_TRADE = {"signal": "NO TRADE"}


def _throttle():
    d = time.time() - _last[0]
    if d < CANDLE_GAP:
        time.sleep(CANDLE_GAP - d)
    _last[0] = time.time()


def candles(api, exch, token, interval, days):
    now = ist.now()
    body = {"exchange": exch, "symboltoken": token, "interval": interval,
            "fromdate": (now - dt.timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
            "todate": now.strftime("%Y-%m-%d %H:%M")}
    for _ in range(3):
        _throttle()
        try:
            res = api.getCandleData(body)
            if res and res.get("status") and res.get("data"):
                return to_df(res["data"])
            if res and res.get("status") and not res.get("data"):
                return None
            time.sleep(3)
        except Exception:
            time.sleep(5)  # usually "exceeding access rate": back off
    return None


def chain_for(api, opts, name, spot, today, min_days, full=False):
    o = opts.get(name)
    if not o:
        return None
    exp = op.pick_expiry(o, today, min_days)
    if not exp:
        return None
    win = [c for c in o if c["expiry"] == exp] if full else op.window(o, exp, spot, 5)
    live = op.live_quotes(api, win)
    summ = op.chain_summary(win, live, spot)
    return {**summ, "expiry": exp, "win": win, "live": live} if summ else None


def fut_for(api, futs, name, today):
    c = next((x for x in (futs or {}).get(name, []) if x["expiry"] >= today), None)
    if not c:
        return None
    q = op.live_quotes(api, [c]).get(c["token"], {})
    return {"ltp": q.get("ltp") or None, "oi": q.get("oi") or None, "hist": op.oi_history(api, c), "symbol": c["symbol"]}


def attach_option(r, plan, chain):
    if plan["signal"] == "NO TRADE" or not chain:
        return
    spot = r["sc"]["close"]
    c = op.atm_contract(chain["win"], spot, plan["signal"])
    ltp = chain["live"].get(c["token"], {}).get("ltp", 0) if c else 0
    r["opt"] = op.option_plan(plan, c, ltp)
    if r["opt"]:
        live = chain["live"].get(c["token"], {})
        r["opt"].update({"type": c["type"], "oi": live.get("oi", 0), "vol": live.get("vol", 0)})
    if plan["signal"] == "CALL" and 0 < (chain["resistance"] - spot) / spot < 0.005:
        r["warn"] = f"Spot OI resistance {chain['resistance']:.0f} ni ekdam nazdik chhe."
    if plan["signal"] == "PUT" and 0 < (spot - chain["support"]) / spot < 0.005:
        r["warn"] = f"Spot OI support {chain['support']:.0f} ni ekdam nazdik chhe."


def research_for(item, name, kind, frames, ctx_extra, cfg, now):
    ctx = {"name": name, "kind": kind, "frames": frames, "sc": item["sc"], "cfg": cfg_research(cfg), "now": now}
    ctx.update(ctx_extra)
    try:
        return RS.build_report(ctx)
    except Exception as e:  # never let one stock break the scan
        return {"conclusion": "INSUFFICIENT DATA", "signal": None, "score": None, "name": name, "kind": kind,
                "reasons": [f"Research error: {type(e).__name__}: {e}"]}


def cfg_research(cfg):
    return {"capital": cfg["capital"], "risk_pct": cfg["risk_pct"], "min_score": cfg["min_score"],
            "strong_score": cfg["min_score"] + 12}


def apply_research(item, rep, cfg):
    item["research"] = rep
    sig = rep.get("signal")
    if sig:
        item["plan"] = rep["plan"]
        item["final"] = int(round(rep["score"] * rep["direction"]))
    else:
        item["plan"] = {**NO_TRADE, "note": f"{rep.get('conclusion')}. " + " ".join(rep.get("reasons", [])[:2])}


def run_scan(api, cfg, master, progress=lambda done, total, label: None, prev=None):
    today, now0 = ist.today(), ist.now()
    sp = (prev or {}).get("_state")
    tokens, opts, idx, futs = master["eq"], master["opts"], master["idx"], master.get("futs", {})
    universe = master["fno"][: cfg.get("limit") or None]
    n_int, n_deep = cfg["intraday_n"], cfg["deep_n"]
    use_models = cfg.get("use_models", True)
    train_steps = 20 if (use_models and not (sp and sp.get("models"))) else 0
    total = 4 + (0 if sp else len(universe)) + n_int + n_deep + 3 + 6 + train_steps
    done = 0

    def tick(label, k=1):
        nonlocal done
        done += k
        progress(min(done, total), total, label)

    out = {"notes": [], "universe": len(universe)}

    # ---- global, FII/DII, sectors (refreshed every 30 min in fast rescans) ----
    if sp and time.time() - sp["ts_slow"] < 1800:
        ch, g, fii, sectors, ts_slow = sp["ch"], sp["g"], sp["fii"], sp["sectors"], sp["ts_slow"]
    else:
        ch = ds.yf_changes(ds.GLOBAL_TICKERS + list(ds.SECTOR_INDEX.values()))
        g, fii, sectors, ts_slow = ds.global_score(ch), ds.fetch_fii_dii(), ds.sector_scores(ch), time.time()
    fii_s = ds.fii_dii_score(fii)
    if not g:
        out["notes"].append("Global data (Yahoo) nathi malyo - market score ma gani nathi.")
    if not fii:
        out["notes"].append("FII/DII data (NSE) nathi malyo - NSE kyarek cloud IP block kare chhe.")
    delivery = sp["delivery"] if sp else ds.fetch_delivery(today)
    if not delivery:
        out["notes"].append("Delivery % (NSE bhavcopy) nathi malyo - volume score ma gano nathi.")
    tick("Global + FII/DII")

    # ---- indices: Nifty, Bank Nifty, Sensex ----
    indices = {}
    for nm in ("NIFTY", "BANKNIFTY", "SENSEX"):
        ex, tok = idx[nm]
        intra = candles(api, ex, tok, "FIVE_MINUTE", 6)
        daily = candles(api, ex, tok, "ONE_DAY", 700)
        sc = score_symbol(intra, daily)
        chain = chain_for(api, opts, nm, sc["close"], today, 1, full=True) if (sc and cfg["use_options"]) else None
        indices[nm] = {"name": nm, "sc": sc, "chain": chain, "f5": intra, "daily": daily, "exch": ex, "token": tok}
    tick("Indices")
    idx_daily = indices["NIFTY"]["daily"]

    # ---- pass 1: daily candles (700 days) for the whole F&O universe ----
    daily_map, ranks = {}, []
    if sp:
        daily_map, ranks = sp["daily_map"], [dict(x) for x in sp["ranks"]]
    else:
        for name in universe:
            df = candles(api, "NSE", tokens[name], "ONE_DAY", 700)
            sd = score_daily(df)
            if sd:
                daily_map[name] = df
                ranks.append({"name": name, **sd})
            tick(f"{name} (daily)")
    n = len(ranks)
    adv = sum(1 for r in ranks if r["chg"] > 0)
    dec = sum(1 for r in ranks if r["chg"] < 0)
    breadth = {"n": n, "adv": adv, "dec": dec, "above20": (100 * sum(r["above20"] for r in ranks) / n) if n else 0}
    breadth_s = clip((adv - dec) / n * 150) if n else None

    # ---- AI models (pooled walk-forward ensemble), trained once and reused in fast rescans ----
    models = sp.get("models") if sp else None
    if use_models and not models:
        try:
            if idx_daily is None or len(daily_map) < 30:
                raise RuntimeError("Model mate pura daily data nathi.")
            panel = M.build_panel(daily_map, idx_daily)
            base = done
            bundle = M.train(panel, progress=lambda f, m: progress(min(base + f * train_steps, total), total, f"AI model: {m}"))
            done = base + train_steps
            _, regime = M.latest_features(daily_map, idx_daily, [])
            models = {"bundle": bundle, "regime": regime, "rows": len(panel), "stocks": panel["stock"].nunique(),
                      "trained_at": ist.now(), "available": M.available()}
        except Exception as e:
            models = {"bundle": None, "error": f"{type(e).__name__}: {e}"}
            out["notes"].append(f"AI models train na thaya: {e}")
            done += train_steps
    out["models"] = models

    # ---- market score ----
    tech_vals = [v["sc"]["score"] for v in indices.values() if v["sc"]]
    india_tech = float(np.mean(tech_vals)) if tech_vals else None
    pcr_n = indices["NIFTY"]["chain"]
    pcr_s = op.pcr_score(pcr_n["pcr"]) if pcr_n else None
    india = wavg([(0.5, india_tech), (0.2, pcr_s), (0.3, breadth_s)])
    market = wavg([(0.35, g[0] if g else None), (0.45, india), (0.20, fii_s)])
    market = 0 if market is None else int(round(market))
    out["market"] = {"score": market, "global": g, "india_tech": india_tech, "pcr": pcr_n, "fii": fii,
                     "breadth": breadth, "vix": ch.get("^INDIAVIX"), "regime": (models or {}).get("regime"),
                     "label": "BULLISH" if market >= 30 else "BEARISH" if market <= -30 else "NEUTRAL"}
    out["sectors"] = sectors

    # ---- pass 2: intraday for the strongest movers ----
    ranks.sort(key=lambda r: -abs(r["score"]))
    out["ranks"] = ranks
    rows = []
    for rk in ranks[:n_int]:
        name = rk["name"]
        intra = candles(api, "NSE", tokens[name], "FIVE_MINUTE", 6)
        sc = score_symbol(intra, daily_map[name])
        tick(f"{name} (intraday)")
        if not sc:
            continue
        sec = ds.STOCK_SECTOR.get(name)
        sec_s = sectors.get(sec, (None, ""))[0] if sec else None
        parts = {"technical": sc["score"], "market": market, "sector": sec_s,
                 "options": None, "news": None, "fundamental": None}
        rows.append({"name": name, "sc": sc, "sector": sec, "parts": parts, "final": composite(parts), "f5": intra,
                     "notes": {"sector": sectors.get(sec, (None, ""))[1] if sec else ""}, "deep": False,
                     "plan": {**NO_TRADE, "note": "Deep research nathi thayu (prelim score weak)."}})

    # ---- deep research: stocks ----
    news_c = sp["news"] if sp else {}
    fund_c = sp["fund"] if sp else {}
    ext_c = sp["ext"] if sp else {}
    long_c = sp["long"] if sp else {}
    cand = sorted([r for r in rows if abs(r["final"]) >= 20], key=lambda r: -abs(r["final"]))
    rcfg = cfg
    for r in cand[:n_deep]:
        name, r["deep"] = r["name"], True
        if name not in news_c:
            news_c[name] = ds.fetch_news(name)
        if name not in fund_c:
            fund_c[name] = ds.fetch_fundamentals(name)
        if name not in ext_c:
            ext_c[name] = ds.fetch_fundamentals_ext(name)
        items = news_c[name]
        r["news"], r["fund"] = items or [], fund_c[name]
        r["parts"]["news"] = ds.news_score(items)
        r["parts"]["fundamental"] = ds.fundamental_score(fund_c[name], r["sector"])
        spot = r["sc"]["close"]
        ch_ = chain_for(api, opts, name, spot, today, 2, full=True) if cfg["use_options"] else None
        if ch_:
            r["parts"]["options"] = op.pcr_score(ch_["pcr"])
        r["chain"] = ch_
        r["final"] = composite(r["parts"])
        tok = tokens[name]
        frames = {"5m": r["f5"], "15m": candles(api, "NSE", tok, "FIFTEEN_MINUTE", 20),
                  "1h": candles(api, "NSE", tok, "ONE_HOUR", 90), "1d": daily_map[name]}
        fut = fut_for(api, futs, name, today) if cfg["use_options"] else None
        row = None
        if models and models.get("bundle"):
            rws, _ = M.latest_features(daily_map, idx_daily, [name])
            row = rws.get(name)
        dl = (delivery or {}).get("data", {}).get(name)
        extra = {"idx_daily": idx_daily, "market": out["market"],
                 "sector": sectors.get(r["sector"]) if r["sector"] else None, "sector_name": r["sector"],
                 "news_items": r["news"], "news_score": r["parts"]["news"], "fund": fund_c[name], "fund_ext": ext_c[name],
                 "delivery_pct": dl, "chain": ch_, "fut": fut, "models": {"bundle": (models or {}).get("bundle"), "row": row,
                                                                          "regime": (models or {}).get("regime")}}
        rep = research_for(r, name, "stock", frames, extra, cfg, ist.now())
        apply_research(r, rep, cfg)
        attach_option(r, r["plan"], ch_)
        tick(f"{name} (deep research)")

    # ---- deep research: indices ----
    for v in indices.values():
        if not v["sc"]:
            v.update({"final": 0, "plan": {**NO_TRADE, "note": "Data nathi malyo."}})
            continue
        v["parts"] = {"technical": v["sc"]["score"], "market": market,
                      "options": op.pcr_score(v["chain"]["pcr"]) if v["chain"] else None}
        v["final"] = composite(v["parts"])
        nm, ex, tok = v["name"], v["exch"], v["token"]
        frames = {"5m": v["f5"], "15m": candles(api, ex, tok, "FIFTEEN_MINUTE", 20),
                  "1h": candles(api, ex, tok, "ONE_HOUR", 90), "1d": v["daily"]}
        fut = fut_for(api, futs, nm, today) if cfg["use_options"] else None
        extra = {"idx_daily": idx_daily if nm != "NIFTY" else None, "market": out["market"], "sector": None,
                 "chain": v["chain"], "fut": fut, "delivery_pct": None}
        rep = research_for(v, nm, "index", frames, extra, cfg, ist.now())
        apply_research(v, rep, cfg)
        attach_option(v, v["plan"], v["chain"])
        tick(f"{nm} (research)")
    out["indices"] = list(indices.values())

    # ---- risk management ----
    ideas = sorted([r for r in rows if r["plan"]["signal"] != "NO TRADE"],
                   key=lambda r: -(r["research"]["score"] if r.get("research") and r["research"].get("score") else 0))
    limit = cfg["capital"] * cfg["daily_loss_pct"] / 100
    taken, skipped, used = [], [], 0.0
    for r in ideas:
        risk = r["opt"]["max_loss"] if r.get("opt") and r["opt"]["lots"] > 0 else r["plan"]["max_loss"]
        if len(taken) < cfg["max_trades"] and used + risk <= limit:
            taken.append(r)
            used += risk
        else:
            skipped.append(r)
    out.update({"rows": rows, "taken": taken, "skipped": skipped, "risk_used": used, "risk_limit": limit})

    # ---- scenario report (history, Monte Carlo, option repricing) for every real idea ----
    todo = [(v["name"], v, (v["exch"], v["token"]), v["daily"]) for v in out["indices"] if v["plan"]["signal"] != "NO TRADE"]
    todo += [(r["name"], r, ("NSE", tokens[r["name"]]), daily_map[r["name"]]) for r in taken]
    for name, item, key, dly in todo:
        rep = item["research"]
        item["report"] = A.deep_report(item["plan"]["signal"], item["plan"], item["sc"], dly, item.get("opt"),
                                       item.get("chain"), int(round(rep["score"] * rep["direction"])), cfg["min_score"],
                                       (item.get("parts") or {}).get("news"), ist.now())
        tick(f"{name} (scenario analysis)")
    out["_state"] = {"daily_map": daily_map, "ranks": [dict(x) for x in ranks], "ch": ch, "g": g, "fii": fii,
                     "sectors": sectors, "ts_slow": ts_slow, "news": news_c, "fund": fund_c, "ext": ext_c,
                     "long": long_c, "models": models, "delivery": delivery}
    out["scanned_at"] = ist.now()
    progress(total, total, "Done")
    return out
