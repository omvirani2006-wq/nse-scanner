"""Full-market scan (fast): parallel Angel One calls under a shared rate limiter, AI training in the background,
web data prefetched in parallel and cached. Stages are timed so slow parts are visible."""
import time
import datetime as dt
import concurrent.futures as cf
import numpy as np
import data_sources as ds
import options as op
import analysis as A
import research as RS
import models as M
import ist
from limiter import Limiter
from engine import to_df, score_symbol, score_daily, composite, wavg, clip

CANDLE = Limiter(0.45)        # historical candles: ~2 requests/second, slows itself down if Angel pushes back
WORKERS = 4
NO_TRADE = {"signal": "NO TRADE"}
STRIKE_BANDS = {"fast": 0.12, "full": 0.30}   # chain window around spot (PCR / OI walls / max pain)


def candles(api, exch, token, interval, days):
    now = ist.now()
    body = {"exchange": exch, "symboltoken": token, "interval": interval,
            "fromdate": (now - dt.timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
            "todate": now.strftime("%Y-%m-%d %H:%M")}
    for attempt in range(4):
        CANDLE.wait()
        try:
            res = api.getCandleData(body)
        except Exception:
            CANDLE.slow()
            time.sleep(1.0 + attempt)
            continue
        if res and res.get("status") and res.get("data"):
            CANDLE.good()
            return to_df(res["data"])
        if res and res.get("status") and not res.get("data"):
            return None
        CANDLE.slow()
        time.sleep(0.6 * (attempt + 1))
    return None


def chain_for(api, opts, name, spot, today, min_days, full=False, band=0.12):
    o = opts.get(name)
    if not o:
        return None
    exp = op.pick_expiry(o, today, min_days)
    if not exp:
        return None
    if full:
        win = [c for c in o if c["expiry"] == exp and abs(c["strike"] - spot) / spot <= band]
    else:
        win = op.window(o, exp, spot, 5)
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


def cfg_research(cfg):
    return {"capital": cfg["capital"], "risk_pct": cfg["risk_pct"], "min_score": cfg["min_score"],
            "strong_score": cfg["min_score"] + 12}


def research_for(item, name, kind, frames, ctx_extra, cfg, now):
    ctx = {"name": name, "kind": kind, "frames": frames, "sc": item["sc"], "cfg": cfg_research(cfg), "now": now}
    ctx.update(ctx_extra)
    try:
        return RS.build_report(ctx)
    except Exception as e:  # never let one stock break the scan
        return {"conclusion": "INSUFFICIENT DATA", "signal": None, "score": None, "name": name, "kind": kind,
                "reasons": [f"Research error: {type(e).__name__}: {e}"]}


def apply_research(item, rep, cfg):
    item["research"] = rep
    if rep.get("signal"):
        item["plan"] = rep["plan"]
        item["final"] = int(round(rep["score"] * rep["direction"]))
    else:
        item["plan"] = {**NO_TRADE, "note": f"{rep.get('conclusion')}. " + " ".join(rep.get("reasons", [])[:2])}


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def run_scan(api, cfg, master, progress=lambda done, total, label: None, prev=None):
    t_start = time.time()
    T = {}
    mark = [t_start]

    def lap(name):
        now = time.time()
        T[name] = round(now - mark[0], 1)
        mark[0] = now

    today = ist.today()
    sp = (prev or {}).get("_state")
    tokens, opts, idx, futs = master["eq"], master["opts"], master["idx"], master.get("futs", {})
    universe = master["fno"][: cfg.get("limit") or None]
    n_int, n_deep, workers = cfg["intraday_n"], cfg["deep_n"], cfg.get("workers", WORKERS)
    use_models = cfg.get("use_models", True)
    quality = cfg.get("quality", "fast")
    band = STRIKE_BANDS[quality]
    total = 8 + (0 if sp else len(universe)) + n_int + n_deep + 6
    done = 0

    def tick(label, k=1):
        nonlocal done
        done += k
        progress(min(done, total), total, label)

    out = {"notes": [], "universe": len(universe)}

    # ---- global data, FII/DII, delivery: all downloaded at the same time ----
    if sp and time.time() - sp["ts_slow"] < 1800:
        ch, g, fii, sectors, ts_slow, delivery = sp["ch"], sp["g"], sp["fii"], sp["sectors"], sp["ts_slow"], sp["delivery"]
    else:
        with cf.ThreadPoolExecutor(3) as ex:
            f_ch = ex.submit(_safe, lambda: ds.yf_changes(tuple(ds.GLOBAL_TICKERS + list(ds.SECTOR_INDEX.values()))), {})
            f_fii = ex.submit(_safe, ds.fetch_fii_dii)
            f_del = ex.submit(_safe, lambda: ds.fetch_delivery(today))
            ch, fii, delivery = f_ch.result() or {}, f_fii.result(), f_del.result()
        g, sectors, ts_slow = ds.global_score(ch), ds.sector_scores(ch), time.time()
    fii_s = ds.fii_dii_score(fii)
    if not g:
        out["notes"].append("Global data (Yahoo) nathi malyo - market score ma gani nathi.")
    if not fii:
        out["notes"].append("FII/DII data (NSE) nathi malyo - NSE kyarek cloud IP block kare chhe.")
    if not delivery:
        out["notes"].append("Delivery % (NSE bhavcopy) nathi malyo - volume score ma gano nathi.")
    tick("Global + FII/DII")
    lap("global")

    # ---- indices: Nifty, Bank Nifty, Sensex (in parallel) ----
    def index_basic(nm):
        ex_, tok = idx[nm]
        intra = candles(api, ex_, tok, "FIVE_MINUTE", 6)
        daily = candles(api, ex_, tok, "ONE_DAY", 700)
        sc = score_symbol(intra, daily)
        chain = chain_for(api, opts, nm, sc["close"], today, 1, full=True, band=band) if (sc and cfg["use_options"]) else None
        return {"name": nm, "sc": sc, "chain": chain, "f5": intra, "daily": daily, "exch": ex_, "token": tok}

    with cf.ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda n_: _safe(lambda: index_basic(n_), {"name": n_, "sc": None, "chain": None, "f5": None,
                                                                   "daily": None, "exch": idx[n_][0], "token": idx[n_][1]}),
                          ("NIFTY", "BANKNIFTY", "SENSEX")))
    indices = {r_["name"]: r_ for r_ in res}
    tick("Indices")
    lap("indices")
    idx_daily = indices["NIFTY"]["daily"]

    # ---- pass 1: daily candles for the whole F&O universe (parallel, shared rate limit) ----
    daily_map, ranks = {}, []
    if sp:
        daily_map, ranks = sp["daily_map"], [dict(x) for x in sp["ranks"]]
    else:
        with cf.ThreadPoolExecutor(workers) as ex:
            futs_ = {ex.submit(candles, api, "NSE", tokens[nm], "ONE_DAY", 700): nm for nm in universe}
            for f in cf.as_completed(futs_):
                nm = futs_[f]
                df = _safe(f.result)
                sd = score_daily(df)
                if sd:
                    daily_map[nm] = df
                    ranks.append({"name": nm, **sd})
                tick(f"{nm} (daily)")
    miss = len(universe) - len(ranks) if not sp else 0
    if miss > 0:
        out["notes"].append(f"{miss} stocks no daily data nathi malyo (Angel One rate limit ke error) - te analysis ma gana nathi.")
    n = len(ranks)
    adv = sum(1 for r_ in ranks if r_["chg"] > 0)
    dec = sum(1 for r_ in ranks if r_["chg"] < 0)
    breadth = {"n": n, "adv": adv, "dec": dec, "above20": (100 * sum(r_["above20"] for r_ in ranks) / n) if n else 0}
    breadth_s = clip((adv - dec) / n * 150) if n else None
    lap("daily_universe")

    # ---- AI models: trained once per day, in the background while other work continues ----
    models, model_pool, model_fut = None, None, None
    if use_models:
        ckey = f"{today}:{quality}"
        models = ((M.CACHE.get(f"{today}:full") if quality == "fast" else None)      # a Full model trained today is reused by Fast scans
                  or (sp.get("models") if sp and sp.get("quality") == quality else None) or M.CACHE.get(ckey))
        if not models:
            def train_models():
                try:
                    if idx_daily is None or len(daily_map) < 30:
                        raise RuntimeError("Model mate pura daily data nathi.")
                    t0 = time.time()
                    panel = M.build_panel(daily_map, idx_daily)
                    bundle = M.train(panel, profile=quality)
                    _, regime = M.latest_features(daily_map, idx_daily, [])
                    return {"bundle": bundle, "regime": regime, "rows": len(panel), "stocks": panel["stock"].nunique(),
                            "trained_at": ist.now(), "available": M.available(), "secs": round(time.time() - t0, 1)}
                except Exception as e:
                    return {"bundle": None, "error": f"{type(e).__name__}: {e}"}
            model_pool = cf.ThreadPoolExecutor(1)
            model_fut = model_pool.submit(train_models)

    # ---- market score ----
    tech_vals = [v["sc"]["score"] for v in indices.values() if v["sc"]]
    india_tech = float(np.mean(tech_vals)) if tech_vals else None
    pcr_n = indices["NIFTY"]["chain"]
    pcr_s = op.pcr_score(pcr_n["pcr"]) if pcr_n else None
    india = wavg([(0.5, india_tech), (0.2, pcr_s), (0.3, breadth_s)])
    market = wavg([(0.35, g[0] if g else None), (0.45, india), (0.20, fii_s)])
    market = 0 if market is None else int(round(market))
    out["market"] = {"score": market, "global": g, "india_tech": india_tech, "pcr": pcr_n, "fii": fii,
                     "breadth": breadth, "vix": ch.get("^INDIAVIX"), "regime": None,
                     "label": "BULLISH" if market >= 30 else "BEARISH" if market <= -30 else "NEUTRAL"}
    out["sectors"] = sectors

    # ---- pass 2: intraday candles for the strongest movers (parallel) ----
    ranks.sort(key=lambda r_: -abs(r_["score"]))
    out["ranks"] = ranks
    rows = []
    with cf.ThreadPoolExecutor(workers) as ex:
        fm = {ex.submit(candles, api, "NSE", tokens[rk["name"]], "FIVE_MINUTE", 6): rk["name"] for rk in ranks[:n_int]}
        got = {}
        for f in cf.as_completed(fm):
            got[fm[f]] = _safe(f.result)
            tick(f"{fm[f]} (intraday)")
    for rk in ranks[:n_int]:
        name = rk["name"]
        try:
            intra = got.get(name)
            sc = score_symbol(intra, daily_map[name])
            if not sc:
                continue
            sec = ds.STOCK_SECTOR.get(name)
            sec_s = sectors.get(sec, (None, ""))[0] if sec else None
            parts = {"technical": sc["score"], "market": market, "sector": sec_s,
                     "options": None, "news": None, "fundamental": None}
            rows.append({"name": name, "sc": sc, "sector": sec, "parts": parts, "final": composite(parts), "f5": intra,
                         "notes": {"sector": sectors.get(sec, (None, ""))[1] if sec else ""}, "deep": False,
                         "plan": {**NO_TRADE, "note": "Deep research nathi thayu (prelim score weak)."}})
        except Exception as e:
            out["notes"].append(f"{name}: intraday fail ({type(e).__name__}: {e})")
    lap("intraday")

    # ---- prefetch news + fundamentals for the shortlist in parallel (cached for 15 min / 12 h) ----
    news_c = sp["news"] if sp else {}
    fund_c = sp["fund"] if sp else {}
    ext_c = sp["ext"] if sp else {}
    cand = sorted([r_ for r_ in rows if abs(r_["final"]) >= 20], key=lambda r_: -abs(r_["final"]))[:n_deep]

    def prefetch(name):
        if name not in news_c:
            news_c[name] = _safe(lambda: ds.fetch_news(name))
        if name not in fund_c:
            both = _safe(lambda: ds.fetch_fund_all(name))
            fund_c[name], ext_c[name] = (both if both else (None, None))
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(prefetch, [r_["name"] for r_ in cand]))
    lap("web_prefetch")

    # ---- wait for AI models (they ran while the steps above were running) ----
    if model_fut is not None:
        models = model_fut.result()
        model_pool.shutdown(wait=False)
        if models.get("bundle"):
            M.CACHE[ckey] = models
        else:
            out["notes"].append(f"AI models train na thaya: {models.get('error')}")
    lap("models_wait")
    out["models"] = models
    out["market"]["regime"] = (models or {}).get("regime")
    tick("AI models")

    # ---- deep research: stocks (parallel) ----
    def deep_stock(r):
        name, r["deep"] = r["name"], True
        items = news_c.get(name)
        r["news"], r["fund"] = items or [], fund_c.get(name)
        r["parts"]["news"] = ds.news_score(items)
        r["parts"]["fundamental"] = ds.fundamental_score(fund_c.get(name), r["sector"])
        spot = r["sc"]["close"]
        ch_ = chain_for(api, opts, name, spot, today, 2, full=True, band=band) if cfg["use_options"] else None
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
                 "news_items": r["news"], "news_score": r["parts"]["news"], "fund": fund_c.get(name),
                 "fund_ext": ext_c.get(name), "delivery_pct": dl, "chain": ch_, "fut": fut,
                 "models": {"bundle": (models or {}).get("bundle"), "row": row, "regime": (models or {}).get("regime")}}
        rep = research_for(r, name, "stock", frames, extra, cfg, ist.now())
        apply_research(r, rep, cfg)
        attach_option(r, r["plan"], ch_)

    with cf.ThreadPoolExecutor(workers) as ex:
        fd = {ex.submit(deep_stock, r_): r_ for r_ in cand}
        for f in cf.as_completed(fd):
            try:
                f.result()
            except Exception as e:
                out["notes"].append(f"{fd[f]['name']}: deep research fail ({type(e).__name__}: {e})")
            tick(f"{fd[f]['name']} (deep research)")

    # ---- deep research: indices (parallel) ----
    def deep_index(v):
        if not v["sc"]:
            v.update({"final": 0, "plan": {**NO_TRADE, "note": "Data nathi malyo."}})
            return
        v["parts"] = {"technical": v["sc"]["score"], "market": market,
                      "options": op.pcr_score(v["chain"]["pcr"]) if v["chain"] else None}
        v["final"] = composite(v["parts"])
        nm, ex_, tok = v["name"], v["exch"], v["token"]
        frames = {"5m": v["f5"], "15m": candles(api, ex_, tok, "FIFTEEN_MINUTE", 20),
                  "1h": candles(api, ex_, tok, "ONE_HOUR", 90), "1d": v["daily"]}
        fut = fut_for(api, futs, nm, today) if cfg["use_options"] else None
        extra = {"idx_daily": idx_daily if nm != "NIFTY" else None, "market": out["market"], "sector": None,
                 "chain": v["chain"], "fut": fut, "delivery_pct": None}
        rep = research_for(v, nm, "index", frames, extra, cfg, ist.now())
        apply_research(v, rep, cfg)
        attach_option(v, v["plan"], v["chain"])

    with cf.ThreadPoolExecutor(3) as ex:
        fi = {ex.submit(deep_index, v_): v_ for v_ in indices.values()}
        for f in cf.as_completed(fi):
            v_ = fi[f]
            try:
                f.result()
            except Exception as e:
                out["notes"].append(f"{v_['name']}: research fail ({type(e).__name__}: {e})")
                v_.setdefault("plan", {**NO_TRADE, "note": "Research fail."})
                v_.setdefault("final", 0)
            tick(f"{v_['name']} (research)")
    out["indices"] = list(indices.values())
    lap("deep_research")

    # ---- risk management ----
    ideas = sorted([r_ for r_ in rows if r_["plan"]["signal"] != "NO TRADE"],
                   key=lambda r_: -(r_["research"]["score"] if r_.get("research") and r_["research"].get("score") else 0))
    limit = cfg["capital"] * cfg["daily_loss_pct"] / 100
    taken, skipped, used = [], [], 0.0
    for r_ in ideas:
        risk = r_["opt"]["max_loss"] if r_.get("opt") and r_["opt"]["lots"] > 0 else r_["plan"]["max_loss"]
        if len(taken) < cfg["max_trades"] and used + risk <= limit:
            taken.append(r_)
            used += risk
        else:
            skipped.append(r_)
    out.update({"rows": rows, "taken": taken, "skipped": skipped, "risk_used": used, "risk_limit": limit})

    # ---- scenario report (history, Monte Carlo, option repricing) for every real idea ----
    todo = [(v["name"], v, v["daily"]) for v in out["indices"] if v["plan"]["signal"] != "NO TRADE"]
    todo += [(r_["name"], r_, daily_map[r_["name"]]) for r_ in taken]
    for name, item, dly in todo:
        try:
            rep = item["research"]
            item["report"] = A.deep_report(item["plan"]["signal"], item["plan"], item["sc"], dly, item.get("opt"),
                                           item.get("chain"), int(round(rep["score"] * rep["direction"])), cfg["min_score"],
                                           (item.get("parts") or {}).get("news"), ist.now())
        except Exception as e:
            out["notes"].append(f"{name}: scenario analysis fail ({type(e).__name__}: {e})")
        tick(f"{name} (scenario analysis)")
    lap("scenarios")
    T["total"] = round(time.time() - t_start, 1)
    out["timings"] = T
    out["_state"] = {"daily_map": daily_map, "ranks": [dict(x) for x in ranks], "ch": ch, "g": g, "fii": fii,
                     "sectors": sectors, "ts_slow": ts_slow, "news": news_c, "fund": fund_c, "ext": ext_c,
                     "models": models, "delivery": delivery, "quality": quality}
    out["scanned_at"] = ist.now()
    progress(total, total, "Done")
    return out
