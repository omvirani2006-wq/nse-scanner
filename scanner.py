"""Orchestrates the full scan: market -> sector -> technical -> (shortlist) news/fundamentals/options -> plan."""
import time
import datetime as dt
import numpy as np
import data_sources as ds
import options as op
from engine import to_df, score_symbol, composite, make_plan, wavg

INDEX_TOKENS = {"NIFTY": "99926000", "BANKNIFTY": "99926009"}


def candles(api, token, interval, days):
    now = dt.datetime.now()
    body = {"exchange": "NSE", "symboltoken": token, "interval": interval,
            "fromdate": (now - dt.timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
            "todate": now.strftime("%Y-%m-%d %H:%M")}
    for _ in range(3):
        try:
            res = api.getCandleData(body)
            if res and res.get("status") and res.get("data"):
                return to_df(res["data"])
        except Exception:
            pass
        time.sleep(1)
    return None


def analyse(api, token):
    intra = candles(api, token, "FIVE_MINUTE", 6)
    time.sleep(0.4)
    daily = candles(api, token, "ONE_DAY", 150)
    time.sleep(0.4)
    return score_symbol(intra, daily)


def chain_for(api, opts, name, spot, today, min_days):
    """PCR/support/resistance + live premium window for one underlying (None if unavailable)."""
    o = opts.get(name)
    if not o:
        return None
    exp = op.pick_expiry(o, today, min_days)
    if not exp:
        return None
    win = op.window(o, exp, spot, 5)
    live = op.live_quotes(api, [c["token"] for c in win])
    summ = op.chain_summary(win, live)
    if not summ:
        return None
    return {**summ, "expiry": exp, "win": win, "live": live}


def run_scan(api, cfg, master, progress=lambda done, total, label: None):
    today = dt.date.today()
    watch = cfg["watchlist"]
    tokens, opts = master["eq"], master["opts"]
    names = [s for s in watch if s in tokens]
    out = {"missing": [s for s in watch if s not in tokens], "notes": []}
    total = len(names) + 4
    step = 0

    # ---- market: global + India technical + index PCR + FII/DII ----
    ch = ds.yf_changes(ds.GLOBAL_TICKERS + list(ds.SECTOR_INDEX.values()))
    g = ds.global_score(ch)
    nifty = analyse(api, INDEX_TOKENS["NIFTY"])
    bank = analyse(api, INDEX_TOKENS["BANKNIFTY"])
    tech_vals = [x["score"] for x in (nifty, bank) if x]
    india_tech = float(np.mean(tech_vals)) if tech_vals else None

    idx_chain = None
    if cfg["use_options"] and nifty:
        idx_chain = chain_for(api, opts, "NIFTY", nifty["close"], today, 1)
    pcr_s = op.pcr_score(idx_chain["pcr"]) if idx_chain else None
    india = wavg([(0.7, india_tech), (0.3, pcr_s)])
    fii = ds.fetch_fii_dii()
    fii_s = ds.fii_dii_score(fii)
    market = wavg([(0.35, g[0] if g else None), (0.45, india), (0.20, fii_s)])
    market = 0 if market is None else int(round(market))
    out["market"] = {"score": market, "global": g, "india_tech": india_tech, "pcr": idx_chain,
                     "fii": fii, "fii_score": fii_s, "vix": ch.get("^INDIAVIX"),
                     "label": "BULLISH" if market >= 30 else "BEARISH" if market <= -30 else "NEUTRAL"}
    sectors = ds.sector_scores(ch)
    out["sectors"] = sectors
    if not g:
        out["notes"].append("Global data (Yahoo) nathi malyo - market score ma gani nathi.")
    if not fii:
        out["notes"].append("FII/DII data (NSE) nathi malyo - NSE kyarek cloud IP block kare chhe.")
    step += 4
    progress(step, total, "Market done")

    # ---- technical for all stocks ----
    rows = []
    for name in names:
        sc = analyse(api, tokens[name])
        step += 1
        progress(step, total, name)
        if not sc:
            continue
        sec = ds.STOCK_SECTOR.get(name)
        sec_s = sectors.get(sec, (None, ""))[0] if sec else None
        parts = {"technical": sc["score"], "market": market, "sector": sec_s,
                 "options": None, "news": None, "fundamental": None}
        rows.append({"name": name, "sc": sc, "sector": sec, "parts": parts, "final": composite(parts),
                     "notes": {"sector": sectors.get(sec, (None, ""))[1] if sec else ""},
                     "deep": False, "plan": {"signal": "NO TRADE", "note": "Deep check nathi thayu (prelim score weak)."}})

    # ---- deep check (news, fundamentals, options) on strongest prelim only ----
    cand = [r for r in rows if abs(r["final"]) >= cfg["min_score"] - 15]
    cand.sort(key=lambda r: -abs(r["final"]))
    for r in cand[: cfg["deep_n"]]:
        name = r["name"]
        r["deep"] = True
        items = ds.fetch_news(name)
        r["news"] = items or []
        r["parts"]["news"] = ds.news_score(items)
        f = ds.fetch_fundamentals(name)
        r["fund"] = f
        r["parts"]["fundamental"] = ds.fundamental_score(f, r["sector"])
        ch_ = None
        if cfg["use_options"]:
            ch_ = chain_for(api, opts, name, r["sc"]["close"], today, 2)
            if ch_:
                r["parts"]["options"] = op.pcr_score(ch_["pcr"])
        r["chain"] = ch_
        r["final"] = composite(r["parts"])
        plan = make_plan(r["sc"], r["final"], market, cfg["capital"], cfg["risk_pct"], cfg["min_score"])
        r["plan"] = plan
        if plan["signal"] != "NO TRADE" and ch_:
            c = op.atm_contract(ch_["win"], r["sc"]["close"], plan["signal"])
            ltp = ch_["live"].get(c["token"], {}).get("ltp", 0) if c else 0
            r["opt"] = op.option_plan(plan, c, ltp)
            # warn if the idea runs straight into big OI wall
            spot = r["sc"]["close"]
            if plan["signal"] == "CALL" and 0 < (ch_["resistance"] - spot) / spot < 0.005:
                r["warn"] = f"Spot OI resistance {ch_['resistance']:.0f} ni ekdam nazdik chhe."
            if plan["signal"] == "PUT" and 0 < (spot - ch_["support"]) / spot < 0.005:
                r["warn"] = f"Spot OI support {ch_['support']:.0f} ni ekdam nazdik chhe."
    progress(total, total, "Done")

    # ---- risk management: cap number of trades and total risk ----
    ideas = sorted([r for r in rows if r["plan"]["signal"] != "NO TRADE"], key=lambda r: -abs(r["final"]))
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
    return out
