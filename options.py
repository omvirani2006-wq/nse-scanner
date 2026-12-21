"""Option helpers on top of Angel One master + getMarketData (FULL gives LTP and open interest)."""
import datetime as dt
import math
import time
import ist
from limiter import Limiter

QUOTE = Limiter(1.0)   # getMarketData: stay at ~1 request/second, auto slow-down on errors


def build_option_index(master_rows, names, today=None, max_days=60):
    today = today or ist.today()
    out = {}
    for x in master_rows:
        if x.get("exch_seg") not in ("NFO", "BFO") or x.get("instrumenttype") not in ("OPTSTK", "OPTIDX"):
            continue
        n = x.get("name")
        if n not in names:
            continue
        sym = x.get("symbol", "")
        typ = sym[-2:]
        if typ not in ("CE", "PE"):
            continue
        try:
            exp = dt.datetime.strptime(x["expiry"], "%d%b%Y").date()
            strike = float(x["strike"]) / 100.0
            lot = int(float(x.get("lotsize", 0)))
        except Exception:
            continue
        if not (0 <= (exp - today).days <= max_days):
            continue
        out.setdefault(n, []).append({"expiry": exp, "strike": strike, "type": typ, "exch": x["exch_seg"],
                                      "token": str(x["token"]), "symbol": sym, "lot": lot})
    return out


def pick_expiry(opts, today, min_days=1):
    for e in sorted({c["expiry"] for c in opts}):
        if (e - today).days >= min_days:
            return e
    return None


def window(opts, expiry, spot, n=5):
    strikes = sorted({c["strike"] for c in opts if c["expiry"] == expiry})
    if not strikes:
        return []
    i = min(range(len(strikes)), key=lambda k: abs(strikes[k] - spot))
    keep = set(strikes[max(0, i - n): i + n + 1])
    return [c for c in opts if c["expiry"] == expiry and c["strike"] in keep]


def live_quotes(api, contracts):
    """token -> {ltp, oi, vol}. contracts = dicts with exch+token. Returns {} on failure."""
    out, by = {}, {}
    for c in contracts:
        by.setdefault(c["exch"], []).append(c["token"])
    for exch, toks in by.items():
        toks = list(dict.fromkeys(toks))
        for i in range(0, len(toks), 50):
            for attempt in range(2):
                QUOTE.wait()
                try:
                    res = api.getMarketData("FULL", {exch: toks[i:i + 50]})
                    fetched = (res or {}).get("data", {}).get("fetched", []) or []
                    if not fetched and not (res or {}).get("status", True):
                        raise RuntimeError("quote rejected")
                    for x in fetched:
                        out[str(x.get("symbolToken"))] = {"ltp": float(x.get("ltp") or 0),
                                                          "oi": float(x.get("opnInterest") or 0),
                                                          "vol": float(x.get("tradeVolume") or 0)}
                    QUOTE.good()
                    break
                except Exception:
                    QUOTE.slow()
                    time.sleep(0.5)
    return out


def chain_summary(win, live, spot=None):
    ce = sum(live.get(c["token"], {}).get("oi", 0) for c in win if c["type"] == "CE")
    pe = sum(live.get(c["token"], {}).get("oi", 0) for c in win if c["type"] == "PE")
    if ce <= 0 or pe <= 0:
        return None
    ces = [(live.get(c["token"], {}).get("oi", 0), c["strike"]) for c in win if c["type"] == "CE"
           and (spot is None or c["strike"] >= spot)]
    pes = [(live.get(c["token"], {}).get("oi", 0), c["strike"]) for c in win if c["type"] == "PE"
           and (spot is None or c["strike"] <= spot)]
    return {"pcr": pe / ce, "resistance": max(ces or [(0, 0)])[1], "support": max(pes or [(0, 0)])[1],
            "call_oi": ce, "put_oi": pe}


def max_pain(win, live):
    """Strike where option buyers lose the most at expiry (sellers gain the most), from open interest."""
    strikes = sorted({c["strike"] for c in win})
    if len(strikes) < 3:
        return None
    ce = {c["strike"]: live.get(c["token"], {}).get("oi", 0) for c in win if c["type"] == "CE"}
    pe = {c["strike"]: live.get(c["token"], {}).get("oi", 0) for c in win if c["type"] == "PE"}
    best, best_loss = None, None
    for k in strikes:
        loss = sum(max(k - s, 0) * oi for s, oi in ce.items()) + sum(max(s - k, 0) * oi for s, oi in pe.items())
        if best_loss is None or loss < best_loss:
            best, best_loss = k, loss
    return best


def top_oi(win, live, typ, n=3):
    rows = sorted(((live.get(c["token"], {}).get("oi", 0), c["strike"]) for c in win if c["type"] == typ), reverse=True)
    return [(k, oi) for oi, k in rows[:n] if oi > 0]


def build_futures_index(master_rows, names, today=None, max_days=70):
    today = today or ist.today()
    out = {}
    for x in master_rows:
        if x.get("exch_seg") not in ("NFO", "BFO") or x.get("instrumenttype") not in ("FUTSTK", "FUTIDX"):
            continue
        n = x.get("name")
        if n not in names:
            continue
        try:
            exp = dt.datetime.strptime(x["expiry"], "%d%b%Y").date()
            lot = int(float(x.get("lotsize", 0)))
        except Exception:
            continue
        if 0 <= (exp - today).days <= max_days:
            out.setdefault(n, []).append({"expiry": exp, "token": str(x["token"]), "symbol": x.get("symbol", ""),
                                          "lot": lot, "exch": x["exch_seg"]})
    for v in out.values():
        v.sort(key=lambda c: c["expiry"])
    return out


def parse_oi_history(res):
    """getOIData response -> list of (time, oi). Tolerates dict rows or [time, oi] rows."""
    rows = (res or {}).get("data") or []
    out = []
    for r in rows:
        try:
            if isinstance(r, dict):
                v = r.get("oi", r.get("openInterest", r.get("opnInterest")))
                t = r.get("time", r.get("timestamp"))
            else:
                t, v = r[0], r[1]
            out.append((t, float(v)))
        except Exception:
            continue
    return out


def oi_history(api, fut, days=12, now=None):
    now = now or ist.now()
    try:
        res = api.getOIData({"exchange": fut["exch"], "symboltoken": fut["token"], "interval": "ONE_DAY",
                             "fromdate": (now - dt.timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
                             "todate": now.strftime("%Y-%m-%d %H:%M")})
        return parse_oi_history(res)
    except Exception:
        return []


def buildup(price_chg_pct, oi_chg_pct, min_price=0.1, min_oi=0.5):
    """Classic OI read: returns (label, signed value)."""
    if oi_chg_pct is None or price_chg_pct is None:
        return None
    if oi_chg_pct > min_oi and price_chg_pct > min_price:
        return "Long buildup", 1.0
    if oi_chg_pct > min_oi and price_chg_pct < -min_price:
        return "Short buildup", -1.0
    if oi_chg_pct < -min_oi and price_chg_pct > min_price:
        return "Short covering", 0.5
    if oi_chg_pct < -min_oi and price_chg_pct < -min_price:
        return "Long unwinding", -0.5
    return "Neutral", 0.0


def pcr_score(pcr):
    if pcr is None:
        return None
    if pcr >= 1.3:
        return 40
    if pcr >= 1.1:
        return 20
    if pcr <= 0.7:
        return -40
    if pcr <= 0.9:
        return -20
    return 0


def atm_contract(win, spot, side):
    typ = "CE" if side == "CALL" else "PE"
    c = [x for x in win if x["type"] == typ]
    return min(c, key=lambda x: abs(x["strike"] - spot)) if c else None


def option_plan(plan, contract, ltp, delta=0.5, sl_cap=0.30):
    """Approximate premium levels (ATM delta ~0.5; ignores theta/IV change)."""
    if not contract or ltp <= 0:
        return None
    move = plan["risk_per_share"]
    sl_dist = min(delta * move, sl_cap * ltp)
    risk_lot = sl_dist * contract["lot"]
    lots = int(plan["max_risk"] // risk_lot) if risk_lot > 0 else 0
    t1, t2 = ltp + delta * move * 1.5, ltp + delta * move * 2.5
    return {"symbol": contract["symbol"], "strike": contract["strike"], "expiry": contract["expiry"],
            "lot": contract["lot"], "entry": ltp, "sl": ltp - sl_dist, "t1": t1, "t2": t2,
            "lots": lots, "cost": lots * contract["lot"] * ltp, "max_loss": lots * risk_lot,
            "gain_t2": lots * contract["lot"] * (t2 - ltp), "one_lot_risk": risk_lot}
