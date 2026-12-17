"""Option helpers on top of Angel One master + getMarketData (FULL gives LTP and open interest)."""
import datetime as dt
import math
import time


def build_option_index(master_rows, names):
    out = {}
    for x in master_rows:
        if x.get("exch_seg") != "NFO" or x.get("instrumenttype") not in ("OPTSTK", "OPTIDX"):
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
        out.setdefault(n, []).append({"expiry": exp, "strike": strike, "type": typ,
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


def live_quotes(api, tokens):
    """token -> {ltp, oi, vol}. Returns {} on any failure."""
    out = {}
    tokens = list(dict.fromkeys(tokens))
    for i in range(0, len(tokens), 50):
        try:
            res = api.getMarketData("FULL", {"NFO": tokens[i:i + 50]})
            for x in (res or {}).get("data", {}).get("fetched", []) or []:
                out[str(x.get("symbolToken"))] = {"ltp": float(x.get("ltp") or 0),
                                                  "oi": float(x.get("opnInterest") or 0),
                                                  "vol": float(x.get("tradeVolume") or 0)}
        except Exception:
            pass
        time.sleep(0.4)
    return out


def chain_summary(win, live):
    ce = sum(live.get(c["token"], {}).get("oi", 0) for c in win if c["type"] == "CE")
    pe = sum(live.get(c["token"], {}).get("oi", 0) for c in win if c["type"] == "PE")
    if ce <= 0 or pe <= 0:
        return None
    ces = [(live.get(c["token"], {}).get("oi", 0), c["strike"]) for c in win if c["type"] == "CE"]
    pes = [(live.get(c["token"], {}).get("oi", 0), c["strike"]) for c in win if c["type"] == "PE"]
    return {"pcr": pe / ce, "resistance": max(ces)[1], "support": max(pes)[1]}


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
