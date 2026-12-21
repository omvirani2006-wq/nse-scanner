"""Free data sources: Yahoo Finance (yfinance), NSE website, Google News RSS.
These are unofficial and can fail/rate-limit; every function returns None on failure."""
import io
import re
import datetime as dt
import xml.etree.ElementTree as ET
import numpy as np
import requests

_CACHE = {}


def _ttl(seconds):
    """Tiny TTL cache so repeat scans do not re-download the same web data."""
    import functools
    import time as _t

    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **k):
            key = (fn.__name__, a, tuple(sorted(k.items())))
            hit = _CACHE.get(key)
            if hit and _t.time() - hit[0] < seconds:
                return hit[1]
            val = fn(*a, **k)
            if val is not None:
                _CACHE[key] = (_t.time(), val)
            return val
        return wrap
    return deco


UA = {"User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36"}

GLOBAL_TICKERS = ["^GSPC", "^IXIC", "^N225", "^HSI", "BZ=F", "INR=X", "^INDIAVIX", "^TNX"]
SECTOR_INDEX = {"BANK": "^NSEBANK", "IT": "^CNXIT", "AUTO": "^CNXAUTO", "PHARMA": "^CNXPHARMA",
                "FMCG": "^CNXFMCG", "METAL": "^CNXMETAL", "ENERGY": "^CNXENERGY",
                "FIN": "^CNXFIN", "INFRA": "^CNXINFRA"}
STOCK_SECTOR = {"RELIANCE": "ENERGY", "HDFCBANK": "BANK", "ICICIBANK": "BANK", "INFY": "IT", "TCS": "IT",
                "SBIN": "BANK", "AXISBANK": "BANK", "KOTAKBANK": "BANK", "LT": "INFRA", "ITC": "FMCG",
                "MARUTI": "AUTO", "SUNPHARMA": "PHARMA", "BAJFINANCE": "FIN", "HINDUNILVR": "FMCG",
                "ONGC": "ENERGY", "NTPC": "ENERGY", "TATASTEEL": "METAL", "HCLTECH": "IT", "WIPRO": "IT",
                "JSWSTEEL": "METAL", "COALINDIA": "ENERGY", "ADANIPORTS": "INFRA", "M&M": "AUTO"}
NEWS_NAME = {"M&M": "Mahindra and Mahindra", "LT": "Larsen and Toubro", "HINDUNILVR": "Hindustan Unilever",
             "BHARTIARTL": "Bharti Airtel", "SBIN": "State Bank of India", "ONGC": "ONGC",
             "BAJFINANCE": "Bajaj Finance", "ADANIPORTS": "Adani Ports", "COALINDIA": "Coal India",
             "SUNPHARMA": "Sun Pharma", "TATASTEEL": "Tata Steel", "JSWSTEEL": "JSW Steel",
             "HCLTECH": "HCL Tech", "KOTAKBANK": "Kotak Mahindra Bank", "AXISBANK": "Axis Bank",
             "ICICIBANK": "ICICI Bank", "HDFCBANK": "HDFC Bank"}


def _clip(x, lo=-100, hi=100):
    return max(lo, min(hi, x))


# ---------- Yahoo: global + sector ----------
def _one_ticker(t):
    import yfinance as yf
    h = yf.Ticker(t).history(period="10d")["Close"].dropna()
    return h


def _summarise(h):
    if len(h) < 2:
        return None
    d1 = (h.iloc[-1] / h.iloc[-2] - 1) * 100
    d5 = (h.iloc[-1] / h.iloc[-6] - 1) * 100 if len(h) >= 6 else d1
    return {"d1": float(d1), "d5": float(d5), "last": float(h.iloc[-1])}


@_ttl(300)
def yf_changes(tickers):
    try:
        import yfinance as yf
    except Exception:
        return {}
    out = {}
    try:   # one batched download is much faster than 17 separate calls
        data = yf.download(list(tickers), period="10d", group_by="ticker", progress=False, threads=True, auto_adjust=False)
        for t in tickers:
            try:
                s = _summarise(data[t]["Close"].dropna())
                if s:
                    out[t] = s
            except Exception:
                continue
    except Exception:
        pass
    missing = [t for t in tickers if t not in out]
    if missing and len(missing) <= 6:   # fall back one by one only for a few misses
        for t in missing:
            try:
                s = _summarise(_one_ticker(t))
                if s:
                    out[t] = s
            except Exception:
                continue
    return out


def global_score(ch):
    parts, s = [], 0.0
    eq = [ch[k]["d1"] for k in ("^GSPC", "^IXIC", "^N225", "^HSI") if k in ch]
    if eq:
        s += np.mean(eq) * 60
        parts.append(f"Global equities avg {np.mean(eq):+.2f}%")
    if "BZ=F" in ch:
        s -= ch["BZ=F"]["d1"] * 10
        parts.append(f"Brent crude {ch['BZ=F']['d1']:+.2f}%")
    if "INR=X" in ch:
        s -= ch["INR=X"]["d1"] * 40
        parts.append(f"USD/INR {ch['INR=X']['d1']:+.2f}% (vadhe to rupee weak)")
    if "^INDIAVIX" in ch:
        v = ch["^INDIAVIX"]
        if v["last"] > 20:
            s -= 20
        if v["d1"] > 5:
            s -= 15
        parts.append(f"India VIX {v['last']:.1f} ({v['d1']:+.1f}%)")
    if "^TNX" in ch and ch["^TNX"]["d1"] > 2:
        s -= 10
        parts.append("US 10y yield vadhi")
    return (int(_clip(s)), parts) if parts else None


def sector_scores(ch):
    out = {}
    for name, tk in SECTOR_INDEX.items():
        if tk in ch:
            d1, d5 = ch[tk]["d1"], ch[tk]["d5"]
            out[name] = (int(_clip(40 * d1 + 10 * d5)), f"{name} index 1d {d1:+.2f}%, 5d {d5:+.2f}%")
    return out


# ---------- NSE: FII / DII ----------
@_ttl(600)
def fetch_fii_dii():
    try:
        s = requests.Session()
        h = {**UA, "Accept": "application/json", "Referer": "https://www.nseindia.com/reports/fii-dii"}
        s.get("https://www.nseindia.com", headers=h, timeout=6)
        data = s.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=h, timeout=6).json()
        out = {}
        for x in data:
            cat = str(x.get("category", "")).upper()
            net = float(str(x.get("netValue", "0")).replace(",", ""))
            if cat.startswith("FII"):
                out["fii"], out["date"] = net, x.get("date")
            elif cat.startswith("DII"):
                out["dii"] = net
        return out if "fii" in out else None
    except Exception:
        return None


def fii_dii_score(d):
    if not d:
        return None
    return int(_clip(_clip(d["fii"] / 50, -60, 60) + _clip(d.get("dii", 0) / 100, -20, 20)))


# ---------- Google News ----------
POS = ["surge", "jump", "rally", "rallies", "gain", "upgrade", "buy", "profit", "wins", "order", "record",
       "beat", "outperform", "soar", "strong", "growth", "bullish", "approval", "dividend", "bonus"]
NEG = ["fall", "falls", "plunge", "slump", "downgrade", "sell", "loss", "probe", "fraud", "penalty",
       "miss", "cut", "raid", "ban", "weak", "bearish", "drop", "crash", "default", "lawsuit", "slip"]


@_ttl(900)
def fetch_news(sym, n=8):
    try:
        q = requests.utils.quote(f"{NEWS_NAME.get(sym, sym)} share when:2d")
        r = requests.get(f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en",
                         headers=UA, timeout=10)
        root = ET.fromstring(r.content)
        return [(i.findtext("title") or "", i.findtext("link") or "") for i in root.iter("item")][:n]
    except Exception:
        return None


def news_score(items):
    if not items:
        return None
    p = n = 0
    for title, _ in items:
        words = set(re.findall(r"[a-z]+", title.lower()))
        p += len(words & set(POS))
        n += len(words & set(NEG))
    return int(_clip(100 * (p - n) / (p + n + 2)))


# ---------- Fundamentals ----------
@_ttl(43200)
def fetch_fundamentals(sym):
    try:
        import yfinance as yf
        info = yf.Ticker(sym + ".NS").info
        keys = ("trailingPE", "returnOnEquity", "debtToEquity", "earningsGrowth", "profitMargins")
        f = {k: info.get(k) for k in keys}
        return f if any(v is not None for v in f.values()) else None
    except Exception:
        return None


def fundamental_score(f, sector=None):
    if not f:
        return None
    s = 0
    if f.get("returnOnEquity") is not None:
        s += 25 if f["returnOnEquity"] >= 0.15 else (-15 if f["returnOnEquity"] < 0.08 else 0)
    if f.get("earningsGrowth") is not None:
        s += 30 if f["earningsGrowth"] > 0.1 else (-30 if f["earningsGrowth"] < 0 else 0)
    if f.get("profitMargins") is not None:
        s += 20 if f["profitMargins"] > 0.12 else (-20 if f["profitMargins"] < 0.03 else 0)
    if f.get("debtToEquity") is not None and sector not in ("BANK", "FIN"):
        s += 15 if f["debtToEquity"] < 80 else (-20 if f["debtToEquity"] > 200 else 0)
    if f.get("trailingPE") is not None and f["trailingPE"] > 70:
        s -= 15
    return int(_clip(s))


# ---------- NSE delivery % (bhavcopy) ----------
def parse_bhavcopy(text):
    import pandas as pd
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    if "SYMBOL" not in df or "DELIV_PER" not in df:
        return {}
    df = df[df.get("SERIES", "EQ").astype(str).str.strip() == "EQ"]
    vals = pd.to_numeric(df["DELIV_PER"], errors="coerce")
    return {str(s).strip(): float(v) for s, v in zip(df["SYMBOL"], vals) if v == v}


@_ttl(21600)
def fetch_delivery(today=None, get=requests.get):
    """Latest available delivery % per symbol. Returns {"date", "data"} or None (NSE may block cloud IPs)."""
    today = today or dt.date.today()
    tried = 0
    for back in range(0, 7):
        day = today - dt.timedelta(days=back)
        if day.weekday() >= 5:
            continue
        tried += 1
        if tried > 3:
            break
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day.strftime('%d%m%Y')}.csv"
        try:
            r = get(url, headers=UA, timeout=6)
            if r.status_code == 200 and "DELIV_PER" in r.text[:2000]:
                data = parse_bhavcopy(r.text)
                if data:
                    return {"date": day, "data": data}
        except Exception:
            continue
    return None


# ---------- extra fundamentals / event risk ----------
@_ttl(43200)
def fetch_fundamentals_ext(sym):
    """Quarterly growth, insider (promoter-like) holding and next earnings date. Missing items stay None."""
    out = {"revenueGrowth": None, "earningsQuarterlyGrowth": None, "heldPercentInsiders": None, "next_earnings": None}
    try:
        import yfinance as yf
        t = yf.Ticker(sym + ".NS")
        info = t.info or {}
        for k in ("revenueGrowth", "earningsQuarterlyGrowth", "heldPercentInsiders"):
            out[k] = info.get(k)
        try:
            cal = t.calendar
            ed = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if ed:
                ed = ed if isinstance(ed, (list, tuple)) else [ed]
                out["next_earnings"] = min(e for e in ed if e >= dt.date.today())
        except Exception:
            pass
    except Exception:
        return None
    return out if any(v is not None for v in out.values()) else None


@_ttl(43200)
def fetch_fund_all(sym):
    """One Yahoo call for both fundamentals and extras (halves the slow requests). Returns (f, ext)."""
    try:
        import yfinance as yf
        t = yf.Ticker(sym + ".NS")
        info = t.info or {}
        f = {k: info.get(k) for k in ("trailingPE", "returnOnEquity", "debtToEquity", "earningsGrowth", "profitMargins")}
        ext = {k: info.get(k) for k in ("revenueGrowth", "earningsQuarterlyGrowth", "heldPercentInsiders")}
        ext["next_earnings"] = None
        try:
            cal = t.calendar
            ed = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if ed:
                ed = ed if isinstance(ed, (list, tuple)) else [ed]
                ext["next_earnings"] = min(e for e in ed if e >= dt.date.today())
        except Exception:
            pass
        f = f if any(v is not None for v in f.values()) else None
        ext = ext if any(v is not None for v in ext.values()) else None
        return (f, ext) if (f or ext) else None
    except Exception:
        return None
