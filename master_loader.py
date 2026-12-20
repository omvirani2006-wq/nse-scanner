"""Downloads Angel One's scrip master robustly (handles BOM, trailing junk, HTML/error pages)."""
import json
import time
import requests

SCRIP_URLS = [
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
]
HDR = {"User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120 Safari/537.36",
       "Accept": "application/json,*/*"}


def parse_master(raw_bytes):
    """Return the first JSON array in the payload, ignoring BOM and any extra trailing data."""
    txt = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not txt.startswith("["):
        raise ValueError("response is not a JSON list, starts with: " + repr(txt[:80]))
    data, _ = json.JSONDecoder().raw_decode(txt)
    if not isinstance(data, list) or len(data) < 1000:
        raise ValueError(f"unexpected list size {len(data) if isinstance(data, list) else 'n/a'}")
    return data


def fetch_master(get=requests.get, urls=SCRIP_URLS, tries=3):
    errors = []
    for url in urls:
        for _ in range(tries):
            try:
                r = get(url, headers=HDR, timeout=(15, 240))
                if r.status_code != 200:
                    errors.append(f"{url} -> HTTP {r.status_code}")
                    break
                return parse_master(r.content)
            except Exception as e:
                errors.append(f"{url} -> {type(e).__name__}: {e}")
                time.sleep(1)
    raise RuntimeError("Scrip master download fail. " + " | ".join(errors))


INDEX_MAP = {"NIFTY 50": "NIFTY", "NIFTY BANK": "BANKNIFTY", "SENSEX": "SENSEX"}
INDEX_DEFAULT = {"NIFTY": ("NSE", "99926000"), "BANKNIFTY": ("NSE", "99926009"), "SENSEX": ("BSE", "99919000")}


def build_master(data, build_option_index, today=None, build_futures_index=None):
    """Reduce the giant scrip master to what the scanner needs."""
    fno = sorted({x["name"] for x in data if x.get("exch_seg") == "NFO" and x.get("instrumenttype") == "OPTSTK"})
    fset = set(fno)
    eq = {x["name"]: x["token"] for x in data
          if x.get("exch_seg") == "NSE" and str(x.get("symbol", "")).endswith("-EQ") and x["name"] in fset}
    idx = dict(INDEX_DEFAULT)
    for x in data:
        if x.get("instrumenttype") == "AMXIDX":
            key = INDEX_MAP.get(str(x.get("symbol", "")).upper().strip())
            if key:
                idx[key] = (x["exch_seg"], str(x["token"]))
    opts = build_option_index(data, fset | set(INDEX_MAP.values()), today)
    futs = build_futures_index(data, fset | set(INDEX_MAP.values()), today) if build_futures_index else {}
    return {"eq": eq, "opts": opts, "idx": idx, "fno": [s for s in fno if s in eq], "futs": futs}
