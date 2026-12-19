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
