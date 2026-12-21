"""Runs the scan in a background thread on the server, so a dropped phone connection (screen off, app switch)
does not stop it. Module-level state survives Streamlit reruns and reconnects (single-user private app)."""
import threading
import time
import traceback

_LOCK = threading.Lock()
STATE = {"job": None}


def current():
    return STATE["job"]


def start(api, cfg, master, prev, run_scan):
    with _LOCK:
        j = STATE["job"]
        if j and j["status"] == "running":
            return j
        job = {"id": time.time(), "status": "running", "done": 0, "total": 1, "label": "Start", "started": time.time(),
               "finished": None, "result": None, "error": None}
        STATE["job"] = job

    def progress(d, t, label):
        job["done"], job["total"], job["label"] = d, max(t, 1), label

    def work():
        try:
            job["result"] = run_scan(api, cfg, master, progress, prev=prev)
            job["status"] = "done"
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e} | " + traceback.format_exc()[-900:]
            job["status"] = "error"
        job["finished"] = time.time()

    threading.Thread(target=work, daemon=True).start()
    return job
