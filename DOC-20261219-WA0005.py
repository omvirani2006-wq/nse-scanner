import pandas as pd
import streamlit as st
from SmartApi import SmartConnect
import data_sources as ds
import options as op
from master_loader import fetch_master
from scanner import run_scan

st.set_page_config(page_title="NSE Momentum Scanner", page_icon="📈", layout="centered")

WATCHLIST = list(ds.STOCK_SECTOR.keys())


@st.cache_data(ttl=86400, show_spinner="Scrip list load thai rahi chhe (pehli var thodu time)...")
def load_master():
    data = fetch_master()
    eq = {x["name"]: x["token"] for x in data
          if x.get("exch_seg") == "NSE" and x.get("symbol", "").endswith("-EQ") and x["name"] in WATCHLIST}
    opts = op.build_option_index(data, set(WATCHLIST) | {"NIFTY", "BANKNIFTY"})
    return {"eq": eq, "opts": opts}


def fmt(v):
    return "n/a" if v is None else f"{v:+d}"


# ---------------- LOGIN ----------------
st.title("📈 NSE Momentum Scanner")
st.caption("Rule-based CALL / PUT ideas. Profit ni guarantee nathi - sirf idea chhe, financial advice nahi.")

if "api" not in st.session_state:
    st.subheader("Aaj no Angel One login")
    st.info("Details fakt aa session ma rahe chhe. App kyay save karti nathi. Browser band karo to delete.")
    with st.form("login"):
        api_key = st.text_input("API Key", type="password")
        client = st.text_input("Client Code (Angel One ID)")
        pin = st.text_input("PIN", type="password")
        totp = st.text_input("6-digit TOTP (aaj no)", max_chars=6)
        go = st.form_submit_button("Login")
    if go:
        try:
            api = SmartConnect(api_key=api_key.strip())
            res = api.generateSession(client.strip(), pin.strip(), totp.strip())
            if res and res.get("status"):
                st.session_state["api"] = api
                st.rerun()
            else:
                st.error(f"Login fail: {res.get('message') if res else 'no response'}")
        except Exception as e:
            st.error(f"Login error: {e}")
    st.stop()

api = st.session_state["api"]
c1, c2 = st.columns([3, 1])
c1.success("Logged in ✅")
if c2.button("Logout"):
    del st.session_state["api"]
    st.session_state.pop("result", None)
    st.rerun()

# ---------------- SETTINGS ----------------
with st.expander("Risk management", expanded=True):
    capital = st.number_input("Capital (₹)", min_value=10000, value=100000, step=10000)
    risk_pct = st.slider("Ek trade ma max nuksan (% of capital)", 0.25, 2.0, 1.0, 0.25)
    daily_pct = st.slider("Aakha din no max nuksan (% of capital)", 0.5, 5.0, 2.0, 0.5)
    max_trades = st.slider("Max trades per day", 1, 5, 3)
    min_score = st.slider("Minimum final score", 40, 90, 50, 5)
    use_options = st.checkbox("Options analysis (OI / PCR / premium)", value=True)

import datetime as dt
now = dt.datetime.now()
if now.weekday() >= 5 or not (dt.time(9, 15) <= now.time() <= dt.time(15, 30)):
    st.warning("Market abhi band chhe. Last session no data par analysis thase.")
elif now.time() < dt.time(9, 30):
    st.warning("Pehla 15 min ma trade na lo - swing vadhu hoy chhe.")
elif now.time() > dt.time(14, 45):
    st.warning("Din na ant ma navi trade na lo.")

# ---------------- SCAN ----------------
if st.button("🔍 Full scan karo", type="primary", use_container_width=True):
    try:
        master = load_master()
    except Exception as e:
        st.error(f"Scrip list load na thai: {e}")
        st.stop()
    bar = st.progress(0.0, text="Scanning...")
    cfg = {"watchlist": WATCHLIST, "capital": capital, "risk_pct": risk_pct, "daily_loss_pct": daily_pct,
           "max_trades": max_trades, "min_score": min_score, "use_options": use_options, "deep_n": 8}
    st.session_state["result"] = run_scan(
        api, cfg, master, lambda d, t, l: bar.progress(min(d / t, 1.0), text=f"{l} ({d}/{t})"))
    bar.empty()

R = st.session_state.get("result")
if R:
    M = R["market"]
    st.subheader(f"1) Market: {M['label']} ({M['score']:+d})")
    lines = []
    if M["global"]:
        lines.append(f"**Global:** {M['global'][0]:+d} - " + "; ".join(M["global"][1]))
    if M["india_tech"] is not None:
        lines.append(f"**India technical (Nifty+BankNifty):** {M['india_tech']:+.0f}")
    if M["pcr"]:
        p = M["pcr"]
        lines.append(f"**Nifty PCR:** {p['pcr']:.2f} | OI support {p['support']:.0f} | OI resistance {p['resistance']:.0f}")
    if M["fii"]:
        f = M["fii"]
        lines.append(f"**FII net:** ₹{f['fii']:,.0f} Cr | **DII net:** ₹{f.get('dii', 0):,.0f} Cr ({f.get('date', '')})")
    st.markdown("  \n".join(lines) or "Market data nathi malyo.")
    for n in R["notes"]:
        st.caption("⚠️ " + n)

    if R["sectors"]:
        st.subheader("2) Sectors")
        sdf = pd.DataFrame([{"Sector": k, "Score": v[0], "Detail": v[1]} for k, v in R["sectors"].items()])
        st.dataframe(sdf.sort_values("Score", ascending=False), hide_index=True)

    st.subheader(f"3) Ideas: {len(R['taken'])}")
    st.caption(f"Risk use: ₹{R['risk_used']:.0f} / daily limit ₹{R['risk_limit']:.0f}")
    if not R["taken"]:
        st.info("Aaje koi clear setup nathi - NO TRADE pan ek valid decision chhe.")
    for r in R["taken"]:
        p, sc, o = r["plan"], r["sc"], r.get("opt")
        icon = "🟢" if p["signal"] == "CALL" else "🔴"
        with st.container(border=True):
            st.markdown(f"### {icon} {r['name']} - {p['signal']} (final {r['final']:+d})")
            st.write(f"**Stock:** Entry ₹{p['entry']:.2f} | SL ₹{p['sl']:.2f} | T1 ₹{p['t1']:.2f} | T2 ₹{p['t2']:.2f}")
            if o and o["lots"] > 0:
                st.write(f"**Option:** {o['symbol']} (lot {o['lot']})")
                st.write(f"Premium entry ₹{o['entry']:.2f} | SL ₹{o['sl']:.2f} | T1 ₹{o['t1']:.2f} | T2 ₹{o['t2']:.2f}")
                st.write(f"Lots: **{o['lots']}** | Cost ₹{o['cost']:.0f} | Max loss ₹{o['max_loss']:.0f} | T2 gain ₹{o['gain_t2']:.0f}")
                st.caption("Premium levels approximate chhe (ATM delta ~0.5). Theta/IV change ganya nathi. Order mukti vakhte live premium check karo.")
            elif o:
                st.warning(f"1 lot no risk ₹{o['one_lot_risk']:.0f} chhe, je tamari per-trade limit karta vadhu chhe. Capital/risk % vadharo ke skip karo.")
            elif use_options:
                st.caption("Option contract/premium nathi malyu - stock levels par j dhyan rakho.")
            if r.get("warn"):
                st.warning(r["warn"])
            st.write("  ·  ".join(f"{k.title()} {fmt(v)}" for k, v in r["parts"].items()))
            with st.expander("Karan ane headlines"):
                for x in sc["reasons"]:
                    st.write("• " + x)
                if r["notes"].get("sector"):
                    st.write("• " + r["notes"]["sector"])
                if r.get("chain"):
                    c = r["chain"]
                    st.write(f"• PCR {c['pcr']:.2f}, OI support {c['support']:.0f}, resistance {c['resistance']:.0f} (expiry {c['expiry']})")
                for t, link in (r.get("news") or [])[:3]:
                    st.markdown(f"• [{t}]({link})")
    if R["skipped"]:
        st.caption("Risk limit ne karane skip: " + ", ".join(f"{r['name']} ({r['plan']['signal']})" for r in R["skipped"]))

    with st.expander("Badha stocks no score"):
        st.dataframe(pd.DataFrame([{"Stock": r["name"], "Final": r["final"], "Tech": r["parts"]["technical"],
                                    "Signal": r["plan"]["signal"], "Deep": "✔" if r["deep"] else ""} for r in R["rows"]]),
                     hide_index=True)
    if R["missing"]:
        st.caption("Scrip list ma na malya: " + ", ".join(R["missing"]))
