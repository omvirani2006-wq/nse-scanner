import time
import pandas as pd
import streamlit as st
from SmartApi import SmartConnect
import ist
import options as op
from master_loader import fetch_master, build_master
from notify import send_ntfy, idea_text, valid_topic
from scanner import run_scan
import jobs

st.set_page_config(page_title="NSE Momentum Scanner", page_icon="📈", layout="centered")


@st.cache_data(ttl=86400, show_spinner="Scrip list load thai rahi chhe (pehli var 1-2 minute lage)...")
def load_master():
    return build_master(fetch_master(), op.build_option_index, None, op.build_futures_index)


def fmt(v):
    return "n/a" if v is None else f"{v:+d}"


def show_plan(r, use_options):
    p, o = r["plan"], r.get("opt")
    st.write(f"**Level:** Entry ₹{p['entry']:.2f} | SL ₹{p['sl']:.2f} | T1 ₹{p['t1']:.2f} | T2 ₹{p['t2']:.2f}")
    if o and o["lots"] > 0:
        st.write(f"**Option:** {o['symbol']} (lot {o['lot']})")
        st.write(f"Premium entry ₹{o['entry']:.2f} | SL ₹{o['sl']:.2f} | T1 ₹{o['t1']:.2f} | T2 ₹{o['t2']:.2f}")
        st.write(f"Lots: **{o['lots']}** | Cost ₹{o['cost']:.0f} | Max loss ₹{o['max_loss']:.0f} | T2 gain ₹{o['gain_t2']:.0f}")
        st.caption("Premium levels approximate (ATM delta ~0.5, theta/IV ganya nathi). Order pehla live premium check karo.")
    elif o:
        st.warning(f"1 lot no risk ₹{o['one_lot_risk']:.0f} chhe, je tamari per-trade limit karta vadhu chhe. Capital/risk % vadharo ke skip karo.")
    elif use_options:
        st.caption("Option contract/premium nathi malyu - underlying na levels par dhyan rakho.")
    if r.get("warn"):
        st.warning(r["warn"])


def show_report(item):
    rep = item.get("report")
    if not rep:
        return
    st.markdown("**Verdict: " + {"GO": "✅ GO", "WAIT": "⚠️ WAIT", "SKIP": "❌ SKIP"}[rep["verdict"]] + "**")
    for label, status, text in rep["checks"]:
        st.write({"ok": "✅", "warn": "⚠️", "bad": "❌"}[status] + f" **{label}:** {text}")
    if "mc" not in rep:
        return
    with st.expander("Pura analysis (future scenarios)"):
        names = {"neutral1": "1 session, neutral", "edge1": "1 session, signal-edge",
                 "neutral3": "3 session, neutral", "edge3": "3 session, signal-edge"}
        rows = [{"Scenario": names[k], "T1 pehla %": m["p_t1"] * 100, "T2 pehla %": m["p_t2"] * 100,
                 "SL pehla %": m["p_sl"] * 100, "Koi nahi %": m["p_none"] * 100, "Expected R": m["ev_r"],
                 "Price 5%": m["price_p5"], "Price 50%": m["price_p50"], "Price 95%": m["price_p95"]}
                for k, m in rep["mc"].items()]
        st.markdown("**Sambhavit rasta (4000 simulation)**")
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
        st.caption("Neutral = koi direction nahi; signal-edge = past signal no aadho fayado dhari ne. R = SL jetlu risk.")
        h = (rep.get("hist") or {}).get("signal")
        st.markdown("**Past ma aavu j signal**")
        if h:
            st.write(f"{h['n']} var thayu | bija divase win {h['win_rate']*100:.0f}% | average {h['avg_ret']*100:+.2f}% | "
                     f"T1 touch {h['t1_touch']*100:.0f}% | SL touch {h['sl_touch']*100:.0f}%")
            if h.get("avg_ret_3d") is not None:
                st.write(f"3 divas pachhi: win {h['win_rate_3d']*100:.0f}%, average {h['avg_ret_3d']*100:+.2f}%")
        else:
            st.write("Past ma aavu signal nathi malyu.")
        lv = rep["levels"]
        st.markdown("**Mota levels**")
        if lv["nearest_res"]:
            st.write(f"Nazdik resistance: {lv['nearest_res'][0]} {lv['nearest_res'][1]:.2f}")
        if lv["nearest_sup"]:
            st.write(f"Nazdik support: {lv['nearest_sup'][0]} {lv['nearest_sup'][1]:.2f}")
        st.write(f"Pivot {lv['pivot']:.2f} | daily ATR {lv['atr_d']:.2f}")
        o = rep.get("option")
        if o and o.get("ok"):
            st.markdown("**Option scenarios**")
            st.write(f"IV {o['iv']:.0f}% | delta {o['delta']:.2f} | theta ₹{o['theta_day']:.0f}/divas | "
                     f"expiry ma {o['days_to_expiry']:.0f} divas | kal sudhi breakeven {o['breakeven_move_1d']:.2f}%")
            st.dataframe(pd.DataFrame(o["grid"]).round(0), hide_index=True)
            st.caption("Aa table ma underlying ni chal ane samay pramane option nu P&L (₹, lots sathe) chhe. IV same dhari chhe.")
            e = o["mc"]["edge1"]
            st.write(f"1 session pachhi option P&L: average ₹{e['mean']:.0f}, profit ni sambhavna {e['p_profit']*100:.0f}%, "
                     f"5%/50%/95%: ₹{e['p5']:.0f} / ₹{e['p50']:.0f} / ₹{e['p95']:.0f}")
        elif o:
            st.caption(o.get("why", ""))
        for n in rep.get("notes", []):
            st.caption("ℹ️ " + n)


def f2(v, d=2):
    return "n/a" if v is None else f"{v:,.{d}f}"


def pc(v):
    return "n/a" if v is None else f"{v * 100:.0f}%"


CONCL_ICON = {"STRONG BULLISH SETUP": "🟢🟢", "BULLISH SETUP": "🟢", "NEUTRAL / WAIT": "⚪", "BEARISH SETUP": "🔴",
              "STRONG BEARISH SETUP": "🔴🔴", "INSUFFICIENT DATA": "❔"}


def show_research_head(item):
    rp = item.get("research")
    if not rp:
        return
    sc = rp.get("score")
    st.markdown(f"**Research: {CONCL_ICON.get(rp['conclusion'], '')} {rp['conclusion']}**" +
                (f" | score {sc:.0f}/100 | data {rp['score_detail']['data_quality'] * 100:.0f}%" if sc is not None else ""))
    for name, ok, text in rp.get("filter", []):
        st.write(("✅ " if ok else "❌ ") + f"**{name}:** {text}")
    if not rp.get("filter"):
        for t in rp.get("reasons", []):
            st.caption("⚠️ " + t)


def render_report(item):
    """The 20-section stock report (research prompt section 13)."""
    rp = item.get("research")
    if not rp or "technical" not in rp:
        st.caption("Pura research report nathi (data purato nathi).")
        return
    tv, vv, nv, fv, mv, dv, rk = rp["technical"], rp["volume"], rp["news"], rp["fundamental"], rp["market"], rp["derivatives"], rp["risk"]
    ind, pr, lv, sc_ = tv["ind"], rp["price"], rp["levels"], rp["scenarios"]
    t = pr["time"]
    st.markdown(f"**1) Company:** {rp['name']} ({'Index' if rp['kind'] == 'index' else 'NSE stock'})")
    chg = (pr["last"] / pr["prev_close"] - 1) * 100
    st.markdown(f"**2) Latest verified price:** ₹{f2(pr['last'])} ({chg:+.2f}% vs pichlo close ₹{f2(pr['prev_close'])})")
    st.markdown(f"**3) Data timestamp:** {t.strftime('%d %b %H:%M')} IST (last 5-min candle). Source: {pr['sources']}")
    m = (mv or {}).get("market")
    if m:
        lines = [f"**4) Overall market:** {m['label']} ({m['score']:+d})" + (f" | regime: {m['regime']}" if m.get("regime") else "")]
        if m.get("breadth", {}).get("n"):
            b = m["breadth"]
            lines.append(f"Breadth: {b['adv']} vadhya / {b['dec']} ghatya, {b['above20']:.0f}% EMA20 uparna")
        if m.get("vix"):
            lines.append(f"India VIX {m['vix']['last']:.1f} ({m['vix']['d1']:+.1f}%)")
        if m.get("global"):
            lines.append("Global: " + "; ".join(m["global"][1]))
        if m.get("fii"):
            lines.append(f"FII ₹{m['fii']['fii']:,.0f} Cr | DII ₹{m['fii'].get('dii', 0):,.0f} Cr")
        st.markdown("  \n".join(lines))
    st.markdown(f"**5) Technical ({tv['label']}, {tv['align']:+.2f})**")
    st.dataframe(pd.DataFrame([{"TF": k, "Trend": v["label"], "RSI": round(v["rsi"]), "ADX": round(v["adx"])}
                               for k, v in tv["frames"].items()]), hide_index=True)
    e, s_ = ind["ema"], ind["sma"]
    st.write(f"EMA 9/20/50/200: {f2(e[9])} / {f2(e[20])} / {f2(e[50])} / {f2(e[200])}")
    st.write(f"SMA 20/50/200: {f2(s_[20])} / {f2(s_[50])} / {f2(s_[200])}")
    st.write(f"RSI {ind['rsi']:.0f} | MACD {ind['macd']:.2f} (signal {ind['macd_signal']:.2f}, hist {ind['macd_hist']:+.2f}) | ADX {ind['adx']:.0f}")
    st.write(f"Supertrend {'UP' if ind['supertrend_dir'] == 1 else 'DOWN'} ({f2(ind['supertrend'])}) | VWAP {f2(ind['vwap'])} | "
             f"Bollinger {f2(ind['bb_lower'])}-{f2(ind['bb_upper'])} (%B {ind['bb_pctb']:.2f}) | ATR {f2(ind['atr_d'])}")
    pats = [k for k, v in tv["patterns"].items() if v is True]
    st.write(f"Structure: {tv['patterns']['structure']} | Patterns: {', '.join(pats) if pats else 'koi khas nahi'}")
    if ind.get("rs_vs_index_20d") is not None:
        st.write(f"Relative strength vs Nifty (20d): {ind['rs_vs_index_20d']:+.1f}%")
    if ind.get("fib"):
        fb = ind["fib"]
        st.write(f"Fibonacci ({fb['kind']}): " + ", ".join(f"{k}: {f2(v)}" for k, v in fb["levels"].items()))
    st.markdown(f"**6) Volume ({'n/a' if not vv else f'{vv['align']:+.2f}'})**")
    if vv:
        st.write(f"Daily volume {vv['vol_vs_avg20']:.1f}x (20d avg) | intraday RVOL {f2(vv['rvol_intraday'], 1)} | z-score {vv['zscore']:+.1f}" +
                 (" | ⚠️ unusual volume" if vv["unusual"] else ""))
        st.write(f"OBV {'⬆' if vv['obv_slope'] > 0 else '⬇'} | A/D {'⬆' if vv['ad_slope'] > 0 else '⬇'} | CMF {vv['cmf']:+.2f} | "
                 f"Delivery {f2(vv['delivery_pct'], 0)}% | last candle {vv['last_candle']}")
        bc = vv["breakout_volume_confirmed"]
        st.write("Breakout volume: " + ("confirm ✅" if bc else "confirm nathi ❌" if bc is False else "breakout nathi") +
                 (" | ⚠️ bearish divergence" if vv["bearish_divergence"] else "") + (" | bullish divergence" if vv["bullish_divergence"] else ""))
    st.markdown("**7) News**")
    if nv:
        st.write(f"Sentiment {nv['score']:+d} (keyword-based) | " + ("⚠️ price ma already priced-in lage chhe" if nv.get("priced_in") else "priced-in na lage"))
        for h, link in nv["headlines"][:3]:
            st.markdown(f"• [{h}]({link})")
    else:
        st.caption("News data nathi.")
    st.markdown("**8) Fundamental**")
    if fv:
        f, x = fv.get("f") or {}, fv.get("ext") or {}
        st.write(f"ROE {f2((f.get('returnOnEquity') or 0) * 100, 0) if f.get('returnOnEquity') is not None else 'n/a'}% | "
                 f"PE {f2(f.get('trailingPE'), 1)} | D/E {f2(f.get('debtToEquity'), 0)} | margin {f2((f.get('profitMargins') or 0) * 100, 0) if f.get('profitMargins') is not None else 'n/a'}%")
        st.write(f"Revenue growth {pc(x.get('revenueGrowth'))} | quarterly profit growth {pc(x.get('earningsQuarterlyGrowth'))} | "
                 f"insider/promoter-jevu holding {pc(x.get('heldPercentInsiders'))} | promoter pledging: data nathi")
    else:
        st.caption("Fundamental data nathi (index ke data block).")
    ev = rk["event"]
    st.write("Event risk: " + (f"earnings {ev['days']} divas ma ({ev['level']})" if ev["days"] is not None else "earnings date nathi malyo"))
    st.markdown("**9) Sector**")
    sec = (mv or {}).get("sector")
    st.write(sec[1] if sec else "Sector data nathi.")
    st.markdown("**10) Derivatives**")
    if dv:
        d = dv["facts"]
        if "pcr" in d:
            st.write(f"PCR {d['pcr']:.2f} | OI support {f2(d['support'], 0)} | resistance {f2(d['resistance'], 0)} | expiry {d['expiry']}")
            if d.get("max_pain"):
                st.write(f"Max pain {f2(d['max_pain'], 0)} (expiry ma {d['dte']} divas)")
            a = d.get("atm")
            if a and ("iv_call" in a or "iv_put" in a):
                st.write(f"ATM {f2(a['strike'], 0)} IV: call {f2(a.get('iv_call'), 1)}% / put {f2(a.get('iv_put'), 1)}%")
            if d.get("top_call_oi"):
                st.write("Top call OI: " + ", ".join(f"{k:.0f}" for k, _ in d["top_call_oi"]) + " | Top put OI: " + ", ".join(f"{k:.0f}" for k, _ in d["top_put_oi"]))
        if d.get("fut_ltp"):
            st.write(f"Futures ₹{f2(d['fut_ltp'])} (premium {f2(d.get('fut_premium_pct'))}%)")
        bu = d.get("buildup")
        st.write(f"OI buildup: {bu['label']} (OI {bu['oi_chg_pct']:+.1f}%, price {bu['price_chg_pct']:+.1f}%)" if bu else "OI buildup: data nathi (institution position anumaan nathi karyu)")
    else:
        st.caption("Derivatives data nathi.")
    b_, r_ = sc_["bullish"], sc_["bearish"]
    st.markdown("**11) Bullish scenario**")
    st.write(f"{b_['trigger']} Target ₹{f2(b_['targets'][0])} / ₹{f2(b_['targets'][1])}. Invalid: ₹{f2(b_['invalid_below'])} niche. "
             f"AI: kal {pc(b_['p_1d'])}, 5 divas {pc(b_['p_5d'])}")
    st.markdown("**12) Bearish scenario**")
    st.write(f"{r_['trigger']} Target ₹{f2(r_['targets'][0])} / ₹{f2(r_['targets'][1])}. Invalid: ₹{f2(r_['invalid_above'])} uper. "
             f"AI: kal {pc(r_['p_1d'])}, 5 divas {pc(r_['p_5d'])}")
    st.markdown("**13) Support / Resistance**")
    st.write(f"Support {f2(lv['support'])} | Resistance {f2(lv['resistance'])} | OI support {f2(lv['oi_support'], 0)} | OI resistance {f2(lv['oi_resistance'], 0)} | Max pain {f2(lv['max_pain'], 0)}")
    st.markdown("**14) Entry conditions**")
    for x in rp["entry_conditions"]["long" if rp["direction"] == 1 else "short"]:
        st.write("• " + x)
    p = rp["plan"]
    st.markdown("**15) Stop-loss**")
    st.write(f"ATR-based SL ₹{f2(p['sl'])} ({rk['atr_stop_mult']:.1f}x daily ATR). Invalidation: " +
             (f"₹{f2(lv['bull_invalidation'])} niche" if rp["direction"] == 1 else f"₹{f2(lv['bear_invalidation'])} uper"))
    st.markdown("**16) Target zones**")
    st.write(f"T1 ₹{f2(p['t1'])} | T2 ₹{f2(p['t2'])}")
    st.markdown("**17) Risk-reward**")
    st.write(f"T1 {rk['rr_t1']:.1f}R | T2 {rk['rr_t2']:.1f}R | max loss ₹{rk['max_loss']:.0f} | exposure ₹{rk['exposure']:.0f} ({f2(rk['exposure_pct'], 0)}% capital) | "
             f"gap risk {f2(rk['gap_std_pct'])}% | ATR {rk['atr_pct']:.1f}% (volatility percentile {rk['vol_percentile']:.0f})")
    st.markdown("**18) Model confidence**")
    pred = rp.get("prediction")
    if pred:
        st.dataframe(pd.DataFrame([{"Session": h, "Bull %": pred[h]["p_bull"] * 100, "Side %": pred[h]["p_side"] * 100, "Bear %": pred[h]["p_bear"] * 100,
                                    "Range 68%": f"{pred[h]['range68'][0]:.1f}-{pred[h]['range68'][1]:.1f}",
                                    "Range 90%": f"{pred[h]['range90'][0]:.1f}-{pred[h]['range90'][1]:.1f}", "Vol %": pred[h]["sigma"] * 100}
                                   for h in (1, 2, 5) if h in pred]).round(1), hide_index=True)
        st.caption("Per-model (kal, [bear, side, bull]): " + "; ".join(f"{n}: {v}" for n, v in pred[1]["per_model"].items()))
        st.caption("Model confidence = calibrated probability. Aa actual accuracy nathi.")
    else:
        st.caption("AI model prediction nathi (model band ke train na thaya).")
    st.markdown("**19) Historical validation**")
    mm = rp["model"]["metrics"]
    if mm:
        st.write(f"Out-of-sample (badhi stocks, kal na session): {mm['n_predictions']} predictions, {mm['n_signals']} signals")
        if mm.get("directional_accuracy") is not None:
            st.write(f"Direction accuracy {mm['directional_accuracy']*100:.0f}% | win rate {mm['win_rate']*100:.0f}% | profit factor {f2(mm.get('profit_factor'))} | "
                     f"max drawdown {mm['max_drawdown']*100:.1f}% (costs 0.10% ganya)")
        st.write(f"Bullish precision {pc(mm.get('bullish_precision'))} (base {pc(mm['base_up'])}) | bearish precision {pc(mm.get('bearish_precision'))} (base {pc(mm['base_dn'])})")
    else:
        st.caption("Model validation nathi.")
    h = (item.get("report") or {}).get("hist", {}).get("signal") if item.get("report") else None
    if h:
        st.write(f"Aa stock ma same daily signal {h['n']} var: bija divase win {h['win_rate']*100:.0f}%, average {h['avg_ret']*100:+.2f}%")
    st.markdown("**20) Final conclusion**")
    st.write(f"**{rp['conclusion']}** | research score {f2(rp['score'], 0)}/100 | data quality {rp['score_detail']['data_quality'] * 100:.0f}%")
    st.write("Points: " + ", ".join(f"{k} {v:.1f}/{rp['score_detail']['available'][k]:g}" for k, v in rp["score_detail"]["points"].items()))
    if rp["missing"]:
        st.caption("Missing data: " + ", ".join(rp["missing"]))
    st.caption("Score = research strength indicator, profit ni probability nathi. Guarantee nathi. Capital preservation pehla.")


def show_models_panel(R):
    mi = R.get("models") or {}
    with st.expander("AI models ni validation (out-of-sample)"):
        if not mi.get("bundle"):
            st.caption("AI models chalu nathi" + (f": {mi['error']}" if mi.get("error") else "."))
            return
        st.write(f"{mi['stocks']} F&O stocks, {mi['rows']:,} daily samples | regime: {mi.get('regime')} | trained {mi['trained_at'].strftime('%H:%M')} IST")
        st.write("Models: " + ", ".join(n for n, ok in mi["available"].items() if ok))
        st.caption("LSTM nathi vaparyu (free hosting ma bhari, ane thodo data ma overfit). Tena badle MLP neural network. Walk-forward, purged validation, isotonic calibration.")
        rows = []
        for h, b in mi["bundle"].items():
            m = (b or {}).get("metrics")
            if m:
                rows.append({"Horizon": f"{h} session", "Predictions": m["n_predictions"], "Signals": m["n_signals"],
                             "Dir acc %": (m.get("directional_accuracy") or 0) * 100, "Bull prec %": (m.get("bullish_precision") or 0) * 100,
                             "Bear prec %": (m.get("bearish_precision") or 0) * 100, "Win %": (m.get("win_rate") or 0) * 100,
                             "PF": m.get("profit_factor") or 0, "MaxDD %": (m.get("max_drawdown") or 0) * 100,
                             "LogLoss vs base": m["logloss"] - m["logloss_baseline"]})
        if rows:
            st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
        m1 = ((mi["bundle"].get(1) or {}).get("metrics") or {}).get("by_regime")
        if m1:
            st.markdown("**Regime pramane (1 session)**")
            st.dataframe(pd.DataFrame([{"Regime": k, "n": v["n"], "Win %": v["win_rate"] * 100, "Avg net %": v["avg_net"] * 100} for k, v in m1.items()]).round(2), hide_index=True)
        st.caption("Accuracy tyare j sachi gani shakay jyare sufficient out-of-sample namuna hoy. 70-75% accuracy no koi daavo nathi.")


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
with st.expander("Settings ane risk management", expanded=False):
    capital = st.number_input("Capital (₹)", min_value=10000, value=100000, step=10000)
    risk_pct = st.slider("Ek trade ma max nuksan (% of capital)", 0.25, 2.0, 1.0, 0.25)
    daily_pct = st.slider("Aakha din no max nuksan (% of capital)", 0.5, 5.0, 2.0, 0.5)
    max_trades = st.slider("Max trades per day", 1, 5, 3)
    min_score = st.slider("Minimum research score (100 ma thi)", 50, 85, 60, 5)
    intraday_n = st.slider("Intraday check (strongest stocks)", 10, 50, 30, 5)
    deep_n = st.slider("Deep check (news, fundamentals, options)", 4, 20, 10, 2)
    use_options = st.checkbox("Options + futures analysis (OI / PCR / max pain / premium)", value=True)
    quality = st.radio("Analysis quality", ["fast", "full"], format_func=lambda x: {"fast": "Fast (bhalaman, ~4-8 min)", "full": "Full (moti AI models + puri option chain, vadhu time)"}[x], horizontal=False)
    use_models = st.checkbox("AI models (RF, XGBoost, LightGBM, MLP, statistical) - roj ek var ~2-3 minute", value=True)

with st.expander("Notification ane auto-monitor", expanded=False):
    st.caption("1) Phone ma free 'ntfy' app install karo. 2) App ma Subscribe > tamaro lambo random topic nakho "
               "(jemke om-scan-7391-xk2p). 3) Ahi pan te j topic nakho. Topic ek password jevo chhe, koi ne na aapo.")
    topic = st.text_input("ntfy topic", value=st.session_state.get("topic", ""), key="topic_in")
    st.session_state["topic"] = topic
    app_url = st.text_input("App ni link (optional, notification par tap karta khule)", key="url_in")
    notify_on = st.checkbox("Research setup + GO verdict vala trade ni notification moklo", value=True)
    if st.button("Test notification moklo"):
        if not valid_topic(topic):
            st.error("Topic 8-64 akshar no hovo joiye (a-z, 0-9, - _).")
        elif send_ntfy(topic, "Scanner test", "Notification barabar chale chhe ✅", 3):
            st.success("Moklyu. Phone ma ntfy app ma jovo.")
        else:
            st.error("Nathi gayu. Internet ke topic check karo.")
    monitor = st.checkbox("Auto-monitor (market chalu hoy tyare har thodi minute nu fast rescan)")
    every = st.slider("Har kitna minute", 3, 15, 5)
    st.caption("Aa phone ma app khuli ane screen chalu hoy tyare j chale chhe. Screen band thay to monitor ane notification band.")

st.caption(f"IST: {ist.now().strftime('%a %d %b %H:%M')}")
t_now = ist.now()
if not ist.market_open(t_now):
    st.warning("Market abhi band chhe. Last session no data par analysis thase.")
elif t_now.time() < ist.dt.time(9, 30):
    st.warning("Pehla 15 min ma trade na lo - swing vadhu hoy chhe.")
elif t_now.time() > ist.dt.time(14, 45):
    st.warning("Din na ant ma navi trade na lo.")


def notify_new(R):
    if not (notify_on and valid_topic(topic)):
        return
    sent = st.session_state.setdefault("notified", {})
    day = str(ist.today())
    items = [(v["name"], v) for v in R["indices"] if v["plan"]["signal"] != "NO TRADE"]
    items += [(r["name"], r) for r in R["taken"]]
    for name, it in items:
        sig = it["plan"]["signal"]
        if (it.get("report") or {}).get("verdict") != "GO" or not (it.get("research") or {}).get("signal") or f"{day}:{name}:{sig}" in sent:
            continue
        ok = send_ntfy(topic, f"{name} {sig} - GO", idea_text(name, it), 4,
                       ["green_circle" if sig == "CALL" else "red_circle"], click=app_url or None)
        if ok:
            sent[f"{day}:{name}:{sig}"] = True


# ---------------- SCAN ----------------
st.caption("Scan ma ~200 F&O stocks + Nifty, Bank Nifty, Sensex. Pehlo scan roj ~4-8 minute, pachhi scan ~1-3 minute (AI models roj ek var train thay). Scan server par chale chhe, etle screen band thay to pan chalu rahe.")
R = st.session_state.get("result")
full = st.button("🔍 Akha market no scan karo", type="primary", use_container_width=True)
due = bool(monitor and R and ist.market_open() and time.time() >= st.session_state.get("next_scan", 0))
if full or due:
    try:
        master = load_master()
        cfg = {"capital": capital, "risk_pct": risk_pct, "daily_loss_pct": daily_pct, "max_trades": max_trades,
               "min_score": min_score, "use_options": use_options, "intraday_n": intraday_n, "deep_n": deep_n,
               "use_models": use_models, "quality": quality}
        jobs.start(api, cfg, master, None if full else R, run_scan)
    except Exception as e:
        st.error(f"Scan start na thayo: {e}")
job = jobs.current()
if job and job["status"] == "running":
    el = time.time() - job["started"]
    st.progress(min(job["done"] / job["total"], 1.0), text=f"{job['label']} ({job['done']:.0f}/{job['total']}) - {el / 60:.1f} min")
    st.info("Scan server par chale chhe. Screen band thay ke app badlo to pan scan chalu rahe chhe. Pachhi aa j link kholi ne login karo.")
    time.sleep(2)
    st.rerun()
elif job and job["status"] == "error":
    st.error("Scan fail: " + job["error"])
elif job and job["status"] == "done" and st.session_state.get("applied_job") != job["id"]:
    R = job["result"]
    st.session_state["result"], st.session_state["applied_job"] = R, job["id"]
    st.session_state["next_scan"] = time.time() + every * 60
    notify_new(R)

if R:
    st.caption(f"Last scan: {R['scanned_at'].strftime('%H:%M:%S')} IST")
    tm = R.get("timings")
    if tm:
        names = {"global": "Global/FII/Delivery", "indices": "Indices", "daily_universe": "Badha F&O daily data",
                 "intraday": "Intraday (strong stocks)", "web_prefetch": "News/Fundamentals", "models_wait": "AI models (wait)",
                 "deep_research": "Deep research", "scenarios": "Scenario analysis"}
        with st.expander(f"Scan ma time: {tm.get('total', 0) / 60:.1f} minute"):
            st.dataframe(pd.DataFrame([{"Stage": names.get(k, k), "Seconds": v} for k, v in tm.items() if k != "total"]), hide_index=True)
            st.caption("Je stage sauthi vadhu time le te ahi dekhay. Slow lage to aa table mane moklo.")
    M = R["market"]
    st.subheader(f"1) Market: {M['label']} ({M['score']:+d})")
    lines = []
    if M["global"]:
        lines.append(f"**Global:** {M['global'][0]:+d} - " + "; ".join(M["global"][1]))
    b = M["breadth"]
    if b["n"]:
        lines.append(f"**Breadth ({b['n']} F&O stocks):** {b['adv']} vadhya, {b['dec']} ghatya, {b['above20']:.0f}% EMA20 uparna")
    if M["pcr"]:
        p = M["pcr"]
        lines.append(f"**Nifty PCR:** {p['pcr']:.2f} | OI support {p['support']:.0f} | resistance {p['resistance']:.0f}")
    if M["fii"]:
        f = M["fii"]
        lines.append(f"**FII net:** ₹{f['fii']:,.0f} Cr | **DII net:** ₹{f.get('dii', 0):,.0f} Cr ({f.get('date', '')})")
    st.markdown("  \n".join(lines) or "Market data nathi malyo.")
    for n in R["notes"]:
        st.caption("⚠️ " + n)

    st.subheader("2) Indices")
    for v in R["indices"]:
        sc, p = v["sc"], v["plan"]
        with st.container(border=True):
            if not sc:
                st.markdown(f"### {v['name']}: data nathi malyo")
                continue
            icon = "🟢" if p["signal"] == "CALL" else "🔴" if p["signal"] == "PUT" else "⚪"
            st.markdown(f"### {icon} {v['name']} - {p['signal']}")
            st.write(f"Spot ₹{sc['close']:.2f} | quick technical {sc['score']:+d}")
            show_research_head(v)
            if p["signal"] != "NO TRADE":
                show_plan(v, use_options)
                show_report(v)
            with st.expander("20-point research report"):
                render_report(v)
            if v.get("chain"):
                c = v["chain"]
                st.caption(f"PCR {c['pcr']:.2f} | OI support {c['support']:.0f} | resistance {c['resistance']:.0f} (expiry {c['expiry']})")
            with st.expander("Karan"):
                for x in sc["reasons"]:
                    st.write("• " + x)

    if R["sectors"]:
        st.subheader("3) Sectors")
        sdf = pd.DataFrame([{"Sector": k, "Score": v[0], "Detail": v[1]} for k, v in R["sectors"].items()])
        st.dataframe(sdf.sort_values("Score", ascending=False), hide_index=True)

    st.subheader(f"4) Stock ideas: {len(R['taken'])}")
    st.caption(f"Risk use: ₹{R['risk_used']:.0f} / daily limit ₹{R['risk_limit']:.0f}")
    if not R["taken"]:
        st.info("Aaje koi clear setup nathi - NO TRADE pan ek valid decision chhe.")
    for r in R["taken"]:
        p, sc = r["plan"], r["sc"]
        icon = "🟢" if p["signal"] == "CALL" else "🔴"
        with st.container(border=True):
            st.markdown(f"### {icon} {r['name']} - {p['signal']}")
            show_research_head(r)
            show_plan(r, use_options)
            show_report(r)
            with st.expander("20-point research report"):
                render_report(r)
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

    deep = [r for r in R["rows"] if r.get("research")]
    if deep:
        st.subheader("5) Research karela stocks")
        st.dataframe(pd.DataFrame([{"Stock": r["name"], "Conclusion": r["research"]["conclusion"],
                                    "Score": round(r["research"]["score"], 0) if r["research"].get("score") is not None else None,
                                    "Signal": r["plan"]["signal"]} for r in deep]).sort_values("Score", ascending=False, na_position="last"),
                     hide_index=True)
        pick = st.selectbox("Pura 20-point report jovo", [r["name"] for r in deep])
        render_report(next(r for r in deep if r["name"] == pick))
    show_models_panel(R)

    st.subheader(f"6) Akha F&O market ({R['universe']} stocks)")
    rk = pd.DataFrame(R["ranks"])
    if not rk.empty:
        show = rk[["name", "score", "chg", "vol_ratio", "rsi"]].rename(
            columns={"name": "Stock", "score": "Score", "chg": "Chg %", "vol_ratio": "Vol x", "rsi": "RSI"}).round(2)
        st.markdown("**Sauthi strong (bullish)**")
        st.dataframe(show.sort_values("Score", ascending=False).head(15), hide_index=True)
        st.markdown("**Sauthi weak (bearish)**")
        st.dataframe(show.sort_values("Score").head(15), hide_index=True)
        with st.expander("Badha stocks"):
            st.dataframe(show.sort_values("Score", ascending=False), hide_index=True)

# ---------------- AUTO-MONITOR LOOP ----------------
if monitor and R:
    if ist.market_open():
        left = max(0, int(st.session_state.get("next_scan", 0) - time.time()))
        st.info(f"🔄 Auto-monitor chalu. Next rescan {left} second ma. Aa page khuli ane screen chalu rakho.")
        time.sleep(min(max(left, 1), 30))
        st.rerun()
    else:
        st.info("Market band chhe, etle auto-monitor pause chhe.")
