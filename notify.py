"""Push notifications to the phone through ntfy.sh (free). Topic acts like a password: use a long random one."""
import re
import requests

TOPIC_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")


def valid_topic(topic):
    return bool(topic and TOPIC_RE.fullmatch(topic.strip()))


def send_ntfy(topic, title, message, priority=4, tags=None, click=None, post=requests.post):
    if not valid_topic(topic):
        return False
    payload = {"topic": topic.strip(), "title": title, "message": message, "priority": priority}
    if tags:
        payload["tags"] = tags
    if click:
        payload["click"] = click
    try:
        return post("https://ntfy.sh", json=payload, timeout=10).status_code == 200
    except Exception:
        return False


def idea_text(name, item):
    """item = row/index dict with plan, opt, report, research."""
    p, o, rep = item["plan"], item.get("opt"), item.get("report") or {}
    rs = item.get("research") or {}
    score = rs.get("score")
    lines = [f"{name} {p['signal']} | {rs.get('conclusion', '')} | research {score:.0f}/100 | verdict {rep.get('verdict', 'n/a')}"
             if score is not None else f"{name} {p['signal']} | verdict {rep.get('verdict', 'n/a')}",
             f"Entry {p['entry']:.2f} SL {p['sl']:.2f} T1 {p['t1']:.2f} T2 {p['t2']:.2f}"]
    if o and o.get("lots", 0) > 0:
        lines.append(f"Option {o['symbol']} premium {o['entry']:.2f} SL {o['sl']:.2f} T1 {o['t1']:.2f} "
                     f"T2 {o['t2']:.2f} | {o['lots']} lot, max loss Rs {o['max_loss']:.0f}")
    pr = (rs.get("prediction") or {}).get(1)
    if pr:
        lines.append(f"AI (calibrated) kal: bull {pr['p_bull']*100:.0f}% bear {pr['p_bear']*100:.0f}% side {pr['p_side']*100:.0f}%")
    mc = (rep.get("mc") or {}).get("edge1")
    if mc:
        lines.append(f"Scenario: T1 pehla {mc['p_t1']*100:.0f}%, SL pehla {mc['p_sl']*100:.0f}%")
    lines.append("Idea chhe, guarantee nathi. Order pehla live price check karo.")
    return "\n".join(lines)
