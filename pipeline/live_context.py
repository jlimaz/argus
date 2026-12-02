"""Turn a live listening snapshot into the text the chat model answers from.

The chat never sees raw rows; it reads this summary: what each stop heard over the last
few passes, the alerts, and the rules for answering.
"""

from pipeline.lookup import EXPECTED, REVIEW, UNKNOWN

NAMES = {
    "fm_broadcast": "FM radio",
    "wifi": "Wi-Fi",
    "bluetooth": "Bluetooth",
    "cellular": "Cellular (phone network)",
    "keyfob_ook": "Key fob or sensor (simple on-off signal)",
    "carrier": "Steady tone (a carrier with no data)",
    "psk": "Digital signal (phase-keyed)",
    "qam": "Digital signal (QAM)",
    "unknown": "Unknown",
}
GROUP_WORDS = {REVIEW: "needs a look", UNKNOWN: "does not match what usually uses this band", EXPECTED: "normal here"}
MAX_SIGNALS_PER_STOP = 4

RULES = """How to answer:
- This is a receive-only listening post. Argus names the type of each signal; it never decodes or reads content.
- "Unknown" means the classifier was not confident enough to name it. Say so plainly; do not guess a type.
- A label heard in most of the recent passes is steady; one heard once may be a passing device or a misread.
- The "rule" is a separate hand-written check shown for reference; when it disagrees with the model, mention both.
- Only the alerts above need a look. A site-check note on a single signal is a detail, not an alert; when there are no alerts, say nothing unusual was seen.
- Alerts mean "needs a look", never "hostile" or "attack". Give the reason and the next step from the alert.
- Distances come from signal strength alone: rough (a factor of 2 either way is normal; walls and people change it) and they never give a direction. Say "roughly" and give the range as written. With no distance, say it is not calibrated.
- Use plain words for people who are not radio experts. Give frequencies in MHz or GHz."""


def name(label):
    return NAMES.get(label, label or "Unknown")


def mhz(hertz):
    if hertz is None:
        return "?"
    return f"{hertz / 1e9:.3f} GHz" if hertz >= 1e9 else f"{hertz / 1e6:.3f} MHz"


def _stop_lines(stop):
    head = f"- {stop['name']} ({mhz(stop['frequency_hz'])})"
    seen = stop.get("seen") or []
    if seen:
        parts = [
            f"{name(row['name'])}, heard in {row['passes']} of the last {row['of']} passes"
            f" (mean confidence {row['confidence']:.2f}{', steady' if row['steady'] else ''})"
            for row in seen
        ]
        head += ": " + "; ".join(parts)
    else:
        head += ": nothing named in recent passes"
    lines = [head]
    signals = stop.get("signals") or []
    if not signals:
        lines.append("  Latest pass: nothing above the noise.")
    for signal in signals[:MAX_SIGNALS_PER_STOP]:
        text = f"  Latest pass: {name(signal['class'])} at {mhz(signal['frequency_hz'])}"
        if signal.get("bandwidth_hz"):
            text += f", {signal['bandwidth_hz'] / 1e6:.2f} MHz wide"
        text += f", {signal['snr_db']:.0f} dB above the noise, confidence {signal['confidence']:.2f}"
        if signal["class"] == "unknown" and signal.get("guess"):
            text += f" (best guess {name(signal['guess'])}, too unsure to name)"
        if signal.get("rule_class"):
            text += f"; rule check says {name(signal['rule_class'])}"
        if signal.get("triage"):
            text += f"; site check: {GROUP_WORDS.get(signal['triage'], signal['triage'])}"
        if signal.get("distance"):
            text += f"; roughly {signal['distance'].lstrip('~')} away (from signal strength)"
        lines.append(text + ".")
    if len(signals) > MAX_SIGNALS_PER_STOP:
        lines.append(f"  ...and {len(signals) - MAX_SIGNALS_PER_STOP} weaker signals.")
    wifi = stop.get("wifi") or {}
    if wifi.get("frames"):
        text = f"  Wi-Fi frames in the latest look: {wifi['frames']}"
        if wifi.get("distance"):
            text += f"; the strongest is roughly {wifi['distance'].lstrip('~')} away (from signal strength)"
        lines.append(text + ".")
    return lines


def _alert_lines(alerts):
    if not alerts:
        return ["Alerts: none. Nothing unusual has been seen so far."]
    lines = ["Alerts (newest first):"]
    for alert in alerts:
        state = "active" if alert["active"] else f"cleared at {alert.get('cleared', '?')}"
        lines.append(
            f"- {alert['title']} at {mhz(alert['frequency_hz'])} ({alert['stop']}), first seen {alert['first_seen']},"
            f" last seen {alert['last_seen']}, {state}. Why: {alert['reason']} Next step: {alert['check_next']}"
        )
    return lines


def build_live_context(snapshot):
    source = snapshot.get("describe") or snapshot.get("source") or "the radio"
    state = "listening now" if snapshot.get("listening") else "stopped"
    lines = [
        f"Argus live listening ({state}), from {source}. Started {snapshot.get('started_at')},"
        f" {snapshot.get('passes', 0)} full passes over {len(snapshot.get('stops', [])) + len(snapshot.get('pending', []))}"
        " frequencies so far.",
    ]
    if snapshot.get("error"):
        lines.append(f"The radio stopped with an error: {snapshot['error']}")
    lines.append("")
    lines += _alert_lines(snapshot.get("alerts") or [])
    lines.append("")
    lines.append("What each frequency heard:")
    for stop in snapshot.get("stops") or []:
        lines += _stop_lines(stop)
    if snapshot.get("pending"):
        lines.append(f"Not listened to yet: {', '.join(snapshot['pending'])}.")
    lines.append("")
    lines.append(RULES)
    return "\n".join(lines)


def build_live_summary(snapshot):
    heard = sorted({row["name"] for stop in snapshot.get("stops") or [] for row in stop.get("seen") or []})
    return {
        "kind": "live",
        "source": snapshot.get("source"),
        "passes": snapshot.get("passes", 0),
        "heard": [name(label) for label in heard],
        "alerts": sum(1 for alert in snapshot.get("alerts") or [] if alert["active"]),
    }
