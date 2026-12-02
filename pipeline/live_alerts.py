"""Alerts for the live radio: tell a non-expert the moment something needs a look.

The classifier names a signal type; it cannot judge intent. So an alert never says
"hostile": it says what was seen, why it stands out, and what to check next. Three rules,
each checked on every stop as soon as it is heard:

- site: the site check (`pipeline.lookup`) puts a signal under "needs review", such as
  anything on GPS or on the site's restricted list. Its "Possible drone" guess is left out
  live: on the team's room recordings it fired on everyday 2.4 GHz Wi-Fi and Bluetooth,
  about once a pass, with no drone in the room.
- jamming: a wide signal that covers a shared band (ISM, unlicensed 5 GHz) all the time,
  several passes in a row. FM broadcast and phone networks are always on by design, so
  their stops are not judged.
- unknown: in a shared band, a signal the model cannot name keeps coming back at the
  same frequency, and the site check does not call it normal for that band. Broadcast and
  phone bands are full of licensed transmitters the model often cannot name (FM stations
  were the false alarms on the room recordings), so they are not judged.

Each alert is raised once (same rule, stop and frequency within 1 MHz), then kept up to date, and
marked cleared once it has not been seen for a few passes.
"""

from collections import defaultdict, deque
from datetime import datetime, timezone

from pipeline.lookup import EXPECTED, REVIEW, check, load_bands, load_site

#: Passes remembered per stop, for the "keeps coming back" rule and for clearing.
WINDOW = 5
#: Passes (of WINDOW) an unknown signal must be in before it is an alert.
UNKNOWN_PASSES = 4
#: Two detections this close (Hz) count as the same signal.
SAME_SIGNAL_HZ = 1e6
#: Jamming: at least this wide (Hz), on for at least this share of the capture, this many passes in a row.
JAMMING_MIN_WIDTH_HZ = 15e6
JAMMING_MIN_DUTY = 0.95
JAMMING_PASSES = 3
#: Bands where traffic comes and goes, so a signal that never stops stands out.
#: Names from `mcls.contracts.band_of`, as each stop reports them.
SHARED_BANDS = {"ism_433", "ism_915", "ism_2400", "unii_5ghz", "ism_5800"}
#: Site-check titles that are not raised live (see the module docstring).
QUIET_SITE_TITLES = {"Possible drone"}
#: How urgent each rule is. Critical alerts take the banner at the top of the page.
SEVERITY = {"site": "critical", "jamming": "critical", "unknown": "warning"}
SEVERITY_RANK = {"critical": 0, "warning": 1}

JAMMING_TITLE = "Possible jamming"
JAMMING_REASON = "A wide signal is covering this whole band all the time, which shared bands normally do not see."
JAMMING_NEXT = "Check whether Wi-Fi, Bluetooth or sensors on this band still work, and note the time."
UNKNOWN_TITLE = "Unknown signal that keeps coming back"
UNKNOWN_REASON = "Something keeps transmitting here that the model cannot name."
UNKNOWN_NEXT = "Look it up by frequency and width in Artemis-DB (sigidwiki); it may be a device we have not listed."


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")




def _is_jamming_like(burst):
    return (
        (burst.get("bandwidth_hz") or 0) >= JAMMING_MIN_WIDTH_HZ
        and (burst.get("duty_cycle") or 0) >= JAMMING_MIN_DUTY
        and burst.get("rule_class") != "cellular"
    )


class AlertTracker:
    """Watches every stop result and keeps the list of alerts."""

    def __init__(self, bands=None, site=None, clock=_now):
        self.bands = bands if bands is not None else load_bands()
        self.site = site if site is not None else load_site()
        self.clock = clock
        self._alerts = {}
        self._history = defaultdict(lambda: deque(maxlen=WINDOW))  # stop -> recent burst lists
        self._passes = defaultdict(int)  # stop -> results seen so far

    def triage(self, burst):
        """The site check for one signal: expected, unknown or needs_review, with its reason."""
        return check(burst, self.bands, self.site)

    def observe(self, stop, frequency_hz, band, bursts):
        """Check one stop's result. Adds `triage` to each burst; returns the alerts raised just now."""
        self._passes[stop] += 1
        now_pass = self._passes[stop]
        for burst in bursts:
            if "triage" not in burst:
                burst["triage"] = self.triage(burst)
        history = self._history[stop]
        history.append(bursts)
        raised = []

        def sighting(kind, freq, title, reason, check_next):
            alert = self._find(kind, stop, freq)
            now = self.clock()
            if alert is None:
                key = f"{kind}:{stop}:{freq / 1e6:.3f}"
                alert = {
                    "id": key,
                    "kind": kind,
                    "severity": SEVERITY[kind],
                    "title": title,
                    "reason": reason,
                    "check_next": check_next,
                    "stop": stop,
                    "frequency_hz": freq,
                    "first_seen": now,
                }
                self._alerts[key] = alert
                raised.append(alert)
            elif not alert["active"]:
                raised.append(alert)  # back after being cleared
            alert.pop("cleared", None)
            alert.update(last_seen=now, active=True, _pass=now_pass)

        for burst in bursts:
            result = burst["triage"]
            if result["triage"] == REVIEW and result["title"] not in QUIET_SITE_TITLES:
                sighting("site", burst["center_frequency_hz"], result["title"], result["reason"], result["check_next"])

        if band in SHARED_BANDS and len(history) >= JAMMING_PASSES:
            recent = list(history)[-JAMMING_PASSES:]
            if all(any(_is_jamming_like(b) for b in result) for result in recent):
                sighting("jamming", frequency_hz, JAMMING_TITLE, JAMMING_REASON, JAMMING_NEXT)

        for burst in bursts if band in SHARED_BANDS else ():
            if not self._unknown(burst):
                continue
            freq = burst["center_frequency_hz"]
            heard = sum(
                any(self._unknown(b) and abs(b["center_frequency_hz"] - freq) <= SAME_SIGNAL_HZ for b in result)
                for result in history
            )
            if heard >= UNKNOWN_PASSES:
                sighting("unknown", freq, UNKNOWN_TITLE, UNKNOWN_REASON, UNKNOWN_NEXT)

        for alert in self._alerts.values():
            if alert["stop"] == stop and alert["active"] and now_pass - alert["_pass"] >= WINDOW:
                alert["active"] = False
                alert["cleared"] = self.clock()
        return raised

    def _find(self, kind, stop, frequency_hz):
        """The alert already raised for this signal: same rule and stop, within SAME_SIGNAL_HZ."""
        for alert in self._alerts.values():
            if (alert["kind"] == kind and alert["stop"] == stop
                    and abs(alert["frequency_hz"] - frequency_hz) <= SAME_SIGNAL_HZ):
                return alert
        return None

    @staticmethod
    def _unknown(burst):
        return burst.get("class") == "unknown" and burst.get("triage", {}).get("triage") != EXPECTED

    def alerts(self):
        """Every alert: active first, then critical before warning, then newest first."""
        public = [{k: v for k, v in alert.items() if not k.startswith("_")} for alert in self._alerts.values()]
        public.sort(key=lambda alert: alert["first_seen"], reverse=True)
        public.sort(key=lambda alert: (not alert["active"], SEVERITY_RANK[alert["severity"]]))
        return public
