from pipeline.live_alerts import JAMMING_PASSES, UNKNOWN_PASSES, WINDOW, AlertTracker
from pipeline.lookup import load_bands, load_site

BANDS = load_bands()
SITE = load_site()


def tracker():
    ticks = iter(range(10_000))
    return AlertTracker(BANDS, SITE, clock=lambda: f"t{next(ticks):05d}")


def burst(freq, width=1e6, duty=0.5, cls="wifi", **extra):
    return {"center_frequency_hz": freq, "bandwidth_hz": width, "duty_cycle": duty, "class": cls,
            "modulation": "unknown", "hopping": False, **extra}


def test_signal_on_gps_raises_a_site_alert_at_once():
    t = tracker()
    raised = t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.42e6, width=2e6)])
    assert [alert["kind"] for alert in raised] == ["site"]
    assert raised[0]["title"] == "Something on GPS"
    assert raised[0]["check_next"]


def test_same_alert_is_raised_once():
    t = tracker()
    t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.42e6, width=2e6)])
    again = t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.45e6, width=2e6)])
    assert again == []
    assert len(t.alerts()) == 1


def test_possible_drone_guess_is_not_raised_live():
    t = tracker()
    # A narrow hopping signal at 2.4 GHz: the site check's "Possible drone" guess.
    raised = t.observe("Wi-Fi ch 6", 2437e6, "ism_2400", [burst(2440e6, width=1e6, hopping=True)])
    assert all(alert["title"] != "Possible drone" for alert in raised)


def test_jamming_needs_several_passes_in_a_row():
    t = tracker()
    wide = [burst(2437e6, width=18e6, duty=1.0, cls="unknown")]
    for _ in range(JAMMING_PASSES - 1):
        assert not [a for a in t.observe("Wi-Fi ch 6", 2437e6, "ism_2400", wide) if a["kind"] == "jamming"]
    raised = t.observe("Wi-Fi ch 6", 2437e6, "ism_2400", wide)
    assert [a["kind"] for a in raised if a["kind"] == "jamming"] == ["jamming"]


def test_jamming_ignores_always_on_bands():
    t = tracker()
    wide = [burst(98e6, width=18e6, duty=1.0, cls="fm_broadcast")]
    for _ in range(JAMMING_PASSES + 2):
        t.observe("FM radio", 98e6, "fm_broadcast", wide)
    assert not [a for a in t.alerts() if a["kind"] == "jamming"]


def test_unknown_must_keep_coming_back():
    t = tracker()
    odd = [burst(433.5e6, width=2e6, cls="unknown")]  # too wide for 433 MHz sensors
    raised = []
    for _ in range(UNKNOWN_PASSES - 1):
        raised += t.observe("433 MHz sensors", 433.92e6, "ism_433", odd)
    assert not [a for a in raised if a["kind"] == "unknown"]
    raised = t.observe("433 MHz sensors", 433.92e6, "ism_433", odd)
    assert [a["kind"] for a in raised] == ["unknown"]


def test_alert_clears_after_silent_passes_and_comes_back():
    t = tracker()
    t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.42e6, width=2e6)])
    for _ in range(WINDOW):
        t.observe("GPS", 1575.42e6, "gnss_l1", [])
    [alert] = t.alerts()
    assert alert["active"] is False and alert["cleared"]
    raised = t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.42e6, width=2e6)])
    assert raised and raised[0]["active"] and "cleared" not in raised[0]


def test_active_alerts_come_first():
    t = tracker()
    t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.42e6, width=2e6)])
    for _ in range(WINDOW):
        t.observe("GPS", 1575.42e6, "gnss_l1", [])
    odd = [burst(433.5e6, width=2e6, cls="unknown")]  # too wide for 433 MHz sensors
    for _ in range(UNKNOWN_PASSES):
        t.observe("433 MHz sensors", 433.92e6, "ism_433", odd)
    assert [a["active"] for a in t.alerts()] == [True, False]


def test_unknowns_in_broadcast_bands_are_not_raised():
    t = tracker()
    odd = [burst(99.5e6, width=2e6, cls="unknown")]
    for _ in range(UNKNOWN_PASSES + 1):
        t.observe("FM radio", 98e6, "fm_broadcast", odd)
    assert t.alerts() == []


def test_nearby_detections_share_one_alert():
    t = tracker()
    for freq in (433.5e6, 434.1e6, 433.6e6, 434.2e6, 433.5e6):
        t.observe("433 MHz sensors", 433.92e6, "ism_433", [burst(freq, width=2e6, cls="unknown")])
    assert len(t.alerts()) == 1


def test_each_rule_has_a_severity():
    t = tracker()
    t.observe("GPS", 1575.42e6, "gnss_l1", [burst(1575.42e6, width=2e6)])
    odd = [burst(433.5e6, width=2e6, cls="unknown")]
    for _ in range(UNKNOWN_PASSES):
        t.observe("433 MHz sensors", 433.92e6, "ism_433", odd)
    by_kind = {a["kind"]: a["severity"] for a in t.alerts()}
    assert by_kind == {"site": "critical", "unknown": "warning"}
    assert t.alerts()[0]["severity"] == "critical"
