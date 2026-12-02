import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from pipeline import server
from pipeline.live_alerts import AlertTracker
from pipeline.live_context import build_live_context, build_live_summary
from pipeline.live_session import LiveSession, Rig
from pipeline.lookup import load_bands, load_site

BANDS, SITE = load_bands(), load_site()
STOPS = [SimpleNamespace(name="FM radio", frequency_hz=98e6), SimpleNamespace(name="Wi-Fi ch 6", frequency_hz=2437e6)]


def fake_result(stop):
    if stop.name == "FM radio":
        bursts = [{"center_frequency_hz": 98.1e6, "bandwidth_hz": 200e3, "snr_db": 30.0, "duty_cycle": 1.0,
                   "class": "fm_broadcast", "confidence": 0.9, "modulation": "FM", "rule_class": "fm_broadcast"}]
    else:
        bursts = [{"center_frequency_hz": 2437e6, "bandwidth_hz": 18e6, "snr_db": 12.0, "duty_cycle": 0.3,
                   "class": "unknown", "confidence": 0.4, "label_guess": "wifi", "modulation": "OFDM"}]
    return {"band": "x", "spectrum_db": [0.0] * 64, "peak_db": 30.0, "bursts": bursts, "hidden": 0}


def fake_rig(max_passes=None, fail_after=None):
    calls = {"n": 0}
    done = threading.Event()

    def step(stop):
        calls["n"] += 1
        if fail_after is not None and calls["n"] > fail_after:
            raise RuntimeError("The HackRF was unplugged.")
        if max_passes is not None and calls["n"] > max_passes * len(STOPS):
            done.set()
            time.sleep(0.01)
        return fake_result(stop)

    return lambda source: Rig(STOPS, step, f"fake {source}"), calls


def session(factory, **kwargs):
    return LiveSession(rig_factory=factory, tracker_factory=lambda: AlertTracker(BANDS, SITE), **kwargs)


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_listen_fills_stops_and_steady_labels():
    factory, calls = fake_rig()
    live = session(factory)
    live.start("replay")
    assert wait_for(lambda: live.snapshot()["passes"] >= 3)
    snap = live.stop()
    assert snap["listening"] is False
    assert snap["source"] == "replay"
    fm = snap["stops"][0]
    assert fm["name"] == "FM radio" and len(fm["spectrum_db"]) == 64
    assert fm["seen"][0]["name"] == "fm_broadcast" and fm["seen"][0]["steady"]
    assert fm["signals"][0]["rule_class"] == "fm_broadcast"
    # Unknowns are not listed as heard.
    assert snap["stops"][1]["seen"] == []


def test_second_start_is_refused():
    factory, _ = fake_rig()
    live = session(factory)
    live.start("radio")
    try:
        with pytest.raises(RuntimeError):
            live.start("radio")
    finally:
        live.stop()


def test_unknown_source_is_refused():
    factory, _ = fake_rig()
    with pytest.raises(ValueError):
        session(factory).start("satellite")


def test_radio_error_stops_cleanly_with_a_message():
    factory, _ = fake_rig(fail_after=3)
    live = session(factory)
    live.start("radio")
    assert wait_for(lambda: not live.listening)
    snap = live.snapshot()
    assert snap["listening"] is False
    assert "unplugged" in snap["error"]


def test_context_names_what_was_heard_and_the_rules():
    factory, _ = fake_rig()
    live = session(factory)
    live.start("radio")
    assert wait_for(lambda: live.snapshot()["passes"] >= 1)
    snap = live.stop()
    text = build_live_context(snap)
    assert "FM radio" in text and "98.100 MHz" in text
    assert "Alerts: none" in text
    assert "never decodes" in text
    assert "best guess Wi-Fi" in text
    summary = build_live_summary(snap)
    assert summary["kind"] == "live" and "FM radio" in summary["heard"]


def test_context_lists_alerts():
    snap = {"listening": True, "source": "radio", "passes": 2, "started_at": "t0", "stops": [], "pending": [],
            "alerts": [{"title": "Something on GPS", "frequency_hz": 1575.42e6, "stop": "GPS", "first_seen": "t1",
                        "last_seen": "t2", "active": True, "reason": "Any signal here is odd.",
                        "check_next": "Check GPS receivers."}]}
    text = build_live_context(snap)
    assert "Something on GPS at 1.575 GHz" in text and "Check GPS receivers." in text


@pytest.fixture
def client(monkeypatch):
    factory, _ = fake_rig()
    live = session(factory, on_update=server._live_update)
    monkeypatch.setattr(server, "_live", live)
    monkeypatch.setattr(server, "_active", None)
    yield TestClient(server.app)
    live.stop()


def test_live_endpoints_feed_the_chat_context(client):
    started = client.post("/live/start", json={"source": "replay"})
    assert started.status_code == 200
    assert client.post("/live/start", json={"source": "replay"}).status_code == 409
    assert wait_for(lambda: client.get("/live").json()["passes"] >= 1)
    context = client.get("/context").json()
    assert context["active"] is True and context["running"] is False
    assert "Argus live listening" in context["context"]
    stopped = client.post("/live/stop").json()
    assert stopped["listening"] is False
    assert "stopped" in client.get("/context").json()["context"]


def test_live_start_with_bad_source_is_a_400(client):
    response = client.post("/live/start", json={"source": "satellite"})
    assert response.status_code == 400
    assert "satellite" in response.json()["error"]


def test_snapshot_lists_the_plan_and_device():
    factory, _ = fake_rig()
    live = session(lambda source: Rig(STOPS, factory(source).step, "fake", {"kind": "replay", "name": "x"}))
    live.start("replay")
    assert wait_for(lambda: live.snapshot()["passes"] >= 1)
    snap = live.stop()
    assert [p["name"] for p in snap["plan"]] == ["FM radio", "Wi-Fi ch 6"]
    assert snap["device"] == {"kind": "replay", "name": "x"}
    assert snap["current"] is None
    history = live.waterfall()
    assert len(history["FM radio"][0]) == 64 and isinstance(history["FM radio"][0][0], int)


def test_device_route_probes_only_when_idle(client, monkeypatch):
    calls = []

    def fake_probe():
        calls.append(1)
        return {"kind": "radio", "name": "HackRF One", "connected": False, "error": "No HackRF found."}

    monkeypatch.setattr(server.live_session, "probe_radio", fake_probe)
    monkeypatch.setattr(server, "_device_cache", {"at": 0.0, "source": None, "device": None})
    device = client.get("/live/device").json()
    assert device["connected"] is False and "No HackRF" in device["error"]
    client.get("/live/device")
    assert len(calls) == 1  # cached
    replay = client.get("/live/device", params={"source": "replay"}).json()
    assert replay["kind"] == "replay"


def test_context_gives_rough_distances_and_wifi_frames():
    from pipeline.live_context import RULES, _stop_lines

    stop = {"name": "BLE adv ch 38", "frequency_hz": 2429e6, "seen": [],
            "signals": [{"class": "bluetooth", "frequency_hz": 2426e6, "bandwidth_hz": 1e6, "snr_db": 25.0,
                         "confidence": 0.9, "guess": "bluetooth", "rule_class": "bluetooth", "distance": "~1-3 m"}],
            "wifi": {"frames": 7, "strongest_db": -60.0, "distance": "~3-10 m", "saturated": False}}
    text = "\n".join(_stop_lines(stop))
    assert "roughly 1-3 m away (from signal strength)" in text
    assert "Wi-Fi frames in the latest look: 7; the strongest is roughly 3-10 m away" in text
    assert "never give a direction" in RULES
    bare = dict(stop, signals=[dict(stop["signals"][0], distance="")], wifi={"frames": 0})
    assert "away" not in "\n".join(_stop_lines(bare))
