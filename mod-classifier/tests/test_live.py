"""Live HackRF path (ui.hackrf, ui.live, ui.live_cli) with a fake radio: no hardware, no models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ui import hackrf, live, live_cli

FS = 20e6
SETTLE = int(hackrf.SETTLE_SECONDS * FS)


def ci8(iq: np.ndarray) -> bytes:
    return hackrf.to_ci8(iq)


def air(samples: int, tone_hz: float = 2e6, on: slice | None = None, dc: complex = 0.0, seed: int = 0) -> np.ndarray:
    """Noise, plus a tone at `tone_hz` from the tuned centre during `on`, plus a DC offset."""
    rng = np.random.default_rng(seed)
    iq = 0.02 * (rng.standard_normal(samples) + 1j * rng.standard_normal(samples))
    if on is not None:
        t = np.arange(samples)[on] / FS
        iq[on] += 0.4 * np.exp(2j * np.pi * tone_hz * t)
    return (iq + dc).astype(np.complex64)


class FakeRadio:
    """Stands in for hackrf_transfer / hackrf_info; remembers every command."""

    def __init__(self, iq: np.ndarray | None = None, code: int = 0, stderr: str = "", info: str = ""):
        self.iq, self.code, self.stderr, self.info = iq, code, stderr, info
        self.commands: list[list[str]] = []

    def __call__(self, command, timeout):
        self.commands.append(command)
        if command[0] == "hackrf_info":
            return self.code, self.info.encode(), self.stderr
        samples = int(command[command.index("-n") + 1])
        iq = self.iq if self.iq is not None else air(samples)
        return self.code, ci8(iq[:samples]), self.stderr


def test_capture_receives_only_and_passes_settings():
    radio = FakeRadio()
    hackrf.capture(2437e6, seconds=0.01, lna_db=16, vga_db=30, runner=radio)
    command = radio.commands[0]
    assert command[:3] == ["hackrf_transfer", "-r", "-"]
    assert "-t" not in command and "-c" not in command
    assert command[command.index("-f") + 1] == "2437000000"
    assert command[command.index("-s") + 1] == "20000000"
    assert command[command.index("-l") + 1] == "16" and command[command.index("-g") + 1] == "30"
    assert command[command.index("-a") + 1] == "0"  # amplifier off unless asked
    assert int(command[command.index("-n") + 1]) == SETTLE + int(0.01 * FS)


def test_capture_drops_settling_and_removes_dc():
    samples = SETTLE + int(0.01 * FS)
    iq = air(samples, dc=0.25 + 0.1j)
    iq[:SETTLE] = 0.9  # a settling transient the capture must drop
    rec = hackrf.capture(915e6, seconds=0.01, runner=FakeRadio(iq))
    assert len(rec.iq) == int(0.01 * FS)
    assert rec.sample_rate_hz == FS and rec.center_frequency_hz == 915e6 and rec.datatype == "ci8"
    assert abs(rec.iq.mean()) < 1e-3
    assert np.abs(rec.iq).max() < 0.5  # the 0.9 transient is gone


@pytest.mark.parametrize("kwargs, message", [
    ({"lna_db": 20}, "LNA"), ({"vga_db": 63}, "VGA"), ({"vga_db": 3}, "VGA"), ({"seconds": 5.0}, "0.001 to 2 s"),
])
def test_capture_refuses_bad_gains(kwargs, message):
    with pytest.raises(hackrf.HackRFError, match=message):
        hackrf.capture(2437e6, runner=FakeRadio(), **kwargs)


def test_capture_refuses_frequency_out_of_range():
    with pytest.raises(hackrf.HackRFError, match="1 MHz to 6 GHz"):
        hackrf.capture(7e9, runner=FakeRadio())


@pytest.mark.parametrize("stderr, message", [
    ("hackrf_open() failed: HACKRF_ERROR_NOT_FOUND (-5)", "No HackRF found"),
    ("hackrf_open() failed: Resource busy", "in use by another program"),
    ("hackrf_open() failed: LIBUSB_ERROR_ACCESS", "No permission"),
])
def test_failures_are_explained(stderr, message):
    with pytest.raises(hackrf.HackRFError, match=message):
        hackrf.capture(2437e6, runner=FakeRadio(code=1, stderr=stderr))


def test_missing_tool_says_how_to_install(monkeypatch):
    monkeypatch.setattr(hackrf.shutil, "which", lambda name: None)
    with pytest.raises(hackrf.HackRFError, match="sudo apt install hackrf"):
        hackrf.run(["hackrf_info"], 1.0)


def test_check_reads_the_board():
    info = "hackrf_info version: 2024.02.1\nFound HackRF\nIndex: 0\nSerial number: 0000000000000000a06063c8234e925f\n" \
           "Board ID Number: 2 (HackRF One)\nFirmware Version: 2024.02.1 (API:1.08)\n"
    board = hackrf.check(FakeRadio(info=info))
    assert board.serial.endswith("234e925f") and board.firmware.startswith("2024.02.1")
    with pytest.raises(hackrf.HackRFError, match="No HackRF found"):
        hackrf.check(FakeRadio(code=1, info="No HackRF boards found.\n"))


def test_sigmf_round_trip(tmp_path):
    rec = hackrf.capture(433.92e6, seconds=0.01, runner=FakeRadio())
    meta = hackrf.save_sigmf(rec, tmp_path, lna_db=24, vga_db=20, amp=False)
    info = json.loads(meta.read_text())
    assert info["global"]["core:datatype"] == "ci8" and info["global"]["argus:settings"]["lna_db"] == 24
    back = hackrf.load_sigmf(meta.with_name(meta.name.replace(".sigmf-meta", ".sigmf-data")))
    assert back.sample_rate_hz == FS and back.center_frequency_hz == 433.92e6
    assert np.abs(back.iq - rec.iq).max() < 1.5 / 128  # int8 rounding only


def test_scan_finds_the_burst_from_a_replay(tmp_path):
    samples = int(0.02 * FS)
    burst = air(samples, tone_hz=3e6, on=slice(samples // 4, samples // 2))
    rec = hackrf.capture(2437e6, seconds=0.02, runner=FakeRadio(np.concatenate([air(SETTLE, seed=1), burst])))
    hackrf.save_sigmf(rec, tmp_path)
    source = live.ReplaySource(tmp_path)
    seen = []
    results = live.scan(source.stops(), source, None, on_result=seen.append)
    assert len(results) == 1 and seen == results
    result = results[0]
    assert result.band == "ism_2400" and not result.classified
    assert result.bursts_found >= 1
    strongest = max(result.bursts, key=lambda b: b["snr_db"])
    assert abs(strongest["center_frequency_hz"] - 2440e6) < 0.2e6
    assert strongest["band"] == "ism_2400"
    assert result.peak_db > 20
    # The tone sits 3 MHz above centre: the right half of the spectrum.
    assert int(np.argmax(result.spectrum_db)) > live.SPECTRUM_BINS // 2


def test_replay_with_no_recordings(tmp_path):
    with pytest.raises(hackrf.HackRFError, match="No saved recordings"):
        live.ReplaySource(tmp_path)


def test_sparkline():
    assert live_cli.sparkline(np.array([0.0, 2.0, 5.0, 20.0, 40.0, 80.0])) == "  ▁▄██"
    # Narrowed: pairs merged, the stronger level kept.
    assert live_cli.sparkline(np.array([0.0, 20.0, 0.0, 0.0, 40.0, 1.0]), width=3) == "▄ █"


def test_cli_once_from_a_replay(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "140")
    rec = hackrf.capture(98e6, seconds=0.01, runner=FakeRadio())
    hackrf.save_sigmf(rec, tmp_path / "saved")
    out = tmp_path / "bursts.jsonl"
    code = live_cli.main(["--replay", str(tmp_path / "saved"), "--no-classify", "--once", "--json", str(out)])
    assert code == 0
    shown = capsys.readouterr().out
    assert "98.000 MHz" in shown and "fm_broadcast" in shown


MODEL = Path(__file__).resolve().parents[2] / "models" / "signal-classifier" / "model.txt"
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="models/signal-classifier is not in this checkout")


def ook(samples: int, tone_hz: float = 2e6, bit_s: float = 250e-6, seed: int = 3) -> np.ndarray:
    """Key-fob-like on-off keying: a tone switched by random bits, in noise."""
    rng = np.random.default_rng(seed)
    iq = air(samples, seed=seed).astype(np.complex128)
    bit = int(bit_s * FS)
    keys = np.repeat(rng.integers(0, 2, samples // bit + 1), bit)[:samples]
    keys[: samples // 5] = 0
    keys[-samples // 5 :] = 0
    t = np.arange(samples) / FS
    iq += keys * 0.4 * np.exp(2j * np.pi * tone_hz * t)
    return iq.astype(np.complex64)


@needs_model
def test_radiohound_classifier_runs_on_a_capture():
    classifier = live.RadioHoundClassifier()
    assert "unknown" in classifier.describe()
    samples = int(0.02 * FS)
    rec = hackrf.capture(433.92e6, seconds=0.02, runner=FakeRadio(np.concatenate([air(SETTLE, seed=1), ook(samples)])))
    result = live.process(live.PRESETS[1], rec, classifier)
    # Synthetic signals are not what the model was trained on, so no class is asserted here.
    assert result.classified and result.bursts_found >= 1 and result.bursts_found >= len(result.bursts)
    assert all(row["class"] != "noise" for row in result.bursts)  # noise is counted, not shown


def test_radiohound_rows_are_labelled_for_display(monkeypatch):
    found = [
        ({"center_frequency_hz": 433.9e6, "bandwidth_hz": 20e3, "snr_db": 20.0, "duty_cycle": 0.4, "pulses": 12,
          "start_s": 0.001, "end_s": 0.009}, {"log_pulse_s": -3.5}),
        ({"center_frequency_hz": 2437e6, "bandwidth_hz": 18e6, "snr_db": 15.0, "duty_cycle": 0.3, "pulses": 5,
          "start_s": 0.0, "end_s": 0.01}, {"log_pulse_s": -3.0, "spectral_flatness": 0.95, "spectral_peak_db": 3.0}),
        ({"center_frequency_hz": 915e6, "bandwidth_hz": 1e6, "snr_db": 5.0, "duty_cycle": 1.0, "pulses": 1,
          "start_s": 0.0, "end_s": 0.01}, {"log_pulse_s": -2.0}),
    ]
    predictions = [
        {"label": "keyfob_ook", "label_guess": "keyfob_ook", "confidence": 0.97, "modulation": "OOK"},
        {"label": "unknown", "label_guess": "wifi", "confidence": 0.41, "modulation": "unknown"},
        {"label": "noise", "label_guess": "noise", "confidence": 0.9, "modulation": "unknown"},
    ]
    from pipeline import signal_classifier, signal_features, signal_rules

    monkeypatch.setattr(signal_rules, "WIFI_RULE_ENABLED", True)  # off in use; the plumbing is tested here
    classifier = live.RadioHoundClassifier.__new__(live.RadioHoundClassifier)
    classifier._module, classifier.model = signal_classifier, None
    monkeypatch.setattr(signal_features, "capture_features", lambda *args, **kwargs: found)
    monkeypatch.setattr(signal_features, "FEATURE_NAMES", ("log_pulse_s",))
    monkeypatch.setattr(signal_classifier, "predict", lambda model, matrix: [dict(p) for p in predictions])
    rec = hackrf.capture(433.92e6, seconds=0.01, runner=FakeRadio())
    shown, count = classifier.classify(rec)
    assert count == 3 and [r["class"] for r in shown] == ["keyfob_ook", "unknown"]  # noise counted, not shown
    assert shown[0]["detail"] == "OOK" and shown[0]["band"] == "ism_433"
    assert shown[1]["detail"] == "guess: wifi" and shown[1]["band"] == "ism_2400"
    # The reference rule, beside (not instead of) the model:
    assert [r["rule_class"] for r in shown] == ["keyfob_ook", "wifi"]


@needs_model
def test_cli_uses_the_radiohound_classifier_by_default(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")
    samples = int(0.02 * FS)
    rec = hackrf.capture(433.92e6, seconds=0.02, runner=FakeRadio(np.concatenate([air(SETTLE, seed=1), ook(samples)])))
    hackrf.save_sigmf(rec, tmp_path / "saved")
    assert live_cli.main(["--replay", str(tmp_path / "saved"), "--once"]) == 0
    shown = capsys.readouterr().out
    assert "RadioHound classifier" in shown and "Class" in shown


def burst(frequency_hz, bandwidth_hz=1e6, snr_db=20.0, cls=None, confidence=0.9):
    row = {"center_frequency_hz": frequency_hz, "bandwidth_hz": bandwidth_hz, "snr_db": snr_db,
           "start_s": 0.0, "end_s": 0.01}
    if cls:
        row.update({"class": cls, "confidence": confidence})
    return row


def stop_result(stop, bursts, classified=True):
    return live.StopResult(stop, live.band_of(stop.frequency_hz), np.zeros(live.SPECTRUM_BINS), 0.0, bursts,
                           len(bursts), classified, 0.1)


WIFI6 = live.Stop("Wi-Fi ch 6", 2437e6)


def test_history_counts_passes_and_forgets_old_ones():
    history = live.History(passes=3)
    for classes in (["wifi"], ["wifi", "bluetooth"], ["wifi", "unknown"], ["psk", "noise"]):
        history.add(stop_result(WIFI6, [burst(2437e6, cls=c, confidence=0.8) for c in classes]))
    seen = history.seen(WIFI6)  # the first pass has dropped out
    assert [(s.name, s.passes, s.of) for s in seen] == [("wifi", 2, 3), ("bluetooth", 1, 3), ("psk", 1, 3)]
    assert seen[0].confidence == pytest.approx(0.8)
    assert history.seen(live.Stop("other", 98e6)) == []


def test_history_counts_a_class_once_per_pass_with_its_best_confidence():
    history = live.History()
    history.add(stop_result(WIFI6, [burst(2430e6, cls="wifi", confidence=0.6),
                                    burst(2440e6, cls="wifi", confidence=0.9)]))
    (seen,) = history.seen(WIFI6)
    assert (seen.passes, seen.confidence) == (1, pytest.approx(0.9))


def test_tidy_hides_weak_bursts_and_spurs():
    spurs = live.Spurs([{"frequency_hz": 2453.9e6, "bandwidth_hz": 20e3}])
    result = stop_result(WIFI6, [burst(2437e6, 19e6), burst(2435e6, snr_db=0.7),
                                 burst(2453.92e6, 30e3), burst(2453.92e6, 5e6)])
    live.tidy(result, min_snr_db=3.0, spurs=spurs)
    assert result.hidden == 2
    assert [b["bandwidth_hz"] for b in result.bursts] == [19e6, 5e6]  # a wide signal on a spur stays


def test_presets_cover_the_ble_advertising_channels_off_the_dc_spike():
    for channel in (2402e6, 2426e6, 2480e6):
        offsets = [abs(channel - stop.frequency_hz) for stop in live.PRESETS]
        assert any(1e6 <= offset <= 5e6 for offset in offsets), channel


def test_process_adds_the_rule_label_without_a_classifier(tmp_path):
    samples = int(0.02 * FS)
    rec = hackrf.capture(2437e6, seconds=0.02, runner=FakeRadio(np.concatenate([air(SETTLE, seed=1), air(samples)])))
    result = live.process(WIFI6, rec, None)
    assert all("rule_class" in b and "spans" not in b for b in result.bursts)


def test_find_spurs_keeps_narrow_detections_present_in_every_pass(tmp_path):
    passes = [
        [stop_result(WIFI6, [burst(2453.90e6, 20e3), burst(2420e6, 50e3), burst(2440e6, 5e6)], classified=False)],
        [stop_result(WIFI6, [burst(2453.92e6, 25e3), burst(2440e6, 5e6)], classified=False)],
        [stop_result(WIFI6, [burst(2453.91e6, 20e3), burst(2440e6, 5e6)], classified=False)],
    ]
    spurs = live.find_spurs(passes)
    assert spurs.spurs == [{"frequency_hz": 2453900000, "bandwidth_hz": 20000}]
    spurs.save(tmp_path / "spurs.json")
    assert live.Spurs.load(tmp_path / "spurs.json").spurs == spurs.spurs


def test_save_sigmf_keeps_the_start_and_writes_the_label(tmp_path):
    rec = hackrf.capture(2437e6, seconds=0.05, runner=FakeRadio())
    meta = hackrf.save_sigmf(rec, tmp_path, seconds=0.01, label="bluetooth-only", session="s1")
    info = json.loads(meta.read_text())["global"]
    assert info["argus:label"] == "bluetooth-only" and info["argus:session"] == "s1"
    back = hackrf.load_sigmf(meta)
    assert len(back.iq) == int(0.01 * FS)


def test_saver_saves_every_nth_pass_and_stops_before_the_disk_fills(tmp_path, monkeypatch):
    rec = hackrf.capture(2437e6, seconds=0.01, runner=FakeRadio())
    saver = live_cli.Saver(tmp_path, every=2, seconds=0.005, label="classroom")
    assert [saver.maybe_save(rec, n) for n in range(4)] == [True, False, True, False]
    assert len(list(tmp_path.glob("*.sigmf-meta"))) == 2 and saver.bytes > 0
    monkeypatch.setattr(saver, "free_bytes", lambda: 1e9)
    assert not saver.maybe_save(rec, 4) and saver.stopped and "STOPPED" in saver.status()


def test_cli_find_spurs_from_a_replay(tmp_path, capsys):
    rec = hackrf.capture(2437e6, seconds=0.01, runner=FakeRadio())
    hackrf.save_sigmf(rec, tmp_path / "saved")
    assert live_cli.main(["--replay", str(tmp_path / "saved"), "--find-spurs", str(tmp_path / "spurs.json")]) == 0
    assert "spurs" in json.loads((tmp_path / "spurs.json").read_text())


def wifi_frames_iq(samples: int, seed: int = 4) -> np.ndarray:
    """Noise and three 18 MHz-wide frames (Wi-Fi-like), 300 µs each."""
    rng = np.random.default_rng(seed)
    iq = air(samples, seed=seed).astype(np.complex128)
    wide = np.fft.fft(rng.standard_normal(samples) + 1j * rng.standard_normal(samples))
    wide[np.abs(np.fft.fftfreq(samples, 1 / FS)) > 9e6] = 0
    wide = np.fft.ifft(wide)
    for start_s in (0.002, 0.008, 0.014):
        a = int(start_s * FS)
        iq[a : a + int(300e-6 * FS)] += 0.2 * wide[a : a + int(300e-6 * FS)] / np.std(wide)
    return iq.astype(np.complex64)


def test_recordings_carry_the_receive_gain(tmp_path):
    rec = hackrf.capture(2437e6, seconds=0.01, lna_db=16, vga_db=30, amp=True, runner=FakeRadio())
    assert rec.gain_db == 16 + 30 + 11
    meta = hackrf.save_sigmf(rec, tmp_path, lna_db=16, vga_db=30, amp=True)
    assert hackrf.load_sigmf(meta).gain_db == 57


def test_wifi_stops_count_frames_and_give_a_distance_once_calibrated(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PROXIMITY_FILE", tmp_path / "proximity.json")
    samples = int(0.02 * FS)
    rec = hackrf.capture(2437e6, seconds=0.02, runner=FakeRadio(np.concatenate([air(SETTLE, seed=1), wifi_frames_iq(samples)])))
    result = live.process(WIFI6, rec, None)
    assert result.wifi["frames"] == 3 and result.wifi["distance"] == ""  # not calibrated: level only
    live.signal_level.save_reference(live.PROXIMITY_FILE, "wifi", result.wifi["strongest_db"], samples=1)
    again = live.process(WIFI6, rec, None)
    assert again.wifi["distance"] == "~1-3 m"  # the same level as the 1 m reference
    assert live.process(live.Stop("FM radio", 98e6), hackrf.capture(98e6, seconds=0.01, runner=FakeRadio()), None).wifi is None


def test_bluetooth_rows_get_a_level_and_a_distance(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PROXIMITY_FILE", tmp_path / "proximity.json")
    live.signal_level.save_reference(live.PROXIMITY_FILE, "bluetooth", -60.0, samples=1)
    rec = hackrf.capture(2429e6, seconds=0.01, runner=FakeRadio())
    burst = {"center_frequency_hz": 2426e6, "bandwidth_hz": 1e6, "spans": [(1000, 5000)], "class": "bluetooth"}
    live.add_level(burst, rec)
    assert isinstance(burst["level_db"], float) and burst["saturated"] is False
    assert burst["distance"].startswith("~")
    other = {"center_frequency_hz": 2430e6, "bandwidth_hz": 1e6, "spans": [(1000, 5000)], "class": "psk"}
    live.add_level(other, rec)
    assert other["distance"] == ""  # only Bluetooth is judged against a Bluetooth reference


def test_track_listens_only_on_the_stops_for_that_signal():
    assert [s.name for s in live.PRESETS if live_cli.TRACK_STOPS["bluetooth"](s)] == \
        ["BLE adv ch 37", "BLE adv ch 38", "BLE adv ch 39"]
    assert [s.frequency_hz for s in live.PRESETS if live_cli.TRACK_STOPS["wifi"](s)] == \
        [2412e6, 2437e6, 2462e6, 5180e6, 5785e6]


def test_meter_scales_to_what_it_has_seen():
    meter = live_cli.Meter("wifi", width=10)
    weak = stop_result(WIFI6, [])
    weak.wifi = {"frames": 2, "strongest_db": -80.0, "distance": "", "saturated": False}
    strong = stop_result(WIFI6, [])
    strong.wifi = {"frames": 5, "strongest_db": -60.0, "distance": "~1-3 m", "saturated": False}
    meter.update([weak])
    best = meter.update([strong])
    assert best == (-60.0, "~1-3 m", False) and "██████████" in meter.render(best)
    assert "nothing heard" in meter.render(None)


def test_calibrate_proximity_from_a_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PROXIMITY_FILE", tmp_path / "proximity.json")
    samples = int(0.02 * FS)
    rec = hackrf.capture(2437e6, seconds=0.02, runner=FakeRadio(np.concatenate([air(SETTLE, seed=1), wifi_frames_iq(samples)])))
    hackrf.save_sigmf(rec, tmp_path / "saved")
    assert live_cli.main(["--replay", str(tmp_path / "saved"), "--no-classify", "--calibrate-proximity", "wifi"]) == 0
    reference = live.signal_level.load_references(live.PROXIMITY_FILE)["wifi"]
    assert reference["samples"] == live_cli.CALIBRATION_PASSES and reference["db_at_1m"] < 0
