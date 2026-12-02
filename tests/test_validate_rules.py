"""finetune.validate_rules: labelling a saved recording, and the report's arithmetic."""

import json
from pathlib import Path

import numpy as np
import pytest

from finetune import validate_rules as vr

FS = 20e6
MODEL = Path(__file__).resolve().parents[1] / "models" / "signal-classifier" / "model.txt"


def wifi_like(samples: int, seed: int = 0) -> np.ndarray:
    """Noise, plus packets of 18 MHz-wide noise (a full Wi-Fi channel) every 2 ms."""
    rng = np.random.default_rng(seed)
    iq = 0.01 * (rng.standard_normal(samples) + 1j * rng.standard_normal(samples))
    wide = rng.standard_normal(samples) + 1j * rng.standard_normal(samples)
    spectrum = np.fft.fft(wide)
    frequencies = np.fft.fftfreq(samples, 1 / FS)
    spectrum[np.abs(frequencies) > 9e6] = 0
    wide = np.fft.ifft(spectrum)
    on = (np.arange(samples) // int(0.5e-3 * FS)) % 4 == 1  # 0.5 ms on, 1.5 ms off
    iq += 0.2 * wide * on
    return iq.astype(np.complex64)


def write_ci8(folder: Path, iq: np.ndarray, centre_hz: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    values = np.empty(2 * len(iq), np.float32)
    values[0::2], values[1::2] = iq.real, iq.imag
    (folder / "rec.sigmf-data").write_bytes(np.clip(np.round(values * 128), -128, 127).astype(np.int8).tobytes())
    meta = folder / "rec.sigmf-meta"
    meta.write_text(json.dumps({
        "global": {"core:datatype": "ci8", "core:sample_rate": FS, "argus:label": "test"},
        "captures": [{"core:sample_start": 0, "core:frequency": centre_hz, "core:datetime": "2026-12-02T00:00:00Z"}],
    }))
    return meta


def test_read_sigmf_round_trip(tmp_path):
    iq = (0.5 * np.exp(2j * np.pi * np.arange(4096) / 16)).astype(np.complex64)
    meta = write_ci8(tmp_path, iq, 2437e6)
    back, rate, centre, info = vr.read_sigmf(meta)
    assert rate == FS and centre == 2437e6 and info["global"]["argus:label"] == "test"
    assert np.abs(back - iq).max() < 1 / 128


@pytest.mark.skipif(not MODEL.is_file(), reason="models/signal-classifier is not in this checkout")
def test_label_file_gives_a_rule_label_and_a_model_prediction(tmp_path, monkeypatch):
    import pipeline.signal_rules

    monkeypatch.setattr(pipeline.signal_rules, "WIFI_RULE_ENABLED", True)  # off in use; the plumbing is tested here
    meta = write_ci8(tmp_path, wifi_like(int(0.03 * FS)), 2437e6)
    vr._init(None, None)
    rows = vr.label_file(meta)
    wifi = [r for r in rows if r["rule_class"] == "wifi"]
    assert wifi, rows
    row = wifi[0]
    assert row["session_label"] == "test" and row["tuned_hz"] == 2437e6
    assert row["bandwidth_hz"] >= 15e6 and abs(row["center_frequency_hz"] - 2437e6) < 3e6
    assert row["label_guess"] and 0 <= row["confidence"] <= 1 and row["model_class"]


def row(rule, guess, confidence, model_class=None, tuned=2437e6):
    return {"file": f"f{rule}{guess}{confidence}", "rule_class": rule, "label_guess": guess, "confidence": confidence,
            "model_class": model_class or (guess if confidence >= 0.54 else "unknown"), "tuned_hz": tuned,
            "center_frequency_hz": tuned, "bandwidth_hz": 18e6}


ROWS = [
    row("wifi", "wifi", 0.95), row("wifi", "wifi", 0.70), row("wifi", "bluetooth", 0.98), row("wifi", "bluetooth", 0.40),
    row("fm_broadcast", "fm_broadcast", 0.90, tuned=98e6), row("noise", "noise", 0.60),
    row(None, "qam", 0.80), row(None, "unknown", 0.30),
]


def test_threshold_sweep_and_suggestion():
    sweep = {s["threshold"]: s for s in vr.threshold_sweep(ROWS, thresholds=(0.3, 0.5, 0.75, 0.96))}
    assert (sweep[0.3]["answered"], sweep[0.3]["of"], sweep[0.3]["right"]) == (6, 6, 4)
    assert (sweep[0.5]["answered"], sweep[0.5]["right"]) == (5, 4)
    assert (sweep[0.75]["answered"], sweep[0.75]["right"]) == (3, 2)
    assert sweep[0.96]["answered"] == 1 and sweep[0.96]["accuracy"] == 0.0  # only the confident wrong one is left
    assert vr.suggest_threshold(list(sweep.values()), target=0.8) == 0.5
    assert vr.suggest_threshold(list(sweep.values())[:3], target=0.99) is None


def test_report_mentions_coverage_confusion_and_the_worst_case():
    text = vr.report(ROWS, current_threshold=0.54)
    assert "8 detections" in text and "6 labelled by a rule" in text and "2 unlabelled" in text
    assert "Confusion" in text and "<- current" in text
    assert "0.98  model bluetooth    rule wifi" in text
    assert "qam 1" in text  # an unlabelled detection, by what the model calls it
