"""Classify the signals in an IQ capture with the trained signal classifier.

    from pipeline.signal_classifier import load, classify
    model = load()                       # models/signal-classifier, or SIGNAL_CLASSIFIER
    rows = classify(model, iq, 20e6, 2.44e9)

Each row is one detected signal: the burst fields of `pipeline.features.detect_bursts`
(centre, bandwidth, duty cycle, ...) plus `label` (a demo class such as "wifi", or
"unknown" below the confidence threshold), `confidence`, `modulation` (BPSK, 16QAM,
FM, ..., or "unknown") and `modulation_confidence`. Signals classified as noise are
left out unless `keep_noise` is set.

Train the model with `python -m finetune.train_classifier`.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.signal_features import FEATURE_NAMES, capture_features

MODEL_DIR = Path(os.environ.get("SIGNAL_CLASSIFIER", Path(__file__).resolve().parents[1] / "models" / "signal-classifier"))
UNKNOWN = "unknown"
# Burst fields copied to each row (debug fields such as spans are left out).
BURST_FIELDS = ("center_frequency_hz", "bandwidth_hz", "snr_db", "duty_cycle", "burst_duration_s", "hopping",
                "pulse_interval_s", "truncated", "start_s", "end_s")


@dataclass
class Model:
    booster: object
    meta: dict

    @property
    def fine(self) -> list[str]:
        return self.meta["fine_classes"]

    @property
    def coarse(self) -> list[str]:
        return self.meta["coarse_classes"]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def coarse_probabilities(fine_probabilities: np.ndarray, fine: list[str], coarse: list[str], service_of: dict) -> np.ndarray:
    """Demo-class probabilities: the sum of their fine classes' probabilities."""
    out = np.zeros((len(fine_probabilities), len(coarse)))
    for i, name in enumerate(fine):
        out[:, coarse.index(service_of[name])] += fine_probabilities[:, i]
    return out


def load(path: Path | str = MODEL_DIR) -> Model:
    import lightgbm as lgb

    path = Path(path)
    if not (path / "model.txt").exists():
        raise FileNotFoundError(f"No signal classifier in {path}. Train one with python -m finetune.train_classifier")
    meta = json.loads((path / "meta.json").read_text())
    if meta["features"] != list(FEATURE_NAMES):
        raise ValueError(f"{path} was trained on other features than pipeline/signal_features.py measures; retrain it.")
    return Model(lgb.Booster(model_file=str(path / "model.txt")), meta)


def predict(model: Model, features: np.ndarray) -> list[dict]:
    """Label, confidence, modulation and its confidence for each row of a feature matrix."""
    if len(features) == 0:
        return []
    logits = np.asarray(model.booster.predict(features, raw_score=True)).reshape(len(features), -1)
    fine = softmax(logits / model.meta["temperature"])
    coarse = coarse_probabilities(fine, model.fine, model.coarse, model.meta["service_of"])
    results = []
    for f, c in zip(fine, coarse):
        label, confidence = model.coarse[int(c.argmax())], float(c.max())
        modulation, modulation_confidence = model.fine[int(f.argmax())], float(f.max())
        results.append({
            "label": label if confidence >= model.meta["threshold"] else UNKNOWN,
            "label_guess": label,
            "confidence": round(confidence, 3),
            "modulation": modulation if modulation_confidence >= model.meta["modulation_threshold"] and modulation != "NOISE" else UNKNOWN,
            "modulation_confidence": round(modulation_confidence, 3),
        })
    return results


def classify(model: Model, iq: np.ndarray, sample_rate_hz: float, center_frequency_hz: float, keep_noise: bool = False) -> list[dict]:
    found = capture_features(iq, sample_rate_hz, center_frequency_hz)
    if not found:
        return []
    matrix = np.array([[features[name] for name in FEATURE_NAMES] for _, features in found], dtype=np.float32)
    rows = []
    for (burst, _), result in zip(found, predict(model, matrix)):
        if result["label_guess"] == "noise" and not keep_noise:
            continue
        row = {key: burst.get(key) for key in BURST_FIELDS}
        row.update(result)
        rows.append(row)
    return rows
