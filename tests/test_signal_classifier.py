import json

import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")

from pipeline import signal_classifier  # noqa: E402
from pipeline.signal_features import FEATURE_NAMES  # noqa: E402

FINE = ["BPSK", "NOISE", "QPSK"]
COARSE = ["noise", "psk"]
SERVICE = {"BPSK": "psk", "QPSK": "psk", "NOISE": "noise"}


def tiny_model(tmp_path, threshold=0.6, modulation_threshold=0.6):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, len(FEATURE_NAMES)))
    y = np.repeat([0, 1, 2], 100)
    x[:, 0] += 4 * y  # the first feature tells the classes apart
    booster = lgb.train({"objective": "multiclass", "num_class": 3, "verbose": -1, "min_data_in_leaf": 5},
                        lgb.Dataset(x, y), num_boost_round=30)
    booster.save_model(str(tmp_path / "model.txt"))
    meta = {"features": list(FEATURE_NAMES), "fine_classes": FINE, "coarse_classes": COARSE, "service_of": SERVICE,
            "temperature": 1.0, "threshold": threshold, "modulation_threshold": modulation_threshold}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return signal_classifier.load(tmp_path)


def features(first):
    row = np.zeros((1, len(FEATURE_NAMES)))
    row[0, 0] = first
    return row


def test_round_trip_predicts_the_trained_classes(tmp_path):
    model = tiny_model(tmp_path)
    bpsk, qpsk = signal_classifier.predict(model, np.vstack([features(0), features(8)]))
    assert bpsk["label"] == "psk" and bpsk["modulation"] == "BPSK"
    assert qpsk["label"] == "psk" and qpsk["modulation"] == "QPSK"


def test_low_confidence_is_unknown(tmp_path):
    model = tiny_model(tmp_path, threshold=1.01, modulation_threshold=1.01)
    (result,) = signal_classifier.predict(model, features(8))
    assert result["label"] == "unknown" and result["modulation"] == "unknown"
    assert result["label_guess"] == "psk"


def test_demo_class_confidence_sums_its_modulations():
    fine = np.array([[0.4, 0.2, 0.4]])
    coarse = signal_classifier.coarse_probabilities(fine, FINE, COARSE, SERVICE)
    assert coarse.tolist() == [[pytest.approx(0.2), pytest.approx(0.8)]]


def test_load_refuses_a_model_with_other_features(tmp_path):
    tiny_model(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    meta["features"] = meta["features"][:-1]
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        signal_classifier.load(tmp_path)


def test_classify_returns_nothing_for_an_empty_capture(tmp_path):
    model = tiny_model(tmp_path)
    rng = np.random.default_rng(1)
    noise = (0.01 * (rng.standard_normal(40_000) + 1j * rng.standard_normal(40_000))).astype(np.complex64)
    assert signal_classifier.classify(model, noise, 20e6, 2.4e9) == []
