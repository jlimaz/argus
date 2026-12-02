"""finetune.room_dataset rows, and the leave-one-place-out split in finetune.train_classifier."""

import json
from pathlib import Path

import numpy as np

from finetune import room_dataset
from finetune import train_classifier as tc
from finetune.sources.radiohound import SERVICE
from pipeline.signal_features import FEATURE_NAMES

FS = 20e6


def write_ci8(folder: Path, name: str, iq: np.ndarray, centre_hz: float, label: str, when: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    values = np.empty(2 * len(iq), np.float32)
    values[0::2], values[1::2] = iq.real, iq.imag
    (folder / f"{name}.sigmf-data").write_bytes(np.clip(np.round(values * 128), -128, 127).astype(np.int8).tobytes())
    meta = folder / f"{name}.sigmf-meta"
    meta.write_text(json.dumps({
        "global": {"core:datatype": "ci8", "core:sample_rate": FS, "argus:label": label},
        "captures": [{"core:sample_start": 0, "core:frequency": centre_hz, "core:datetime": when}],
    }))
    return meta


def fm_station(samples: int, offset_hz: float = 1.7e6, seed: int = 0) -> np.ndarray:
    """A strong FM-like carrier (15 kHz tone, 50 kHz deviation) in noise, on all the time."""
    rng = np.random.default_rng(seed)
    t = np.arange(samples) / FS
    phase = 2 * np.pi * offset_hz * t + (50e3 / 15e3) * np.sin(2 * np.pi * 15e3 * t)
    noise = 0.01 * (rng.standard_normal(samples) + 1j * rng.standard_normal(samples))
    return (0.3 * np.exp(1j * phase) + noise).astype(np.complex64)


def test_rows_for_file_labels_an_fm_station_with_the_fine_class(tmp_path):
    meta = write_ci8(tmp_path / "night", "rec", fm_station(int(0.03 * FS)), 88e6, "room-night", "2026-12-02T05:47:12Z")
    room_dataset._init(None)
    rows, matrix = room_dataset.rows_for_file(meta)
    fm = [r for r in rows if r["label_signal"] == "FM"]
    assert fm, rows
    row = fm[0]
    assert row["label_service"] == SERVICE["FM"] == "fm_broadcast"
    assert row["place"] == "room-night" and row["group"] == "room-night|2026-12-02T05:30"
    assert row["rf"] == "on" and row["power_dbm"] is None and row["view"] == "room"
    assert matrix.shape == (len(rows), len(FEATURE_NAMES))


def test_every_rule_class_maps_to_a_model_class():
    for rule_class, fine in room_dataset.FINE_OF.items():
        assert SERVICE[fine] == rule_class


def test_save_and_load_round_trip(tmp_path):
    rows = [{"label_signal": "FM", "label_service": "fm_broadcast", "group": "a|t", "place": "a", "power_dbm": None}]
    x = np.zeros((1, len(FEATURE_NAMES)), np.float32)
    room_dataset.save(rows, x, tmp_path)
    back_rows, back_x = room_dataset.load(tmp_path)
    assert back_rows == rows and back_x.shape == x.shape


def room_data(places):
    rows = [{"label_signal": "GFSK", "label_service": "bluetooth", "group": f"{p}|t{i}", "place": p, "rf": "on",
             "power_dbm": None} for i, p in enumerate(places)]
    return tc.Data("room", rows, np.zeros((len(rows), len(FEATURE_NAMES)), np.float32))


def test_each_place_is_tested_by_a_model_that_never_saw_it():
    room = room_data(["night", "night", "library", "classroom", "library"])
    splits = tc.place_splits(room)
    assert [place for place, _, _ in splits] == ["classroom", "library", "night"]
    for place, train, test in splits:
        assert set(room.place[test]) == {place}
        assert place not in set(room.place[train])
        assert np.all(train | test) and not np.any(train & test)


def test_room_rows_are_marked_and_combined():
    room = room_data(["night", "library"])
    lab_rows = [{"label_signal": "NOISE", "label_service": "noise", "group": "g1", "rf": "off", "power_dbm": -40.0}]
    lab = tc.Data("clean", lab_rows, np.zeros((1, len(FEATURE_NAMES)), np.float32))
    both = tc.combine(lab, room)
    assert len(both.rows) == 3 and list(both.is_room) == [False, True, True]
    assert tc.combine(lab, None) is lab
