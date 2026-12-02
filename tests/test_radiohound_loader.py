import csv
import json
from pathlib import Path

import numpy as np
import pytest

from collect.dataset import SKIP_SAMPLES
from finetune.sources import radiohound

CLEAN = 40_000
RNG = np.random.default_rng(3)


def write_ci8(base: Path, iq: np.ndarray, annotation: dict) -> None:
    """A SigMF ci8 recording as the release archive stores it (stale part included)."""
    base.parent.mkdir(parents=True, exist_ok=True)
    full = np.concatenate([np.zeros(SKIP_SAMPLES, np.complex64), iq.astype(np.complex64)])
    pairs = np.empty(2 * len(full), np.float64)
    pairs[0::2], pairs[1::2] = full.real, full.imag
    ints = np.clip(np.round(pairs * 127), -128, 127).astype(np.int8)
    Path(str(base) + ".sigmf-data").write_bytes(ints.tobytes())
    meta = {"global": {"core:datatype": "ci8", "argus:scale": 127, "core:sample_rate": 20e6}, "annotations": [annotation]}
    Path(str(base) + ".sigmf-meta").write_text(json.dumps(meta))


def noise(level=0.02):
    return level * (RNG.standard_normal(CLEAN) + 1j * RNG.standard_normal(CLEAN))


def tone(offset_hz, amplitude):
    return amplitude * np.exp(2j * np.pi * offset_hz * np.arange(CLEAN) / 20e6)


def make_folder(root: Path, rows: dict[str, list[tuple[str, np.ndarray]]], mode="BPSK", power=-30.0, offset=3e6):
    folder = root / "data" / "radiohound"
    lines = []
    for row, recordings in rows.items():
        for name, iq in recordings:
            rf = "off" if name.startswith("off") else "on"
            base = folder / row / name
            write_ci8(base, iq, {
                "argus:mode": mode, "argus:power_dbm": power, "argus:frequency_offset_hz": offset,
                "argus:bandwidth_hz": 500_000, "argus:seed": 1, "argus:rf": rf,
                "argus:generator": {"lower_edge_hz": offset - 250e3, "upper_edge_hz": offset + 250e3},
            })
            lines.append({"row": row, "file": str(base.relative_to(root)), "rf": rf, "mode": mode,
                          "power_dbm": power, "bandwidth_hz": 500000, "offset_hz": offset, "seed": 1, "gain": 30})
    with open(folder / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    return "data/radiohound"


def test_in_band_snr_finds_a_narrow_signal_below_the_span_noise():
    off = noise()
    # The tone carries less power than the whole 20 MHz of noise, but all of it sits in one band.
    on = noise() + tone(3e6, 0.01)
    span_snr = 10 * np.log10(np.mean(np.abs(on) ** 2) / np.mean(np.abs(off) ** 2) - 1 + 1e-9)
    snr = radiohound.in_band_snr_db(on, off, (3e6 - 250e3, 3e6 + 250e3))
    assert span_snr < 3
    assert snr > radiohound.MIN_SNR_DB + 2


def test_in_band_snr_is_low_without_a_signal():
    assert radiohound.in_band_snr_db(noise(), noise(), (2.75e6, 3.25e6)) < radiohound.MIN_SNR_DB


def test_plan_recordings_pairs_off_measures_and_drops(tmp_path):
    folder = make_folder(tmp_path, {
        "BPSK_row_a": [("off_00", noise()), ("on_00", noise() + tone(3e6, 0.1)), ("on_01", noise())],
        "BPSK_row_b": [("off_00", noise()), ("on_00", tone(3e6, 1.2))],  # past full scale
    })
    recordings = {r.base.split("radiohound/")[1]: r for r in radiohound.plan_recordings(folder, tmp_path)}

    off = recordings["BPSK_row_a/off_00"]
    assert (off.rf, off.label_signal, off.label_service, off.dropped) == ("off", "NOISE", "noise", None)

    good = recordings["BPSK_row_a/on_00"]
    assert (good.label_signal, good.label_service, good.dropped, good.group) == ("BPSK", "psk", None, "BPSK_row_a")
    assert good.snr_db > 20

    assert recordings["BPSK_row_a/on_01"].dropped == "low SNR"
    clipped = recordings["BPSK_row_b/on_00"]
    assert clipped.dropped == "clipped" and clipped.clipped_samples > 0


def test_read_skips_the_stale_samples(tmp_path):
    folder = make_folder(tmp_path, {"r": [("off_00", noise()), ("on_00", noise() + tone(3e6, 0.1))]})
    recording = radiohound.plan_recordings(folder, tmp_path)[1]
    assert len(recording.read(tmp_path)) == CLEAN


def test_row_fields_follow_the_dataset_conventions(tmp_path):
    folder = make_folder(tmp_path, {"r": [("off_00", noise()), ("on_00", noise() + tone(3e6, 0.1))]})
    row = radiohound.plan_recordings(folder, tmp_path)[1].row()
    assert row["source"] == radiohound.SOURCE and row["simulated"] is False
    for key in ("label_service", "label_signal", "group", "file", "power_dbm", "snr_db"):
        assert key in row
    # The lab's fixed centre and offset must not reach a training row.
    assert "center_frequency_hz" not in row and "offset_hz" not in row


@pytest.mark.parametrize("mode", sorted(radiohound.SERVICE))
def test_every_mode_maps_to_a_demo_class(mode):
    assert radiohound.SERVICE[mode] in {"fm_broadcast", "bluetooth", "keyfob_ook", "wifi", "cellular", "psk", "qam", "carrier", "noise"}
