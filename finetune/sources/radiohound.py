"""Read the RadioHound over-the-air recordings as labelled recordings and windows.

One Keysight N5172B generator sent a known signal to one HackRF at 2927 MHz, 20 MS/s
(`collect/README.md`). Every row has one RF-off recording and 2-4 RF-on recordings;
the ambient folder holds receive-only recordings of everyday bands.

What this loader handles, so training code doesn't have to:
- Only the clean part is read (`collect.dataset.read_recording` skips the stale
  block and the tuning transient).
- SNR is recomputed on the clean part, **in the signal's own band** (the generator's
  band edges, widened for the generator clock's ~27 kHz error), against the same band
  of the row's RF-off recording. The manifest's `snr_db` covered the stale blocks, and
  an SNR over the whole 20 MHz span puts a narrow -40 dBm signal below 0 dB.
- Recordings that reach 8-bit full scale in the clean part are dropped.
- Labels: the generator's mode is the fine label (`label_signal`), mapped to the
  class the demo shows (`label_service`). RF-off and ambient recordings are `noise`.
- `group` is the unit to split on: recordings of one row are near-duplicates.

The centre frequency (always 2927 MHz) and the offset (always +-3 MHz) are kept for
channelising only; they must never become features.

    python -m finetune.sources.radiohound      # audit table: kept and dropped per mode and power
"""

import argparse
import collections
import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from collect.dataset import read_recording
from finetune.sources.common import ROOT
from pipeline.features import _psd

SOURCE = "radiohound_2026_11"
SAMPLE_RATE_HZ = 20e6
FOLDERS = ("data/radiohound", "data/radiohound-room")
AMBIENT = "data/radiohound-ambient"
# Generator mode -> class the demo shows.
SERVICE = {
    "FM": "fm_broadcast",
    "GFSK": "bluetooth",
    "OOK": "keyfob_ook",
    "OFDM_BURST": "wifi",
    "OFDM": "cellular",
    "BPSK": "psk",
    "QPSK": "psk",
    "8PSK": "psk",
    "16QAM": "qam",
    "64QAM": "qam",
    "CW": "carrier",
    "NOISE": "noise",
}
MIN_SNR_DB = 3.0
# The generator clock is ~27 kHz off at 2.9 GHz; a band is widened by this on each side.
BAND_MARGIN_HZ = 60e3
# A component at or above this (8-bit full scale / 127) is clipped.
FULL_SCALE = 1.0 - 1e-6


@dataclass
class Recording:
    base: str  # path without .sigmf-*, relative to the repository root
    group: str  # split unit: the plan row, or the ambient band and gain
    rf: str  # "on" or "off"
    label_signal: str  # generator mode, or NOISE
    power_dbm: float | None
    bandwidth_hz: float | None
    band_hz: tuple[float, float] | None  # signal's band relative to the centre (RF-on only)
    gain: int
    snr_db: float | None = None
    clipped_samples: int = 0
    dropped: str | None = None  # why the recording is not used, or None
    extra: dict = field(default_factory=dict)

    @property
    def label_service(self) -> str:
        return SERVICE[self.label_signal]

    @property
    def folder(self) -> str:
        return str(Path(self.base).parent.parent)

    def read(self, root: Path = ROOT) -> np.ndarray:
        return read_recording(Path(root) / self.base)[0]

    def row(self) -> dict:
        """The bookkeeping fields every training row carries."""
        return {
            "label_service": self.label_service,
            "label_signal": self.label_signal,
            "group": self.group,
            "rf": self.rf,
            "power_dbm": self.power_dbm,
            "bandwidth_hz": self.bandwidth_hz,
            "snr_db": None if self.snr_db is None else round(self.snr_db, 2),
            "source": SOURCE,
            "file": self.base,
            "simulated": False,
            "frequency_assigned": False,
        }


def clipped_samples(iq: np.ndarray) -> int:
    return int(np.count_nonzero(np.abs(iq.view(np.float32)) >= FULL_SCALE))


def band_power(psd: np.ndarray, band_hz: tuple[float, float], sample_rate_hz: float) -> float:
    """Sum of PSD bins (from `pipeline.features._psd`, DC at the centre) inside the band."""
    size = len(psd)
    frequencies = (np.arange(size) - size / 2) * sample_rate_hz / size
    low, high = band_hz
    inside = (frequencies >= low - BAND_MARGIN_HZ) & (frequencies <= high + BAND_MARGIN_HZ)
    return float(psd[inside].sum())


def in_band_snr_db(on: np.ndarray, off: np.ndarray, band_hz: tuple[float, float], sample_rate_hz: float = SAMPLE_RATE_HZ) -> float:
    """Signal power above the RF-off recording, both measured in the signal's band."""
    signal = band_power(_psd([on]), band_hz, sample_rate_hz)
    noise = band_power(_psd([off]), band_hz, sample_rate_hz)
    return float(10 * np.log10(max(signal / max(noise, 1e-30) - 1, 1e-6)))


def _annotation(base: Path) -> dict:
    return json.loads(Path(str(base) + ".sigmf-meta").read_text())["annotations"][0]


def _band(annotation: dict) -> tuple[float, float]:
    generator = annotation.get("argus:generator", {})
    if "lower_edge_hz" in generator:
        return float(generator["lower_edge_hz"]), float(generator["upper_edge_hz"])
    offset = float(annotation["argus:frequency_offset_hz"])
    half = float(annotation.get("argus:bandwidth_hz") or 0) / 2
    return offset - half, offset + half


def _float(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


def plan_recordings(folder: str, root: Path = ROOT) -> list[Recording]:
    """Every recording of one sweep folder, with SNR and clipping measured and drops marked."""
    root = Path(root)
    lines = list(csv.DictReader(open(root / folder / "manifest.csv")))
    by_row: dict[str, list[dict]] = collections.defaultdict(list)
    for line in lines:
        by_row[line["row"]].append(line)
    recordings = []
    for row_name, items in by_row.items():
        offs = [item for item in items if item["rf"] == "off"]
        off_iq = read_recording(root / offs[0]["file"])[0] if offs else None
        for item in items:
            annotation = _annotation(root / item["file"])
            on = item["rf"] == "on"
            recording = Recording(
                base=item["file"],
                group=row_name,
                rf=item["rf"],
                label_signal=item["mode"] if on else "NOISE",
                power_dbm=_float(item["power_dbm"]),
                bandwidth_hz=_float(item["bandwidth_hz"]),
                band_hz=_band(annotation) if on else None,
                gain=int(item["gain"]),
                extra={"mode": item["mode"], "seed": annotation.get("argus:seed")},
            )
            iq = read_recording(root / item["file"])[0]
            recording.clipped_samples = clipped_samples(iq)
            if on:
                if off_iq is None:
                    recording.dropped = "no RF-off recording"
                else:
                    recording.snr_db = in_band_snr_db(iq, off_iq, recording.band_hz)
                    if recording.snr_db < MIN_SNR_DB:
                        recording.dropped = "low SNR"
            if recording.clipped_samples and recording.dropped is None:
                recording.dropped = "clipped"
            recordings.append(recording)
    return recordings


def ambient_recordings(folder: str = AMBIENT, root: Path = ROOT) -> list[Recording]:
    """Receive-only recordings of everyday bands. Labelled noise; what they hold is unknown."""
    root = Path(root)
    recordings = []
    for line in csv.DictReader(open(root / folder / "manifest.csv")):
        recording = Recording(
            base=line["file"],
            group=f"ambient_{line['band']}_g{line['gain']}",
            rf="off",
            label_signal="NOISE",
            power_dbm=None,
            bandwidth_hz=None,
            band_hz=None,
            gain=int(line["gain"]),
            extra={"band": line["band"], "freq_mhz": float(line["freq_mhz"]), "expect": line["expect"]},
        )
        recording.clipped_samples = clipped_samples(recording.read(root))
        if recording.clipped_samples:
            recording.dropped = "clipped"
        recordings.append(recording)
    return recordings


def all_recordings(root: Path = ROOT, ambient: bool = True) -> list[Recording]:
    recordings = [r for folder in FOLDERS for r in plan_recordings(folder, root)]
    if ambient:
        recordings += ambient_recordings(root=root)
    return recordings


def audit(recordings: list[Recording]) -> str:
    """Text table: recordings kept and dropped per folder, mode and power, with in-band SNR."""
    table = collections.defaultdict(lambda: collections.Counter())
    snrs = collections.defaultdict(list)
    for r in recordings:
        key = (Path(r.folder).name, r.label_signal, r.power_dbm)
        table[key]["total"] += 1
        table[key][r.dropped or "kept"] += 1
        if r.snr_db is not None and r.snr_db > -50:
            snrs[key].append(r.snr_db)
    lines = [f"{'folder':<20} {'mode':<11} {'dBm':>5} {'total':>5} {'kept':>5} {'lowSNR':>6} {'clip':>5}  in-band SNR min/median/max"]
    for key in sorted(table, key=lambda k: (k[0], k[1], k[2] if k[2] is not None else 0)):
        count = table[key]
        values = snrs[key]
        spread = f"{min(values):6.1f} {statistics.median(values):6.1f} {max(values):6.1f}" if values else ""
        power = "" if key[2] is None else f"{key[2]:.0f}"
        lines.append(f"{key[0]:<20} {key[1]:<11} {power:>5} {count['total']:>5} {count['kept']:>5} {count['low SNR']:>6} {count['clipped']:>5}  {spread}")
    kept = [r for r in recordings if r.dropped is None]
    by_service = collections.Counter(r.label_service for r in kept)
    groups = collections.defaultdict(set)
    for r in kept:
        groups[r.label_service].add(r.group)
    lines.append("")
    lines.append(f"{'class':<14} {'recordings':>10} {'groups':>7}")
    for service in sorted(by_service):
        lines.append(f"{service:<14} {by_service[service]:>10} {len(groups[service]):>7}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-ambient", action="store_true")
    args = parser.parse_args()
    recordings = all_recordings(ambient=not args.no_ambient)
    print(audit(recordings))
    for r in recordings:
        if r.dropped == "clipped" or (r.snr_db is not None and r.snr_db < -50):
            print(f"dropped {r.dropped}: {r.base} (snr {r.snr_db if r.snr_db is None else round(r.snr_db, 1)}, clipped samples {r.clipped_samples})")


if __name__ == "__main__":
    main()
