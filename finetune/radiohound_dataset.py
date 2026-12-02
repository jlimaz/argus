"""Cut RadioHound recordings into windows, augment them, and measure their features.

Each *view* is one way of making windows from every kept recording:

| View | What |
|---|---|
| `clean` | No augmentation: windows as recorded |
| `stress` | Every augmentation but rate jitter, always applied, with other seeds: a harder, room-like test |
| `all` | Every augmentation, each with probability 0.7: the training set |
| `no_<name>` | `all` without one augmentation, to measure what that one adds |

A window is 1-13 ms of the clean part. It goes through the same path as a live capture
(`pipeline.signal_features.capture_features`). For an RF-on recording, the sample is
the detection that overlaps the labelled band; a window where the signal isn't
detected (an OOK gap, say) is dropped, not labelled noise. RF-off windows give their
strongest detection, or the whole window when nothing is detected. Ambient windows
are used only when nothing is detected in them: what they hold is not known.

    python -m finetune.radiohound_dataset --views clean,stress,all
"""

import argparse
import collections
import functools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from collect.dataset import read_recording
from finetune import augment
from finetune.sources import radiohound
from finetune.sources.common import ROOT
from pipeline.signal_features import FEATURE_NAMES, capture_features, strongest

OUT = ROOT / "finetune" / "out" / "radiohound"
FS = radiohound.SAMPLE_RATE_HZ
WINDOW_S = (1e-3, 13e-3)
WINDOWS = {"on": 10, "off": 6, "ambient": 4}
# A detection belongs to the labelled signal when it overlaps the band, widened by this.
OVERLAP_MARGIN_HZ = 100e3
VIEW_SEEDS = {"clean": 1, "stress": 2, "all": 3}


def view_settings(view: str) -> tuple[set, float, int]:
    """(augmentations, probability, seed) of a view."""
    if view == "clean":
        return set(), 0.0, VIEW_SEEDS["clean"]
    if view == "stress":
        return set(augment.ALL) - {"rate"}, 1.0, VIEW_SEEDS["stress"]
    if view == "all":
        return set(augment.ALL), 0.7, VIEW_SEEDS["all"]
    if view.startswith("no_") and view[3:] in augment.ALL:
        # Same seed as `all`, so the windows differ only by the missing augmentation.
        return set(augment.ALL) - {view[3:]}, 0.7, VIEW_SEEDS["all"]
    raise ValueError(f"unknown view {view}")


def overlaps(burst: dict, band: tuple[float, float]) -> bool:
    centre, half = burst["center_frequency_hz"], burst["bandwidth_hz"] / 2
    return centre + half >= band[0] - OVERLAP_MARGIN_HZ and centre - half <= band[1] + OVERLAP_MARGIN_HZ


def pick(results, recording, band, kind):
    """The (burst, features) a window contributes, or (None, reason)."""
    if kind == "on":
        mine = [r for r in results if overlaps(r[0], band)]
        return strongest(mine) if mine else (None, "not detected")
    if kind == "ambient":
        if any(not r[0].get("whole") for r in results):
            return None, "ambient has a detection"
        return results[0] if results else (None, "too short")
    return strongest(results) if results else (None, "too short")


@functools.lru_cache(maxsize=8)
def _ambient(base: str) -> np.ndarray:
    return read_recording(ROOT / base)[0]


def windows_of(task):
    """Feature rows of one recording in one view (runs in a worker)."""
    recording, index, view, noise_power, ambient_bases = task
    use, probability, seed = view_settings(view)
    kind = "on" if recording.rf == "on" else ("ambient" if recording.group.startswith("ambient_") else "off")
    iq = recording.read()
    rows, dropped = [], collections.Counter()
    for k in range(WINDOWS[kind]):
        rng = np.random.default_rng([seed, index, k])
        length = int(rng.uniform(*WINDOW_S) * FS)
        start = int(rng.integers(0, len(iq) - length + 1))
        window, band = iq[start : start + length], recording.band_hz
        ambient = _ambient(ambient_bases[rng.integers(len(ambient_bases))]) if ambient_bases and "ambient" in use else None
        window, band = augment.augment(
            window, band, rng, use, snr_db=recording.snr_db, noise_power=noise_power, ambient=ambient, p=probability
        )
        results = capture_features(window, FS, 0.0, whole_if_empty=kind != "on")
        chosen = pick(results, recording, band, kind)
        if chosen[0] is None:
            dropped[chosen[1]] += 1
            continue
        burst, features = chosen
        row = recording.row()
        row.update(
            view=view,
            window=k,
            window_s=round(length / FS, 5),
            detection="whole" if burst.get("whole") else ("spectral" if burst.get("spectral") else "bursts"),
            detected_snr_db=round(float(burst.get("snr_db", 0.0)), 2),
        )
        rows.append((row, [features[name] for name in FEATURE_NAMES]))
    return rows, dropped


def noise_powers(recordings) -> dict[str, float]:
    """Mean power of each group's RF-off recording (the noise already in its RF-on recordings)."""
    powers = {}
    for r in recordings:
        if r.rf == "off" and r.group not in powers:
            powers[r.group] = float(np.mean(np.abs(r.read()) ** 2))
    return powers


def build(view: str, recordings, workers: int):
    powers = noise_powers(recordings)
    ambient_bases = [r.base for r in recordings if r.group.startswith("ambient_")]
    tasks = [(r, i, view, powers.get(r.group), ambient_bases) for i, r in enumerate(recordings)]
    rows, features, dropped = [], [], collections.Counter()
    with ProcessPoolExecutor(workers) as pool:
        for result, lost in pool.map(windows_of, tasks, chunksize=4):
            for row, vector in result:
                rows.append(row)
                features.append(vector)
            dropped.update(lost)
    return rows, np.array(features, dtype=np.float32), dropped


def save(view: str, rows, features) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{view}.npy", features)
    (OUT / f"{view}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (OUT / "features.json").write_text(json.dumps(list(FEATURE_NAMES)))


def load(view: str) -> tuple[list[dict], np.ndarray]:
    names = json.loads((OUT / "features.json").read_text())
    if names != list(FEATURE_NAMES):
        raise SystemExit("Feature list changed since the dataset was built; rebuild it.")
    rows = [json.loads(line) for line in (OUT / f"{view}.jsonl").read_text().splitlines()]
    return rows, np.load(OUT / f"{view}.npy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--views", default="clean,stress,all," + ",".join(f"no_{a}" for a in augment.ALL))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    recordings = [r for r in radiohound.all_recordings() if r.dropped is None]
    for view in args.views.split(","):
        started = time.time()
        rows, features, dropped = build(view, recordings, args.workers)
        save(view, rows, features)
        counts = collections.Counter(row["label_service"] for row in rows)
        print(f"{view}: {len(rows)} windows in {time.time() - started:.0f} s; dropped {dict(dropped)}")
        print("   " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
