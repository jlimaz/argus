"""Training rows from our own room recordings, labelled by the reference rules.

    python -m finetune.room_dataset mod-classifier/captures/2026-12-02-room-night \
        mod-classifier/captures/2026-12-02-classroom mod-classifier/captures/2026-12-02-library

Every saved recording (`ui.live_cli --save`) goes through the live steps
(`capture_features`); each detection a rule in `pipeline.signal_rules` can name becomes a
training row with the model's fine class (bluetooth -> GFSK, fm_broadcast -> FM,
cellular -> OFDM, noise -> NOISE, ...). Unlabelled detections are left out.

Rows follow the RadioHound view format (`finetune.radiohound_dataset.load` reads them),
plus `place`: the session label of the recording (room-night, classroom, library).
`group` is the place and a 30-minute block, so neighbouring recordings, which are
near-duplicates, stay on one side of any split. Writes finetune/out/room/room.{jsonl,npy}.
"""

import argparse
import collections
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from finetune import validate_rules
from finetune.sources.common import ROOT
from finetune.sources.radiohound import SERVICE
from pipeline.signal_features import FEATURE_NAMES

OUT = ROOT / "finetune" / "out" / "room"
VIEW = "room"
SOURCE = "room_2026_12"
BLOCK_MINUTES = 30
# Rule class -> the model's fine class. Each of these demo classes has one fine class.
FINE_OF = {"bluetooth": "GFSK", "fm_broadcast": "FM", "cellular": "OFDM", "noise": "NOISE",
           "keyfob_ook": "OOK", "carrier": "CW", "wifi": "OFDM_BURST"}

_SPURS = None


def _init(spurs) -> None:
    global _SPURS
    _SPURS = spurs


def _block(time_text: str | None) -> str:
    if not time_text:
        return "unknown-time"
    when = datetime.fromisoformat(time_text.replace("Z", "+00:00"))
    minute = when.minute - when.minute % BLOCK_MINUTES
    return when.strftime(f"%Y-%m-%dT%H:{minute:02d}")


def rows_for_file(meta_path: Path) -> tuple[list[dict], np.ndarray]:
    """Training rows (labelled detections only) and their features, for one recording."""
    found, matrix = validate_rules.detections(meta_path, _SPURS)
    rows, keep = [], []
    for index, row in enumerate(found):
        fine = FINE_OF.get(row["rule_class"] or "")
        if fine is None:
            continue
        place = row["session_label"] or Path(meta_path).parent.name
        rows.append({
            "label_service": SERVICE[fine],
            "label_signal": fine,
            "group": f"{place}|{_block(row['time'])}",
            "place": place,
            "rf": "off" if fine == "NOISE" else "on",
            "power_dbm": None,
            "bandwidth_hz": row["bandwidth_hz"],
            "snr_db": None,
            "source": SOURCE,
            "file": row["file"],
            "simulated": False,
            "frequency_assigned": True,
            "view": VIEW,
            "rule": row["rule"],
            "tuned_hz": row["tuned_hz"],
            "center_frequency_hz": row["center_frequency_hz"],
            "detected_snr_db": row["snr_db"],
        })
        keep.append(index)
    return rows, matrix[keep] if keep else np.zeros((0, len(FEATURE_NAMES)), np.float32)


def build(folders: list[Path], spurs, workers: int) -> tuple[list[dict], np.ndarray]:
    files = sorted(f for folder in folders for f in Path(folder).glob("*.sigmf-meta"))
    rows, blocks = [], []
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init, initargs=(spurs,)) as pool:
        for index, (file_rows, matrix) in enumerate(pool.map(rows_for_file, files, chunksize=8), 1):
            rows.extend(file_rows)
            blocks.append(matrix)
            if index % 500 == 0 or index == len(files):
                print(f"  {index}/{len(files)} recordings", file=sys.stderr)
    features = np.concatenate(blocks) if blocks else np.zeros((0, len(FEATURE_NAMES)), np.float32)
    return rows, features.astype(np.float32)


def save(rows: list[dict], features: np.ndarray, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.json").write_text(json.dumps(list(FEATURE_NAMES)))
    (out / f"{VIEW}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    np.save(out / f"{VIEW}.npy", features)


def load(out: Path = OUT) -> tuple[list[dict], np.ndarray]:
    names = json.loads((out / "features.json").read_text())
    if names != list(FEATURE_NAMES):
        raise SystemExit("Feature list changed since the room view was built; rebuild it.")
    rows = [json.loads(line) for line in (out / f"{VIEW}.jsonl").read_text().splitlines()]
    return rows, np.load(out / f"{VIEW}.npy")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+", help="capture folders written by ui.live_cli --save")
    parser.add_argument("--spurs", type=Path, help="the radio's spur list (default: the one validate_rules uses)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)
    spurs_path = args.spurs or (validate_rules.DEFAULT_SPURS if validate_rules.DEFAULT_SPURS.is_file() else None)
    spurs = json.loads(spurs_path.read_text())["spurs"] if spurs_path else None
    rows, features = build(args.folders, spurs, args.workers)
    save(rows, features)
    counts = collections.Counter((row["place"], row["label_service"]) for row in rows)
    print(f"{len(rows)} rows in {len({row['group'] for row in rows})} groups -> {OUT}")
    for place in sorted({row["place"] for row in rows}):
        text = ", ".join(f"{cls} {n}" for (p, cls), n in sorted(counts.items()) if p == place)
        print(f"  {place}: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
