"""Check the signal classifier on our own recordings, against reference labels from rules.

    python -m finetune.validate_rules mod-classifier/captures/2026-12-01-room-night [more folders]
    mod-classifier/.venv-ui/bin/python -m finetune.validate_rules <folder> --audit 12   # + pictures

Every saved recording (`.sigmf-meta` + `.sigmf-data`, as `ui.live_cli --save` writes
them) goes through the live steps: `capture_features` finds and measures each signal,
`signal_classifier.predict` names it, and `signal_rules.rule_label` gives a reference
label where a rule can name it with confidence (FM, cellular, a full Wi-Fi channel,
BLE advertising, 433 MHz on-off pulses, the radio's own spurs, noise). Detections no
rule can name stay unlabelled and are not scored.

Writes `<folder>/validation.jsonl` (one row per detection) and prints a report:
coverage, the model's accuracy per rule class, a confusion table, accuracy against the
"unknown" threshold (it suggests one; it does not edit meta.json), the most confidently
wrong cases and what the model calls the unlabelled detections. `--audit N` saves, per
rule class, a picture of N random detections so the rule labels can be checked by eye.
"""

import argparse
import collections
import json
import multiprocessing
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pipeline import signal_classifier
from pipeline.signal_features import FEATURE_NAMES, capture_features
from pipeline.signal_rules import rule_label

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPURS = ROOT / "mod-classifier" / "captures" / "spurs.json"
THRESHOLDS = tuple(round(0.30 + 0.05 * n, 2) for n in range(13))  # 0.30 ... 0.90
TARGET_ACCURACY = 0.90  # the same target the training used to pick the threshold
WORST = 10


# ---------------------------------------------------------------------------
# Reading and labelling
# ---------------------------------------------------------------------------


def read_sigmf(meta_path: Path) -> tuple[np.ndarray, float, float, dict]:
    """(complex64 samples, sample rate, centre frequency, global meta) of a saved recording."""
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text())
    info = meta["global"]
    data = meta_path.with_name(meta_path.name.replace(".sigmf-meta", ".sigmf-data"))
    datatype = info["core:datatype"]
    if datatype in ("ci8", "ci8_le"):
        pairs = np.fromfile(data, dtype=np.int8).astype(np.float32) / float(info.get("argus:scale", 128))
        iq = (pairs[0::2] + 1j * pairs[1::2]).astype(np.complex64)
    elif datatype == "cf32_le":
        iq = np.fromfile(data, dtype="<c8")
    else:
        raise ValueError(f"{meta_path.name}: unsupported datatype {datatype}")
    return iq, float(info["core:sample_rate"]), float(meta["captures"][0]["core:frequency"]), meta


_MODEL = None
_SPURS = None


def _init(model_dir: str | None, spurs: list | None) -> None:
    global _MODEL, _SPURS
    _MODEL = signal_classifier.load(model_dir) if model_dir else signal_classifier.load()
    _SPURS = spurs


def detections(meta_path: Path, spurs=None) -> tuple[list[dict], np.ndarray]:
    """Every detection in a recording: (rows with measurements and rule label, feature matrix).

    The same steps as the live path (`capture_features`), so the features are exactly what
    the model sees; `finetune.room_dataset` uses them for training."""
    iq, rate, centre, meta = read_sigmf(meta_path)
    found = capture_features(iq, rate, centre)
    matrix = np.array([[features[name] for name in FEATURE_NAMES] for _, features in found], dtype=np.float32)
    if not found:
        return [], matrix.reshape(0, len(FEATURE_NAMES))
    capture_s = len(iq) / rate
    info, capture = meta["global"], meta["captures"][0]
    rows = []
    for burst, features in found:
        rule = rule_label(burst, features, capture_s, spurs, sample_rate_hz=rate)
        rows.append({
            "file": str(meta_path),
            "session_label": info.get("argus:label"),
            "time": capture.get("core:datetime"),
            "tuned_hz": centre,
            "center_frequency_hz": round(float(burst["center_frequency_hz"])),
            "bandwidth_hz": round(float(burst["bandwidth_hz"])),
            "snr_db": round(float(burst["snr_db"]), 2),
            "duty_cycle": round(float(burst["duty_cycle"]), 4),
            "pulses": int(burst.get("pulses", 1)),
            "pulse_s": float(10 ** features["log_pulse_s"]) if np.isfinite(features["log_pulse_s"]) else None,
            "start_s": float(burst["start_s"]),
            "end_s": float(burst["end_s"]),
            "rule_class": rule[0] if rule else None,
            "rule": rule[1] if rule else None,
        })
    return rows, matrix


def label_file(meta_path: Path) -> list[dict]:
    """One row per detection in a recording: measurements, rule label and model prediction."""
    rows, matrix = detections(meta_path, _SPURS)
    if not rows:
        return []
    for row, result in zip(rows, signal_classifier.predict(_MODEL, matrix)):
        row.update({
            "model_class": result["label"],
            "label_guess": result["label_guess"],
            "confidence": result["confidence"],
            "modulation": result["modulation"],
        })
    return rows


def label_folder(folder: Path, model_dir: str | None, spurs: list | None, workers: int) -> list[dict]:
    files = sorted(Path(folder).glob("*.sigmf-meta"))
    if not files:
        return []
    rows = []
    # One thread per worker: numpy's BLAS and LightGBM otherwise start a thread per core in
    # every worker. Set before the workers start, so their imports see it.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    # "spawn": LightGBM's thread pool does not survive a fork (the workers hang).
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init, initargs=(model_dir, spurs)) as pool:
        for index, file_rows in enumerate(pool.map(label_file, files, chunksize=8), 1):
            rows.extend(file_rows)
            if index % 200 == 0 or index == len(files):
                print(f"  {folder.name}: {index}/{len(files)} recordings", file=sys.stderr)
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "    -"


def threshold_sweep(rows: list[dict], thresholds=THRESHOLDS) -> list[dict]:
    """Answered share and accuracy when answered, over labelled rows, at each threshold."""
    labelled = [r for r in rows if r["rule_class"]]
    out = []
    for t in thresholds:
        answered = [r for r in labelled if r["confidence"] >= t]
        right = sum(r["label_guess"] == r["rule_class"] for r in answered)
        out.append({"threshold": t, "answered": len(answered), "of": len(labelled), "right": right,
                    "accuracy": right / len(answered) if answered else None})
    return out


def suggest_threshold(sweep: list[dict], target: float = TARGET_ACCURACY) -> float | None:
    """The lowest threshold whose answers are right at least `target` of the time."""
    for row in sweep:
        if row["answered"] and row["accuracy"] >= target:
            return row["threshold"]
    return None


def report(rows: list[dict], current_threshold: float, target: float = TARGET_ACCURACY) -> str:
    lines = []
    total = len(rows)
    labelled = [r for r in rows if r["rule_class"]]
    files = len({r["file"] for r in rows})
    lines.append(f"{total} detections in {files} recordings; {len(labelled)} labelled by a rule "
                 f"({_pct(len(labelled), total).strip()}), {total - len(labelled)} unlabelled (not scored).")

    lines.append("\nPer rule class (guess = the model's top class, before \"unknown\"):")
    lines.append(f"  {'rule class':14s} {'n':>6s} {'guess right':>12s} {'answered':>9s} {'right when answered':>20s}")
    for cls, group in sorted(collections.Counter(r["rule_class"] for r in labelled).items(), key=lambda x: -x[1]):
        members = [r for r in labelled if r["rule_class"] == cls]
        right = sum(r["label_guess"] == cls for r in members)
        answered = [r for r in members if r["model_class"] != signal_classifier.UNKNOWN]
        right_answered = sum(r["model_class"] == cls for r in answered)
        lines.append(f"  {cls:14s} {len(members):6d} {_pct(right, len(members)):>12s} {_pct(len(answered), len(members)):>9s} "
                     f"{_pct(right_answered, len(answered)):>20s}")

    if labelled:
        guesses = sorted({r["label_guess"] for r in labelled})
        lines.append("\nConfusion (rows: rule, columns: model guess):")
        lines.append("  " + " " * 14 + "".join(f"{g[:10]:>11s}" for g in guesses))
        for cls in sorted({r["rule_class"] for r in labelled}):
            counts = collections.Counter(r["label_guess"] for r in labelled if r["rule_class"] == cls)
            lines.append(f"  {cls:14s}" + "".join(f"{counts.get(g, 0):11d}" for g in guesses))

        sweep = threshold_sweep(rows)
        lines.append(f"\n\"Unknown\" threshold, on labelled detections (target: right {target:.0%} of the time):")
        lines.append(f"  {'threshold':>9s} {'answered':>9s} {'right when answered':>20s}")
        for row in sweep:
            mark = "  <- current" if abs(row["threshold"] - current_threshold) < 0.026 else ""
            accuracy = f"{100 * row['accuracy']:5.1f}%" if row["accuracy"] is not None else "    -"
            lines.append(f"  {row['threshold']:9.2f} {_pct(row['answered'], row['of']):>9s} {accuracy:>20s}{mark}")
        suggested = suggest_threshold(sweep, target)
        lines.append(f"  Suggested: {suggested:.2f}" if suggested is not None else
                     f"  No threshold reaches {target:.0%} here: the model needs room data, not a new threshold.")

        wrong = sorted((r for r in labelled if r["label_guess"] != r["rule_class"]), key=lambda r: -r["confidence"])
        if wrong:
            lines.append(f"\nMost confidently wrong (top {WORST}):")
            for r in wrong[:WORST]:
                lines.append(f"  {r['confidence']:.2f}  model {r['label_guess']:12s} rule {r['rule_class']:12s} "
                             f"{r['center_frequency_hz'] / 1e6:9.3f} MHz {r['bandwidth_hz'] / 1e6:6.2f} MHz wide  "
                             f"{Path(r['file']).name}")

    unlabelled = [r for r in rows if not r["rule_class"]]
    if unlabelled:
        lines.append("\nUnlabelled detections: what the model calls them, by tuned frequency:")
        by_stop = collections.defaultdict(collections.Counter)
        for r in unlabelled:
            by_stop[r["tuned_hz"]][r["model_class"]] += 1
        for tuned in sorted(by_stop):
            counts = by_stop[tuned]
            text = ", ".join(f"{name} {n}" for name, n in counts.most_common(4))
            lines.append(f"  {tuned / 1e6:9.3f} MHz ({sum(counts.values()):5d}): {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Audit pictures
# ---------------------------------------------------------------------------


def audit(rows: list[dict], out_dir: Path, per_class: int, seed: int = 0) -> list[Path]:
    """Per rule class, a grid of spectrogram crops of `per_class` random detections."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    saved = []
    for cls in sorted({r["rule_class"] for r in rows if r["rule_class"]}):
        members = [r for r in rows if r["rule_class"] == cls]
        picked = rng.sample(members, min(per_class, len(members)))
        cols = 4
        fig, axes = plt.subplots((len(picked) + cols - 1) // cols, cols, figsize=(4 * cols, 3 * ((len(picked) + cols - 1) // cols)),
                                 squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, picked):
            iq, rate, centre, _ = read_sigmf(Path(r["file"]))
            nfft = 256
            frames = len(iq) // nfft
            spec = np.fft.fftshift(np.abs(np.fft.fft(iq[: frames * nfft].reshape(frames, nfft), axis=1)) ** 2, axes=1)
            spec = 10 * np.log10(spec + 1e-12)
            freqs = (np.arange(nfft) - nfft / 2) * rate / nfft + centre
            half = max(1.5 * r["bandwidth_hz"], 0.5e6)
            keep = np.abs(freqs - r["center_frequency_hz"]) <= half
            ax.axis("on")
            ax.imshow(spec[:, keep].T, aspect="auto", origin="lower", cmap="viridis",
                      extent=(0, frames * nfft / rate * 1e3, freqs[keep][0] / 1e6, freqs[keep][-1] / 1e6),
                      vmin=np.percentile(spec, 20), vmax=spec.max())
            ax.axvspan(r["start_s"] * 1e3, r["end_s"] * 1e3, color="white", alpha=0.12)
            ax.set_title(f"model {r['label_guess']} {r['confidence']:.2f}\n{r['center_frequency_hz'] / 1e6:.3f} MHz, "
                         f"{r['bandwidth_hz'] / 1e6:.2f} MHz, {r['snr_db']:.0f} dB", fontsize=8)
            ax.set_xlabel("ms", fontsize=7)
            ax.set_ylabel("MHz", fontsize=7)
            ax.tick_params(labelsize=6)
        fig.suptitle(f"rule: {cls} ({len(members)} detections, {len(picked)} shown)")
        fig.tight_layout()
        path = out_dir / f"audit-{cls}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        saved.append(path)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+", help="capture folders written by ui.live_cli --save")
    parser.add_argument("--model", help="model folder (default: models/signal-classifier)")
    parser.add_argument("--spurs", type=Path, help=f"the radio's spur list (default: {DEFAULT_SPURS.relative_to(ROOT)} if it exists)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--audit", type=int, default=0, metavar="N", help="save N example pictures per rule class")
    args = parser.parse_args(argv)

    spurs_path = args.spurs or (DEFAULT_SPURS if DEFAULT_SPURS.is_file() else None)
    spurs = json.loads(spurs_path.read_text())["spurs"] if spurs_path else None
    model = signal_classifier.load(args.model) if args.model else signal_classifier.load()

    rows = []
    for folder in args.folders:
        folder_rows = label_folder(folder, args.model, spurs, args.workers)
        with (folder / "validation.jsonl").open("w") as out:
            for row in folder_rows:
                out.write(json.dumps(row) + "\n")
        print(f"wrote {len(folder_rows)} rows to {folder / 'validation.jsonl'}", file=sys.stderr)
        rows.extend(folder_rows)
    if not rows:
        print("No detections: are these folders written by ui.live_cli --save?")
        return 1
    print(f"Spur list: {spurs_path or 'none (run ui.live_cli --find-spurs)'}")
    print(report(rows, model.meta["threshold"]))
    if args.audit:
        for path in audit(rows, args.folders[0] / "audit", args.audit):
            print(f"audit picture: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
