"""Train, evaluate and save the signal classifier on the RadioHound windows.

Needs the views from `python -m finetune.radiohound_dataset`. Every split is by
group (a plan row: its RF-off and RF-on recordings together, or one ambient band
and gain), never by recording or window, because recordings of a row are
near-duplicates.

1. Test groups: a fifth of the groups, stratified by mode and power, set aside.
2. Development: 5-fold grouped cross-validation on the rest. Out-of-fold scores pick
   the training view (augmentation ablation), the temperature and the thresholds.
3. The development model is scored once on the test groups (clean and stress views).
4. Held-out power (train -30/-20 dBm, test -40 dBm) and held-out bandwidth (train
   0.5/2 MHz, test 5 MHz) runs.
5. The shipped model is refit on every group with the chosen view, temperature and thresholds.

    python -m finetune.train_classifier
"""

import argparse
import collections
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from finetune import augment, room_dataset
from finetune.radiohound_dataset import load
from finetune.sources.common import ROOT
from finetune.sources.radiohound import SERVICE
from pipeline.signal_classifier import MODEL_DIR, coarse_probabilities, softmax
from pipeline.signal_features import FEATURE_NAMES

REPORT = ROOT / "finetune" / "out" / "classifier_report.md"
SEED = 20261126
FINE = sorted(SERVICE)
COARSE = sorted(set(SERVICE.values()))
# An answer is given when the demo-class confidence reaches the lowest threshold whose
# answered windows are at least this accurate (out-of-fold); otherwise "unknown".
TARGET_ACCURACY = 0.90
PARAMS = {
    "objective": "multiclass",
    "num_class": len(FINE),
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    # ARGUS_TRAIN_THREADS caps the cores used, so the computer stays usable while it trains.
    "num_threads": int(os.environ.get("ARGUS_TRAIN_THREADS") or os.cpu_count() or 4),
    "seed": SEED,
}
ROUNDS = 300


class Data:
    """Rows and features of one view, with label indices and group names as arrays."""

    def __init__(self, view: str, rows: list[dict] | None = None, x: np.ndarray | None = None):
        self.view = view
        self.rows, self.x = (rows, x) if rows is not None else load(view)
        self.fine = np.array([FINE.index(r["label_signal"]) for r in self.rows])
        self.coarse = np.array([COARSE.index(r["label_service"]) for r in self.rows])
        self.group = np.array([r["group"] for r in self.rows])
        self.power = np.array([r["power_dbm"] if r["power_dbm"] is not None else np.nan for r in self.rows])
        # Room rows (finetune.room_dataset): always trained on, never in a lab split.
        self.place = np.array([r.get("place") or "" for r in self.rows])
        self.is_room = self.place != ""

    def where(self, groups) -> np.ndarray:
        return np.isin(self.group, list(groups))


def combine(lab: Data, room: Data | None) -> Data:
    """A lab view with the room rows appended (the lab view itself when there are none)."""
    if room is None or not len(room.rows):
        return lab
    return Data(lab.view, lab.rows + room.rows, np.concatenate([lab.x, room.x]).astype(np.float32))


def group_table(data: Data) -> dict[str, str]:
    """Stratification key of each group: its signal mode and power ("NOISE" for ambient)."""
    keys = {}
    for row in data.rows:
        if row["rf"] == "on" or row["group"] not in keys:
            mode = row["label_signal"] if row["rf"] == "on" else "NOISE"
            keys[row["group"]] = f"{mode}|{row['power_dbm']}"
    return keys


def split_groups(keys: dict[str, str], folds: int, seed: int) -> list[set]:
    groups = sorted(keys)
    labels = [keys[g] for g in groups]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [set(np.array(groups)[test]) for _, test in splitter.split(groups, labels, groups)]


def weights(fine: np.ndarray) -> np.ndarray:
    """Each fine class weighs the same in total; noise as much as any one mode."""
    counts = np.bincount(fine, minlength=len(FINE)).astype(float)
    w = 1.0 / np.maximum(counts[fine], 1)
    return w * len(fine) / w.sum()


def fit(data: Data, mask: np.ndarray, rounds: int = ROUNDS) -> lgb.Booster:
    train = lgb.Dataset(data.x[mask], data.fine[mask], weight=weights(data.fine[mask]), feature_name=list(FEATURE_NAMES))
    return lgb.train(PARAMS, train, num_boost_round=rounds)


def scores(model: lgb.Booster, x: np.ndarray) -> np.ndarray:
    return model.predict(x, raw_score=True)


# ---- metrics ----------------------------------------------------------------


def balanced(true: np.ndarray, pred: np.ndarray, classes: int) -> float:
    recalls = [np.mean(pred[true == c] == c) for c in range(classes) if np.any(true == c)]
    return float(np.mean(recalls))


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            total += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(total)


def fit_temperature(logits: np.ndarray, fine: np.ndarray) -> float:
    """The temperature that minimises the fine-class negative log-likelihood (grid then refine)."""
    def nll(t):
        p = softmax(logits / t)
        return -np.mean(np.log(np.clip(p[np.arange(len(fine)), fine], 1e-12, None)))

    grid = np.exp(np.linspace(np.log(0.2), np.log(10), 60))
    best = grid[np.argmin([nll(t) for t in grid])]
    fine_grid = np.linspace(best * 0.85, best * 1.15, 31)
    return float(fine_grid[np.argmin([nll(t) for t in fine_grid])])


def pick_threshold(confidence: np.ndarray, correct: np.ndarray, target: float = TARGET_ACCURACY) -> float:
    """Lowest confidence threshold whose answered windows reach the target accuracy."""
    for threshold in np.round(np.arange(0.30, 0.991, 0.01), 2):
        answered = confidence >= threshold
        if answered.sum() >= 20 and correct[answered].mean() >= target:
            return float(threshold)
    return 0.99


def coarse_of(fine_probabilities: np.ndarray) -> np.ndarray:
    return coarse_probabilities(fine_probabilities, FINE, COARSE, SERVICE)


def summary(logits, fine, coarse, temperature=1.0):
    p = softmax(logits / temperature)
    pc = coarse_of(p)
    coarse_pred = pc.argmax(1)
    return {
        "coarse_accuracy": float(np.mean(coarse_pred == coarse)),
        "coarse_balanced": balanced(coarse, coarse_pred, len(COARSE)),
        "fine_accuracy": float(np.mean(p.argmax(1) == fine)),
        "fine_balanced": balanced(fine, p.argmax(1), len(FINE)),
    }


# ---- report helpers -----------------------------------------------------------


def table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def pct(value) -> str:
    return "n/a" if value is None or np.isnan(value) else f"{100 * value:.1f}%"


def per_class(true, pred, names):
    rows = []
    for c, name in enumerate(names):
        inside = true == c
        if inside.any():
            rows.append((name, int(inside.sum()), pct(np.mean(pred[inside] == c))))
    return table(("class", "windows", "accuracy"), rows)


def confusion(true, pred, names) -> str:
    present = [c for c in range(len(names)) if np.any(true == c) or np.any(pred == c)]
    rows = []
    for t in present:
        if not np.any(true == t):
            continue
        rows.append([f"**{names[t]}**"] + [int(np.sum((true == t) & (pred == p))) or "·" for p in present])
    return table(["true \\ predicted"] + [names[p] for p in present], rows)


def coverage_table(confidence, correct) -> str:
    rows = []
    for threshold in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        answered = confidence >= threshold
        rows.append((f"{threshold:.2f}", pct(answered.mean()), pct(correct[answered].mean() if answered.any() else np.nan)))
    return table(("threshold", "coverage", "accuracy when answered"), rows)


def reliability(confidence, correct, bins=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)) -> str:
    rows = []
    for low, high in zip(bins[:-1], bins[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            rows.append((f"{low:.2f}–{high:.2f}", int(inside.sum()), pct(confidence[inside].mean()), pct(correct[inside].mean())))
    return table(("confidence", "windows", "mean confidence", "accuracy"), rows)


# ---- experiments ----------------------------------------------------------------


def oof(train: Data, evals: dict[str, Data], dev_groups: set, folds: list[set]) -> dict[str, np.ndarray]:
    """Out-of-fold logits on each evaluation view for the development groups."""
    out = {name: np.full((len(d.rows), len(FINE)), np.nan) for name, d in evals.items()}
    for fold in folds:
        model = fit(train, train.where(dev_groups - fold) | train.is_room)
        for name, d in evals.items():
            mask = d.where(fold)
            out[name][mask] = scores(model, d.x[mask])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--views", default="clean,all," + ",".join(f"no_{a}" for a in augment.ALL),
                        help="training views compared in the ablation")
    parser.add_argument("--room", type=Path, default=room_dataset.OUT,
                        help="room rows from finetune.room_dataset, added to every training set (default: %(default)s, if built)")
    parser.add_argument("--no-room", action="store_true", help="train on the lab views only")
    args = parser.parse_args()
    started = time.time()
    room = None
    if not args.no_room and (args.room / f"{room_dataset.VIEW}.jsonl").is_file():
        room = Data("room", *room_dataset.load(args.room))
        print(f"room rows: {len(room.rows)} from {sorted(set(room.place))}", flush=True)
    clean, stress = Data("clean"), Data("stress")
    keys = group_table(clean)
    splits = split_groups(keys, 5, SEED)
    test_groups = splits[0]
    dev_groups = set(keys) - test_groups
    folds = split_groups({g: keys[g] for g in dev_groups}, 5, SEED + 1)
    evals = {"clean": clean, "stress": stress}
    dev = {name: d.where(dev_groups) for name, d in evals.items()}
    report = [f"# Signal classifier report\n\nGenerated by `python -m finetune.train_classifier`. Seed {SEED}.\n"]
    report.append(f"Groups: {len(keys)} ({len(dev_groups)} development in 5 folds, {len(test_groups)} test).\n")

    # 1. Augmentation ablation on out-of-fold scores.
    ablation, logits_by_view = [], {}
    for view in args.views.split(","):
        train = combine(clean if view == "clean" else Data(view), room)
        logits = oof(train, evals, dev_groups, folds)
        logits_by_view[view] = logits
        s_clean = summary(logits["clean"][dev["clean"]], clean.fine[dev["clean"]], clean.coarse[dev["clean"]])
        s_stress = summary(logits["stress"][dev["stress"]], stress.fine[dev["stress"]], stress.coarse[dev["stress"]])
        ablation.append((view, s_clean, s_stress, len(train.rows)))
        print(f"{view:<12} clean {s_clean['coarse_balanced']:.3f}  stress {s_stress['coarse_balanced']:.3f}  ({time.time() - started:.0f} s)", flush=True)
    best = max(ablation, key=lambda a: (a[1]["coarse_balanced"] + a[2]["coarse_balanced"]) / 2)[0]
    report.append("## Augmentation ablation (development, out-of-fold)\n")
    report.append("Balanced accuracy over the demo classes. `clean` trains on unaugmented windows; "
                  "`no_X` is every augmentation but X. The stress view is held-out windows with noise, "
                  "frequency shift, IQ imbalance, ambient mixing and 8-bit requantisation always applied.\n")
    report.append(table(("training view", "windows", "clean", "stress", "fine (clean)", "fine (stress)"),
                        [(v, n, pct(c["coarse_balanced"]), pct(s["coarse_balanced"]), pct(c["fine_balanced"]), pct(s["fine_balanced"]))
                         for v, c, s, n in ablation]))
    report.append(f"\nChosen training view: **{best}** (best mean of clean and stress).\n")

    # 2. Calibration and thresholds from the chosen view's out-of-fold scores (both views pooled).
    logits = np.concatenate([logits_by_view[best]["clean"][dev["clean"]], logits_by_view[best]["stress"][dev["stress"]]])
    fine = np.concatenate([clean.fine[dev["clean"]], stress.fine[dev["stress"]]])
    coarse = np.concatenate([clean.coarse[dev["clean"]], stress.coarse[dev["stress"]]])
    temperature = fit_temperature(logits, fine)
    p_raw, p_cal = softmax(logits), softmax(logits / temperature)
    pc_raw, pc_cal = coarse_of(p_raw), coarse_of(p_cal)
    conf, correct = pc_cal.max(1), pc_cal.argmax(1) == coarse
    # Thresholds come from the stress windows only: clean windows are most of the pool and
    # nearly all correct, so on the pool any threshold reaches the target and "unknown" never shows.
    stressed = np.arange(len(coarse)) >= dev["clean"].sum()
    lab_best = clean if best == "clean" else Data(best)
    places_report, room_conf, room_correct = leave_one_place_out(lab_best, room, temperature)
    threshold = pick_threshold(np.concatenate([conf[stressed], room_conf]), np.concatenate([correct[stressed], room_correct]))
    fine_conf, fine_correct = p_cal.max(1), p_cal.argmax(1) == fine
    modulation_threshold = pick_threshold(fine_conf[stressed], fine_correct[stressed])
    report.append("## Calibration (development, out-of-fold, clean and stress pooled)\n")
    report.append(f"Temperature: **{temperature:.2f}**. Expected calibration error of the demo-class confidence: "
                  f"{pct(ece(pc_raw.max(1), pc_raw.argmax(1) == coarse))} before, {pct(ece(conf, correct))} after.\n")
    report.append(reliability(conf, correct))
    report.append(f"\nUnknown threshold: **{threshold:.2f}** (lowest with at least {TARGET_ACCURACY:.0%} accuracy when answered "
                  f"on the stress windows{' and the held-out room places' if room is not None else ''}). "
                  f"Modulation threshold: **{modulation_threshold:.2f}**.\n")
    report.append("Clean and stress pooled:\n")
    report.append(coverage_table(conf, correct))
    report.append("\nStress only:\n")
    report.append(coverage_table(conf[stressed], correct[stressed]))

    if places_report:
        report.append("\n## Room recordings: leave one place out\n")
        report.append("Rule-labelled detections from our own recordings (`finetune/room_dataset.py`). Each place is "
                      "scored by a model trained on the lab view plus the *other* places, next to the same model "
                      "trained on the lab view alone. Accuracy is the demo class before \"unknown\".\n")
        report.append(places_report)

    # 3. The development model on the test groups.
    train = combine(lab_best, room)
    model = fit(train, train.where(dev_groups) | train.is_room)
    report.append("\n## Test groups (never used for any choice)\n")
    for name, d in evals.items():
        mask = d.where(test_groups)
        p = softmax(scores(model, d.x[mask]) / temperature)
        pc = coarse_of(p)
        true, pred, conf_t = d.coarse[mask], pc.argmax(1), pc.max(1)
        answered = conf_t >= threshold
        report.append(f"### {name} view: {mask.sum()} windows\n")
        report.append(f"Demo classes: accuracy {pct(np.mean(pred == true))}, balanced {pct(balanced(true, pred, len(COARSE)))}. "
                      f"At the threshold: coverage {pct(answered.mean())}, accuracy when answered {pct(np.mean(pred[answered] == true[answered]))}. "
                      f"Modulation (fine) accuracy {pct(np.mean(p.argmax(1) == d.fine[mask]))}.\n")
        report.append(per_class(true, pred, COARSE))
        report.append("")
        report.append(confusion(true, pred, COARSE))
        report.append("")
        by_power = []
        for power in (-40.0, -30.0, -20.0):
            inside = (d.power[mask] == power) & (true != COARSE.index("noise"))
            if inside.any():
                by_power.append((f"{power:.0f} dBm", int(inside.sum()), pct(np.mean(pred[inside] == true[inside])),
                                 pct(answered[inside].mean()), pct(np.mean(pred[inside & answered] == true[inside & answered]))))
        report.append(table(("power (signals only)", "windows", "accuracy", "coverage", "accuracy when answered"), by_power))
        report.append("")
        if name == "clean":
            report.append("Fine classes (modulation):\n")
            report.append(confusion(d.fine[mask], p.argmax(1), FINE))
            report.append("")

    # 4. Held-out power and bandwidth.
    report.append("## Held-out power: train -30/-20 dBm, test -40 dBm\n")
    report.append(holdout(train, evals, keys, lambda g: keys[g].endswith("|-40.0"), temperature, threshold))
    report.append("\n## Held-out bandwidth: PSK, QAM and OFDM trained at 0.5/2 MHz, tested at 5 MHz\n")
    wide = {r["group"] for r in clean.rows if r["rf"] == "on" and r["bandwidth_hz"] == 5e6 and r["label_signal"] in
            ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "OFDM")}
    report.append(holdout(train, evals, keys, lambda g: g in wide, temperature, threshold, signals_only=True))

    # 5. Ship: refit on every group.
    final = fit(train, np.ones(len(train.rows), bool))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final.save_model(str(MODEL_DIR / "model.txt"))
    meta = {
        "features": list(FEATURE_NAMES),
        "fine_classes": FINE,
        "coarse_classes": COARSE,
        "service_of": SERVICE,
        "temperature": temperature,
        "threshold": threshold,
        "modulation_threshold": modulation_threshold,
        "training_view": best,
        "trained_on": "every RadioHound group (2026-11 release)"
                      + (f" plus rule-labelled room recordings ({', '.join(sorted(set(room.place)))})" if room is not None else "")
                      + "; report numbers come from the development model",
        "seed": SEED,
    }
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    importance = sorted(zip(FEATURE_NAMES, final.feature_importance("gain")), key=lambda t: -t[1])
    report.append("\n## Feature importance (shipped model, total gain)\n")
    report.append(table(("feature", "gain share"), [(n, pct(g / sum(v for _, v in importance))) for n, g in importance]))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report) + "\n")
    print(f"saved {MODEL_DIR}, report {REPORT} ({time.time() - started:.0f} s)")


def place_splits(room: Data) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(place, train mask, test mask) over the room rows: each place tested by a model that never saw it."""
    return [(place, room.place != place, room.place == place) for place in sorted(set(room.place))]


def leave_one_place_out(lab: Data, room: Data | None, temperature: float) -> tuple[str, np.ndarray, np.ndarray]:
    """Report table, and calibrated confidence and correctness of every held-out room row."""
    if room is None or not len(room.rows):
        return "", np.zeros(0), np.zeros(0, bool)
    lab_only = fit(lab, np.ones(len(lab.rows), bool))
    rows, confs, corrects = [], [], []
    for place, train_mask, test_mask in place_splits(room):
        others = Data(room.view, [r for r, keep in zip(room.rows, train_mask) if keep], room.x[train_mask])
        train = combine(lab, others)
        model = fit(train, np.ones(len(train.rows), bool))
        x, true = room.x[test_mask], room.coarse[test_mask]
        pc = coarse_of(softmax(scores(model, x) / temperature))
        pc_lab = coarse_of(softmax(scores(lab_only, x) / temperature))
        pred, pred_lab = pc.argmax(1), pc_lab.argmax(1)
        confs.append(pc.max(1))
        corrects.append(pred == true)
        for c in sorted(set(true)):
            inside = true == c
            rows.append((place, COARSE[c], int(inside.sum()), pct(np.mean(pred_lab[inside] == c)), pct(np.mean(pred[inside] == c))))
    table_text = table(("held-out place", "class", "detections", "lab only", "lab + other places"), rows)
    return table_text, np.concatenate(confs), np.concatenate(corrects)


def holdout(train: Data, evals: dict[str, Data], keys: dict, is_test, temperature, threshold, signals_only=False) -> str:
    test = {g for g in keys if is_test(g)}
    model = fit(train, ~train.where(test))
    rows = []
    for name, d in evals.items():
        mask = d.where(test)
        if signals_only:
            mask &= d.coarse != COARSE.index("noise")
        p = softmax(scores(model, d.x[mask]) / temperature)
        pc = coarse_of(p)
        true, pred = d.coarse[mask], pc.argmax(1)
        answered = pc.max(1) >= threshold
        rows.append((name, int(mask.sum()), pct(np.mean(pred == true)), pct(balanced(true, pred, len(COARSE))),
                     pct(answered.mean()), pct(np.mean(pred[answered] == true[answered]) if answered.any() else np.nan)))
        if name == "clean":
            detail = per_class(true, pred, COARSE)
    return table(("view", "windows", "accuracy", "balanced", "coverage", "accuracy when answered"), rows) + "\n\nClean view by class:\n\n" + detail


if __name__ == "__main__":
    main()
