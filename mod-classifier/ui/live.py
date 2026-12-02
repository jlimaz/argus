"""One pass over a list of frequencies: record each, find its bursts, classify them.

`scan` is what the app will call; `ui.live_cli` only displays its results. Two
classifiers can name the bursts:

- `RadioHoundClassifier` (the default): trained on the team's own HackRF recordings
  (`pipeline.signal_classifier`, model in `models/signal-classifier/`).
- `RoutedClassifier`: the mod-classifier wave 5 models through `service.classify`,
  the Burst Router's own path (needs the `.venv-ui` environment).

Without a classifier, the bursts are found and measured but not classified (to
test the radio on its own).

A source is anything with `read(frequency_hz) -> service.Recording`: the HackRF
(`HackRFSource`) or a folder of saved recordings (`ReplaySource`).
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ui import hackrf, service  # first: service puts the repo root (for pipeline/) on sys.path

from mcls.contracts import band_of  # noqa: E402
from pipeline.features import detect_bursts  # noqa: E402
from pipeline import signal_level  # noqa: E402
from pipeline.signal_rules import matches_spur, rule_label  # noqa: E402


@dataclass(frozen=True)
class Stop:
    name: str
    frequency_hz: float


# Everyday signals the classifier's bands cover. FM is there to check the antenna:
# broadcast stations are always on and strong.
PRESETS = (
    Stop("FM radio", 98.0e6),
    Stop("433 MHz sensors", 433.92e6),
    Stop("915 MHz ISM", 915.0e6),
    Stop("Cellular (AWS)", 2130e6),
    # Bluetooth LE advertising channels 37/38/39 (2402/2426/2480 MHz), tuned 3 MHz off
    # so the radio's DC spike is not on top of them.
    Stop("BLE adv ch 37", 2405e6),
    Stop("Wi-Fi ch 1", 2412e6),
    Stop("BLE adv ch 38", 2429e6),
    Stop("Wi-Fi ch 6", 2437e6),
    Stop("Wi-Fi ch 11", 2462e6),
    Stop("BLE adv ch 39", 2477e6),
    Stop("Wi-Fi 5G ch 36", 5180e6),
    Stop("Wi-Fi 5G ch 157", 5785e6),
)

SPECTRUM_BINS = 64
FFT_SIZE = 1024
#: Rough distance: the 1 m reference levels you measured (`ui.live_cli --calibrate-proximity`).
PROXIMITY_FILE = Path(__file__).resolve().parents[1] / "captures" / "proximity.json"
#: Stops in these ranges are searched for Wi-Fi frames (2.4 GHz and 5 GHz Wi-Fi).
WIFI_RANGES_HZ = ((2400e6, 2484e6), (5150e6, 5895e6))
_references = {"mtime": None, "data": {}}


def references() -> dict:
    """The calibration file, re-read when it changes (a calibration in another terminal shows up live)."""
    try:
        mtime = PROXIMITY_FILE.stat().st_mtime
    except OSError:
        return {}
    if mtime != _references["mtime"]:
        _references.update(mtime=mtime, data=signal_level.load_references(PROXIMITY_FILE))
    return _references["data"]


def proximity_kind(burst: dict) -> str | None:
    """Which 1 m reference a burst's distance is judged against: Bluetooth only (Wi-Fi is per frame)."""
    return "bluetooth" if "bluetooth" in (burst.get("class"), burst.get("rule_class")) else None


def add_level(burst: dict, rec, raw_burst: dict | None = None) -> None:
    """`level_db`, `saturated` and, for Bluetooth with a calibration, a rough `distance`."""
    level, saturated = signal_level.burst_level_db(rec.iq, rec.sample_rate_hz, rec.center_frequency_hz,
                                                   raw_burst or burst, getattr(rec, "gain_db", 0.0))
    burst["level_db"], burst["saturated"] = round(level, 1), saturated
    kind = proximity_kind(burst)
    burst["distance"] = signal_level.describe(level, references(), kind) if kind else ""


def wifi_summary(rec) -> dict | None:
    """Wi-Fi frames in a recording at a Wi-Fi stop: how many, the strongest level, a rough distance."""
    if not any(low <= rec.center_frequency_hz <= high for low, high in WIFI_RANGES_HZ):
        return None
    frames = signal_level.wifi_frames(rec.iq, rec.sample_rate_hz, getattr(rec, "gain_db", 0.0))
    if not frames:
        return {"frames": 0, "strongest_db": None, "saturated": False, "distance": ""}
    strongest = max(frame["level_db"] for frame in frames)
    return {"frames": len(frames), "strongest_db": strongest, "saturated": any(f["saturated"] for f in frames),
            "distance": signal_level.describe(strongest, references(), "wifi")}


class Source(Protocol):
    def read(self, frequency_hz: float) -> service.Recording: ...


@dataclass
class HackRFSource:
    """The HackRF plugged into this computer."""

    lna_db: int = hackrf.LNA_DB
    vga_db: int = hackrf.VGA_DB
    amp: bool = False
    seconds: float = hackrf.SECONDS
    runner: hackrf.Runner = hackrf.run

    def read(self, frequency_hz: float) -> service.Recording:
        return hackrf.capture(frequency_hz, seconds=self.seconds, lna_db=self.lna_db, vga_db=self.vga_db,
                              amp=self.amp, runner=self.runner)


@dataclass
class ReplaySource:
    """Recordings saved with `--save`, played back in turn for each frequency."""

    folder: Path
    files: dict[float, list[Path]] = field(default_factory=dict)
    _next: dict[float, int] = field(default_factory=lambda: defaultdict(int))

    def __post_init__(self):
        self.folder = Path(self.folder)
        found = defaultdict(list)
        for meta in sorted(self.folder.glob("*.sigmf-meta")):
            captures = json.loads(meta.read_text()).get("captures") or [{}]
            if captures[0].get("core:frequency") is not None:
                found[float(captures[0]["core:frequency"])].append(meta)
        if not found:
            raise hackrf.HackRFError(f"No saved recordings (.sigmf-meta) in {self.folder}.")
        self.files = dict(found)

    def stops(self) -> list[Stop]:
        return [Stop("saved", f) for f in sorted(self.files)]

    def read(self, frequency_hz: float) -> service.Recording:
        paths = self.files.get(frequency_hz)
        if not paths:
            raise hackrf.HackRFError(f"No saved recording at {frequency_hz / 1e6:.3f} MHz in {self.folder}.")
        index = self._next[frequency_hz]
        self._next[frequency_hz] = index + 1
        return hackrf.load_sigmf(paths[index % len(paths)])


class RadioHoundClassifier:
    """The signal classifier trained on the RadioHound HackRF recordings (`pipeline.signal_classifier`).

    Its `classify` removes the DC offset and skips the DC spike itself, measures each
    signal (`pipeline.signal_features`) and names it with a demo class, or "unknown"
    below the calibrated threshold. Signals it calls noise are counted but not shown."""

    name = "radiohound"

    def __init__(self, path: Path | None = None):
        from pipeline import signal_classifier

        self._module = signal_classifier
        self.model = signal_classifier.load(path) if path else signal_classifier.load()

    def describe(self) -> str:
        return f"RadioHound classifier (\"unknown\" below {self.model.meta['threshold']:.0%} confidence)"

    def classify(self, rec: service.Recording) -> tuple[list[dict], int]:
        """The same steps as `signal_classifier.classify`, keeping the features for the rules."""
        from pipeline.signal_features import FEATURE_NAMES, capture_features

        found = capture_features(rec.iq, rec.sample_rate_hz, rec.center_frequency_hz)
        if not found:
            return [], 0
        matrix = np.array([[features[name] for name in FEATURE_NAMES] for _, features in found], dtype=np.float32)
        capture_s = len(rec.iq) / rec.sample_rate_hz
        shown = []
        for (burst, features), result in zip(found, self._module.predict(self.model, matrix)):
            if result["label_guess"] == "noise":
                continue
            row = {key: burst.get(key) for key in self._module.BURST_FIELDS}
            row["pulses"] = burst.get("pulses")
            row.update(result)
            row["class"] = row["label"]
            row["band"] = band_of(row["center_frequency_hz"])
            notes = [] if row["modulation"] == self._module.UNKNOWN else [row["modulation"]]
            if row["label"] == self._module.UNKNOWN:
                notes.append(f"guess: {row['label_guess']}")
            row["detail"] = ", ".join(notes)
            rule = rule_label(burst, features, capture_s, sample_rate_hz=rec.sample_rate_hz)
            row["rule_class"], row["rule"] = rule if rule else ("", "")
            add_level(row, rec, burst)
            shown.append(row)
        return shown, len(found)


class RoutedClassifier:
    """The mod-classifier wave 5 models with band routing: the Burst Router's own `service.classify`."""

    name = "mod"

    def __init__(self, bank: service.Bank | None = None):
        self.bank = bank or service.load_bank()

    def describe(self) -> str:
        return "mod-classifier wave 5 (CNN, kNN, LightGBM, routed by band)"

    def classify(self, rec: service.Recording) -> tuple[list[dict], int]:
        result = service.classify(self.bank, rec)
        for row in result["bursts"]:
            row["detail"] = f"{row['chosen_label']}, {row['agreement']}"
            if row.get("always_on"):
                row["detail"] += ", always on"
        return result["bursts"], result["bursts_found"]


CLASSIFIERS = {"radiohound": RadioHoundClassifier, "mod": RoutedClassifier}


class Classifier(Protocol):
    name: str

    def describe(self) -> str: ...

    def classify(self, rec: service.Recording) -> tuple[list[dict], int]: ...


@dataclass
class StopResult:
    stop: Stop
    band: str
    spectrum_db: np.ndarray  # SPECTRUM_BINS levels in dB above the noise floor, low to high frequency
    peak_db: float
    bursts: list[dict]  # rows with class, confidence, detail and rule_class (`pipeline.signal_rules`)
    bursts_found: int
    classified: bool
    seconds: float  # wall time for recording + processing
    recording: service.Recording | None = None
    hidden: int = 0  # bursts left out by `tidy` (too weak, or a known spur)
    wifi: dict | None = None  # Wi-Fi frames at a Wi-Fi stop (`wifi_summary`)


def spectrum(iq: np.ndarray, bins: int = SPECTRUM_BINS) -> np.ndarray:
    """Average power spectrum in `bins` columns (each the strongest of its FFT bins), in dB above the median."""
    usable = len(iq) - len(iq) % FFT_SIZE
    if usable == 0:
        return np.zeros(bins)
    frames = iq[:usable].reshape(-1, FFT_SIZE) * np.hanning(FFT_SIZE).astype(np.float32)
    power = np.fft.fftshift((np.abs(np.fft.fft(frames, axis=1)) ** 2).mean(axis=0))
    columns = power[: FFT_SIZE - FFT_SIZE % bins].reshape(bins, -1).max(axis=1)
    floor = max(float(np.median(power)), 1e-30)
    return 10 * np.log10(np.maximum(columns, 1e-30) / floor)


def process(stop: Stop, rec: service.Recording, classifier: Classifier | None = None) -> StopResult:
    """Bursts (classified when a classifier is given) and spectrum for one recording."""
    started = time.monotonic()
    if classifier is not None:
        bursts, found = classifier.classify(rec)
    else:
        bursts = detect_bursts(rec.iq, rec.sample_rate_hz, rec.center_frequency_hz)
        found = len(bursts)
        for burst in bursts:
            burst["band"] = band_of(burst["center_frequency_hz"])
    capture_s = len(rec.iq) / rec.sample_rate_hz
    for burst in bursts:
        if "rule_class" not in burst:
            rule = rule_label(burst, None, capture_s, sample_rate_hz=rec.sample_rate_hz)
            burst["rule_class"], burst["rule"] = rule if rule else ("", "")
        if "level_db" not in burst:
            add_level(burst, rec)
        burst.pop("spans", None)  # sample indices: not needed past this point
    levels = spectrum(rec.iq)
    return StopResult(stop, band_of(stop.frequency_hz), levels, float(levels.max()), bursts, found,
                      classifier is not None, time.monotonic() - started, rec, wifi=wifi_summary(rec))


def scan(stops: list[Stop], source: Source, classifier: Classifier | None = None,
         on_result: Callable[[StopResult], None] | None = None) -> list[StopResult]:
    """Record and process each stop in order. `on_result` is called after each one (for a live display)."""
    results = []
    for stop in stops:
        started = time.monotonic()
        rec = source.read(stop.frequency_hz)
        result = process(stop, rec, classifier)
        result.seconds = time.monotonic() - started
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


# ---------------------------------------------------------------------------
# Cleaning up what is shown. None of this changes what the model says.
# ---------------------------------------------------------------------------

#: Bursts weaker than this (dB above the noise) are hidden: at 1 dB a "burst" is noise wobble.
MIN_SNR_DB = 3.0
#: `find_spurs`: what counts as narrow, and how close two detections must be to be the same tone.
SPUR_MAX_WIDTH_HZ = 200e3
SPUR_TOLERANCE_HZ = 50e3


@dataclass
class Spurs:
    """Narrow always-on signals the radio makes itself, found with the antenna unplugged."""

    spurs: list[dict] = field(default_factory=list)  # {"frequency_hz", "bandwidth_hz"}

    def matches(self, burst: dict) -> bool:
        return matches_spur(burst, self.spurs)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"spurs": self.spurs}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Spurs":
        return cls(json.loads(Path(path).read_text())["spurs"])


def find_spurs(passes: list[list[StopResult]]) -> Spurs:
    """Narrow detections found in every pass (run with the antenna unplugged, so nothing real is there)."""
    found = []
    by_stop = defaultdict(list)
    for results in passes:
        for result in results:
            by_stop[result.stop].append(result)
    for results in by_stop.values():
        first, rest = results[0], results[1:]
        for burst in first.bursts:
            if burst["bandwidth_hz"] > SPUR_MAX_WIDTH_HZ:
                continue
            frequency = burst["center_frequency_hz"]
            if all(any(abs(b["center_frequency_hz"] - frequency) <= SPUR_TOLERANCE_HZ for b in r.bursts) for r in rest):
                found.append({"frequency_hz": round(frequency), "bandwidth_hz": round(burst["bandwidth_hz"])})
    return Spurs(sorted(found, key=lambda spur: spur["frequency_hz"]))


def tidy(result: StopResult, min_snr_db: float = MIN_SNR_DB, spurs: Spurs | None = None) -> StopResult:
    """Hide weak bursts and known spurs (in place; also returned)."""
    kept = []
    for burst in result.bursts:
        if burst["snr_db"] < min_snr_db or (spurs is not None and spurs.matches(burst)):
            result.hidden += 1
            continue
        kept.append(burst)
    result.bursts = kept
    return result


@dataclass
class Seen:
    name: str
    passes: int  # passes this class appeared in
    of: int  # passes remembered
    confidence: float  # mean confidence where it appeared


class History:
    """The last few passes per stop, so a label is judged over time instead of one 0.1 s look."""

    def __init__(self, passes: int = 5):
        self.passes = passes
        self.results: dict[Stop, deque[StopResult]] = defaultdict(lambda: deque(maxlen=passes))

    def add(self, result: StopResult) -> None:
        self.results[result.stop].append(result)

    def seen(self, stop: Stop) -> list[Seen]:
        """Classes named at this stop, most passes first. "unknown" and noise are not counted."""
        results = self.results.get(stop) or ()
        passes, confidences = Counter(), defaultdict(list)
        for result in results:
            best = {}
            for burst in result.bursts:
                name = burst.get("class")
                if name and name not in ("unknown", "noise"):
                    best[name] = max(best.get(name, 0.0), float(burst.get("confidence", 0.0)))
            for name, confidence in best.items():
                passes[name] += 1
                confidences[name].append(confidence)
        return [Seen(name, count, len(results), float(np.mean(confidences[name])))
                for name, count in sorted(passes.items(), key=lambda item: (-item[1], -np.mean(confidences[item[0]])))]
