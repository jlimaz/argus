"""Listen with the HackRF from the app: scan the stops over and over, keep what was heard.

The radio work is `mod-classifier/ui/live.py` (record a stop, find its bursts, name them
with the RadioHound classifier, hide noise and known spurs). This module runs it in a
background thread, keeps the latest result per stop, judges labels over the last few
passes, raises alerts (`pipeline.live_alerts`) and hands a JSON snapshot to the server.

Receive only: nothing here transmits.

A "rig" is what the session listens with: `stops` (name, frequency) and `step(stop)`,
which records and processes one stop. `radio_rig` builds the real one; tests pass fakes,
so the mod-classifier code is only imported when someone presses Listen.
"""

import os
import sys
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pipeline.live_alerts import WINDOW, AlertTracker

ROOT = Path(__file__).resolve().parent.parent
MOD_DIR = ROOT / "mod-classifier"
SPURS_FILE = MOD_DIR / "captures" / "spurs.json"
DEFAULT_REPLAY_DIR = MOD_DIR / "captures" / "2026-12-02-room-night"
SOURCES = ("radio", "replay")
#: A label is "steady" when it was heard in more than this share of the remembered passes.
STEADY_SHARE = 0.5
#: Classes that are not worth listing as "heard".
NOT_HEARD = {"unknown", "noise", ""}
#: Spectrum columns per stop: enough for the panorama chart, small enough to poll.
SPECTRUM_BINS = 256
#: Spectra kept per stop for the waterfall (one per pass, about 3.5 s each).
HISTORY_ROWS = 80


def replay_dir():
    return Path(os.environ.get("ARGUS_REPLAY_DIR") or DEFAULT_REPLAY_DIR)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Rig:
    stops: list  # objects with .name and .frequency_hz
    step: Callable  # stop -> {"band", "spectrum_db", "peak_db", "bursts", "hidden"}
    describe: str = ""
    device: dict | None = None  # what is listening, for the device card


def _mod_classifier():
    if str(MOD_DIR) not in sys.path:
        sys.path.insert(0, str(MOD_DIR))


def probe_radio():
    """The HackRF plugged into this computer, or why there is none. Never call it while listening:
    `hackrf_info` cannot open a board that `hackrf_transfer` holds."""
    _mod_classifier()
    from ui import hackrf  # noqa: PLC0415

    try:
        board = hackrf.check()
    except hackrf.HackRFError as exc:
        return {"kind": "radio", "name": "HackRF One", "connected": False, "error": str(exc)}
    return {
        "kind": "radio",
        "name": "HackRF One",
        "connected": True,
        "serial": board.serial,
        "firmware": board.firmware,
        "link": "USB",
        "sample_rate_hz": hackrf.SAMPLE_RATE_HZ,
        "lna_db": hackrf.LNA_DB,
        "vga_db": hackrf.VGA_DB,
        "amp": False,
        "receive_only": True,
    }


def replay_device(folder=None):
    folder = Path(folder or replay_dir())
    count = len(list(folder.glob("*.sigmf-meta"))) if folder.is_dir() else 0
    return {"kind": "replay", "name": "Saved recordings", "connected": count > 0, "folder": folder.name,
            "recordings": count, "error": None if count else f"No saved recordings in {folder}."}


def radio_rig(source):
    """The HackRF (or saved recordings) with the RadioHound classifier, from mod-classifier/ui."""
    _mod_classifier()
    from ui import live  # noqa: PLC0415  (heavy; only when listening)

    classifier = live.RadioHoundClassifier()
    spurs = live.Spurs.load(SPURS_FILE) if SPURS_FILE.is_file() else None
    if source == "replay":
        folder = replay_dir()
        if not folder.is_dir():
            raise ValueError(f"The replay folder {folder} does not exist. Set ARGUS_REPLAY_DIR.")
        reader = live.ReplaySource(folder)
        names = {preset.frequency_hz: preset.name for preset in live.PRESETS}
        stops = [live.Stop(names.get(stop.frequency_hz, f"{stop.frequency_hz / 1e6:.1f} MHz"), stop.frequency_hz)
                 for stop in reader.stops()]
        describe = f"saved recordings in {folder.name}"
        device = replay_device(folder)
    else:
        device = probe_radio()
        if not device["connected"]:
            raise ValueError(device["error"])
        reader = live.HackRFSource()
        stops = list(live.PRESETS)
        describe = "the HackRF"

    def step(stop):
        recording = reader.read(stop.frequency_hz)
        result = live.tidy(live.process(stop, recording, classifier), spurs=spurs)
        levels = live.spectrum(recording.iq, bins=SPECTRUM_BINS)
        return {
            "band": result.band,
            "span_hz": recording.sample_rate_hz,
            "spectrum_db": [round(float(level), 1) for level in levels],
            "peak_db": round(result.peak_db, 1),
            "bursts": result.bursts,
            "hidden": result.hidden,
            "wifi": result.wifi,  # Wi-Fi frames at a Wi-Fi stop: count, strongest level, rough distance
        }

    device["stops"] = len(stops)
    device["span_hz"] = 20e6
    return Rig(stops, step, describe, device)


def _signal(burst):
    triage = burst.get("triage") or {}
    return {
        "frequency_hz": burst["center_frequency_hz"],
        "bandwidth_hz": burst.get("bandwidth_hz"),
        "snr_db": round(float(burst.get("snr_db") or 0), 1),
        "class": burst.get("class") or "unknown",
        "confidence": round(float(burst.get("confidence") or 0), 2),
        "guess": burst.get("label_guess") or "",
        "rule_class": burst.get("rule_class") or "",
        "triage": triage.get("triage", ""),
        "site_title": triage.get("title", ""),
        # Signal strength (dB, receive gain removed) and, for calibrated Bluetooth, a rough distance.
        "level_db": burst.get("level_db"),
        "distance": burst.get("distance") or "",
    }


class LiveSession:
    """One listening session at a time; `snapshot()` is safe to call from any thread."""

    def __init__(self, rig_factory=radio_rig, on_update=None, tracker_factory=AlertTracker, clock=_now):
        self.rig_factory = rig_factory
        self.on_update = on_update
        self.tracker_factory = tracker_factory
        self.clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._reset(None, "")

    def _reset(self, source, describe):
        self.source = source
        self.describe = describe
        self.passes = 0
        self.started_at = None
        self.error = None
        self.stops = {}  # name -> latest stop view
        self.order = []
        self.seen = defaultdict(lambda: deque(maxlen=WINDOW))  # name -> [{class: confidence}]
        self.tracker = None
        self.history = defaultdict(lambda: deque(maxlen=HISTORY_ROWS))  # name -> recent spectra, newest last
        self.plan = []  # every stop in order: {name, frequency_hz}
        self.current = None  # the stop being recorded now
        self.device = None

    @property
    def listening(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, source="radio"):
        """Build the rig and start listening. Raises RuntimeError if already listening, ValueError on bad input."""
        if source not in SOURCES:
            raise ValueError(f"Unknown source {source!r}. Use one of: {', '.join(SOURCES)}.")
        with self._lock:
            if self.listening:
                raise RuntimeError("Already listening. Stop first.")
        rig = self.rig_factory(source)
        tracker = self.tracker_factory()
        with self._lock:
            self._reset(source, rig.describe)
            self.tracker = tracker
            self.started_at = self.clock()
            self.order = [stop.name for stop in rig.stops]
            self.plan = [{"name": stop.name, "frequency_hz": stop.frequency_hz} for stop in rig.stops]
            self.device = rig.device
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(rig,), name="argus-live", daemon=True)
            self._thread.start()
        return self.snapshot()

    def stop(self, wait=True):
        self._stop.set()
        thread = self._thread
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10)
        return self.snapshot()

    def _run(self, rig):
        try:
            while not self._stop.is_set():
                for stop in rig.stops:
                    if self._stop.is_set():
                        return
                    with self._lock:
                        self.current = stop.name
                    self._record(stop, rig.step(stop))
                with self._lock:
                    self.passes += 1
        except Exception as exc:  # the radio unplugged, a broken recording: say so, stop cleanly
            with self._lock:
                self.error = str(exc) or exc.__class__.__name__
            self._stop.set()
        finally:
            self._notify()  # the chat context says "stopped" from now on

    def _record(self, stop, result):
        bursts = result.get("bursts") or []
        with self._lock:
            self.tracker.observe(stop.name, stop.frequency_hz, result.get("band", ""), bursts)
            best = {}
            for burst in bursts:
                name = burst.get("class") or "unknown"
                if name not in NOT_HEARD:
                    best[name] = max(best.get(name, 0.0), float(burst.get("confidence") or 0))
            self.seen[stop.name].append(best)
            levels = result.get("spectrum_db") or []
            if levels:
                self.history[stop.name].append([round(float(level)) for level in levels])
            self.stops[stop.name] = {
                "name": stop.name,
                "frequency_hz": stop.frequency_hz,
                "band": result.get("band", ""),
                "spectrum_db": list(result.get("spectrum_db") or []),
                "span_hz": result.get("span_hz", 20e6),
                "peak_db": result.get("peak_db", 0.0),
                "hidden": result.get("hidden", 0),
                "wifi": result.get("wifi"),
                "updated_at": self.clock(),
                "signals": sorted((_signal(b) for b in bursts), key=lambda s: -s["snr_db"]),
            }
        self._notify()

    def _seen(self, name):
        """Classes heard at a stop over the remembered passes, most passes first."""
        passes = self.seen.get(name) or ()
        counts, confidences = defaultdict(int), defaultdict(list)
        for best in passes:
            for label, confidence in best.items():
                counts[label] += 1
                confidences[label].append(confidence)
        rows = [
            {
                "name": label,
                "passes": count,
                "of": len(passes),
                "confidence": round(sum(confidences[label]) / count, 2),
                "steady": count > STEADY_SHARE * len(passes),
            }
            for label, count in counts.items()
        ]
        return sorted(rows, key=lambda row: (-row["passes"], -row["confidence"]))

    def snapshot(self):
        with self._lock:
            stops = []
            for name in self.order:
                view = self.stops.get(name)
                if view is not None:
                    stops.append({**view, "seen": self._seen(name)})
            return {
                "listening": self.listening and not self._stop.is_set(),
                "source": self.source,
                "describe": self.describe,
                "passes": self.passes,
                "started_at": self.started_at,
                "error": self.error,
                "stops": stops,
                "pending": [name for name in self.order if name not in self.stops],
                "plan": list(self.plan),
                "current": self.current if self.listening and not self._stop.is_set() else None,
                "device": self.device,
                "alerts": self.tracker.alerts() if self.tracker else [],
            }

    def waterfall(self):
        """Recent spectra per stop, newest first, whole dB: the waterfall a page opened mid-session starts from."""
        with self._lock:
            return {name: list(reversed(rows)) for name, rows in self.history.items()}

    def _notify(self):
        if self.on_update is not None:
            self.on_update(self.snapshot())
