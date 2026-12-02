"""Record from a HackRF One plugged into this computer. Receive only: nothing here transmits.

Each recording runs `hackrf_transfer` once and reads its samples from stdout
(interleaved signed 8-bit I and Q, the `ci8` format), so no temporary file is
written. Install the tools with `sudo apt install hackrf`; `hackrf_info` must
list the board.

20 MS/s is the default on purpose: the classifier cuts its windows at 20 MS/s,
so a recording at that rate goes in without resampling.

Saved recordings are SigMF (`.sigmf-data` + `.sigmf-meta`, ci8), which the
Burst Router accepts as an upload and `load_sigmf` reads back for replay.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from ui import service

SAMPLE_RATE_HZ = 20e6
SECONDS = 0.1
# The first few milliseconds after tuning hold the PLL and gain settling, not the air.
SETTLE_SECONDS = 0.005
LNA_DB, VGA_DB = 24, 20
AMP_GAIN_DB = 11.0  # the RF amplifier, when on
LNA_STEPS = range(0, 41, 8)  # 0, 8, ..., 40 dB
VGA_STEPS = range(0, 63, 2)  # 0, 2, ..., 62 dB
MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ = 1e6, 6e9
TIMEOUT_S = 15.0

INSTALL_HINT = "Install the HackRF tools with: sudo apt install hackrf"

# (command, timeout) -> (return code, stdout bytes, stderr text). Swapped for a fake in tests.
Runner = Callable[[list[str], float], tuple[int, bytes, str]]


class HackRFError(RuntimeError):
    """The radio could not be used, worded for the person at the keyboard."""


def run(command: list[str], timeout: float) -> tuple[int, bytes, str]:
    """Run a HackRF tool. Ctrl+C or a timeout kills it (subprocess.run does that)."""
    if shutil.which(command[0]) is None:
        raise HackRFError(f"{command[0]} is not installed. {INSTALL_HINT}")
    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise HackRFError(f"{command[0]} did not finish within {timeout:.0f} s. Unplug the HackRF, "
                          "plug it back in and try again.") from exc
    return done.returncode, done.stdout, done.stderr.decode(errors="replace")


def _explain(stderr: str) -> str:
    """A plain-language reason for a failed HackRF command."""
    text = stderr.lower()
    if "not_found" in text or "no hackrf boards found" in text:
        return "No HackRF found. Check the USB cable (some carry power only) and try another port."
    if "busy" in text:
        return "The HackRF is in use by another program (another hackrf_transfer, GQRX, SDR++...). Close it first."
    if "access" in text or "permission" in text or "libusb_error_access" in text:
        return ("No permission to open the HackRF. The `hackrf` package installs udev rules; unplug and "
                "replug the board, or add yourself to the plugdev group and log in again.")
    last = stderr.strip().splitlines()[-1] if stderr.strip() else "no error message"
    return f"The HackRF failed: {last}"


@dataclass
class Board:
    serial: str
    firmware: str


def check(runner: Runner = run) -> Board:
    """The connected board, or HackRFError saying why there is none."""
    code, out, err = runner(["hackrf_info"], TIMEOUT_S)
    text = out.decode(errors="replace") + "\n" + err
    if code != 0 or "Found HackRF" not in text:
        raise HackRFError(_explain(text))
    serial = re.search(r"Serial number:\s*(\S+)", text)
    firmware = re.search(r"Firmware Version:\s*(.+)", text)
    return Board(serial.group(1) if serial else "unknown", firmware.group(1).strip() if firmware else "unknown")


def check_settings(frequency_hz: float, lna_db: int, vga_db: int, seconds: float) -> None:
    if not MIN_FREQUENCY_HZ <= frequency_hz <= MAX_FREQUENCY_HZ:
        raise HackRFError(f"{frequency_hz / 1e6:.3f} MHz is outside the HackRF's 1 MHz to 6 GHz.")
    if lna_db not in LNA_STEPS:
        raise HackRFError(f"LNA gain {lna_db} dB: use 0 to 40 in steps of 8.")
    if vga_db not in VGA_STEPS:
        raise HackRFError(f"VGA gain {vga_db} dB: use 0 to 62 in steps of 2.")
    if not 0.001 <= seconds <= 2.0:
        raise HackRFError(f"{seconds} s per recording: use 0.001 to 2 s.")


def command(frequency_hz: float, samples: int, sample_rate_hz: float, lna_db: int, vga_db: int,
            amp: bool) -> list[str]:
    """The hackrf_transfer call for one recording. Always `-r` (receive); never `-t`."""
    return ["hackrf_transfer", "-r", "-", "-f", str(int(round(frequency_hz))), "-s", str(int(sample_rate_hz)),
            "-n", str(samples), "-l", str(lna_db), "-g", str(vga_db), "-a", "1" if amp else "0"]


def clean(iq: np.ndarray) -> np.ndarray:
    """Remove the HackRF's DC offset, which would otherwise show as an always-on signal at the tuned frequency."""
    return (iq - iq.mean()).astype(np.complex64)


def capture(frequency_hz: float, *, sample_rate_hz: float = SAMPLE_RATE_HZ, seconds: float = SECONDS,
            lna_db: int = LNA_DB, vga_db: int = VGA_DB, amp: bool = False, runner: Runner = run) -> service.Recording:
    """Record `seconds` of air at `frequency_hz` and return it ready for `service.classify`."""
    check_settings(frequency_hz, lna_db, vga_db, seconds)
    settle = int(SETTLE_SECONDS * sample_rate_hz)
    wanted = int(round(seconds * sample_rate_hz))
    code, out, err = runner(command(frequency_hz, settle + wanted, sample_rate_hz, lna_db, vga_db, amp),
                            TIMEOUT_S + seconds)
    if code != 0:
        raise HackRFError(_explain(err))
    iq, _ = service.to_complex(out, "ci8", max_samples=settle + wanted)
    iq = iq[settle:]
    if len(iq) < service.WINDOW_SAMPLES:
        raise HackRFError(f"The HackRF returned only {len(iq)} samples. Unplug it, plug it back in and try again.")
    name = f"hackrf {frequency_hz / 1e6:.3f} MHz"
    rec = service.Recording(clean(iq), float(sample_rate_hz), float(frequency_hz), name, "ci8", False)
    rec.gain_db = receive_gain_db(lna_db, vga_db, amp)  # so signal levels do not depend on the gains
    return rec


def receive_gain_db(lna_db: float, vga_db: float, amp: bool) -> float:
    """Total receive gain, removed from signal levels (`pipeline.signal_level`)."""
    return float(lna_db) + float(vga_db) + (AMP_GAIN_DB if amp else 0.0)


def to_ci8(iq: np.ndarray) -> bytes:
    """Complex samples (about -1..1) back to interleaved int8, the format the HackRF records."""
    values = np.empty(2 * len(iq), np.float32)
    values[0::2], values[1::2] = iq.real, iq.imag
    return np.clip(np.round(values * 128), -128, 127).astype(np.int8).tobytes()


def save_sigmf(rec: service.Recording, folder: Path, *, lna_db: int | None = None, vga_db: int | None = None,
               amp: bool | None = None, when: datetime | None = None, seconds: float | None = None,
               label: str | None = None, session: str | None = None) -> Path:
    """Write one recording as SigMF (ci8) and return the .sigmf-meta path.

    `seconds` keeps only the start of the recording (for long unattended runs);
    `label` (what was on the air, if known) and `session` go into the meta file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    when = when or datetime.now(timezone.utc)
    base = folder / f"hackrf-{rec.center_frequency_hz / 1e6:.3f}MHz-{when:%Y%m%dT%H%M%S%f}"
    data, meta = base.with_name(base.name + ".sigmf-data"), base.with_name(base.name + ".sigmf-meta")
    iq = rec.iq if seconds is None else rec.iq[: max(service.WINDOW_SAMPLES, int(seconds * rec.sample_rate_hz))]
    data.write_bytes(to_ci8(iq))
    settings = {key: value for key, value in (("lna_db", lna_db), ("vga_db", vga_db), ("amp", amp))
                if value is not None}
    meta.write_text(json.dumps({
        "global": {
            "core:datatype": "ci8",
            "core:sample_rate": rec.sample_rate_hz,
            "core:version": "1.0.0",
            "core:hw": "HackRF One",
            "core:description": "Argus live capture (DC offset removed)",
            **({"argus:settings": settings} if settings else {}),
            **({"argus:label": label} if label else {}),
            **({"argus:session": session} if session else {}),
        },
        "captures": [{"core:sample_start": 0, "core:frequency": rec.center_frequency_hz,
                      "core:datetime": when.isoformat().replace("+00:00", "Z")}],
        "annotations": [],
    }, indent=2))
    return meta


def load_sigmf(path: Path) -> service.Recording:
    """A saved recording (either file of the pair), read the way the Burst Router reads an upload."""
    path = Path(path)
    base = path.name.removesuffix(".sigmf-meta").removesuffix(".sigmf-data")
    meta, data = (path.with_name(base + suffix) for suffix in (".sigmf-meta", ".sigmf-data"))
    rec = service.read_upload({meta.name: meta.read_bytes(), data.name: data.read_bytes()}, None, None)
    rec.iq = clean(rec.iq)
    settings = json.loads(meta.read_text()).get("global", {}).get("argus:settings") or {}
    rec.gain_db = receive_gain_db(settings.get("lna_db", LNA_DB), settings.get("vga_db", VGA_DB), settings.get("amp", False))
    return rec
