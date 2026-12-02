"""How strong a signal is, and roughly how far away its source is.

Received power falls with distance, so a stronger signal is usually a closer source. With
one antenna that gives "how far", never "which direction", and only roughly: walls,
bodies and reflections easily change the level by 5-10 dB, so a factor of 2 in distance
either way is normal. Good enough for "the speaker is about 2 m away" or "warmer, colder".

- `burst_level_db`: in-band power of a detected burst while it is on, in dB relative to
  full scale, minus the receive gain (LNA + VGA, +11 dB for the amp), so a level does not
  move when the gains change. Uncalibrated: only differences between levels mean anything.
- `wifi_frames`: Wi-Fi frames found straight in the spectrogram (most of the central
  14 MHz lit at once, which in these bands only a 20 MHz Wi-Fi frame does), each with its
  level. The burst detector would merge them with the Bluetooth packets around them.
- `distance_m`: log-distance path loss from a 1 m reference level that you measure once
  with your own device (`ui.live_cli --calibrate-proximity`).
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.signal_features import CHANNEL_WIDTH, MAX_SAMPLES, MIN_HALF_WIDTH_HZ, channelize

AMP_GAIN_DB = 11.0
# A sample at or above this (of full scale, per I or Q) means the 8-bit converter clipped.
CLIP_LEVEL = 126 / 128

# Wi-Fi frames: 64-point FFT (3.2 µs, the Wi-Fi subcarrier spacing at 20 MS/s), averaged in
# slices of 3 (about 10 µs). A slice is "Wi-Fi" when at least WIFI_SHARE of the bins in the
# central WIFI_BAND_HZ are WIFI_MARGIN_DB above that bin's noise level. Frames shorter than
# WIFI_MIN_SLICES slices are dropped (the shortest Wi-Fi frame, an ACK, lasts about 30 µs).
WIFI_FFT = 64
WIFI_SLICE = 3
WIFI_BAND_HZ = 14e6
WIFI_SHARE = 0.7
WIFI_MARGIN_DB = 6.0
WIFI_MIN_SLICES = 3
WIFI_NOISE_PERCENTILE = 20
# A Wi-Fi frame is flat across its band; a strong narrow signal is not, even where its
# leakage lights many bins. In a Wi-Fi slice the 90th and 30th percentiles of the central
# bins are within this many dB.
WIFI_MAX_SPREAD_DB = 10.0

# Indoor path-loss exponent: 2 in free space, 2.5-3.5 indoors.
PATH_LOSS_EXPONENT = 2.5
DISTANCE_LABELS = ((1.0, "< 1 m"), (3.0, "1-3 m"), (10.0, "3-10 m"), (math.inf, "> 10 m"))


def gain_db(lna_db: float, vga_db: float, amp: bool) -> float:
    return float(lna_db) + float(vga_db) + (AMP_GAIN_DB if amp else 0.0)


def _db(power: float) -> float:
    return 10 * math.log10(max(power, 1e-20))


def burst_level_db(iq: np.ndarray, sample_rate_hz: float, center_frequency_hz: float, burst: dict,
                   receive_gain_db: float = 0.0) -> tuple[float, bool]:
    """(level in dB, saturated) of one detected burst: in-band power while it is on."""
    spans = burst.get("spans") or [(0, len(iq))]
    start, end = spans[0][0], min(spans[-1][1], spans[0][0] + MAX_SAMPLES)
    spans = [(a, min(b, end)) for a, b in spans if a < end]
    offset = float(burst["center_frequency_hz"]) - center_frequency_hz
    half = max(CHANNEL_WIDTH * float(burst["bandwidth_hz"]), MIN_HALF_WIDTH_HZ)
    channel = channelize(iq[start:end], sample_rate_hz, offset, half)
    on = np.concatenate([channel[a - start : b - start] for a, b in spans]) if spans else channel
    raw = np.concatenate([iq[a:b] for a, b in spans]) if spans else iq[start:end]
    saturated = bool(raw.size and max(np.abs(raw.real).max(), np.abs(raw.imag).max()) >= CLIP_LEVEL)
    power = float(np.mean(np.abs(on) ** 2)) if on.size else 0.0
    return _db(power) - receive_gain_db, saturated


def wifi_frames(iq: np.ndarray, sample_rate_hz: float, receive_gain_db: float = 0.0) -> list[dict]:
    """Wi-Fi frames in a capture: start, duration, level (dB, gain removed), saturated."""
    frames_n = len(iq) // (WIFI_FFT * WIFI_SLICE)
    if frames_n < WIFI_MIN_SLICES:
        return []
    usable = frames_n * WIFI_FFT * WIFI_SLICE
    blocks = iq[:usable].reshape(frames_n * WIFI_SLICE, WIFI_FFT) * np.hanning(WIFI_FFT).astype(np.float32)
    power = np.fft.fftshift(np.abs(np.fft.fft(blocks, axis=1)) ** 2, axes=1)
    power = power.reshape(frames_n, WIFI_SLICE, WIFI_FFT).mean(axis=1)  # slices x bins
    frequencies = (np.arange(WIFI_FFT) - WIFI_FFT / 2) * sample_rate_hz / WIFI_FFT
    central = np.abs(frequencies) <= WIFI_BAND_HZ / 2
    noise = np.percentile(power[:, central], WIFI_NOISE_PERCENTILE, axis=0)
    band = power[:, central]
    covered = (band > noise * 10 ** (WIFI_MARGIN_DB / 10)).mean(axis=1) >= WIFI_SHARE
    high, low = np.percentile(band, 90, axis=1), np.percentile(band, 30, axis=1)
    flat = high <= low * 10 ** (WIFI_MAX_SPREAD_DB / 10)
    lit = covered & flat
    slice_len = WIFI_FFT * WIFI_SLICE
    found, index = [], 0
    while index < frames_n:
        if not lit[index]:
            index += 1
            continue
        end = index
        while end + 1 < frames_n and (lit[end + 1] or (end + 2 < frames_n and lit[end + 2])):
            end += 1
        if end - index + 1 >= WIFI_MIN_SLICES:
            a, b = index * slice_len, (end + 1) * slice_len
            samples = iq[a:b]
            saturated = bool(max(np.abs(samples.real).max(), np.abs(samples.imag).max()) >= CLIP_LEVEL)
            found.append({
                "start_s": a / sample_rate_hz,
                "duration_s": (b - a) / sample_rate_hz,
                "level_db": round(_db(float(np.mean(np.abs(samples) ** 2))) - receive_gain_db, 1),
                "saturated": saturated,
            })
        index = end + 1
    return found


def distance_m(level_db: float, reference_db_at_1m: float, exponent: float = PATH_LOSS_EXPONENT) -> float:
    """Distance at which a source of the reference strength would give this level."""
    return 10 ** ((reference_db_at_1m - level_db) / (10 * exponent))


def distance_label(metres: float) -> str:
    for limit, label in DISTANCE_LABELS:
        if metres < limit:
            return label
    return DISTANCE_LABELS[-1][1]


def load_references(path: Path) -> dict:
    """{"bluetooth": {"db_at_1m": ...}, "wifi": {...}} from a calibration file; {} when there is none."""
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def save_reference(path: Path, kind: str, db_at_1m: float, samples: int) -> dict:
    path = Path(path)
    references = load_references(path)
    references[kind] = {"db_at_1m": round(float(db_at_1m), 1), "samples": samples,
                        "measured": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(references, indent=2))
    return references


def describe(level_db: float, references: dict, kind: str) -> str:
    """"~1-3 m" when calibrated for this kind of signal, else "" (the level alone is shown)."""
    reference = (references.get(kind) or {}).get("db_at_1m")
    if reference is None:
        return ""
    return "~" + distance_label(distance_m(level_db, reference))
