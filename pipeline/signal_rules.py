"""Reference labels from rules, to check the signal classifier on our own recordings.

In a room or a classroom, some signals can be named reliably from where they sit and
what they look like, because the spectrum is allocated by regulation: FM broadcast
only in 88-108 MHz, cellular downlinks only in licensed bands, Wi-Fi in 20 MHz
channels, Bluetooth LE advertising on three fixed channels. `rule_label` names those,
using the class names of `pipeline.signal_classifier`, and returns None for anything
it cannot name with confidence. It is for validation (and the live screen's "Band
says" column); it never replaces the model.

Rules work on the same (burst, features) pairs that
`pipeline.signal_features.capture_features` gives the model, so every detection has
both a rule label and a model prediction. Precision matters more than coverage: a
rule fires only when the signal is unambiguous. US band plan.
"""

import math

# Below this SNR a detection is noise wobble, not a signal (the live screen hides it too).
NOISE_SNR_DB = 3.0

# FM broadcast: 88-108 MHz, a station is about 150-250 kHz wide and always on.
FM_BAND_HZ = (88e6, 108e6)
FM_WIDTH_HZ = (50e3, 300e3)
# Share of the capture a signal must span to count as "always on".
ALWAYS_ON_SHARE = 0.9

# OFDM (Wi-Fi, LTE) has a flat spectrum: lab OFDM measures flatness 0.99-1.00 and a peak
# under 1 dB above the in-band mean; a real LTE carrier in our room 0.85-0.98 and 2.5-5 dB.
# A wide "detection" that is really several signals merged in time (Bluetooth packets,
# clicks, a Wi-Fi frame) is peaky: flatness 0.01-0.6, peak 7-21 dB. Needs the features.
OFDM_MIN_FLATNESS = 0.8
OFDM_MAX_PEAK_DB = 5.0

# Cellular downlinks (towers only): 700 MHz (bands 12/13/14/17), PCS (2/25), AWS (4/66).
CELLULAR_DOWNLINKS_HZ = ((729e6, 768e6), (1930e6, 1995e6), (2110e6, 2200e6))
# The narrowest LTE carrier is 1.4 MHz. A lightly loaded LTE downlink looks on-off to the
# envelope (duty 0.2-0.5 in our room) but is present across the whole capture.
CELLULAR_MIN_WIDTH_HZ = 1.4e6

# Wi-Fi rule: OFF. On the 2026-12-02 overnight recording (57 detections) the audit pictures
# showed no clear Wi-Fi frame: the "wide, flat" detections were mostly the window's noise
# floor (noise is flat too) with a few BLE packets. Turn it back on only after it labels
# real frames correctly on a busier recording (a classroom).
WIFI_RULE_ENABLED = False

# Wi-Fi: a full 20 MHz channel fills at least 15 MHz of the HackRF's view (its filter
# trims the edges), with a flat (OFDM) spectrum. Centred on a channel, so a neighbouring
# channel seen at the edge of the window is not labelled.
WIFI_MIN_WIDTH_HZ = 15e6
WIFI_CENTRE_TOLERANCE_HZ = 3e6
WIFI_CHANNELS_HZ = (
    tuple(2412e6 + 5e6 * n for n in range(13))  # 2.4 GHz channels 1-13
    + tuple(5180e6 + 20e6 * n for n in range(8))  # 36-64
    + tuple(5500e6 + 20e6 * n for n in range(12))  # 100-144
    + tuple(5745e6 + 20e6 * n for n in range(5))  # 149-165
)

# Bluetooth LE advertising: channels 37, 38 and 39, 1 or 2 MHz wide, packets of
# 80-376 µs. Wi-Fi channels 1/6/11 sit between them, so the centre must be close.
BLE_ADVERTISING_HZ = (2402e6, 2426e6, 2480e6)
BLE_CENTRE_TOLERANCE_HZ = 0.5e6
BLE_MAX_WIDTH_HZ = 2.5e6
BLE_MAX_PULSE_S = 0.5e-3

# 433.92 MHz key fobs and sensors: narrow on-off keying, several short pulses.
ISM_433_HZ = (433.05e6, 434.79e6)
OOK_MAX_WIDTH_HZ = 200e3
OOK_MAX_DUTY = 0.8

# The HackRF's own spurs: narrow CW tones, listed by `ui.live_cli --find-spurs`.
SPUR_MAX_WIDTH_HZ = 200e3
SPUR_TOLERANCE_HZ = 50e3


def matches_spur(burst: dict, spurs) -> bool:
    """True when a narrow burst sits on one of `spurs` ({"frequency_hz", ...} dicts)."""
    return bool(spurs) and burst["bandwidth_hz"] <= SPUR_MAX_WIDTH_HZ and any(
        abs(burst["center_frequency_hz"] - spur["frequency_hz"]) <= SPUR_TOLERANCE_HZ for spur in spurs)


def _span_share(burst: dict, capture_s: float | None) -> float:
    """Share of the capture the burst spans (1 when it runs past both ends)."""
    if burst.get("start_s") is None or burst.get("end_s") is None or not capture_s:
        return 1.0 if burst.get("truncated") else 0.0
    return (burst["end_s"] - burst["start_s"]) / capture_s


def _median_pulse_s(burst: dict, features: dict | None, sample_rate_hz: float) -> float | None:
    if features is not None and "log_pulse_s" in features and math.isfinite(features["log_pulse_s"]):
        return 10 ** features["log_pulse_s"]
    spans = burst.get("spans")
    if spans:
        lengths = sorted(b - a for a, b in spans)
        return lengths[len(lengths) // 2] / sample_rate_hz
    if burst.get("start_s") is not None and burst.get("end_s") is not None and burst.get("pulses", 1) == 1:
        return burst["end_s"] - burst["start_s"]
    return None


def _ofdm_like(features: dict | None) -> bool:
    return features is not None and features.get("spectral_flatness", 0.0) >= OFDM_MIN_FLATNESS \
        and features.get("spectral_peak_db", 99.0) <= OFDM_MAX_PEAK_DB


def rule_label(burst: dict, features: dict | None = None, capture_s: float | None = None, spurs=None,
               sample_rate_hz: float = 20e6) -> tuple[str, str] | None:
    """(class, rule name) when a rule names this detection with confidence, else None.

    `burst` is a detection (`detect_bursts` / `capture_features`), `features` its
    measurements (optional; used for the pulse length), `capture_s` the capture's
    length, `spurs` the radio's own spurs."""
    frequency, width = burst["center_frequency_hz"], burst["bandwidth_hz"]
    duty = burst.get("duty_cycle", 1.0)

    if burst.get("snr_db", 0.0) < NOISE_SNR_DB:
        return "noise", "snr below 3 dB"
    if matches_spur(burst, spurs):
        return "carrier", "radio spur"

    if FM_BAND_HZ[0] <= frequency <= FM_BAND_HZ[1] and FM_WIDTH_HZ[0] <= width <= FM_WIDTH_HZ[1] \
            and _span_share(burst, capture_s) >= ALWAYS_ON_SHARE:
        return "fm_broadcast", "fm band, station width, always on"

    if any(low <= frequency <= high for low, high in CELLULAR_DOWNLINKS_HZ) and width >= CELLULAR_MIN_WIDTH_HZ \
            and _span_share(burst, capture_s) >= ALWAYS_ON_SHARE and _ofdm_like(features):
        return "cellular", "cellular downlink band, flat, whole capture"

    if WIFI_RULE_ENABLED and width >= WIFI_MIN_WIDTH_HZ \
            and any(abs(frequency - c) <= WIFI_CENTRE_TOLERANCE_HZ for c in WIFI_CHANNELS_HZ) and _ofdm_like(features):
        return "wifi", "full wi-fi channel, flat"

    if width <= BLE_MAX_WIDTH_HZ and any(abs(frequency - c) <= BLE_CENTRE_TOLERANCE_HZ for c in BLE_ADVERTISING_HZ):
        pulse = _median_pulse_s(burst, features, sample_rate_hz)
        if pulse is not None and pulse <= BLE_MAX_PULSE_S:
            return "bluetooth", "ble advertising channel"

    if ISM_433_HZ[0] <= frequency <= ISM_433_HZ[1] and width <= OOK_MAX_WIDTH_HZ and duty < OOK_MAX_DUTY \
            and burst.get("pulses", 1) > 1:
        return "keyfob_ook", "433 mhz on-off pulses"

    return None
