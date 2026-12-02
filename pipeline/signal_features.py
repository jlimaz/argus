"""Features of one detected signal, for the signal classifier.

`capture_features` runs the same steps in training and live:

1. Remove the capture's mean (the HackRF's DC spike, a constant LO leak).
2. `detect_bursts` finds each signal's time spans, centre and bandwidth.
3. Each signal is channelised: shifted to 0 Hz and brick-wall filtered to its band,
   so other signals in the span and most of the noise are gone.
4. `measure` describes it with ratios and durations only.

No feature depends on the absolute level, the noise floor, the SNR, the centre
frequency or the signal's offset in the span: scaling the capture or moving the signal
leaves every feature unchanged. The centre and offset are used only to channelise.
"""

import numpy as np

from pipeline.features import FFT_SIZE, FLOOR_MARGIN, _contained, _psd, _smooth_bins, detect_bursts

# Half-width of the channel filter: this many times the measured bandwidth, at least MIN_HALF_WIDTH_HZ.
CHANNEL_WIDTH = 0.75
MIN_HALF_WIDTH_HZ = 50e3
# Longest stretch analysed per signal (FFT cost), and the shortest worth measuring.
MAX_SAMPLES = 1 << 17
MIN_SAMPLES = 256
# Instantaneous frequency is read only where the amplitude is at least this share of its median.
IF_AMPLITUDE_SHARE = 0.5
# Spectral detection of continuous signals the wideband envelope misses: bins this many
# times above the noise level (this percentile of the averaged spectrum), away from DC.
SPECTRAL_NOISE_PERCENTILE = 25
SPECTRAL_MARGIN = 6.0
DC_GUARD_BINS = 2
SPECTRAL_SMOOTH_SPREAD = 4  # bins added to a band's width by _smooth_bins (5-bin kernel)

FEATURE_NAMES = (
    # spectrum
    "bandwidth_frac",  # 95% bandwidth / sample rate
    "bw50_over_bw95",
    "spectral_flatness",
    "spectral_peak_db",  # peak over mean of the in-band spectrum
    "edge_share",  # power in the outer fifth of the band
    # time
    "duty_cycle",
    "pulses_per_ms",
    "log_pulse_s",  # log10 median pulse length
    "log_pulse_interval_s",
    "hopping",
    "truncated",
    # envelope
    "env_cv",
    "env_kurtosis",
    "papr_db",
    # instantaneous frequency
    "if_std_bw",  # std / bandwidth
    "if_kurtosis",
    "if_jump_bw",  # mean |step| / bandwidth
    # higher order
    "line_1",  # share of y^n power in its strongest spectral line
    "line_2",
    "line_4",
    "line_8",
    "env_line",  # strongest line of |y|^2 (symbol rate), same measure
    "env_line_freq_bw",  # its frequency / bandwidth
    "c20",
    "c40",
    "c42",
    "c63",
)


def capture_features(iq: np.ndarray, sample_rate_hz: float, center_frequency_hz: float, whole_if_empty: bool = False) -> list[tuple[dict, dict]]:
    """(burst, features) for every signal in a capture, earliest first.

    With `whole_if_empty`, a capture where nothing is detected gives one pseudo-burst
    covering the whole capture (used to make `noise` training samples)."""
    iq = np.asarray(iq, dtype=np.complex64)
    iq = iq - iq.mean()
    bursts = [b for b in detect_bursts(iq, sample_rate_hz, center_frequency_hz) if not at_dc(b, sample_rate_hz, center_frequency_hz)]
    bursts += spectral_signals(iq, sample_rate_hz, center_frequency_hz, bursts)
    if not bursts and whole_if_empty:
        bursts = [whole_burst(len(iq), sample_rate_hz, center_frequency_hz)]
    results = []
    for burst in bursts:
        features = measure(iq, sample_rate_hz, burst, center_frequency_hz)
        if features is not None:
            results.append((burst, features))
    return results


def strongest(results: list[tuple[dict, dict]]) -> tuple[dict, dict] | None:
    """The signal with the most energy above the noise (on-time times mean SNR)."""
    if not results:
        return None
    return max(results, key=lambda r: sum(b - a for a, b in r[0]["spans"]) * 10 ** (r[0]["mean_snr_db"] / 10))


def at_dc(burst: dict, sample_rate_hz: float, center_frequency_hz: float) -> bool:
    """A narrow detection sitting on 0 Hz: the HackRF's DC spike, which wanders slightly."""
    bin_hz = sample_rate_hz / FFT_SIZE
    offset = burst["center_frequency_hz"] - center_frequency_hz
    return abs(offset) <= DC_GUARD_BINS * bin_hz and burst["bandwidth_hz"] <= (2 * DC_GUARD_BINS + 1) * bin_hz


def spectral_signals(iq: np.ndarray, sample_rate_hz: float, center_frequency_hz: float, bursts: list[dict]) -> list[dict]:
    """Continuous signals that stand out in the spectrum but not in the wideband envelope.

    `detect_bursts` looks at the power of the whole span, so a narrow signal 20 dB above
    the noise in its own band but below the noise of the whole span goes unseen. Here
    the averaged spectrum is compared with its own noise level (a low percentile of the
    bins); every band SPECTRAL_MARGIN above it that no burst already covers becomes a
    pseudo-burst lasting the whole capture."""
    psd = _psd([iq])
    noise = np.percentile(psd, SPECTRAL_NOISE_PERCENTILE)
    if noise <= 0:
        return []
    smooth = _smooth_bins(psd)
    bin_hz = sample_rate_hz / FFT_SIZE
    frequencies = (np.arange(FFT_SIZE) - FFT_SIZE / 2) * bin_hz
    covered = np.zeros(FFT_SIZE, dtype=bool)
    for burst in bursts:
        offset = burst["center_frequency_hz"] - center_frequency_hz
        covered |= np.abs(frequencies - offset) <= burst["bandwidth_hz"] / 2 + 2 * bin_hz
    found = []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (smooth > SPECTRAL_MARGIN * noise).astype(np.int8), [0]])))
    for low, high in zip(edges[0::2], edges[1::2]):
        if covered[low:high].any():
            continue
        weights = np.clip(psd[low:high] - noise, 0, None)
        if weights.sum() <= 0:
            continue
        offset = float(np.average(frequencies[low:high], weights=weights))
        burst = whole_burst(len(iq), sample_rate_hz, center_frequency_hz + offset)
        # Smoothing spreads a band by SPECTRAL_SMOOTH_SPREAD bins; take it back off.
        burst["bandwidth_hz"] = max(1, high - low - SPECTRAL_SMOOTH_SPREAD + 1) * bin_hz
        if at_dc(burst, sample_rate_hz, center_frequency_hz):
            continue
        snr = 10 * np.log10(psd[low:high].mean() / noise)
        burst.update(snr_db=float(snr), mean_snr_db=float(snr), spectral=True, whole=False)
        found.append(burst)
    return found


def whole_burst(samples: int, sample_rate_hz: float, center_frequency_hz: float) -> dict:
    return {
        "center_frequency_hz": center_frequency_hz,
        "bandwidth_hz": sample_rate_hz,
        "duty_cycle": 1.0,
        "burst_duration_s": None,
        "hopping": False,
        "pulse_interval_s": None,
        "truncated": True,
        "pulses": 1,
        "spans": [(0, samples)],
        "mean_snr_db": 0.0,
        "snr_db": 0.0,
        "start_s": 0.0,
        "end_s": samples / sample_rate_hz,
        "whole": True,  # nothing was detected: the whole capture stands in
    }


def channelize(iq: np.ndarray, sample_rate_hz: float, offset_hz: float, half_width_hz: float) -> np.ndarray:
    """Shift offset_hz to 0 Hz and keep only |f| <= half_width_hz (FFT brick wall)."""
    n = len(iq)
    shifted = iq * np.exp(-2j * np.pi * offset_hz / sample_rate_hz * np.arange(n))
    spectrum = np.fft.fft(shifted)
    frequencies = np.fft.fftfreq(n, 1 / sample_rate_hz)
    spectrum[np.abs(frequencies) > half_width_hz] = 0
    return np.fft.ifft(spectrum).astype(np.complex64)


def measure(iq: np.ndarray, sample_rate_hz: float, burst: dict, center_frequency_hz: float) -> dict | None:
    """Features of one burst of a mean-removed capture; None when it is too short to measure."""
    spans = burst["spans"]
    start, end = spans[0][0], min(spans[-1][1], spans[0][0] + MAX_SAMPLES)
    spans = [(a, min(b, end)) for a, b in spans if a < end]
    if sum(b - a for a, b in spans) < MIN_SAMPLES:
        return None
    bandwidth = max(float(burst["bandwidth_hz"]), sample_rate_hz / FFT_SIZE)
    offset = float(burst["center_frequency_hz"]) - center_frequency_hz
    half_width = max(CHANNEL_WIDTH * bandwidth, MIN_HALF_WIDTH_HZ)
    channel = channelize(iq[start:end], sample_rate_hz, offset, half_width)
    on = np.concatenate([channel[a - start : b - start] for a, b in spans])

    features = {}
    features.update(_spectral(iq, spans, sample_rate_hz, bandwidth))
    features.update(_timing(burst, spans, sample_rate_hz))
    features.update(_envelope(on))
    features.update(_instantaneous_frequency(channel, spans, start, sample_rate_hz, bandwidth))
    features.update(_higher_order(on, sample_rate_hz, bandwidth))
    return {name: float(features[name]) for name in FEATURE_NAMES}


def _spectral(iq, spans, sample_rate_hz, bandwidth):
    psd = _psd([iq[a:b] for a, b in spans])
    # Noise level from the quietest half of the bins: robust whether the signal is narrow or wide.
    noise = np.percentile(psd, 25)
    signal = _smooth_bins(np.clip(psd - FLOOR_MARGIN * noise, 0, None))
    if signal.sum() <= 0:
        signal = psd.copy()
    low95, high95 = _contained(signal, 0.95)
    low50, high50 = _contained(signal, 0.50)
    band = psd[low95 : high95 + 1]
    width = high95 - low95 + 1
    fifth = max(1, width // 5)
    inner = signal[low95 : high95 + 1]
    total = max(inner.sum(), 1e-30)
    return {
        "bandwidth_frac": bandwidth / sample_rate_hz,
        "bw50_over_bw95": (high50 - low50 + 1) / width,
        "spectral_flatness": float(np.exp(np.mean(np.log(band + 1e-30))) / max(band.mean(), 1e-30)),
        "spectral_peak_db": float(10 * np.log10(band.max() / max(band.mean(), 1e-30))),
        "edge_share": float((inner[:fifth].sum() + inner[-fifth:].sum()) / total) if width >= 5 else 1.0,
    }


def _timing(burst, spans, sample_rate_hz):
    lengths = np.array([b - a for a, b in burst["spans"]], dtype=np.float64) / sample_rate_hz
    span_s = (burst["spans"][-1][1] - burst["spans"][0][0]) / sample_rate_hz
    interval = burst.get("pulse_interval_s")
    return {
        "duty_cycle": burst["duty_cycle"],
        "pulses_per_ms": len(lengths) / max(span_s * 1e3, 1e-3),
        "log_pulse_s": float(np.log10(np.median(lengths))),
        "log_pulse_interval_s": float(np.log10(interval)) if interval else np.nan,
        "hopping": float(bool(burst.get("hopping"))),
        "truncated": float(bool(burst.get("truncated"))),
    }


def _envelope(on):
    amplitude = np.abs(on).astype(np.float64)
    mean = max(amplitude.mean(), 1e-30)
    centred = amplitude - mean
    variance = max(np.mean(centred**2), 1e-30)
    power = amplitude**2
    return {
        "env_cv": float(np.sqrt(variance) / mean),
        "env_kurtosis": float(np.mean(centred**4) / variance**2),
        "papr_db": float(10 * np.log10(np.percentile(power, 99.9) / max(power.mean(), 1e-30))),
    }


def _instantaneous_frequency(channel, spans, start, sample_rate_hz, bandwidth):
    steps = []
    for a, b in spans:
        piece = channel[a - start : b - start]
        if len(piece) < 3:
            continue
        amplitude = np.abs(piece)
        keep = (amplitude[1:] > IF_AMPLITUDE_SHARE * np.median(amplitude)) & (amplitude[:-1] > IF_AMPLITUDE_SHARE * np.median(amplitude))
        frequency = np.angle(piece[1:] * np.conj(piece[:-1])) * sample_rate_hz / (2 * np.pi)
        steps.append(frequency[keep])
    frequency = np.concatenate(steps) if steps else np.zeros(1)
    if len(frequency) < 3:
        return {"if_std_bw": 0.0, "if_kurtosis": 0.0, "if_jump_bw": 0.0}
    centred = frequency - frequency.mean()
    variance = max(np.mean(centred**2), 1e-30)
    return {
        "if_std_bw": float(np.sqrt(variance) / bandwidth),
        "if_kurtosis": float(np.mean(centred**4) / variance**2),
        "if_jump_bw": float(np.mean(np.abs(np.diff(frequency))) / bandwidth),
    }


def _line(values, sample_rate_hz, remove_mean=False):
    """(share of the power of `values` in its strongest FFT bin, that bin's frequency).

    1 for a pure tone, about ln(N)/N for noise, whatever the length or level."""
    if remove_mean:
        values = values - values.mean()
    n = len(values)
    spectrum = np.abs(np.fft.fft(values)) ** 2
    if remove_mean:
        spectrum[0] = 0
    peak = int(np.argmax(spectrum))
    share = spectrum[peak] / max(n * np.sum(np.abs(values) ** 2), 1e-30)
    return float(share), float(np.fft.fftfreq(n, 1 / sample_rate_hz)[peak])


def _higher_order(on, sample_rate_hz, bandwidth):
    y = on.astype(np.complex128)
    y = y / np.sqrt(max(np.mean(np.abs(y) ** 2), 1e-30))
    features = {}
    frequency = {}
    for n in (1, 2, 4, 8):
        features[f"line_{n}"], frequency[n] = _line(y**n, sample_rate_hz)
    features["env_line"], env_frequency = _line(np.abs(y) ** 2, sample_rate_hz, remove_mean=True)
    features["env_line_freq_bw"] = abs(env_frequency) / bandwidth
    # Remove the residual carrier before the cumulants: E[y^2] and E[y^4] average to zero
    # under any frequency error. The x^4 line (or x^2 for BPSK, if stronger) gives it.
    n = 4 if features["line_4"] >= features["line_2"] else 2
    t = np.arange(len(y)) / sample_rate_hz
    y = y * np.exp(-2j * np.pi * frequency[n] / n * t)
    m20 = np.mean(y**2)
    m40 = np.mean(y**4)
    m42 = np.mean(np.abs(y) ** 4)
    m63 = np.mean(np.abs(y) ** 6)
    m21 = 1.0
    features["c20"] = abs(m20)
    features["c40"] = abs(m40 - 3 * m20**2)
    features["c42"] = float(np.real(m42 - abs(m20) ** 2 - 2 * m21**2))
    # C63 for a zero-mean signal; the M20 terms are dropped (small after normalising, and phase-dependent).
    features["c63"] = float(np.real(m63 - 9 * m42 * m21 + 12 * m21**3))
    return features
