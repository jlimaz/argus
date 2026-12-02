import numpy as np
import pytest

from pipeline.signal_features import FEATURE_NAMES, capture_features, channelize, strongest

FS = 20e6
FC = 2.9e9
N = 80_000  # 4 ms


def rng(seed=0):
    return np.random.default_rng(seed)


def noise(samples=N, level=0.01, seed=1):
    r = rng(seed)
    return level * (r.standard_normal(samples) + 1j * r.standard_normal(samples)) / np.sqrt(2)


def pulse_shaped(symbols, sps=10):
    """Symbols at FS/sps, shaped by a Hann-windowed sinc (a raised-cosine-like pulse)."""
    up = np.zeros(len(symbols) * sps, complex)
    up[::sps] = symbols
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    taps = np.sinc(t) * np.hanning(len(t))
    return np.convolve(up, taps, mode="same")[:N]


def constellation(kind, count, seed=2):
    r = rng(seed)
    if kind.endswith("PSK"):
        order = {"BPSK": 2, "QPSK": 4, "8PSK": 8}[kind]
        return np.exp(2j * np.pi * r.integers(0, order, count) / order)
    side = {"16QAM": 4, "64QAM": 8}[kind]
    levels = 2 * np.arange(side) - (side - 1)
    return r.choice(levels, count) + 1j * r.choice(levels, count)


def signal(kind, offset_hz=3e6, amplitude=0.1, seed=2):
    shaped = pulse_shaped(constellation(kind, N // 10 + 1, seed))
    shaped = amplitude * shaped / np.sqrt(np.mean(np.abs(shaped) ** 2))
    return (shaped * np.exp(2j * np.pi * offset_hz / FS * np.arange(N)) + noise()).astype(np.complex64)


def features_of(iq):
    found = strongest(capture_features(iq, FS, FC))
    assert found is not None, "nothing detected"
    return found[1]


def test_feature_names_hold_no_level_frequency_or_snr():
    for name in FEATURE_NAMES:
        for banned in ("power", "dbm", "snr", "noise", "center", "offset", "frequency_hz"):
            assert banned not in name


def test_squaring_lines_tell_the_psk_orders_apart():
    bpsk, qpsk, psk8 = (features_of(signal(k)) for k in ("BPSK", "QPSK", "8PSK"))
    assert bpsk["line_2"] > 10 * qpsk["line_2"]
    assert qpsk["line_4"] > 5 * psk8["line_4"]
    qam = features_of(signal("16QAM"))
    # 8PSK has an x^8 line but no x^4 line; QAM has both.
    assert psk8["line_8"] / psk8["line_4"] > 2 * qam["line_8"] / qam["line_4"]


def test_c42_separates_psk_from_qam():
    psk = features_of(signal("QPSK"))["c42"]
    qam = features_of(signal("64QAM"))["c42"]
    assert psk < qam - 0.15


def test_tone_has_a_flat_envelope_and_a_strong_line():
    tone = (0.1 * np.exp(2j * np.pi * 2e6 / FS * np.arange(N)) + noise()).astype(np.complex64)
    features = features_of(tone)
    assert features["env_cv"] < 0.2
    assert features["line_1"] > 0.5
    assert features["bandwidth_frac"] < 0.01  # a few bins: the detector smooths the spectrum


@pytest.mark.parametrize("change", ["gain_up", "gain_down", "other_offset", "dc_offset"])
def test_features_do_not_depend_on_level_offset_or_dc(change):
    base = features_of(signal("QPSK", offset_hz=3e6))
    if change == "gain_up":
        iq = 100 * signal("QPSK", offset_hz=3e6)
    elif change == "gain_down":
        iq = 0.01 * signal("QPSK", offset_hz=3e6)
    elif change == "other_offset":
        iq = signal("QPSK", offset_hz=-3e6)
    else:
        iq = signal("QPSK", offset_hz=3e6) + np.complex64(0.05 + 0.03j)
    other = features_of(iq)
    for name in ("bandwidth_frac", "env_cv", "env_kurtosis", "if_std_bw", "line_4", "c42", "spectral_flatness", "duty_cycle"):
        assert other[name] == pytest.approx(base[name], rel=0.1, abs=0.01), name


def test_weak_narrow_signal_is_found_in_the_spectrum():
    # A tone 10 dB below the noise of the whole span, but far above it in its own bin.
    iq = (0.0033 * np.exp(2j * np.pi * 3e6 / FS * np.arange(N)) + noise()).astype(np.complex64)
    results = capture_features(iq, FS, FC)
    assert any(abs(b["center_frequency_hz"] - (FC + 3e6)) < 50e3 for b, _ in results)


def test_dc_spike_is_not_a_signal():
    iq = (noise() + 0.05).astype(np.complex64)
    assert capture_features(iq, FS, FC) == []


def test_noise_gives_a_whole_window_sample_only_on_request():
    iq = noise().astype(np.complex64)
    assert capture_features(iq, FS, FC) == []
    results = capture_features(iq, FS, FC, whole_if_empty=True)
    assert len(results) == 1 and set(results[0][1]) == set(FEATURE_NAMES)


def test_bursts_report_their_duty_cycle():
    iq = noise()
    on = np.zeros(N, bool)
    for start in range(0, N, 20_000):
        on[start : start + 6_000] = True
    iq = (iq + on * 0.1 * np.exp(2j * np.pi * 2e6 / FS * np.arange(N))).astype(np.complex64)
    features = features_of(iq)
    assert features["duty_cycle"] == pytest.approx(0.3, abs=0.08)
    assert features["truncated"] == 0.0 or features["pulses_per_ms"] > 0


def test_channelize_moves_the_signal_to_zero_and_removes_the_rest():
    t = np.arange(4096) / FS
    iq = np.exp(2j * np.pi * 3e6 * t) + np.exp(2j * np.pi * -5e6 * t)
    out = channelize(iq.astype(np.complex64), FS, 3e6, 200e3)
    spectrum = np.abs(np.fft.fft(out))
    assert np.argmax(spectrum) == 0
    assert np.mean(np.abs(out) ** 2) == pytest.approx(1.0, rel=0.05)
