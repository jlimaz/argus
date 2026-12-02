"""pipeline.signal_level: levels, Wi-Fi frames in the spectrogram, rough distance."""

import numpy as np
import pytest

from pipeline import signal_level as sl

FS = 20e6


def noise(samples, scale=0.005, seed=0):
    rng = np.random.default_rng(seed)
    return (scale * (rng.standard_normal(samples) + 1j * rng.standard_normal(samples))).astype(np.complex64)


def tone_burst(samples, amplitude, offset_hz=2e6, on=None):
    iq = noise(samples)
    on = on or slice(samples // 4, samples // 2)
    t = np.arange(samples)[on] / FS
    iq[on] += amplitude * np.exp(2j * np.pi * offset_hz * t)
    burst = {"center_frequency_hz": 2440e6 + offset_hz, "bandwidth_hz": 50e3, "spans": [(on.start, on.stop)]}
    return iq, burst


def test_doubling_the_amplitude_adds_6_db():
    iq1, burst = tone_burst(40000, 0.1)
    iq2, _ = tone_burst(40000, 0.2)
    level1, _ = sl.burst_level_db(iq1, FS, 2440e6, burst)
    level2, _ = sl.burst_level_db(iq2, FS, 2440e6, burst)
    assert level2 - level1 == pytest.approx(6.0, abs=0.2)
    assert level1 == pytest.approx(10 * np.log10(0.1**2), abs=0.3)  # in dB of full scale


def test_receive_gain_is_removed_and_clipping_is_flagged():
    iq, burst = tone_burst(40000, 0.1)
    raw, saturated = sl.burst_level_db(iq, FS, 2440e6, burst)
    assert not saturated
    assert sl.burst_level_db(iq, FS, 2440e6, burst, sl.gain_db(24, 20, True))[0] == pytest.approx(raw - 55.0)
    loud, _ = tone_burst(40000, 0.999)
    assert sl.burst_level_db(loud, FS, 2440e6, burst)[1]


def wifi_and_bluetooth(samples, seed=1):
    """Noise, two 18 MHz frames (Wi-Fi-like) and three 1 MHz bursts (Bluetooth-like)."""
    rng = np.random.default_rng(seed)
    iq = noise(samples, seed=seed).astype(np.complex128)
    wide = np.fft.fft(rng.standard_normal(samples) + 1j * rng.standard_normal(samples))
    frequencies = np.fft.fftfreq(samples, 1 / FS)
    wide[np.abs(frequencies) > 9e6] = 0
    wide = np.fft.ifft(wide)
    for start_s, length_s in ((0.002, 200e-6), (0.010, 1e-3)):
        a = int(start_s * FS)
        iq[a : a + int(length_s * FS)] += 0.1 * wide[a : a + int(length_s * FS)] / np.std(wide)
    t = np.arange(samples) / FS
    for start_s, offset in ((0.004, -5e6), (0.006, 3e6), (0.015, 6e6)):
        a, b = int(start_s * FS), int((start_s + 400e-6) * FS)
        iq[a:b] += 0.2 * np.exp(2j * np.pi * offset * t[a:b])
    return iq.astype(np.complex64)


def test_wifi_frames_finds_wide_frames_and_ignores_bluetooth():
    frames = sl.wifi_frames(wifi_and_bluetooth(int(0.02 * FS)), FS)
    assert len(frames) == 2
    assert frames[0]["start_s"] == pytest.approx(0.002, abs=20e-6)
    assert frames[0]["duration_s"] == pytest.approx(200e-6, abs=30e-6)
    assert frames[1]["duration_s"] == pytest.approx(1e-3, abs=30e-6)
    assert all(not f["saturated"] for f in frames)


def test_no_wifi_frames_in_noise():
    assert sl.wifi_frames(noise(int(0.01 * FS)), FS) == []


@pytest.mark.parametrize("level, metres, label", [
    (-40.0, 1.0, "1-3 m"),  # exactly the reference: 1 m, which falls in "1-3 m"
    (-35.0, 10 ** (-5 / 25), "< 1 m"),
    (-52.5, 10 ** (12.5 / 25), "3-10 m"),
    (-70.0, 10 ** (30 / 25), "> 10 m"),
])
def test_distance(level, metres, label):
    assert sl.distance_m(level, -40.0) == pytest.approx(metres)
    assert sl.distance_label(sl.distance_m(level, -40.0)) == label


def test_references_round_trip_and_describe(tmp_path):
    path = tmp_path / "proximity.json"
    assert sl.load_references(path) == {}
    assert sl.describe(-50.0, {}, "bluetooth") == ""
    sl.save_reference(path, "bluetooth", -40.04, samples=5)
    sl.save_reference(path, "wifi", -30.0, samples=5)
    references = sl.load_references(path)
    assert references["bluetooth"]["db_at_1m"] == -40.0 and references["wifi"]["samples"] == 5
    assert sl.describe(-52.5, references, "bluetooth") == "~3-10 m"
