import numpy as np
import pytest

from finetune import augment
from finetune.sources.radiohound import in_band_snr_db

FS = 20e6
N = 65_536


def noise(seed, power=1e-4):
    r = np.random.default_rng(seed)
    return (np.sqrt(power / 2) * (r.standard_normal(N) + 1j * r.standard_normal(N))).astype(np.complex64)


def tone(offset_hz, amplitude):
    return (amplitude * np.exp(2j * np.pi * offset_hz / FS * np.arange(N))).astype(np.complex64)


BAND = (2.9e6, 3.1e6)


def test_add_noise_hits_a_target_in_band_snr():
    off = noise(1)
    on = noise(2) + tone(3e6, 0.01)
    snr = in_band_snr_db(on, off, BAND)
    rng = np.random.default_rng(0)
    # Draw the target the same way the function does, to check it is hit.
    target = np.random.default_rng(0).uniform(0, snr)
    out, band = augment.add_noise(on, BAND, rng, snr, float(np.mean(np.abs(off) ** 2)))
    assert band == BAND
    assert in_band_snr_db(out, noise(3) * np.sqrt(10 ** ((snr - target) / 10)), BAND) == pytest.approx(target, abs=1.0)


def test_frequency_shift_moves_the_band_with_the_signal():
    rng = np.random.default_rng(4)
    out, band = augment.frequency_shift(tone(3e6, 1), (3e6, 3e6), rng)
    peak = np.fft.fftfreq(N, 1 / FS)[np.argmax(np.abs(np.fft.fft(out)))]
    assert abs(peak - band[0]) < 2 * FS / N
    assert abs(band[0] - 3e6) <= 50e3


def test_rate_jitter_scales_frequencies_and_keeps_power():
    rng = np.random.default_rng(5)
    iq = tone(3e6, 0.1) + noise(6)
    out, band = augment.rate_jitter(iq, (3e6, 3e6), rng)
    peak = np.fft.fftfreq(len(out), 1 / FS)[np.argmax(np.abs(np.fft.fft(out)))]
    assert abs(peak - band[0]) < 3 * FS / len(out)
    assert 0.7 * 3e6 - 1e4 <= band[0] <= 1.4 * 3e6 + 1e4
    assert np.mean(np.abs(out) ** 2) == pytest.approx(np.mean(np.abs(iq) ** 2), rel=0.01)


def test_requantize_gives_8_bit_values_in_range():
    out, _ = augment.requantize(tone(1e6, 0.5) + noise(7), None, np.random.default_rng(8))
    pairs = out.view(np.float32) * 127
    assert np.allclose(pairs, np.round(pairs), atol=1e-3)
    assert pairs.min() >= -128 and pairs.max() <= 127


@pytest.mark.parametrize("name", augment.ALL)
def test_every_augmentation_keeps_dtype_and_is_seeded(name):
    iq = tone(3e6, 0.05) + noise(9)
    kwargs = dict(snr_db=20.0, noise_power=1e-4, ambient=noise(10))
    a, band_a = augment.augment(iq, BAND, np.random.default_rng(11), {name}, **kwargs)
    b, band_b = augment.augment(iq, BAND, np.random.default_rng(11), {name}, **kwargs)
    assert a.dtype == np.complex64
    assert np.array_equal(a, b) and band_a == band_b
    if name != "rate":
        assert len(a) == len(iq)
