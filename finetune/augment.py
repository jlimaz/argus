"""Augmentations that make generator recordings look more like a real room.

Every recording came from one generator, one HackRF, one signal at a time, on a quiet
lab channel. Each function here takes samples and the signal's band (Hz relative to
the centre, or None for noise) and returns both, moved as the signal moved, so the
training code can still find the labelled signal after a shift or rate change.

All randomness comes from the `rng` argument.
"""

import numpy as np

FULL_SCALE = 127


def frequency_shift(iq, band, rng, max_hz=50e3, sample_rate_hz=20e6):
    """A random carrier error of up to +-max_hz (other generators and receivers drift)."""
    shift = rng.uniform(-max_hz, max_hz)
    out = iq * np.exp(2j * np.pi * shift / sample_rate_hz * np.arange(len(iq)))
    return out.astype(np.complex64), None if band is None else (band[0] + shift, band[1] + shift)


def add_noise(iq, band, rng, snr_db, noise_power, low_db=0.0):
    """White noise that brings the in-band SNR from snr_db down to a uniform draw in [low_db, snr_db].

    noise_power is the mean power of the row's RF-off recording: the noise already there."""
    if snr_db is None or snr_db <= low_db:
        return iq, band
    target = rng.uniform(low_db, snr_db)
    added = noise_power * (10 ** ((snr_db - target) / 10) - 1)
    noise = np.sqrt(added / 2) * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    return (iq + noise).astype(np.complex64), band


def requantize(iq, band, rng, low=0.25, high=4.0):
    """A random receiver gain (log-uniform factor), then the HackRF's 8 bits and full-scale clip."""
    gain = np.exp(rng.uniform(np.log(low), np.log(high)))
    scaled = iq * gain * FULL_SCALE
    real = np.clip(np.round(scaled.real), -128, 127)
    imag = np.clip(np.round(scaled.imag), -128, 127)
    return ((real + 1j * imag) / FULL_SCALE).astype(np.complex64), band


def iq_imbalance(iq, band, rng, max_db=1.0, max_degrees=5.0, dc_rms=3.0):
    """Gain and phase mismatch between I and Q, and a DC offset up to dc_rms times the sample rms."""
    epsilon = 10 ** (rng.uniform(-max_db, max_db) / 20) - 1
    phi = np.deg2rad(rng.uniform(-max_degrees, max_degrees))
    i, q = iq.real, iq.imag
    out = i * (1 + epsilon) + 1j * (q * np.cos(phi) + i * np.sin(phi))
    rms = np.sqrt(np.mean(np.abs(iq) ** 2))
    dc = rng.uniform(0, dc_rms) * rms * np.exp(2j * np.pi * rng.uniform())
    return (out + dc).astype(np.complex64), band


def mix_ambient(iq, band, rng, ambient, noise_power, low=0.5, high=4.0):
    """Add a stretch of an ambient recording, at low to high times the existing noise power."""
    if len(ambient) < len(iq):
        ambient = np.resize(ambient, len(iq))
    start = rng.integers(0, len(ambient) - len(iq) + 1)
    piece = ambient[start : start + len(iq)]
    piece = piece - piece.mean()
    level = np.mean(np.abs(piece) ** 2)
    if level <= 0:
        return iq, band
    target = noise_power * rng.uniform(low, high)
    return (iq + piece * np.sqrt(target / level)).astype(np.complex64), band


def rate_jitter(iq, band, rng, low=0.7, high=1.4):
    """Stretch the spectrum by a random factor r (and the time axis by 1/r), by FFT resampling.

    Bandwidths, offsets and symbol rates scale by r, so the model can't memorise the
    generator's three bandwidths. Widening pushes the span edges out; narrowing leaves
    empty edges, which are filled with white noise at the spectrum's own noise level."""
    r = rng.uniform(low, high)
    n = len(iq)
    m = max(16, int(round(n / r)))
    spectrum = np.fft.fftshift(np.fft.fft(iq))
    if m <= n:
        cut = (n - m) // 2
        resized = spectrum[cut : cut + m]
    else:
        pad = m - n
        floor = np.percentile(np.abs(spectrum) ** 2, 25) / np.log(4 / 3)  # exponential 25th percentile -> mean
        fill = np.sqrt(floor / 2) * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
        resized = fill
        resized[pad // 2 : pad // 2 + n] = spectrum
    out = np.fft.ifft(np.fft.ifftshift(resized))
    # A stretched capture keeps its mean sample power (the noise still fills the span).
    out = out * np.sqrt(np.mean(np.abs(iq) ** 2) / max(np.mean(np.abs(out) ** 2), 1e-30))
    actual = n / m
    return out.astype(np.complex64), None if band is None else (band[0] * actual, band[1] * actual)


ALL = ("shift", "noise", "gain", "iq", "ambient", "rate")


def augment(iq, band, rng, use, *, snr_db=None, noise_power=None, ambient=None, p=0.7):
    """Apply the augmentations named in `use`, each with probability p, in a fixed order."""
    if "rate" in use and rng.random() < p:
        iq, band = rate_jitter(iq, band, rng)
    if "shift" in use and rng.random() < p:
        iq, band = frequency_shift(iq, band, rng)
    if "noise" in use and noise_power is not None and rng.random() < p:
        iq, band = add_noise(iq, band, rng, snr_db, noise_power)
    if "ambient" in use and ambient is not None and noise_power is not None and rng.random() < p:
        iq, band = mix_ambient(iq, band, rng, ambient, noise_power)
    if "iq" in use and rng.random() < p:
        iq, band = iq_imbalance(iq, band, rng)
    if "gain" in use and rng.random() < p:
        iq, band = requantize(iq, band, rng)
    return iq, band
