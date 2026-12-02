"""pipeline.signal_rules: each rule names its signal, and leaves near-misses unlabelled."""

import math

import pytest

import pipeline.signal_rules as signal_rules
from pipeline.signal_rules import matches_spur, rule_label

CAPTURE_S = 0.03


def burst(frequency_hz, width_hz, *, snr_db=20.0, duty=1.0, pulses=1, start_s=0.0, end_s=CAPTURE_S, truncated=True):
    return {"center_frequency_hz": frequency_hz, "bandwidth_hz": width_hz, "snr_db": snr_db, "duty_cycle": duty,
            "pulses": pulses, "start_s": start_s, "end_s": end_s, "truncated": truncated}


def pulse(seconds):
    return {"log_pulse_s": math.log10(seconds)}


FLAT = {"spectral_flatness": 0.95, "spectral_peak_db": 3.0, "log_pulse_s": -3.0}  # OFDM-like
PEAKY = {"spectral_flatness": 0.3, "spectral_peak_db": 15.0, "log_pulse_s": -3.0}  # signals merged in time


def label(b, features=None, spurs=None):
    found = rule_label(b, features, CAPTURE_S, spurs)
    return found[0] if found else None


@pytest.fixture(autouse=True)
def wifi_rule_on(monkeypatch):
    """The Wi-Fi rule is off in use until it is checked on real frames; its logic is still tested."""
    monkeypatch.setattr(signal_rules, "WIFI_RULE_ENABLED", True)


def test_the_wifi_rule_is_off_by_default(monkeypatch):
    monkeypatch.setattr(signal_rules, "WIFI_RULE_ENABLED", False)
    assert label(burst(2437e6, 18e6), FLAT) is None


@pytest.mark.parametrize("b, features, expected", [
    # FM broadcast: a station, always on
    (burst(89.7e6, 150e3), None, "fm_broadcast"),
    (burst(89.7e6, 17e6), None, None),  # several stations merged
    (burst(89.7e6, 150e3, start_s=0.01, end_s=0.012, truncated=False), None, None),  # a short blip
    (burst(120e6, 150e3), None, None),  # outside the FM band
    # Cellular downlinks
    (burst(2133e6, 5.7e6), FLAT, "cellular"),
    (burst(751e6, 10e6), FLAT, "cellular"),
    (burst(1960e6, 5e6), FLAT, "cellular"),
    (burst(2134.6e6, 7.5e6, duty=0.25, pulses=150), FLAT, "cellular"),  # lightly loaded LTE: on-off, whole capture
    (burst(2133e6, 200e3), FLAT, None),  # too narrow for LTE
    (burst(2133e6, 5e6, start_s=0.01, end_s=0.012, truncated=False), FLAT, None),  # a short burst
    (burst(2134e6, 17e6), PEAKY, None),  # several signals merged
    (burst(2133e6, 5.7e6), None, None),  # no features: cannot check the spectrum
    (burst(1890e6, 5e6), FLAT, None),  # not a downlink band
    # Wi-Fi: a full channel, centred
    (burst(2437e6, 18e6, duty=0.3, pulses=12, truncated=False), FLAT, "wifi"),
    (burst(2412.5e6, 16e6), FLAT, "wifi"),
    (burst(5180e6, 19e6), FLAT, "wifi"),
    (burst(5785e6, 17e6), FLAT, "wifi"),
    (burst(2432e6, 18e6), PEAKY, None),  # Bluetooth packets and clicks merged into a "wide" burst
    (burst(2437e6, 8e6), FLAT, None),  # partial channel
    (burst(5190e6, 18e6), FLAT, None),  # 5 GHz: halfway between channels 36 and 40
    # BLE advertising
    (burst(2402.2e6, 1.2e6, pulses=1, start_s=0.004, end_s=0.0043, truncated=False), pulse(3e-4), "bluetooth"),
    (burst(2426e6, 2e6, pulses=1, start_s=0.004, end_s=0.0042, truncated=False), pulse(2e-4), "bluetooth"),
    (burst(2480.3e6, 1e6, pulses=1, start_s=0.004, end_s=0.0042, truncated=False), None, "bluetooth"),
    (burst(2410e6, 1e6, pulses=1, start_s=0.004, end_s=0.0042, truncated=False), pulse(2e-4), None),  # not an adv channel
    (burst(2426e6, 1e6), pulse(0.03), None),  # always on: not an advertising packet
    (burst(2426e6, 5e6, pulses=1, start_s=0.004, end_s=0.0042, truncated=False), pulse(2e-4), None),  # too wide
    # 433 MHz on-off keying
    (burst(433.92e6, 30e3, duty=0.4, pulses=20, truncated=False), None, "keyfob_ook"),
    (burst(433.92e6, 30e3, duty=1.0, pulses=1), None, None),  # continuous carrier
    (burst(433.92e6, 2e6, duty=0.4, pulses=20), None, None),  # too wide
    # Weak: noise
    (burst(2437e6, 18e6, snr_db=0.7), FLAT, "noise"),
])
def test_rules(b, features, expected):
    assert label(b, features) == expected


def test_wifi_centring():
    # 2.4 GHz channels are 5 MHz apart, so every centre is near one; there the width does the work
    # (a neighbouring channel seen at the edge of the window is narrower than 15 MHz).
    assert label(burst(2444.5e6, 16e6), FLAT) == "wifi"
    assert label(burst(2444.5e6, 9e6), FLAT) is None
    # 5 GHz channels are 20 MHz apart: the centre must be on one.
    assert label(burst(5200e6, 18e6), FLAT) == "wifi"  # channel 40
    assert label(burst(5190e6, 18e6), FLAT) is None


def test_spurs_and_snr():
    spurs = [{"frequency_hz": 2453.9e6, "bandwidth_hz": 20e3}]
    assert matches_spur(burst(2453.92e6, 30e3), spurs)
    assert not matches_spur(burst(2453.92e6, 5e6), spurs)  # a wide signal on a spur is not the spur
    assert not matches_spur(burst(2453.92e6, 30e3), None)
    assert rule_label(burst(2453.92e6, 30e3), None, CAPTURE_S, spurs) == ("carrier", "radio spur")
    # Weak beats everything: a 1 dB "spur" is noise.
    assert label(burst(2453.92e6, 30e3, snr_db=1.0), spurs=spurs) == "noise"


def test_every_label_is_a_model_class():
    import json
    from pathlib import Path

    meta = json.loads((Path(__file__).resolve().parents[1] / "models/signal-classifier/meta.json").read_text())
    for b, features in [(burst(89.7e6, 150e3), None), (burst(2133e6, 5e6), FLAT), (burst(2437e6, 18e6), FLAT),
                        (burst(2426e6, 1e6, pulses=1, start_s=0.0, end_s=2e-4, truncated=False), None),
                        (burst(433.92e6, 30e3, duty=0.4, pulses=9), None), (burst(1e8, 1e3, snr_db=0), None)]:
        assert label(b, features) in meta["coarse_classes"]
