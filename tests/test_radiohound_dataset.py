import pytest

from finetune import augment
from finetune.radiohound_dataset import overlaps, pick, view_settings


def burst(centre, bandwidth, whole=False, spans=((0, 100),), snr=10.0):
    return {"center_frequency_hz": centre, "bandwidth_hz": bandwidth, "whole": whole, "spans": list(spans), "mean_snr_db": snr}


def test_views():
    assert view_settings("clean") == (set(), 0.0, 1)
    use, p, _ = view_settings("stress")
    assert "rate" not in use and p == 1.0
    assert view_settings("no_rate")[0] == set(augment.ALL) - {"rate"}
    assert view_settings("no_rate")[2] == view_settings("all")[2]
    with pytest.raises(ValueError):
        view_settings("no_such")


def test_overlap_uses_the_detection_width():
    band = (2.75e6, 3.25e6)
    assert overlaps(burst(3e6, 1e4), band)
    assert overlaps(burst(2.0e6, 1.8e6), band)  # wide detection reaching into the band
    assert not overlaps(burst(-3e6, 5e5), band)


def test_rf_on_window_takes_only_the_labelled_signal():
    band = (2.75e6, 3.25e6)
    spur = (burst(7e6, 2e4, snr=40.0), {"f": 1})
    signal = (burst(3e6, 5e5, snr=5.0), {"f": 2})
    assert pick([spur, signal], None, band, "on") == signal
    assert pick([spur], None, band, "on") == (None, "not detected")


def test_ambient_window_with_a_detection_is_skipped():
    whole = (burst(0.0, 20e6, whole=True), {"f": 0})
    assert pick([whole], None, None, "ambient") == whole
    assert pick([(burst(1e6, 1e5), {"f": 1})], None, None, "ambient")[0] is None
