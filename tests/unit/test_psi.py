import numpy as np
import pytest

from monitoring.psi import make_reference, psi

RNG = np.random.default_rng(0)


def test_same_distribution_scores_near_zero():
    ref = make_reference(RNG.lognormal(4, 1, 20000))
    assert psi(ref, RNG.lognormal(4, 1, 500)) < 0.1


def test_shifted_amounts_trip_the_alert_level():
    ref = make_reference(RNG.lognormal(4, 1, 20000))
    assert psi(ref, RNG.lognormal(4, 1, 500) * 3) > 0.2


def counts(n, burst=False):
    """Mostly 0, some 1, a few 2-3; a burst moves most of the mass to 5."""
    if burst:
        return np.r_[np.zeros(n // 2), np.full(n - n // 2, 5)]
    return RNG.choice([0, 1, 2, 3], n, p=[0.9, 0.08, 0.01, 0.01])


def test_mostly_zero_counts_still_detect_a_burst():
    ref = make_reference(counts(20000))
    assert psi(ref, counts(500)) < 0.1
    assert psi(ref, counts(500, burst=True)) > 0.2


def test_a_constant_reference_notices_new_values():
    ref = make_reference(np.zeros(1000))
    assert psi(ref, np.zeros(100)) == pytest.approx(0, abs=1e-9)
    assert psi(ref, np.ones(100)) > 0.2


def test_missing_values_are_ignored():
    ref = make_reference(RNG.normal(size=5000))
    assert psi(ref, np.r_[RNG.normal(size=300), [np.nan] * 50]) < 0.1
