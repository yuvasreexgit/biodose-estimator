import numpy as np
import pytest

from biodose import (
    Curve,
    demo_calibration,
    dispersion_test,
    dolphin_estimate,
    estimate_dose,
    fit_curve,
    poisson_ci,
)

CURVE = Curve(C=0.001, alpha=0.02, beta=0.06)


@pytest.mark.parametrize("dose", [0.0, 0.3, 1.0, 2.5, 5.0])
def test_dose_round_trip(dose):
    assert CURVE.dose_for(CURVE.yield_at(dose)) == pytest.approx(dose, abs=1e-12)


def test_yield_below_background_is_zero_dose():
    assert CURVE.dose_for(0.0) == 0.0


def test_linear_only_curve():
    c = Curve(C=0.0, alpha=0.1, beta=0.0)
    assert c.dose_for(0.25) == pytest.approx(2.5)


def test_invalid_curve():
    with pytest.raises(ValueError):
        Curve(C=0.001, alpha=0.0, beta=0.0)
    with pytest.raises(ValueError):
        Curve(C=-0.1, alpha=0.02, beta=0.06)


def test_poisson_ci_known_values():
    # Standard exact Poisson limits for a count of 10: 4.795 to 18.390
    lo, hi = poisson_ci(10)
    assert lo == pytest.approx(4.795, abs=1e-3)
    assert hi == pytest.approx(18.390, abs=1e-3)
    assert poisson_ci(0)[0] == 0.0
    assert poisson_ci(0)[1] == pytest.approx(3.689, abs=1e-3)


def test_estimate_dose_brackets_point():
    est = estimate_dose(CURVE, dicentrics=104, cells=500)
    assert est.dose_low < est.dose < est.dose_high
    assert est.dose == pytest.approx(CURVE.dose_for(104 / 500))


def test_estimate_dose_rejects_bad_input():
    with pytest.raises(ValueError):
        estimate_dose(CURVE, dicentrics=5, cells=0)
    with pytest.raises(ValueError):
        estimate_dose(CURVE, dicentrics=2.5, cells=100)


def test_fit_recovers_true_curve():
    rng = np.random.default_rng(0)
    d = np.array([0, 0.25, 0.5, 1, 2, 3, 4, 5], dtype=float)
    n = np.full(d.shape, 200_000)
    x = rng.poisson(n * CURVE.yield_at(d))
    fit = fit_curve(d, n, x)
    assert fit.curve.C == pytest.approx(CURVE.C, abs=2e-4)
    assert fit.curve.alpha == pytest.approx(CURVE.alpha, abs=2e-3)
    assert fit.curve.beta == pytest.approx(CURVE.beta, abs=1e-3)
    assert 0.2 < fit.dispersion < 3


def test_fit_matches_poisson_maximum_likelihood():
    d, n, x = demo_calibration()
    fit = fit_curve(d, n, x)

    def nll(p):
        mu = n * (p[0] + p[1] * d + p[2] * d**2)
        return np.sum(mu - x * np.log(mu))

    p = np.array([fit.curve.C, fit.curve.alpha, fit.curve.beta])
    base = nll(p)
    for i in range(3):
        for step in (0.98, 1.02):
            q = p.copy()
            q[i] *= step
            assert nll(q) >= base


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        fit_curve([0, 1, 2], [100, 100, 100], [0, 5, 20])


def test_poisson_sample_not_overdispersed():
    # Close to Poisson with mean 0.21 over 500 cells
    res = dispersion_test([405, 86, 9])
    assert abs(res.u) < 1.96
    assert not res.overdispersed


def test_partial_body_sample_overdispersed():
    res = dispersion_test([420, 60, 15, 4, 1])
    assert res.dicentrics == 106
    assert res.overdispersed
    assert res.u == pytest.approx(6.57, abs=0.05)


def test_dolphin_on_simulated_partial_exposure():
    rng = np.random.default_rng(1)
    n_cells, frac, yf = 200_000, 0.4, CURVE.yield_at(3.0)
    exposed = rng.random(n_cells) < frac
    counts = np.where(exposed, rng.poisson(yf, n_cells), 0)
    dist = np.bincount(counts)
    est = dolphin_estimate(CURVE, dist)
    assert est.dose == pytest.approx(3.0, abs=0.1)
    assert est.fraction_cells_exposed == pytest.approx(frac, abs=0.02)


def test_dolphin_needs_multi_hit_cells():
    with pytest.raises(ValueError):
        dolphin_estimate(CURVE, [90, 10])
