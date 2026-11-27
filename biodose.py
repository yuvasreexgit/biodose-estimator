"""Core maths for biological dosimetry with the dicentric chromosome assay.

When ionising radiation hits a white blood cell, it can break chromosomes. Some
breaks rejoin wrongly and form a *dicentric*: a chromosome with two centromeres.
The number of dicentrics per cell (the *yield*, Y) rises with dose (D) along a
linear-quadratic curve:

    Y = C + alpha * D + beta * D^2

So a lab irradiates blood samples at known doses (a calibration curve), counts
dicentrics, fits C, alpha and beta, and can then read an unknown dose off the
curve for an exposed person.

Methods follow the IAEA manual "Cytogenetic Dosimetry: Applications in
Preparedness for and Response to Radiation Emergencies" (EPR-Biodosimetry 2011).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


# --------------------------------------------------------------------------- #
# Calibration curve
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Curve:
    """Linear-quadratic dose-response curve: Y = C + alpha*D + beta*D^2.

    C     background dicentrics per cell (unexposed people have a few)
    alpha linear term, per Gy        (damage from a single radiation track)
    beta  quadratic term, per Gy^2   (two separate tracks interacting)
    """

    C: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if min(self.C, self.alpha, self.beta) < 0:
            raise ValueError("C, alpha and beta must all be >= 0.")
        if self.alpha == 0 and self.beta == 0:
            raise ValueError("alpha and beta cannot both be 0 (yield would not depend on dose).")

    def yield_at(self, dose):
        """Expected dicentrics per cell at a given dose (Gy)."""
        d = np.asarray(dose, dtype=float)
        return _scalar(self.C + self.alpha * d + self.beta * d**2)

    def dose_for(self, y):
        """Invert the curve: dose (Gy) that gives yield y. Yields at or below
        the background C map to 0 Gy."""
        excess = np.maximum(np.asarray(y, dtype=float) - self.C, 0.0)
        if self.beta == 0:
            return _scalar(excess / self.alpha)
        root = np.sqrt(self.alpha**2 + 4 * self.beta * excess)
        return _scalar((root - self.alpha) / (2 * self.beta))


@dataclass(frozen=True)
class FitResult:
    curve: Curve
    cov: np.ndarray          # 3x3 covariance matrix of (C, alpha, beta)
    chi2: float              # Pearson chi-square goodness of fit
    dof: int                 # degrees of freedom (dose points - 3)

    @property
    def std_errors(self) -> tuple[float, float, float]:
        return tuple(float(s) for s in np.sqrt(np.diag(self.cov)))

    @property
    def dispersion(self) -> float:
        """chi2 / dof. Close to 1 means the data scatter as Poisson predicts."""
        return self.chi2 / self.dof if self.dof > 0 else float("nan")


def fit_curve(doses, cells, dicentrics, max_iter: int = 100, tol: float = 1e-12) -> FitResult:
    """Fit Y = C + alpha*D + beta*D^2 to calibration data.

    Dicentric counts are Poisson, so this is a Poisson regression with an
    identity link, solved by iteratively reweighted least squares (IRLS),
    the standard approach in biodosimetry software. Each point is weighted
    by cells / expected yield (its inverse variance).
    """
    d = np.asarray(doses, dtype=float)
    n = np.asarray(cells, dtype=float)
    x = np.asarray(dicentrics, dtype=float)
    if not (d.shape == n.shape == x.shape) or d.ndim != 1:
        raise ValueError("doses, cells and dicentrics must be 1-D arrays of equal length.")
    if len(d) < 4:
        raise ValueError("Need at least 4 dose points to fit 3 parameters and judge the fit.")
    if np.any(n <= 0) or np.any(x < 0) or np.any(d < 0):
        raise ValueError("Cells must be > 0; doses and dicentric counts must be >= 0.")

    design = np.column_stack([np.ones_like(d), d, d**2])
    y = x / n
    # Start from an unweighted least-squares fit, kept strictly positive.
    params = np.linalg.lstsq(design, y, rcond=None)[0]
    params = np.maximum(params, 1e-6)

    for _ in range(max_iter):
        mu = np.maximum(design @ params, 1e-12)
        w = n / mu
        xtw = design.T * w
        new = np.linalg.solve(xtw @ design, xtw @ y)
        if np.max(np.abs(new - params)) < tol:
            params = new
            break
        params = new

    if np.any(params < 0):
        names = ["C", "alpha", "beta"]
        bad = ", ".join(f"{k}={v:.3g}" for k, v in zip(names, params) if v < 0)
        raise ValueError(
            f"The best fit has a negative coefficient ({bad}). Check the data: usually the "
            "doses are too few or too narrow, or the control (0 Gy) group has too few cells."
        )

    mu = design @ params
    cov = np.linalg.inv((design.T * (n / mu)) @ design)
    expected = n * mu
    chi2 = float(np.sum((x - expected) ** 2 / expected))
    return FitResult(Curve(*map(float, params)), cov, chi2, len(d) - 3)


# --------------------------------------------------------------------------- #
# Dose estimation for an exposed person
# --------------------------------------------------------------------------- #
def poisson_ci(count: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) confidence interval for a Poisson count."""
    _check_count(count, "count")
    a = 1 - level
    lower = 0.0 if count == 0 else stats.chi2.ppf(a / 2, 2 * count) / 2
    upper = stats.chi2.ppf(1 - a / 2, 2 * (count + 1)) / 2
    return float(lower), float(upper)


@dataclass(frozen=True)
class DoseEstimate:
    dicentrics: int
    cells: int
    yield_: float
    yield_low: float
    yield_high: float
    dose: float
    dose_low: float
    dose_high: float


def estimate_dose(curve: Curve, dicentrics: int, cells: int, level: float = 0.95) -> DoseEstimate:
    """Whole-body dose estimate with a confidence interval.

    The interval comes from the Poisson uncertainty in the dicentric count
    ("Case A" in the IAEA manual). It does not include the uncertainty in the
    calibration curve itself, so the true interval is somewhat wider.
    """
    _check_count(dicentrics, "dicentrics")
    _check_count(cells, "cells", minimum=1)
    lo, hi = poisson_ci(dicentrics, level)
    y = dicentrics / cells
    return DoseEstimate(
        dicentrics=dicentrics,
        cells=cells,
        yield_=y,
        yield_low=lo / cells,
        yield_high=hi / cells,
        dose=curve.dose_for(y),
        dose_low=curve.dose_for(lo / cells),
        dose_high=curve.dose_for(hi / cells),
    )


# --------------------------------------------------------------------------- #
# Whole-body or partial-body exposure?
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DispersionResult:
    cells: int
    dicentrics: int
    mean: float
    variance: float
    dispersion_index: float   # variance / mean, 1 for a perfect Poisson
    u: float                  # standardised test statistic

    @property
    def overdispersed(self) -> bool:
        """True if |u| > 1.96 with u positive: more spread than Poisson,
        a sign that only part of the body was exposed."""
        return self.u > 1.96

    @property
    def underdispersed(self) -> bool:
        return self.u < -1.96


def dispersion_test(cell_counts) -> DispersionResult:
    """Papworth's u-test on the distribution of dicentrics per cell.

    cell_counts[k] = number of cells that had exactly k dicentrics.

    After uniform (whole-body) gamma exposure, dicentrics land in cells at
    random, so the counts follow a Poisson distribution (variance = mean).
    If only part of the body was exposed, the scored cells are a mix of hit
    cells and untouched cells, giving extra zeros and more spread (u > 1.96).
    """
    f = np.asarray(cell_counts, dtype=float)
    if f.ndim != 1 or np.any(f < 0) or np.any(f != np.round(f)):
        raise ValueError("cell_counts must be a list of non-negative whole numbers.")
    k = np.arange(len(f))
    n_cells = int(f.sum())
    total = int((k * f).sum())
    if n_cells < 2:
        raise ValueError("Need at least 2 cells for a dispersion test.")
    if total < 2:
        raise ValueError("Need at least 2 dicentrics in total for a dispersion test.")
    mean = total / n_cells
    var = float(np.sum(f * (k - mean) ** 2) / (n_cells - 1))
    di = var / mean
    u = (di - 1) * np.sqrt((n_cells - 1) / (2 * (1 - 1 / total)))
    return DispersionResult(n_cells, total, mean, var, di, float(u))


@dataclass(frozen=True)
class PartialBodyEstimate:
    yield_irradiated: float      # dicentrics per cell among cells that were exposed
    dose: float                  # dose to the exposed part of the body (Gy)
    fraction_cells_exposed: float  # fraction of the *scored* cells that came from the exposed part


def dolphin_estimate(curve: Curve, cell_counts) -> PartialBodyEstimate:
    """Dolphin's contaminated-Poisson method for partial-body exposure.

    Model: a fraction f of the scored cells was exposed and carries a Poisson
    number of dicentrics with mean Y_f; the rest carry none. Then

        Y_f / (1 - exp(-Y_f)) = X / (N - n0)

    where X = total dicentrics, N = cells scored, n0 = cells with zero.
    We solve this for Y_f and read the dose off the curve.

    Note: f is the fraction of scored cells, not of the body. Converting it to
    a body fraction needs corrections for cell death and delayed division,
    which are not applied here.
    """
    f = np.asarray(cell_counts, dtype=float)
    k = np.arange(len(f))
    n_cells = f.sum()
    total = (k * f).sum()
    damaged = n_cells - f[0]
    if damaged <= 0:
        raise ValueError("No cells with dicentrics, so there is nothing to estimate.")
    ratio = total / damaged
    if ratio <= 1 + 1e-12:
        raise ValueError(
            "Every damaged cell has exactly one dicentric, so the exposed fraction cannot be "
            "separated from the dose. Score more cells."
        )

    def g(yf: float) -> float:
        return yf / -np.expm1(-yf) - ratio

    yf = optimize.brentq(g, 1e-9, ratio + 1)
    frac = damaged / (n_cells * -np.expm1(-yf))
    return PartialBodyEstimate(float(yf), curve.dose_for(yf), float(min(frac, 1.0)))


# --------------------------------------------------------------------------- #
# Demo data
# --------------------------------------------------------------------------- #
# Illustrative coefficients with magnitudes typical of published gamma-ray curves.
# They are NOT a real laboratory's calibration. Never use them for a real exposure.
DEMO_TRUE_CURVE = Curve(C=0.001, alpha=0.02, beta=0.06)
DEMO_DOSES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
DEMO_CELLS = (5000, 5000, 3000, 2000, 2000, 1500, 1000, 1000, 500, 300, 200)


def demo_calibration(seed: int = 7):
    """Simulate a calibration experiment: Poisson dicentric counts at each dose."""
    rng = np.random.default_rng(seed)
    d = np.array(DEMO_DOSES)
    n = np.array(DEMO_CELLS)
    x = rng.poisson(n * DEMO_TRUE_CURVE.yield_at(d))
    return d, n, x


# --------------------------------------------------------------------------- #
def _scalar(a):
    a = np.asarray(a)
    return float(a) if a.ndim == 0 else a


def _check_count(value, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be a whole number >= {minimum}.")
