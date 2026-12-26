# SPDX-License-Identifier: GPL-3.0-or-later
"""The errors of a point-detector fit are the Poisson counting errors, not scaled by the reduced chi^2 (the 'as pyzebra'
weights keep pyzebra's scaling), and a fit that the counting statistics reject is flagged badFit. Checked against the
Fisher information of the model written out here, and chi^2 and its p-value worked out by hand."""
import warnings

import numpy as np
import pytest
from scipy.stats import chi2 as chi2Distribution

from DMCpyZEBRA import cclFit, cclRead


class _Source(object):
    def __init__(self, mode):
        self.mode = mode


X = -1.0 + 0.1 * np.arange(21)


def made(counts, monitor=cclRead.MONITOR):
    counts = np.asarray(counts, dtype=float)
    angles = {'gamma': 30.0, 'omega': 0.0, 'nu': 10.0}
    return cclRead.PointScan(_Source('nb'), 0, [1, 0, 0], angles, [], len(counts), 0.1, monitor, 1.5, 0.0,
                             '2000-01-01 12:00:00', 'om', counts)


def model(p, x=X):
    b, a, c, s = p
    return b + a / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - c) / s) ** 2)


def fisherErrors(p, variance):
    """The errors of (intercept, amplitude, centre, sigma) from the Fisher information of points of this variance."""
    J = []
    for k in range(4):
        h = 1e-6 * max(abs(p[k]), 1e-3)
        up, down = list(p), list(p)
        up[k] += h
        down[k] -= h
        J.append((model(up) - model(down)) / (2 * h))
    J = np.array(J).T
    return np.sqrt(np.diag(np.linalg.inv(J.T @ (J / variance[:, None]))))


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


TRUE = (20.0, 30.0, 0.05, 0.2)


def test_a_scan_without_noise_has_the_counting_error_not_zero():
    # counts exactly as the model expects: chi^2 is 0, so an error scaled by the reduced chi^2 would be 0
    scan = made(model(TRUE))
    fit = quiet(cclFit.fitScan, scan)
    assert fit.success and fit.chi2 < 1e-12
    expected = fisherErrors(TRUE, np.maximum(model(TRUE), 1.0))
    I, sigma = cclFit.intensity(scan, fit, 'Function', False)
    assert abs(I - TRUE[1]) < 1e-6 and abs(sigma / expected[1] - 1) < 1e-4
    assert abs(fit.errors['sigma'] / expected[3] - 1) < 1e-4
    assert fit.pValue > 0.999 and not fit.badFit


def test_the_as_pyzebra_weights_keep_the_scaling_of_pyzebra():
    counts = np.random.default_rng(5).poisson(model(TRUE)).astype(float)
    scan = made(counts)
    fit = quiet(cclFit.fitScan, scan, weights='as pyzebra')
    p = [fit.values[n] for n in ('intercept', 'amplitude', 'centre', 'sigma')]
    resid = (counts - model(p)) / np.sqrt(np.maximum(counts, 1.0))
    reduced = np.sum(resid ** 2) / (len(X) - 4)
    expected = fisherErrors(p, np.maximum(counts, 1.0)) * np.sqrt(reduced)
    assert abs(fit.errors['amplitude'] / expected[1] - 1) < 1e-3


def test_a_fit_the_counts_reject_is_flagged_and_its_errors_are_not_rescaled():
    # two strong peaks 0.6 apart fitted by one Gaussian
    counts = model(TRUE) + model((0.0, 3000.0, -0.3, 0.1)) + model((0.0, 3000.0, 0.3, 0.1))
    scan = made(counts)
    fit = quiet(cclFit.fitScan, scan)
    p = [fit.values[n] for n in ('intercept', 'amplitude', 'centre', 'sigma')]
    variance = np.maximum(model(p), 1.0)
    chi2 = np.sum((counts - model(p)) ** 2 / variance)
    assert abs(fit.chi2 / chi2 - 1) < 1e-6
    assert abs(fit.pValue - chi2Distribution.sf(chi2, len(X) - 4)) <= 1e-9 + 1e-6 * fit.pValue
    assert fit.badFit and fit.pValue < cclFit.BAD_FIT_P
    assert abs(fit.errors['amplitude'] / fisherErrors(p, variance)[1] - 1) < 1e-4
    assert 'bad fit' in fit.report()


@pytest.mark.parametrize('weights', cclFit.WEIGHTS)
def test_a_good_fit_of_poisson_counts_is_not_flagged(weights):
    counts = np.random.default_rng(7).poisson(model(TRUE)).astype(float)
    fit = quiet(cclFit.fitScan, made(counts), weights=weights)
    assert fit.success and not fit.badFit and fit.pValue > cclFit.BAD_FIT_P
    assert 'bad fit' not in fit.report()
