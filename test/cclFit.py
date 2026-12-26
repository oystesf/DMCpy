# SPDX-License-Identifier: GPL-3.0-or-later
"""The fit of a point-detector scan and its intensity: made-up scans with a known peak, and a Monte Carlo of the
counted error."""
import warnings

import numpy as np
import pytest

from DMCpyZEBRA import cclFit, cclRead


class _Source(object):
    def __init__(self, mode):
        self.mode = mode


def made(counts, x0=-1.0, step=0.1, monitor=1000.0, gamma=30.0, nu=10.0, mode='nb'):
    """A scan of these counts, omega from x0 in steps."""
    counts = np.asarray(counts, dtype=float)
    centre = x0 + step * (len(counts) - 1) / 2.0
    angles = {'gamma': gamma, 'omega': centre, 'nu': nu} if mode == 'nb' else \
        {'twoTheta': gamma, 'omega': centre, 'chi': 170.0, 'phi': 0.0}
    return cclRead.PointScan(_Source(mode), 0, [1, 0, 0], angles, [], len(counts), step, monitor, 1.5, 0.0,
                             '2000-01-01 12:00:00', 'om', counts)


def gaussian(x, amplitude, centre, sigma):
    return amplitude / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


X = -1.0 + 0.1 * np.arange(21)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


def test_a_peak_on_a_flat_background_is_found():
    # counts per monitor 1000; the fit is per 100 000, a hundred times more
    scan = made(12.0 + gaussian(X, 30.0, 0.05, 0.15))
    fit = quiet(cclFit.fitScan, scan)
    assert fit.success and fit.varied == ['intercept', 'amplitude', 'centre', 'sigma'] and fit.points == 21
    for name, value in dict(slope=0.0, intercept=1200.0, amplitude=3000.0, centre=0.05, sigma=0.15).items():
        assert abs(fit.values[name] - value) <= 1e-6 * max(1.0, abs(value)), name
    assert fit.errors['slope'] == 0.0 and 'fixed' in fit.report() and fit.chi2 < 1e-12


def test_a_sloped_background_is_found_when_it_is_free():
    scan = made(12.0 + 3.0 * X + gaussian(X, 30.0, -0.1, 0.2))
    fit = quiet(cclFit.fitScan, scan, settings=cclFit.FREE)
    for name, value in dict(slope=300.0, intercept=1200.0, amplitude=3000.0, centre=-0.1, sigma=0.2).items():
        assert abs(fit.values[name] - value) <= 1e-6 * max(1.0, abs(value)), name
    flat = quiet(cclFit.fitScan, scan)
    assert flat.values['slope'] == 0.0 and flat.chi2 > 1.0


def test_the_intensities_and_lorentz():
    # wide enough that the Gaussian lies inside the scan: the Area is its amplitude too
    x = -2.0 + 0.05 * np.arange(81)
    scan = made(10.0 + gaussian(x, 50.0, 0.0, 0.2), x0=-2.0, step=0.05, gamma=40.0, nu=12.0)
    fit = quiet(cclFit.fitScan, scan)
    L = 1.0 / (np.sin(np.radians(40.0)) * np.cos(np.radians(12.0)))
    function, _ = cclFit.intensity(scan, fit, 'Function', lorentzCorrection=False)
    area, _ = cclFit.intensity(scan, fit, 'Area', lorentzCorrection=False)
    assert abs(function - 5000.0) < 1e-3 and abs(area - 5000.0) < 1.0
    corrected, _ = cclFit.intensity(scan, fit, 'Area', lorentzCorrection=True)
    assert abs(corrected - area / L) < 1e-9 * area and abs(cclFit.lorentz(scan) - L) < 1e-12
    bisecting = made(scan.counts, x0=-2.0, step=0.05, gamma=40.0, mode='bi')
    assert abs(cclFit.lorentz(bisecting) - 1.0 / np.sin(np.radians(40.0))) < 1e-12


def test_the_error_as_pyzebra_is_the_square_root_of_the_area():
    scan = made(10.0 + gaussian(X, 30.0, 0.0, 0.15))
    fit = quiet(cclFit.fitScan, scan)
    area, error = cclFit.intensity(scan, fit, 'Area', False, 'as pyzebra')
    assert abs(error - np.sqrt(area)) < 1e-9 * error
    corrected, errorL = cclFit.intensity(scan, fit, 'Area', True, 'as pyzebra')
    assert abs(errorL - np.sqrt(area) / cclFit.lorentz(scan)) < 1e-9 * errorL
    # it depends on the monitor the counts are given per; the counted error scales with it
    _, at10 = cclFit.intensity(scan, fit, 'Area', False, 'as pyzebra', monitor=1e6)
    assert abs(at10 - np.sqrt(10 * area)) < 1e-9 * at10
    _, counted = cclFit.intensity(scan, fit, 'Area', False, 'counted')
    _, counted10 = cclFit.intensity(scan, fit, 'Area', False, 'counted', monitor=1e6)
    assert abs(counted10 - 10 * counted) < 1e-9 * counted10


def test_the_counted_error_is_the_scatter_of_the_area():
    """Monte Carlo: Poisson counts of a clear peak, each fitted; the counted error against the scatter of the areas."""
    rng = np.random.default_rng(7)
    truth = 50.0 + gaussian(X, 30.0, 0.0, 0.15)
    areas, counted, pyzebra = [], [], []
    for _ in range(300):
        scan = made(rng.poisson(truth), monitor=20000.0)
        fit = quiet(cclFit.fitScan, scan)
        a, e = cclFit.intensity(scan, fit, 'Area', False, 'counted')
        areas.append(a)
        counted.append(e)
        pyzebra.append(cclFit.intensity(scan, fit, 'Area', False, 'as pyzebra')[1])
    scatter = np.std(areas)
    assert 0.85 < np.median(counted) / scatter < 1.15, (np.median(counted), scatter)
    assert np.median(pyzebra) / scatter < 0.8, 'pyzebra\'s error is not the scatter here'


def test_the_fit_range():
    scan = made(12.0 + gaussian(X, 30.0, 0.05, 0.15))
    fit = quiet(cclFit.fitScan, scan, fitFrom=-0.55, fitTo=0.55)
    assert fit.success and fit.points == 11 and np.allclose((fit.fitFrom, fit.fitTo), (-0.5, 0.5))
    assert abs(fit.values['centre'] - 0.05) < 1e-6
    short = quiet(cclFit.fitScan, scan, fitFrom=-0.05, fitTo=0.25)          # 0.0, 0.1, 0.2
    assert not short.success and '3 points in the fit range for 4 parameters' in short.message
    assert np.isnan(cclFit.intensity(scan, short)[0])


def test_what_is_not_an_intensity_is_refused():
    scan = made(12.0 + gaussian(X, 30.0, 0.05, 0.15))
    fit = quiet(cclFit.fitScan, scan)
    with pytest.raises(ValueError):
        cclFit.intensity(scan, fit, 'Volume')
    with pytest.raises(ValueError):
        cclFit.intensity(scan, fit, 'Area', areaError='guessed')


# --- other peaks

def test_the_shapes_are_lmfits():
    """lmfit 1.3.4's VoigtModel and PseudoVoigtModel (amplitude 2, center 0.1, sigma 0.2, gamma or fraction 0.3) at
    x = -1, -0.5, 0, 0.5, 1, evaluated by lmfit run as a program."""
    x = np.linspace(-1, 1, 5)
    v = dict(amplitude=2.0, centre=0.1, sigma=0.2, gamma=0.3, fraction=0.3)
    assert np.allclose(cclFit.peakShape('Voigt', x, v), [0.16103009, 0.51642618, 1.57370914, 0.89932034, 0.24133643])
    assert np.allclose(cclFit.peakShape('pseudo-Voigt', x, v), [0.03055775, 0.1019149, 3.52883677, 0.39648784, 0.0449405])
    assert np.isclose(np.trapezoid(cclFit.peakShape('pseudo-Voigt', np.linspace(-200, 200, 400001), v),
                                   dx=0.001), 2.0, rtol=2e-3), 'the area is the amplitude'


@pytest.mark.parametrize('kind, extra', [('Voigt', {}), ('Voigt', {'gamma': 0.05}), ('pseudo-Voigt', {'fraction': 0.7})])
def test_a_voigt_and_a_pseudo_voigt_are_found(kind, extra):
    x = -1.5 + 0.05 * np.arange(61)
    truth = dict(dict(amplitude=30.0, centre=0.1, sigma=0.12, gamma=0.12, fraction=0.5), **extra)
    scan = made(12.0 + cclFit.peakShape(kind, x, truth), x0=-1.5, step=0.05)
    settings = cclFit.defaults([kind])
    if 'gamma' in extra:
        settings['gamma'] = dict(value=None, vary=True, min=None, max=None)
    fit = quiet(cclFit.fitScan, scan, settings=settings, peaks=[kind])
    assert fit.success and fit.peaks == (kind,)
    for name in ('amplitude', 'centre', 'sigma') + cclFit.PEAKS[kind][1:]:
        assert np.isclose(fit.values[name], 100 * truth[name] if name == 'amplitude' else truth[name], rtol=1e-4), name
    if kind == 'Voigt' and not extra:
        assert fit.values['gamma'] == fit.values['sigma'] and 'gamma' not in fit.varied and '(= sigma)' in fit.report()


@pytest.mark.parametrize('kind', ['Gaussian', 'Voigt', 'pseudo-Voigt'])
@pytest.mark.parametrize('centre, height', [(91.0, 1e5), (90.8, 4e5)])
def test_a_strong_peak_off_the_middle_of_a_scan_far_from_omega_zero_is_found(kind, centre, height):
    """The background starts at its level in the scan: with the slope fixed at 0, a start through the guessed line at
    omega 0 was 1e5 counts off at omega 91, and a Voigt of the model's own shape was fitted upside down."""
    x = 90.39 + 0.1 * np.arange(21)
    truth = dict(amplitude=height * 0.07 * np.sqrt(2 * np.pi) / 0.6, centre=centre, sigma=0.07, gamma=0.07, fraction=0.5)
    scan = made(5000.0 + cclFit.peakShape(kind, x, truth), x0=90.39, step=0.1)
    fit = quiet(cclFit.fitScan, scan, peaks=[kind])
    assert fit.success and fit.warnings == []
    for name in ('amplitude', 'centre', 'sigma'):
        assert np.isclose(fit.values[name], 100 * truth[name] if name == 'amplitude' else truth[name], rtol=1e-4), name
    assert np.isclose(fit.values['intercept'], 100 * 5000.0, rtol=1e-4)


def ends(n=3, peaks=('Gaussian',)):
    """The settings of a background from n points at each end of the scan."""
    settings = cclFit.defaults(peaks)
    settings['intercept'] = dict(value=None, vary=False, min=None, max=None, ends=n)
    return settings


def test_a_background_from_the_end_points_is_their_mean_and_the_area_the_sum_above_it():
    """The background is not fitted: it is the mean of the counts (per monitor) of n points at each end; the peaks are
    fitted on it, and Area is the plain sum of the counts minus that level, each times the step."""
    counts = 12.0 + gaussian(X, 30.0, 0.1, 0.15)
    counts[:3], counts[-3:] = [10.0, 14.0, 11.0], [13.0, 12.0, 15.0]         # mean 12.5
    scan = made(counts)
    fit = quiet(cclFit.fitScan, scan, settings=ends(3))
    assert fit.success and 'intercept' not in fit.varied and np.isclose(fit.values['intercept'], 100 * 12.5)
    assert 'the mean of 3 points at each end' in fit.report()
    area, _ = cclFit.intensity(scan, fit, 'Area', False)
    assert np.isclose(area, 100 * 0.1 * np.sum(counts - 12.5))
    assert np.allclose(cclFit.sumWeights(np.array([0.0, 0.1, 0.3, 0.4])), [0.1, 0.15, 0.15, 0.1])
    assert np.isclose(cclFit.intensity(scan, fit, 'Function', False)[0], fit.values['amplitude'])
    two = quiet(cclFit.fitScan, scan, settings=ends(1))
    assert np.isclose(two.values['intercept'], 100 * (10.0 + 15.0) / 2)
    short = made(counts[:5], x0=-0.2)
    refused = quiet(cclFit.fitScan, short, settings=ends(3))
    assert not refused.success and refused.message == '5 points: too few for 3 at each end and a peak between them'


def test_the_counted_error_of_an_end_point_background_is_the_scatter_of_the_area():
    """Monte Carlo: each count enters the sum, and the end points the background too."""
    rng = np.random.default_rng(11)
    truth = 50.0 + gaussian(X, 30.0, 0.0, 0.15)
    areas, counted = [], []
    for _ in range(300):
        scan = made(rng.poisson(truth), monitor=20000.0)
        fit = quiet(cclFit.fitScan, scan, settings=ends(3))
        a, e = cclFit.intensity(scan, fit, 'Area', False, 'counted')
        areas.append(a)
        counted.append(e)
    scatter = np.std(areas)
    assert 0.9 < np.median(counted) / scatter < 1.1, (np.median(counted), scatter)


@pytest.mark.parametrize('points, step, background, area, n', [(21, 0.1, 50.0, 30.0, 3), (41, 0.05, 200.0, 60.0, 3),
                                                               (41, 0.05, 20.0, 30.0, 1)])
def test_the_counted_error_of_function_above_the_end_points_has_the_error_of_the_level(points, step, background, area,
                                                                                       n):
    """Monte Carlo: the level is the mean of the end points, not fitted, so its error moves the fitted area too;
    the counted error of Function is the scatter of Function over Poisson draws of one scan (a Gaussian of sigma 0.15 on
    a flat background), and the intercept carries the error of the level, sqrt(sum of the end counts) / (2 n)."""
    rng = np.random.default_rng(7)
    x0 = -step * (points - 1) / 2.0
    truth = background + gaussian(x0 + step * np.arange(points), area, 0.0, 0.15)
    values, errors = [], []
    for _ in range(300):
        counts = rng.poisson(truth)
        scan = made(counts, x0=x0, step=step)
        fit = quiet(cclFit.fitScan, scan, settings=ends(n))
        value, error = cclFit.intensity(scan, fit, 'Function', False, 'counted')
        values.append(value)
        errors.append(error)
    level = 100.0 * np.sqrt(np.sum(np.r_[counts[:n], counts[-n:]])) / (2 * n)     # per monitor 100000, scan at 1000
    assert np.isclose(fit.errors['intercept'], level) and dict(
        (name, e) for name, _, e in fit.exportParameters())['f0_intercept'] == fit.errors['intercept']
    scatter = np.std(values, ddof=1)
    assert 0.9 < np.median(errors) / scatter < 1.1, (np.median(errors), scatter)


def test_a_peak_that_reaches_into_the_end_points_is_warned_of():
    """A Gaussian of area 30 on 50 counts, scanned over +-0.5 with 3 points at each end: its tails raise the
    mean of the end points, and Area loses the scan's width times that rise. The fit, which sees the raised level and so
    a smaller peak, gives at most that loss. With sigma 0.18 (2.8 sigma) the forward model of the scan loses 11.6 % of
    the area and the fit says more than END_SHARE (6 %): warned of, as a warning about Area, so that Area is not trusted
    either. With sigma 0.15 (3.3 sigma) it loses 4.1 %, below END_SHARE (on real scans a loss below it could not be
    confirmed), and over +-1 (6.7 sigma) nothing: nothing is said. With 10 of 21 points at each end (a short scan's) it
    is."""
    narrow = -0.5 + 0.05 * np.arange(21)
    lost = []
    for sigma in (0.18, 0.15):
        peak = gaussian(narrow, 30.0, 0.0, sigma)
        lost.append(21 * 0.05 * np.mean(np.r_[peak[:3], peak[-3:]]) / 30.0)
    assert lost[1] < cclFit.END_SHARE < lost[0], lost
    fit = quiet(cclFit.fitScan, made(50.0 + gaussian(narrow, 30.0, 0.0, 0.18), x0=-0.5, step=0.05), settings=ends(3))
    assert fit.success and cclFit.END_SHARE + 0.01 < fit.endShare <= lost[0], (fit.endShare, lost[0])
    assert fit.areaWarnings and 'reaches into the end points' in fit.areaWarnings[0]
    assert fit.areaWarnings[0] in fit.warnings and not cclFit.trusted(fit, 'Area') and not cclFit.trusted(fit, 'Function')
    near = quiet(cclFit.fitScan, made(50.0 + gaussian(narrow, 30.0, 0.0, 0.15), x0=-0.5, step=0.05), settings=ends(3))
    assert near.success and lost[1] - 0.01 < near.endShare <= lost[1] and not near.areaWarnings
    assert cclFit.trusted(near, 'Area')
    wide = quiet(cclFit.fitScan, made(50.0 + gaussian(X, 30.0, 0.0, 0.15)), settings=ends(3))
    assert wide.success and not wide.warnings and wide.endShare < 1e-3 and cclFit.trusted(wide, 'Area')
    assert quiet(cclFit.fitScan, made(50.0 + gaussian(X, 30.0, 0.0, 0.15)), settings=ends(10)).areaWarnings


#: counts with no peak, a draw of Poisson counts of mean 12: a peak fitted to them ends at the edge of the scan
NO_PEAK = [10, 16, 12, 15, 10, 10, 7, 9, 15, 12, 12, 13, 12, 13, 13, 16, 12, 8, 14, 8, 17]


def handArea(counts, n, step=0.1, k=1.0):
    """The Area above the mean of n points at each end, by hand: step x the sum of (count - level), times k (the monitor
    asked for / the scan's); its counted error: each count's error times how much the area changes with it, the step,
    less step x points / (2 n) for an end point, which is in the level."""
    counts = np.asarray(counts, dtype=float)
    level = np.mean(np.r_[counts[:n], counts[-n:]])
    change = np.full(len(counts), step)
    change[:n] -= step * len(counts) / (2.0 * n)
    change[-n:] -= step * len(counts) / (2.0 * n)
    return k * step * np.sum(counts - level), k * np.sqrt(np.sum(change ** 2 * counts))


def test_the_area_above_the_end_points_does_not_need_the_peak_fit():
    """With the background from the end points, Area is the sum above their mean, which no peak parameter enters:
    it is given when the peak fit is not to be trusted (no peak in the scan) or fails (too few points in the fit range),
    and may be negative. Function, and Area above a fitted background, still need the fit."""
    scan = made(NO_PEAK)
    area, error = handArea(NO_PEAK, 3, k=100.0)              # the fit is per monitor 100000, the scan at 1000
    doubtful = quiet(cclFit.fitScan, scan, settings=ends(3))
    failed = quiet(cclFit.fitScan, scan, fitFrom=-0.1, fitTo=0.1, settings=ends(3))
    assert doubtful.success and doubtful.warnings and not failed.success and failed.ends == 3
    for fit in (doubtful, failed):
        assert np.allclose(cclFit.intensity(scan, fit, 'Area', False, 'counted'), (area, error), rtol=1e-9, atol=0)
        assert cclFit.withoutPeakFit(fit, 'Area') and not cclFit.withoutPeakFit(fit, 'Function')
    assert np.isclose(cclFit.intensity(scan, failed, 'Area', False, 'counted', monitor=2000.0)[0], area / 50.0)
    assert 'the mean of 3 points at each end' in failed.report()
    assert np.isnan(cclFit.intensity(scan, failed, 'Function', False)).all()
    fitted = quiet(cclFit.fitScan, scan, fitFrom=-0.1, fitTo=0.1)
    assert not fitted.success and not cclFit.withoutPeakFit(fitted, 'Area')
    assert np.isnan(cclFit.intensity(scan, fitted, 'Area', False)).all()
    low = NO_PEAK[:3] + [5] * 15 + NO_PEAK[-3:]
    dip = made(low)
    value, _ = cclFit.intensity(dip, quiet(cclFit.fitScan, dip, settings=ends(3)), 'Area', False)
    assert value < 0 and np.isclose(value, handArea(low, 3, k=100.0)[0])


def test_two_gaussians_and_the_errors_of_function():
    x = -1.0 + 0.05 * np.arange(41)
    rng = np.random.default_rng(3)
    truth = 10.0 + gaussian(x, 30.0, -0.3, 0.1) + gaussian(x, 20.0, 0.35, 0.1)
    scan = made(rng.poisson(truth), x0=-1.0, step=0.05)
    fit = quiet(cclFit.fitScan, scan, peaks=['Gaussian', 'Gaussian'])
    assert fit.success and abs(fit.values['centre'] - -0.3) < 0.03 and abs(fit.values['centre_2'] - 0.35) < 0.03
    total, counted = cclFit.intensity(scan, fit, 'Function', False, 'counted')
    _, pyzebra = cclFit.intensity(scan, fit, 'Function', False, 'as pyzebra')
    assert np.isclose(total, fit.values['amplitude'] + fit.values['amplitude_2'])
    assert np.isclose(pyzebra, fit.errors['amplitude'] + fit.errors['amplitude_2'])
    i, j = fit.varied.index('amplitude'), fit.varied.index('amplitude_2')
    C = fit.covariance
    assert np.isclose(counted, np.sqrt(C[i, i] + C[j, j] + 2 * C[i, j])) and counted < pyzebra


def test_the_derivatives_of_any_model_are_those_of_the_gaussian():
    fit = quiet(cclFit.fitScan, made(12.0 + gaussian(X, 30.0, 0.05, 0.15)))
    analytic = cclFit._derivatives(fit.values, fit.varied, X)
    numerical = cclFit._numericalDerivatives(fit.values, fit.varied, X, fit.peaks, fit.settings)
    assert np.allclose(numerical, analytic, rtol=1e-5, atol=1e-6 * np.abs(analytic).max())


# --- fits not to be trusted

def test_a_peak_as_wide_as_the_scan_or_at_its_edge_is_not_to_be_trusted():
    flat = made(np.full(21, 250.0) + 5.0 * np.sin(np.arange(21)))           # no peak: counts about 250
    fit = quiet(cclFit.fitScan, flat)
    if fit.warnings:                                                       # the broad Gaussian under the background
        assert 'as wide as the fit range allows' in fit.warnings[0] and 'NOT TO BE TRUSTED' in fit.report()
    edge = made(12.0 + gaussian(X, 30.0, 1.3, 0.1))                        # the peak just beyond the end of the scan
    fit = quiet(cclFit.fitScan, edge)
    assert any('at the edge of the fit range' in w for w in fit.warnings), fit.warnings
    good = quiet(cclFit.fitScan, made(12.0 + gaussian(X, 30.0, 0.05, 0.15)))
    assert good.warnings == [] and 'NOT TO BE TRUSTED' not in good.report()




# --- what cannot be fitted or corrected is said

def test_a_fit_with_nothing_to_vary_is_refused_with_why():
    settings = {n: dict(s, vary=False) for n, s in cclFit.defaults().items()}
    scan = made(12.0 + gaussian(X, 30.0, 0.05, 0.15))
    fit = quiet(cclFit.fitScan, scan, settings=settings)
    assert not fit.success and 'nothing to fit' in fit.message, fit.message
    assert np.isnan(cclFit.intensity(scan, fit)[0])


def test_a_scan_whose_motor_did_not_move_is_refused_with_why():
    fit = quiet(cclFit.fitScan, made(20.0 + np.arange(9.0), step=0.0))
    assert not fit.success and 'did not move' in fit.message, fit.message


def test_there_is_no_lorentz_factor_at_gamma_zero():
    scan = made(12.0 + gaussian(X, 30.0, 0.05, 0.15), gamma=0.0)
    fit = quiet(cclFit.fitScan, scan)
    assert all(np.isnan(v) for v in cclFit.intensity(scan, fit, 'Area', True))
    assert all(np.isnan(v) for v in cclFit.intensity(scan, fit, 'Function', True))
    assert np.isfinite(cclFit.intensity(scan, fit, 'Area', False)[0])


def test_the_error_as_pyzebra_of_a_negative_area_is_that_of_its_size():
    scan = made(50.0 - gaussian(X, 2.0, 0.0, 0.15))
    fit = quiet(cclFit.fitScan, scan, settings={'intercept': dict(value=6000.0, vary=False, min=None, max=None)})
    value, error = cclFit.intensity(scan, fit, 'Area', False, 'as pyzebra')
    assert value < 0 and np.isclose(error, np.sqrt(-value))


def test_the_weights_of_the_counted_error_are_simpsons():
    from scipy.integrate import simpson
    for x in (np.linspace(-1, 1, 21), np.linspace(-1, 1, 20), np.array([0.0, 0.1, 0.25, 0.3, 0.5, 0.9, 1.0])):
        assert np.allclose(cclFit.simpsonWeights(x), [simpson(row, x=x) for row in np.eye(len(x))], rtol=1e-12, atol=0)


def test_the_counted_error_of_a_long_scan_needs_little_memory():
    import tracemalloc
    x = -3.0 + 0.001 * np.arange(6001)
    scan = made(12.0 + gaussian(x, 30.0, 0.0, 0.15), x0=-3.0, step=0.001)
    fit = quiet(cclFit.fitScan, scan)
    tracemalloc.start()
    try:
        cclFit.intensity(scan, fit, 'Area', False, 'counted')
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 60e6, peak                                   # a 6001 x 6001 matrix is 288 MB


def test_a_centre_fixed_outside_the_scan_is_not_to_be_trusted():
    fit = quiet(cclFit.fitScan, made(12.0 + gaussian(X, 30.0, 0.05, 0.15)),
                settings={'centre': dict(value=5.0, vary=False, min=None, max=None)})
    assert any('fixed outside the fit range' in w for w in fit.warnings), fit.warnings


# --- the weights of the fit: from the fitted curve (Poisson) unless as pyzebra

WIDE = -2.0 + 0.1 * np.arange(41)
_weak = {}


def weakScans(background, amplitude):
    """1000 scans of Poisson counts (per monitor MONITOR: the counts as counted) of a Gaussian of `amplitude` counts x
    degrees, sigma 0.15, centred in a scan of 41 points from -2 to 2, on a flat background of `background` counts."""
    key = (background, amplitude)
    if key not in _weak:
        rng = np.random.default_rng(18)
        truth = background + gaussian(WIDE, amplitude, 0.0, 0.15)
        _weak[key] = [made(rng.poisson(truth), x0=-2.0, monitor=cclRead.MONITOR) for _ in range(1000)]
    return _weak[key]


def means(scans, **options):
    """(mean, its standard error) of Area and of Function (no Lorentz) of the scans, each fitted."""
    found = []
    for scan in scans:
        fit = quiet(cclFit.fitScan, scan, **options)
        found.append([cclFit.intensity(scan, fit, method, False)[0] for method in ('Area', 'Function')])
    found = np.array(found)
    assert np.all(np.isfinite(found)), 'every fit gives numbers'
    return [(v.mean(), v.std() / np.sqrt(len(v))) for v in found.T]


@pytest.mark.parametrize('background, amplitude', [(3.0, 30.0), (0.5, 10.0)])
def test_the_fit_has_no_bias_on_weak_peaks(background, amplitude):
    """300 counts on 3 a point, and 100 on 0.5 a point (most of the background points count 0): over 1000 scans the
    mean Area and Function are the true area within 3 standard errors of the mean."""
    from scipy.integrate import simpson
    (area, areaSE), (function, functionSE) = means(weakScans(background, amplitude))
    truth = simpson(gaussian(WIDE, amplitude, 0.0, 0.15), x=WIDE)        # what the Area sums of the peak
    assert abs(area - truth) < 3 * areaSE, (area, truth, areaSE)
    assert abs(function - amplitude) < 3 * functionSE, (function, amplitude, functionSE)


def test_a_merged_scan_has_no_bias_either():
    """Two measurements of a peak of 100 counts on 0.5 a point (most points count 0), each per its monitor, merged: over
    500 the mean Area and Function are the true area within 3 standard errors. The weights take what one count of a
    merged point is from the monitors; taken from the counts, the Area came out 3 % low (8 standard errors)."""
    from scipy.integrate import simpson
    from DMCpyZEBRA import cclMerge
    rng = np.random.default_rng(12)
    truth = 0.5 + gaussian(WIDE, 10.0, 0.0, 0.15)
    scans = []
    for _ in range(500):
        first = made(rng.poisson(truth), x0=-2.0, monitor=cclRead.MONITOR)
        cclMerge.merge(first, made(rng.poisson(truth), x0=-2.0, monitor=cclRead.MONITOR))
        scans.append(first)
    (area, areaSE), (function, functionSE) = means(scans)
    assert abs(area - simpson(gaussian(WIDE, 10.0, 0.0, 0.15), x=WIDE)) < 3 * areaSE, (area, areaSE)
    assert abs(function - 10.0) < 3 * functionSE, (function, functionSE)


def test_the_weights_as_pyzebra_put_the_background_about_a_count_low():
    """pyzebra's weights, 1 / the counts of each point, make the points that counted low weigh more: on 3 counts a
    point the background ends about 1 count low, and the Area is too high by that over the scan."""
    from scipy.integrate import simpson
    (area, areaSE), _ = means(weakScans(3.0, 30.0), weights='as pyzebra')
    truth = simpson(gaussian(WIDE, 30.0, 0.0, 0.15), x=WIDE)
    low = (area - truth) / (WIDE[-1] - WIDE[0])                            # counts a point
    assert area - truth > 10 * areaSE and 0.7 < low < 1.2, (area, truth, areaSE, low)


def test_the_fit_is_the_most_likely_one_for_counted_neutrons():
    """Poisson counts: the fit is where the Poisson likelihood is highest, found here by a plain minimisation of
    sum(model - counts log model) from the true values; and the weights as pyzebra give another fit."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(5)
    counts = rng.poisson(8.0 + gaussian(WIDE, 30.0, 0.1, 0.15))
    assert counts.min() >= 1, 'every point counted: the least of 1 count of the weights does not enter'
    scan = made(counts, x0=-2.0, monitor=cclRead.MONITOR)
    fit = quiet(cclFit.fitScan, scan)
    names = ['intercept', 'amplitude', 'centre', 'sigma']

    def minusLog(p):
        m = cclFit.model(WIDE, 0.0, *p)
        return np.inf if np.any(m <= 0) else float(np.sum(m - counts * np.log(m)))

    best = minimize(minusLog, [8.0, 30.0, 0.1, 0.15], method='Nelder-Mead',
                    options=dict(xatol=1e-9, fatol=1e-12, maxiter=40000, maxfev=40000))
    errors = np.array([fit.errors[n] for n in names])
    assert np.all(np.abs(best.x - [fit.values[n] for n in names]) < 1e-3 * errors), (best.x, fit.values)
    other = quiet(cclFit.fitScan, scan, weights='as pyzebra')
    assert abs(other.values['intercept'] - fit.values['intercept']) > 0.1 * errors[0]
    assert fit.weights == 'Poisson' and other.weights == 'as pyzebra' and 'Poisson' in fit.report()


def test_weights_that_are_not_known_are_refused():
    with pytest.raises(ValueError):
        cclFit.fitScan(made(12.0 + gaussian(X, 30.0, 0.05, 0.15)), weights='guessed')
