# SPDX-License-Identifier: GPL-3.0-or-later
"""The width model of point-detector peaks (pointWidth) and the fit that uses it (cclFit.fitScan with width): a forward
model of the widths, made-up scans with a known peak, and Monte Carlo scans of Poisson counts."""
import warnings

import numpy as np
import pytest

from DMCpyZEBRA import cclFit, cclRead, pointWidth

W = {'a': 0.15, 'b': 0.8, 'use': True}


class _Source(object):
    def __init__(self, mode):
        self.mode = mode


def made(counts, x0, step, monitor=1000.0, gamma=30.0, nu=0.0, mode='nb', motor='om'):
    counts = np.asarray(counts, dtype=float)
    centre = x0 + step * (len(counts) - 1) / 2.0
    angles = {'gamma': gamma, 'omega': centre, 'nu': nu} if mode == 'nb' else \
        {'twoTheta': gamma, 'omega': centre, 'chi': 170.0, 'phi': 0.0}
    return cclRead.PointScan(_Source(mode), 0, [1, 0, 0], angles, [], len(counts), step, monitor, 1.5, 0.0,
                             '2000-01-01 12:00:00', motor, counts)


def gaussian(x, amplitude, centre, sigma):
    return amplitude / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


def grid(sigma, half=4.0, perSigma=5.0):
    """Omega about 0, +- half sigmas, perSigma points per sigma."""
    step = sigma / perSigma
    n = int(round(half * perSigma))
    return step * np.arange(-n, n + 1), step


S0 = W['a']                  # the model sigma at nu = 0


def test_the_formula_by_hand():
    s = pointWidth.sigma(10.0, 30.0, W)
    tilt = np.sin(np.radians(10.0)) / np.sin(np.radians(30.0))
    assert abs(s - np.sqrt(0.15 ** 2 + (0.8 * tilt) ** 2)) < 1e-12
    assert abs(pointWidth.sigma(-10.0, 30.0, W) - s) < 1e-12 and abs(pointWidth.sigma(0.0, 50.0, W) - 0.15) < 1e-12
    assert np.isnan(pointWidth.sigma(10.0, 30.0, dict(W, use=False))) and np.isnan(pointWidth.sigma(10.0, 0.0, W))
    assert pointWidth.sigma(10.0, 30.0, W, 'bi') == 0.15


def test_refit_finds_a_and_b_of_a_forward_model():
    rng = np.random.default_rng(1)
    nu, gamma = rng.uniform(-15, 15, 200), rng.uniform(10, 120, 200)
    true = {'a': 0.2, 'b': 1.1, 'use': True}
    width = pointWidth.sigma(nu, gamma, true) * np.exp(rng.normal(0, 0.05, 200))
    width[:3] *= 5.0                                   # three wrong fits: left out
    p, why = pointWidth.refit(nu, gamma, width, W)
    assert why == '' and abs(p['a'] / 0.2 - 1) < 0.03 and abs(p['b'] / 1.1 - 1) < 0.03
    assert p['peaks'] == 197 and abs(p['rms'] - 0.05) < 0.01
    kept, why = pointWidth.refit(nu[:10], gamma[:10], width[:10], W)
    assert kept == W and 'fewer than 20' in why
    kept, why = pointWidth.refit(np.zeros(50), gamma[:50], width[:50], W)
    assert kept == W and 'b is not fixed' in why


def test_the_parameters_go_to_a_file_and_back(tmp_path):
    path = str(tmp_path / 'width.json')
    p = dict(pointWidth.DEFAULT, a=0.3, b=0.7, use=False, source='typed')
    pointWidth.save(p, path)
    assert pointWidth.load(path) == p


def test_the_model_is_for_omega_scans_only():
    x, step = grid(S0)
    scan = made(np.ones(len(x)), x[0], step, nu=10.0, gamma=30.0)
    assert abs(cclFit.modelWidth(scan, W) - pointWidth.sigma(10.0, 30.0, W)) < 1e-12
    assert cclFit.modelWidth(made(np.ones(len(x)), x[0], step, motor='o2t'), W) is None
    assert cclFit.modelWidth(scan, dict(W, use=False)) is None and cclFit.modelWidth(scan, None) is None
    assert cclFit.modelWidth(made(np.ones(len(x)), x[0], step, gamma=40.0, mode='bi'), W) == 0.15


def _same(a, b):
    for name in ('intercept', 'amplitude', 'centre', 'sigma'):
        assert abs(a.values[name] - b.values[name]) <= 1e-6 * max(1.0, abs(b.values[name])), name


@pytest.mark.parametrize('factor', [1.0, 1.3, 0.7])
def test_a_peak_near_the_model_width_is_fitted_as_without_the_model(factor):
    x, step = grid(S0, half=6.0)
    scan = made(5.0 + gaussian(x, 20.0, 0.02, factor * S0), x[0], step)
    fit, plain = quiet(cclFit.fitScan, scan, width=W), quiet(cclFit.fitScan, scan)
    assert fit.widthModel['choice'] == 'model' and plain.widthModel is None and not fit.warnings
    _same(fit, plain)
    assert abs(fit.values['sigma'] - factor * S0) < 1e-6
    assert 'width model' in fit.report()


@pytest.mark.parametrize('factor', [3.0, 1.0 / 3.0])
def test_a_peak_far_from_the_model_width_keeps_its_own(factor):
    # a broad (magnetic, diffuse) or a narrow peak, in a scan that holds it
    sigma = factor * S0
    x, step = grid(min(sigma, S0), half=6.0 * max(sigma, S0) / min(sigma, S0))
    scan = made(5.0 + gaussian(x, 20.0, 0.0, sigma), x[0], step)
    fit = quiet(cclFit.fitScan, scan, width=W)
    assert fit.widthModel['choice'] == 'free' and fit.widthModel['tension'] > cclFit.WIDTH_TENSION
    assert abs(fit.values['sigma'] - sigma) < 1e-6 * sigma and abs(fit.values['amplitude'] - 20.0 * 100) < 1e-4
    assert 'fitted free' in fit.report()


def test_an_empty_scan_has_no_peak_and_its_intensity_may_be_negative():
    x, step = grid(S0, half=6.0)
    flat = made(np.full(len(x), 8.0), x[0], step)
    fit = quiet(cclFit.fitScan, flat, width=W)
    assert fit.widthModel['choice'] == 'no peak' and not fit.warnings and cclFit.trusted(fit, 'Function')
    assert fit.values['sigma'] == S0 and fit.values['centre'] == pytest.approx(0.0, abs=1e-12)
    assert abs(cclFit.intensity(flat, fit, 'Function', False)[0]) < 1e-6
    dip = made(8.0 - gaussian(x, 0.3, 0.0, S0), x[0], step)
    fit = quiet(cclFit.fitScan, dip, width=W)
    function, error = cclFit.intensity(dip, fit, 'Function', False)
    area, _ = cclFit.intensity(dip, fit, 'Area', False)
    assert fit.widthModel['choice'] == 'no peak' and function < 0 and area < 0 and error > 0
    assert abs(function - (-30.0)) < 1e-3                  # -0.3 per 1000 monitor = -30 per 100 000


def test_a_scan_with_too_few_points_for_a_peak_fails_as_without_the_model():
    # 3 points cannot hold a background and a peak of 3 parameters: the model must not give it an intensity
    scan = made([20.0, 30.0, 20.0], -0.1, 0.1)
    fit, plain = quiet(cclFit.fitScan, scan, width=W), quiet(cclFit.fitScan, scan)
    assert not plain.success and not fit.success and fit.message == plain.message == '3 points in the fit range for 4 parameters'
    assert fit.widthModel is None


def test_the_model_leaves_a_peak_set_by_hand_and_two_peaks_alone():
    x, step = grid(S0, half=6.0)
    scan = made(5.0 + gaussian(x, 20.0, 0.0, S0), x[0], step)
    fixed = dict(cclFit.defaults(), sigma=dict(value=0.2, vary=False, min=None, max=None))
    assert quiet(cclFit.fitScan, scan, settings=fixed, width=W).widthModel is None
    two = ('Gaussian', 'Gaussian')
    assert quiet(cclFit.fitScan, scan, settings=cclFit.defaults(two), peaks=two, width=W).widthModel is None


def test_the_end_point_background_with_the_model():
    x, step = grid(S0, half=6.0)
    empty = made(np.full(len(x), 8.0), x[0], step)
    ends = dict(cclFit.defaults(), intercept=dict(value=None, vary=False, min=None, max=None, ends=3))
    fit = quiet(cclFit.fitScan, empty, settings=ends, width=W)
    assert fit.success and fit.widthModel['choice'] == 'no peak'
    assert abs(cclFit.intensity(empty, fit, 'Area', False)[0]) < 1e-9


def _poisson(rng, x, step, level, peak=None):
    mean = np.full(len(x), level) if peak is None else level + peak(x)
    return made(rng.poisson(mean).astype(float), x[0], step, monitor=1000.0)


def test_monte_carlo_empty_scans_give_about_zero_and_no_spikes():
    rng = np.random.default_rng(2)
    x, step = grid(S0, half=5.0, perSigma=3.0)
    zF, zA, narrow = [], [], 0
    for _ in range(250):
        scan = _poisson(rng, x, step, 20.0)
        fit = quiet(cclFit.fitScan, scan, width=W)
        I, e = cclFit.intensity(scan, fit, 'Function', False)
        A, eA = cclFit.intensity(scan, fit, 'Area', False)
        zF.append(I / e)
        zA.append(A / eA)
        narrow += 2.3548 * fit.values['sigma'] < step
    zF, zA = np.array(zF), np.array(zA)
    assert narrow == 0
    assert np.mean(zF > 3) <= 0.015 and np.mean(zA > 3) <= 0.015
    assert abs(np.mean(zF)) < 0.25 and abs(np.mean(zA)) < 0.25
    assert 0.75 < np.std(zA) < 1.3 and 0.75 < np.std(zF) < 1.3


def test_monte_carlo_weak_peaks_keep_their_area():
    # 3 ideal sigma (the error of the area with shape and level known): rarely more than 5 of those off
    rng = np.random.default_rng(3)
    x, step = grid(S0, half=5.0, perSigma=3.0)
    level, perCount = 20.0, 1.0
    g = gaussian(x, 1.0, 0.0, S0)
    A = 3.0 / np.sqrt(np.sum(g * g / (perCount * level)))
    wrongF = wrongA = 0
    for _ in range(250):
        scan = _poisson(rng, x, step, level, lambda xx: gaussian(xx, A, 0.0, S0))
        fit = quiet(cclFit.fitScan, scan, width=W)
        k = cclRead.MONITOR / 1000.0
        wrongF += abs(cclFit.intensity(scan, fit, 'Function', False)[0] / k - A) > 5 * A / 3.0
        wrongA += abs(cclFit.intensity(scan, fit, 'Area', False)[0] / k - A) > 5 * A / 3.0
    assert wrongF <= 5 and wrongA <= 5


@pytest.mark.parametrize('factor', [1.3, 2.0, 3.0])
def test_monte_carlo_broad_peaks_of_10_ideal_sigma_keep_their_area(factor):
    # a peak `factor` times the model sigma, 10 ideal sigma, on a scan 12 of its sigma wide: the median of Function and
    # of Area within 0.3 ideal sigma of the truth
    rng = np.random.default_rng(4)
    sigma = factor * S0
    x, step = grid(sigma, half=6.0, perSigma=3.0 * factor)
    level = 20.0
    g = gaussian(x, 1.0, 0.0, sigma)
    sid = 1.0 / np.sqrt(np.sum(g * g / level))
    A = 10.0 * sid
    k = cclRead.MONITOR / 1000.0
    dF, dA = [], []
    for _ in range(400):
        scan = _poisson(rng, x, step, level, lambda xx: gaussian(xx, A, 0.0, sigma))
        fit = quiet(cclFit.fitScan, scan, width=W)
        dF.append((cclFit.intensity(scan, fit, 'Function', False)[0] / k - A) / sid)
        dA.append((cclFit.intensity(scan, fit, 'Area', False)[0] / k - A) / sid)
    assert abs(np.median(dF)) < 0.3 and abs(np.median(dA)) < 0.3


def test_short_scans_and_widths_held_at_the_limit_are_flagged():
    # expected counts (no noise): a scan of 3 model sigma is short (and has no room for a broad peak), one of 10 is
    # not short but has no room for a broad peak, one of 14 has; a peak twice the model sigma and weak (6 ideal sigma)
    # stays at the upper limit and is flagged, a strong one (12) is fitted free
    for half, flags in ((1.5, ('shortScan', 'noRoomForBroad')), (5.0, ('noRoomForBroad',)), (7.0, ())):
        x, step = grid(S0, half=half)
        fit = quiet(cclFit.fitScan, made(20.0 + gaussian(x, 50.0, 0.0, S0), x[0], step), width=W)
        assert fit.widthModel['choice'] == 'model' and fit.widthModel['flags'] == flags
        assert abs(fit.widthModel['modelSpan'] - (x[-1] - x[0]) / S0) < 1e-9
    x, step = grid(2 * S0, half=6.0, perSigma=3.0)
    g = gaussian(x, 1.0, 0.0, 2 * S0)
    for z, choice, flags in ((6.0, 'model', ('widthAtLimit',)), (12.0, 'free', ())):
        A = z / np.sqrt(np.sum(g * g / 20.0))
        fit = quiet(cclFit.fitScan, made(20.0 + gaussian(x, A, 0.0, 2 * S0), x[0], step), width=W)
        assert (fit.widthModel['choice'], fit.widthModel['flags']) == (choice, flags)
        assert all(cclFit.FLAG_TEXT[f] in cclFit.widthText(fit.widthModel) for f in flags)


def test_a_broad_peak_on_a_short_grid_is_flagged_and_a_normal_peak_on_a_long_one_is_not():
    # a grid like the omega scans of ZEBRA (33 points, 10.7 model sigma); a peak 3 times the model sigma at 20 ideal
    # sigma: every scan flagged (short scan or no room for a broad peak). A strong peak of the model width on a grid of
    # 16 model sigma: none flagged
    rng = np.random.default_rng(7)
    step = S0 / 3.0
    x = step * np.arange(-16, 17)
    g = gaussian(x, 1.0, 0.0, 3 * S0)
    A = 20.0 / np.sqrt(np.sum(g * g / 20.0))
    for _ in range(40):
        fit = quiet(cclFit.fitScan, _poisson(rng, x, step, 20.0, lambda xx: gaussian(xx, A, 0.0, 3 * S0)), width=W)
        assert {'shortScan', 'noRoomForBroad'} & set(fit.widthModel['flags'])
    x, step = grid(S0, half=8.0)
    for _ in range(40):
        fit = quiet(cclFit.fitScan, _poisson(rng, x, step, 20.0, lambda xx: gaussian(xx, 200.0, 0.0, S0)), width=W)
        assert fit.widthModel['flags'] == () and fit.widthModel['choice'] == 'model'


#: an omega scan of 21 points at 0.1 deg with the detector tilted out of the plane: model sigma 0.43 (W), the scan
#: 4.65 of it; a peak twice as wide as the model fills the scan
TILTED = dict(nu=9.75, gamma=19.66)


def _tiltedGrid():
    return 0.1 * np.arange(-10, 11), 0.1


def test_a_peak_wider_than_the_scan_holds_is_not_fitted_free():
    # expected counts: a level of 60 and a peak of sigma 1.0 (2.3 model sigma; the scan of 2 deg is 2 of its sigma): a
    # free fit would take a width the scan cannot tell from its background; the width stays at the upper limit (here a
    # quarter of the range, below 1.5 model sigma), flagged
    x, step = _tiltedGrid()
    s = pointWidth.sigma(TILTED['nu'], TILTED['gamma'], W)
    scan = made(60.0 + gaussian(x, 375.0, 0.0, 1.0), x[0], step, **TILTED)
    fit = quiet(cclFit.fitScan, scan, width=W)
    w = fit.widthModel
    limit = min(cclFit.WIDTH_BOX * s, (x[-1] - x[0]) / cclFit.SHORT_SCAN)
    assert w['choice'] == 'model' and abs(fit.values['sigma'] - limit) < 1e-6 * s
    assert {'shortScan', 'widthAtLimit'} <= set(w['flags'])
    assert w['tension'] is not None and w['freeSigma'] > (x[-1] - x[0]) / cclFit.SHORT_SCAN
    assert 'wider than the fit range holds' in cclFit.widthText(w)


def test_monte_carlo_no_free_width_wider_than_the_scan_holds_and_the_level_stays():
    # Poisson counts on the tilted grid: a flat level with a weak peak of the model width, and with a peak twice as wide
    # as the model. No fit may free its width beyond a quarter of the fit range (SHORT_SCAN), and the level of the
    # background may not collapse to 0 (the peak taking the level in)
    rng = np.random.default_rng(28)
    x, step = _tiltedGrid()
    s = pointWidth.sigma(TILTED['nu'], TILTED['gamma'], W)
    span = x[-1] - x[0]
    for level, area, sigma in ((120.0, 60.0, s), (80.0, 220.0, 2 * s), (60.0, 375.0, 1.0)):
        wide = collapsed = 0
        for _ in range(150):
            scan = made(rng.poisson(level + gaussian(x, area, 0.0, sigma)).astype(float), x[0], step, **TILTED)
            fit = quiet(cclFit.fitScan, scan, width=W)
            assert fit.success
            wide += fit.widthModel['choice'] == 'free' and fit.values['sigma'] * cclFit.SHORT_SCAN > span
            collapsed += fit.values['intercept'] < 0.25 * level * cclRead.MONITOR / 1000.0
        assert wide == 0, (level, area, sigma, wide)
        assert collapsed == 0, (level, area, sigma, collapsed)


#: the same grid, tilted further: model sigma 0.559 (W), the scan of 2 deg only 3.6 of it (shorter than SHORT_SCAN)
SHORT = dict(nu=12.0, gamma=18.0)


def test_a_scan_shorter_than_4_model_sigma_holds_sigma_at_the_model_value():
    # Poisson counts of a peak of the model width (the formula holds to 7 % on strong peaks) on a level of 120: with
    # sigma held at the model value, no box, the intensity has no bias and the scatter of the counts alone; a broader
    # peak is held there too, and every such scan is flagged short
    rng = np.random.default_rng(282)
    x, step = _tiltedGrid()
    s = pointWidth.sigma(SHORT['nu'], SHORT['gamma'], W)
    assert x[-1] - x[0] < cclFit.SHORT_SCAN * s
    k = cclRead.MONITOR / 1000.0
    ratio = []
    for _ in range(150):
        scan = made(rng.poisson(120.0 + gaussian(x, 300.0, 0.0, s)).astype(float), x[0], step, **SHORT)
        fit = quiet(cclFit.fitScan, scan, width=W)
        w = fit.widthModel
        assert w['choice'] == 'model' and w['held'] and fit.values['sigma'] == s and 'shortScan' in w['flags']
        ratio.append(cclFit.intensity(scan, fit, 'Function', False)[0] / (k * 300.0))
    assert abs(np.mean(ratio) - 1.0) < 0.03 and np.std(ratio) < 0.1
    fit = quiet(cclFit.fitScan, made(60.0 + gaussian(x, 375.0, 0.0, 1.0), x[0], step, **SHORT), width=W)
    assert fit.values['sigma'] == s and fit.widthModel['held'] and fit.widthModel['choice'] == 'model'
    assert 'held at the model value' in cclFit.widthText(fit.widthModel)


def test_the_export_note_gives_the_span_of_each_scan_in_model_sigma():
    from DMCpyZEBRA import cclExport
    x, step = grid(S0, half=5.0)
    scan = made(20.0 + gaussian(x, 50.0, 0.0, S0), x[0], step)
    fit = quiet(cclFit.fitScan, scan, width=W)
    note = cclExport.note([scan], 'FullProf', 2, 100000, 'Area', 'counted', False, None, None, ['f'], fits=['x'],
                          widths=[fit.widthModel])
    assert cclFit.broadText() in note and '#0: 10.0; ' + cclFit.FLAG_TEXT['noRoomForBroad'] in note
    assert 'width model' not in cclExport.note([scan], 'FullProf', 2, 100000, 'Area', 'counted', False, None, None, ['f'],
                                               fits=['x'], widths=[None])


def test_the_strong_widths_are_those_of_peaks_with_their_own_width():
    x, step = grid(S0, half=6.0)
    scans, fits = [], []
    for factor in (1.0, 1.2, 3.0):
        x3, step3 = grid(S0, half=6.0 * factor)
        scan = made(5.0 + gaussian(x3, 20.0, 0.0, factor * S0), x3[0], step3)
        scans.append(scan)
        fits.append(quiet(cclFit.fitScan, scan, width=W))
    empty = made(np.full(len(x), 8.0), x[0], step)
    scans.append(empty)
    fits.append(quiet(cclFit.fitScan, empty, width=W))
    nu, gamma, sigma = cclFit.strongWidths(scans, fits)
    assert np.allclose(np.sort(sigma), [S0, 1.2 * S0, 3.0 * S0]) and len(nu) == len(gamma) == 3


#: model sigma 0.30 (W): a fit range of 1.4 deg is 4.7 model sigma (not short), but only 3.5 of a peak of sigma 0.4
NARROW_RANGE = dict(nu=9.345, gamma=30.0)


def test_a_width_from_a_range_shorter_than_4_of_itself_does_not_enter_the_strong_widths():
    # expected counts: a strong peak of sigma 0.4 (inside the box of the model, 0.2 to 0.45) on a level of 20, its Area
    # well above 10 of its error on both ranges. On 15
    # points of 0.1 deg its width is fitted but not measured (the range holds 3.5 of it): it may not enter the refit of
    # the model. The same peak on 31 points (7.5 of it) enters with its own width
    s = pointWidth.sigma(NARROW_RANGE['nu'], NARROW_RANGE['gamma'], W)
    assert abs(s - 0.30) < 1e-3
    scans, fits = [], []
    for n in (7, 15):
        x = 0.1 * np.arange(-n, n + 1)
        scan = made(20.0 + gaussian(x, 3000.0, 0.0, 0.4), x[0], 0.1, **NARROW_RANGE)
        fit = quiet(cclFit.fitScan, scan, width=W)
        w = fit.widthModel
        assert fit.success and not fit.warnings and not w['held'] and w['choice'] == 'model' and 'sigma' in fit.varied
        area, error = cclFit.intensity(scan, fit, 'Area', False, 'counted')
        assert area > 15 * error
        scans.append(scan)
        fits.append(fit)
    assert (scans[0].points - 1) * 0.1 < cclFit.SHORT_SCAN * 0.4 <= (scans[1].points - 1) * 0.1
    nu, gamma, sigma = cclFit.strongWidths(scans, fits)
    assert len(sigma) == 1 and abs(sigma[0] - 0.4) < 1e-3


def test_on_a_range_of_4_to_6_model_sigma_the_box_ends_at_a_quarter_of_the_range():
    # expected counts on the range of 1.4 deg above (4.7 model sigma, not short): a strong peak of sigma 0.4 is
    # wider than the range holds (a quarter of it, 0.35) though inside the box of the model (up to 0.45). Its sigma
    # ends at 0.35, at the limit, flagged; it is not freed (4 of 0.4 do not fit in the range) and does not enter the
    # strong widths. A peak of sigma 0.3 on the same range keeps its own width
    s = pointWidth.sigma(NARROW_RANGE['nu'], NARROW_RANGE['gamma'], W)
    x = 0.1 * np.arange(-7, 8)
    span = x[-1] - x[0]
    assert cclFit.SHORT_SCAN * s <= span < cclFit.SHORT_SCAN * cclFit.WIDTH_BOX * s
    scan = made(20.0 + gaussian(x, 3000.0, 0.0, 0.4), x[0], 0.1, **NARROW_RANGE)
    fit = quiet(cclFit.fitScan, scan, width=W)
    w = fit.widthModel
    assert fit.success and not w['held'] and w['choice'] == 'model'
    assert fit.values['sigma'] <= span / cclFit.SHORT_SCAN * (1 + 1e-6) and 'widthAtLimit' in w['flags']
    assert len(cclFit.strongWidths([scan], [fit])[2]) == 0
    fit = quiet(cclFit.fitScan, made(20.0 + gaussian(x, 3000.0, 0.0, 0.3), x[0], 0.1, **NARROW_RANGE), width=W)
    assert abs(fit.values['sigma'] - 0.3) < 1e-3 and 'widthAtLimit' not in fit.widthModel['flags']


# --- bisecting scans: the model there is one width, a_bi (a until it is refitted to bisecting peaks)

def test_the_bisecting_model_is_its_own_width_once_refitted():
    assert pointWidth.sigma(0.0, 40.0, W, 'bi') == W['a']
    assert pointWidth.sigma(0.0, 40.0, dict(W, aBi=0.6), 'bi') == 0.6
    assert pointWidth.sigma(8.0, 40.0, dict(W, aBi=0.6)) == pointWidth.sigma(8.0, 40.0, W)    # normal beam: unchanged


def test_the_bisecting_width_is_refitted_to_bisecting_peaks_alone():
    # 40 widths scattered by 10 % (ln) about 0.6, and two far out: the refit gives a_bi near 0.6 and leaves a and b;
    # with fewer than MIN_PEAKS widths it keeps what it was given and says why
    rng = np.random.default_rng(2812)
    widths = np.concatenate([0.6 * np.exp(0.1 * rng.standard_normal(40)), [4.0, 5.0]])
    new, why = pointWidth.refitBisecting(widths, dict(W))
    assert why == '' and abs(new['aBi'] / 0.6 - 1) < 0.03 and (new['a'], new['b']) == (W['a'], W['b'])
    assert new['peaksBi'] == 40
    kept, why = pointWidth.refitBisecting(widths[:pointWidth.MIN_PEAKS - 1], dict(W))
    assert kept == dict(W) and str(pointWidth.MIN_PEAKS) in why


def test_the_strong_widths_of_bisecting_scans_are_asked_for_apart():
    # a bisecting and a normal-beam scan of one strong peak each (expected counts): each mode gives its own peak only;
    # a bisecting width comes with nu 0 and its two-theta
    x = 0.05 * np.arange(-40, 41)
    bi = made(10.0 + gaussian(x, 400.0, 0.0, 0.5), x[0], 0.05, gamma=40.0, mode='bi')
    nb = made(10.0 + gaussian(x, 400.0, 0.0, 0.3), x[0], 0.05, gamma=40.0, nu=5.0)
    fits = [quiet(cclFit.fitScan, s) for s in (bi, nb)]
    nu, gamma, sigma = cclFit.strongWidths([bi, nb], fits, mode='bi')
    assert len(sigma) == 1 and abs(sigma[0] - 0.5) < 1e-3 and nu[0] == 0.0 and gamma[0] == 40.0
    nu, gamma, sigma = cclFit.strongWidths([bi, nb], fits)
    assert len(sigma) == 1 and abs(sigma[0] - 0.3) < 1e-3 and nu[0] == 5.0


# --- a peak near an end of its fit range: flagged 'nearEnd', 'near end' in the fit column

def test_a_peak_centre_within_2_sigma_of_an_end_of_its_range_is_flagged():
    # expected counts of one Gaussian on 10 counts, omega -2 to 2 in 0.03 (model sigma 0.15 at nu 0): at 1.8 (1.3 peak
    # sigma from the end) the peak is flagged, at 1.5 (3.3) and 0 not; a broad peak (sigma 0.4, fitted free) at 1.3 is
    # 4.7 model sigma but 1.75 of its own from the end: flagged; a peak of sigma 0.1 (fitted free, narrower than the
    # model) at 1.75 is 1.7 model sigma but 2.5 of its own from the end: not flagged
    x = 0.03 * np.arange(-66, 67)
    for centre, sigma, near in ((1.8, 0.15, True), (-1.8, 0.15, True), (1.5, 0.15, False), (0.0, 0.15, False),
                                (1.3, 0.4, True), (1.75, 0.1, False)):
        fit = quiet(cclFit.fitScan, made(10.0 + gaussian(x, 600.0, centre, sigma), x[0], 0.03), width=W)
        assert fit.success and fit.widthModel['choice'] in ('model', 'free'), (centre, sigma)
        assert abs(fit.values['centre'] - centre) < 0.01 and abs(fit.values['sigma'] - sigma) < 0.01
        assert ('nearEnd' in fit.widthModel['flags']) == near, (centre, sigma, fit.widthModel['flags'])
        assert (cclFit.FLAG_TEXT['nearEnd'] in cclFit.widthText(fit.widthModel)) == near
        if near:
            flagged = fit
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    assert pointModel.fitCell(flagged) == 'yes, near end'


def test_no_peak_is_never_near_an_end():
    x = 0.03 * np.arange(-66, 67)
    fit = quiet(cclFit.fitScan, made(np.full(len(x), 10.0), x[0], 0.03), width=W)
    assert fit.widthModel['choice'] == 'no peak' and 'nearEnd' not in fit.widthModel['flags']


def test_a_peak_near_an_end_is_flagged_with_the_width_model_off_too():
    # the same expected counts fitted without the width model: where the centre sits is judged by the peak's own sigma,
    # as with the model (cclFit.nearEnd); in the fit column, the fit's text and the export words
    x = 0.03 * np.arange(-66, 67)
    for centre, sigma, near in ((1.8, 0.15, True), (-1.8, 0.15, True), (1.5, 0.15, False), (0.0, 0.15, False),
                                (1.3, 0.4, True), (1.75, 0.1, False)):
        fit = quiet(cclFit.fitScan, made(10.0 + gaussian(x, 600.0, centre, sigma), x[0], 0.03))
        assert fit.success and fit.widthModel is None and abs(fit.values['centre'] - centre) < 0.01
        assert cclFit.nearEnd(fit) == near, (centre, sigma)
        assert (cclFit.FLAG_TEXT['nearEnd'] in fit.report()) == near
        with_model = quiet(cclFit.fitScan, made(10.0 + gaussian(x, 600.0, centre, sigma), x[0], 0.03), width=W)
        assert cclFit.nearEnd(with_model) == near
        if near:
            flagged = fit
    # a scan shorter than 4 of its sigma is not flagged (every centre there is that near an end)
    short = quiet(cclFit.fitScan, made(10.0 + gaussian(x[:21], 600.0, x[10], 0.3), x[0], 0.03))
    assert short.success and not cclFit.nearEnd(short)
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    assert pointModel.fitCell(flagged) == 'yes, near end'
    assert pointModel.WIDTH_WORDS['nearEnd'] in pointModel.fitDescription(flagged)


# --- the width error of a held short scan: its Area at the model sigma x (1 +- delta), half the spread

def test_the_width_scatter_taken_for_the_error_of_a_held_scan():
    # delta: the scatter of the widths about the formula refitted to the file (rms of ln sigma), else 7 %
    assert pointWidth.scatter(W) == pointWidth.SCATTER == 0.07
    assert pointWidth.scatter(dict(W, rms=0.03, source='refitted: 30 strong peaks')) == 0.03
    assert pointWidth.scatter(dict(W, rms=0.03, source='typed')) == 0.07
    assert pointWidth.scatter(dict(W, rms=0.03, source='refitted: 30 strong peaks'), 'bi') == 0.07
    assert pointWidth.scatter(dict(W, aBi=0.6, rmsBi=0.12, sourceBi='refitted: 25 strong bisecting peaks'), 'bi') == 0.12


def test_a_held_short_scan_carries_the_error_of_its_width():
    # expected counts of a peak of the model width (0.15) on 20 counts, 15 points of 0.03 (2.8 model sigma): held. The
    # width part is half the difference of the Area of fits with sigma fixed at 0.15 x 0.93 and x 1.07 (fitted here
    # without the width model); the error given is the counting error and the width part in quadrature. The in-range
    # Area, as the option 'raw in-range Area' gives it (without, the Area is tail-corrected: test/cclTail.py)
    x = 0.03 * np.arange(-7, 8)
    scan = made(20.0 + gaussian(x, 3000.0, 0.0, 0.15), x[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, width=W)
    assert fit.widthModel['held'] and fit.widthModel['choice'] == 'model'
    for method in ('Area', 'Function'):
        ends = [cclFit.intensity(scan, quiet(cclFit.fitScan, scan, settings={'sigma': dict(value=0.15 * f, vary=False,
                                                                                            min=None, max=None)}),
                                 method, True, 'counted', 1000.0)[0] for f in (0.93, 1.07)]
        value, counting, width = cclFit.intensityParts(scan, fit, method, True, 'counted', 1000.0, rawArea=True)
        assert width > 0 and abs(width - abs(ends[1] - ends[0]) / 2) < 1e-6 * abs(value)
        assert np.allclose(cclFit.intensity(scan, fit, method, True, 'counted', 1000.0, rawArea=True),
                           (value, np.hypot(counting, width)))
    # with the scatter of a refitted model (3 %) the width part is smaller; 'as pyzebra' keeps sqrt(Area)
    refitted = quiet(cclFit.fitScan, scan, width=dict(W, rms=0.03, source='refitted: 30 strong peaks'))
    assert 0 < cclFit.intensityParts(scan, refitted, 'Area', True, 'counted', 1000.0, rawArea=True)[2] < width
    value, error = cclFit.intensity(scan, fit, 'Area', False, 'as pyzebra', 1000.0)        # without Lorentz
    assert error == np.sqrt(abs(value))


def test_a_scan_not_held_has_no_width_part():
    x = 0.03 * np.arange(-40, 41)
    scan = made(20.0 + gaussian(x, 3000.0, 0.0, 0.15), x[0], 0.03)
    for width in (W, None):
        fit = quiet(cclFit.fitScan, scan, width=width)
        value, counting, part = cclFit.intensityParts(scan, fit, 'Area', True, 'counted', 1000.0)
        assert part == 0.0 and cclFit.intensity(scan, fit, 'Area', True, 'counted', 1000.0) == (value, counting)


def test_on_held_short_scans_the_total_error_covers_the_true_area_about_2_in_3_times():
    # Monte Carlo: 300 short scans (15 points of 0.03, 2.8 model sigma; held), a peak of area 600 on 20 counts whose
    # true sigma scatters by 7 % (ln) about the model's, Poisson counts. The true Area is the integral of the true peak
    # over the scan. The counting error alone covers it in less than half; with the width part about 2 in 3 or a bit
    # more (measured 0.75: a narrower true peak also puts more of itself in the range, so the part is a bit large).
    # The in-range Area, as the option 'raw in-range Area' gives it (the whole peak: test/cclTail.py)
    from scipy.stats import norm
    rng = np.random.default_rng(529)
    x = 0.03 * np.arange(-7, 8)
    counting, total = [], []
    for _ in range(300):
        sigma, centre = 0.15 * np.exp(0.07 * rng.standard_normal()), 0.01 * rng.standard_normal()
        scan = made(rng.poisson(20.0 + gaussian(x, 600.0, centre, sigma)).astype(float), x[0], 0.03)
        fit = quiet(cclFit.fitScan, scan, width=W)
        assert fit.widthModel['held']
        value, c, w = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0, rawArea=True)
        true = 600.0 * (norm.cdf((x[-1] - centre) / sigma) - norm.cdf((x[0] - centre) / sigma))
        counting.append(abs(value - true) < c)
        total.append(abs(value - true) < np.hypot(c, w))
    assert np.mean(counting) < 0.5 and 0.6 < np.mean(total) < 0.88, (np.mean(counting), np.mean(total))
