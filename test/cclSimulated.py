# SPDX-License-Identifier: GPL-3.0-or-later
"""The simulated point-detector scans (tools/simgrid): the generator (pointsim) against sums by hand, its Poisson
draws, the ideal sigma of a peak against the scatter of the least-squares area with shape and background known, the
truth against what was put in, and its files read back through cclRead as written. Then the fit (cclFit through
runsim, as the point-detector tab fits) on scans of the grid drawn again from their seeds: with no width model, a
Gaussian narrower than half a step between the points gave a Function with an error near 0 and no flag; a result
that is not flagged must lie within 5 of its errors of the truth. The whole grid is run with tools/simgrid/runsim.py
(hours); this file takes seconds, but for the one SLOW test at its end (the baseline cell end to end, about 100 s)."""
import json
import os
import sys

import numpy as np
import pytest
from scipy.special import ndtr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'simgrid'))
import metrics  # noqa: E402
import pointsim as ps  # noqa: E402
import runsim  # noqa: E402

from DMCpyZEBRA import cclFit, cclRead  # noqa: E402

GRID = ps.cells()


def one(name, cls='strong', i=0):
    return [s for s in ps.specs(name, GRID[name]) if s['cls'] == cls and s['index'] == i][0]


def byHand(spec):
    """The expected counts of a Gaussian scan written out again: at omega0 + step (i - (n - 1)/2), the level, plus the
    slope (+- its share of the level at the ends), plus the hump, plus every Gaussian's density times the step."""
    n, step = spec['points'], spec['step']
    x = spec['omega'] + step * (np.arange(n) - (n - 1) / 2.0)
    half = step * (n - 1) / 2.0
    y = spec['level'] * (1.0 + spec['slope'] * (x - spec['omega']) / half)
    if spec['hump']:
        w = spec['hump']['width'] * spec['sigma']
        y += spec['hump']['height'] * spec['level'] * np.exp(-((x - spec['centre']) ** 2) / (2 * w * w))
    for area, c, s in [(spec['area'], spec['centre'], spec['sigma'])] + \
            [(e['area'], e['centre'], e['sigma']) for e in spec['extra']]:
        y += step * area * np.exp(-((x - c) ** 2) / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
    return y


def test_the_monitor_and_the_model_width_are_those_of_the_package():
    from DMCpyZEBRA import pointWidth
    assert ps.MONITOR == cclRead.MONITOR
    for nu in ps.NUS:
        for model in (ps.WIDTH, dict(ps.WIDTH, a=0.7 * ps.WIDTH['a'], b=0.7 * ps.WIDTH['b'])):
            assert abs(pointWidth.sigma(nu, ps.GAMMA, model, 'nb') / ps.modelSigma(model, nu) - 1) < 1e-14


@pytest.mark.parametrize('name, factor, ratio, given', [('baseline', 1.0, 1.0, True), ('width_2_per3_model', 2.0, 1.0, True),
                                                       ('width_2_per3_free', 2.0, 1.0, False),
                                                       ('model_1.4_half2', 1.0, 1.4, True)])
def test_each_scan_has_its_nu_in_turn_the_true_width_there_and_the_model_given(name, factor, ratio, given):
    # by hand: sigma = factor sqrt(a^2 + (b sin nu / sin 30)^2) = factor sqrt(0.15^2 + (1.6 sin nu)^2)
    for s in ps.specs(name, GRID[name]):
        assert s['nu'] == (0.0, 5.0, 10.0, 15.0, 20.0)[s['index'] % 5]
        assert abs(s['sigma'] - factor * np.hypot(0.15, 1.6 * np.sin(np.radians(s['nu'])))) < 1e-12
        if given:
            assert s['given']['a'] == 0.15 * ratio and s['given']['b'] == 0.8 * ratio and s['given']['use']
            assert abs(s['sigmaModel'] - ratio * np.hypot(0.15, 1.6 * np.sin(np.radians(s['nu'])))) < 1e-12
        else:
            assert s['given'] is None


@pytest.mark.parametrize('name', ['baseline', 'background_slope', 'background_hump', 'neighbours_2sigma_r1',
                                  'grain_broad_x3_0.2', 'short_off3_half1.4', 'statistics_x0.1', 'width_3_per5_model',
                                  'model_0.7_half2'])
def test_the_expected_counts_are_as_by_hand(name):
    for cls in ('strong', 'weak', 'absent'):
        spec = one(name, cls)
        np.testing.assert_allclose(ps.expected(spec), byHand(spec), rtol=1e-12, err_msg='%s %s' % (name, cls))


def test_a_centred_baseline_scan_sums_to_the_level_and_the_area_inside_it():
    # the counts are the density times the step: on +- 7 sigma their sum is the area between half a step beyond each
    # end (the Gaussian's share there by hand) plus the level on every point
    spec = one('baseline', 'strong')
    n, step = spec['points'], spec['step']
    edge = (step * (n - 1) / 2.0 + step / 2.0) / spec['sigma']
    want = spec['level'] * n + spec['area'] * (ndtr(edge) - ndtr(-edge))
    assert abs(ps.expected(spec).sum() / want - 1) < 1e-5


def test_a_slope_is_minus_and_plus_its_share_of_the_level_at_the_ends():
    spec = one('background_slope', 'absent')
    y = ps.background(ps.points(spec), spec)
    assert abs(y[0] / spec['level'] - 0.5) < 1e-12 and abs(y[-1] / spec['level'] - 1.5) < 1e-12


def test_the_hump_is_half_the_level_high_at_the_peak_and_five_sigma_wide():
    spec = dict(one('background_hump', 'absent', 3), centre=0.0)
    x = np.array([0.0, 5.0 * spec['sigma']])
    y = ps.background(x, spec) / spec['level'] - 1.0
    assert abs(y[0] - 0.5) < 1e-12 and abs(y[1] - 0.5 * np.exp(-0.5)) < 1e-12


@pytest.mark.parametrize('shape, extra', [('pseudoVoigt', dict(eta=0.3)), ('pseudoVoigt', dict(eta=0.6)),
                                          ('skewed', dict(skew=0.3))])
def test_the_peak_shapes_hold_their_area_and_the_fwhm_of_the_gaussian(shape, extra):
    # the area to +-L by hand: the Gaussian part erf, the Lorentzian part 2/pi atan(L/hwhm); the split Gaussian has
    # half its area on each side in proportion to its sigma
    s, L = 0.15, 40.0
    spec = dict(shape=shape, area=1.0, centre=0.0, sigma=s, step=1.0, **extra)
    x = np.linspace(-L, L, 2000001)
    got = np.trapezoid(ps.peak(x, spec), x)
    if shape == 'pseudoVoigt':
        hwhm = s * np.sqrt(2 * np.log(2))
        want = (1 - extra['eta']) * 1.0 + extra['eta'] * 2 / np.pi * np.arctan(L / hwhm)
        half = ps.peak(np.array([0.0, hwhm]), spec)
        assert abs(half[1] / half[0] - 0.5) < 1e-12
    else:
        want = 1.0
    assert abs(got - want) < 1e-6


def test_the_strengths_are_as_the_classes_say_on_the_baseline_at_every_nu():
    for s in ps.specs('baseline', GRID['baseline']):
        ratio = dict((c, r) for c, r, _n in ps.CLASSES)[s['cls']]
        assert (s['area'] == 0.0) if ratio == 0 else abs(s['area'] / ps.idealSigma(s['area'], s) / ratio - 1) < 1e-9


def test_the_ideal_sigma_is_the_scatter_of_the_area_fitted_with_shape_and_background_known():
    # Monte Carlo: the weighted least-squares area (weights the true expected counts) of Poisson draws of a medium
    # peak; its scatter is idealSigma to within the error of a standard deviation from 4000 draws (about 1.1 %)
    spec = one('baseline', 'medium')
    x = ps.points(spec)
    g = ps.peak(x, dict(spec, area=1.0))
    mu = ps.expected(spec)
    bkg = ps.background(x, spec)
    rng = np.random.default_rng(11)
    areas = [np.sum(g * (rng.poisson(mu) - bkg) / mu) / np.sum(g * g / mu) for _ in range(4000)]
    sid = ps.idealSigma(spec['area'], spec)
    assert abs(np.std(areas) / sid - 1) < 0.05 and abs(np.mean(areas) / spec['area'] - 1) < 3 * sid / spec['area'] / 60


def test_poisson_draws_average_to_the_expected_counts():
    spec = one('baseline', 'strong')
    mu = ps.expected(spec)
    draws = np.array([ps.draw(dict(spec, seed=k)) for k in range(2000)])
    z = (draws.sum(axis=1).mean() - mu.sum()) / np.sqrt(mu.sum() / 2000)
    assert abs(z) < 3
    assert np.array_equal(ps.draw(spec), ps.draw(spec))                    # the same seed, the same counts


def test_the_truth_is_the_whole_main_peak_per_monitor_and_does_not_move_with_the_statistics():
    for name in ('baseline', 'statistics_x0.1', 'statistics_x10', 'short_off3_half1.4', 'grain_0.5sigma_r0.5'):
        spec = one(name, 'strong')
        assert abs(spec['truth'] - spec['area'] * spec['step'] * ps.MONITOR / spec['monitor']) < 1e-9 * spec['truth']
        assert abs(spec['truth'] - one('baseline', 'strong')['truth']) < 1e-9 * spec['truth']
    assert one('short_off3_half1.4')['truth'] == one('baseline')['truth']   # not cut to the scan
    assert ps.shareInside(one('short_off3_half1.4')) < 0.6


def test_the_truth_is_the_integral_of_the_peak_counts_over_omega_per_monitor():
    # by hand, in the units an intensity of counts integrated over omega has: the counts of a centred baseline scan of
    # +- 7 sigma less its level, summed times the step (the integral over omega on the points), per MONITOR, divided by
    # the Gaussian's share between half a step beyond each end
    for i in range(5):
        spec = one('baseline', 'strong', i)
        n, step = spec['points'], spec['step']
        edge = (step * (n - 1) / 2.0 + step / 2.0) / spec['sigma']
        integral = np.sum(ps.expected(spec) - spec['level']) * step * ps.MONITOR / spec['monitor']
        assert abs(integral / (ndtr(edge) - ndtr(-edge)) / spec['truth'] - 1) < 1e-5


def test_the_grid_has_the_cells_of_the_plan_each_of_150_scans_with_seeds_of_their_own():
    axes = {}
    for cell in GRID.values():
        axes[cell['axis']] = axes.get(cell['axis'], 0) + 1
    assert axes == {'baseline': 1, 'width': 48, 'statistics': 4, 'background': 4, 'short': 16, 'neighbours': 8,
                    'grain': 7, 'model': 6, 'shape': 3}
    seeds = set()
    for name, want in (('baseline', [40, 160, 160, 30]), ('statistics_x0.1', [40, 160, 160, 30]),
                       ('width_1_per3_model', [40, 40, 40, 30]), ('shape_skewed', [40, 40, 40, 30])):
        s = ps.specs(name, GRID[name])
        assert [sum(1 for x in s if x['cls'] == c) for c, _r, _n in ps.CLASSES] == want, name
        seeds |= {x['seed'] for x in s}
    assert len(seeds) == 390 + 390 + 150 + 150
    assert sum(len(ps.specs(n, c)) for n, c in GRID.items() if n in ps.BIG_CELLS) == 5 * 390


@pytest.mark.parametrize('name', ['baseline', 'short_off1_half2', 'model_1.4_half1.4', 'width_0.5_per1_free'])
def test_a_cell_written_reads_back_through_cclread_as_drawn(tmp_path, name):
    index = list(GRID).index(name)
    truth = ps.write(str(tmp_path), name, GRID[name], index)
    folder = tmp_path / name
    assert json.loads((folder / 'truth.json').read_text()) == json.loads(json.dumps(truth))
    ccl = cclRead.readPointFile(str(folder / ps.fileName(index)))
    assert ccl.notes == [] and len(ccl.scans) == len(truth['scans']) == (390 if name in ps.BIG_CELLS else 150)
    assert ccl.mode == 'nb'
    for row, scan in zip(truth['scans'], ccl.scans):
        assert np.array_equal(scan.counts, row['counts']) and scan.motor == 'om'
        assert scan.monitor == row['monitor'] and scan.angles['gamma'] == ps.GAMMA and scan.angles['nu'] == row['nu']
        np.testing.assert_allclose(scan.x, ps.points(row), rtol=0, atol=1e-6)
        assert np.array_equal(row['counts'], ps.draw(row))
    dats = sorted(p.name for p in folder.iterdir() if p.suffix == '.dat')
    if name in ps.DAT_CELLS:
        assert len(dats) == len(truth['scans'])
        for row in truth['scans'][::37]:
            dat = cclRead.readPointFile(str(folder / row['dat']))
            scan = dat.scans[0]
            assert dat.notes == [] and np.array_equal(scan.counts, row['counts']) and scan.monitor == row['monitor']
            np.testing.assert_allclose(scan.x, ps.points(row), rtol=0, atol=1e-6)
            assert scan.motor == 'om' and scan.angles['gamma'] == ps.GAMMA and scan.angles['nu'] == row['nu']
    else:
        assert dats == []


def test_the_baseline_is_14_sigma_long_and_the_short_axis_has_a_scan_of_8_sigma():
    # cclFit flags a fit range shorter than 13 model sigma noRoomForBroad: the baseline is longer, short_off0_half4 not
    for s in ps.specs('baseline', GRID['baseline'])[::7]:
        assert abs(s['step'] * (s['points'] - 1) / s['sigmaModel'] - 14.0) < 1e-9
    s = ps.specs('short_off0_half4', GRID['short_off0_half4'])[0]
    assert abs(s['step'] * (s['points'] - 1) / s['sigmaModel'] - 8.0) < 1e-9


def test_the_names_are_made_up():
    assert ps.fileName(3) == 'zebra2026n900003.ccl' and ps.fileName(3, '_007', '.dat') == 'zebra2026n900003_007.dat'


CELL = 'width_0.5_per1_free'


def _scan(tmp_path, cls, index):
    grid = ps.cells()
    truth = ps.write(str(tmp_path), CELL, grid[CELL], list(grid).index(CELL))
    rows = truth['scans']
    i = next(k for k, r in enumerate(rows) if r['cls'] == cls and r['index'] == index)
    scans = cclRead.readPointFile(os.path.join(str(tmp_path), CELL, rows[i]['ccl'])).scans
    return rows[i], scans[i]


@pytest.mark.parametrize('cls,index,seed', [('absent', 4, 918845273), ('weak', 29, None)])
@pytest.mark.parametrize('weights', ['Poisson', 'as pyzebra'])
def test_a_function_with_no_width_model_is_flagged_or_within_five_errors_of_the_truth(tmp_path, cls, index, seed,
                                                                                       weights):
    row, scan = _scan(tmp_path, cls, index)
    if seed is not None:
        assert row['seed'] == seed
    width = dict(ps.WIDTH, use=False, auto=True)
    fit = runsim.fitEvery([scan], width, weights)[0]
    error = 'counted' if weights == 'Poisson' else 'as pyzebra'
    value, sigma = cclFit.intensity(scan, fit, 'Function', False, error, cclRead.MONITOR)
    flagged = runsim.flags(fit, 'Function')
    print(cls, index, weights, 'I', value, 'sigma', sigma, 'fitted sigma', fit.values.get('sigma'), 'flags', flagged)
    assert flagged or abs(value - row['truth']) <= 5 * sigma


def test_the_error_of_a_free_function_is_not_below_the_counting_error_of_one_point(tmp_path):
    """A peak narrower than half a step is sampled by one point at most; its area cannot be known better than the
    counts of one point allow (sqrt of the counts there, times the step, per the monitor)."""
    row, scan = _scan(tmp_path, 'absent', 4)
    fit = runsim.fitEvery([scan], dict(ps.WIDTH, use=False, auto=True), 'Poisson')[0]
    value, sigma = cclFit.intensity(scan, fit, 'Function', False, 'counted', cclRead.MONITOR)
    counts = np.asarray(row['counts'], float)
    least = np.sqrt(max(counts.min(), 1.0)) * row['step'] * cclRead.MONITOR / row['monitor']
    assert runsim.flags(fit, 'Function') or sigma >= least


#: the band of pull_rms (Fit all, Poisson) of the grid's clean cells: baseline, statistics, width with the model given,
#: background level (31 cells; Area 0.887 to 1.176, Function 0.892 to 1.126)
PULL_RMS_BAND = (0.85, 1.20)


def test_SLOW_the_baseline_cell_end_to_end_gives_the_truth_within_3_standard_errors_and_no_silent_spike(tmp_path):
    """SLOW, about 100 s: the baseline cell (40 strong, 160 medium, 160 weak, 30 absent scans) written, read and fitted as
    the tab's Fit all (runsim.runCell). Area and Function: the median I/Itrue of each class within 3 standard errors of
    the median of 1, pull_rms in the band of the grid's clean cells, and no result unflagged with |pull| > 100."""
    grid = ps.cells()
    result = runsim.runCell(str(tmp_path), 'baseline', grid['baseline'], list(grid).index('baseline'))
    assert [s['cls'] for s in result['scans']].count('medium') == 160
    for method in ('Area', 'Function'):
        m = metrics.metrics(result['scans'], 'Fit all', method)
        for cls in metrics.CLASSES:
            off = (m['ratio_median_' + cls] - 1.0) / m['ratio_median_se_' + cls]
            print(method, cls, m['ratio_median_' + cls], '%+.2f se' % off)
            assert abs(off) <= 3.0
        print(method, 'pull_rms', m['pull_rms'])
        assert PULL_RMS_BAND[0] <= m['pull_rms'] <= PULL_RMS_BAND[1]
        for s in result['scans']:
            r = s['rows']['Fit all'][method]
            if not r['refused'] and not metrics.flaggedOf(r):
                assert abs((r['I'] - s['truth']) / r['sigma']) <= 100
