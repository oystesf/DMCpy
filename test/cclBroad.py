# SPDX-License-Identifier: GPL-3.0-or-later
"""A narrow peak on a broad hump: the default fit stays one peak with the hump in
the background and flags 'broad component' when a narrow + broad pair fits clearly better; the peak kind 'narrow +
broad' fits both, its intensity the narrow part and the broad part reported beside it. Checked against forward models:
expected counts, and Poisson draws for the rates and the errors."""
import numpy as np
import pytest

from DMCpyZEBRA import cclFit

from cclTab import window  # noqa: F401  (window: the fixture)
from cclWidth import W, gaussian, made, quiet

NB = cclFit.NARROW_BROAD
X = 0.03 * np.arange(-100, 101)          # +- 3 degrees in 0.03
NARROW, BROAD = (600.0, 0.0, 0.15), (3000.0, 0.1, 0.9)


def hump(narrow=NARROW, broad=BROAD, level=20.0, x=X):
    return level + gaussian(x, *narrow) + gaussian(x, *broad)


def inRange(area, centre, sigma, x=X):
    from scipy.stats import norm
    return area * (norm.cdf((x[-1] - centre) / sigma) - norm.cdf((x[0] - centre) / sigma))


def test_the_pair_fits_a_narrow_peak_on_a_hump_and_gives_the_narrow_part():
    # expected counts: the pair finds both parts; Function is the narrow area, Area the counts above the background and
    # the broad part; the broad part is given beside it (its area, or its integral over the scan for Area)
    scan = made(hump(), X[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, peaks=(NB,), width=W)
    assert fit.success and fit.broad['used'], fit.broad
    v = fit.values                                      # the fit is per monitor 100 000, the counts per 1000
    assert abs(v['amplitude'] / 60000.0 - 1) < 0.02 and abs(v['sigma'] / 0.15 - 1) < 0.02
    assert abs(v['broad'] / 300000.0 - 1) < 0.02 and abs(v['ratio'] * v['sigma'] / 0.9 - 1) < 0.02
    for method, narrow, broad in (('Function', 600.0, 3000.0),
                                  ('Area', inRange(*NARROW), inRange(*BROAD))):
        value, error = cclFit.intensity(scan, fit, method, False, 'counted', 1000.0)
        assert abs(value / narrow - 1) < 0.02 and error > 0, (method, value)
        part, partError = cclFit.broadIntensity(scan, fit, method, False, 1000.0)
        assert abs(part / broad - 1) < 0.02 and partError > 0, (method, part)


def test_the_default_fit_flags_a_broad_component_and_keeps_its_numbers():
    # one Gaussian as before (the hump in the background is what the fit of one peak does with it), flagged
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    scan = made(hump(), X[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, width=W, broadTest=True)
    assert fit.peaks == ('Gaussian',) and fit.broadUnder and fit.broadUnder['gain'] > cclFit.BROAD_GAIN
    assert 'broad component' in pointModel.fitCell(fit) and cclFit.BROAD_TEXT in fit.report()
    plain = made(20.0 + gaussian(X, *NARROW), X[0], 0.03)
    fit = quiet(cclFit.fitScan, plain, width=W, broadTest=True)
    assert not fit.broadUnder and 'broad component' not in pointModel.fitCell(fit)
    fit = quiet(cclFit.fitScan, plain, broadTest=True)                  # without the width model too
    assert not fit.broadUnder


def test_the_pair_asked_of_a_plain_peak_gives_the_gaussian_and_says_why():
    scan = made(20.0 + gaussian(X, *NARROW), X[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, peaks=(NB,), width=W)
    assert fit.peaks == ('Gaussian',) and not fit.broad['used'] and fit.broad['why']
    assert cclFit.broadIntensity(scan, fit, 'Area', False, 1000.0) == (0.0, 0.0)


def test_a_plain_peak_is_rarely_flagged_and_a_hump_nearly_always():
    # Poisson draws: 150 plain peaks (strong and weak) flag 'broad component' in at most 3 %; 60 narrow peaks on the
    # hump in at least 90 %
    rng = np.random.default_rng(2902)
    flagged = 0
    for i in range(150):
        area = 3000.0 if i % 2 else 300.0
        scan = made(rng.poisson(20.0 + gaussian(X, area, 0.0, 0.15)).astype(float), X[0], 0.03)
        flagged += bool(quiet(cclFit.fitScan, scan, width=W, broadTest=True).broadUnder)
    assert flagged <= 0.03 * 150, flagged
    found = sum(bool(quiet(cclFit.fitScan, made(rng.poisson(hump()).astype(float), X[0], 0.03), width=W,
                           broadTest=True).broadUnder)
                for _ in range(60))
    assert found >= 0.9 * 60, found


def test_the_error_of_the_narrow_part_follows_its_scatter():
    # Poisson draws of the hump fitted as a pair: the narrow Area scatters about its true value as its error says
    rng = np.random.default_rng(2903)
    true, pulls = inRange(*NARROW), []
    for _ in range(120):
        scan = made(rng.poisson(hump()).astype(float), X[0], 0.03)
        fit = quiet(cclFit.fitScan, scan, peaks=(NB,), width=W)
        if fit.broad['used']:
            value, error = cclFit.intensity(scan, fit, 'Area', False, 'counted', 1000.0)
            pulls.append((value - true) / error)
    assert len(pulls) >= 110
    assert abs(np.mean(pulls)) < 0.3 and 0.8 < np.std(pulls) < 1.25, (np.mean(pulls), np.std(pulls))


TAB_X = 0.1 * (np.arange(21) - 10)          # the scans of cclTab's PEAK file, about omega -10 and 10


def tabHump():
    return 12.0 + gaussian(TAB_X, 100.0, 0.0, 0.08) + gaussian(TAB_X, 600.0, 0.05, 0.4)


def test_the_settings_offer_the_pair_and_the_tab_reports_its_broad_part(window, tmp_path):
    from cclWidthTab import scanFile
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')

    editor = pointModel.ModelEditor(['Gaussian'], cclFit.defaults())
    assert NB in editor.addButtons and 'narrow peak on a broad hump' in editor.addButtons[NB].toolTip()
    tab = window.pointTab
    tab.openFiles([scanFile(tmp_path, tabHump())])
    tab.setOptions(peaks=[NB])
    tab.fitTicked()
    fit, scan = tab.fits[0], tab.scans[0]
    assert fit.broad['used']
    o = tab.options()
    part = cclFit.broadIntensity(scan, fit, o['method'], o['lorentzCorrection'], tab.opts['monitor'])
    assert part[0] > 0 and part[1] > 0
    tab.table.selectRow(0)
    assert '  broad part beside it: %.6g +- %.3g' % part in tab.reportText.toPlainText()
    note = tab.exportNote()
    assert pointModel.BROAD_USED_WORDS in note and 'broad part %.6g +- %.3g' % part in note


def test_the_default_fit_on_the_tab_flags_the_broad_component(window, tmp_path):
    from cclWidthTab import scanFile
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    tab.openFiles([scanFile(tmp_path, tabHump())])
    tab.fitTicked()
    assert tab.fits[0].peaks == ('Gaussian',) and tab.fits[0].broadUnder
    assert 'broad component' in tab.table.item(0, 14).text()
    assert pointModel.BROAD_WORDS in tab.exportNote()


def test_the_pop_up_fits_one_scan_as_the_pair(window, tmp_path):
    from cclWidthTab import scanFile
    hand = pytest.importorskip('DMCpyZEBRA.gui.pointHand')
    tab = window.pointTab
    tab.openFiles([scanFile(tmp_path, tabHump())])
    tab.fitTicked()
    tab.table.selectRow(0)
    dialog = tab.openByHand()
    try:
        assert not dialog.broadBox.isChecked()
        dialog.broadBox.setChecked(True)
        dialog.apply()
    finally:
        dialog.close()
    assert tab.byHand == {'zebra2026n000011.ccl#0': {'broad': True}}
    assert tab.fits[0].broad['used'] and not tab.fits[1].broad
    assert 'narrow + broad' in hand.entryText(tab.byHand['zebra2026n000011.ccl#0'])
    assert 'narrow + broad' in tab.exportNote() and 'broad part beside it' in (
        tab.table.selectRow(0) or tab.reportText.toPlainText())


def test_the_derivatives_of_the_pair_are_those_of_its_curve():
    # the fit of the pair uses them: against central differences of the curve itself
    v = dict(slope=0.3, intercept=20.0, amplitude=600.0, centre=0.02, sigma=0.15, broad=3000.0, centreB=0.1, ratio=6.0)
    names = list(v)
    analytic = cclFit._pairDerivatives(v, names, X)
    for i, name in enumerate(names):
        h = 1e-6 * max(abs(v[name]), 1e-3)
        up, down = dict(v, **{name: v[name] + h}), dict(v, **{name: v[name] - h})
        numeric = (cclFit.evaluate(up, (NB,), X) - cclFit.evaluate(down, (NB,), X)) / (2 * h)
        assert np.allclose(analytic[:, i], numeric, rtol=1e-5, atol=1e-6 * np.abs(numeric).max()), name


def test_the_quick_test_stops_no_pair_the_full_test_keeps():
    # Poisson draws of weak humps beside and under peaks of three strengths, near the gain the flag asks for: every
    # pair the full test (_broadPair) keeps passes the quick one; plain peaks mostly stop at the quick one
    rng = np.random.default_rng(2904)
    kept = passed = 0
    for _ in range(80):
        broad = (rng.uniform(3.0, 40.0), rng.uniform(0.0, 0.8), rng.uniform(0.45, 0.9))
        counts = 20.0 + gaussian(X, rng.choice([300.0, 1000.0, 3000.0]), 0.0, 0.15) + gaussian(X, *broad)
        scan = made(rng.poisson(counts).astype(float), X[0], 0.03)
        fit = quiet(cclFit.fitScan, scan, width=W)
        if not fit.success or fit.warnings:
            continue
        if quiet(cclFit._broadPair, scan, fit.monitor, None, None, fit, None)[1]['used']:
            kept += 1
            passed += cclFit._broadHint(scan, fit.monitor, fit) > cclFit.BROAD_HINT
    assert kept >= 30 and passed == kept, (kept, passed)
    stopped = 0
    for _ in range(40):
        scan = made(rng.poisson(20.0 + gaussian(X, 1000.0, 0.0, 0.15)).astype(float), X[0], 0.03)
        fit = quiet(cclFit.fitScan, scan, width=W)
        stopped += not cclFit._broadHint(scan, fit.monitor, fit) > cclFit.BROAD_HINT
    assert stopped >= 24, stopped                                   # most: the full test is the cost


def pseudoVoigt(x, area, centre, fwhm, fraction):
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    g = np.exp(-0.5 * ((x - centre) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    lorentz = (fwhm / 2.0) / np.pi / ((x - centre) ** 2 + (fwhm / 2.0) ** 2)
    return area * ((1.0 - fraction) * g + fraction * lorentz)


@pytest.mark.parametrize('shape', ['tails', 'shoulder'])
def test_a_peak_with_its_own_tails_or_a_shoulder_is_no_broad_component(shape):
    # expected counts of a strong peak whose shape is not a Gaussian: Lorentzian tails (one pseudo-Voigt fits it), or
    # a shoulder (the pair can fit it only with its broad part at the least width): no flag, and the pair asked says why
    if shape == 'tails':
        counts = 20.0 + pseudoVoigt(X, 3000.0, 0.0, 0.35, 0.5)
    else:
        counts = 20.0 + gaussian(X, 2400.0, 0.0, 0.15) + gaussian(X, 600.0, 0.12, 0.2)
    scan = made(counts, X[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, width=W, broadTest=True)
    assert fit.success and not fit.broadUnder
    pair = quiet(cclFit.fitScan, scan, peaks=(NB,), width=W)
    assert not pair.broad['used'] and pair.peaks == ('Gaussian',)
    assert ('pseudo-Voigt' in pair.broad['why']) if shape == 'tails' else ('least width' in pair.broad['why']), \
        pair.broad['why']


def test_the_broad_test_is_asked_for_by_the_window_only():
    # the pair fit costs: fitScan tests for a broad component only with broadTest (the tab and the pop-up ask for it)
    scan = made(hump(), X[0], 0.03)
    assert not quiet(cclFit.fitScan, scan, width=W).broadUnder
    assert quiet(cclFit.fitScan, scan, width=W, broadTest=True).broadUnder


def sloping(x=X):
    # a background falling from about 36 to 14 counts across the scan, nearly a line: an error function of width 2.5
    from scipy.special import erf
    return 25.0 - 15.0 * erf(x / 2.5)


@pytest.mark.parametrize('background', ['line', 'nearly a line'])
def test_a_peak_on_a_sloped_background_is_no_broad_component(background):
    # expected counts of a strong Gaussian, no hump, on a background falling from 40 to 10 counts across the scan as a
    # line, or nearly a line: the pair beats the Gaussian on a flat background (by about 700 nearly a line) but not one
    # on a sloped background, so no flag
    level = 25.0 - 5.0 * X if background == 'line' else sloping()
    scan = made(level + gaussian(X, 3000.0, 0.0, 0.15), X[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, width=W, broadTest=True)
    assert fit.success and not fit.broadUnder


def test_the_pair_asked_of_a_peak_on_a_sloped_background_is_kept_and_says_a_slope_fits_as_well():
    # asked for, the pair is the user's choice: kept, with the note in the report and the fit column
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    scan = made(sloping() + gaussian(X, 3000.0, 0.0, 0.15), X[0], 0.03)
    fit = quiet(cclFit.fitScan, scan, peaks=(NB,), width=W)
    assert fit.broad['used'] and fit.broad['sloped'] <= cclFit.BROAD_GAIN, fit.broad
    assert cclFit.SLOPED_TEXT in fit.report() and cclFit.SLOPED_TEXT in pointModel.fitCell(fit)
    pair = quiet(cclFit.fitScan, made(hump(), X[0], 0.03), peaks=(NB,), width=W)
    assert pair.broad['used'] and 'sloped' not in pair.broad
    assert cclFit.SLOPED_TEXT not in pair.report() and cclFit.SLOPED_TEXT not in pointModel.fitCell(pair)
