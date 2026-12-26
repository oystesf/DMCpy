# SPDX-License-Identifier: GPL-3.0-or-later
"""The Area of a scan whose width is held at the model (a short scan):
it counts only the part of the peak inside the scan, so it is divided by the share of the model Gaussian (fitted
centre, held sigma) inside what Area sums ('tail-corrected'); its width part from the refits at sigma x (1 -+ delta),
each corrected with its own share. Counted errors only; Function, 'as pyzebra' and scans not held as before; the
setting 'raw in-range Area' gives the Area as before. Checked against expected counts and Poisson draws of peaks whose
true width scatters about the model (truth: the whole peak)."""
import numpy as np
import pytest
from scipy.stats import norm

from DMCpyZEBRA import cclFit

from cclTab import window  # noqa: F401  (window: the fixture)
from cclWidth import W, gaussian, made, quiet

STEP = 0.03


def grid(points):
    return STEP * (np.arange(points) - points // 2)


def held(points=15, area=600.0, sigma=0.15, centre=0.0, level=20.0, counts=None):
    x = grid(points)
    c = level + gaussian(x, area, centre, sigma) if counts is None else counts
    scan = made(c, x[0], STEP)
    fit = quiet(cclFit.fitScan, scan, width=W)
    assert fit.widthModel['held'] and fit.heldSpread
    return x, scan, fit


def share(x, centre, sigma):
    return norm.cdf((x[-1] - centre) / sigma) - norm.cdf((x[0] - centre) / sigma)


def test_the_area_of_a_held_scan_is_that_of_the_whole_peak():
    # expected counts, 15 points (+- 1.4 sigma): the in-range Area is the whole peak times its share in the scan;
    # tail-corrected it is the whole peak
    x, scan, fit = held()
    raw, _, _ = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0, rawArea=True)
    value, counting, width = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0)
    f = share(x, fit.values['centre'], fit.values['sigma'])
    assert abs(cclFit.tailShare(scan, fit) / f - 1) < 1e-12 and 0.8 < f < 0.86
    assert abs(raw / (600.0 * share(x, 0.0, 0.15)) - 1) < 0.01 and abs(value / 600.0 - 1) < 0.01
    assert abs(value - raw / f) < 1e-9 * value and counting > 0 and width > 0
    assert cclFit.tailCorrected(fit, 'Area', 'counted', False)


def test_its_width_part_is_from_the_refits_each_corrected_with_its_own_share():
    x, scan, fit = held(points=11)
    alternatives = [cclFit.intensityParts(scan, f, 'Area', False, 'counted', 1000.0, rawArea=True)[0] /
                    share(x, f.values['centre'], f.values['sigma']) for f in fit.heldSpread['fits']]
    _, _, width = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0)
    assert abs(width / (abs(alternatives[1] - alternatives[0]) / 2) - 1) < 1e-9


def test_raw_area_function_as_pyzebra_and_scans_not_held_are_as_before():
    x, scan, fit = held()
    for method, error in (('Function', 'counted'), ('Area', 'as pyzebra'), ('Function', 'as pyzebra')):
        assert not cclFit.tailCorrected(fit, method, error, False)
        assert cclFit.intensityParts(scan, fit, method, False, error, 1000.0) == \
            cclFit.intensityParts(scan, fit, method, False, error, 1000.0, rawArea=True)
    assert not cclFit.tailCorrected(fit, 'Area', 'counted', True)
    long = made(20.0 + gaussian(grid(81), 600.0, 0.0, 0.15), grid(81)[0], STEP)
    fit = quiet(cclFit.fitScan, long, width=W)
    assert not fit.heldSpread and not cclFit.tailCorrected(fit, 'Area', 'counted', False)
    assert cclFit.intensityParts(long, fit, 'Area', True, 'counted') == \
        cclFit.intensityParts(long, fit, 'Area', True, 'counted', rawArea=True)


def coverage(scatter, area, points, n, seed):
    """Poisson draws of a peak of true sigma 0.15 x exp(scatter N(0,1)) and centre 0.01 N(0,1) on 20 counts: the
    median of corrected Area over the whole peak and the share within one total sigma of it."""
    rng = np.random.default_rng(seed)
    x, ratio, inside = grid(points), [], 0
    for _ in range(n):
        sigma, centre = 0.15 * np.exp(scatter * rng.standard_normal()), 0.01 * rng.standard_normal()
        scan = made(rng.poisson(20.0 + gaussian(x, area, centre, sigma)).astype(float), x[0], STEP)
        fit = quiet(cclFit.fitScan, scan, width=W)
        value, error = cclFit.intensity(scan, fit, 'Area', False, 'counted', 1000.0)
        ratio.append(value / area)
        inside += abs(value - area) < error
    return float(np.median(ratio)), inside / float(n)


@pytest.mark.parametrize('area', [150.0, 600.0, 3000.0])
# 11 and 15 points: 9 (+- 0.12) hold 0.58 of the peak, under cclFit.MIN_COVER, and give no Area (test/cclCover.py)
@pytest.mark.parametrize('points', [11, 15])
def test_held_scans_cover_the_whole_peak_at_7_percent_scatter(area, points):
    median, covered = coverage(0.07, area, points, 150, 5291 + points + int(area))
    assert abs(median - 1) < 0.03 and 0.6 < covered < 0.9, (median, covered)


@pytest.mark.parametrize('scatter', [0.03, 0.15])
@pytest.mark.parametrize('points', [11, 15])
def test_held_scans_at_3_and_15_percent_scatter(scatter, points):
    # the median holds whatever the scatter; the coverage does not (delta is 7 % whatever the true scatter): more
    # than 0.68 at 3 %, less at 15 %
    median, covered = coverage(scatter, 600.0, points, 150, 5391 + points)
    assert abs(median - 1) < 0.03, (median, covered)


def test_the_tab_marks_tail_corrected_scans_and_the_settings_give_the_raw_area(window, tmp_path):
    from cclTab import dmc_gui
    from cclWidthTab import scanFile
    from DMCpyZEBRA import pointWidth
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    gui = dmc_gui()
    tab = window.pointTab
    assert pointModel.DEFAULTS['rawArea'] is False
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    try:
        boxes = {b.text(): b for b in dialog.findChildren(gui.QtWidgets.QCheckBox)}
        assert 'raw in-range Area' in boxes and not boxes['raw in-range Area'].isChecked()
        assert dialog.values()['rawArea'] is False
    finally:
        dialog.close()
    s = pointWidth.sigma(-10.0, 30.0, tab.opts['width'])
    x = 0.1 * (np.arange(21) - 10)
    tab.openFiles([scanFile(tmp_path, 12.0 + 600.0 / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x + 0.6) / s) ** 2))])
    tab.table.item(1, 0).setCheckState(gui.QtCore.Qt.Unchecked)
    tab.setOptions(fitFrom='-10.95', fitTo='-9.85', width=dict(tab.opts['width'], auto=False))
    tab.fitTicked()
    scan, fit = tab.scans[0], tab.fits[0]
    assert fit.heldSpread and cclFit.tailShare(scan, fit) < 0.95
    corrected = cclFit.intensity(scan, fit, monitor=tab.opts['monitor'], **tab.options())
    raw = cclFit.intensity(scan, fit, monitor=tab.opts['monitor'], **dict(tab.options(), rawArea=True))
    assert corrected[0] > raw[0] * 1.05
    assert 'tail-corrected' in tab.table.item(0, 14).text()
    assert abs(float(tab.table.item(0, 15).text()) - corrected[0]) < 0.01
    tab.table.selectRow(0)
    assert 'tail-corrected' in tab.reportText.toPlainText() and pointModel.TAIL_WORDS in tab.exportNote()
    tab.setOptions(rawArea=True)
    assert 'tail-corrected' not in tab.table.item(0, 14).text() and pointModel.TAIL_WORDS not in tab.exportNote()
    assert abs(float(tab.table.item(0, 15).text()) - raw[0]) < 0.01
    blob = window.configDict()
    tab.setOptions(rawArea=False)
    window.applyConfig(blob)
    assert tab.opts['rawArea'] is True
    tab.setOptions(rawArea=False)
    tab.functionRadio.setChecked(True)
    assert 'tail-corrected' not in tab.table.item(0, 14).text()
