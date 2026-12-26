# SPDX-License-Identifier: GPL-3.0-or-later
"""A held scan that covers too little of its peak (a peak that is not measured cannot be
integrated): where less than MIN_COVER (0.6) of the model Gaussian (fitted centre, held
sigma) lies inside what Area sums, the scan gets no tail-corrected Area: Area is not a number, the fit column says
'peak not covered by the scan', and the scan is not written. The raw in-range Area, Function and 'as pyzebra' are as
before. Checked against expected counts whose share inside the scan is known."""
import numpy as np
import pytest

from DMCpyZEBRA import cclFit

from cclTab import window  # noqa: F401  (window: the fixture)
from cclTail import held, share as inside


def test_the_cover_limit_is_six_tenths():
    assert cclFit.MIN_COVER == 0.6 and cclFit.NOT_COVERED_TEXT == 'peak not covered by the scan'


def test_a_held_scan_covering_under_six_tenths_of_its_peak_has_no_area():
    # expected counts, 9 points (+- 0.12), sigma 0.15, the peak at 0.08: 0.57 of it inside the scan
    x, scan, fit = held(points=9, centre=0.08)
    share = cclFit.tailShare(scan, fit)
    assert abs(share - inside(x, fit.values['centre'], fit.values['sigma'])) < 1e-12 and 0.45 < share < 0.6
    assert inside(x, 0.08, 0.15) < 0.6
    assert not cclFit.covered(scan, fit)
    value, counting, width = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0)
    assert np.isnan(value) and np.isnan(counting) and width == 0.0
    assert all(np.isnan(cclFit.intensity(scan, fit, 'Area', True, 'counted', 1000.0)))


def test_a_held_scan_covering_over_six_tenths_is_tail_corrected_as_before():
    # 11 points (+- 0.15), the peak at 0.06: 0.65 of it inside; Area is the whole peak (expected counts, 1 %)
    x, scan, fit = held(points=11, centre=0.06)
    share = cclFit.tailShare(scan, fit)
    assert 0.6 < share < 0.8 and cclFit.covered(scan, fit)
    value, error = cclFit.intensity(scan, fit, 'Area', False, 'counted', 1000.0)
    assert abs(value / 600.0 - 1) < 0.01 and error > 0


def test_the_width_part_of_a_covered_scan_takes_both_refits_whatever_their_share():
    # the cover is decided once, on the scan's own fit: 11 points, the peak at 0.08, 0.62 of it inside; the refit at
    # the wider sigma has under 0.6 inside and still counts (half the spread of the two, each with its own share)
    x, scan, fit = held(points=11, centre=0.08)
    shares = [cclFit.tailShare(scan, f) for f in fit.heldSpread['fits']]
    assert cclFit.covered(scan, fit) and min(shares) < 0.6 < max(shares)
    alternatives = [cclFit.intensityParts(scan, f, 'Area', False, 'counted', 1000.0, rawArea=True)[0] /
                    inside(x, f.values['centre'], f.values['sigma']) for f in fit.heldSpread['fits']]
    value, _, width = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0)
    assert np.isfinite(value) and abs(width / (abs(alternatives[1] - alternatives[0]) / 2) - 1) < 1e-9


def test_raw_area_function_and_as_pyzebra_are_as_before_where_the_peak_is_not_covered():
    # the raw in-range Area is the part of the peak inside the scan (expected counts, 1 %)
    x, scan, fit = held(points=9, centre=0.08)
    raw = cclFit.intensityParts(scan, fit, 'Area', False, 'counted', 1000.0, rawArea=True)
    assert abs(raw[0] / (600.0 * inside(x, 0.08, 0.15)) - 1) < 0.01 and raw[1] > 0
    for method, error in (('Function', 'counted'), ('Area', 'as pyzebra'), ('Function', 'as pyzebra')):
        value = cclFit.intensityParts(scan, fit, method, False, error, 1000.0)
        assert value == cclFit.intensityParts(scan, fit, method, False, error, 1000.0, rawArea=True)
        assert np.isfinite(value[0])


def test_the_tab_says_peak_not_covered_and_writes_no_intensity(window, tmp_path):
    from cclTab import dmc_gui
    from cclWidthTab import scanFile
    from DMCpyZEBRA import pointWidth
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    gui = dmc_gui()
    tab = window.pointTab
    s = pointWidth.sigma(-10.0, 30.0, tab.opts['width'])
    x = 0.1 * (np.arange(21) - 10)
    tab.openFiles([scanFile(tmp_path, 12.0 + 600.0 / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - 0.95) / s) ** 2))])
    tab.table.item(1, 0).setCheckState(gui.QtCore.Qt.Unchecked)
    # the peak 0.05 before the last point; a fit range shorter than 4 model sigma holds the width; the share is that
    # of the whole scan, which Area sums
    tab.setOptions(fitFrom='-9.65', fitTo='-8.95', width=dict(tab.opts['width'], auto=False))
    tab.fitTicked()
    scan, fit = tab.scans[0], tab.fits[0]
    assert fit.heldSpread and cclFit.tailShare(scan, fit) < 0.6
    assert cclFit.NOT_COVERED_TEXT in tab.table.item(0, 14).text()
    assert 'tail-corrected' not in tab.table.item(0, 14).text()
    assert tab.table.item(0, 15).text() == '' and 0 not in tab.intensities
    assert cclFit.NOT_COVERED_TEXT in tab.noIntensity[0]
    tab.table.selectRow(0)
    assert cclFit.NOT_COVERED_TEXT in tab.reportText.toPlainText()
    tab._preview()
    assert cclFit.NOT_COVERED_TEXT in tab.previewText.toPlainText()
    raw = cclFit.intensity(scan, fit, monitor=tab.opts['monitor'], **dict(tab.options(), rawArea=True))
    tab.setOptions(rawArea=True)
    assert cclFit.NOT_COVERED_TEXT not in tab.table.item(0, 14).text() and 0 in tab.intensities
    assert abs(float(tab.table.item(0, 15).text()) - raw[0]) < 0.01
    tab.setOptions(rawArea=False)
    tab.functionRadio.setChecked(True)
    assert cclFit.NOT_COVERED_TEXT not in tab.table.item(0, 14).text() and 0 in tab.intensities
