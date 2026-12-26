# SPDX-License-Identifier: GPL-3.0-or-later
"""One scan of the Point detector tab set by hand (the settings of one peak changed by itself): its fit range, centre, width (held, or free of the width
model), flat or sloped background and points left out, kept per scan (file and scan number), shown in the fit column
and the note of the export, and never a reason to untick a row. Against peaks made up here (forward model)."""
import json
import os
import tempfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from cclRead import write  # noqa: E402
from cclTab import PEAK, dmc_gui, peakFile, window  # noqa: E402,F401  (window: the fixture)
from cclWidth import gaussian, made  # noqa: E402
from DMCpyZEBRA import cclFit, cclRead, pointWidth  # noqa: E402

X = 0.1 * (np.arange(21) - 10)
AREA, SIGMA, LEVEL = 30.0, 0.15, 12.0             # counts x degrees, degrees, counts per point (monitor 1000)
TRUE = AREA * cclRead.MONITOR / 1000.0           # the area per the monitor of the fits


def pointHand():
    return pytest.importorskip('DMCpyZEBRA.gui.pointHand')


def base(**change):
    b = dict(monitor=cclRead.MONITOR, fitFrom=None, fitTo=None, settings=cclFit.defaults(), peaks=['Gaussian'],
             weights=None, width=dict(pointWidth.DEFAULT), neighbours=None)
    b.update(change)
    return b


def handFit(scan, entry, **change):
    return pointHand().handFit(scan, entry, **base(**change))


def function(scan, fit):
    return cclFit.intensity(scan, fit, 'Function', False)[0]


def test_a_point_left_out_by_hand_is_not_fitted_and_not_summed():
    counts = LEVEL + gaussian(X, AREA, 0.0, SIGMA)
    counts[3] += 400.0                                              # a spike far from the peak
    scan = made(counts, X[0], 0.1, nu=-10.0, gamma=30.0)
    fit, fitted = handFit(scan, {'dropped': [X[3]]})
    assert fitted.points == 20 and not np.any(np.isclose(fitted.x, X[3])) and scan.points == 21
    assert abs(function(fitted, fit) - TRUE) < 1e-3 * TRUE
    area = cclFit.intensity(fitted, fit, 'Area', False)[0]
    assert abs(area - TRUE) < 0.02 * TRUE                           # Simpson's sum of the points kept
    plain, same = handFit(scan, {})
    assert same is scan and abs(cclFit.intensity(scan, plain, 'Area', False)[0] - TRUE) > 0.2 * TRUE


def test_centre_and_width_held_by_hand():
    scan = made(LEVEL + gaussian(X, AREA, 0.0, SIGMA), X[0], 0.1, nu=-10.0, gamma=30.0)
    fit, _ = handFit(scan, {'sigma': SIGMA})
    assert fit.values['sigma'] == SIGMA and fit.widthModel is None and abs(function(scan, fit) - TRUE) < 1e-3 * TRUE
    fit, _ = handFit(scan, {'centre': 0.05})
    assert fit.values['centre'] == 0.05 and fit.widthModel is not None, 'a centre by hand keeps the width model'
    fit, _ = handFit(scan, {'free': True})
    assert fit.widthModel is None and abs(fit.values['sigma'] - SIGMA) < 1e-4


def test_a_centre_held_keeps_the_width_model_in_the_fit():
    # cclFit itself: a centre fixed in the settings no longer switches the width model off
    scan = made(LEVEL + gaussian(X, AREA, 0.02, 0.37), X[0], 0.1, nu=-10.0, gamma=30.0)
    settings = dict(cclFit.defaults(), centre=dict(value=0.02, vary=False, min=None, max=None))
    fit = cclFit.fitScan(scan, settings=settings, width=pointWidth.DEFAULT)
    assert fit.widthModel is not None and fit.values['centre'] == 0.02 and abs(function(scan, fit) - TRUE) < 1e-3 * TRUE


def test_a_sloped_background_and_a_fit_range_by_hand():
    counts = LEVEL + 5.0 * X + gaussian(X, AREA, 0.0, SIGMA)
    scan = made(counts, X[0], 0.1, nu=-10.0, gamma=30.0)
    flat, _ = handFit(scan, {'background': 'flat'})
    sloped, _ = handFit(scan, {'background': 'sloped'})
    assert 'slope' in sloped.varied and 'slope' not in flat.varied
    assert abs(function(scan, sloped) - TRUE) < 1e-3 * TRUE
    fit, _ = handFit(scan, {'fitFrom': -0.55, 'fitTo': 0.75})
    assert fit.points == 13 and fit.fitFrom >= -0.55 and fit.fitTo <= 0.75


def test_the_entries_kept_and_broken_ones_left_out():
    hand = pointHand()
    scan = made(np.ones(21), X[0], 0.1)
    scan.source.name = 'zebra2026n000009.ccl'
    assert hand.key(scan) == 'zebra2026n000009.ccl#0'
    good = {'fitFrom': -0.5, 'fitTo': 0.5, 'centre': 0.1, 'sigma': 0.2, 'free': True, 'background': 'sloped',
            'dropped': [0.3, -0.7]}
    blob = json.loads(json.dumps({'a.ccl#1': good, 'b.ccl#2': {'sigma': 'x'}, 'c.ccl#3': {'background': 'tilted'},
                                  'd.ccl#4': {'sigma': -1.0}, 'e.ccl#5': 7, 'f.ccl#6': {}}))
    assert hand.asByHand(blob) == {'a.ccl#1': good}
    assert hand.asByHand(None) == {} and hand.asByHand([1, 2]) == {}
    text = hand.entryText(good)
    assert all(word in text for word in ('fit range -0.5 to 0.5', 'centre 0.1', 'sigma 0.2', 'sloped', '0.3', '-0.7'))


def test_the_pop_up_previews_applies_and_resets_one_scan(window, tmp_path):
    gui, hand = dmc_gui(), pointHand()
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    tab.fitTicked()
    before = tab.table.item(0, 14).text()
    tab.table.selectRow(0)
    dialog = tab.openByHand()
    try:
        assert isinstance(dialog, hand.ByHandDialog) and dialog.findChildren(gui.QtWidgets.QComboBox) == []
        assert dialog.windowTitle().startswith('(-1 0 0)  zebra2026n000009.ccl scan 0')
        assert [b.text() for b in dialog.findChildren(gui.QtWidgets.QPushButton)] == [
            'Preview', 'Apply', 'Reset this scan', 'Cancel']
        assert dialog.edits['centre'].text() == '' and float(dialog.edits['centre'].placeholderText()) == \
            pytest.approx(tab.fits[0].values['centre'], abs=1e-3)
        assert dialog.edits['sigma'].placeholderText() != '' and not dialog.resetButton.isEnabled()
        dialog.edits['sigma'].setText('0.15')
        dialog.preview()
        assert dialog.after is not None and dialog.after.values['sigma'] == SIGMA and tab.byHand == {}
        assert 'before:' in dialog.numbers.text() and 'after:' in dialog.numbers.text()
        dialog.toggle(X[2] - 10.0)                                   # a click on the third point (scan at omega -10)
        assert dialog.dropped == [pytest.approx(-10.8)] and '-10.8' in dialog.droppedLabel.text()
        dialog.toggle(X[2] - 10.0)
        assert dialog.dropped == []
        dialog.edits['sigma'].setText('-1')
        assert dialog.apply() is False and tab.byHand == {}          # not a width: said, nothing kept
        dialog.edits['sigma'].setText('0.15')
        dialog.apply()
    finally:
        dialog.close()
    key = 'zebra2026n000009.ccl#0'
    assert tab.byHand == {key: {'sigma': SIGMA}} and tab.fits[0].values['sigma'] == SIGMA
    assert tab.table.item(0, 14).text() == before + ', by hand' and tab.scans[0].export
    assert 'set by hand: sigma 0.15' in tab.exportNote()
    tab.table.selectRow(0)
    assert 'set by hand: sigma 0.15' in tab.reportText.toPlainText()
    tab.fitTicked()                                                  # kept through a new fit of all
    assert tab.fits[0].values['sigma'] == SIGMA and tab.table.item(1, 14).text() == before
    blob = window.configDict()
    json.dumps(blob)
    tab.byHand = {}
    window.applyConfig(blob)
    assert tab.byHand == {key: {'sigma': SIGMA}}
    dialog = tab.openByHand()
    try:
        assert dialog.edits['sigma'].text() == '0.15' and dialog.resetButton.isEnabled()
        dialog.reset()
    finally:
        dialog.close()
    assert tab.byHand == {} and tab.table.item(0, 14).text() == before and 'sigma' in tab.fits[0].varied


def test_by_hand_alone_does_not_untick_and_a_right_click_opens_it(window, tmp_path):
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    tab.byHand = {'zebra2026n000009.ccl#1': {'background': 'sloped'}}
    tab.fitTicked()
    assert tab.scans[1].export and tab.table.item(1, 14).text().endswith(', by hand')
    assert 'slope' in tab.fits[1].varied and 'slope' not in tab.fits[0].varied
    rect = tab.table.visualItemRect(tab.table.item(1, 2))
    tab._rightClick(rect.center())
    try:
        assert tab.byHandDialog is not None and tab.byHandDialog.isVisible() and tab.selectedRow() == 1
        assert tab.byHandDialog.slopedRadio.isChecked()
    finally:
        tab.byHandDialog.close()


def test_compare_and_parameter_study_say_that_they_do_not_use_what_is_set_by_hand(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    for page in (tab.comparePage, tab.paramPage):
        assert page.handLabel.text() == pointModel.HAND_NOTE and 'set by hand' in pointModel.HAND_NOTE
