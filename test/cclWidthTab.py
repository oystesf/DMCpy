# SPDX-License-Identifier: GPL-3.0-or-later
"""The width model on the Point detector tab: its page in the Settings pop-up, the line under the buttons, the saved
settings, the fit column and the note of the export, and the refit of a and b to the strong peaks. On made-up files."""
import json

import numpy as np
import pytest

from cclRead import write
from cclTab import PEAK, dmc_gui, window  # noqa: F401  (window: the fixture)
from DMCpyZEBRA import cclFit, pointWidth


def scanFile(folder, counts, name='zebra2026n000011.ccl'):
    """The two scans of cclTab's PEAK file (nu -10 and 10, gamma 30, steps of 0.1 about omega -10 and 10) with
    these counts."""
    lines = '\n'.join(''.join('%12.5f' % c for c in counts[i:i + 10]) for i in range(0, 21, 10))
    return write(folder, PEAK.format(counts=lines), name)


def test_the_width_page_of_the_settings(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    assert tab.opts['width']['use'] and tab.opts['width']['auto']
    assert (tab.opts['width']['a'], tab.opts['width']['b']) == (pointWidth.DEFAULT['a'], pointWidth.DEFAULT['b'])
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    assert dialog.pages.tabText(2) == 'Peak width'
    assert dialog.widthBox.isChecked() and dialog.autoRadio.isChecked()
    assert pointWidth.DEFAULT['source'] in dialog.widthSource.text()
    assert not dialog.findChildren(dmc_gui().QtWidgets.QComboBox)
    dialog.accept()
    assert dialog.values()['width'] == tab.opts['width']                 # unchanged: the same, with its source
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    dialog.aSpin.setValue(0.25)
    dialog.typedRadio.setChecked(True)
    dialog.accept()
    width = dialog.values()['width']
    assert (width['a'], width['b'], width['auto'], width['source']) == (0.25, round(pointWidth.DEFAULT['b'], 4),
                                                                         False, 'typed')
    tab.setOptions(**dialog.values())
    assert 'width model a 0.25, b ' in tab.summaryLabel.text()
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    dialog.widthBox.setChecked(False)
    dialog.accept()
    tab.setOptions(**dialog.values())
    assert 'no width model' in tab.summaryLabel.text()
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    [b for b in dialog.findChildren(dmc_gui().QtWidgets.QPushButton) if b.text() == 'Defaults'][0].click()
    dialog.accept()
    width = dialog.values()['width']
    assert (width['a'], width['b'], width['use'], width['source']) == (
        pointWidth.DEFAULT['a'], pointWidth.DEFAULT['b'], False, pointWidth.DEFAULT['source'])


def test_the_width_model_is_kept_and_a_broken_one_takes_the_defaults(window):
    tab = window.pointTab
    tab.setOptions(width=dict(pointWidth.DEFAULT, a=0.3, b=0.5, use=False, auto=False, source='typed'))
    blob = window.configDict()
    json.dumps(blob)
    tab.setOptions(width=dict(pointWidth.DEFAULT, auto=True))
    window.applyConfig(blob)
    assert {k: tab.opts['width'][k] for k in ('a', 'b', 'use', 'auto', 'source')} == dict(a=0.3, b=0.5, use=False,
                                                                                           auto=False, source='typed')
    for broken in ('x', None, {'a': -1, 'b': 'many', 'use': 'perhaps'}, {'a': float('nan')}):
        tab.applySettings({'width': broken})
        w = tab.opts['width']
        assert (w['a'], w['b'], w['use'], w['auto']) == (pointWidth.DEFAULT['a'], pointWidth.DEFAULT['b'], True, True)


def test_an_empty_scan_says_no_peak_and_is_exported_with_its_intensity_near_zero(window, tmp_path):
    tab = window.pointTab
    # Poisson counts about 12
    tab.openFiles([scanFile(tmp_path, np.random.default_rng(3).poisson(12.0, 21).astype(float))])
    tab.functionRadio.setChecked(True)
    tab.fitTicked()
    for row in (0, 1):
        assert tab.table.item(row, 14).text() == 'no peak'
        assert tab.fits[row].widthModel['choice'] == 'no peak' and row in tab.exported()
        I, sigma = float(tab.table.item(row, 15).text()), float(tab.table.item(row, 16).text())
        assert sigma > 0 and abs(I) < 3 * sigma
    tab.table.selectRow(0)
    assert 'width model' in tab.reportText.toPlainText() and 'no peak' in tab.reportText.toPlainText()
    assert 'no peak: a Gaussian of the model width at the middle of the scan, of either sign' in tab.exportNote()


def test_a_fit_the_counts_reject_says_bad_fit_in_the_fit_column_the_report_and_the_note(window, tmp_path):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    two = 12.0 + sum(3000.0 / (0.1 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - c) / 0.1) ** 2) for c in (-0.3, 0.3))
    tab.openFiles([scanFile(tmp_path, two)])
    tab.fitTicked()
    for row in (0, 1):
        assert tab.fits[row].badFit and tab.table.item(row, 14).text().endswith(', bad fit')
    tab.table.selectRow(0)
    assert 'bad fit: chi2' in tab.reportText.toPlainText()
    assert pointModel.BAD_FIT_WORDS in tab.exportNote()


def test_a_peak_wider_than_the_scan_holds_is_flagged_in_the_fit_column_the_report_and_the_note(window, tmp_path):
    # expected counts: a level of 60 and a peak of sigma 1.0 (2.7 model sigma) in a scan of 2 deg: the width stays at the
    # upper limit of the model, the background keeps its level, and the row says so
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    tab.openFiles([scanFile(tmp_path, 60.0 + 375.0 / np.sqrt(2 * np.pi) * np.exp(-0.5 * x ** 2))])
    tab.fitTicked()
    for row in (0, 1):
        fit = tab.fits[row]
        assert fit.widthModel['choice'] == 'model' and fit.values['intercept'] > 0.5 * 60.0 * 100.0
        assert tab.table.item(row, 14).text() == 'yes, short scan, width at limit'
    tab.table.selectRow(0)
    assert 'wider than the fit range holds' in tab.reportText.toPlainText()
    note = tab.exportNote()
    assert pointModel.WIDTH_WORDS['shortScan'] in note and pointModel.WIDTH_WORDS['widthAtLimit'] in note


def test_a_scan_shorter_than_4_model_sigma_says_sigma_held_and_no_limits(window, tmp_path):
    # a peak of the model width (nu -10, gamma 30: 0.3726) fitted over 1.2 deg (3.2 model sigma): sigma held at the
    # model, and the report does not also give the limits it was not kept between
    tab = window.pointTab
    s = pointWidth.sigma(-10.0, 30.0, tab.opts['width'])
    x = 0.1 * (np.arange(21) - 10)
    tab.openFiles([scanFile(tmp_path, 12.0 + 60.0 / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / s) ** 2))])
    tab.table.item(1, 0).setCheckState(dmc_gui().QtCore.Qt.Unchecked)
    tab.setOptions(fitFrom='-10.65', fitTo='-9.35', width=dict(tab.opts['width'], auto=False))
    tab.fitTicked()
    fit = tab.fits[0]
    assert fit.widthModel['held'] and fit.values['sigma'] == s and tab.table.item(0, 14).text() == \
        'yes, short scan, tail-corrected'
    tab.table.selectRow(0)
    report = tab.reportText.toPlainText()
    assert 'sigma held at the model value' in report and 'kept between' not in report


def test_without_the_width_model_the_fit_is_as_before(window, tmp_path):
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + 30.0 / (0.3 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.3) ** 2)
    tab.openFiles([scanFile(tmp_path, counts)])
    tab.setOptions(width=dict(tab.opts['width'], use=False))
    tab.fitTicked()
    assert all(tab.fits[r].widthModel is None for r in (0, 1))
    plain = cclFit.fitScan(tab.scans[0])
    assert abs(tab.fits[0].values['sigma'] - plain.values['sigma']) < 1e-12
    assert 'width model' not in tab.exportNote()


def test_the_compare_and_parameter_pages_fit_with_the_width_model(window, tmp_path, monkeypatch):
    from cclCompare import peaks
    from cclParam import twoMotors
    seen, real = [], cclFit.fitScan
    monkeypatch.setattr(cclFit, 'fitScan', lambda *a, **k: seen.append(a[7]) or real(*a, **k))
    page = window.pointTab.comparePage
    peaks(tmp_path, 'zebra2026n000001.ccl', 30.0, T='1.500')
    peaks(tmp_path, 'zebra2026n000002.ccl', 20.0, T='10.000', h='0.500')
    window.filesTab.folderEdit.setText(str(tmp_path))
    window.pointTab.listFolder()
    page.openFile(str(tmp_path / 'zebra2026n000001.ccl'), 0)
    page.openFile(str(tmp_path / 'zebra2026n000002.ccl'), 1)
    page.fitTicked()
    assert len(seen) == 2 and all(w is window.pointTab.opts['width'] for w in seen)
    twoMotors(tmp_path, 'zebra2026n000003.dat', 1.5)
    window.pointTab.listFolder()
    param = window.pointTab.paramPage
    param.fileList.setCurrentRow([param.fileList.item(i).text() for i in range(param.fileList.count())].index(
        'zebra2026n000003.dat'))
    param.openSelected()
    param.fitTicked()
    assert len(seen) == 3 and seen[-1] is window.pointTab.opts['width']


def test_a_and_b_are_refitted_to_the_strong_peaks(window, tmp_path, monkeypatch):
    # 24 strong peaks of sigma sqrt(a^2 + (b sin|nu| / sin gamma)^2) with a = 0.09, b = 0.45 (half the default's,
    # outside its limits of 1.5), at several nu and gamma:
    # the refit finds them, and the scans are fitted again with the new model
    from cclRead import HEADER
    true = {'a': 0.09, 'b': 0.45, 'use': True}
    blocks = []
    for i, (nu, gamma) in enumerate([(n, g) for n in (0.0, 4.0, 8.0, 12.0) for g in (25.0, 40.0, 60.0, 80.0, 100.0, 120.0)]):
        s = float(pointWidth.sigma(nu, gamma, true))
        step = s / 4.0
        x = step * (np.arange(41) - 20)
        counts = 10.0 + 400.0 / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / s) ** 2) * step / 0.1
        lines = '\n'.join(''.join('%12.4f' % c for c in counts[j:j + 10]) for j in range(0, 41, 10))
        blocks.append('%4d   1.000   0.000   %5.3f   %6.2f   0.00   %6.2f       0    0.00\n'
                      ' 41  %.6f      1000   1.500     0.000000 2001-02-03 04:05:06 om  %.6f\n%s'
                      % (i, 0.01 * i, gamma, nu, step, step, lines))
    path = write(tmp_path, HEADER.format(mode='nb') + '\n'.join(blocks) + '\n', 'zebra2026n000012.ccl')
    tab = window.pointTab
    tab.openFiles([path])
    assert len(tab.scans) == 24
    tab.fitTicked()
    w = tab.opts['width']
    assert abs(w['a'] - 0.09) < 0.004 and abs(w['b'] - 0.45) < 0.015 and w['auto'] and 'refitted' in w['source']
    assert 'width model a 0.09' in tab.summaryLabel.text()
    assert all(tab.fits[r].widthModel['choice'] == 'model' for r in range(24))


def test_the_bisecting_width_is_refitted_to_the_strong_bisecting_peaks(window, tmp_path):
    # 24 strong bisecting peaks of sigma 0.6 (3.3 times a): after Fit all the bisecting width of the model is 0.6, a
    # and b stay, the scans are fitted again with it (each peak at the model, inside its box), and the line under the
    # buttons says so
    from cclRead import HEADER
    blocks = []
    for i in range(24):
        x = 0.1 * (np.arange(41) - 20)
        counts = 10.0 + 400.0 / (0.6 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.6) ** 2)
        lines = '\n'.join(''.join('%12.4f' % c for c in counts[j:j + 10]) for j in range(0, 41, 10))
        blocks.append('%4d   1.000   1.000   %5.3f   %6.2f   20.00  170.00   12.50     5   1.0\n'
                      ' 41  0.1000      1000   1.500     0.000000 2001-02-03 04:05:06 om  0.1000\n%s'
                      % (i, 0.01 * i, 30.0 + 2.0 * i, lines))
    path = write(tmp_path, HEADER.format(mode='bi') + '\n'.join(blocks) + '\n', 'zebra2026n000013.ccl')
    tab = window.pointTab
    tab.openFiles([path])
    assert len(tab.scans) == 24
    tab.fitTicked()
    w = tab.opts['width']
    assert abs(w['aBi'] - 0.6) < 0.005 and (w['a'], w['b']) == (pointWidth.DEFAULT['a'], pointWidth.DEFAULT['b'])
    assert all(tab.fits[r].widthModel['choice'] == 'model' and abs(tab.fits[r].widthModel['sigma'] - w['aBi']) < 1e-9
               for r in range(24))
    assert 'bisecting 0.6' in tab.summaryLabel.text()
    blob = window.configDict()
    tab.setOptions(width=dict(pointWidth.DEFAULT, auto=True))
    window.applyConfig(blob)
    assert tab.opts['width']['aBi'] == w['aBi']                          # kept with the settings
    for broken in (-1.0, 'wide', float('nan')):
        tab.applySettings({'width': dict(w, aBi=broken)})
        assert 'aBi' not in tab.opts['width']                            # a bisecting width that is none: a is used


def test_a_held_short_scan_shows_its_counting_and_width_errors_and_exports_the_total(window, tmp_path):
    # the scan of test_a_scan_shorter_than_4_model_sigma...: held; the sigma column is the total, the report gives both
    # parts, the note says the errors of held scans include the width part
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    s = pointWidth.sigma(-10.0, 30.0, tab.opts['width'])
    x = 0.1 * (np.arange(21) - 10)
    tab.openFiles([scanFile(tmp_path, 12.0 + 600.0 / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / s) ** 2))])
    tab.table.item(1, 0).setCheckState(dmc_gui().QtCore.Qt.Unchecked)
    tab.setOptions(fitFrom='-10.65', fitTo='-9.35', width=dict(tab.opts['width'], auto=False))
    tab.fitTicked()
    assert tab.fits[0].widthModel['held']
    value, counting, width = cclFit.intensityParts(tab.scans[0], tab.fits[0], monitor=tab.opts['monitor'],
                                                   **tab.options())
    assert width > 0 and abs(float(tab.table.item(0, 16).text()) - np.hypot(counting, width)) < 0.01
    tab.table.selectRow(0)
    assert 'counting %.3g, width %.3g' % (counting, width) in tab.reportText.toPlainText()
    assert pointModel.HELD_ERROR_WORDS % 7 in tab.exportNote()
