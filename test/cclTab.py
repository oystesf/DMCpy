# SPDX-License-Identifier: GPL-3.0-or-later
"""The Point detector tab of the GUI: the files of the Files tab's folder, opening and merging, the table with its
ticks, the plot of the scan shown, the fit and its intensity, the Settings pop-up and the export; no drop-down menus.
On made-up files."""
import json
import os
import tempfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from cclRead import DAT, HEADER, SCANS_NB, write  # noqa: E402
from DMCpyZEBRA import cclFit  # noqa: E402

WARM = SCANS_NB.replace('   0.750 ', '   5.750 ').replace('   0.120 ', '   5.120 ')       # 5 K warmer: not merged
AGAIN = SCANS_NB.replace('       9       0      12      10      23', '      10       1      11      12      21').replace(
    '      88      70', '      86      72')                    # the same scans measured again: other counts, merged


def dmc_gui():
    return pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')


@pytest.fixture
def window(monkeypatch):
    gui = dmc_gui()
    app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
    complaints = []
    monkeypatch.setattr(gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(gui, 'noteBox', lambda parent, title, text: None)
    win = gui.MainWindow('')
    win.complaints = complaints
    win.app = app
    yield win
    win.close()


def folder(window, path):
    """The Files tab's folder, and the Point detector tab's list of it."""
    window.filesTab.folderEdit.setText(str(path))
    window.pointTab.listFolder()


def points(tab):
    """x, y and the error bars of the plotted scan."""
    ax = tab.canvas.figure.axes[0]
    line = ax.lines[0]
    bars = ax.collections[0].get_segments()
    return line.get_xdata(), line.get_ydata(), np.array([(s[1, 1] - s[0, 1]) / 2 for s in bars])


PEAK = HEADER.format(mode='nb') + """   0  -1.000   0.000   0.000   30.00  -10.00   10.00       0    0.00
 21  0.1000      1000   1.500     0.000000 2001-02-03 04:05:06 om  0.1000
{counts}
   1   0.000   1.000   0.000   20.00   10.00    0.00       0    0.00
 21  0.1000      1000   1.500     0.000000 2001-02-03 04:08:06 om  0.1000
{counts}
"""


def peakFile(folder):
    """Two scans of a Gaussian of area 30 counts x degrees, sigma 0.15, on 12 counts per point (monitor 1000)."""
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + 30.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2)
    lines = '\n'.join(''.join('%12.5f' % c for c in counts[i:i + 10]) for i in range(0, 21, 10))
    return write(folder, PEAK.format(counts=lines), 'zebra2026n000009.ccl')


# --- the tab as wanted: no drop-down menus, the folder of the Files tab, ticks, settings in a pop-up

def test_the_tab_has_no_drop_down_menus_and_area_function_and_fullprof_jana_are_radio_buttons(window):
    gui = dmc_gui()
    tab = window.pointTab
    assert tab.findChildren(gui.QtWidgets.QComboBox) == [] and not hasattr(tab, 'folderEdit')
    assert tab.areaRadio.isChecked() and not tab.functionRadio.isChecked() and tab.method() == 'Area'
    assert tab.fullprofRadio.isChecked() and tab.target() == 'FullProf'
    dialog = gui.QtWidgets.QDialog                      # the Settings pop-up has none either
    settings = __import__('DMCpyZEBRA.gui.pointModel', fromlist=['x']).SettingsDialog(
        tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    assert isinstance(settings, dialog) and settings.findChildren(gui.QtWidgets.QComboBox) == []


def test_the_file_list_follows_the_folder_of_the_files_tab(window, tmp_path):
    tab = window.pointTab
    write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    (tmp_path / 'zebra2026n000003.hdf').write_text('not a ccl')
    window.filesTab.folderEdit.setText(str(tmp_path))
    timer = dmc_gui().QtCore.QElapsedTimer()
    timer.start()
    while tab.fileList.count() == 0 and timer.elapsed() < 5000:
        window.app.processEvents()
    assert [tab.fileList.item(i).text() for i in range(tab.fileList.count())] == ['zebra2026n000001.ccl']
    assert tmp_path.name in tab.folderLabel.text() and str(tmp_path) in tab.folderLabel.toolTip()
    window.filesTab.folderEdit.setText('')
    tab.listFolder()
    assert tab.fileList.count() == 0 and 'Files tab' in tab.folderLabel.text()


def test_tick_all_and_untick_all(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    one = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    two = write(tmp_path, HEADER.format(mode='nb') + AGAIN, 'zebra2026n000002.ccl')
    tab.openFiles([one, two])                            # 2 merged into the first two
    ticks = lambda: [tab.table.item(r, 0).checkState() == Qt.Checked for r in range(tab.table.rowCount())]
    assert ticks() == [True, True, False, False]
    tab.untickAll()
    assert ticks() == [False] * 4 and not any(s.export for s in tab.scans)
    tab.tickAll()
    assert ticks() == [True, True, False, False], 'the scans merged into others stay unticked'
    tab.table.item(1, 0).setCheckState(Qt.Unchecked)
    assert not tab.scans[1].export and tab.ticked() == [0]


def test_the_settings_pop_up_sets_what_is_seldom_changed(window, monkeypatch):
    gui = dmc_gui()
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    assert dialog.pages.tabText(0) == 'General' and dialog.pages.tabText(1) == 'Peaks and background'
    assert dialog.monitorSpin.value() == 100000 and dialog.errorRadios['counted'].isChecked()
    assert dialog.lorentzBox.isChecked() and dialog.precisionRadios[2].isChecked()
    dialog.monitorSpin.setValue(5000)
    dialog.fromEdit.setText('-1.5')
    dialog.errorRadios['as pyzebra'].setChecked(True)
    dialog.lorentzBox.setChecked(False)
    dialog.precisionRadios[4].setChecked(True)
    dialog.model.addButtons['Voigt'].click()
    dialog.model.slopedRadio.click()
    dialog.accept()
    assert dialog.result() == 1
    values = dialog.values()
    assert (values['monitor'], values['fitFrom'], values['fitTo'], values['areaError'], values['lorentz'],
            values['precision']) == (5000, '-1.5', '', 'as pyzebra', False, 4)
    assert values['peaks'] == ['Gaussian', 'Voigt'] and values['settings']['slope']['vary']
    tab.setOptions(**values)
    assert tab.summaryLabel.text() == ('sloped background + Gaussian + Voigt; width model a %.4g, b %.4g (refitted); '
                                       'per monitor 5000; no Lorentz; errors as pyzebra; weights Poisson; fit from -1.5 '
                                       'to end' % (tab.opts['width']['a'], tab.opts['width']['b']))
    bad = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    bad.fromEdit.setText('left')
    bad.accept()
    assert bad.result() == 0 and 'fit range' in window.complaints[-1]
    with pytest.raises(ValueError):
        tab.setOptions(colour='red')


def test_the_settings_pop_up_can_be_made_larger_and_keeps_its_size(window, monkeypatch):
    """The Settings box could not be made larger, and should be, by dragging. A size grip,
    room for the rows of the table at first, the table and the peak list grow with the window, and the size is kept."""
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    tab.setOptions(peaks=['Gaussian', 'Voigt'])
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    try:
        dialog.pages.setCurrentIndex(1)
        dialog.show()
        window.app.processEvents()
        table, peakList = dialog.model.table, dialog.model.peakList
        assert dialog.isSizeGripEnabled() and dialog.maximumWidth() > 5000 and dialog.maximumHeight() > 5000
        assert table.rowCount() == 9 and table.verticalScrollBar().maximum() == 0, 'every row of the table is shown'
        before = table.height(), peakList.height()
        dialog.resize(dialog.width() + 200, dialog.height() + 300)
        window.app.processEvents()
        assert table.height() > before[0] and peakList.height() > before[1]
    finally:
        dialog.close()
    monkeypatch.setattr(pointModel.SettingsDialog, 'exec_', lambda self: (self.resize(1000, 800), 0)[1])
    tab.openSettings()
    assert tab.settingsSize == (1000, 800), 'kept also when the pop-up is cancelled'
    blob = window.configDict()
    json.dumps(blob)
    tab.settingsSize = None
    window.applyConfig(blob)
    assert tab.settingsSize == (1000, 800)
    seen = []
    monkeypatch.setattr(pointModel.SettingsDialog, 'exec_', lambda self: seen.append((self.width(), self.height())) or 0)
    tab.openSettings()
    assert seen == [(1000, 800)]
    for broken in ('big', [10, 20], [1000], [1000, 'x'], None):
        tab.applySettings({'settingsSize': broken})
        assert tab.settingsSize is None, broken


def test_a_background_from_the_end_points_is_chosen_in_settings_and_used_on_every_page(window, tmp_path):
    """A background from the end points. A third radio button beside flat and sloped, with the
    points at each end in a spin box; Integrate, Compare and the parameter study fit with it, the notes name it, and it
    is kept in the settings."""
    gui = dmc_gui()
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    editor = dialog.model
    assert dialog.findChildren(gui.QtWidgets.QComboBox) == [] and editor.endsRadio.text() == 'from the end points'
    assert 'counting statistics' in editor.endsRadio.toolTip() and editor.endsSpin.value() == 3
    editor.endsSpin.setValue(4)
    assert 'ends' not in editor.settings['intercept'], 'the spin box alone does not choose it'
    editor.endsRadio.click()
    assert editor.settings['intercept']['ends'] == 4 and not editor.settings['intercept']['vary']
    assert editor.settings['slope'] == pointModel.FLAT['slope'] and not editor.flatRadio.isChecked()
    editor.endsSpin.setValue(3)
    assert editor.settings['intercept']['ends'] == 3 and editor.endsRadio.isChecked()
    dialog.accept()
    tab.setOptions(**dialog.values())
    assert tab.summaryLabel.text().startswith('end-point (3 points at each end) background + Gaussian;')
    path = peakFile(tmp_path)
    tab.openFiles([path])
    tab.fitTicked()
    compare, study = tab.comparePage, tab.paramPage
    compare.openFile(path, 0)
    compare.openFile(path, 1)
    compare.fitTicked()
    study.openFiles([path])
    study.fitTicked()
    fits = list(tab.fits.values()) + [f for which in (0, 1) for f in compare.fits[which].values()] + list(
        study.fits.values())
    assert len(fits) == 8 and all(f.ends == 3 and 'intercept' not in f.varied for f in fits)
    assert all('from 3 points at each end' in note for note in (tab.exportNote(), compare.exportNote()))
    blob = window.configDict()
    tab.setOptions(peaks=['Gaussian'], settings=cclFit.defaults())
    window.applyConfig(blob)
    assert tab.modelSettings['intercept']['ends'] == 3
    for broken in ('x', 0, -2, 2.5, True, 500):
        tab.applySettings({'model': {'peaks': ['Gaussian'], 'settings': {'intercept': {'ends': broken}}}})
        assert 'ends' not in tab.modelSettings['intercept'], broken
    again = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=dict(
        tab.modelSettings, intercept=dict(tab.modelSettings['intercept'], ends=5))))
    assert again.model.endsRadio.isChecked() and again.model.endsSpin.value() == 5
    again.model.flatRadio.click()
    assert 'ends' not in again.model.settings['intercept'] and not again.model.endsRadio.isChecked()


def test_the_fit_weights_are_poisson_unless_as_pyzebra_is_chosen(window, tmp_path):
    """The weights of the fit: from the fitted curve (Poisson, no bias) unless 'as pyzebra' is chosen in Settings; the
    choice is kept, a saved value that is not one of them falls back to Poisson, and every page fits with it."""
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    assert tab.opts['weights'] == 'Poisson'
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    assert sorted(dialog.weightRadios) == ['Poisson', 'as pyzebra'] and dialog.weightRadios['Poisson'].isChecked()
    assert 'bias' in dialog.weightRadios['Poisson'].toolTip() and 'pyzebra' in dialog.weightRadios['as pyzebra'].toolTip()
    dialog.weightRadios['as pyzebra'].setChecked(True)
    dialog.accept()
    tab.setOptions(**dialog.values())
    assert tab.opts['weights'] == 'as pyzebra' and 'weights as pyzebra' in tab.summaryLabel.text()
    tab.openFiles([peakFile(tmp_path)])
    tab.fitTicked()
    assert all(fit.weights == 'as pyzebra' for fit in tab.fits.values()) and len(tab.fits) == 2
    assert 'weights as pyzebra' in tab.exportNote()
    blob = window.configDict()
    tab.setOptions(weights='Poisson')
    window.applyConfig(blob)
    assert tab.opts['weights'] == 'as pyzebra'
    tab.applySettings({'weights': 'guessed'})
    assert tab.opts['weights'] == 'Poisson'
    tab.fitTicked()
    assert all(fit.weights == 'Poisson' for fit in tab.fits.values()) and 'Poisson' in tab.exportNote()
    for weights in ('as pyzebra', 'Poisson'):
        tab.setOptions(weights=weights)
        compare, study = tab.comparePage, tab.paramPage
        compare.openFile(str(tmp_path / 'zebra2026n000009.ccl'), 0)
        compare.openFile(str(tmp_path / 'zebra2026n000009.ccl'), 1)
        compare.fitTicked()
        assert {f.weights for which in (0, 1) for f in compare.fits[which].values()} == {weights}
        study.openFiles([str(tmp_path / 'zebra2026n000009.ccl')])
        study.fitTicked()
        assert {f.weights for f in study.fits.values()} == {weights}


def test_the_model_page_adds_and_removes_peaks_and_reads_the_table(window):
    Qt = dmc_gui().QtCore.Qt
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    editor = pointModel.ModelEditor(['Gaussian'], cclFit.defaults())
    names = lambda: [editor.table.item(r, 0).text() for r in range(editor.table.rowCount())]
    assert names() == ['slope', 'intercept', 'amplitude', 'centre', 'sigma'] and editor.flatRadio.isChecked()
    editor.table.item(4, 1).setText('0.2')               # a start for sigma
    editor.addButtons['Voigt'].click()
    assert names()[5:] == ['amplitude_2', 'centre_2', 'sigma_2', 'gamma_2'] and editor.table.item(4, 1).text() == '0.2'
    assert editor.table.item(8, 2).checkState() == Qt.Unchecked and 'equal to sigma_2' in editor.table.item(8, 1).toolTip()
    editor.addButtons['pseudo-Voigt'].click()
    editor.peakList.setCurrentRow(1)                     # the Voigt goes; the pseudo-Voigt becomes the second peak
    editor.removePeak()
    assert editor.peaks == ['Gaussian', 'pseudo-Voigt'] and names()[5:] == ['amplitude_2', 'centre_2', 'sigma_2',
                                                                           'fraction_2']
    assert editor.table.item(8, 1).text() == '0.5' and editor.table.item(8, 4).text() == '1'
    editor.slopedRadio.click()
    assert editor.table.item(0, 2).checkState() == Qt.Checked and editor.table.item(1, 3).text() == ''
    editor.table.item(3, 3).setText('left')
    assert not editor.read()
    editor.table.item(3, 3).setText('')
    assert editor.read()
    peaks, settings = editor.model()
    assert peaks == ['Gaussian', 'pseudo-Voigt'] and settings['sigma']['value'] == 0.2 and settings['slope']['vary']


def test_the_settings_are_kept(window, tmp_path):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    settings = cclFit.defaults(['Voigt', 'Gaussian'])
    settings.update(pointModel.SLOPED)
    settings['gamma']['vary'] = True
    tab.setOptions(monitor=5000, fitFrom='-1.5', areaError='as pyzebra', lorentz=False, precision=3,
                   peaks=['Voigt', 'Gaussian'], settings=settings)
    tab.functionRadio.setChecked(True)
    tab.janaRadio.setChecked(True)
    blob = window.configDict()
    json.dumps(blob)
    tab.setOptions(**dict(pointModel.DEFAULTS, peaks=['Gaussian']))
    tab.areaRadio.setChecked(True)
    tab.fullprofRadio.setChecked(True)
    window.applyConfig(blob)
    assert tab.opts == dict(monitor=5000, fitFrom='-1.5', fitTo='', areaError='as pyzebra', lorentz=False, precision=3,
                            weights='Poisson', width=pointModel.DEFAULTS['width'],
                            neighbours=pointModel.DEFAULTS['neighbours'], rawArea=False)
    assert tab.method() == 'Function' and tab.target() == 'Jana'
    assert tab.peaks == ['Voigt', 'Gaussian'] and tab.modelSettings['gamma']['vary']
    assert tab.summaryLabel.text().startswith('sloped background + Voigt + Gaussian; width model a ')
    assert '; per monitor 5000;' in tab.summaryLabel.text()
    # settings written before the model: a sloped background
    window.applyConfig(dict(blob, point={'background': 'sloped'}))
    assert tab.peaks == ['Gaussian'] and tab.summaryLabel.text().startswith('sloped background + Gaussian;')


# --- reading, drawing, fitting, merging and exporting, with the controls of now

def test_the_tab_lists_opens_and_draws(window, tmp_path):
    tab = window.pointTab
    names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert names[-1] == 'Point detector' and tab.pages.tabText(0) == 'Integrate'
    write(tmp_path, HEADER.format(mode='nb') + WARM, 'zebra2026n000002.ccl')
    write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    folder(window, tmp_path)
    assert [tab.fileList.item(i).text() for i in range(tab.fileList.count())] == ['zebra2026n000001.ccl',
                                                                                  'zebra2026n000002.ccl']
    tab.fileList.selectAll()
    tab.openSelected()
    assert tab.table.rowCount() == 4 and not window.complaints
    assert [tab.table.horizontalHeaderItem(c).text() for c in range(7, 11)] == ['gamma', 'omega', 'nu', '']
    assert tab.table.isColumnHidden(10), 'no phi in normal beam'
    assert [tab.table.item(1, c).text() for c in range(1, 7)] == ['1', '1', '0.50 1.00 0.25', 'o2t', '12', '0.15']
    assert tab.table.item(1, 1).toolTip() == 'zebra2026n000001.ccl'
    # the first scan is drawn per monitor 100 000: its monitor was 1000
    x, y, e = points(tab)
    assert np.allclose(x, -61.40 + 0.1 * np.arange(-2, 3)) and np.allclose(y, 100 * np.array([9, 0, 12, 10, 23]))
    assert np.allclose(e, 100 * np.sqrt([9, 1, 12, 10, 23]))
    tab.setOptions(monitor=20000)
    tab.table.selectRow(1)
    x, y, e = points(tab)
    assert len(x) == 12 and np.isclose(y[0], 88.0) and np.isclose(e[0], np.sqrt(88.0))
    assert 'o2t' in tab.canvas.figure.axes[0].get_xlabel() and '20000' in tab.canvas.figure.axes[0].get_ylabel()


def test_a_file_that_cannot_be_read_is_named_and_the_others_open(window, tmp_path):
    tab = window.pointTab
    good = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    bad = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB.replace(' om ', ' phi '), 'zebra2026n000002.ccl')
    tab.openFiles([good, bad])
    assert tab.table.rowCount() == 2 and len(window.complaints) == 1
    assert 'zebra2026n000002.ccl' in window.complaints[0] and 'moves phi' in window.complaints[0]


def test_a_scan_is_fitted_and_its_intensity_follows_the_options(window, tmp_path):
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    assert (tab.method(), tab.opts['lorentz'], tab.opts['areaError']) == ('Area', True, 'counted')
    tab.table.selectRow(0)
    tab.fitSelected()
    assert tab.table.item(0, 14).text() == 'yes' and tab.table.item(1, 14).text() == ''
    L = 1.0 / (np.sin(np.radians(30.0)) * np.cos(np.radians(10.0)))
    area = float(tab.table.item(0, 15).text())
    assert abs(area - 3000.0 / L) < 0.01 * 3000.0 / L
    ax = tab.canvas.figure.axes[0]
    assert [l.get_label() for l in ax.lines[1:4]] == ['fit', 'background', 'peak'] and len(ax.lines) == 6
    assert 'I = ' in tab.reportText.toPlainText() and 'errors counted' in tab.reportText.toPlainText()
    tab.setOptions(lorentz=False)
    assert abs(float(tab.table.item(0, 15).text()) - area * L) < 0.02
    tab.functionRadio.setChecked(True)
    assert abs(float(tab.table.item(0, 15).text()) - 3000.0) < 0.01
    tab.areaRadio.setChecked(True)
    tab.setOptions(areaError='as pyzebra')
    assert abs(float(tab.table.item(0, 16).text()) - np.sqrt(float(tab.table.item(0, 15).text()))) < 0.01
    # the monitor the counts are given per: Function scales with it
    tab.functionRadio.setChecked(True)
    tab.setOptions(monitor=1000)
    assert abs(float(tab.table.item(0, 15).text()) - 30.0) < 0.01


def test_fit_all_fits_the_ticked_scans_in_the_fit_range(window, tmp_path):
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    tab.table.item(1, 0).setCheckState(dmc_gui().QtCore.Qt.Unchecked)
    tab.setOptions(fitFrom='-10.55', fitTo='-9.45')                   # scan 0 is centred at omega -10
    tab.fitTicked()
    assert tab.table.item(0, 14).text() == 'yes' and tab.table.item(1, 14).text() == ''
    assert tab.fits[0].points == 11
    tab.setOptions(fitFrom='-10.05', fitTo='-9.75')                   # -10.0, -9.9, -9.8
    tab.fitTicked()
    assert tab.table.item(0, 14).text() == 'failed' and '3 points' in tab.table.item(0, 14).toolTip()


def test_the_area_detector_status_is_not_shown_on_the_point_detector_tab(window):
    window.show()
    window.tabs.setCurrentWidget(window.pointTab)
    assert not window.statusLabel.isVisible()
    window.tabs.setCurrentWidget(window.filesTab)
    assert window.statusLabel.isVisible() and 'UNVERIFIED' in window.statusLabel.text()


def test_a_dat_file_is_listed_opened_and_drawn_along_its_motor(window, tmp_path):
    tab = window.pointTab
    write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    text = DAT.format(planned=3, mode='nb', counting='Monitor').replace('Scanning Variables: om, Steps: 0.2',
                                                                      'Scanning Variables: phi, Steps: 0.2')
    write(tmp_path, text.replace('NP  om ', 'NP  phi '), 'zebra2026n000002.dat')
    folder(window, tmp_path)
    assert [tab.fileList.item(i).text() for i in range(tab.fileList.count())] == ['zebra2026n000001.ccl',
                                                                                  'zebra2026n000002.dat']
    tab.fileList.selectAll()
    tab.openSelected()
    assert tab.table.rowCount() == 3 and [tab.table.item(2, c).text() for c in (1, 3, 4)] == ['2', '', 'phi']
    tab.table.selectRow(2)
    assert tab.canvas.figure.axes[0].get_xlabel() == 'phi (deg)'
    assert np.allclose(points(tab)[0], [-1.2, -1.0, -0.8])


def test_the_fitted_ticked_scans_are_previewed_and_exported_with_a_note(window, tmp_path):
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    assert 'Nothing to export' in tab.previewText.toPlainText()
    tab.exportDialog()
    assert 'Nothing to export' in window.complaints[-1]
    tab.fitTicked()
    preview = tab.previewText.toPlainText()
    assert preview.startswith('.comm\n') and preview.count('\n') == 3, preview
    tab.table.item(1, 0).setCheckState(dmc_gui().QtCore.Qt.Unchecked)
    assert tab.previewText.toPlainText().count('\n') == 2
    tab.janaRadio.setChecked(True)
    line = tab.previewText.toPlainText().splitlines()[1]
    I, sigma = tab.intensities[0]
    assert line == '     1  -1   0   0%10.2f%10.2f      30     -10      10       0     1.5  100000' % (I, sigma)
    paths = tab.exportTo(str(tmp_path / 'out.col'))
    assert [os.path.basename(p) for p in paths] == ['out.col', 'out_export.txt']
    assert open(paths[0]).read() == line + '\n'
    note = open(paths[1]).read()
    for words in ('target: Jana', 'scans: 1 (1 with whole-number hkl', 'error: counted', 'Lorentz correction: yes',
                  'per monitor: 100000', 'zebra2026n000009.ccl', 'the whole scan', 'flat, at least 0) + Gaussian'):
        assert words in note, words


def test_files_of_the_same_scans_are_merged_on_open_and_on_append_unless_t_differs(window, tmp_path):
    tab = window.pointTab
    Qt = dmc_gui().QtCore.Qt
    one = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    two = write(tmp_path, HEADER.format(mode='nb') + AGAIN, 'zebra2026n000002.ccl')
    warm = write(tmp_path, HEADER.format(mode='nb') + WARM, 'zebra2026n000003.ccl')
    tab.openFiles([one, two])
    assert tab.table.rowCount() == 4 and [tab.table.item(r, 0).checkState() == Qt.Checked for r in range(4)] == \
        [True, True, False, False]
    assert tab.table.item(0, 2).text() == '0 (+1)' and tab.table.item(2, 0).toolTip() == 'merged into 1 scan 0'
    assert tab.table.item(0, 2).toolTip() == 'merged into it: 2 scan 0'
    tab.openFiles([one])
    tab.fitTicked()
    fitted = [tab.table.item(r, 14).text() for r in range(2)]
    # made-up scans without a clear peak: 'check' (or 'no peak'), with the flags of the width model after a comma
    assert all(t.split(', ')[0] in ('yes', 'check', 'no peak') for t in fitted), fitted
    tab.appendFiles([warm])                          # 5 K warmer: not the same measurement
    assert tab.table.rowCount() == 4 and all(tab.table.item(r, 0).checkState() == Qt.Checked for r in (2, 3))
    assert [tab.table.item(r, 14).text() for r in range(2)] == fitted, 'the fits of scans nothing was merged into stay'
    tab.appendFiles([two])
    assert tab.table.rowCount() == 6 and tab.table.item(0, 2).text() == '0 (+1)' and tab.table.item(0, 14).text() == ''
    assert tab.table.item(4, 0).checkState() == Qt.Unchecked
    assert 'unlike pyzebra' in tab.appendButton.toolTip() and 'T within 5 % (at least 0.04 K)' in tab.openButton.toolTip()


def test_scans_selected_in_the_table_are_merged_into_the_first_and_restored(window, tmp_path):
    tab = window.pointTab
    Qt = dmc_gui().QtCore.Qt
    tab.openFiles([write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')])
    tab.mergeSelected()
    assert tab.table.item(0, 2).text() == '0', 'one row selected: nothing to merge'
    tab.table.selectAll()
    tab.mergeSelected()
    assert tab.table.item(0, 2).text() == '0 (+1)' and tab.table.item(1, 0).checkState() == Qt.Unchecked
    assert tab.table.item(0, 5).text() == '17', 'the 5 and 12 points of the two scans, none closer than 0.01'
    tab.table.selectRow(0)
    tab.restoreSelected()
    assert tab.table.item(0, 2).text() == '0' and tab.table.item(1, 0).checkState() == Qt.Checked
    assert tab.table.item(0, 5).text() == '5'


def test_two_peaks_are_fitted_and_drawn(window, tmp_path):
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + 30.0 / (0.12 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x + 0.4) / 0.12) ** 2) + \
        20.0 / (0.12 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - 0.4) / 0.12) ** 2)
    lines = '\n'.join(''.join('%12.5f' % c for c in counts[i:i + 10]) for i in range(0, 21, 10))
    tab.openFiles([write(tmp_path, PEAK.format(counts=lines), 'zebra2026n000009.ccl')])
    tab.setOptions(peaks=['Gaussian', 'Gaussian'], lorentz=False)
    assert tab.summaryLabel.text().startswith('flat background + Gaussian + Gaussian;')
    tab.functionRadio.setChecked(True)
    tab.table.selectRow(0)
    tab.fitSelected()
    fit = tab.fits[0]
    assert sorted(round(fit.values[c], 4) for c in ('centre', 'centre_2')) == [-10.4, -9.6]
    assert abs(float(tab.table.item(0, 15).text()) - 5000.0) < 0.1
    assert [l.get_label() for l in tab.canvas.figure.axes[0].lines[1:5]] == ['fit', 'background', 'peak', '_peak1']
    assert 'amplitude_2' in tab.reportText.toPlainText()


def test_a_fit_not_to_be_trusted_is_unticked_and_bracketed_but_can_be_ticked(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    good = 12.0 + 30.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2)
    edge = 12.0 + 30.0 / (0.1 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - 1.3) / 0.1) ** 2)
    block = lambda c: '\n'.join(''.join('%12.5f' % v for v in c[i:i + 10]) for i in range(0, 21, 10))
    text = PEAK.replace('{counts}', block(good), 1).replace('{counts}', block(edge), 1)
    tab.openFiles([write(tmp_path, text, 'zebra2026n000009.ccl')])
    tab.fitTicked()
    assert tab.table.item(1, 14).text() == 'no peak', 'with the width model only the tail of the peak is in the scan'
    tab.setOptions(width=dict(tab.opts['width'], use=False))       # the warnings of the free fit
    tab.fitTicked()
    # its centre (1.3) is outside the range: near an end, with the width model off too
    assert tab.table.item(0, 14).text() == 'yes' and tab.table.item(1, 14).text() == 'check, near end'
    assert tab.table.item(1, 15).text().startswith('(') and 'at the edge of the fit range' in tab.table.item(1, 14).toolTip()
    assert tab.table.item(1, 0).checkState() == Qt.Unchecked and tab.exported() == [0]
    tab.table.item(1, 0).setCheckState(Qt.Checked)
    assert tab.exported() == [0, 1], 'ticked by hand, it is written'


def shortScan(text, counts):
    """The second scan of a two-scan file with 3 points: too few for any fit, so its fit fails."""
    head, tail = text.rsplit(' 21  0.1000', 1)
    tail = ' 3  0.1000' + tail.split('\n', 1)[0] + '\n' + ''.join('%12.5f' % c for c in counts[9:12]) + '\n'
    return head + tail


def test_a_failed_fit_is_unticked_with_no_numbers_and_says_why(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + 30.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2)
    block = '\n'.join(''.join('%12.5f' % v for v in counts[i:i + 10]) for i in range(0, 21, 10))
    text = shortScan(PEAK.replace('{counts}', block), counts)
    tab.openFiles([write(tmp_path, text, 'zebra2026n000009.ccl')])
    assert tab.table.rowCount() == 2 and tab.scans[1].points == 3 and tab.ticked() == [0, 1]
    tab.fitTicked()
    assert tab.table.item(0, 14).text() == 'yes' and tab.table.item(1, 14).text() == 'failed'
    assert tab.table.item(1, 0).checkState() == Qt.Unchecked and tab.exported() == [0]
    assert tab.table.item(1, 15).text() == tab.table.item(1, 16).text() == ''
    assert tab.table.item(1, 15).toolTip().startswith('The fit failed, so the scan was unticked') and \
        '3 points in the fit range' in tab.table.item(1, 14).toolTip()
    tab.table.item(1, 0).setCheckState(Qt.Checked)
    assert tab.exported() == [0], 'ticked by hand, a failed fit still has nothing to write'


def select(tab, rows):
    """Select these rows of the table, as with Ctrl."""
    QtCore = dmc_gui().QtCore
    tab.table.clearSelection()
    for row in rows:
        tab.table.selectionModel().select(tab.table.model().index(row, 0),
                                          QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)


def test_the_same_file_again_is_not_merged_with_itself(window, tmp_path, monkeypatch):
    """Append of a file already open, or Open of it with a copy under another name: the same counts are not a second
    measurement, so they are not merged (sigma would drop by the square root of 2); they are left out, and said so."""
    notes = []
    monkeypatch.setattr(dmc_gui(), 'noteBox', lambda parent, title, text: notes.append(text))
    tab = window.pointTab
    path = peakFile(tmp_path)
    tab.openFiles([path])
    tab.fitTicked()
    first = dict(tab.intensities)
    tab.appendFiles([path])
    assert tab.table.rowCount() == 2 and not any(s.merged for s in tab.scans) and len(notes) == 1
    assert 'zebra2026n000009.ccl' in notes[0] and 'already open' in notes[0] and '2 scans' in notes[0], notes
    tab.fitTicked()
    assert all(np.allclose(tab.intensities[r], first[r]) for r in (0, 1)), 'the same I and sigma'
    copy = write(tmp_path, open(path).read(), 'zebra2026n000010.ccl')
    tab.openFiles([path, copy])
    assert tab.table.rowCount() == 2 and not any(s.merged for s in tab.scans) and 'zebra2026n000010.ccl' in notes[-1]


def test_a_merged_row_restored_is_taken_out_of_the_scan_it_was_in(window, tmp_path):
    """Restore on a row merged into another takes it out of that scan: its counts are then written once, not twice."""
    tab = window.pointTab
    one = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    two = write(tmp_path, HEADER.format(mode='nb') + AGAIN, 'zebra2026n000002.ccl')
    tab.openFiles([one, two])                                  # rows 3 and 4 merged into rows 1 and 2
    assert tab.scans[0].merged == [tab.scans[2]] and tab.ticked() == [0, 1]
    select(tab, [2])
    tab.restoreSelected()
    assert tab.scans[0].merged == [] and tab.scans[0].points == 5 and tab.table.item(0, 2).text() == '0'
    assert tab.ticked() == [0, 1, 2] and tab.scans[1].merged == [tab.scans[3]]


def test_a_merged_row_cannot_be_ticked_or_merged_into(window, tmp_path):
    """A row merged into another is written with it: a tick of its own would write its counts twice, and a merge into
    it would put counts into a scan that is not written."""
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    said = []
    tab.statusMessage.connect(said.append)
    one = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    two = write(tmp_path, HEADER.format(mode='nb') + AGAIN, 'zebra2026n000002.ccl')
    warm = write(tmp_path, HEADER.format(mode='nb') + WARM, 'zebra2026n000003.ccl')
    tab.openFiles([one, two, warm])                            # rows 3, 4 merged into 1, 2; rows 5, 6 on their own
    tab.table.item(2, 0).setCheckState(Qt.Checked)
    assert tab.table.item(2, 0).checkState() == Qt.Unchecked and not tab.scans[2].export
    assert any('row 3 is merged into row 1' in s for s in said), said
    select(tab, [2, 4])
    tab.mergeSelected()
    assert 'row 3 is merged into row 1' in window.complaints[-1] and tab.scans[2].merged == [] and tab.scans[4].export
    select(tab, [3, 4])
    tab.mergeSelected()                                        # row 5 into row 4, which is merged into row 2: refused
    assert 'row 4 is merged into row 2' in window.complaints[-1] and tab.scans[4].export
    select(tab, [0, 3])
    tab.mergeSelected()                                        # row 4 into row 1, but it is in row 2 already: refused
    assert 'row 4 is merged into row 2' in window.complaints[-1] and tab.scans[1].merged == [tab.scans[3]]
    assert tab.scans[0].merged == [tab.scans[2]]


def datPeak(folder, name):
    """A .dat scan of omega with a peak, 11 points: it has no h k l."""
    head = DAT.format(planned=11, mode='nb', counting='Monitor').split('NP  om       Counts     Monitor1   Proton     Time\n')[0]
    rows = ''.join('%d   %.4f %.3f    5000.000   150000.000   1.200\n' % (i, -0.5 + 0.1 * i,
                                                                           20 + 400 * np.exp(-0.5 * ((i - 5) / 1.2) ** 2))
                   for i in range(11))
    return write(folder, head + 'NP  om       Counts     Monitor1   Proton     Time\n' + rows + 'END-OF-DATA\n', name)


def test_a_scan_without_hkl_is_not_exported_and_the_preview_says_why(window, tmp_path):
    """A .dat file has no h k l: FullProf and Jana cannot take its line (it was written as nan nan nan)."""
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path), datPeak(tmp_path, 'zebra2026n000004.dat')])
    tab.fitTicked()
    tab.table.item(2, 0).setCheckState(Qt.Checked)
    assert tab.ticked() == [0, 1, 2] and 2 in tab.intensities
    assert tab.exported() == [0, 1] and 'nan' not in ''.join(tab.exportTexts().values())
    assert '1 ticked scan has no h k l' in tab.previewText.toPlainText()


def test_the_note_says_how_the_exported_scans_were_fitted(window, tmp_path):
    """Settings changed after the fit: the note gives the model and range of the fits written, not the settings of now."""
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    tab.setOptions(width=dict(tab.opts['width'], use=False))       # the words of the width model: cclWidthTab
    tab.openFiles([peakFile(tmp_path)])
    tab.fitTicked()
    tab.setOptions(peaks=['Voigt'], fitFrom='-10.55', fitTo='-9.45')                  # not fitted again
    note = tab.exportNote()
    assert 'fit: linear background (flat, at least 0) + Gaussian, the whole scan' in note and 'Voigt' not in note, note
    tab.table.selectRow(0)
    tab.fitSelected()
    tab.table.item(0, 0).setCheckState(Qt.Checked)
    note = tab.exportNote()
    assert 'fit, not the same for every scan: 1 scan: linear background (flat, at least 0) + Voigt, fitted from -10.55 ' \
           'to -9.45, Poisson weights (from the fitted curve); 1 scan: linear background (flat, at least 0) + ' \
           'Gaussian, the whole scan, Poisson weights (from the fitted curve)' in note, note


def test_a_file_of_an_earlier_export_that_this_one_does_not_write_is_named(window, tmp_path, monkeypatch):
    notes = []
    monkeypatch.setattr(dmc_gui(), 'noteBox', lambda parent, title, text: notes.append(text))
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    text = open(peakFile(tmp_path)).read().replace('   1   0.000   1.000   0.000', '   1   0.500   1.000   0.000')
    tab.openFiles([write(tmp_path, text, 'zebra2026n000011.ccl')])
    tab.fitTicked()
    paths = tab.exportTo(str(tmp_path / 'out'))
    assert [os.path.basename(p) for p in paths] == ['out.comm', 'out.incomm', 'out_export.txt'] and not notes
    tab.table.item(1, 0).setCheckState(Qt.Unchecked)
    paths = tab.exportTo(str(tmp_path / 'out'))
    assert [os.path.basename(p) for p in paths] == ['out.comm', 'out_export.txt']
    assert 'out.incomm' in notes[-1] and 'earlier export' in notes[-1], notes
    assert 'no scans for .incomm' in open(paths[-1]).read()


def test_an_export_that_cannot_be_written_is_said_on_every_page(window, tmp_path):
    missing = str(tmp_path / 'no such folder' / 'out')
    path = peakFile(tmp_path)
    tab = window.pointTab
    tab.openFiles([path])
    tab.fitTicked()
    assert tab.exportTo(missing) == [] and 'Could not write' in window.complaints[-1], window.complaints
    compare = tab.comparePage
    compare.openFile(path, 0)
    compare.openFile(path, 1)
    compare.fitTicked()
    assert compare.exportTo(missing) == [] and 'Could not write' in window.complaints[-1]
    param = tab.paramPage
    param.openFiles([path])
    param.fitTicked()
    assert param.exportTo(missing + '.txt') == [] and 'Could not write' in window.complaints[-1]
    reflections = tab.listPage
    reflections.makeList()
    assert reflections.saveTo(missing + '.hkl') == [] and 'Could not write' in window.complaints[-1]


def test_a_scan_with_no_intensity_is_not_exported_and_the_preview_says_why(window, tmp_path):
    """gamma 0: no Lorentz factor, so no intensity (it was written as 0.00 +- 0.00)."""
    tab = window.pointTab
    text = open(peakFile(tmp_path)).read().replace('   0  -1.000   0.000   0.000   30.00  -10.00   10.00',
                                                   '   0  -1.000   0.000   0.000    0.00  -10.00   10.00')
    tab.openFiles([write(tmp_path, text, 'zebra2026n000012.ccl')])
    tab.fitTicked()
    assert tab.ticked() == [0, 1] and tab.exported() == [1]
    assert '1 ticked scan has no intensity' in tab.previewText.toPlainText()
    assert tab.table.item(0, 15).text() == ''


@pytest.mark.parametrize('point', [None, 'broken', 5, {'model': None}, {'model': {'settings': []}}, {'model': {'peaks': 5}},
                                   {'model': {'peaks': [{}], 'settings': {'sigma': None}}}, {'plane': 'broken'},
                                   {'plane': None}, {'list': 'broken'}, {'list': {'limits': 'x', 'sort': 5}}])
def test_a_broken_saved_setting_does_not_stop_the_window(tmp_path, monkeypatch, point):
    """The window starts from a settings file whose Point detector part is broken, with the defaults there."""
    gui = dmc_gui()
    gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
    monkeypatch.setattr(gui, 'errorBox', lambda parent, title, text: None)
    monkeypatch.setattr(gui, 'noteBox', lambda parent, title, text: None)
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps({'version': 1, 'point': point}))
    monkeypatch.setenv('DMCGUI_CONFIG', str(path))
    win = gui.MainWindow('')
    try:
        tab = win.pointTab
        assert tab.peaks == ['Gaussian'] and tab.opts['monitor'] == 100000 and tab.planePage.opts['tolerance'] == 0.1
        assert tab.listPage.opts['mode'] == 'nb'
    finally:
        win.close()


def test_saved_values_of_the_wrong_kind_fall_back_to_their_defaults(window, tmp_path):
    tab = window.pointTab
    tab.applySettings({'monitor': 0, 'fitFrom': 'abc', 'fitTo': None, 'lorentz': 'false', 'precision': 'x',
                       'model': {'peaks': ['Gaussian'], 'settings': {'sigma': {'value': 'abc', 'vary': 'no'},
                                                                     'amplitude': {'min': 'x', 'max': 5.0},
                                                                     'centre': {'min': 3.0, 'max': 1.0}}},
                       'plane': {'tolerance': 'x', 'grid': 'false', 'offset': float('nan'), 'magnification': -2},
                       'list': {'wavelength': 'x', 'mode': 'bi', 'nuclear': 'false', 'cell': [1, 2]}})
    assert (tab.opts['monitor'], tab.opts['fitFrom'], tab.opts['fitTo'], tab.opts['lorentz'], tab.opts['precision']) == \
        (100000, '', '', False, 2)
    s = tab.modelSettings
    assert s['sigma']['value'] is None and s['sigma']['vary'] is False
    assert s['amplitude']['min'] == 0.0 and s['amplitude']['max'] == 5.0, 'the good key of a parameter is kept'
    assert s['centre']['min'] is None and s['centre']['max'] is None, 'min above max: both back to their defaults'
    plane = tab.planePage.opts
    assert plane['tolerance'] == 0.1 and plane['grid'] is False and plane['offset'] == 0.0 and plane['magnification'] == 10.0
    reflections = tab.listPage.opts
    assert reflections['wavelength'] == 1.178 and reflections['mode'] == 'bi' and reflections['nuclear'] is False
    assert reflections['cell'] == [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]
    tab.applySettings({'lorentz': 'true', 'monitor': -5})
    assert tab.opts['lorentz'] is True and tab.opts['monitor'] == 100000
    tab.openFiles([peakFile(tmp_path)])
    tab.fitTicked()
    assert tab.table.item(0, 14).text() == 'yes'


def test_a_fit_range_that_is_not_a_number_is_said_not_raised(window, tmp_path):
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    tab.opts['fitFrom'] = 'left'
    tab.fitTicked()
    assert 'fit range' in window.complaints[-1] and tab.table.item(0, 14).text() == ''


def test_the_file_list_is_brought_up_to_date_and_keeps_its_selection(window, tmp_path):
    """New files written during an experiment: Refresh lists them, and what was selected stays selected."""
    tab = window.pointTab
    write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    folder(window, tmp_path)
    tab.fileList.item(0).setSelected(True)
    write(tmp_path, HEADER.format(mode='nb') + AGAIN, 'zebra2026n000002.ccl')
    tab.refreshButton.click()
    assert [tab.fileList.item(i).text() for i in range(tab.fileList.count())] == ['zebra2026n000001.ccl',
                                                                                  'zebra2026n000002.ccl']
    assert [item.text() for item in tab.fileList.selectedItems()] == ['zebra2026n000001.ccl']


def test_a_file_renamed_after_listing_is_said_and_the_list_brought_up_to_date(window, tmp_path):
    tab = window.pointTab
    path = write(tmp_path, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')
    folder(window, tmp_path)
    os.rename(path, str(tmp_path / 'zebra2026n000005.ccl'))
    tab.fileList.item(0).setSelected(True)
    tab.openSelected()
    assert 'no longer in the folder' in window.complaints[-1], window.complaints
    assert [tab.fileList.item(i).text() for i in range(tab.fileList.count())] == ['zebra2026n000005.ccl']


def bisectingPeak(folder, name):
    """A bisecting file of one omega scan of a Gaussian, as peakFile's first scan."""
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + 30.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2)
    lines = '\n'.join(''.join('%12.5f' % c for c in counts[i:i + 10]) for i in range(0, 21, 10))
    return write(folder, HEADER.format(mode='bi') + '   0   1.000   1.000   2.000   40.00   20.00  170.00   12.50     5   1.0\n'
                 ' 21  0.1000      1000   1.500     0.000000 2001-02-03 04:05:06 om  0.1000\n' + lines + '\n', name)


def test_scans_of_both_modes_are_not_written_into_one_file(window, tmp_path):
    """The angle columns of normal beam and bisecting differ: one file cannot hold both."""
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path), bisectingPeak(tmp_path, 'zebra2026n000013.ccl')])
    tab.fitTicked()
    assert tab.ticked() == [0, 1, 2]
    assert tab.exportTo(str(tmp_path / 'mixed')) == [] and 'normal beam and bisecting' in window.complaints[-1]
    assert 'normal beam and bisecting' in tab.previewText.toPlainText()
    assert not os.path.exists(str(tmp_path / 'mixed.comm'))


def test_the_settings_pop_up_refuses_a_range_or_limits_the_wrong_way_round(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    dialog.fromEdit.setText('1')
    dialog.toEdit.setText('-1')
    dialog.accept()
    assert dialog.result() == 0 and 'lower' in window.complaints[-1], window.complaints
    dialog.fromEdit.setText('')
    dialog.toEdit.setText('')
    dialog.model.table.item(3, 3).setText('2')                       # centre: min 2, max 1
    dialog.model.table.item(3, 4).setText('1')
    dialog.accept()
    assert dialog.result() == 0 and 'centre' in window.complaints[-1] and 'not below' in window.complaints[-1]
    editor = pointModel.ModelEditor(['Gaussian'], cclFit.defaults())
    editor.removePeak()
    assert 'one peak' in window.complaints[-1]
    editor.addButtons['Voigt'].click()
    editor.peakList.setCurrentRow(-1)
    editor.removePeak()
    assert 'Select' in window.complaints[-1] and editor.peaks == ['Gaussian', 'Voigt']


# --- edge cases

def block(counts):
    """The count lines of a scan."""
    return '\n'.join(''.join('%12.5f' % v for v in counts[i:i + 10]) for i in range(0, len(counts), 10))


def endPoints(tab, n=3):
    """The model of the tab with a background from n points at each end."""
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    settings = cclFit.defaults()
    settings.update(pointModel.endsBackground(n))
    tab.setOptions(peaks=['Gaussian'], settings=settings)


def test_with_the_end_point_background_a_weak_or_absent_peak_keeps_its_area_and_its_tick(window, tmp_path):
    """With the background from the end points and Area, the intensity is the sum above the mean of the end
    points, which no peak parameter enters: a scan stays ticked and written when its peak fit is not to be trusted (no
    peak: the fitted centre ends at the edge) or fails (a fit range in omega that holds no point of the scans), with the
    Area of the hand sum, and the same Area either way. The fit column still says what the peak fit was."""
    from cclFit import NO_PEAK, handArea
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    other = [16, 13, 9, 11, 15, 9, 16, 13, 8, 13, 11, 10, 13, 14, 12, 13, 14, 8, 13, 14, 16]
    weak = np.array(other) + np.round(4.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2))
    text = PEAK.replace('{counts}', block(NO_PEAK), 1).replace('{counts}', block(weak), 1)
    tab.setOptions(monitor=1000.0, lorentz=False, areaError='counted')
    endPoints(tab)
    tab.openFiles([write(tmp_path, text, 'zebra2026n000009.ccl')])
    hand = [handArea(NO_PEAK, 3), handArea(weak, 3)]
    for fitFrom, fitTo, said in (('', '', 'no peak'), ('-0.1', '0.1', 'failed')):      # 'no peak': the width model
        tab.setOptions(fitFrom=fitFrom, fitTo=fitTo)
        tab.tickAll()
        tab.fitTicked()
        assert tab.table.item(0, 14).text() == said and tab.ticked() == [0, 1] and tab.exported() == [0, 1], said
        for row in (0, 1):
            assert np.allclose(tab.intensities[row], hand[row], rtol=1e-9, atol=0), (said, row)
        assert tab.table.item(0, 15).text() == '%.2f' % hand[0][0], 'not bracketed: the Area is not in doubt'
        if said == 'failed':                                   # a 'no peak' fit is trusted: no need to say it
            assert 'does not need the peak fit' in tab.table.item(0, 15).toolTip()
    assert tab.table.item(1, 14).text() == 'failed' and '0 points in the fit range' in tab.table.item(1, 14).toolTip()
    tab.functionRadio.setChecked(True)
    assert tab.exported() == [] and '2 ticked scans have no intensity' in tab.previewText.toPlainText(), \
        'Function needs the peak fit'


def test_the_area_tooltip_and_the_note_say_what_the_area_is(window, tmp_path):
    """Area above a fitted background is a Simpson sum minus that background; above the end points a plain sum
    minus their mean. The tooltips of Integrate and Compare and the note follow the background of the model."""
    tab = window.pointTab
    for radio in (tab.areaRadio, tab.comparePage.areaRadio):
        assert 'minus the fitted background' in radio.toolTip()
    endPoints(tab)
    for radio in (tab.areaRadio, tab.comparePage.areaRadio):
        assert 'minus the mean of the 3 points at each end' in radio.toolTip() and 'fitted' not in radio.toolTip()
    tab.openFiles([peakFile(tmp_path)])
    tab.fitTicked()
    note = tab.exportNote()
    assert 'plain sum of the counts' in note and 'mean of the 3 points at each end' in note and 'Simpson' not in note


def test_files_opened_in_either_order_merge_the_same_scans(window, tmp_path):
    """One file measures a reflection twice (other counts, the same angles), another one other reflection.
    Opened in either order, the two scans of the first are merged into one, the mean of their counts, and two rows are
    written."""
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    counts = np.round(12.0 + 30.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2))
    scan = lambda n, minute: ('   %d   0.000   1.000   0.000   20.00   10.00    0.00       0    0.00\n 21  0.1000      1000'
                              '   1.500     0.000000 2001-02-03 04:%02d:06 om  0.1000\n' % (n, minute))
    once = write(tmp_path, PEAK.split('   1   0.000')[0].replace('{counts}', block(counts)), 'zebra2026n000001.ccl')
    twice = write(tmp_path, HEADER.format(mode='nb') + scan(1, 8) + block(counts) + '\n' + scan(2, 9) +
                  block(counts + 2) + '\n', 'zebra2026n000002.ccl')

    def written():
        return sorted((tab.scans[r].hklText(), len(tab.scans[r].merged), tuple(tab.scans[r].normalised(1000.0)[0]))
                      for r in tab.ticked())

    tab.openFiles([once, twice])
    first = written()
    tab.openFiles([twice, once])
    assert first == written() and tab.table.rowCount() == 3
    assert [w[:2] for w in first] == [('-1 0 0', 0), ('0 1 0', 1)] and np.allclose(first[1][2], counts + 1)


def test_a_scan_along_another_motor_than_omega_is_not_written_and_the_preview_says_why(window, tmp_path):
    """A .dat scan along h with h, k, l columns: integrated along h, its 'Area' is not an omega integral, nor is
    the Lorentz factor of an omega scan its own; it is not written, and the preview and the note say why."""
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    head = DAT.format(planned=11, mode='nb', counting='Monitor').split('Scanning Variables')[0]
    rows = ''.join('%d   %.3f   2.000   0.000   %.3f    5000.000   150000.000   1.200\n' % (
        i, -0.05 + 0.01 * i, 20 + 400 * np.exp(-0.5 * ((i - 5) / 1.2) ** 2)) for i in range(11))
    along = write(tmp_path, head + 'Scanning Variables: h, Steps: 0.01\n11 Points, Mode: Monitor, Preset 5000.000000\n'
                  'NP  h  k  l  Counts     Monitor1   Proton     Time\n' + rows + 'END-OF-DATA\n', 'zebra2026n000004.dat')
    tab.openFiles([peakFile(tmp_path), along])
    assert tab.scans[2].motor == 'h' and tab.scans[2].hklText() == '0 2 0'
    tab.fitTicked()
    tab.table.item(2, 0).setCheckState(Qt.Checked)
    assert 2 in tab.intensities and tab.exported() == [0, 1]
    assert '1 ticked scan is along h, not omega' in tab.previewText.toPlainText()
    assert 'left out: 1 ticked scan along h, not omega' in tab.exportNote()


def test_an_angle_not_in_the_file_is_named_as_why_there_is_no_intensity(window, tmp_path):
    """A .dat file without gamma (or nu) has no Lorentz factor because the angle is not in the file, not
    because gamma is 0."""
    tab = window.pointTab
    pointTab = pytest.importorskip('DMCpyZEBRA.gui.pointTab')
    text = open(datPeak(tmp_path, 'zebra2026n000004.dat')).read()
    for number, (line, angle) in enumerate((('gamma_angle = 31.4\n', 'gamma'), ('nu = 3.5\n', 'nu')), start=5):
        assert line in text
        tab.openFiles([write(tmp_path, text.replace(line, ''), 'zebra2026n00000%d.dat' % number)])
        tab.fitTicked()
        assert tab.noIntensity[0] == 'no Lorentz factor: %s is not in the file' % angle
        assert tab.table.item(0, 15).toolTip() == tab.noIntensity[0] or 'is not in the file' in \
            tab.table.item(0, 15).toolTip()
    scan = tab.scans[0]
    scan.angles['nu'], scan.angles['gamma'] = 3.5, 0.0
    assert pointTab.whyNoIntensity(scan, True) == 'no Lorentz factor where gamma (2theta) is 0'


def test_with_the_end_point_background_a_peak_in_the_end_points_is_unticked(window, tmp_path):
    """On Integrate: Area above the end points stays ticked when the peak fit fails or warns, but not
    when the fitted peak reaches into the end points (a Gaussian of sigma 0.36 in a scan of +-1, 2.8 sigma, which by
    the forward model loses 11.6 % of its area): then Area itself is too low, so the scan is unticked and bracketed,
    and says why."""
    Qt = dmc_gui().QtCore.Qt
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    counts = 50.0 + 30.0 / (0.36 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.36) ** 2)
    tab.setOptions(lorentz=False)
    endPoints(tab)
    tab.openFiles([write(tmp_path, PEAK.split('   1   0.000')[0].replace('{counts}', block(counts)),
                         'zebra2026n000009.ccl')])
    tab.fitTicked()
    assert tab.table.item(0, 14).text() == 'check' and tab.table.item(0, 0).checkState() == Qt.Unchecked
    assert tab.exported() == [] and tab.table.item(0, 15).text().startswith('(')
    assert 'reaches into the end points' in tab.table.item(0, 15).toolTip()


def test_scans_at_two_wavelengths_are_not_written_into_one_file(window, tmp_path):
    """Two files of the same scans at 1.178 AA and 0.778 AA: not merged (other reflections at the same angles),
    and not written into one file, as two modes are not; the preview says why, and the note names each file's
    wavelength."""
    tab = window.pointTab
    first = peakFile(tmp_path)
    text = open(first).read().replace('wavelength             = 1.178', 'wavelength             = 0.778')
    second = write(tmp_path, text.replace('    12.00000', '    13.00000'), 'zebra2026n000010.ccl')
    tab.openFiles([first, second])
    assert tab.table.rowCount() == 4 and not any(s.merged for s in tab.scans)
    tab.fitTicked()
    assert tab.mixedWavelengths() and 'two wavelengths (1.178 AA and 0.778 AA)' in tab.previewText.toPlainText()
    assert tab.exportTo(str(tmp_path / 'out')) == [] and 'two wavelengths' in window.complaints[-1]
    assert 'zebra2026n000009.ccl (1.178 AA)' in tab.exportNote() and 'zebra2026n000010.ccl (0.778 AA)' in tab.exportNote()
    for row in (2, 3):
        tab.table.item(row, 0).setCheckState(dmc_gui().QtCore.Qt.Unchecked)
    assert not tab.mixedWavelengths() and [os.path.basename(p) for p in tab.exportTo(str(tmp_path / 'out'))] == [
        'out.comm', 'out_export.txt']


REAL_SET_VALUE = []


def progressSpy(monkeypatch, cancelAt=None):
    """What the progress pop-up of a fit was set to, (value, maximum, window-modal, label), each time; with cancelAt,
    Cancel is pressed when it reaches that value."""
    QtWidgets, Qt = dmc_gui().QtWidgets, dmc_gui().QtCore.Qt
    if not REAL_SET_VALUE:
        REAL_SET_VALUE.append(QtWidgets.QProgressDialog.setValue)     # Qt's own, not a spy set earlier in the test
    seen, real = [], REAL_SET_VALUE[0]

    def setValue(dialog, value):
        seen.append((value, dialog.maximum(), dialog.windowModality() == Qt.WindowModal, dialog.labelText()))
        real(dialog, value)
        if value == cancelAt:
            dialog.cancel()
    monkeypatch.setattr(QtWidgets.QProgressDialog, 'setValue', setValue)
    return seen


def noProgressLeft():
    QtWidgets = dmc_gui().QtWidgets
    return not [w for w in QtWidgets.QApplication.topLevelWidgets() if isinstance(w, QtWidgets.QProgressDialog)
                and w.isVisible()]


def test_fit_all_shows_how_far_it_is_and_cancel_keeps_the_fits_done(window, tmp_path, monkeypatch):
    """Fit all ticked fits scan by scan under a window-modal pop-up that says k of N and has Cancel, the window
    drawn between scans (it blocked the window for a minute on real files). Cancelled after two of six scans: those
    two keep their fits, the others are not fitted, the status says so, and no pop-up is left."""
    tab = window.pointTab
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + 30.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2)
    scans = ''.join('   %d   %d.000   0.000   0.000   30.00  %6.2f   10.00       0    0.00\n 21  0.1000      1000   1.500'
                    '     0.000000 2001-02-03 04:05:06 om  0.1000\n%s\n' % (n, n + 1, -40.0 + 10 * n, block(counts))
                    for n in range(6))
    tab.openFiles([write(tmp_path, HEADER.format(mode='nb') + scans, 'zebra2026n000009.ccl')])
    assert tab.table.rowCount() == 6
    said = []
    tab.statusMessage.connect(said.append)
    seen = progressSpy(monkeypatch, cancelAt=2)
    tab.fitTicked()
    assert sorted(tab.fits) == [0, 1] and 'cancelled after 2 of 6 scans' in said[-1], said[-1]
    assert seen[0][1:3] == (6, True) and seen[1][3] == 'Fitting scan 1 of 6...' and noProgressLeft()
    seen = progressSpy(monkeypatch)
    tab.fitTicked()
    assert sorted(tab.fits) == list(range(6)) and 'cancelled' not in said[-1] and seen[-1][0] == 6 and noProgressLeft()
