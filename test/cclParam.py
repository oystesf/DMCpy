# SPDX-License-Identifier: GPL-3.0-or-later
"""The parameter study: every fitted parameter with its error as lmfit names it, the table pyzebra 0.7.12 writes, and
the Parameter study page of the Point detector tab; on made-up scans."""
import os
import tempfile
import warnings

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import cclExport, cclFit, cclRead  # noqa: E402

from cclRead import DAT, HEADER, write  # noqa: E402


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


def gaussianScan(folder, area=30.0, sigma=0.15):
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / sigma) ** 2)
    text = HEADER.format(mode='nb') + """   0  -1.000   0.000   0.000   30.00   0.00   10.00       0    0.00
 21  0.1000      1000   1.500     0.000000 2001-02-03 04:05:06 om  0.1000
""" + '\n'.join(''.join('%12.5f' % c for c in counts[i:i + 10]) for i in range(0, 21, 10)) + '\n'
    return cclRead.readCcl(write(folder, text, 'zebra2026n000009.ccl')).scans[0]


def test_every_parameter_with_lmfits_names_and_the_derived_ones(tmp_path):
    scan = gaussianScan(tmp_path)
    fit = quiet(cclFit.fitScan, scan)
    rows = fit.exportParameters()
    assert [n for n, _, _ in rows] == ['f0_slope', 'f0_intercept', 'f1_amplitude', 'f1_center', 'f1_sigma', 'f1_fwhm',
                                       'f1_height']
    v = {n: (value, error) for n, value, error in rows}
    assert v['f0_slope'] == (0.0, 0.0) and np.isclose(v['f1_sigma'][0], 0.15)
    assert np.isclose(v['f1_fwhm'][0], 2.35482 * 0.15) and np.isclose(v['f1_fwhm'][1], 2.35482 * fit.errors['sigma'])
    assert np.isclose(v['f1_height'][0], 0.3989423 * 3000.0 / 0.15)
    voigt = quiet(cclFit.fitScan, scan, peaks=['Voigt', 'pseudo-Voigt'])
    names = [n for n, _, _ in voigt.exportParameters()]
    assert names[2:8] == ['f1_amplitude', 'f1_center', 'f1_sigma', 'f1_gamma', 'f1_fwhm', 'f1_height']
    assert names[8:] == ['f2_amplitude', 'f2_center', 'f2_sigma', 'f2_fraction', 'f2_fwhm', 'f2_height']
    v = {n: (value, error) for n, value, error in voigt.exportParameters()}
    assert v['f1_gamma'][0] == v['f1_sigma'][0] and np.isclose(v['f1_gamma'][1], v['f1_sigma'][1], rtol=1e-4), \
        'a gamma tied to sigma has its error'


def test_the_table_has_pyzebras_columns(tmp_path):
    fit = quiet(cclFit.fitScan, gaussianScan(tmp_path))
    text = cclExport.paramStudyContents([(1.5, fit, 'a.dat'), (2.0, None, 'b.dat'), (0.0, fit, 'c.dat')])
    header, first, last = text.splitlines()
    assert header.startswith('param       f0_slope            std_f0_slope        f0_intercept') and header.endswith('file')
    assert first.startswith('1.50        0.00                0.00                ') and first.endswith('a.dat')
    assert last.startswith('0.00 ') and last.endswith('c.dat'), 'a scan without a fit is left out; a parameter 0 is not'
    assert len(first) == 12 + 20 * 14 + len('a.dat')


def test_the_parameters_are_given_per_the_monitor_asked_for(tmp_path):
    """A Gaussian of area 30 counts x degrees and sigma 0.15 on 12 counts per point at monitor 1000, fitted per
    monitor 1000 and given per monitor 2000: amplitude, height and background twice, with their errors; centre, sigma
    and fwhm as they are."""
    fit = quiet(cclFit.fitScan, gaussianScan(tmp_path), 1000.0)
    own = {n: (v, e) for n, v, e in fit.exportParameters()}
    double = {n: (v, e) for n, v, e in fit.exportParameters(2000.0)}
    assert np.isclose(own['f1_amplitude'][0], 30.0, rtol=1e-4) and np.isclose(double['f1_amplitude'][0], 60.0, rtol=1e-4)
    assert np.isclose(double['f0_intercept'][0], 24.0, rtol=1e-4)
    assert np.isclose(double['f1_height'][0], 2 * 30.0 / (0.15 * np.sqrt(2 * np.pi)), rtol=1e-4)
    for name in ('f1_center', 'f1_sigma', 'f1_fwhm'):
        assert double[name] == own[name], name
    for name in ('f0_slope', 'f0_intercept', 'f1_amplitude', 'f1_height'):
        assert np.isclose(double[name][1], 2 * own[name][1]), name
    header, line = cclExport.paramStudyContents([(1.5, fit, 'a.dat')], 2000.0).splitlines()
    assert abs(float(line.split()[header.split().index('f1_amplitude')]) - 60.0) < 0.01


# --- the page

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
    yield win
    win.close()


def twoMotors(folder, name, T):
    """A .dat scan of om and se_mf together, a peak along both."""
    text = DAT.format(planned=9, mode='nb', counting='Monitor').replace('Scanning Variables: om, Steps: 0.2',
                                                                      'Scanning Variables: om, se_mf, Steps: 0.1 0.05')
    text = text.replace('temperature            = 1.5', 'temperature            = %s' % T)
    rows = ''.join('%d   %.4f %.3f %.3f    5000.000   150000.000   1.200\n' % (
        i, -0.4 + 0.1 * i, 0.05 * i, 20 + 400 * np.exp(-0.5 * ((i - 4) / 1.2) ** 2)) for i in range(9))
    head, tail = text.split('NP  om       Counts     Monitor1   Proton     Time\n')
    text = head + 'NP  om  se_mf  Counts     Monitor1   Proton     Time\n' + rows + 'END-OF-DATA\n'
    return write(folder, text, name)


def test_the_page_studies_scans_against_a_parameter(window, tmp_path):
    gui = dmc_gui()
    page = window.pointTab.paramPage
    assert window.pointTab.pages.tabText(2) == 'Parameter study' and page.findChildren(gui.QtWidgets.QComboBox) == []
    for i, T in enumerate((1.5, 3.0, 4.5)):
        twoMotors(tmp_path, 'zebra2026n00000%d.dat' % (i + 1), T)
    window.filesTab.folderEdit.setText(str(tmp_path))
    window.pointTab.listFolder()
    assert page.fileList.count() == 3
    page.fileList.selectAll()
    page.openSelected()
    assert page.table.rowCount() == 3 and sorted(page.motorRadios) == ['om', 'se_mf'] and page.motor() == 'om'
    assert [page.table.item(r, 5).text() for r in range(3)] == ['1.5', '3', '4.5']
    page.motorRadios['se_mf'].setChecked(True)
    assert all(s.motor == 'se_mf' for s in page.scans) and np.allclose(page.scans[0].x, 0.05 * np.arange(9))
    page.fitTicked()
    assert [page.table.item(r, 6).text() for r in range(3)] == ['yes'] * 3 and page.fitParameter() == 'f1_amplitude'
    assert page.previewText.toPlainText().splitlines()[1].startswith('1.50')
    for name in ('all scans', 'map', 'fitted parameter'):
        page.plots.setCurrentIndex([page.plots.tabText(i) for i in range(4)].index(name))
        assert page.canvases[name].figure.axes, name
    assert page.canvases['map'].figure.axes[0].collections, 'the map is drawn'
    page.parameterRadios['typed'].setChecked(True)
    assert page.entries() == [] and page.table.item(0, 5).flags() & gui.QtCore.Qt.ItemIsEditable
    page.table.item(0, 5).setText('7.5')
    assert [e[0] for e in page.entries()] == [7.5]
    page.untickAll()
    assert page.entries() == []
    page.tickAll()
    paths = page.exportTo(str(tmp_path / 'study.txt'))
    assert open(paths[0]).read().splitlines()[1].startswith('7.50') and 'parameter: typed' in open(paths[1]).read()


def test_a_failed_fit_is_unticked_and_left_out_and_says_why(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    page = window.pointTab.paramPage
    twoMotors(tmp_path, 'zebra2026n000001.dat', 1.5)
    path = twoMotors(tmp_path, 'zebra2026n000002.dat', 3.0)
    text = open(path).read()
    head, rows = text.split('NP  om  se_mf  Counts     Monitor1   Proton     Time\n')
    rows = ''.join(rows.splitlines(True)[3:6]) + 'END-OF-DATA\n'          # 3 points: too few for a fit
    with open(path, 'w') as fh:
        fh.write(head + 'NP  om  se_mf  Counts     Monitor1   Proton     Time\n' + rows)
    page.openFiles([str(tmp_path / 'zebra2026n000001.dat'), path])
    assert page.table.rowCount() == 2 and page.ticked() == [0, 1]
    page.fitTicked()
    assert [page.table.item(r, 6).text() for r in range(2)] == ['yes', 'failed']
    assert page.table.item(1, 0).checkState() == Qt.Unchecked and page.table.item(1, 7).text() == ''
    assert page.table.item(1, 6).toolTip().startswith('The fit failed, so the scan was unticked')
    assert [e[2] for e in page.entries()] == ['zebra2026n000001.dat']


def test_scans_at_other_temperatures_are_points_of_the_study_not_merged(window, tmp_path):
    """A temperature study in steps of 0.3 K: each scan is a point of the study, never merged (the Integrate page merges
    scans within 5 % of T, at least 0.04 K)."""
    page = window.pointTab.paramPage
    paths = [twoMotors(tmp_path, 'zebra2026n00000%d.dat' % (i + 1), T) for i, T in enumerate((2.0, 2.3, 2.6, 2.9, 3.2))]
    page.openFiles(paths)
    assert page.table.rowCount() == 5 and page.ticked() == [0, 1, 2, 3, 4] and not any(s.merged for s in page.scans)
    page.fitTicked()
    assert [e[0] for e in page.entries()] == [2.0, 2.3, 2.6, 2.9, 3.2]
    page.openFiles(paths[:1], append=True)                    # the same file again: left out, not a sixth point
    assert page.table.rowCount() == 5


def test_a_typed_parameter_that_is_not_a_finite_number_is_refused(window, tmp_path):
    page = window.pointTab.paramPage
    page.openFiles([twoMotors(tmp_path, 'zebra2026n000001.dat', 1.5)])
    page.parameterRadios['typed'].setChecked(True)
    page.table.item(0, 5).setText('nan')
    assert 'finite number' in window.complaints[-1] and page.entries() == []


def test_the_note_names_the_motor_of_each_scan(window, tmp_path):
    """A .dat scan of se_mf and a .ccl scan of om in one study: each is fitted along its own motor, and the note says so."""
    page = window.pointTab.paramPage
    page.openFiles([twoMotors(tmp_path, 'zebra2026n000001.dat', 1.5), gaussianScan(tmp_path).source.path])
    page.motorRadios['se_mf'].setChecked(True)
    page.fitTicked()
    paths = page.exportTo(str(tmp_path / 'study.txt'))
    note = open(paths[1]).read()
    assert 'se_mf (1 scan)' in note and 'om (1 scan)' in note, note


def test_the_export_is_per_the_monitor_its_note_names(window, tmp_path):
    """Fitted per monitor 1000, then written with the monitor set to 2000: the amplitude of the Gaussian of area
    30 counts x degrees (at monitor 1000) is written as 60, and the value column and the note say per monitor 2000."""
    tab, page = window.pointTab, window.pointTab.paramPage
    tab.setOptions(monitor=1000.0)
    page.openFiles([gaussianScan(tmp_path).source.path])
    page.fitTicked()
    tab.setOptions(monitor=2000.0)
    assert page.fitParameter() == 'f1_amplitude' and page.table.item(0, 7).text().startswith('60 +-')
    paths = page.exportTo(str(tmp_path / 'study.txt'))
    header, line = open(paths[0]).read().splitlines()
    assert abs(float(line.split()[header.split().index('f1_amplitude')]) - 60.0) < 0.01
    assert 'per monitor: 2000' in open(paths[1]).read()


def test_fit_all_of_the_study_shows_how_far_it_is(window, tmp_path, monkeypatch):
    """On the parameter study: the scans are fitted under the same pop-up, k of N, and none is left."""
    from cclTab import noProgressLeft, progressSpy
    page = window.pointTab.paramPage
    page.openFiles([twoMotors(tmp_path, 'zebra2026n00000%d.dat' % (i + 1), T) for i, T in enumerate((1.5, 3.0, 4.5))])
    seen = progressSpy(monkeypatch)
    page.fitTicked()
    assert [s[0] for s in seen] == [0, 1, 2, 3] and seen[0][1:3] == (3, True) and len(page.fits) == 3
    assert noProgressLeft()
