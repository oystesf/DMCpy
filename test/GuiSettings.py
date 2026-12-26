# SPDX-License-Identifier: GPL-3.0-or-later
"""A broken settings file does not stop the window: a section of zebra_gui_config.json that is not of the kind the window
writes (null, a string or a list where a dict belongs, a word where a number belongs) takes its default, the rest is used,
and a message says which took its default. Made-up settings only. Needs PyQt5 or PySide2."""
import json
import os
import tempfile

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

GOOD = {'version': 1, 'folder': 'C:/made/up/beamtime', 'unitCell': [7.0, 7.0, 4.0, 90.0, 90.0, 120.0],
        'refs': {'q1': '0 0 0', 'q2': '0 0 0', 'hkl1': '1 0 0', 'hkl2': '0 0 1', 'p1': '1 1 0', 'p2': '0 0 1'},
        'measurement': {'temperatures': '1.5 10', 'fields': '', 'settle': 120.0}}

BROKEN = [('filters', None), ('filters', 'abc'), ('filters', [1, 2]), ('filters', {'tMin': 'cold'}),
          ('refs', None), ('refs', {'p1': 5}), ('planner', 'x'), ('planner', {'cell': 'abc'}), ('planner', {'mode': 'x'}),
          ('unitCell', 'abc'), ('unitCell', [1, 2]), ('monitorScale', 'big'), ('propagationBothSigns', 'yes'),
          ('measurement', {'settle': 'slow'}), ('measurement', {'templates': 'x'}), ('measurement', None),
          ('fonts', [1]), ('fonts', {'window': 'big'}), ('regions', 'x'), ('regions', [5]),
          ('panelCalibration', {'gamma0': 'abc'}), ('panelCalibration', None), ('ubPredict', 'x'),
          ('ubPredict', {'radius': 'wide'}), ('folder', 5), ('integrate', 'x'), ('integrate', {'radial': 'wide'}),
          ('ubSearch', [1]), ('ubSearch', {'maskAluminium': 1})]


@pytest.fixture(scope='module')
def gui():
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    return dmc_gui, app


def started(gui, tmp_path, monkeypatch, blob, raw=None):
    dmc_gui, _app = gui
    path = tmp_path / 'zebra_gui_config.json'
    path.write_text(raw if raw is not None else json.dumps(blob))
    monkeypatch.setenv('DMCGUI_CONFIG', str(path))
    for name in ('errorBox', 'noteBox', 'reportException'):
        monkeypatch.setattr(dmc_gui, name, lambda *args: None)
    win = dmc_gui.MainWindow()
    win.autosave = False
    return win


def said(win):
    return win.status.currentMessage()


@pytest.mark.parametrize('key, value', BROKEN, ids=['%s=%s' % (k, json.dumps(v)) for k, v in BROKEN])
def test_a_broken_section_takes_its_default_and_the_rest_is_used(gui, tmp_path, monkeypatch, key, value):
    blob = dict(GOOD)
    blob[key] = value
    win = started(gui, tmp_path, monkeypatch, blob)
    try:
        if key != 'folder':
            assert win.filesTab.folderEdit.text() == GOOD['folder']
        if key != 'unitCell':
            assert win.sampleTab.unitCell() == pytest.approx(GOOD['unitCell'])
        if key != 'refs':
            assert win.sampleTab.p1Edit.text() == '1 1 0'
        if key != 'measurement':
            assert win.measurementTab.tempEdit.text() == '1.5 10'
        text = said(win)
        assert key in text and 'default' in text, text
    finally:
        win.close()


@pytest.mark.parametrize('raw', ['[1, 2]', 'null', '"settings"', '3'])
def test_a_file_that_is_not_settings_at_all_gives_the_defaults(gui, tmp_path, monkeypatch, raw):
    win = started(gui, tmp_path, monkeypatch, None, raw=raw)
    try:
        assert win.filesTab.folderEdit.text() == ''
        assert 'default' in said(win), said(win)
    finally:
        win.close()


def test_good_settings_are_used_without_a_word(gui, tmp_path, monkeypatch):
    win = started(gui, tmp_path, monkeypatch, GOOD)
    try:
        assert win.filesTab.folderEdit.text() == GOOD['folder'] and win.sampleTab.p1Edit.text() == '1 1 0'
        assert 'default' not in said(win), said(win)
        written = win.configDict()                  # what the window writes, read back, is used whole and quietly
    finally:
        win.close()
    win = started(gui, tmp_path, monkeypatch, json.loads(json.dumps(written)))
    try:
        assert win.filesTab.folderEdit.text() == GOOD['folder'] and 'default' not in said(win), said(win)
    finally:
        win.close()


def test_settings_of_the_right_kinds_that_still_cannot_be_applied_give_the_defaults(gui, tmp_path, monkeypatch):
    dmc_gui, _app = gui
    original, calls = dmc_gui.UBTab.setPredictSettings, []

    def once(tab, settings):
        calls.append(settings)
        if len(calls) == 1:
            raise ValueError('made up')
        return original(tab, settings)
    monkeypatch.setattr(dmc_gui.UBTab, 'setPredictSettings', once)
    win = started(gui, tmp_path, monkeypatch, GOOD)
    try:
        assert len(calls) == 2 and win.filesTab.folderEdit.text() == ''
        assert 'could not be applied (ValueError: made up)' in said(win) and 'defaults' in said(win), said(win)
    finally:
        win.close()


@pytest.mark.parametrize('value', [None, 'x', [1], {'monitor': 'many', 'model': 'x'}])
def test_a_broken_point_detector_section_does_not_stop_the_window(gui, tmp_path, monkeypatch, value):
    blob = dict(GOOD, point=value)          # the tab of the point detector, where there is one, checks its own section
    win = started(gui, tmp_path, monkeypatch, blob)
    try:
        assert win.filesTab.folderEdit.text() == GOOD['folder'] and win.sampleTab.p1Edit.text() == '1 1 0'
    finally:
        win.close()


def test_the_integrate_and_peak_search_settings_are_saved_and_come_back(gui, tmp_path, monkeypatch):
    """Ported from DMC to ZEBRA: the settings of the Integrate tab (with ZEBRA's
    peak and shell of shape and its peak search) and of the peak search on the UB tab were neither saved nor restored.
    Changed, written, and a new window started on the file: the same values. A file without the two blocks (GOOD, as
    files were written before) loads quietly with the defaults. A start is on shape whatever method was saved (Load
    settings takes it: the test after this one). The
    solid angle stays off on ZEBRA (its files have no detector normalisation) whatever the file says."""
    from DMCpyZEBRA import Integration
    win = started(gui, tmp_path, monkeypatch, GOOD)
    try:
        tab, ub = win.integrateTab, win.ubTab
        assert 'default' not in said(win), said(win)
        assert tab.fromPeaks.isChecked() and tab.radial.value() == pytest.approx(Integration.RADIAL)
        assert tab.peakSigmas.value() == pytest.approx(Integration.SHAPE_PEAK) and not tab.solidAngleBox.isChecked()
        assert tab.searchA3.value() == pytest.approx(Integration.SEARCH_A3) and tab.searchPixels.value() == Integration.SEARCH_PIXELS
        assert tab.skipBox.isChecked() and not tab.mergeBox.isChecked() and not ub.maskAl.isChecked()
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('1 1 0; 0 0 6')
        for box, value in ((tab.radial, 0.051), (tab.transverse, 0.062), (tab.vertical, 0.173), (tab.shell, 2.5),
                           (tab.peakSigmas, 4.0), (tab.shellSigmas, 6.0), (tab.searchA3, 0.8), (tab.searchPixels, 9),
                           (ub.searchSigmas, 12.0), (ub.indexTolerance, 0.05)):
            box.setValue(value)
        for box, on in ((tab.mergeBox, True), (tab.skipBox, False), (ub.maskAl, True), (ub.maskCu, True)):
            box.setChecked(on)
        tab.methodButtons['box'].setChecked(True)
        win.writeConfig()
        written = json.loads(open(win.configPath()).read())
    finally:
        win.close()
    written['integrate']['solidAngle'] = True           # as DMC writes it
    win = started(gui, tmp_path, monkeypatch, written)
    try:
        tab, ub = win.integrateTab, win.ubTab
        assert 'default' not in said(win), said(win)
        assert tab.fromTyped.isChecked() and tab.typedEdit.toPlainText() == '1 1 0; 0 0 6'
        assert [box.value() for box in (tab.radial, tab.transverse, tab.vertical, tab.shell, tab.peakSigmas,
                                        tab.shellSigmas, tab.searchA3, tab.searchPixels, ub.searchSigmas,
                                        ub.indexTolerance)] == pytest.approx([0.051, 0.062, 0.173, 2.5, 4.0, 6.0, 0.8, 9, 12.0, 0.05])
        assert tab.mergeBox.isChecked() and not tab.skipBox.isChecked() and ub.maskAl.isChecked() and ub.maskCu.isChecked()
        assert not tab.solidAngleBox.isChecked() and not tab.solidAngleBox.isEnabled()
        assert tab.method() == 'shape'
    finally:
        win.close()


def test_load_settings_starts_on_the_saved_method_and_a_plain_start_on_shape(gui, tmp_path, monkeypatch):
    """The window starts on the shape method, as before, also on the
    settings it reads at the start; a saved settings file opened with Load settings... starts on the method that was in
    use when it was saved, one under Settings ("other methods") too. A method this window does not have, or none, starts
    on shape, as DMC's Load does."""
    dmc_gui, _app = gui
    win = started(gui, tmp_path, monkeypatch, GOOD)
    try:
        win.integrateTab.methodButtons['gaussian'].setChecked(True)
        win.writeConfig()
        written = json.loads(open(win.configPath()).read())
    finally:
        win.close()
    assert written['integrate']['method'] == 'gaussian'
    saved = tmp_path / 'saved_session.json'
    monkeypatch.setattr(dmc_gui.QtWidgets.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(saved), ''))

    def load(method):
        integrate = dict(written['integrate'], method=method) if method is not None else \
            {k: v for k, v in written['integrate'].items() if k != 'method'}
        saved.write_text(json.dumps(dict(written, integrate=integrate)))
        win.loadConfigDialog()
        return win.integrateTab.method()
    win = started(gui, tmp_path, monkeypatch, written)
    try:
        assert win.integrateTab.method() == 'shape'
        assert load('gaussian') == 'gaussian'
        assert load('box') == 'box' and load('intArea') == 'intArea'
        assert load('made up') == 'shape'
        assert load('intArea') == 'intArea' and load(None) == 'shape'
        assert win.integrateTab.radial.value() == pytest.approx(written['integrate']['radial'])
    finally:
        win.close()
