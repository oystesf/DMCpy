# SPDX-License-Identifier: MPL-2.0
"""The projection vectors of the Sample tab and the orientation of the Planner tab.

Driven offscreen, as test/GuiTabs.py. Needs PyQt5 or PySide2 and the tutorial
scans dmc2022n012105 and 12106 (looked for as in test/GuiTabs.py); the tests
that need data are skipped without them, the others need only Qt.
"""

import pytest as _pytest
from DMCpyZEBRA import flatPanel as _flatPanel


@_pytest.fixture(autouse=True)
def detectorOfDMC(monkeypatch):
    """DMC's own tests: the detector is DMC's upright cylinder. Planning without a file needs DMC's DataFile: skipped."""
    monkeypatch.setattr(_flatPanel, 'CYLINDER', True)
    from DMCpyZEBRA.gui import dmccore as _dmccore
    monkeypatch.setattr(_dmccore, 'defaultTwoTheta',
                        lambda: _pytest.skip("the planner without a file needs DMC's DataFile, which this package does not have"))

import contextlib
import io
import os
import sys
import tempfile
import types
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ.setdefault('DMCGUI_CACHE', tempfile.mkdtemp())

CELL = [7.218, 7.218, 18.183, 90.0, 90.0, 120.0]
Q1, Q2, HKL1, HKL2 = '-1.4275 1.0299 -0.0055', '-1.2240 -1.6901 -0.0175', '1 1 0', '0 0 6'
_cache = {}


def skip(reason):
    try:
        import pytest
    except ImportError:
        return 'skipped'
    pytest.skip(reason)


def folder():
    for candidate in (os.path.join('data', 'SC'), os.environ.get('DMCPY_TEST_DATA', ''),
                      os.path.join(HERE, '..', 'data', 'SC'),
                      os.path.join(HERE, '..', '..', 'DMCpyZEBRA_tutorial_data', 'SC')):
        if candidate and all(os.path.exists(os.path.join(candidate, 'dmc2022n0%d.hdf' % n)) for n in (12105, 12106)):
            return os.path.abspath(candidate)
    return None


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def gui():
    if 'gui' not in _cache:
        try:
            from DMCpyZEBRA.gui import dmc_gui
        except (ImportError, SystemExit):
            dmc_gui = None
        _cache['gui'] = dmc_gui
        if dmc_gui is not None:
            _cache['app'] = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    return _cache['gui']


@contextlib.contextmanager
def boxes(answer=True):
    """Message boxes answered by stubs (and put back afterwards: other test
    modules keep their own stubs on the module)."""
    module = gui()
    complaints, asked = [], []
    saved = module.errorBox, module.confirmBox
    module.choiceBox = lambda parent, title, text, yes, no: True
    module.errorBox = lambda parent, title, text: complaints.append(text)
    module.confirmBox = lambda parent, title, text: asked.append(text) or answer
    try:
        yield complaints, asked
    finally:
        module.errorBox, module.confirmBox = saved


def loadDataSet():
    from DMCpyZEBRA import DataFile, DataSet
    return quiet(DataSet.DataSet, [quiet(DataFile.loadDataFile, os.path.join(folder(), 'dmc2022n0%d.hdf' % n),
                                         unitCell=np.array(CELL)) for n in (12105, 12106)])


def window(data):
    """A new main window; with the two scans loaded and the reflections of the
    tutorial typed on the Sample tab when data is True. None without Qt or data."""
    module = gui()
    if module is None or (data and folder() is None):
        return None
    win = module.MainWindow()
    s = win.sampleTab
    s.height.setValue(0.0)
    s.monitorScale.setValue(1.0)
    s.setUnitCell(CELL)
    if data:
        win._dataLoaded(loadDataSet())
    s.q1Edit.setText(Q1)
    s.q2Edit.setText(Q2)
    s.hkl1Edit.setText(HKL1)
    s.hkl2Edit.setText(HKL2)
    return win


def columns(sample):
    return np.asarray(sample.projectionVectors, dtype=float)


# --------------------------------------------------------------------------- #
#  Part 1: the Sample tab
# --------------------------------------------------------------------------- #

def test_the_old_view_button_is_gone_and_the_group_box_has_its_own_widgets():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    s = win.sampleTab
    assert not hasattr(s, 'viewButton') and not hasattr(s, 'applyView')
    assert s.setProjectionButton.text() == 'Set projection vectors' and s.alignButton.text() == 'Apply UB'
    titles = [b.title() for b in s.findChildren(_cache['gui'].QtWidgets.QGroupBox)]
    assert 'projection vectors' in titles and 'UB from two reflections' in titles
    # with nothing set the label says so and that there is no UB
    assert s.projection is None and 'no UB applied' in s.projectionLabel.text()


def test_the_button_works_without_a_ub_and_without_files_and_the_label_says_what_is_set():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('0 1 0')
        s.setProjection()
        assert complaints == [] and s.projection == ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        text = s.projectionLabel.text()
        assert 'p1 = (1 0 0)' in text and 'p2 = (0 1 0)' in text and 'p3 = ' in text
        assert 'angle between p1 and p2 = 60.00 deg' in text and 'no UB applied' in text
        s.p1Edit.setText('1 1 0')
        s.p2Edit.setText('0 0 1')
        s.setProjection()
        text = s.projectionLabel.text()
        assert 'p1 = (1 1 0)' in text and 'angle between p1 and p2 = 90.00 deg' in text
        p3 = [float(v) for v in text.split('p3 = (')[1].split(')')[0].split()]
        from DMCpyZEBRA import UB
        B = UB.bMatrix(CELL)
        assert abs(np.dot(B @ p3, B @ [1, 1, 0])) < 1e-6 and abs(np.dot(B @ p3, B @ [0, 0, 1])) < 1e-6


def test_the_button_without_a_ub_stores_the_vectors_on_the_samples_of_the_files():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        assert not s.ubApplied
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        assert complaints == [] and not s.ubApplied
        for sample in win.ds.sample:
            assert np.allclose(columns(sample)[:, 0], [0, 0, 1]) and np.allclose(columns(sample)[:, 1], [1, 1, 0])
            assert np.allclose(sample.P1, [0, 0, 1]) and np.allclose(sample.P2, [1, 1, 0])
        assert 'no UB applied' in s.projectionLabel.text() and 'p1 = (0 0 1)' in s.projectionLabel.text()
        # new files get the vectors too, so that they are there when a UB is applied
        win._dataLoaded(loadDataSet())
        assert np.allclose(columns(win.ds[0].sample)[:, 0], [0, 0, 1])
        # and the first UB applied to them keeps the vectors that were set
        quiet(s.applyUB)
        assert s.ubApplied and complaints == [], complaints
        for sample in win.ds.sample:
            assert np.allclose(columns(sample)[:, 0], [0, 0, 1]) and np.allclose(columns(sample)[:, 1], [1, 1, 0])
        assert 'UB applied: two reflections' in s.projectionLabel.text()
        assert 'p1 = (0 0 1)' in s.projectionLabel.text()


def test_the_button_with_a_ub_sets_the_vectors_and_leaves_the_ub():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        quiet(s.applyUB)
        assert s.ubApplied
        ub = np.array(win.ds[0].sample.UB)
        s.p1Edit.setText('1 1 0')
        s.p2Edit.setText('0 0 1')
        s.setProjection()
        assert complaints == [] and np.allclose(win.ds[0].sample.UB, ub)
        assert np.allclose(columns(win.ds[0].sample)[:, 0], [1, 1, 0]) and np.allclose(columns(win.ds[0].sample)[:, 1], [0, 0, 1])
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        assert np.allclose(columns(win.ds[0].sample)[:, 0], [0, 0, 1]) and np.allclose(win.ds[0].sample.UB, ub)
        # DMCpyZEBRA's own call gives the same ROT and projection vectors
        from DMCpyZEBRA import DataSet
        ref = loadDataSet()
        quiet(ref.alignToRefs, q1=[float(v) for v in Q1.split()], q2=[float(v) for v in Q2.split()],
              HKL1=[1, 1, 0], HKL2=[0, 0, 6])
        ref.setProjectionVectors([0, 0, 1], [1, 1, 0], p3=None)
        assert np.allclose(columns(ref[0].sample), columns(win.ds[0].sample))
        assert np.allclose(ref[0].sample.ROT, win.ds[0].sample.ROT)
        assert 'UB applied: two reflections' in s.projectionLabel.text()


def test_bad_vectors_give_an_error_box_and_nothing_is_stored():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('0 1 0')
        s.setProjection()
        good = s.projection
        assert good is not None and complaints == []
        before = np.array(columns(win.ds[0].sample))
        for p1, p2 in (('1 0 0', '2 0 0'), ('0 0 0', '1 0 0'), ('1 0 0', '0 0 0'), ('a b c', '1 0 0'),
                       ('1 0 0', '1 0'), ('nan 0 0', '0 1 0'), ('inf 0 0', '0 1 0'), ('', ''), ('1 0 0', '')):
            n = len(complaints)
            s.p1Edit.setText(p1)
            s.p2Edit.setText(p2)
            s.setProjection()
            assert len(complaints) == n + 1, (p1, p2)
            assert s.projection == good and np.allclose(columns(win.ds[0].sample), before), (p1, p2)
        assert 'parallel' in ' '.join(complaints)
    # also without data
    win = window(False)
    s = win.sampleTab
    with boxes() as (complaints, asked):
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('-1 0 0')
        s.setProjection()
        assert len(complaints) == 1 and s.projection is None


def test_apply_ub_leaves_the_vectors_and_empty_fields_default_to_the_reflections():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        # typed vectors stay
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        quiet(s.applyUB)
        assert complaints == [] and s.ubApplied
        assert s.projection == ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0])
        assert s.p1Edit.text() == '0 0 1' and s.p2Edit.text() == '1 1 0'
        assert np.allclose(columns(win.ds[0].sample)[:, 0], [0, 0, 1]) and np.allclose(columns(win.ds[0].sample)[:, 1], [1, 1, 0])
        # the button first, then Apply UB with the fields untouched: the same
        s.p1Edit.setText('1 -1 0')
        s.p2Edit.setText('0 0 1')
        s.setProjection()
        quiet(s.applyUB)
        assert np.allclose(columns(win.ds[0].sample)[:, 0], [1, -1, 0]) and s.projection == ([1.0, -1.0, 0.0], [0.0, 0.0, 1.0])
        # both empty: the two reflections, as the shortest indices, as before
        s.p1Edit.setText('')
        s.p2Edit.setText('')
        quiet(s.applyUB)
        assert complaints == [], complaints
        assert s.projection == ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        assert np.allclose(columns(win.ds[0].sample)[:, 0], [1, 1, 0]) and np.allclose(columns(win.ds[0].sample)[:, 1], [0, 0, 1])
        s.p1Edit.setText('')


def test_apply_ub_from_two_reflections_with_empty_fields_is_what_it_was():
    """The UB and the projection vectors are those of DataSet.alignToRefs followed by
    setProjectionVectors with the shortest indices of the two reflections (the
    old applyUB)."""
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    from DMCpyZEBRA import UB
    with boxes() as (complaints, asked):
        s.hkl1Edit.setText('3 3 0')
        s.hkl2Edit.setText('0 0 6')
        s.q1Edit.setText('-1.4275 1.0299 -0.0055')
        s.q2Edit.setText('-1.2240 -1.6901 -0.0175')
        asked_before = len(asked)
        quiet(s.applyUB)
        assert s.ubApplied, complaints + asked
        ref = loadDataSet()
        quiet(ref.alignToRefs, q1=[-1.4275, 1.0299, -0.0055], q2=[-1.2240, -1.6901, -0.0175], HKL1=[3, 3, 0], HKL2=[0, 0, 6])
        ref.setProjectionVectors([1, 1, 0], [0, 0, 1], p3=None)
        for got, want in zip(win.ds, ref):
            assert np.array_equal(np.asarray(got.sample.UB), np.asarray(want.sample.UB))
            assert np.array_equal(columns(got.sample), columns(want.sample))
            assert np.array_equal(np.asarray(got.sample.ROT), np.asarray(want.sample.ROT))


def test_the_label_follows_the_ub_in_use_and_the_report_still_shows_the_vectors():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        quiet(s.applyUB)
        text = s.projectionLabel.text()
        assert text.count('p1 =') == 1 and 'p2 =' in text and 'p3 =' in text and 'angle' in text
        assert 'UB applied: two reflections, (1 1 0) and (0 0 6)' in text
        assert 'projection vectors (columns are p1, p2, p3):' in s.report.toPlainText()
        s.dataReplaced()
        assert 'no UB applied' in s.projectionLabel.text()


def test_an_old_saved_configuration_still_loads():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    blob = win.configDict()
    blob.pop('planner', None)               # a file written before the planner had its own fields
    blob['refs'] = {'q1': '1 0 0', 'q2': '0 1 0', 'hkl1': '1 0 0', 'hkl2': '0 0 1', 'p1': '0 0 1', 'p2': '1 1 0'}
    blob['unitCell'] = CELL
    with boxes() as (complaints, asked):
        win.applyConfig(blob)
        s = win.sampleTab
        assert complaints == [] and s.p1Edit.text() == '0 0 1' and s.p2Edit.text() == '1 1 0'
        assert s.unitCell() == CELL
        # loading only fills the fields, as before
        assert s.projection is None
        win2 = window(False)
        win2.applyConfig(blob)
        assert win2.sampleTab.projection is None and complaints == []
        assert win2.plannerTab.orientCombo.currentIndex() == 0


# --------------------------------------------------------------------------- #
#  Part 2: the Planner tab
# --------------------------------------------------------------------------- #

def cellMode(win, p1='1 1 0', p2='0 0 1', cell=CELL, wavelength='', offset=0.0):
    t = win.plannerTab
    t.orientCombo.setCurrentIndex(1)
    for w, v in zip(t.cellEdits, cell):
        w.setValue(float(v))
    t.p1Edit.setText(p1)
    t.p2Edit.setText(p2)
    t.a3Shift.setValue(offset)
    t.wavelengthEdit.setText(wavelength)
    return t


def key(r):
    return (r['H'], r['K'], r['L'])


def test_the_planner_has_the_orientation_group_with_its_defaults():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    QtWidgets = _cache['gui'].QtWidgets
    assert 'orientation' in [b.title() for b in t.findChildren(QtWidgets.QGroupBox)]
    assert [t.orientCombo.itemText(i) for i in range(t.orientCombo.count())] == ['UB of the data', 'cell and projection vectors']
    assert t.orientCombo.currentIndex() == 0 and len(t.cellEdits) == 6
    assert t.a3Shift.value() == 0.0 and t.wavelengthEdit.text() == '' and t.wavelengthEdit.placeholderText() == 'type it'
    assert t.fromSampleButton.text() == 'from the Sample tab'


def test_without_files_the_planner_works_from_the_boxes_and_the_default_detector():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    from DMCpyZEBRA.gui import dmccore
    t = cellMode(win)
    with boxes() as (complaints, asked):
        # the wavelength must be typed
        quiet(t.compute)
        assert len(complaints) == 1 and 'wavelength' in complaints[0] and t.reflections == []
        t.wavelengthEdit.setText('2.4')
        quiet(t.compute)
        assert len(complaints) == 1, complaints
        assert len(t.reflections) > 20 and abs(t.Ki - 2 * np.pi / 2.4) < 1e-12
        # the detector range is DMCpyZEBRA's own for a file: a width of 132 deg from the position
        # (read off a file when there is data, so that no number is typed here)
        qMin, qMax = dmccore.qRange(dmccore.defaultTwoTheta(), t.Ki)
        assert (t.qMin, t.qMax) == (qMin, qMax) and qMin == 0.0 and qMax < 2 * t.Ki
        report = t.report.toPlainText()
        assert 'wavelength    : 2.4000 AA (typed)' in report
        assert t.typed and t.nominal and t.used['detector'].startswith('assumed') and t.used['shift'] == 0.0
        assert 'loaded files cover' not in report
        # the plane of p1 and p2 holds both
        inPlane = {key(r) for r in t.reflections if abs(r['Qz']) < 1e-6}
        assert (1, 1, 0) in inPlane and (0, 0, 1) in inPlane and (1, 0, 0) not in inPlane
        # a region cannot be sent from here
        n = len(complaints)
        t.addRegion(10.0, 50.0)
        assert len(complaints) == n + 1 and win.regions == []
        # no map to drag on: nothing happens, nothing raises
        t._pressed(types.SimpleNamespace(inaxes=True, xdata=0.1, ydata=0.1))


def test_the_default_detector_range_and_radius_are_those_of_a_loaded_file():
    if gui() is None or folder() is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA.gui import dmccore
    df = loadDataSet()[0]
    default = np.asarray(dmccore.defaultTwoTheta())
    assert np.isclose(np.ptp(default), np.ptp(df.twoTheta))
    assert dmccore.DEFAULT_RADIUS == df.radius


def test_with_files_the_planner_takes_the_file_and_agrees_with_what_it_did_before():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA.gui import dmccore
    s, t = win.sampleTab, win.plannerTab
    df = win.ds[0]
    with boxes() as (complaints, asked):
        # today: no UB, the cell and the plane of the Sample tab
        s.p1Edit.setText('1 1 0')
        s.p2Edit.setText('0 0 1')
        assert not s.ubApplied
        quiet(t.compute)
        assert t.nominal and t.orientCombo.currentIndex() == 0 and complaints == []
        today, qs = list(t.reflections), (t.qMin, t.qMax)
        assert abs(t.Ki - float(df.Ki)) < 1e-12
        # the same orientation typed, the wavelength left empty
        cellMode(win, p1='1 1 0', p2='0 0 1', cell=CELL, wavelength='')
        quiet(t.compute)
        assert complaints == [] and t.reflections == today and (t.qMin, t.qMax) == qs
        assert (t.qMin, t.qMax) == dmccore.qRange(df.twoTheta, df.Ki) and t.df is df
        assert 'AA (from the file)' in t.report.toPlainText()
        # the same wavelength typed
        t.wavelengthEdit.setText('%.12f' % float(df.wavelength))
        quiet(t.compute)
        assert [key(r) for r in t.reflections] == [key(r) for r in today]
        assert np.allclose([r['A3'] for r in t.reflections], [r['A3'] for r in today], atol=1e-6)
        assert 'AA (typed)' in t.report.toPlainText()
        # a typed wavelength replaces the file's everywhere in the planner
        t.wavelengthEdit.setText('%.6f' % (1.5 * float(df.wavelength)))
        quiet(t.compute)
        Ki = 2 * np.pi / float('%.6f' % (1.5 * float(df.wavelength)))
        assert abs(t.Ki - Ki) < 1e-9
        assert (t.qMin, t.qMax) == dmccore.qRange(df.twoTheta, Ki)
        assert len(t.reflections) != len(today) and all(t.qMin - 1e-9 <= r['q'] <= t.qMax + 1e-9 for r in t.reflections)
        direct = dmccore.reachableReflections(
            _cache['gui'].nominalSample(df.sample, CELL, [1, 1, 0], [0, 0, 1]),
            Ki, t.qMin, t.qMax, radius=df.radius, hklMax=t.hklMax, a3Branch=t.branch)
        assert [key(r) for r in direct] == [key(r) for r in t.reflections]
        # the drag and the shading use the typed one too
        seen = []
        original = dmccore.a3OfPoint, dmccore.sweptRegion
        dmccore.a3OfPoint = lambda qx, qy, k: seen.append(('a3', k)) or original[0](qx, qy, k)
        dmccore.sweptRegion = lambda qMin, qMax, k, lo, hi, *a, **kw: seen.append(('swept', k)) or original[1](qMin, qMax, k, lo, hi, *a, **kw)
        try:
            t.shadeBox.setChecked(True)
            quiet(t._replot)
            t.dragButton.setChecked(True)
            t._pressed(types.SimpleNamespace(inaxes=True, xdata=0.2, ydata=0.1))
            quiet(t._released, types.SimpleNamespace(inaxes=True, xdata=0.5, ydata=0.3))
        finally:
            dmccore.a3OfPoint, dmccore.sweptRegion = original
        assert {k for _what, k in seen} == {t.Ki} and {w for w, _k in seen} == {'a3', 'swept'}, seen
        # nothing is marked as measured with typed vectors, although files are loaded
        report = t.report.toPlainText()
        assert 'loaded files cover' not in report and 'would be new' not in report


def test_a_typed_wavelength_that_is_no_number_is_refused():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = cellMode(win)
    with boxes() as (complaints, asked):
        for text in ('abc', '-1', '0', 'nan', 'inf'):
            n = len(complaints)
            t.wavelengthEdit.setText(text)
            quiet(t.compute)
            assert len(complaints) == n + 1 and t.reflections == [], text


def test_the_offset_shifts_a3_and_nothing_else():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = cellMode(win, wavelength='2.4')
    with boxes() as (complaints, asked):
        t.a3Start.setValue(0.0)
        quiet(t.compute)
        base = {key(r): r for r in t.reflections}
        t.a3Shift.setValue(30.0)
        quiet(t.compute)
        shifted = {key(r): r for r in t.reflections}
        assert complaints == [] and set(base) == set(shifted) and len(base) > 20
        for k, r in base.items():
            d = (shifted[k]['A3'] - r['A3'] + 180.0) % 360.0 - 180.0
            assert abs(d - 30.0) < 1e-6, (k, d)
            assert abs(shifted[k]['q'] - r['q']) < 1e-9 and abs(shifted[k]['Qz'] - r['Qz']) < 1e-9
        assert '30.00' in t.report.toPlainText()


def test_parallel_zero_or_wrong_vectors_and_cells_are_refused_in_the_planner():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    with boxes() as (complaints, asked):
        for p1, p2 in (('1 0 0', '2 0 0'), ('0 0 0', '1 0 0'), ('x y z', '1 0 0'), ('1 0 0', ''), ('1 0', '0 1 0')):
            t = cellMode(win, p1=p1, p2=p2, wavelength='2.4')
            n = len(complaints)
            quiet(t.compute)
            assert len(complaints) == n + 1 and t.reflections == [], (p1, p2)
        assert any('parallel' in c for c in complaints)


def test_from_the_sample_tab_fills_the_boxes():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    s, t = win.sampleTab, win.plannerTab
    s.setUnitCell([4.0, 5.0, 6.0, 90.0, 90.0, 120.0])
    s.p1Edit.setText('1 0 0')
    s.p2Edit.setText('0 1 0')
    t.orientCombo.setCurrentIndex(1)
    t.fromSampleButton.click()
    assert [w.value() for w in t.cellEdits] == [4.0, 5.0, 6.0, 90.0, 90.0, 120.0]
    assert t.p1Edit.text() == '1 0 0' and t.p2Edit.text() == '0 1 0'
    s.p1Edit.setText('')
    s.p2Edit.setText('')
    t.fromSampleButton.click()
    assert t.p1Edit.text() == HKL1 and t.p2Edit.text() == HKL2          # the two reflections, as the nominal plane


def test_the_saved_configuration_remembers_the_planner_fields_and_an_old_one_loads():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = cellMode(win, p1='1 1 0', p2='0 0 1', cell=[4.0, 5.0, 6.0, 90.0, 90.0, 120.0], wavelength='2.5', offset=12.5)
    blob = win.configDict()
    assert blob['planner']['mode'] == 1 and blob['planner']['wavelength'] == '2.5' and blob['planner']['a3shift'] == 12.5
    import json
    blob = json.loads(json.dumps(blob))
    win2 = window(False)
    win2.applyConfig(blob)
    t2 = win2.plannerTab
    assert t2.orientCombo.currentIndex() == 1 and t2.wavelengthEdit.text() == '2.5' and t2.a3Shift.value() == 12.5
    assert [w.value() for w in t2.cellEdits] == [4.0, 5.0, 6.0, 90.0, 90.0, 120.0]
    assert t2.p1Edit.text() == '1 1 0' and t2.p2Edit.text() == '0 0 1'
    del blob['planner']
    win3 = window(False)
    win3.applyConfig(blob)
    assert win3.plannerTab.orientCombo.currentIndex() == 0 and win3.plannerTab.wavelengthEdit.text() == ''


# --------------------------------------------------------------------------- #
#  The second round
# --------------------------------------------------------------------------- #

def ownB(cell):
    """The reciprocal basis of a cell, written out here (right handed, 2 pi included)."""
    a, b, c = cell[:3]
    al, be, ga = np.radians(cell[3:])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    A = np.array([[a, b * np.cos(ga), cx], [0.0, b * np.sin(ga), cy], [0.0, 0.0, np.sqrt(c * c - cx * cx - cy * cy)]])
    return 2 * np.pi * np.linalg.inv(A).T


def laue(listed, cell, p1, p2, wavelength, shift):
    """The Laue condition for each listed reflection with a model written here: the crystal frame has x along
    p1 and z along p1 x p2 (up), A3 - shift turns it about z, the beam is k along +y (DMC: 2theta 0 is +y)."""
    B = ownB(cell)
    a, b = B @ p1, B @ p2
    x = a / np.linalg.norm(a)
    z = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
    frame = np.array([x, np.cross(z, x), z])
    k = 2 * np.pi / wavelength
    worst, qz = 0.0, 0.0
    for r in listed:
        q = frame @ (B @ [r['H'], r['K'], r['L']])
        t = np.radians(r['A3'] - shift)
        lab = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]]) @ q
        worst = max(worst, abs(2 * k * lab[1] + q @ q) / (q @ q))
        qz = max(qz, abs(q[2] - r['Qz']))
    return worst, qz


def test_the_list_obeys_the_laue_condition_of_an_independent_model_for_every_shift():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    with boxes() as (complaints, asked):
        for shift in (0.0, 30.0):
            t = cellMode(win, p1='1 1 0', p2='0 0 1', wavelength='2.4', offset=shift)
            quiet(t.compute)
            assert complaints == [] and len(t.reflections) > 20
            worst, qz = laue(t.reflections, CELL, [1, 1, 0], [0, 0, 1], 2.4, shift)
            assert worst < 1e-6 and qz < 1e-9, (shift, worst, qz)
            # p1 itself reflects at shift - theta
            r = [r for r in t.reflections if (r['H'], r['K'], r['L']) == (1, 1, 0)][0]
            theta = np.degrees(np.arcsin(r['q'] * 2.4 / (4 * np.pi)))
            assert abs((r['A3'] - (shift - theta) + 180.0) % 360.0 - 180.0) < 1e-6
        # p1 x p2 points up, whichever way round they are given
        t = cellMode(win, p1='0 0 1', p2='1 1 0', wavelength='2.4')
        quiet(t.compute)
        worst, qz = laue(t.reflections, CELL, [0, 0, 1], [1, 1, 0], 2.4, 0.0)
        assert worst < 1e-6 and qz < 1e-9


def test_typed_mode_is_nominal_even_with_a_ub_and_nothing_of_it_is_marked_planned_or_taken_by_the_viewer():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA.gui import dmccore
    s, t = win.sampleTab, win.plannerTab
    with boxes() as (complaints, asked):
        quiet(s.applyUB)
        assert s.ubApplied
        t.orientCombo.setCurrentIndex(0)
        quiet(t.compute)
        assert not t.nominal
        win.addRegion(dmccore.newRegion(10.0, 50.0))
        calls = []
        original = dmccore.sweptRegion
        dmccore.sweptRegion = lambda *a, **kw: calls.append(1) or original(*a, **kw)
        try:
            quiet(t._replot)
            dataUB = len(calls)
            cellMode(win, p1='1 1 0', p2='0 0 1', cell=CELL, wavelength='')
            quiet(t.compute)
            assert t.typed and t.nominal and complaints == []
            del calls[:]
            quiet(t._replot)
            assert len(calls) == 1 < dataUB              # only the range asked about: no loaded, no planned shading
        finally:
            dmccore.sweptRegion = original
        n = len(win.regions)
        t.addRegion(10.0, 50.0)
        assert len(win.regions) == n and len(complaints) == 1
        # the viewer: not the planner's list, with typed vectors or with a typed wavelength
        df = win.ds[0]
        qMin, qMax = dmccore.qRange(df.twoTheta, df.Ki)
        direct = len(dmccore.reachableReflections(df.sample, df.Ki, qMin, qMax, radius=df.radius,
                                                  hklMax=dmccore.hklBounds(df.sample, qMax)))
        win.viewerTab.predictedBox.setChecked(True)
        predicted = lambda: len([p for p in quiet(win.viewerTab.overlayPeaks) if p[2] == 'predicted'])
        t.wavelengthEdit.setText('%.6f' % (1.5 * float(df.wavelength)))
        quiet(t.compute)
        assert t.nominal and len(t.reflections) != direct and predicted() == direct
        t.orientCombo.setCurrentIndex(0)
        quiet(t.compute)
        assert not t.nominal and t.wavelengthSource == 'typed' and len(t.reflections) != direct
        assert predicted() == direct
        t.wavelengthEdit.setText('')
        quiet(t.compute)
        assert not t.nominal and t.wavelengthSource == 'from the file' and predicted() == len(t.reflections)


def test_the_wavelength_box_is_outside_the_typed_box_and_works_in_both_modes():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA.gui import dmccore
    t, df = win.plannerTab, win.ds[0]
    assert not t.typedBox.isAncestorOf(t.wavelengthEdit)
    with boxes() as (complaints, asked):
        t.orientCombo.setCurrentIndex(0)
        assert t.wavelengthEdit.isEnabled() and not t.typedBox.isEnabled()
        typed = 1.7
        t.wavelengthEdit.setText('1.7')
        quiet(t.compute)
        assert complaints == [] and t.wavelengthSource == 'typed' and abs(t.Ki - 2 * np.pi / typed) < 1e-12
        assert (t.qMin, t.qMax) == dmccore.qRange(df.twoTheta, t.Ki)
        assert 'AA (typed)' in t.report.toPlainText() and '1.7000' in t.report.toPlainText()
        seen = []
        original = dmccore.a3OfPoint, dmccore.sweptRegion
        dmccore.a3OfPoint = lambda qx, qy, k: seen.append(k) or original[0](qx, qy, k)
        dmccore.sweptRegion = lambda qMin, qMax, k, lo, hi, *a, **kw: seen.append(k) or original[1](qMin, qMax, k, lo, hi, *a, **kw)
        try:
            quiet(t._replot)
            t.dragButton.setChecked(True)
            t._pressed(types.SimpleNamespace(inaxes=True, xdata=0.2, ydata=0.1))
            quiet(t._released, types.SimpleNamespace(inaxes=True, xdata=0.5, ydata=0.3))
        finally:
            dmccore.a3OfPoint, dmccore.sweptRegion = original
        assert len(seen) >= 3 and set(seen) == {t.Ki}
        t.wavelengthEdit.setText('')
        quiet(t.compute)
        assert t.wavelengthSource == 'from the file' and t.Ki == df.Ki


def test_the_report_uses_what_was_computed_not_the_boxes_as_they_stand():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = cellMode(win, p1='1 1 0', p2='0 0 1', wavelength='2.4', offset=10.0)
    with boxes() as (complaints, asked):
        quiet(t.compute)
        before = t.report.toPlainText()
        assert before and complaints == []
        cellMode(win, p1='1 0 0', p2='0 1 0', cell=[4.0, 4.5, 6.0, 90.0, 90.0, 100.0], wavelength='1.9', offset=77.0)
        quiet(t._replot)
        now = t.report.toPlainText()
        assert now.startswith('*** the boxes changed since Compute') and now.split('\n\n', 1)[1] == before   # said at the top, the rest is the old result


def test_loading_settings_only_fills_the_fields():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        kept, on = s.projection, np.array(columns(win.ds[0].sample))
        blob = win.configDict()
        blob['refs'].update(p1='1 0 0', p2='0 1 0')
        win.applyConfig(blob)
        assert s.p1Edit.text() == '1 0 0' and s.p2Edit.text() == '0 1 0'
        assert s.projection == kept and np.array_equal(columns(win.ds[0].sample), on)
        assert 'p1 = (0 0 1)' in s.projectionLabel.text()


def test_a_failed_compute_leaves_nothing_of_the_old_or_the_half_new_state():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = cellMode(win, wavelength='2.4')
    with boxes() as (complaints, asked):
        def empty():
            return t.reflections == [] and t.Ki is None and not t.typed and t.report.toPlainText() == ''
        quiet(t.compute)
        assert t.reflections and t.typed and t.Ki is not None and complaints == []
        t.p2Edit.setText('2 2 0')                                       # parallel to p1
        quiet(t.compute)
        assert len(complaints) == 1 and empty()
        t.p2Edit.setText('0 0 1')
        quiet(t.compute)
        assert t.typed and t.reflections
        t.wavelengthEdit.setText('0.05')                                # far too many indices
        quiet(t.compute)
        assert len(complaints) == 2 and empty()
        t.wavelengthEdit.setText('2.4')
        quiet(t.compute)
        assert t.reflections
        t.orientCombo.setCurrentIndex(0)                                # no files for the other mode
        quiet(t.compute)
        assert len(complaints) == 3 and empty()


def test_the_label_follows_the_cell_and_the_files_get_the_vectors_again():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab

    def angle(cell):
        a, b = ownB(cell) @ [1, 0, 0], ownB(cell) @ [0, 1, 0]
        return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    new = [8.0, 8.0, 15.0, 90.0, 90.0, 100.0]
    with boxes() as (complaints, asked):
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('0 1 0')
        s.setProjection()
        assert '%.2f deg' % angle(CELL) in s.projectionLabel.text()
        s.setUnitCell(new)
        assert '%.2f deg' % angle(new) in s.projectionLabel.text() and angle(new) != angle(CELL)
        B = ownB(new)
        for sample in win.ds.sample:
            P = columns(sample)
            assert abs((B @ P[:, 2]) @ (B @ P[:, 0])) < 1e-6 and abs((B @ P[:, 2]) @ (B @ P[:, 1])) < 1e-6
        # with a UB the cell that counts is the one on the data
        quiet(s.applyUB)
        assert s.ubApplied and complaints == [], complaints
        s.setUnitCell(CELL)
        assert '%.2f deg' % angle(new) in s.projectionLabel.text()


def test_the_projection_follows_every_ub_change_and_a_failure_on_new_files_is_said():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    said = []
    s.statusMessage.connect(said.append)
    with boxes() as (complaints, asked):
        quiet(s.applyUB)
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        with tempfile.TemporaryDirectory() as folder_:
            path = os.path.join(folder_, 'ub.json')
            win.saveUB(path)
            s.projection = None
            quiet(win.loadUB, path)
            assert s.projection == ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0])
        s.projection = None
        s.p1Edit.setText('')
        s.p2Edit.setText('')
        quiet(win.ubTab.findPeaks)
        quiet(win.ubTab.autoIndex)
        assert s.ubSource.startswith('indexed without a seed'), complaints[-1:]
        P = columns(win.ds[0].sample)
        assert s.projection is not None and np.allclose(s.projection[0], P[:, 0]) and np.allclose(s.projection[1], P[:, 1])
        # new files get what was in use
        win._dataLoaded(loadDataSet())
        assert np.allclose(columns(win.ds[0].sample), P)
        # vectors that cannot be put on them are dropped with a message, not silently
        s.projection = ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0])
        n = len(said)
        win._dataLoaded(loadDataSet())
        assert s.projection is None and len(said) > n


def test_apply_ub_with_one_empty_field_takes_that_reflection_for_it():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s = win.sampleTab
    with boxes() as (complaints, asked):
        s.p1Edit.setText('')
        s.p2Edit.setText('1 0 0')
        quiet(s.applyUB)
        assert complaints == [] and s.projection == ([1.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        # the empty one is HKL2 = 0 0 6, i.e. 0 0 1: the same direction as p1, so refused and nothing changes
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('')
        quiet(s.applyUB)
        assert len(complaints) == 1 and s.projection == ([1.0, 1.0, 0.0], [1.0, 0.0, 0.0])


def test_cells_that_cannot_exist_and_huge_numbers_give_a_sentence_and_no_traceback():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    module = _cache['gui']
    bad = ([5, 5, 5, 120, 120, 120], [5, 5, 5, 0.0001, 90, 90], [5, 5, 5, 200, 90, 90], [5, 5, 5, 180, 90, 90],
           [float('nan'), 5, 5, 90, 90, 90], [5, 5, 5, 90, 90, float('inf')], [0, 5, 5, 90, 90, 90], [5, 5, 5, 170, 170, 170])
    for cell in bad:
        assert isinstance(module.projectionProblem(cell, [1, 0, 0], [0, 1, 0]), str), cell
    assert module.projectionProblem(CELL, [1, 1, 0], [0, 0, 1]) is None
    module.projectionProblem(CELL, [1e300, 0, 0], [0, 1e300, 1e300])           # does not raise
    s = win.sampleTab
    with boxes() as (complaints, asked):
        s.setUnitCell([5, 5, 5, 120, 120, 120])
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('0 1 0')
        s.setProjection()
        assert len(complaints) == 1 and s.projection is None
        t = cellMode(win, cell=[5, 5, 5, 120, 120, 120], wavelength='2.4')
        quiet(t.compute)
        assert len(complaints) == 2 and t.reflections == []
        t = cellMode(win, p1='1e300 0 0', p2='0 1e300 1e300', wavelength='2.4')
        quiet(t.compute)
        assert len(complaints) == 3 and t.reflections == []


def test_too_many_indices_is_refused_with_the_number_and_no_search():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    from DMCpyZEBRA.gui import dmccore
    t = cellMode(win, cell=[5.0, 5.0, 5.0, 90.0, 90.0, 90.0], wavelength='0.05')
    with boxes() as (complaints, asked):
        calls = []
        original = dmccore.reachableReflections
        dmccore.reachableReflections = lambda *a, **kw: calls.append(1) or original(*a, **kw)
        try:
            quiet(t.compute)
        finally:
            dmccore.reachableReflections = original
        assert calls == [] and t.reflections == [] and len(complaints) == 1
        import re
        number = int(re.search(r'over (\d+) indices', complaints[0]).group(1))
        assert number > 1000000


def test_the_wheel_over_the_new_planner_boxes_changes_nothing_and_over_an_old_one_it_does():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    module = _cache['gui']
    Qt, QtCore, QtGui = module.QtCore.Qt, module.QtCore, module.QtGui

    def wheel(widget):
        event = QtGui.QWheelEvent(QtCore.QPointF(2, 2), QtCore.QPointF(2, 2), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                                  Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
        module.QtWidgets.QApplication.sendEvent(widget, event)
    t, s = win.plannerTab, win.sampleTab
    t.orientCombo.setCurrentIndex(1)          # the typed boxes are enabled, so a wheel could reach them
    before = s.height.value()
    wheel(s.height)
    assert s.height.value() != before                      # the event does change a box that is not protected
    for w in list(t.cellEdits) + [t.a3Shift]:
        before = w.value()
        wheel(w)
        assert w.value() == before
    index = t.orientCombo.currentIndex()
    wheel(t.orientCombo)
    assert t.orientCombo.currentIndex() == index


def test_a_nominal_map_marks_no_loaded_files_after_a_replot_and_names_the_projection_vectors():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    s, t = win.sampleTab, win.plannerTab
    with boxes() as (complaints, asked):
        assert not s.ubApplied
        s.p1Edit.setText('1 1 0')
        s.p2Edit.setText('0 0 1')
        t.orientCombo.setCurrentIndex(0)
        quiet(t.compute)
        quiet(t._replot)
        assert t.nominal and 'loaded files cover' not in t.report.toPlainText()
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('2 0 0')
        quiet(t.compute)
        assert len(complaints) == 1 and 'plot axes' not in complaints[0]


# --------------------------------------------------------------------------- #
#  The third round
# --------------------------------------------------------------------------- #

def test_load_ub_with_another_cell_leaves_vectors_samples_and_label_of_the_loaded_ub():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    import json
    from DMCpyZEBRA import UB
    s = win.sampleTab
    other = [7.3, 7.3, 18.0, 90.0, 90.0, 120.0]
    with boxes() as (complaints, asked):
        quiet(s.applyUB)
        ub = np.array(win.ds[0].sample.UB, dtype=float)
        s.dataReplaced()
        assert not s.ubApplied
        s.p1Edit.setText('1 0 0')
        s.p2Edit.setText('0 1 0')
        s.setProjection()
        with tempfile.TemporaryDirectory() as folder_:
            path = os.path.join(folder_, 'ub.json')
            json.dump({'UB': ub.tolist(), 'unitCell': other, 'projection': [[0, 0, 1], [1, 1, 0]], 'source': 'test'},
                      open(path, 'w'))
            quiet(win.loadUB, path)
        assert s.ubApplied and complaints == []
        ref = loadDataSet()
        UB.applyToDataSet(ref, {'ub': ub, 'cell': other}, [0, 0, 1], [1, 1, 0])
        for got, want in zip(win.ds, ref):
            assert np.allclose(columns(got.sample), columns(want.sample))
            assert np.allclose([got.sample.P1, got.sample.P2, got.sample.P3], [want.sample.P1, want.sample.P2, want.sample.P3])
            assert np.allclose(got.sample.ROT, want.sample.ROT)
        assert 'p1 = (0 0 1)' in s.projectionLabel.text() and 'UB applied: loaded from' in s.projectionLabel.text()
        assert s.projection == ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0])


def test_a_typed_wavelength_in_the_ub_mode_marks_and_counts_nothing_as_measured_and_says_so():
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA.gui import dmccore
    s, t = win.sampleTab, win.plannerTab
    said = []
    t.statusMessage.connect(said.append)
    with boxes() as (complaints, asked):
        quiet(s.applyUB)
        t.orientCombo.setCurrentIndex(0)
        calls = []
        original = dmccore.sweptRegion
        dmccore.sweptRegion = lambda *a, **kw: calls.append(1) or original(*a, **kw)
        try:
            quiet(t.compute)
            assert not t.nominal and 'loaded files cover' in t.report.toPlainText()    # the control: the file's own wavelength
            del calls[:]
            quiet(t._replot)
            control = len(calls)
            t.wavelengthEdit.setText('1.7')
            quiet(t.compute)
            report = t.report.toPlainText()                  # straight after Compute, before any replot
            del calls[:]
            quiet(t._replot)
            assert 0 < len(calls) < control              # the loaded files are not shaded
        finally:
            dmccore.sweptRegion = original
        first = report.splitlines()[0]
        assert first == 'WAVELENGTH TYPED: %g AA, the files have %g AA; nothing is marked as measured' % (1.7, win.ds[0].wavelength)
        assert 'loaded files cover' not in report and 'would be new' not in report
        assert any('WAVELENGTH TYPED' in m for m in said)
        quiet(t._replot)
        assert 'loaded files cover' not in t.report.toPlainText()
        t.wavelengthEdit.setText('')
        quiet(t.compute)
        assert 'WAVELENGTH TYPED' not in t.report.toPlainText() and 'loaded files cover' in t.report.toPlainText()


def test_adding_the_difference_to_the_shift_makes_the_list_match_what_was_found():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    with boxes() as (complaints, asked):
        t = cellMode(win, p1='1 1 0', p2='0 0 1', wavelength='2.4', offset=10.0)
        quiet(t.compute)
        a = [r for r in t.reflections if (r['H'], r['K'], r['L']) == (1, 1, 0)][0]['A3']
        found = a + 20.0                                         # where the reflection was really found
        t.a3Shift.setValue(10.0 + (found - a))                  # the rule in the report: add the difference to the shift
        quiet(t.compute)
        b = [r for r in t.reflections if (r['H'], r['K'], r['L']) == (1, 1, 0)][0]['A3']
        assert abs((b - found + 180.0) % 360.0 - 180.0) < 1e-6 and t.a3Shift.value() == 30.0
        assert 'add to the shift' in t.report.toPlainText() and 'add to the shift' in t.a3Shift.toolTip()


def test_the_limit_of_indices_holds_in_every_mode():
    """A search over more than a million indices is refused with the orientation and the wavelength of the files as
    well, not only with typed vectors; one of normal size still runs."""
    win = window(True)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA.gui import dmccore
    t = win.plannerTab
    original = dmccore.hklBounds, dmccore.reachableReflections
    searched = []
    dmccore.reachableReflections = lambda *a, **kw: searched.append(1) or []
    try:
        with boxes() as (complaints, asked):
            t.orientCombo.setCurrentIndex(0)
            quiet(t.compute)                           # the bounds of the files themselves: searched
            assert not any('indices' in c for c in complaints) and searched == [1], (complaints, searched)
            dmccore.hklBounds = lambda sample, qMax: (100, 100, 100)
            quiet(t.compute)
            assert searched == [1] and sum('indices' in c for c in complaints) == 1, (complaints, searched)
            cellMode(win, p1='1 1 0', p2='0 0 1', wavelength='2.4')
            quiet(t.compute)
            assert searched == [1] and sum('indices' in c for c in complaints) == 2, (complaints, searched)
    finally:
        dmccore.hklBounds, dmccore.reachableReflections = original
