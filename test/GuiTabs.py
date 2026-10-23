"""The UB and Integrate tabs of dmcgui, driven without a display.

What the tabs show is compared with direct calls of DMCpy.UB and
DMCpy.Integration, so this tests the wiring, not the numerics (those are in
test/UB.py and test/Integration.py). Needs PyQt5 or PySide2 and the tutorial
scans dmc2022n012105 and 12106 (looked for as in test/Kernels.py); skipped
without either.
"""
import os
import sys
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
# the tests never read or write the settings of whoever runs them
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')

CELL = [7.218, 7.218, 18.183, 90.0, 90.0, 120.0]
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
                      os.path.join(HERE, '..', '..', 'DMCpy_tutorial_data', 'SC')):
        if candidate and all(os.path.exists(os.path.join(candidate, 'dmc2022n0%d.hdf' % n)) for n in (12105, 12106)):
            return os.path.abspath(candidate)
    return None


def window():
    """The main window with the two scans loaded and the seed UB applied,
    built once; None when Qt or the data are missing."""
    if 'win' in _cache:
        return _cache['win']
    _cache['win'] = None
    if folder() is None:
        return None
    try:
        from DMCpy.gui import dmc_gui
    except (ImportError, SystemExit):
        return None
    from DMCpy import DataFile, DataSet
    complaints = []
    dmc_gui.errorBox = lambda parent, title, text: complaints.append(text)
    dmc_gui.confirmBox = lambda parent, title, text: True
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    win = dmc_gui.MainWindow()
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        ds = DataSet.DataSet([DataFile.loadDataFile(os.path.join(folder(), 'dmc2022n0%d.hdf' % n),
                                                    unitCell=np.array(CELL)) for n in (12105, 12106)])
    win.sampleTab.height.setValue(0.0)
    win.sampleTab.monitorScale.setValue(1.0)      # the tests compare with the library, which does not scale
    win.sampleTab.setUnitCell(CELL)
    win._dataLoaded(ds)
    sample = win.sampleTab
    sample.q1Edit.setText('-1.4275 1.0299 -0.0055')
    sample.q2Edit.setText('-1.2240 -1.6901 -0.0175')
    sample.hkl1Edit.setText('1 1 0')
    sample.hkl2Edit.setText('0 0 6')
    _cache.update({'win': win, 'app': app, 'complaints': complaints, 'gui': dmc_gui})
    return win


def quiet(function, *args, **kwargs):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def test_ub_tab_finds_indexes_refines_and_applies():
    win = window()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpy import UB
    complaints, ub, sample = _cache['complaints'], win.ubTab, win.sampleTab
    # nothing is indexed, and nothing refined, before there is a UB
    quiet(ub.findPeaks)
    assert len(ub.peaks) > 10 and all(p['hkl'] is None for p in ub.peaks)
    before = len(complaints)
    ub.indexPeaks()
    assert len(complaints) == before + 1 and 'Sample tab' in complaints[-1]

    quiet(sample.applyUB)
    quiet(ub.findPeaks)
    seed = np.array(win.ds[0].sample.UB, dtype=float)
    lattice = [p for p in ub.peaks if p['hkl'] is not None]
    assert len(lattice) >= 8 and ub.peakTable.rowCount() == len(ub.peaks)

    # satellites are labelled with the propagation vector and used only on request
    ub.propagation.setText('1/3 1/3 0')
    ub.indexPeaks()
    satellites = [p for p in ub.peaks if p.get('satellite')]
    assert len(satellites) >= 4 and 'indexed %d of %d' % (len(lattice) + len(satellites), len(ub.peaks)) in ub.report.toPlainText()
    for box in (ub.fitHeight, ub.fitZero, ub.useSatellites):
        box.setChecked(False)
    ub.fitCell.setChecked(True)
    ub.refineUB()
    k = float(win.ds[0].Ki)
    direct = UB.refine(CELL, [p for p in ub.peaks if p['hkl'] is not None], k, fitCell=True,
                       radius=float(win.ds[0].radius))
    assert ub.refined['count'] == len(lattice) and np.allclose(ub.refined['ub'], direct['ub'])
    assert '|Q|' in ub.report.toPlainText()                    # the cell / wavelength warning
    ub.useSatellites.setChecked(True)
    ub.refineUB()
    assert ub.refined['count'] == len(lattice) + len(satellites) and ub.refined['satellites'] == len(satellites)
    ub.useSatellites.setChecked(False)

    # a peak the user unticks is not used
    ub.refineUB()
    item = ub.peakTable.item(0, 0)
    first = ub.peaks[item.data(_cache['gui'].QtCore.Qt.UserRole)]
    if first['hkl'] is not None and not first.get('satellite'):
        item.setCheckState(_cache['gui'].QtCore.Qt.Unchecked)
        ub.refineUB()
        assert ub.refined['count'] == len(lattice) - 1
        ub.peakTable.item(0, 0).setCheckState(_cache['gui'].QtCore.Qt.Checked)
        ub.refineUB()

    # nothing reaches the data until it is applied
    assert np.allclose(win.ds[0].sample.UB, seed)
    quiet(ub.applyRefined)
    assert np.allclose(win.ds[0].sample.UB, direct['ub']) and not ub.applyRefinedButton.isEnabled()
    assert np.allclose(sample.unitCell(), direct['cell'], atol=1e-4)
    assert len(ub.peaks) > 0                                   # no geometry change: the peaks stay
    # a peak picked by hand lands in the table
    count = len(ub.peaks)
    ub.addPeak([0.5, 0.5, 0.0])
    assert len(ub.peaks) == count + 1 and ub.peakTable.rowCount() == count + 1 and ub.peaks[-1]['method'] == 'click'
    ub.peaks.pop()
    ub._fillPeakTable()


def test_integrate_tab_shows_what_the_library_returns():
    win = window()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpy import Integration
    if not win.sampleTab.ubApplied:
        quiet(win.sampleTab.applyUB)
    tab, ub = win.integrateTab, np.array(win.ds[0].sample.UB, dtype=float)
    win.ubTab.propagation.setText('')
    tab.fromReach.setChecked(True)
    visible = Integration.visibleReflections(win.ds, ub, win.ubTab.centring.currentText())
    assert quiet(tab.reflections) == [tuple(float(v) for v in hkl) for hkl in visible] or \
        [tuple(h) for h in quiet(tab.reflections)] == [tuple(float(v) for v in hkl) for hkl in visible]
    for method in ('box', 'ellipsoid', 'profile', 'intArea', 'adaptive'):
        tab.methodButtons[method].setChecked(True)
        quiet(tab.integrate)
        direct = quiet(Integration.integrate, win.ds, ub, visible, method=method, shell=tab.shell.value(),
                       centring=win.ubTab.centring.currentText(), radial=tab.radial.value(),
                       transverse=tab.transverse.value(), vertical=tab.vertical.value(),
                       solidAngle=tab.solidAngleBox.isChecked())
        assert len(tab.results) == len(direct) > 10 and tab.table.rowCount() == len(direct)
        for got, expected in zip(tab.results, direct):
            assert np.allclose(got['hkl'], expected['hkl'])
            assert (np.isnan(got['intensity']) and np.isnan(expected['intensity'])) or \
                abs(got['intensity'] - expected['intensity']) <= 1e-12 * abs(expected['intensity'])
        assert tab.exportButton.isEnabled()
    # with a propagation vector the reachable list holds the satellites too
    win.ubTab.propagation.setText('1/3 1/3 0')
    longer = quiet(tab.reflections)
    assert len(longer) > len(visible)
    win.ubTab.propagation.setText('')
    # a new UB discards the results
    quiet(win.sampleTab.applyUB)
    assert tab.results in (None, []) and tab.table.rowCount() == 0 and not tab.exportButton.isEnabled()


def test_a_height_set_on_the_sample_tab_reaches_the_data_and_clears_what_depends_on_it():
    win = window()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    sample, ub = win.sampleTab, win.ubTab
    if not sample.ubApplied:
        quiet(sample.applyUB)
    quiet(ub.findPeaks)
    assert len(ub.peaks) > 0
    masked = int(win.ds[0].mask.sum())
    q0 = win.ds[0].q[10:11][:, 0, 40, 600].copy()
    sample.height.setValue(20.0)
    quiet(sample.applyHeight)
    try:
        assert all(abs(float(df.sampleOffsetZ) - 0.020) < 1e-12 for df in win.ds)
        assert ub.peaks == [] and ub.peakTable.rowCount() == 0
        assert int(win.ds[0].mask.sum()) == masked
        q1 = win.ds[0].q[10:11][:, 0, 40, 600].copy()
        k, radius = float(win.ds[0].Ki), float(win.ds[0].radius)
        # the vertical component moves by about -k dz / R for a pixel near the plane
        assert abs((q1[2] - q0[2]) + k * 0.020 / radius) < 0.05 * k * 0.020 / radius
        assert '+20.00 mm' in sample.report.toPlainText()
    finally:
        sample.height.setValue(0.0)
        quiet(sample.applyHeight)
    assert all(float(df.sampleOffsetZ) == 0.0 for df in win.ds)


def test_without_a_ub_everything_works_in_Q_and_nothing_in_hkl():
    win = window()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    complaints, sample = _cache['complaints'], win.sampleTab
    applied = sample.ubApplied
    sample.ubApplied = False
    try:
        cut1, cut2 = win.cut1DTab, win.cut2DTab
        cut1.p1Edit.setText('-1.6 0.9 0.0')
        cut1.p2Edit.setText('-1.2 1.1 0.0')
        for tab in (cut1, cut2):
            tab.result = None
            tab.rluBox.setChecked(True)
            before = len(complaints)
            quiet(tab.cut)
            assert tab.result is None and len(complaints) == before + 1 and 'UB' in complaints[-1]
        # the planner does not refuse: it plans from the cell and the plane of
        # the Sample tab, and says that it has no UB
        before = len(complaints)
        quiet(win.plannerTab.compute)
        assert len(complaints) == before and win.plannerTab.nominal
        # in Q the same cut runs, and is labelled in Q
        cut1.rluBox.setChecked(False)
        before = len(complaints)
        quiet(cut1.cut)
        assert cut1.result is not None and len(complaints) == before
        assert [cut1.xAxis.itemText(i) for i in range(4)] == ['Qx', 'Qy', 'Qz', 'distance']
        cut1.xAxis.setCurrentIndex(0)
        x, label = cut1._xData()
        assert label == 'Qx (1/AA)' and abs(x[0] + 1.6) < 0.02
        # ticking the box afterwards does not relabel what was cut in Q
        cut1.rluBox.setChecked(True)
        assert cut1._xData()[1] == 'Qx (1/AA)'
    finally:
        sample.ubApplied = applied
    if not sample.ubApplied:
        quiet(sample.applyUB)
    # with a UB the same tab cuts in hkl and says so
    cut1 = win.cut1DTab
    cut1.p1Edit.setText('1 1 -0.5')
    cut1.p2Edit.setText('1 1 0.5')
    cut1.rluBox.setChecked(True)
    quiet(cut1.cut)
    assert [cut1.xAxis.itemText(i) for i in range(3)] == ['H', 'K', 'L']


def test_a_new_ub_drops_what_was_made_in_hkl_and_keeps_what_was_made_in_Q():
    win = window()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    sample, cut1, cut2 = win.sampleTab, win.cut1DTab, win.cut2DTab
    quiet(sample.applyUB)
    cut1.p1Edit.setText('1 1 -0.5')
    cut1.p2Edit.setText('1 1 0.5')
    cut1.rluBox.setChecked(True)
    quiet(cut1.cut)
    for edit, text in ((cut2.p1Edit, '0 0 0'), (cut2.p2Edit, '1 0 0'), (cut2.p3Edit, '0 1 0')):
        edit.setText(text)
    cut2.rluBox.setChecked(False)
    cut2.dQx.setValue(0.05)
    cut2.dQy.setValue(0.05)
    quiet(cut2.cut)
    assert cut1.result is not None and cut2.result is not None
    assert cut1.settings['made'] == 'DataSet.cut1D' and cut1.settings['UB'] is not None
    assert cut2.settings['files'] == ['dmc2022n012105.hdf', 'dmc2022n012106.hdf'] and cut2.settings['rlu'] is False
    quiet(sample.applyUB)
    assert cut1.result is None                  # made in H K L with the old UB
    assert cut2.result is not None              # made in Q: still what it was


def test_a_planned_region_a_turn_away_is_found_on_the_branch_of_the_plot():
    win = window()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    planner = win.plannerTab
    planner.branch = 50.0
    kept = list(win.regions)
    try:
        win.regions[:] = [{'a3Start': 0.0, 'a3Stop': 90.0}, {'a3Start': 400.0, 'a3Stop': 420.0}]
        segments = sorted(planner.plannedSegments())
        # 0..90 is 360..410 and 50..90 on [50, 410); 400..420 is 400..410 and 50..60
        expected = sorted([(360.0, 410.0), (50.0, 90.0), (400.0, 410.0), (50.0, 60.0)])
        assert len(segments) == len(expected)
        assert all(abs(a - c) < 1e-9 and abs(b - d) < 1e-9 for (a, b), (c, d) in zip(segments, expected))
    finally:
        win.regions[:] = kept


def test_what_went_wrong_in_the_first_use_of_the_gui():
    # Files loaded with whatever cell was there, the cell typed afterwards, and
    # (1 1 0) entered as (3 3 0): the UB came out wrong and nothing said why.
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    gui, complaints = _cache['gui'], _cache['complaints']
    from DMCpy import DataFile, DataSet
    ds = quiet(DataSet.DataSet, [quiet(DataFile.loadDataFile, os.path.join(folder(), 'dmc2022n0%d.hdf' % n),
                                       unitCell=np.array([5.0, 5.0, 5.0, 90.0, 90.0, 90.0])) for n in (12105, 12106)])
    win._dataLoaded(ds)
    sample = win.sampleTab
    assert not sample.ubApplied
    # the tabs in the order of the work, and the viewer in Q with the predicted peaks on
    names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert names[:4] == ['Files', 'Sample', '3D viewer', 'UB'], names
    assert not win.viewerTab.rlu() and win.viewerTab.predictedBox.isChecked()

    # without a UB the planner works from the cell and the plane of the Sample tab
    sample.setUnitCell([7.24, 7.24, 18.31, 90.0, 90.0, 120.0])
    sample.hkl1Edit.setText('0 0 6')
    sample.hkl2Edit.setText('3 3 0')
    before = len(complaints)
    win.plannerTab.compute()
    assert len(complaints) == before, complaints[before:]
    assert win.plannerTab.nominal and win.plannerTab.nominalPlane == ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0])
    inPlane = {(r['H'], r['K'], r['L']) for r in win.plannerTab.reflections if abs(r['Qz']) < 1e-6}
    assert (1, 1, 0) in inPlane and (0, 0, 6) in inPlane and (1, 0, 0) not in inPlane
    assert all(h == k for h, k, l in inPlane)

    # (3 3 0) for what is (1 1 0): asked about, with the reflection that fits
    sample.q1Edit.setText('-1.2252 -1.6947 -0.0159')
    sample.q2Edit.setText('-1.4274 1.0314 0.0101')
    asked = []
    gui.confirmBox = lambda parent, title, text: asked.append(text) or False
    try:
        sample.applyUB()
        assert not sample.ubApplied and len(asked) == 1
        assert '(1 1 0)' in asked[0] and 'not this reflection' in asked[0], asked[0]
        # with the right index it goes through without a question, and the
        # cell typed after loading is the cell of the data
        sample.hkl2Edit.setText('1 1 0')
        sample.applyUB()
        assert sample.ubApplied and len(asked) == 1, asked
    finally:
        gui.confirmBox = lambda parent, title, text: True
    assert np.allclose(np.ravel(win.ds[0].sample.unitCell), [7.24, 7.24, 18.31, 90.0, 90.0, 120.0])
    hkl = np.linalg.solve(np.asarray(win.ds[0].sample.UB), np.array([-1.4274, 1.0314, 0.0101]))
    assert np.allclose(hkl, [1, 1, 0], atol=0.03), hkl
    text = sample.report.toPlainText()
    assert 'the two reflections against the cell' in text and '7.2400' in text
    # (0 0 6) and (1 1 0) are looked at along (0 0 1) and (1 1 0)
    projection = np.asarray(win.ds[0].sample.projectionVectors, dtype=float)
    assert np.allclose(projection[:, 0], [0, 0, 1]) and np.allclose(projection[:, 1], [1, 1, 0]), projection
    # and now the planner has the UB
    win.plannerTab.compute()
    assert not win.plannerTab.nominal and len(win.plannerTab.reflections) > 5
    # leave the window as the other tests expect it
    _cache.pop('win')


def test_what_the_evaluation_of_the_workflow_found():
    import json
    import tempfile
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    gui, complaints = _cache['gui'], _cache['complaints']
    sample, ub = win.sampleTab, win.ubTab
    asked = []
    try:
        # no UB, no reflection named: the orientation from the cell and the peaks
        assert not sample.ubApplied
        gui.confirmBox = lambda parent, title, text: asked.append(text) or True
        quiet(ub.autoIndex)
        assert sample.ubApplied and sample.ubSource.startswith('indexed without a seed'), complaints[-1:]
        assert sum(1 for p in ub.peaks if p['hkl'] is not None and not p.get('satellite')) >= 12
        # (1 1 0) of the tutorial crystal is on a lattice point of length |(1 1 0)|
        hkl = np.linalg.solve(np.asarray(win.ds[0].sample.UB), np.array([-1.4275, 1.0299, -0.0055]))
        assert np.allclose(hkl, np.round(hkl), atol=0.05) and abs(hkl[0] * hkl[0] + hkl[0] * hkl[1] + hkl[1] * hkl[1] - 3) < 0.3, hkl
        # refined and applied; then Apply UB on the Sample tab asks, and No keeps the refinement
        ub.fitCell.setChecked(True)
        quiet(ub.refineUB)
        quiet(ub.applyRefined)
        assert sample.ubSource.startswith('refined from')
        refined = np.array(win.ds[0].sample.UB)
        del asked[:]
        gui.confirmBox = lambda parent, title, text: asked.append(text) or False
        quiet(sample.applyUB)
        assert len(asked) == 1 and 'refinement is lost' in asked[0] and np.allclose(win.ds[0].sample.UB, refined)
        # the view alone is set without touching the UB
        sample.p1Edit.setText('0 0 1')
        sample.p2Edit.setText('1 1 0')
        before = len(complaints)
        quiet(sample.applyView)
        assert len(complaints) == before and np.allclose(win.ds[0].sample.UB, refined)
        assert np.allclose(np.asarray(win.ds[0].sample.projectionVectors, dtype=float)[:, 0], [0, 0, 1])
        assert 'UB in use: refined from' in sample.report.toPlainText()
        # a cell typed after the fact is not used silently by the refinement
        kept = sample.unitCell()
        sample.setUnitCell([7.5, 7.5, 18.0, 90.0, 90.0, 120.0])
        before = len(complaints)
        quiet(ub.refineUB)
        assert len(complaints) == before + 1 and 'not the cell of the loaded data' in complaints[-1]
        sample.setUnitCell(kept)
        # save the UB, lose it, load it
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'ub.json')
            win.saveUB(path)
            blob = json.load(open(path))
            assert np.allclose(blob['UB'], refined) and blob['source'].startswith('refined from')
            sample.dataReplaced()
            assert not sample.ubApplied
            gui.confirmBox = lambda parent, title, text: True
            quiet(win.loadUB, path)
            assert sample.ubApplied and np.allclose(win.ds[0].sample.UB, refined) and 'loaded from ub.json' in sample.ubSource
        # the planner without a UB says so where it is read, and sends nothing to the measurement
        sample.ubApplied = False
        quiet(win.plannerTab.compute)
        assert win.plannerTab.report.toPlainText().startswith('*** NO UB APPLIED ***')
        regions, before = len(win.regions), len(complaints)
        win.plannerTab.addRegion(10.0, 50.0)
        assert len(win.regions) == regions and len(complaints) == before + 1 and 'no UB' in complaints[-1]
    finally:
        gui.confirmBox = lambda parent, title, text: True
        sample.p1Edit.setText('')
        sample.p2Edit.setText('')
        _cache.pop('win', None)


def test_a_series_in_the_integrate_tab():
    import tempfile
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    complaints = _cache['complaints']
    sample, tab = win.sampleTab, win.integrateTab
    try:
        quiet(sample.applyUB)
        assert sample.ubApplied
        # the two scans as if they were two temperatures
        win.ds[0].temperature, win.ds[1].temperature = np.array([20.0]), np.array([1.7])
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('0 0 6; 1 1 1')
        tab.seriesBox.setChecked(True)
        tab.allMethodsBox.setChecked(True)
        tab.mergeBox.setChecked(True)                     # ignored: a series is never merged
        before = len(complaints)
        quiet(tab.integrate)
        assert len(complaints) == before, complaints[before:]
        assert tab.isSeries and sorted(tab.seriesByMethod) == sorted(tab.METHODS)
        from DMCpy import Integration
        direct = quiet(Integration.series, win.ds, tab.ub, [[0, 0, 6], [1, 1, 1]], parameter='temperature',
                       method=tab.method(), reference='lowest', shell=tab.shell.value(),
                       centring=win.ubTab.centring.currentText(), **tab.region)
        assert len(tab.rows) == len(direct) and len(direct) >= 2
        for shown, row in zip(tab.rows, direct):
            assert shown['x'] == row['x'] and shown['intensity'] == row['intensity'] and shown['file'] == row['file']
        column = tab.COLUMNS.index('T (K)')
        shownT = sorted(float(tab.table.item(i, column).text()) for i in range(tab.table.rowCount()))
        assert set(shownT) <= {1.7, 20.0} and 'series along' in tab.report.toPlainText()
        # the plot: rocking curves on the left, the series on the right with one line per method that gave a number
        tab.table.selectRow(0)
        axes = tab.canvas.figure.axes
        assert len(axes) == 2 and len(axes[1].get_legend_handles_labels()[1]) == len(tab.METHODS)
        for index in range(4):
            tab.seriesShow.setCurrentIndex(index)
        assert len(complaints) == before, complaints[before:]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'series.txt')
            quiet(tab.exportTo, path)
            names = sorted(os.listdir(folder))
            assert 'series.txt' in names and 'series_wide.txt' in names and len(names) == 2 + len(tab.METHODS) - 1, names
            text = open(path).read()
            assert '"series": "temperature"' in text and '# h k l file temperature' in text
    finally:
        tab.seriesBox.setChecked(False)
        tab.allMethodsBox.setChecked(False)
        tab.mergeBox.setChecked(False)
        _cache.pop('win', None)


def test_satellites_refined_shown_and_kept_through_apply():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    gui, complaints = _cache['gui'], _cache['complaints']
    sample, ub, viewer = win.sampleTab, win.ubTab, win.viewerTab
    try:
        # a fraction is a number wherever a vector is typed
        assert gui.parseVector('1/3 1/3 0') == [1 / 3, 1 / 3, 0.0] and gui.parseVector('1, -1, 0.5') == [1.0, -1.0, 0.5]
        ub.propagation.setText('1/3 1/3 0.07')          # both signs of the incommensurate part: the default
        quiet(ub.findPeaks)
        quiet(ub.autoIndex)
        before = len(complaints)
        quiet(ub.refinePropagation)
        assert len(complaints) == before, complaints[before:]
        # one vector is typed; it lives on the Sample tab, and with the box ticked
        # (the default) its other sign is used as well: the satellites come in pairs
        assert ub.propagation is sample.propagation and sample.splitBox.isChecked()
        vectors = ub.propagationVector()
        assert len(vectors) == 2 and vectors[0][:2] == [1 / 3, 1 / 3] and vectors[1][2] == -vectors[0][2]
        assert len(sample.typedVectors()) == 1 and ';' not in sample.propagation.text()
        # With a UB that is not refined the two signs give different values: it
        # is off along c*, which moves both the same way. Their mean is the
        # component, and the report says that they differ.
        assert abs(vectors[0][2] - 0.0855) < 0.003, vectors
        assert 'the two signs give values' in ub.report.toPlainText()
        # as a tick box of "also refine": refined with the UB, and it reaches the
        # Sample tab when the refined UB is applied, not before
        sample.propagation.setText('1/3 1/3 0.07')
        ub.fitCell.setChecked(True)
        ub.fitK.setChecked(True)
        quiet(ub.refineUB)
        assert sample.propagation.text() == '1/3 1/3 0.07' and ub.refinedK.startswith('1/3 1/3 0.08')
        assert 'goes to the Sample tab' in ub.report.toPlainText()
        quiet(ub.applyRefined)
        vectors = ub.propagationVector()
        assert 0.082 < vectors[0][2] < 0.089 and sample.propagation.text().startswith('1/3 1/3 0.08'), vectors
        assert 'the two signs give values' not in ub.report.toPlainText()
        ub.fitK.setChecked(False)
        # with the box off there is the one vector, and only one of every pair
        sample.splitBox.setChecked(False)
        assert len(ub.propagationVector()) == 1
        sample.splitBox.setChecked(True)
        # applying a refinement with a zero moves the geometry: the table is filled again, not emptied
        ub.fitZero.setChecked(True)
        quiet(ub.refineUB)
        quiet(ub.applyRefined)
        assert len(ub.peaks) > 10 and sum(1 for p in ub.peaks if p['hkl'] is not None) > 10
        assert 'found again' in ub.report.toPlainText()
        # the satellites in the viewer
        viewer.satelliteBox.setChecked(True)
        kinds = [kind for _pos, _text, kind in viewer.overlayPeaks()]
        assert kinds.count('satellite') > 10 and kinds.count('predicted') > 5, (kinds.count('satellite'), kinds.count('predicted'))
        ub.propagation.setText('')
        assert 'satellite' not in [kind for _pos, _text, kind in viewer.overlayPeaks()]
        # label and field stay together: the label takes no room it does not need
        holder = gui.pair('threshold (sigma)', gui.spin(8.0, 1.0, 100.0, 0.5, 1, 60))
        holder.resize(900, 30)
        holder.show()
        _cache['app'].processEvents()
        label, field = holder.layout().itemAt(0).widget(), holder.layout().itemAt(1).widget()
        assert field.x() - (label.x() + label.width()) < 12, (label.geometry(), field.geometry())
    finally:
        ub.fitZero.setChecked(False)
        ub.propagation.setText('')
        viewer.satelliteBox.setChecked(False)
        _cache.pop('win', None)


def test_brighter_and_darker_scale_every_panel_from_its_own_limits():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    complaints = _cache['complaints']
    try:
        # Interactive: three panels whose limits differ by orders of magnitude
        tab = win.interactiveTab
        quiet(tab.rebuild)
        if tab.viewer is None:
            return skip('the interactive viewer could not be built without a display')
        panels = dict((name, axes) for name, axes, _setter in tab._targetPanels())
        assert len(panels) == 3
        before = dict((name, tab._clim(axes)) for name, axes in panels.items())
        tab._nudge(1.4)
        after = dict((name, tab._clim(axes)) for name, axes in panels.items())
        for name in panels:
            lo, hi = before[name]
            assert abs(after[name][0] - lo) < 1e-9 * max(abs(lo), 1) and abs((after[name][1] - lo) / (hi - lo) - 1.4) < 1e-6, name
        tops = sorted(v[1] for v in after.values())
        assert tops[-1] > 3 * tops[0]                 # they are not one scale
        # Detector: the buttons exist and leave 'auto'
        det = win.detectorTab
        det._replot()
        lo, hi = det._mesh.get_clim()
        det._nudge(0.7)
        assert not det.autoScale.isChecked() and abs(det._mesh.get_clim()[1] - (lo + 0.7 * (hi - lo))) < 1e-3   # the fields have three decimals
        assert not complaints or 'colour' not in complaints[-1]
    finally:
        win.detectorTab.autoScale.setChecked(True)
        _cache.pop('win', None)


def test_cuts_in_reciprocal_lattice_units_are_drawn_on_lattice_axes():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    complaints = _cache['complaints']
    try:
        quiet(win.sampleTab.applyUB)
        two, one = win.cut2DTab, win.cut1DTab
        for edit, text in ((two.p1Edit, '0 0 0'), (two.p2Edit, '1 1 0'), (two.p3Edit, '0 0 1')):
            edit.setText(text)
        two.width.setValue(0.3)
        two.dQx.setValue(0.03)
        two.dQy.setValue(0.03)
        before = len(complaints)
        two.rluBox.setChecked(True)
        quiet(two.cut)
        axes = two.canvas.figure.axes[0]
        # DMCpy's reciprocal-lattice axes: labelled with the directions of the plane, the data in 1/AA
        assert hasattr(axes, 'sample') and '[RLU]' in axes.get_xlabel() and len(complaints) == before
        two.rluBox.setChecked(False)
        for edit, text in ((two.p1Edit, '0 0 0'), (two.p2Edit, '1 0 0'), (two.p3Edit, '0 1 0')):
            edit.setText(text)
        quiet(two.cut)
        assert 'in the plane' in two.canvas.figure.axes[0].get_xlabel()
        # the 1D cut: H, K and L under every tick
        one.p1Edit.setText('1 1 -0.5')
        one.p2Edit.setText('1 1 0.5')
        one.rluBox.setChecked(True)
        quiet(one.cut)
        assert one.xAxis.currentText() == 'all three'
        one.canvas.draw()
        labels = [t.get_text() for t in one.canvas.figure.axes[0].get_xticklabels() if t.get_text()]
        assert labels and all(len(text.split('\n')) == 3 for text in labels), labels
        h, k, l = [float(v.replace('−', '-')) for v in labels[len(labels) // 2].split('\n')]
        assert abs(h - 1) < 1e-3 and abs(k - 1) < 1e-3 and -0.6 < l < 0.6
        one.xAxis.setCurrentIndex(2)
        assert one.canvas.figure.axes[0].get_xlabel() == 'L' and len(complaints) == before
    finally:
        win.cut1DTab.xAxis.setCurrentIndex(4)
        _cache.pop('win', None)


def test_an_integrated_intensity_shows_how_it_was_arrived_at():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    complaints = _cache['complaints']
    tab = win.integrateTab
    try:
        quiet(win.sampleTab.applyUB)
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('0 0 6; 1 1 1')
        before = len(complaints)
        for method in tab.METHODS:
            for button in tab.methodGroup.buttons():
                if button.text() == method:
                    button.setChecked(True)
            quiet(tab.integrate)
            tab.table.selectRow(0)
            row = tab._selected()
            result = row['behind'][0]
            axes = tab.canvas.figure.axes[0]
            labels = axes.get_legend_handles_labels()[1]
            said = ' '.join(text.get_text() for text in axes.texts)
            assert method + ':' in said and 'I = ' in said and 'points peak' in said, (method, said)
            assert any('peak' in label for label in labels) and 'background' in labels, (method, labels)
            if method != 'ellipsoid':
                # the curve is the one the integration used, and the line is on it
                curve = result['curve']
                assert len(curve['a3']) == len(curve['y']) == len(curve['used']) and 'background line' in labels
                inside = np.abs(curve['a3'] - curve['predicted']) <= result['a3HalfWidth']
                assert inside.sum() >= 3 and (~inside).sum() >= 2
            if method in ('box', 'adaptive', 'intArea'):
                assert 'summed' in labels, (method, labels)
            if method == 'profile':
                assert 'fitted' in labels and 'fit: centre' in said
            # under it the data with the region drawn in: the detector at the
            # peak and the scan against A3, the reflection inside the outline
            panels = tab.canvas.figure.axes[1:]
            assert len(panels) == 3 and all(len(panel.images) == 1 for panel in panels), method
            assert [panel.get_xlabel() for panel in panels] == ['|2theta| (deg)', 'A3 (deg)', 'A3 (deg)']
            for panel, point in zip(panels, ((abs(result['gamma']), None), (result['a3'], abs(result['gamma'])),
                                             (result['a3'], None))):
                solid = [line for line in panel.lines if line.get_linestyle() == '-' and len(line.get_xdata()) > 2]
                assert len(solid) == 1, (method, len(solid))
                x, y = solid[0].get_xdata(), solid[0].get_ydata()
                assert min(x) < point[0] < max(x) and (point[1] is None or min(y) < point[1] < max(y)), method
        tab.regionBox.setChecked(False)
        assert len(tab.canvas.figure.axes) == 1
        # the help names every method and every picture
        tab.helpButton.click()
        said = tab.helpWindow.findChild(sys.modules['DMCpy.gui.dmc_gui'].QtWidgets.QTextBrowser).toPlainText()
        assert all(method in said for method in tab.METHODS) and tab.helpWindow.isVisible()
        assert all(title in said for title in ('detector at the peak', 'summed over its rows',
                                               'summed over its columns'))
        tab.helpWindow.close()
        tab.regionBox.setChecked(True)
        assert len(tab.canvas.figure.axes) == 4
        # the box: the number in the table is the shaded area, done again here from the curve
        for button in tab.methodGroup.buttons():
            if button.text() == 'box':
                button.setChecked(True)
        quiet(tab.integrate)
        result = tab.rows[0]['behind'][0]
        curve = result['curve']
        x = curve['a3'] - curve['predicted']
        peak = (np.abs(x) <= result['a3HalfWidth']) & (curve['used'] > 0)
        step = np.deg2rad(abs(np.median(np.diff(curve['a3']))))
        line = (result['background'] + result['slope'] * x) * curve['used']
        again = float(((curve['y'] * tab.scale - line)[peak]).sum() * step)
        assert abs(again / result['intensity'] - 1.0) < 0.02, (again, result['intensity'])
        # every method on the selected reflection, with the whole list behind it
        tab.table.selectRow(0)
        quiet(tab.compareMethods)
        text = tab.report.toPlainText().split('every method on')[-1]
        assert all(('\n  %-10s' % method) in text for method in tab.METHODS), text
        assert len(complaints) == before, complaints[before:]
    finally:
        _cache.pop('win', None)
