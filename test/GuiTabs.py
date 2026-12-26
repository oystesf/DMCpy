# SPDX-License-Identifier: MPL-2.0
"""The UB and Integrate tabs of zebragui, driven without a display.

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
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return None
    from DMCpyZEBRA import DataFile, DataSet
    complaints = []
    dmc_gui.errorBox = lambda parent, title, text: complaints.append(text)
    dmc_gui.confirmBox = lambda parent, title, text: True
    dmc_gui.choiceBox = lambda parent, title, text, yes, no: True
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
    from DMCpyZEBRA import UB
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
    from DMCpyZEBRA import Integration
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
    from DMCpyZEBRA import DataFile, DataSet
    ds = quiet(DataSet.DataSet, [quiet(DataFile.loadDataFile, os.path.join(folder(), 'dmc2022n0%d.hdf' % n),
                                       unitCell=np.array([5.0, 5.0, 5.0, 90.0, 90.0, 90.0])) for n in (12105, 12106)])
    win._dataLoaded(ds)
    sample = win.sampleTab
    assert not sample.ubApplied
    sample.projection = None                    # no vectors in use (other tests of this window may have set some)
    for each in ds.sample:
        each.projectionVectors = None
    # the tabs in the order of the work, and the viewer in Q with the predicted peaks off until ticked
    names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert names[:3] == ['Files', 'Sample', '2D detector'], names
    names = [win.detector2DTabs.tabText(i) for i in range(win.detector2DTabs.count())]
    assert names[:2] == ['3D viewer', 'UB'], names
    assert not win.viewerTab.rlu() and not win.viewerTab.predictedBox.isChecked() and win.viewerTab.labelPeaksBox.isChecked()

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
        quiet(ub.findPeaks)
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
        # the projection vectors alone are set without touching the UB
        sample.p1Edit.setText('0 0 1')
        sample.p2Edit.setText('1 1 0')
        before = len(complaints)
        quiet(sample.setProjection)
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
        from DMCpyZEBRA import Integration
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
        viewer.predictedBox.setChecked(True)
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
        viewer.predictedBox.setChecked(False)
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
        said = tab.helpWindow.findChild(sys.modules['DMCpyZEBRA.gui.dmc_gui'].QtWidgets.QTextBrowser).toPlainText()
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


def cutTabs():
    """The 2D and the 1D cut tab on their own, without data; None without Qt."""
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return None
    _cache['app'] = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    return dmc_gui, dmc_gui.Cut2DTab(None), dmc_gui.Cut1DTab(None)


def besides(dmc_gui, field):
    """The title of the box a field is in, and the text of its label."""
    holder = field.parentWidget()
    return holder.parentWidget().title(), holder.findChild(dmc_gui.QtWidgets.QLabel).text()


def test_the_width_of_a_2d_cut_is_set_with_the_bins_in_inverse_angstrom():
    tabs = cutTabs()
    if tabs is None:
        return skip('no Qt')
    dmc_gui, two, one = tabs
    unit = '(1/Å)'
    assert besides(dmc_gui, two.width) == ('binning', 'width ' + unit)
    assert besides(dmc_gui, two.dQx) == ('binning', 'dQx ' + unit)
    assert besides(dmc_gui, two.dQy) == ('binning', 'dQy ' + unit)
    assert 'whatever the rlu box says' in two.width.toolTip()


def test_the_rlu_box_of_a_2d_cut_reads_only_the_three_points_as_hkl():
    tabs = cutTabs()
    if tabs is None:
        return skip('no Qt')
    tip = tabs[1].rluBox.toolTip()
    assert 'How the three points are read' in tip and 'and the bin sizes are read' not in tip
    assert 'The width and the bin sizes are\nalways in 1/Å' in tip


def test_the_widths_and_the_step_of_a_1d_cut_are_labelled_in_inverse_angstrom():
    tabs = cutTabs()
    if tabs is None:
        return skip('no Qt')
    dmc_gui, two, one = tabs
    labels = [besides(dmc_gui, field)[1] for field in (one.width, one.widthZ, one.stepSize)]
    assert labels == ['width (1/Å)', 'widthZ (1/Å)', 'step (1/Å)']


def viewerTab(names):
    """The interactive viewer's tab, not shown, with files of these names; None without Qt."""
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return None
    _cache['app'] = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    tab = dmc_gui.InteractiveTab(None)
    tab.setDataSet([type('File', (), {'fileName': name})() for name in names])
    return tab


def test_previous_and_next_step_through_the_files_of_the_viewer_and_stop_at_the_ends():
    tab = viewerTab(['a.hdf', 'b.hdf', 'c.hdf'])
    if tab is None:
        return skip('no Qt')
    seen = [(tab.fileCombo.currentIndex(), tab._wanted, tab.previousButton.isEnabled(), tab.nextButton.isEnabled())]
    for button in (tab.nextButton, tab.nextButton, tab.previousButton):
        button.click()
        seen.append((tab.fileCombo.currentIndex(), tab._wanted, tab.previousButton.isEnabled(), tab.nextButton.isEnabled()))
    assert seen == [(0, 0, False, True), (1, 1, True, True), (2, 2, True, False), (1, 1, True, True)]


def test_the_region_of_the_integrate_tab_is_set_in_a_settings_pop_up():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    tab = win.integrateTab
    fields = (tab.radial, tab.transverse, tab.vertical, tab.shell, tab.solidAngleBox)
    assert all(tab.settingsDialog.isAncestorOf(w) and not tab.isAncestorOf(w) for w in fields)
    assert not tab.settingsDialog.isVisible()
    tab.settingsButton.click()
    assert tab.settingsDialog.isVisible()
    tab.settingsDialog.hide()


def test_previous_and_next_step_through_the_files_of_the_detector_tab_and_stop_at_the_ends():
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return skip('no Qt')
    _cache['app'] = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    tab = dmc_gui.DetectorTab(type('Main', (), {'ds': None})())
    tab.setDataSet([type('File', (), {'fileName': name})() for name in ('a.hdf', 'b.hdf', 'c.hdf')])
    seen = [(tab.fileCombo.currentIndex(), tab.previousButton.isEnabled(), tab.nextButton.isEnabled())]
    for button in (tab.nextButton, tab.nextButton, tab.previousButton):
        button.click()
        seen.append((tab.fileCombo.currentIndex(), tab.previousButton.isEnabled(), tab.nextButton.isEnabled()))
    assert seen == [(0, False, True), (1, True, True), (2, True, False), (1, True, True)]


def test_with_one_file_the_viewer_has_neither_previous_nor_next():
    tab = viewerTab(['a.hdf'])
    if tab is None:
        return skip('no Qt')
    assert not tab.previousButton.isEnabled() and not tab.nextButton.isEnabled()


def viewer3D(log=False):
    """DMCpyZEBRA's Viewer3D on made-up counts, drawn; and a function that presses (and releases) the mouse at a height of a bar."""
    from matplotlib.backend_bases import MouseEvent
    from DMCpyZEBRA import Viewer3D
    data = 1.0 + 99.0 * np.random.default_rng(0).random((10, 12, 6))
    edges = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 13), np.linspace(-0.1, 0.1, 7), indexing='ij')
    viewer = Viewer3D.Viewer3D(data, edges, log=log, outputFunction=lambda *a: None)
    fig = viewer.ax.get_figure()
    fig.canvas.draw()

    def mouse(ax, name, fraction=0.5, **kw):
        x, y = ax.transAxes.transform((0.5, fraction))
        event = MouseEvent(name, fig.canvas, x, y, button=1, **kw)
        fig.canvas.callbacks.process(name, event)
    return viewer, fig, mouse


def test_the_3d_viewer_has_one_colour_bar_where_a_click_sets_the_max_and_the_lower_handle_moves_the_min():
    viewer, fig, mouse = viewer3D()
    low, top = viewer.caxis
    bar = fig.s_clim.ax
    mouse(bar, 'button_press_event', 0.6)
    mouse(bar, 'button_release_event', 0.6)
    assert np.allclose(viewer.caxis, (low, low + 0.6 * (top - low)), rtol=1e-3)
    mouse(bar, 'button_press_event', 0.01)                  # on the lower handle: it is dragged
    mouse(bar, 'motion_notify_event', 0.2)
    mouse(bar, 'button_release_event', 0.2)
    assert np.allclose(viewer.caxis, (low + 0.2 * (top - low), low + 0.6 * (top - low)), rtol=1e-3)
    mouse(bar, 'button_press_event', 0.1)                   # below the lower handle: still the max
    mouse(bar, 'button_release_event', 0.1)
    assert np.allclose(viewer.caxis, (low, low + 0.1 * (top - low)), rtol=1e-3)
    viewer.set_clim(5.0, 50.0)                              # a script's call: the bar runs from there
    assert np.allclose(viewer.caxis, (5.0, 50.0)) and np.allclose(fig.s_clim.val, (0.0, 1.0))
    assert not hasattr(fig, 's_cmin') and not hasattr(fig, 's_cmax')


def test_x10_and_div10_move_the_top_of_the_colour_scale_by_a_decade_also_on_a_log_scale():
    for log in (False, True):
        viewer, fig, mouse = viewer3D(log)
        low, top = viewer.caxis
        for ax in (fig.b_up.ax, fig.b_up.ax):
            mouse(ax, 'button_press_event')
            mouse(ax, 'button_release_event')
        wanted = top + 2.0 if log else low + 100.0 * (top - low)
        assert np.allclose(viewer.caxis, (low, wanted)) and np.allclose(viewer.im.get_clim(), (low, wanted)), log
        mouse(fig.b_down.ax, 'button_press_event')
        mouse(fig.b_down.ax, 'button_release_event')
        assert np.allclose(viewer.caxis, (low, top + 1.0 if log else low + 10.0 * (top - low))), log


def test_files_are_grouped_into_the_values_of_a_series_and_a_file_without_a_value_is_left_out():
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return skip('no Qt')
    # a made-up series: four files at 50-52 mK, the next at 57 mK, one without a temperature
    files = [type('File', (), {'temperature': np.array([t])})() for t in (0.0500, 0.0512, 0.0523, 0.0518, 0.0566, np.nan)]
    groups, left = dmc_gui.seriesGroups(files, 'temperature', 0.05)
    assert [g for _v, g in groups] == [[0, 1, 3, 2], [4]] and left == [(5, 'no temperature recorded')]
    assert np.isclose(groups[0][0], np.mean([0.0500, 0.0512, 0.0523, 0.0518]))
    assert [dmc_gui.seriesName(v) for v in (groups[0][0], 5.1234)] == ['51 mK', '5.12 K']
    assert [g for _v, g in dmc_gui.seriesGroups(files, 'temperature', 0.01)[0]] == [[0], [1], [3, 2], [4]]


def test_a_panel_of_the_series_is_the_cut_of_that_value_alone():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    try:
        series_panels_are_single_cuts(win)
    finally:
        _cache.pop('win', None)


def series_panels_are_single_cuts(win):
    from DMCpyZEBRA import DataSet
    quiet(win.sampleTab.applyUB)
    ds = win.ds
    dialog = win.filesTab.seriesDialog()
    dialog.tolerance.setValue(0.01)                      # 12105 and 12106 differ by 0.04 % in temperature: two values
    assert dialog.table.rowCount() == 2
    dialog.useButton.click()
    groups = win.series['groups']
    assert [len(g) for _v, g in groups] == [1, 1]
    two, one = win.cut2DTab, win.cut1DTab
    two.seriesBox.setChecked(True)
    for tab in (two, one):      # every scan whole: 12105 (A3 50 .. 140) and 12106 (140 .. 212) share one step
        tab.sameA3.setChecked(False)
    quiet(two.cut)
    args = dict(points=np.array([[float(v) for v in e.text().split()] for e in (two.p1Edit, two.p2Edit, two.p3Edit)]),
                width=two.width.value(), dQx=two.dQx.value(), dQy=two.dQy.value(), rlu=two.rluBox.isChecked(), steps=two.steps.value())
    for (value, files), (name, _value, out) in zip(groups, two.seriesResult):
        alone = quiet(DataSet.DataSet([ds[i] for i in files]).cutQPlane, **args)
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(list(alone[0]) + list(alone[1]), list(out[0]) + list(out[1]))), name
    assert sum(ax.get_visible() and bool(ax.collections) for ax in two.canvas.figure.axes) >= 2
    one.seriesBox.setChecked(True)
    quiet(one.cut)
    for (value, files), (name, _value, (pos, I, err)) in zip(groups, one.seriesResult):
        P = [np.array([float(v) for v in e.text().split()]) for e in (one.p1Edit, one.p2Edit)]
        alone = quiet(DataSet.DataSet([ds[i] for i in files]).cut1D, P[0], P[1], rlu=one.rluBox.isChecked(), stepSize=one.stepSize.value(),
                      width=one.width.value(), widthZ=one.widthZ.value(), optimize=one.optimizeBox.isChecked())
        assert np.array_equal(alone[1], I, equal_nan=True) and np.array_equal(alone[0], pos), name
    assert len(one.canvas.figure.axes[0].lines) >= 2
    one.eachPanel.setChecked(True)
    assert sum(ax.get_visible() for ax in one.canvas.figure.axes) == 2


def test_a_cut_by_centre_step_and_points_has_that_many_bins_centred_on_the_centre():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    try:
        quiet(win.sampleTab.applyUB)
        one = win.cut1DTab
        one.byCentre.setChecked(True)
        one.rluBox.setChecked(True)
        one.centreEdit.setText('1 0 0')
        one.stepEdit.setText('0 0.01 0')
        for n in (50, 51):          # an even number, and an odd one
            one.points.setValue(n)
            quiet(one.cut)
            pos = one.result[0]
            wanted = np.array([[1.0], [0.0], [0.0]]) + np.outer([0.0, 0.01, 0.0], np.arange(n) - 0.5 * (n - 1))
            assert pos.shape == (3, n) and np.allclose(pos, wanted, atol=1e-9), n
        assert np.allclose(pos[:, 25], [1.0, 0.0, 0.0], atol=1e-12)        # odd: a bin on the centre
        assert np.isclose(one.settings['stepSize'], np.linalg.norm(win.ds[0].sample.calculateHKLToQxQyQz(0.0, 0.01, 0.0)))
        one.rluBox.setChecked(False)                                      # in Q the bin size is |step|
        one.centreEdit.setText('0.5 -2.8 0')
        one.stepEdit.setText('0.01 0 0')
        one.points.setValue(20)
        quiet(one.cut)
        assert one.result[0].shape == (3, 20) and np.isclose(one.settings['stepSize'], 0.01)
        assert np.allclose(one.result[0][:, [0, -1]].T, [[0.405, -2.8, 0.0], [0.595, -2.8, 0.0]])
    finally:
        _cache.pop('win', None)


def test_integrate_asks_once_when_the_ub_misses_the_checked_reflections():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    from DMCpyZEBRA.gui import dmc_gui
    saved, asked = dmc_gui.choiceBox, []
    try:
        quiet(win.sampleTab.applyUB)
        tab, ub = win.integrateTab, np.asarray(win.ds[0].sample.UB, dtype=float)
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('1 1 0')
        hkls = ([1, 1, 0], [1, 1, 1], [0, 0, 2])
        for offset, answer, questions, integrated in ((0.03, False, 1, False), (0.03, True, 1, True), (0.0, False, 0, True)):
            win.ubTab.peaks = [{'state': 'found', 'satellite': False, 'hkl': h, 'q': list(ub @ np.asarray(h, float) + [offset, 0.0, 0.0])}
                               for h in hkls] + [{'state': 'not found', 'satellite': False, 'hkl': [2, 0, 0], 'q': [9.0, 9.0, 9.0]}]
            asked.clear()
            tab.results = []
            dmc_gui.choiceBox = lambda parent, title, text, yes, no: asked.append(text) or answer
            quiet(tab.integrate)
            assert len(asked) == questions and bool(tab.results) == integrated, (offset, answer)
            if questions:
                assert 'misses the checked reflections by 0.030' in asked[0] and '(median of 3)' in asked[0]
    finally:
        dmc_gui.choiceBox = saved
        win.ubTab.peaks = []
        _cache.pop('win', None)


def test_the_pop_up_sets_the_centre_of_the_selected_reflection_by_hand_also_for_a_series_and_clear_all_forgets_it(tmp_path):
    """The centre button left the main row for the pop-up "this
    reflection...". A click in its rocking curve puts the A3 in its box, one in its detector picture the angle and the
    height; nothing is kept before Apply. Kept for a series and listed in what it exports; "clear all set by hand" in
    Settings forgets it."""
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    from matplotlib.backend_bases import MouseEvent
    from DMCpyZEBRA import Integration
    tab = win.integrateTab

    def click(dialog, names, x, y):
        canvas = dialog.canvas.canvas
        canvas.draw()
        ax = [ax for ax, shown in dialog.clickAxes.items() if shown == names][0]
        px, py = ax.transData.transform((x, y))
        canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', canvas, px, py, button=1))
    try:
        quiet(win.sampleTab.applyUB)
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('0 0 6; 1 1 1')
        quiet(tab.integrate)
        tab.table.selectRow(1)
        hkl = tab._selected()['hkl']
        key = Integration._key(hkl)
        a0, g0, z0 = tab._selected()['behind'][0]['region']['centre']
        quiet(tab.openByHand)
        dialog = tab.byHandDialog
        click(dialog, ('a3', None), a0 + 0.3, np.mean(dialog.canvas.figure.axes[0].get_ylim()))
        assert not tab.byHand                                    # nothing before Apply
        quiet(dialog.applyButton.click)
        row = tab._selected()
        assert list(tab.byHand) == [key] and row['hkl'] == hkl and tab.byHand[key]['centre'][1:] == (None, None)
        assert abs(tab.byHand[key]['centre'][0] - (a0 + 0.3)) < 1e-4
        assert np.isclose(row['behind'][0]['region']['centre'][0], tab.byHand[key]['centre'][0], atol=1e-9)
        assert 'by hand' in tab._flagText(row) and 'set by hand           : 1' in tab.report.toPlainText()
        quiet(tab.openByHand)
        dialog = tab.byHandDialog
        click(dialog, ('twoTheta', 'height'), abs(np.rad2deg(g0)) + 0.2, 1000.0 * z0 + 3.0)
        quiet(dialog.applyButton.click)
        a, g, z = tab._selected()['behind'][0]['region']['centre']
        assert np.allclose((a, abs(np.rad2deg(g)), 1000.0 * z), (a0 + 0.3, abs(np.rad2deg(g0)) + 0.2, 1000.0 * z0 + 3.0), atol=1e-3)
        # a series (the two scans do not overlap: the reflection is in one) and what it exports
        win.ds[0].temperature, win.ds[1].temperature = np.array([20.0]), np.array([1.7])
        tab.seriesBox.setChecked(True)
        quiet(tab.integrate)
        mine = [r for r in tab.results if Integration._key(r['hkl']) == key]
        assert mine and all(r['centreByHand'] and np.allclose(r['region']['centre'], (a, g, z)) for r in mine)
        assert not any(r['centreByHand'] for r in tab.results if Integration._key(r['hkl']) != key)
        quiet(tab.exportTo, str(tmp_path / 'series.txt'))
        assert '"byHand"' in (tmp_path / 'series.txt').read_text()
        tab.seriesBox.setChecked(False)
        quiet(tab.clearByHandButton.click)
        assert not tab.byHand and not any(r.get('centreByHand') for r in tab.results)
    finally:
        tab.seriesBox.setChecked(False)
        _cache.pop('win', None)


def test_a_series_along_the_file_number_or_along_values_typed_by_hand():
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return skip('no Qt')
    names = (os.path.join('data', 'dmc2022n012106.hdf'), os.path.join('data', 'zebra2026n000021.hdf'),
             os.path.join('data', 'dmc2022n012105.hdf'), 'other.hdf')
    files = [type('File', (), {'fileName': name})() for name in names]
    # every file its own value: the tolerance does not join 12105 and 12106
    groups, left = dmc_gui.seriesGroups(files, 'file number')
    assert groups == [(21.0, [1]), (12105.0, [2]), (12106.0, [0])] and left == [(3, 'no file number recorded')]
    groups, left = dmc_gui.seriesGroups(files, 'field (T)', values=[0.5, 0.5004, float('nan'), 0.5])
    assert groups == [(0.5, [0, 3]), (0.5004, [1])] and left == [(2, 'no value typed')]
    assert dmc_gui.seriesName(12105.0, 'file number') == 'file number 12105'
    assert dmc_gui.seriesName(0.5, 'field (T)') == 'field 0.5 T' and dmc_gui.seriesName(3.0, 'pressure') == 'pressure 3'


def test_the_series_dialog_takes_file_numbers_and_typed_values_and_the_integrate_tab_runs_along_them():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    tab = win.integrateTab
    try:
        dialog = win.filesTab.seriesDialog()
        dialog.alongN.setChecked(True)
        assert dialog.series['parameter'] == 'file number' and not dialog.tolerance.isEnabled()
        assert dialog.series['groups'] == [(12105.0, [0]), (12106.0, [1])]
        dialog.alongX.setChecked(True)
        assert dialog.table.rowCount() == 2 and dialog.series['groups'] == [] and len(dialog.series['left']) == 2
        dialog.table.item(1, 0).setText('0.5')
        assert dialog.series['groups'] == [(0.5, [1])] and dialog.series['left'] == [(0, 'no value typed')]
        assert 'no value typed' in dialog.table.item(0, 5).text() and dialog.series['parameter'] == 'field (T)'
        dialog.accept()
        assert win.series['values'][1] == 0.5 and np.isnan(win.series['values'][0])
        quiet(win.sampleTab.applyUB)
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('0 0 6; 1 1 1')
        tab.seriesBox.setChecked(True)
        tab.seriesAlong.setCurrentText('typed')
        quiet(tab.integrate)
        x = dict((r['fileIndex'], r['x']) for r in tab.results)
        assert x[1] == 0.5 and np.isnan(x[0]) and 'series along          : field (T)' in tab.report.toPlainText()
        for i in range(tab.table.rowCount()):
            tab.table.selectRow(i)
            if tab._selected()['fileIndex'] == 1:
                break
        assert tab.canvas.figure.axes[1].get_xlabel() == 'field (T)'
    finally:
        tab.seriesBox.setChecked(False)
        win.series = None
        _cache.pop('win', None)


def test_the_cell_of_a_ub_is_the_cell_its_b_matrix_was_made_from():
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return skip('no Qt')
    from DMCpyZEBRA import UB
    for cell in ([7.0, 7.0, 4.0, 90.0, 90.0, 120.0], [5.1, 6.2, 7.3, 81.0, 97.0, 112.0]):
        ub = UB.rotationFromVector([0.3, -0.2, 0.9]) @ UB.bMatrix(cell)
        assert np.allclose(dmc_gui.cellFromUB(ub), cell, rtol=0, atol=1e-9), cell


def test_a_ub_typed_by_hand_is_applied_with_its_cell_and_a_singular_or_mirrored_one_is_refused():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    from DMCpyZEBRA import UB
    from DMCpyZEBRA.gui import dmc_gui
    sample, complaints = win.sampleTab, _cache['complaints']
    saved, asked = dmc_gui.confirmBox, []
    cell = [7.0, 7.0, 4.0, 90.0, 90.0, 120.0]
    typed = UB.rotationFromVector([0.1, -0.2, 0.3]) @ UB.bMatrix(cell)
    try:
        dmc_gui.confirmBox = lambda parent, title, text: asked.append(text) or True
        quiet(sample.applyUB)
        dialog = sample.ubByHand()
        # filled with the UB in use; nine numbers pasted into one box fill all nine
        assert [float(e.text()) for e in dialog.cells] == [float('%+.6f' % v) for v in np.ravel(win.ds[0].sample.UB)]
        dialog.cells[4].setText('\n'.join(' '.join('%.12f' % v for v in r) for r in typed))
        assert [float(e.text()) for e in dialog.cells] == [float('%.12f' % v) for v in typed.ravel()]
        dialog.applyButton.click()
        assert len(asked) == 1 and 'The UB in use is two reflections' in asked[0] and not dialog.isVisible()
        assert all(np.allclose(df.sample.UB, typed, rtol=0, atol=1e-11) for df in win.ds)
        assert np.allclose(sample.unitCell(), cell, atol=1e-4) and sample.ubSource == 'typed by hand' and sample.ubApplied
        # what the report prints can be pasted back
        text = sample.report.toPlainText().split('UB in use: typed by hand\n')[1].splitlines()[:3]
        dialog = sample.ubByHand()
        dialog.cells[0].setText('\n'.join(text))
        dialog.applyButton.click()
        assert np.allclose(win.ds[0].sample.UB, typed, rtol=0, atol=1e-6)
        before = len(complaints)
        for wrong in (np.vstack([typed[:2], typed[0]]), -typed):
            dialog = sample.ubByHand()
            dialog.cells[0].setText(' '.join('%.12f' % v for v in wrong.ravel()))
            dialog.applyButton.click()
            assert dialog.isVisible() and np.allclose(win.ds[0].sample.UB, typed, atol=1e-6)
            dialog.reject()
        assert len(complaints) == before + 2 and all('determinant' in c for c in complaints[before:])
    finally:
        dmc_gui.confirmBox = saved
        _cache.pop('win', None)


def test_the_series_panels_of_a_2d_cut_are_on_lattice_axes_when_the_single_cut_is():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    two = win.cut2DTab
    try:
        quiet(win.sampleTab.applyUB)
        dialog = win.filesTab.seriesDialog()
        dialog.tolerance.setValue(0.01)                      # two values, one scan each
        dialog.useButton.click()

        def maps():
            return [ax for ax in two.canvas.figure.axes if ax.get_visible() and ax.collections and ax.get_label() != '<colorbar>']
        for rlu in (True, False):
            two.rluBox.setChecked(rlu)
            two.seriesBox.setChecked(False)
            quiet(two.cut)
            single = maps()
            labels = [(ax.get_xlabel(), ax.get_ylabel()) for ax in single]      # before the figure is cleared
            two.seriesBox.setChecked(True)
            quiet(two.cut)
            panels = maps()
            assert len(single) == 1 and len(panels) == 2, rlu
            assert all(hasattr(ax, 'sample') == rlu for ax in single + panels), rlu
            # the first panel carries both labels, in Q as on the lattice
            assert (panels[0].get_xlabel(), panels[0].get_ylabel()) == labels[0] and labels[0][0], rlu
            # one extent for all panels, as the shared axes in Q
            assert panels[0].get_xlim() == panels[1].get_xlim() and panels[0].get_ylim() == panels[1].get_ylim(), rlu
    finally:
        two.seriesBox.setChecked(False)
        two.rluBox.setChecked(True)
        win.series = None
        _cache.pop('win', None)


def _typeRange(two, values=(-0.5, 1.5, -0.25, 0.75)):
    two.autoRange.setChecked(False)
    for box, value in zip((two.xmin, two.xmax, two.ymin, two.ymax), values):
        box.setValue(value)


def _readOnAxes(ax):
    """What the bottom and the left axis read at the edges of the view: x at the bottom left and right, y at the bottom
    and the top. On lattice axes by the axes' own grid finder, which writes the tick labels; on plain axes the limits."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    if not hasattr(ax, 'sample'):
        return np.array([x0, x1, y0, y1])
    h, k = ax.get_grid_helper().grid_finder.inv_transform_xy([x0, x1, x0], [y0, y0, y1])
    return np.array([h[0], h[1], k[0], k[2]])


def _maps(two):
    return [ax for ax in two.canvas.figure.axes if ax.get_visible() and ax.collections and ax.get_label() != '<colorbar>']


def test_the_range_of_a_2d_cut_is_in_the_units_of_its_axes_and_set_without_cutting_again():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    two, gui = win.cut2DTab, _cache['gui']
    QTest = __import__(gui.QT_BINDING + '.QtTest', fromlist=['QTest']).QTest
    try:
        quiet(win.sampleTab.applyUB)

        def view():
            ax, = _maps(two)
            return ax, np.array([ax.get_xlim(), ax.get_ylim()])
        for rlu in (True, False):
            two.rluBox.setChecked(rlu)
            two.autoRange.setChecked(True)
            quiet(two.cut)
            result, auto = two.result, view()[1]
            _typeRange(two)
            ax, lims = view()
            assert two.result is result, rlu                    # drawn again, not cut again
            assert hasattr(ax, 'sample') == rlu, rlu             # the plane is 120 deg on lattice axes
            assert np.allclose(_readOnAxes(ax), (-0.5, 1.5, -0.25, 0.75)), (rlu, _readOnAxes(ax))
            # typed key by key, a box is applied on Enter, not at every key (-1 for a moment while typing -1.5)
            two.xmax.lineEdit().selectAll()
            QTest.keyClicks(two.xmax, '0.5')
            assert np.allclose(_readOnAxes(view()[0]), (-0.5, 1.5, -0.25, 0.75)), rlu
            QTest.keyClick(two.xmax, gui.QtCore.Qt.Key_Return)
            assert np.allclose(_readOnAxes(view()[0]), (-0.5, 0.5, -0.25, 0.75)), rlu
            assert not two.cmin.keyboardTracking() and not two.cmax.keyboardTracking()
            two.autoRange.setChecked(True)
            assert np.allclose(view()[1], auto), rlu
    finally:
        two.autoRange.setChecked(True)
        two.rluBox.setChecked(True)


def test_one_range_is_set_on_every_panel_of_a_2d_cut_of_the_whole_series():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    two = win.cut2DTab
    try:
        quiet(win.sampleTab.applyUB)
        dialog = win.filesTab.seriesDialog()
        dialog.tolerance.setValue(0.01)                      # two values, one scan each
        dialog.useButton.click()
        two.seriesBox.setChecked(True)
        _typeRange(two)
        quiet(two.cut)
        panels = _maps(two)
        assert len(panels) == 2 and all(hasattr(ax, 'sample') for ax in panels)
        for ax in panels:
            assert np.allclose(_readOnAxes(ax), (-0.5, 1.5, -0.25, 0.75)), _readOnAxes(ax)
    finally:
        two.autoRange.setChecked(True)
        two.seriesBox.setChecked(False)
        win.series = None
        _cache.pop('win', None)


def test_the_bottom_and_left_axes_show_the_typed_range_on_a_hexagonal_and_an_orthogonal_plane():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    two = win.cut2DTab
    said = []
    two.statusMessage.connect(said.append)
    try:
        quiet(win.sampleTab.applyUB)
        two.rluBox.setChecked(True)
        for plane, angle in ((('0 0 0', '1 0 0', '0 1 0'), 60.0), (('0 0 0', '1 1 0', '0 0 1'), 90.0)):
            for edit, text in zip((two.p1Edit, two.p2Edit, two.p3Edit), plane):
                edit.setText(text)
            two.autoRange.setChecked(True)
            quiet(two.cut)
            auto = _maps(two)[0].get_xlim()
            _typeRange(two, (-1.0, 1.0, -1.0, 1.0))
            ax, = _maps(two)
            assert np.isclose(np.rad2deg(ax.sample.projectionAngle()), angle, atol=0.01), angle
            assert np.allclose(_readOnAxes(ax), (-1, 1, -1, 1)), (angle, _readOnAxes(ax))
            # x min not below x max (-1 and -1): x stays automatic, y is set, the status bar says why
            two.xmax.setValue(-1.0)
            ax, = _maps(two)
            assert np.allclose(ax.get_xlim(), auto) and np.allclose(_readOnAxes(ax)[2:], (-1, 1)), angle
            assert 'x min' in said[-1], said[-1:]
            two.xmax.setValue(1.0)
    finally:
        for edit, text in zip((two.p1Edit, two.p2Edit, two.p3Edit), ('0 0 0', '1 0 0', '0 1 0')):
            edit.setText(text)
        two.autoRange.setChecked(True)


def test_with_a_narrow_range_the_colour_bar_is_next_to_the_frame_at_its_height_and_both_are_centred():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    two = win.cut2DTab
    try:
        quiet(win.sampleTab.applyUB)
        two.rluBox.setChecked(True)
        two.autoRange.setChecked(True)
        quiet(two.cut)
        fig = two.canvas.figure
        for case, values in (('tall', (0.4, 0.6, -0.4, 1.0)), ('wide', (-0.5, 1.5, 0.2, 0.4))):
            _typeRange(two, values)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax, = _maps(two)
            bar, = [a for a in fig.axes if a.get_label() == '<colorbar>']
            frame, cb = ax.get_window_extent(), bar.get_window_extent()
            W, H = fig.bbox.width, fig.bbox.height
            assert 0 <= cb.x0 - frame.x1 < 0.05 * W, (case, frame, cb)
            assert abs(cb.y0 - frame.y0) < 2 and abs(cb.y1 - frame.y1) < 2, (case, frame, cb)
            # the frame with its labels and the colour bar with its own: as much white on the left as on the right
            drawn = __import__('matplotlib.transforms', fromlist=['Bbox']).Bbox.union([ax.get_tightbbox(renderer), bar.get_tightbbox(renderer)])
            assert abs(drawn.x0 - (W - drawn.x1)) < 0.02 * W and abs(drawn.y0 - (H - drawn.y1)) < 0.02 * H, (case, drawn, W, H)
            assert np.allclose(_readOnAxes(ax), values), (case, _readOnAxes(ax))
    finally:
        two.autoRange.setChecked(True)


def _shortened(df, steps, name):
    """A copy of a scan with only some of its steps, as an aborted scan is read; the loaded file is not changed."""
    import copy
    short = copy.copy(df)
    short.sample = copy.copy(df.sample)
    short.countShape = (np.arange(len(df))[steps].size,) + tuple(df.countShape[1:])
    short._counts, short.monitor, short.mask, short.fileName = df.counts[steps], df.monitor[steps], df.mask[steps], name
    short.A3 = np.asarray(df.A3)[steps]
    return short


def test_with_the_same_a3_range_for_all_a_shorter_scan_gives_the_same_panel_and_without_it_not():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    from DMCpyZEBRA import DataSet
    two, one = win.cut2DTab, win.cut1DTab
    said = []
    for tab in (two, one):
        tab.statusMessage.connect(said.append)
    try:
        quiet(win.sampleTab.applyUB)
        full = win.ds[0]
        shape, a3 = full.countShape, np.array(full.A3)
        short = _shortened(full, slice(0, 200), 'short.hdf')       # 200 of the 301 steps: A3 50 .. 109.7
        win.series = {'parameter': 'file number', 'groups': [],
                      'sets': [('full', 1.0, DataSet.DataSet([full])), ('short', 2.0, DataSet.DataSet([short]))]}
        for tab in (two, one):
            tab.seriesBox.setChecked(True)
            for same in (True, False):
                tab.sameA3.setChecked(same)
                quiet(tab.cut)
                a, b = [two._intensity(out)[0] if tab is two else out[1] for _name, _value, out in tab.seriesResult]
                agree = a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
                assert agree == same and np.isfinite(b).any(), (tab, same)
                assert ('A3 %.2f..%.2f for all values' % (a3[0], a3[199]) in said[-1]) == same, said[-1]
        assert full.countShape == shape and np.array_equal(full.A3, a3) and len(full.counts) == len(a3) == 301
    finally:
        win.series = None
        for tab in (two, one):
            tab.seriesBox.setChecked(False)
            tab.sameA3.setChecked(True)


def test_scans_that_share_no_a3_range_are_refused_and_named():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    from DMCpyZEBRA import DataSet
    two, complaints = win.cut2DTab, _cache['complaints']
    try:
        quiet(win.sampleTab.applyUB)
        first, last = _shortened(win.ds[0], slice(0, 100), 'first.hdf'), _shortened(win.ds[0], slice(201, 301), 'last.hdf')
        win.series = {'parameter': 'file number', 'groups': [],
                      'sets': [('first', 1.0, DataSet.DataSet([first])), ('last', 2.0, DataSet.DataSet([last]))]}
        two.seriesBox.setChecked(True)
        before, n = getattr(two, 'seriesResult', None), len(complaints)
        quiet(two.cut)
        assert len(complaints) == n + 1 and 'first.hdf' in complaints[-1] and 'last.hdf' in complaints[-1], complaints[n:]
        assert getattr(two, 'seriesResult', None) is before
    finally:
        win.series = None
        two.seriesBox.setChecked(False)


def test_the_automatic_top_of_the_single_step_comes_from_the_counts_of_the_whole_scan():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    import types
    from matplotlib.figure import Figure
    tab = win.interactiveTab
    kept, rng = tab.viewer, np.random.default_rng(1)
    try:
        # As on a ZEBRA scan: counts of 1 and 2 (one in ten a 2) in 3 % of the pixels, so that 99 % of the non-zero counts
        # are 1 or 2, and a reflection of 3 to 9 counts in 5 frames; then single counts in 20 % and a reflection in 1 frame
        for noise, twos, frames in ((0.03, 0.1, slice(30, 35)), (0.2, 0.0, slice(30, 31))):
            data = (rng.random((60, 64, 128)) < noise) * rng.choice([1.0, 2.0], (60, 64, 128), p=[1 - twos, twos])
            data[frames, 5:9, 10:14] = rng.integers(3, 10, data[frames, 5:9, 10:14].shape)
            data[10, 0, 0] = 500.0                                  # one hot pixel
            ax = Figure().add_subplot()
            ax._pcolormesh = ax.pcolormesh(data[0].T)               # the frame shown has no reflection
            tab.viewer = types.SimpleNamespace(data=data, ax_singleStep=ax)
            assert tab.scaleCombo.currentText() == '1 - 99 %'
            low, top = tab._limitsFor(ax)
            assert low == 0 and 4 < top < 20, (noise, low, top)
    finally:
        tab.viewer = kept


def test_the_3d_viewer_predicts_only_the_reflections_the_scans_reach():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    from DMCpyZEBRA import Integration
    viewer = win.viewerTab
    boxes = (viewer.ubPeakBox, viewer.satelliteBox, viewer.foundBox, viewer.predictedBox)
    kept = [box.isChecked() for box in boxes]
    try:
        quiet(win.sampleTab.applyUB)
        for box in boxes:
            box.setChecked(box is viewer.predictedBox)
        shown = {tuple(int(v) for v in text.split()) for _pos, text, kind in viewer.overlayPeaks() if kind == 'predicted'}
        ub = np.asarray(win.ds[0].sample.UB, dtype=float)
        measured = {tuple(int(round(v)) for v in hkl) for hkl in Integration.visibleReflections(win.ds, ub)}
        assert shown and measured <= shown, (len(shown), len(measured), measured - shown)
        for hkl in shown:       # in the A3 range of a scan, within two steps
            seen = [(Integration.predictReflection(df, ub, hkl)['a3'], np.asarray(df.A3, dtype=float)) for df in win.ds]
            assert any(a3 is not None and A3.min() - 2 * np.ptp(A3) / (len(A3) - 1) <= a3 <= A3.max() + 2 * np.ptp(A3) / (len(A3) - 1)
                       for a3, A3 in seen), (hkl, [s[0] for s in seen])
    finally:
        for box, on in zip(boxes, kept):
            box.setChecked(on)


def test_apply_ub_refuses_parallel_or_opposite_reflections_at_once():
    win = window()
    if win is None:
        return skip('no Qt or no tutorial scans')
    gui, complaints, sample = _cache['gui'], _cache['complaints'], win.sampleTab
    texts, kept, asked = (sample.hkl1Edit.text(), sample.hkl2Edit.text()), gui.confirmBox, []
    gui.confirmBox = lambda *args: asked.append(args) or True
    try:
        quiet(sample.applyUB)
        source = sample.ubSource
        for second, word in (('-1 -2 0', 'opposite'), ('2 4 0', 'parallel')):     # an opposite pair, and a multiple
            sample.hkl1Edit.setText('1 2 0')
            sample.hkl2Edit.setText(second)
            n = len(complaints)
            quiet(sample.applyUB)
            assert len(complaints) == n + 1 and word in complaints[-1] and not asked, (complaints[n:], asked)
            assert sample.ubSource == source
    finally:
        gui.confirmBox = kept
        sample.hkl1Edit.setText(texts[0])
        sample.hkl2Edit.setText(texts[1])


def test_a_file_is_subtracted_only_from_the_reference_file_of_the_same_a3_steps():
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return skip('no Qt')
    a3 = [np.linspace(50, 95, 300), np.linspace(50, 82, 213), np.linspace(50, 95, 300), np.linspace(5, 50, 300)]
    files = [type('File', (), {'A3': a})() for a in a3]
    pairs, left = dmc_gui.seriesPairs(files, [0, 1], [3, 2])
    assert pairs == [(0, 2)] and left == [(1, 'no file of the reference with the same A3 steps')]


def test_the_series_minus_the_reference_is_directSubtractDS_of_the_pair_and_the_loaded_files_keep_their_counts(tmp_path):
    try:
        from DMCpyZEBRA.gui import dmc_gui
    except (ImportError, SystemExit):
        return skip('no Qt')
    import copy
    import json
    import DMCpyZEBRA
    from DMCpyZEBRA import DataFile, DataSet
    import Reductions as R
    saved = (dmc_gui.errorBox, dmc_gui.QtWidgets.QFileDialog.getSaveFileName, DMCpyZEBRA.calibrationDict.get(2019))
    complaints = []
    dmc_gui.errorBox = lambda parent, title, text: complaints.append(text)
    DMCpyZEBRA.calibrationDict[2019] = {'limits': np.array([0]), 'names': ['made'], 'made': R.TABLE.copy()}
    _cache['app'] = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    try:
        files = []
        for k, (temperature, monitor) in enumerate(((2.0, R.UNEQUAL), (10.0, R.EQUAL))):
            path = os.path.join(str(tmp_path), 'dmc2019n%06d.hdf' % k)
            R.write(path, np.random.default_rng(k).poisson(4.0, (R.STEPS, 128, 1152)).astype(np.int32), monitor)
            files.append(quiet(DataFile.loadDataFile, path, unitCell=R.CELL))
            files[-1].temperature = np.array([temperature])
        win = dmc_gui.MainWindow()
        win._dataLoaded(DataSet.DataSet(files))
        win.filesTab.seriesDialog().useButton.click()
        win.filesTab.subtractDialog().subtractButton.click()             # the series minus the reference, the highest value
        assert [name for name, _v, _ds in win.series['sets']] == ['2.00 K - 10.00 K'] and not complaints
        one = win.cut1DTab
        one.rluBox.setChecked(False)
        one.p1Edit.setText(' '.join('%g' % v for v in R.LINE['P1']))
        one.p2Edit.setText(' '.join('%g' % v for v in R.LINE['P2']))
        one.width.setValue(R.LINE['width'])
        one.widthZ.setValue(R.LINE['widthZ'])
        one.stepSize.setValue(R.LINE['stepSize'])
        one.seriesBox.setChecked(True)
        quiet(one.cut)
        pair = DataSet.DataSet([copy.copy(files[0])])
        quiet(pair.directSubtractDS, DataSet.DataSet([files[1]]))
        alone = quiet(pair.cut1D, R.LINE['P1'], R.LINE['P2'], rlu=False, stepSize=R.LINE['stepSize'], width=R.LINE['width'],
                      widthZ=R.LINE['widthZ'], optimize=False)
        (_name, _value, (pos, I, err)), = one.seriesResult
        scale = float(one.settings.get('intensityPerMonitor', 1.0))       # the GUI's counts per monitor of ...
        assert np.array_equal(alone[1] * scale, I, equal_nan=True) and np.array_equal(alone[2] * scale, err, equal_nan=True)
        assert np.isfinite(I).sum() > 5 and not files[0].hasBackground and not files[1].hasBackground
        # the viewer lists the files along the series, each with its value
        assert [win.interactiveTab.fileCombo.itemText(k).split()[:2] for k in range(2)] == [['2.00', 'K'], ['10.00', 'K']]
        # export: a file per value with its value and files, and one table with a column per value
        target = os.path.join(str(tmp_path), 'cut.dat')
        dmc_gui.QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *args, **kwargs: (target, ''))
        one.export()
        table = np.loadtxt(target)
        assert table.shape == (I.size, 3) and np.array_equal(table[:, 1], I, equal_nan=True)
        head = open(os.path.join(str(tmp_path), 'cut_00.dat')).read()
        assert '# value: 2.0\n' in head and '# files: ["dmc2019n000000.hdf"]\n' in head
        two = win.cut2DTab
        two.rluBox.setChecked(False)
        two.width.setValue(0.5)
        two.dQx.setValue(0.05)
        two.dQy.setValue(0.05)
        two.seriesBox.setChecked(True)
        quiet(two.cut)
        target = os.path.join(str(tmp_path), 'plane.npz')
        two.export()
        archive = np.load(os.path.join(str(tmp_path), 'plane_00.npz'))
        assert json.loads(str(archive['provenance']))['files'] == ['dmc2019n000000.hdf'] and not complaints
    finally:
        dmc_gui.errorBox, dmc_gui.QtWidgets.QFileDialog.getSaveFileName = saved[:2]
        if saved[2] is None:
            DMCpyZEBRA.calibrationDict.pop(2019, None)
        else:
            DMCpyZEBRA.calibrationDict[2019] = saved[2]
