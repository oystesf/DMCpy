# SPDX-License-Identifier: MPL-2.0
"""The window of zebragui and every tab of it, built and driven end to end
without a display.

Message boxes are answered by stubs, so a failure shows up as a recorded
complaint instead of a modal dialog that blocks forever. Needs PyQt5 or
PySide2; what works on data needs the tutorial scans dmc2022n012105 and 12106
(looked for as in test/GuiTabs.py). Skipped without either.
"""
import functools
import os
import tempfile
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
# the tests never read or write the settings of whoever runs them
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
# nor is the catalogue cache written into their configuration folder
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

CELL = [7.218, 7.218, 18.183, 90.0, 90.0, 120.0]
COMPLAINTS = []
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


def gui():
    """The module dmc_gui, or None when there is no Qt binding."""
    if 'gui' not in _cache:
        try:
            from DMCpyZEBRA.gui import dmc_gui
        except (ImportError, SystemExit):
            dmc_gui = None
        _cache['gui'] = dmc_gui
    return _cache['gui']


def application():
    QtWidgets = gui().QtWidgets
    if 'app' not in _cache:
        _cache['app'] = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _cache['app']


# The modal helpers: record instead of blocking.
def fakeError(parent, title, text):
    COMPLAINTS.append(text)


def fakeConfirm(parent, title, text):
    COMPLAINTS.append(text)
    return True


def fakeReport(parent, what):
    import traceback
    COMPLAINTS.append('%s: %s' % (what, traceback.format_exc().strip().splitlines()[-1]))


def guiTest(test):
    """Run a test with the modal helpers of dmc_gui answered by the stubs
    above, and put the real ones, and the file dialog, back afterwards.
    Skipped without a Qt binding."""
    @functools.wraps(test)
    def wrapper():
        dmc_gui = gui()
        if dmc_gui is None:
            return skip('no Qt binding')
        dialog = dmc_gui.QtWidgets.QFileDialog
        saved = (dmc_gui.errorBox, dmc_gui.confirmBox, dmc_gui.reportException, dialog.getSaveFileName)
        dmc_gui.errorBox, dmc_gui.confirmBox, dmc_gui.reportException = fakeError, fakeConfirm, fakeReport
        del COMPLAINTS[:]
        try:
            return test()
        finally:
            dmc_gui.errorBox, dmc_gui.confirmBox, dmc_gui.reportException, dialog.getSaveFileName = saved
    return wrapper


def quiet(function, *args, **kwargs):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def pump(ms=50):
    QtCore, app = gui().QtCore, application()
    end = QtCore.QTime.currentTime().addMSecs(ms)
    while QtCore.QTime.currentTime() < end:
        app.processEvents()


def waitFor(predicate, timeoutMs=600000):
    """Spin the event loop until predicate() or the timeout."""
    QtCore, app = gui().QtCore, application()
    waited = 0
    while not predicate() and waited < timeoutMs:
        app.processEvents()
        QtCore.QThread.msleep(20)
        waited += 20
    return predicate()


def remember(*widgets):
    """What the widgets show now, for putBack."""
    QtWidgets = gui().QtWidgets
    saved = []
    for widget in widgets:
        if isinstance(widget, QtWidgets.QComboBox):
            saved.append((widget.setCurrentIndex, widget.currentIndex()))
        elif isinstance(widget, QtWidgets.QAbstractButton):
            saved.append((widget.setChecked, widget.isChecked()))
        elif isinstance(widget, QtWidgets.QLineEdit):
            saved.append((widget.setText, widget.text()))
        else:
            saved.append((widget.setValue, widget.value()))
    return saved


def putBack(saved):
    for setter, value in saved:
        setter(value)
    pump(20)


def emptyWindow():
    """A main window with nothing loaded, built once."""
    application()
    if 'empty' not in _cache:
        _cache['empty'] = gui().MainWindow()
    return _cache['empty']


def scanAndLoad(win):
    """Scan the data folder in the Files tab, filter, and load the two
    CsCuCl3 scans, which are the ones the planner is validated on."""
    dmc_gui, dataFolder = gui(), folder()
    cachePath = dmc_gui.dmccore.cachePath(dataFolder)
    hadCache = os.path.exists(cachePath)

    win.filesTab.folderEdit.setText(dataFolder)
    win.filesTab.scan()
    ok = waitFor(lambda: win.filesTab.thread is None, 300000)
    assert ok, 'scan finished'
    assert len(win.filesTab.entries) > 0, '%d entries' % len(win.filesTab.entries)
    assert win.filesTab.table.rowCount() > 0, 'table has rows'

    total = win.filesTab.table.rowCount()
    win.filesTab.stepMin.setValue(0.01)
    pump()
    scans = win.filesTab.table.rowCount()
    assert 0 < scans <= total, '%d -> %d' % (total, scans)
    assert all(e['nA3'] > 1 for e in win.filesTab.selected()), 'only A3 scans survive'

    win.filesTab.stepMin.setValue(0.0)
    win.filesTab.searchEdit.setText('')
    win.filesTab.firstSpin.setValue(12105)
    win.filesTab.lastSpin.setValue(12106)
    pump()
    rows = win.filesTab.selected()
    assert len(rows) == 2, '%d' % len(rows)
    assert dmc_gui.dmccore.numorString([r['numor'] for r in rows]) == '12105-12106', 'numor string round trips'

    win.sampleTab.setUnitCell(CELL)
    win.filesTab.table.selectAll()
    pump()
    quiet(win.filesTab.loadSelected)
    ok = waitFor(lambda: win.filesTab.loadThread is None, 600000)
    assert ok, 'load finished'
    assert win.ds is not None, 'DataSet is on the window'
    assert len(win.ds) == 2, '%d' % len(win.ds)
    assert len(win.sampleTab.report.toPlainText()) > 0, 'sample report is filled'

    if not hadCache and os.path.exists(cachePath):
        os.remove(cachePath)
    return win


def newLoaded():
    """A new main window with the two scans loaded through the Files tab, the
    seed UB applied and the planner computed."""
    application()
    win = scanAndLoad(gui().MainWindow())
    sample = win.sampleTab
    sample.q1Edit.setText('-1.4275 1.0299 -0.0055')
    sample.q2Edit.setText('-1.2240 -1.6901 -0.0175')
    sample.hkl1Edit.setText('1 1 0')
    sample.hkl2Edit.setText('0 0 6')
    quiet(sample.applyUB)
    win.plannerTab.compute()
    return win


def loaded():
    """The window of newLoaded, built once and shared: every test that takes
    it ends with settle. None without the data."""
    if 'loaded' not in _cache:
        if folder() is None:
            _cache['loaded'] = None
        else:
            win = newLoaded()
            _cache['baseline'] = win.configDict()
            _cache['loaded'] = win
    return _cache['loaded']


def settle(win):
    """Put the shared window back as loaded() made it."""
    win.viewerTab.discard()
    win.interactiveTab.discard()
    win.applyConfig(_cache['baseline'])
    win.regionsChanged()
    for tab in (win.cut1DTab, win.cut2DTab):
        tab.result = None
        tab.canvas.clear()
        tab.canvas.draw()
    quiet(win.sampleTab.applyUB)
    win.plannerTab.compute()
    pump(20)


def dispose(win):
    win.filesTab.shutdown()
    win.interactiveTab.discard()
    win.close()


@guiTest
def test_vectors_are_parsed():
    dmc_gui = gui()
    assert dmc_gui.parseVector('1 1 0') == [1.0, 1.0, 0.0], 'parse spaces'
    assert dmc_gui.parseVector('1,1,0') == [1.0, 1.0, 0.0], 'parse commas'
    assert dmc_gui.parseVector('1 -1 0') == [1.0, -1.0, 0.0], 'parse negatives'
    assert dmc_gui.parseVector('1.333 1.333 -0.5') == [1.333, 1.333, -0.5], 'parse decimals'
    for bad in ['110', '1 1', '1 1 0 0', '', 'a b c']:
        try:
            dmc_gui.parseVector(bad)
            rejected = False
        except ValueError:
            rejected = True
        assert rejected, 'reject %r: was accepted' % bad


def tabNames(tabs):
    return [tabs.tabText(i) for i in range(tabs.count())]


def onTop(win, widget):
    """Whether every tab bar between the window and `widget` has the tab that holds it chosen."""
    QtWidgets = gui().QtWidgets
    child, parent = widget, widget.parentWidget()
    while parent is not None and child is not win.tabs:
        if isinstance(parent, QtWidgets.QStackedWidget) and isinstance(parent.parentWidget(), QtWidgets.QTabWidget):
            if parent.parentWidget().currentWidget() is not child:
                return False
        child, parent = parent, parent.parentWidget()
    return child is win.tabs


@guiTest
def test_window_builds_with_four_tabs_and_the_tabs_of_each_detector_below():
    win = emptyWindow()
    assert win is not None, 'window built'
    assert tabNames(win.tabs) == ['Files', 'Sample', '2D detector', 'Point detector'], tabNames(win.tabs)
    assert win.tabs.widget(0) is win.filesTab and win.tabs.widget(1) is win.sampleTab
    assert win.tabs.widget(2) is win.detector2DTabs and win.tabs.widget(3) is win.pointTab
    # the Measurement tab is built but not shown: it is not ready (SHOW_MEASUREMENT)
    assert tabNames(win.detector2DTabs) == ['3D viewer', 'UB', 'Integrate', 'Planner', 'Detector', 'Interactive',
                                            '2D cut', '1D cut'], tabNames(win.detector2DTabs)
    assert [win.detector2DTabs.widget(i) for i in range(8)] == [
        win.viewerTab, win.ubTab, win.integrateTab, win.plannerTab, win.detectorTab, win.interactiveTab,
        win.cut2DTab, win.cut1DTab]
    assert tabNames(win.pointTab.pages)[0] == 'Integrate'
    assert win.plannerTab.addRegionButton.isHidden() and win.plannerTab.dragButton.isHidden(), \
        'the planner does not offer to send regions to a tab that is hidden'
    shown, inner = win.tabs.currentIndex(), win.detector2DTabs.currentIndex()
    try:
        for i in range(win.tabs.count()):
            win.tabs.setCurrentIndex(i)
            pump(20)
            # the status of the area detector is not said on the tab of the single detector
            assert win.statusLabel.isHidden() == (win.tabs.widget(i) is win.pointTab), tabNames(win.tabs)[i]
        for i in range(win.detector2DTabs.count()):
            win.detector2DTabs.setCurrentIndex(i)
            pump(20)
    finally:
        win.tabs.setCurrentIndex(shown)
        win.detector2DTabs.setCurrentIndex(inner)


@guiTest
def test_show_tab_brings_a_tab_forward_through_both_levels():
    win = emptyWindow()
    shown, inner = win.tabs.currentIndex(), win.detector2DTabs.currentIndex()
    try:
        win.tabs.setCurrentWidget(win.pointTab)
        for widget in (win.cut2DTab, win.viewerTab, win.sampleTab, win.pointTab, win.ubTab, win.filesTab):
            win.showTab(widget)
            assert onTop(win, widget), widget
    finally:
        win.tabs.setCurrentIndex(shown)
        win.detector2DTabs.setCurrentIndex(inner)


@guiTest
def test_show_in_viewer_brings_the_3d_viewer_forward_from_the_point_detector():
    QtWidgets, QtCore = gui().QtWidgets, gui().QtCore
    win = emptyWindow()
    viewer, shown = win.viewerTab, win.tabs.currentIndex()
    saved = viewer.viewer
    seen = []
    viewer.viewer = object()
    viewer.peaksChanged = lambda *args: None
    viewer.showPeak = seen.append
    rows, tableRows = list(win.integrateTab.rows), win.integrateTab.table.rowCount()
    try:
        win.integrateTab.rows = [{'hkl': (1, 0, 0), 'q': np.array([1.0, 0.0, 0.0])}]
        win.integrateTab.table.setRowCount(1)
        item = QtWidgets.QTableWidgetItem('1 0 0')
        item.setData(QtCore.Qt.UserRole, 0)
        win.integrateTab.table.setItem(0, 0, item)
        win.tabs.setCurrentWidget(win.pointTab)
        win.integrateTab.showInViewer(0, 0)
        assert seen and seen[0]['hkl'] == (1, 0, 0)
        assert onTop(win, viewer) and COMPLAINTS == [], COMPLAINTS
    finally:
        del viewer.peaksChanged, viewer.showPeak
        viewer.viewer = saved
        win.integrateTab.rows = rows
        win.integrateTab.table.setRowCount(tableRows)
        win.tabs.setCurrentIndex(shown)


@guiTest
def test_no_two_widgets_share_a_grid_cell():
    """No two widgets may share a QGridLayout cell.

    Qt draws both, one on top of the other, and the result is unreadable
    without raising anything -- which is exactly how "mark what is loaded"
    ended up printed over "send to measurement".
    """
    QtWidgets = gui().QtWidgets
    win = emptyWindow()
    bad = []

    def walk(widget, path):
        layouts = [widget.layout()] if widget.layout() else []
        while layouts:
            lay = layouts.pop()
            if lay is None:
                continue
            if isinstance(lay, QtWidgets.QGridLayout):
                seen = {}
                for i in range(lay.count()):
                    item = lay.itemAt(i)
                    r, c, rs, cs = lay.getItemPosition(i)
                    w = item.widget()
                    name = (w.text() if hasattr(w, 'text')
                            else type(w).__name__ if w is not None else 'layout')
                    for rr in range(r, r + rs):
                        for cc in range(c, c + cs):
                            if (rr, cc) in seen:
                                bad.append('%s (%d,%d): %r over %r'
                                           % (path, rr, cc, name, seen[(rr, cc)]))
                            else:
                                seen[(rr, cc)] = name
            for i in range(lay.count()):
                item = lay.itemAt(i)
                if item.widget() is not None:
                    walk(item.widget(), path)
                elif item.layout() is not None:
                    layouts.append(item.layout())

    for name in ('filesTab', 'sampleTab', 'ubTab', 'integrateTab', 'plannerTab', 'detectorTab',
                 'interactiveTab', 'viewerTab', 'cut2DTab', 'cut1DTab',
                 'measurementTab'):
        walk(getattr(win, name), name)
    assert not bad, '; '.join(bad[:3])


@guiTest
def test_control_panels_can_be_resized():
    """The control panels must be draggable, in both directions."""
    QtCore, QtWidgets = gui().QtCore, gui().QtWidgets
    win = emptyWindow()
    stuck = []
    for name in ('filesTab', 'plannerTab', 'detectorTab', 'interactiveTab',
                 'viewerTab', 'cut2DTab', 'cut1DTab', 'measurementTab'):
        tab = getattr(win, name)
        for split in tab.findChildren(QtWidgets.QSplitter):
            for i in range(split.count()):
                w = split.widget(i)
                if w.maximumWidth() < 16777215 and split.orientation() == QtCore.Qt.Horizontal:
                    stuck.append('%s: %s capped at %d'
                                 % (name, type(w).__name__, w.maximumWidth()))
    assert not stuck, '; '.join(stuck[:3])
    # and the panes that should be draggable exist
    assert any(s.orientation() == QtCore.Qt.Vertical
               for s in win.plannerTab.findChildren(QtWidgets.QSplitter)), 'the planner report is on its own handle'
    assert any(win.measurementTab.table in [s.widget(i) for i in range(s.count())]
               for s in win.measurementTab.findChildren(QtWidgets.QSplitter)), 'the measurement table is on a handle'


@guiTest
def test_acting_without_data_complains_instead_of_crashing():
    win = emptyWindow()
    del COMPLAINTS[:]
    win.sampleTab.applyUB()
    assert len(COMPLAINTS) == 1, str(COMPLAINTS)
    del COMPLAINTS[:]
    win.plannerTab.compute()
    assert len(COMPLAINTS) == 1, str(COMPLAINTS)
    del COMPLAINTS[:]
    win.viewerTab.rebuild()
    assert len(COMPLAINTS) == 1, str(COMPLAINTS)
    del COMPLAINTS[:]
    win.cut2DTab.cut()
    assert len(COMPLAINTS) == 1, str(COMPLAINTS)
    del COMPLAINTS[:]
    win.cut1DTab.cut()
    assert len(COMPLAINTS) == 1, str(COMPLAINTS)
    del COMPLAINTS[:]
    win.cut2DTab.export()
    win.cut1DTab.export()
    assert len(COMPLAINTS) == 2, str(COMPLAINTS)


@guiTest
def test_bad_input_is_reported_not_raised():
    win = emptyWindow()
    saved = remember(win.sampleTab.q1Edit, win.cut1DTab.p1Edit, win.cut1DTab.p2Edit)
    try:
        del COMPLAINTS[:]
        win.sampleTab.q1Edit.setText('110')
        win.sampleTab.applyUB()
        assert len(COMPLAINTS) >= 1, str(COMPLAINTS)
        win.sampleTab.q1Edit.setText('0 0 0')
        del COMPLAINTS[:]
        win.cut1DTab.p1Edit.setText('0 0 0')
        win.cut1DTab.p2Edit.setText('0 0 0')
        win.cut1DTab.cut()
        assert len(COMPLAINTS) >= 1, str(COMPLAINTS)
    finally:
        putBack(saved)


@guiTest
def test_files_tab_scans_filters_and_loads():
    if folder() is None:
        return skip('no tutorial scans')
    application()
    win = gui().MainWindow()
    try:
        scanAndLoad(win)
    finally:
        dispose(win)


@guiTest
def test_ub_from_two_reflections_and_the_planner():
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    try:
        del COMPLAINTS[:]
        win.sampleTab.q1Edit.setText('-1.4275 1.0299 -0.0055')
        win.sampleTab.q2Edit.setText('-1.2240 -1.6901 -0.0175')
        win.sampleTab.hkl1Edit.setText('1 1 0')
        win.sampleTab.hkl2Edit.setText('0 0 6')
        quiet(win.sampleTab.applyUB)
        assert not COMPLAINTS, str(COMPLAINTS)
        assert 'UB' in win.sampleTab.report.toPlainText(), 'report mentions UB'

        # the viewer plots along the projection vectors; without setting them the
        # HKL view is never the plane you aligned to
        pv = np.asarray(win.ds[0].sample.projectionVectors, dtype=float)
        assert pv.shape == (3, 3), str(pv.shape)
        assert np.allclose(pv[:, 0], [1, 1, 0]), str(pv[:, 0])
        # along the second reflection, as its shortest index: (0 0 6) -> (0 0 1)
        assert np.allclose(pv[:, 1], [0, 0, 1]), str(pv[:, 1])
        assert 'projection vectors' in win.sampleTab.report.toPlainText(), 'the report shows them'
        # and they can be overridden
        win.sampleTab.p1Edit.setText('1 0 0')
        win.sampleTab.p2Edit.setText('0 0 1')
        quiet(win.sampleTab.applyUB)
        pv = np.asarray(win.ds[0].sample.projectionVectors, dtype=float)
        assert np.allclose(pv[:, 0], [1, 0, 0]) and np.allclose(pv[:, 1], [0, 0, 1]), str(pv[:, :2])
        win.sampleTab.p1Edit.setText('')
        win.sampleTab.p2Edit.setText('')
        quiet(win.sampleTab.applyUB)
        assert np.allclose(np.asarray(win.ds[0].sample.projectionVectors, dtype=float)[:, 0], [1, 1, 0]), \
            'clearing it falls back to the reflections'

        del COMPLAINTS[:]
        win.plannerTab.compute()
        assert not COMPLAINTS, str(COMPLAINTS)
        refl = win.plannerTab.reflections
        assert len(refl) > 0, '%d' % len(refl)
        text = win.plannerTab.report.toPlainText()
        assert 'reachable' in text, 'planner report is filled'
        assert len(win.plannerTab.canvas.figure.axes) == 1, 'planner plotted'

        # the reflections that fixed the UB must be reachable and measured
        byHKL = dict(((r['H'], r['K'], r['L']), r) for r in refl)
        segments = win.plannerTab.measuredSegments()
        for hkl in [(1, 1, 0), (0, 0, 6)]:
            r = byHKL.get(hkl)
            assert r is not None, '%s reachable' % (hkl,)
            assert any(lo <= r['A3'] <= hi for lo, hi in segments), \
                '%s: A3=%.2f segments=%s' % (hkl, r['A3'], segments)
    finally:
        settle(win)


@guiTest
def test_planner_measures_what_an_a3_range_covers():
    dmc_gui = gui()
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.plannerTab
    saved = remember(tab.a3Start, tab.a3Stop, tab.planeTol)
    try:
        tab.planeTol.setValue(0.05)
        branch = tab.branch
        refl = tab.reflections

        def measuredNow():
            segs = tab.requestedSegments()
            return [r for r in refl if any(lo <= r['A3'] <= hi for lo, hi in segs)]

        # the full turn measures everything reachable
        tab.a3Start.setValue(branch)
        tab.a3Stop.setValue(branch + 359.9)
        assert len(measuredNow()) == len(refl), '%d of %d' % (len(measuredNow()), len(refl))

        # a zero-width range measures nothing
        tab.a3Start.setValue(100.0)
        tab.a3Stop.setValue(100.0)
        assert measuredNow() == [], '%d' % len(measuredNow())

        # a narrow range is a strict subset of a wide one containing it
        tab.a3Start.setValue(60.0)
        tab.a3Stop.setValue(90.0)
        narrow = set((r['H'], r['K'], r['L']) for r in measuredNow())
        tab.a3Start.setValue(50.0)
        tab.a3Stop.setValue(140.0)
        wide = set((r['H'], r['K'], r['L']) for r in measuredNow())
        assert narrow <= wide, '%d not in %d' % (len(narrow - wide), len(wide))
        assert len(wide) > len(narrow), '%d vs %d' % (len(wide), len(narrow))

        # every reflection reported as measured really is inside the range
        segs = tab.requestedSegments()
        assert all(any(lo <= r['A3'] <= hi for lo, hi in segs) for r in measuredNow()), \
            'reported A3 values lie in the requested segments'

        # a backwards range wraps through 360 rather than being empty
        tab.a3Start.setValue(300.0)
        tab.a3Stop.setValue(60.0)
        segs = tab.requestedSegments()
        total = sum(hi - lo for lo, hi in segs)
        assert abs(total - 120.0) < 1e-6, 'segments %s total %.1f' % (segs, total)
        assert len(segs) == 2, str(segs)
        assert all(branch <= lo <= hi <= branch + 360 + 1e-9 for lo, hi in segs), str(segs)
        wrapped = measuredNow()
        assert len(wrapped) > 0, '%d' % len(wrapped)
        # the same range written forwards over the branch must agree
        # 300..60 on a branch starting at 50 means [300, 410) and [50, 60+360=420)
        # clipped to the branch, i.e. A3 >= 300 or A3 <= 60+360
        assert set(id(r) for r in wrapped) == set(id(r) for r in refl
                                                 if any(lo <= r['A3'] <= hi for lo, hi in segs)), \
            'the wrapped set is exactly the union of the two pieces'
        assert all(any(lo <= r['A3'] <= hi for lo, hi in segs) for r in wrapped), \
            'nothing outside the two pieces crept in'

        # the shaded band must contain exactly the points drawn as measured --
        # a stronger check than random sampling, because it hits the near-edge
        # reflections where the boundary actually matters
        from matplotlib.path import Path
        for lo, hi in [(60.0, 110.0), (50.0, 212.0), (0.0, 45.0)]:
            tab.a3Start.setValue(lo)
            tab.a3Stop.setValue(hi)
            pump(10)
            pool = dmc_gui.dmccore.inPlane(refl, tab.planeTol.value())
            segs = tab.requestedSegments()
            bad = []
            for a, b in segs:
                x, y = dmc_gui.dmccore.sweptRegion(tab.qMin, tab.qMax, tab.df.Ki, a, b)
                if not x.size:
                    continue
                path = Path(np.column_stack([x, y]))
                for r in pool:
                    inRange = a <= r['A3'] <= b
                    inPoly = bool(path.contains_point((r['Qx'], r['Qy'])))
                    if inRange != inPoly:
                        bad.append((r['H'], r['K'], r['L'], r['A3']))
            assert not bad, 'A3 %.0f..%.0f: %d disagree: %s' % (lo, hi, len(bad), bad[:3])

        # "from loaded files" fills the span of what is open
        tab.fromLoadedButton.click()
        pump(20)
        segments = tab.measuredSegments()
        assert abs(tab.a3Start.value() - min(s[0] for s in segments)) <= 0.05, \
            '%s vs %s' % (tab.a3Start.value(), segments)
        assert abs(tab.a3Stop.value() - max(s[1] for s in segments)) <= 0.05, \
            '%s vs %s' % (tab.a3Stop.value(), segments)
        assert len(measuredNow()) > 0, 'from-loaded measures what the files cover'

        # the report follows the range without recomputing the reflections
        before = tab.reflections
        tab.a3Start.setValue(60.0)
        tab.a3Stop.setValue(70.0)
        pump(20)
        text = tab.report.toPlainText()
        assert 'A3 60.0 .. 70.0 measures' in text, text.splitlines()[5] if len(text.splitlines()) > 5 else text[:80]
        assert 'in the order the scan meets them' in text, 'report lists the measured reflections'
        assert tab.reflections is before, 'changing the range did not recompute'
    finally:
        putBack(saved)
        settle(win)


@guiTest
def test_detector_tab_follows_file_step_and_scale():
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.detectorTab
    saved = remember(tab.fileCombo, tab.slider, tab.indexSpin, tab.logBox, tab.sumBox)
    try:
        assert tab.fileCombo.count() == 2, '%d' % tab.fileCombo.count()
        assert tab.df is not None, 'a file is selected'
        n = int(np.size(tab.df.A3))
        assert tab.slider.maximum() == n - 1, '%d vs %d' % (tab.slider.maximum(), n - 1)
        assert len(tab.canvas.figure.axes) >= 1, 'detector image drawn'
        tab.slider.setValue(n // 2)
        pump(20)
        assert tab.indexSpin.value() == n // 2, 'slider moves the spin box too'
        assert 'A3 =' in tab.a3Label.text(), tab.a3Label.text()
        tab.indexSpin.setValue(3)
        pump(20)
        assert tab.slider.value() == 3, 'spin box moves the slider too'
        tab.logBox.setChecked(True)
        pump(20)
        assert len(tab.canvas.figure.axes) >= 1, 'log colour replots'
        tab.logBox.setChecked(False)
        tab.sumBox.setChecked(True)
        pump(20)
        assert 'summed' in tab.a3Label.text(), tab.a3Label.text()
        tab.sumBox.setChecked(False)
        tab.fileCombo.setCurrentIndex(1)
        pump(20)
        assert tab.df is win.ds[1], 'switching file reloads'
        assert 'wavelength' in tab.info.toPlainText(), 'info panel filled'
    finally:
        putBack(saved)
        settle(win)


@guiTest
def test_planner_map_of_reciprocal_space():
    dmc_gui = gui()
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.plannerTab
    saved = remember(tab.planeTol, tab.labelBox, tab.viewCombo)
    try:
        assert tab.viewCombo.currentText().startswith('reciprocal'), tab.viewCombo.currentText()
        refl = tab.reflections
        assert all(k in refl[0] for k in ['Qx', 'Qy', 'Qz']), str(sorted(refl[0]))
        # after alignToRefs the scattering plane is Qz = 0
        inPlane = dmc_gui.dmccore.inPlane(refl, 0.05)
        assert len(inPlane) > 0, '%d of %d' % (len(inPlane), len(refl))
        assert all(abs(r['Qz']) <= 0.05 for r in inPlane), 'in-plane selection really is in plane'
        byHKL = dict(((r['H'], r['K'], r['L']), r) for r in refl)
        r = byHKL.get((1, 1, 0))
        assert r is not None and abs(r['Qz']) < 0.05, 'Qz = %s' % (None if r is None else r['Qz'])
        r = byHKL.get((1, 0, 0))
        # it is 0.4 1/AA out of the plane and the detector reaches 0.17: not listed
        assert r is None, 'Qz = %s' % (None if r is None else r['Qz'])
        # |Q| must be preserved by the map coordinates
        bad = [r for r in refl
               if abs((r['Qx'] ** 2 + r['Qy'] ** 2 + r['Qz'] ** 2) ** 0.5 - r['q']) > 1e-9]
        assert not bad, '%d mismatched' % len(bad)
        tab.planeTol.setValue(0.05)
        tab._replot()
        ax = tab.canvas.figure.axes[0]
        assert len(ax.lines) > 0, 'map drew the reflections'
        assert 'Q_x' in ax.get_xlabel(), ax.get_xlabel()
        texts = [t.get_text() for t in ax.texts]
        assert any(t.strip() for t in texts), '%d labels' % len(texts)
        tab.labelBox.setChecked(False)
        tab._replot()
        assert len(tab.canvas.figure.axes[0].texts) == 0, 'labels can be turned off'
        tab.labelBox.setChecked(True)
        tab.viewCombo.setCurrentText('A3 coverage')
        pump(20)
        assert 'A3' in tab.canvas.figure.axes[0].get_xlabel(), tab.canvas.figure.axes[0].get_xlabel()
        tab.viewCombo.setCurrentText('reciprocal space map')
        pump(20)
    finally:
        putBack(saved)
        settle(win)


@guiTest
def test_cuts_1d_and_2d_plot_scale_and_export():
    QtWidgets = gui().QtWidgets
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    one, two = win.cut1DTab, win.cut2DTab
    saved = remember(one.p1Edit, one.p2Edit, one.stepSize, one.width, one.widthZ, one.rluBox, one.xAxis,
                     one.yScale, one.errorBars, one.xLimEdit,
                     two.p1Edit, two.p2Edit, two.p3Edit, two.width, two.dQx, two.dQy, two.rluBox,
                     two.autoScale, two.cmin, two.cmax, two.logBox)
    tmpdir = tempfile.mkdtemp(prefix='dmcgui_test_')
    try:
        del COMPLAINTS[:]
        one.p1Edit.setText('1 1 -0.3')
        one.p2Edit.setText('1 1 0.3')
        one.stepSize.setValue(0.02)
        one.width.setValue(0.1)
        one.widthZ.setValue(0.1)
        one.rluBox.setChecked(True)
        quiet(one.cut)
        assert not COMPLAINTS, str(COMPLAINTS)
        assert one.result is not None, '1D result stored'
        pos, I, err = one.result
        good = np.isfinite(I)
        assert good.sum() > 0, '1D cut has finite intensity'
        L = pos[2]
        peak = L[np.nanargmax(np.where(good, I, np.nan))]
        assert abs(peak) < 0.06, 'peak at %+.3f' % peak
        assert len(one.canvas.figure.axes) == 1, '1D plotted'
        for which in ['H', 'K', 'L', 'distance']:
            one.xAxis.setCurrentText(which)
            pump(10)
        for scale in ['log', 'sqrt', 'linear']:
            one.yScale.setCurrentText(scale)
            pump(10)
        # intensity that crosses zero must fall back to symlog, not drop points
        pos, I0, err0 = one.result
        shifted = I0 - np.nanmedian(I0[np.isfinite(I0)])
        one.result = (pos, shifted, err0)
        one.yScale.setCurrentText('log')
        pump(10)
        ax = one.canvas.figure.axes[0]
        assert ax.get_yscale() == 'symlog', ax.get_yscale()
        one.result = (pos, I0, err0)
        one.yScale.setCurrentText('linear')
        one.errorBars.setChecked(False)
        pump(10)
        one.errorBars.setChecked(True)
        one.xLimEdit.setText('-0.2 0.2')
        one._replot()
        lo, hi = one.canvas.figure.axes[0].get_xlim()
        assert abs(lo + 0.2) < 1e-9 and abs(hi - 0.2) < 1e-9, '(%s, %s)' % (lo, hi)
        one.xLimEdit.setText('')
        one._replot()

        del COMPLAINTS[:]
        two.p1Edit.setText('0 0 0')
        two.p2Edit.setText('1 0 0')
        two.p3Edit.setText('0 1 0')
        two.width.setValue(0.5)
        two.dQx.setValue(0.02)
        two.dQy.setValue(0.02)
        two.rluBox.setChecked(True)
        quiet(two.cut)
        assert not COMPLAINTS, str(COMPLAINTS)
        assert two.result is not None, '2D result stored'
        assert len(two.canvas.figure.axes) >= 1, '2D plotted'
        I, bins = two._intensity()
        assert np.isfinite(I).sum() > 0, '2D intensity is finite somewhere'
        # the colour limits must actually reach the artist -- the old GUI
        # silently discarded them
        two.autoScale.setChecked(False)
        two.cmin.setValue(0.0)
        two.cmax.setValue(0.5)
        pump(20)
        lo, hi = two.mesh.get_clim()
        assert abs(lo - 0.0) < 1e-9 and abs(hi - 0.5) < 1e-9, 'clim = (%s, %s)' % (lo, hi)
        two.logBox.setChecked(True)
        pump(20)
        assert len(two.canvas.figure.axes) >= 1, 'log colour scale replots'
        two.logBox.setChecked(False)
        two.autoScale.setChecked(True)
        pump(20)
        ax2 = two.canvas.figure.axes[0]
        assert ax2.get_aspect() in (1.0, 'equal'), str(ax2.get_aspect())
        # in reciprocal lattice units the cut is on DMCpy's lattice axes: the data in 1/AA,
        # the ticks and the grid those of the lattice
        assert hasattr(ax2, 'sample') and '[RLU]' in ax2.get_xlabel(), ax2.get_xlabel()

        # exports actually write something
        p1 = os.path.join(tmpdir, 'cut1d.npz')
        p2 = os.path.join(tmpdir, 'cut2d.npz')
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (p1, ''))
        one.export()
        assert os.path.exists(p1), '1D export wrote a file'
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (p2, ''))
        two.export()
        assert os.path.exists(p2), '2D export wrote a file'
        blob = np.load(p2)
        assert all(k in blob for k in ['intensity', 'Qx', 'Qy', 'normalised']), '2D export has the arrays'
    finally:
        putBack(saved)
        settle(win)


@guiTest
def test_settings_round_trip():
    win = emptyWindow()
    before = win.configDict()
    try:
        win.sampleTab.q1Edit.setText('1 2 3')
        win.filesTab.stepMin.setValue(0.25)
        blob = win.configDict()
        win.sampleTab.q1Edit.setText('0 0 0')
        win.filesTab.stepMin.setValue(0.0)
        win.applyConfig(blob)
        assert win.sampleTab.q1Edit.text() == '1 2 3', 'Q1 restored'
        assert abs(win.filesTab.stepMin.value() - 0.25) < 1e-9, 'filter restored'
        blob['version'] = 999
        win.sampleTab.q1Edit.setText('9 9 9')
        win.applyConfig(blob)
        assert win.sampleTab.q1Edit.text() == '9 9 9', 'a future version is ignored'
    finally:
        win.applyConfig(before)


@guiTest
def test_measurement_tab_plan_script_and_timeline():
    """Regions reach the plan, the plan renders, and the drag reads back A3."""
    dmc_gui = gui()
    QtWidgets = dmc_gui.QtWidgets
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.measurementTab
    planner = win.plannerTab
    saved = remember(planner.a3Start, planner.a3Stop)
    try:
        del win.regions[:]
        win.regionsChanged()
        assert tab.table.rowCount() == 0, 'starts with no regions'

        # send the typed range
        planner.a3Start.setValue(50.0)
        planner.a3Stop.setValue(140.0)
        planner.addRegion()
        pump(20)
        assert len(win.regions) == 1, '%d' % len(win.regions)
        assert tab.table.rowCount() == 1, 'the table shows it'
        r = win.regions[0]
        assert abs(r['a3Start'] - 50.0) < 1e-6 and abs(r['a3Stop'] - 140.0) < 1e-6, str(r)

        # a second region
        planner.a3Start.setValue(140.0)
        planner.a3Stop.setValue(212.0)
        planner.addRegion()
        pump(20)
        assert len(win.regions) == 2, 'more than one region can be marked'
        planner._replot()
        ax = planner.canvas.figure.axes[0]
        labels = [t.get_text() for t in ax.get_legend().get_texts()] \
            if ax.get_legend() else []
        assert any('planned' in l for l in labels) and any('measured' in l for l in labels), str(labels)

        # an empty range is refused
        del COMPLAINTS[:]
        planner.a3Stop.setValue(planner.a3Start.value())
        planner.addRegion()
        assert len(COMPLAINTS) == 1 and len(win.regions) == 2, '%s, %d regions' % (COMPLAINTS, len(win.regions))

        # editing a cell writes back
        pointsBefore = tab.table.item(0, 5).text()
        tab.table.item(0, 3).setText('0.5')
        pump(20)
        assert abs(win.regions[0]['a3Step'] - 0.5) < 1e-9, str(win.regions[0])
        assert tab.table.item(0, 5).text() != pointsBefore, '%s -> %s' % (pointsBefore, tab.table.item(0, 5).text())
        # the preset changes the counting time, not the number of points
        timeBefore = tab.table.item(0, 6).text()
        pointsBefore = tab.table.item(0, 5).text()
        tab.table.item(0, 4).setText('22000')
        pump(20)
        assert abs(win.regions[0]['preset'] - 22000.0) < 1e-9, 'editing the preset writes back'
        assert tab.table.item(0, 6).text() != timeBefore, '%s -> %s' % (timeBefore, tab.table.item(0, 6).text())
        assert tab.table.item(0, 5).text() == pointsBefore, 'the preset leaves the point count alone'
        del COMPLAINTS[:]
        tab.table.item(0, 1).setText('not a number')
        pump(20)
        assert len(COMPLAINTS) == 1, str(COMPLAINTS)
        tab.table.item(0, 1).setText('50')
        tab.table.item(0, 3).setText('0.3')
        tab.table.item(0, 4).setText('11000')
        pump(20)

        # reordering and removing
        win.regions[0]['label'] = 'first'
        win.regions[1]['label'] = 'second'
        win.regionsChanged()
        tab.table.selectRow(0)
        tab._move(1)
        pump(20)
        assert win.regions[0]['label'] == 'second', str([r['label'] for r in win.regions])
        tab.table.selectRow(0)
        tab._removeSelected()
        pump(20)
        assert len(win.regions) == 1, 'removing drops one region'
        assert win.regions[0]['label'] == 'first', win.regions[0]['label']

        # the script
        tab.tempEdit.setText('1.5, 5, 10')
        tab.settleSpin.setValue(300.0)
        tab.refresh()
        text = tab.script.toPlainText()
        assert all(('drive te %g' % t) in text for t in (1.5, 5.0, 10.0)), text[:300]
        assert 'wait 300' in text, 'the script sleeps to settle'
        assert 'scan a3 50' in text, text[:400]
        assert 'CHECK THE COMMAND SYNTAX' in text, 'the script warns about the syntax'
        assert 'about' in tab.summary.text(), tab.summary.text()

        # the setpoint must precede the first scan in the rendered text
        lines = [l for l in text.splitlines() if l and not l.startswith('#')]
        firstScan = next(i for i, l in enumerate(lines) if l.startswith('scan'))
        assert any(l.startswith('drive te') for l in lines[:firstScan]), str(lines[:4])

        # a bad condition list is flagged, not raised
        tab.tempEdit.setText('1.5, oops')
        tab.refresh()
        assert '#ffdddd' in tab.tempEdit.styleSheet(), tab.tempEdit.styleSheet()
        tab.tempEdit.setText('1.5')
        tab.refresh()
        assert tab.tempEdit.styleSheet() == '', 'a good list clears the warning'

        # a custom template flows through
        tab.templateEdits['scan'].setText('cscan a3 {start:g} {stop:g} {step:g} mn {preset:g}')
        tab.refresh()
        assert 'cscan a3 50' in tab.script.toPlainText(), tab.script.toPlainText()[:300]
        tab._resetTemplates()
        assert tab.templateEdits['scan'].text() == dmc_gui.dmccore.DEFAULT_TEMPLATES['scan'], 'templates reset'

        # the timeline
        tab.tempEdit.setText('1.5, 5, 10')
        tab.refresh()
        legs, total = tab.legs()
        assert len(legs) > 0, '%d' % len(legs)
        assert len(tab.canvas.figure.axes) == 3, '%d axes' % len(tab.canvas.figure.axes)
        assert 'counting' in tab.summary.text(), tab.summary.text()
        assert dmc_gui.dmccore.formatDuration(total) in tab.summary.text(), tab.summary.text()
        assert dmc_gui.dmccore.formatDuration(total) in tab.script.toPlainText(), tab.script.toPlainText()[:200]
        slower = tab.tRateSpin.value()
        tab.tRateSpin.setValue(slower / 10.0)
        pump(20)
        _, slowTotal = tab.legs()
        assert slowTotal > total, '%.0f vs %.0f' % (slowTotal, total)
        tab.tRateSpin.setValue(slower)
        pump(20)
        tab.table.selectRow(0)
        pump(20)
        assert len(tab.canvas.figure.axes) == 3, 'selecting a region still draws'
        tab.table.clearSelection()
        pump(20)

        # an empty plan draws a placeholder rather than crashing
        kept = list(win.regions)
        del win.regions[:]
        win.regionsChanged()
        assert len(tab.canvas.figure.axes) >= 1, 'an empty plan still draws'
        assert 'scan a3' not in tab.script.toPlainText(), 'an empty plan has an empty script'
        win.regions.extend(kept)
        win.regionsChanged()

        # saving
        out = os.path.join(tempfile.mkdtemp(prefix='dmcgui_test_'), 'dmcgui_script.txt')
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (out, ''))
        tab.saveScript()
        assert os.path.exists(out), 'the script was written'
        with open(out) as handle:
            written = handle.read()
        assert written.strip() == tab.script.toPlainText().strip(), 'the file matches the preview'
        os.remove(out)
    finally:
        putBack(saved)
        settle(win)


@guiTest
def test_dragging_on_the_map_marks_a_region():
    """Dragging on the map must read back the A3 the converter would give."""
    dmc_gui = gui()
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    planner = win.plannerTab
    saved = remember(planner.viewCombo, planner.dragButton)
    try:
        planner.viewCombo.setCurrentText('reciprocal space map')
        planner._replot()
        ax = planner.canvas.figure.axes[0]
        Ki = planner.df.Ki

        # a3OfPoint must invert the relation the reflections were built from
        worst = 0.0
        for r in planner.reflections[:40]:
            if abs(r['Qz']) > 0.05:
                continue
            a3, q = dmc_gui.dmccore.a3OfPoint(r['Qx'], r['Qy'], Ki)
            # a point of the map is in the plane
            inPlane = float(dmc_gui.dmccore.TasUBlibDEG.converterToA3A4Z(r['Qx'], r['Qy'], 0.0, Ki, Ki, A4Sign=-1)[0])
            diff = abs((a3 - inPlane + 180.0) % 360.0 - 180.0)
            worst = max(worst, diff)
        assert worst < 1e-6, 'max %.2e deg' % worst

        del win.regions[:]
        win.regionsChanged()

        class FakeEvent(object):
            def __init__(self, x, y, axes):
                self.xdata, self.ydata, self.inaxes = x, y, axes

        # pick two in-plane reflections and drag between them
        inPlane = [r for r in planner.reflections if abs(r['Qz']) <= 0.05]
        a = inPlane[0]
        b = inPlane[len(inPlane) // 2]
        planner.dragButton.setChecked(True)
        planner._pressed(FakeEvent(a['Qx'], a['Qy'], ax))
        planner._released(FakeEvent(b['Qx'], b['Qy'], ax))
        pump(20)
        assert len(win.regions) == 1, '%d' % len(win.regions)
        assert not planner.dragButton.isChecked(), 'the drag disarmed the button'
        reg = win.regions[0]
        lo, hi = reg['a3Start'], reg['a3Stop']
        # both endpoints must lie in the range the drag produced
        for r, name in ((a, 'press'), (b, 'release')):
            a3, _ = dmc_gui.dmccore.a3OfPoint(r['Qx'], r['Qy'], Ki)
            a3 = float(dmc_gui.dmccore.wrapInto(a3, planner.branch))
            inside = (lo - 1e-6 <= a3 <= hi + 1e-6) or \
                     (lo - 1e-6 <= a3 + 360.0 <= hi + 1e-6)
            assert inside, 'the %s point: A3 %.2f not in %.2f..%.2f' % (name, a3, lo, hi)
        assert win.measurementTab.table.rowCount() == 1, 'the dragged region reached the measurement tab'

        # a drag that starts outside the axes does nothing
        del win.regions[:]
        win.regionsChanged()
        planner.dragButton.setChecked(True)
        planner._pressed(FakeEvent(None, None, None))
        planner._released(FakeEvent(b['Qx'], b['Qy'], ax))
        assert len(win.regions) == 0, 'a drag from outside the axes is ignored'
        planner.dragButton.setChecked(False)

        # a drag while disarmed does nothing
        planner._pressed(FakeEvent(a['Qx'], a['Qy'], ax))
        planner._released(FakeEvent(b['Qx'], b['Qy'], ax))
        assert len(win.regions) == 0, 'a drag while disarmed is ignored'
    finally:
        putBack(saved)
        settle(win)


@guiTest
def test_interactive_viewer_is_embedded_scaled_and_discarded():
    """DMCpy's InteractiveViewer, reparented into a tab."""
    dmc_gui = gui()
    QtWidgets = dmc_gui.QtWidgets
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    import matplotlib.pyplot as plt
    tab = win.interactiveTab
    saved = remember(tab.fileCombo, tab.scaleCombo, tab.cmin, tab.cmax, tab.panelCombo)
    try:
        assert tab.fileCombo.count() == 2, '%d' % tab.fileCombo.count()
        assert tab.viewer is None, 'nothing built before the tab is shown'

        before = set(plt.get_fignums())
        tab.rebuild()
        pump(50)
        assert tab.viewer is not None, 'the viewer was built'
        assert type(tab.viewer).__name__ == 'InteractiveViewer', type(tab.viewer).__name__
        assert len(tab.viewer.fig.axes) >= 4, '%d axes' % len(tab.viewer.fig.axes)

        canvas = tab.viewer.fig.canvas
        assert isinstance(canvas, QtWidgets.QWidget), 'the canvas is a Qt widget'
        assert tab.plotHost.isAncestorOf(canvas), 'the canvas was reparented into the tab'
        assert tab.toolbar is not None, 'a toolbar was added'

        # the viewer's own controls must still work once reparented
        tab.viewer.plotSpectrum(20)
        canvas.draw()
        assert tab.viewer.index == 20, '%s' % tab.viewer.index

        # colour limits round trip
        full = None
        for rule in ['full range', '1 - 99 %', '5 - 95 %', '0 - 90 %']:
            tab.scaleCombo.setCurrentText(rule)
            pump(20)
            clim = tab._clim(tab.viewer.ax_singleStep)
            assert clim is not None and clim[1] > clim[0], '%s: %s' % (rule, clim)
            if rule == 'full range':
                full = clim
            elif clim is not None and full is not None:
                assert clim[1] < full[1], '%s: %.4g vs %.4g' % (rule, clim[1], full[1])
        tab.scaleCombo.setCurrentText('manual')
        tab.cmin.setValue(0.0)
        tab.cmax.setValue(5.0)
        pump(20)
        clim = tab._clim(tab.viewer.ax_singleStep)
        assert clim is not None and abs(clim[1] - 5.0) < 1e-9, str(clim)
        top = tab._clim(tab.viewer.ax_singleStep)[1]
        tab._nudge(0.7)
        assert tab._clim(tab.viewer.ax_singleStep)[1] < top, 'darker lowers the top of the scale'
        tab.panelCombo.setCurrentText('sum over z')
        tab.scaleCombo.setCurrentText('1 - 99 %')
        pump(20)
        assert tab._clim(tab.viewer.ax_alphaIntegrated) is not None, 'a single panel can be scaled on its own'
        tab.panelCombo.setCurrentText('all three panels')

        # switching file rebuilds, and must not leak pyplot figures
        fignums = set(plt.get_fignums())
        tab.fileCombo.setCurrentIndex(1)
        pump(50)
        tab.rebuild()
        pump(50)
        assert tab.viewer is not None, 'switching file rebuilt the viewer'
        after = set(plt.get_fignums())
        assert len(after) <= len(fignums), '%d -> %d' % (len(fignums), len(after))

        # the layout must never accumulate canvases, however often it rebuilds
        def canvasCount():
            return sum(1 for i in range(tab.plotBox.count())
                       if isinstance(tab.plotBox.itemAt(i).widget(),
                                     dmc_gui.FigureCanvas))
        for _ in range(3):
            tab.rebuild()
            pump(20)
        assert canvasCount() == 1, '%d canvases' % canvasCount()
        assert sum(1 for i in range(tab.plotBox.count())
                   if type(tab.plotBox.itemAt(i).widget()).__name__
                   == 'NavigationToolbar2QT') == 1, 'and one toolbar'
        # a deferred build must not fire on top of an existing viewer
        existing = tab.viewer
        tab._buildIfNeeded()
        assert tab.viewer is existing, 'the deferred build is a no-op once built'

        # discard must clean up
        tab.discard()
        assert tab.viewer is None, 'discard drops the viewer'
        assert tab.toolbar is None, 'discard drops the toolbar'
        end = set(plt.get_fignums())
        assert len(end) <= len(before), '%d before, %d after' % (len(before), len(end))

        # rebuilding with no data must not raise
        ds = win.ds
        win.ds = None
        try:
            tab.rebuild()
            assert tab.viewer is None, 'rebuild without data is a no-op'
        finally:
            win.ds = ds
        tab.rebuild()
        pump(50)
        assert tab.viewer is not None, 'rebuild works again afterwards'
        tab.discard()
    finally:
        tab.discard()
        putBack(saved)
        settle(win)


@guiTest
def test_reloading_a_different_sample_invalidates_derived_state():
    """Loading a second sample must not leave the first one's picture behind.

    The planner caches the wavelength, the reachable shell and the A3 branch.
    A different sample changes all three, while measuredSegments() immediately
    reports the new file -- so a stale planner draws a map that mixes two
    experiments and looks entirely plausible.
    """
    if folder() is None:
        return skip('no tutorial scans')
    win = newLoaded()
    try:
        # cuts as well, so that the window has something to lose
        win.cut1DTab.p1Edit.setText('1 1 -0.3')
        win.cut1DTab.p2Edit.setText('1 1 0.3')
        quiet(win.cut1DTab.cut)
        win.cut2DTab.p1Edit.setText('0 0 0')
        win.cut2DTab.p2Edit.setText('1 0 0')
        win.cut2DTab.p3Edit.setText('0 1 0')
        quiet(win.cut2DTab.cut)
        assert win.cut1DTab.result is not None and win.cut2DTab.result is not None, str(COMPLAINTS)
        before = win.plannerTab.df
        assert before is not None and len(win.plannerTab.reflections) > 0, 'the planner has state to lose'
        oldKi = win.plannerTab.df.Ki

        # 8540, a tutorial file at 2.4643 AA, against CsCuCl3 at 4.5153 AA
        win.filesTab.firstSpin.setValue(8540)
        win.filesTab.lastSpin.setValue(8540)
        pump()
        rows = win.filesTab.selected()
        if len(rows) != 1:
            return skip('numor 8540 not in this folder')
        win.sampleTab.setUnitCell([6.0, 6.0, 5.0, 90.0, 90.0, 120.0])       # made up
        win.filesTab.table.selectAll()
        pump()
        quiet(win.filesTab.loadSelected)
        waitFor(lambda: win.filesTab.loadThread is None, 600000)

        assert abs(win.ds[0].Ki - oldKi) > 0.5, '%.4f vs %.4f' % (win.ds[0].Ki, oldKi)
        assert win.plannerTab.df is None, 'the planner dropped its DataFile'
        assert win.plannerTab.reflections == [], 'the planner dropped its reflections'
        assert win.plannerTab.report.toPlainText() == '', 'the planner cleared its report'
        assert win.cut1DTab.result is None and win.cut2DTab.result is None, 'the cut results were dropped'
        win.plannerTab._replot()

        # and recomputing picks up the new geometry -- once the new files have an
        # orientation, without which the planner refuses
        del COMPLAINTS[:]
        win.plannerTab.compute()
        assert len(COMPLAINTS) == 0 and win.plannerTab.nominal, str(COMPLAINTS)
        quiet(win.sampleTab.applyUB)
        win.plannerTab.compute()
        assert win.plannerTab.df is win.ds[0], str(win.plannerTab.df)
        assert abs(win.plannerTab.qMax - 2.5804) > 0.5, 'qMax = %.4f' % win.plannerTab.qMax
    finally:
        dispose(win)


@guiTest
def test_powder_file_is_refused_not_silently_planned():
    """A powder file has no orientation, so the planner must refuse it."""
    if folder() is None:
        return skip('no tutorial scans')
    application()
    win = gui().MainWindow()
    try:
        win.filesTab.folderEdit.setText(os.path.dirname(folder()))
        win.filesTab.scan()
        waitFor(lambda: win.filesTab.thread is None, 300000)
        win.filesTab.firstSpin.setValue(565)
        win.filesTab.lastSpin.setValue(565)
        pump()
        if len(win.filesTab.selected()) != 1:
            return skip('numor 565 not next to the single-crystal folder')
        win.sampleTab.setUnitCell([5.0, 5.0, 5.0, 90.0, 90.0, 90.0])
        win.filesTab.table.selectAll()
        pump()
        quiet(win.filesTab.loadSelected)
        waitFor(lambda: win.filesTab.loadThread is None, 600000)
        assert win.ds is not None, 'the powder file loaded'
        assert str(win.ds[0].fileType).lower() != 'singlecrystal', str(win.ds[0].fileType)

        del COMPLAINTS[:]
        win.plannerTab.compute()
        assert len(COMPLAINTS) == 1, str(COMPLAINTS)
        assert win.plannerTab.reflections == [], '%d' % len(win.plannerTab.reflections)
        assert COMPLAINTS and 'Powder' in COMPLAINTS[0], str(COMPLAINTS)

        # the cuts already fail on a powder file; they must complain, not raise
        for name, fn in (('1D cut', win.cut1DTab.cut), ('2D cut', win.cut2DTab.cut)):
            del COMPLAINTS[:]
            fn()
            assert len(COMPLAINTS) == 1, '%s on powder: %s' % (name, COMPLAINTS)
        # the detector tab is fine on a single frame -- it is just one image
        win.detectorTab._replot()
    finally:
        dispose(win)


@guiTest
def test_viewer_3d_is_embedded_in_both_spaces():
    """It has to actually appear -- the pyplot window was never shown."""
    dmc_gui = gui()
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    saved = remember(tab.spaceCombo, tab.dqx, tab.dqy, tab.dqz)
    try:
        assert tab.viewer is None, 'nothing built yet'
        for space in ('HKL', 'Q (1/AA)'):
            del COMPLAINTS[:]
            tab.spaceCombo.setCurrentText(space)
            tab.dqx.setValue(0.05)
            tab.dqy.setValue(0.05)
            tab.dqz.setValue(0.10)
            quiet(tab.rebuild)
            pump(30)
            assert not COMPLAINTS, '%s: %s' % (space, COMPLAINTS)
            assert tab.viewer is not None, '%s produced a viewer' % space
            fig = getattr(tab.viewer, 'figure', None)
            if fig is None:
                fig = tab.viewer.ax.get_figure()
            assert tab.plotHost.isAncestorOf(fig.canvas), '%s canvas is in the tab, not a hidden window' % space
            assert tab.toolbar is not None, '%s got a toolbar' % space
        # Q space gets no axes from DMCpy, so nothing would constrain it
        tab.spaceCombo.setCurrentText('Q (1/AA)')
        quiet(tab.rebuild)
        pump(30)
        aspects = [a.get_aspect() for a in getattr(tab.viewer, '_axes', [])]
        assert aspects and all(a in (1.0, 'equal') for a in aspects), str(aspects)
        tab.spaceCombo.setCurrentText('HKL')
        quiet(tab.rebuild)
        pump(30)
        aspects = [a.get_aspect() for a in getattr(tab.viewer, '_axes', [])]
        assert aspects and all(a in (1.0, 'equal') for a in aspects), str(aspects)

        tab.spaceCombo.setCurrentText('Q (1/AA)')
        assert tab.spaceCombo.currentText().startswith('Q') and tab.rlu() is False, 'the space choice maps to rlu'
        tab.spaceCombo.setCurrentText('HKL')
        assert tab.rlu() is True, 'and back'
        # rebuilding must not accumulate canvases
        for _ in range(2):
            quiet(tab.rebuild)
            pump(30)
        canvases = sum(1 for i in range(tab.plotBox.count())
                       if isinstance(tab.plotBox.itemAt(i).widget(), dmc_gui.FigureCanvas))
        assert canvases == 1, '%d' % canvases
        tab.discard()
        assert tab.viewer is None and tab.toolbar is None, 'discard clears it'
    finally:
        tab.discard()
        putBack(saved)
        settle(win)


@guiTest
def test_planner_derives_its_hkl_search_range():
    """The HKL search range is derived, not asked for."""
    dmc_gui = gui()
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.plannerTab
    try:
        assert not hasattr(tab, 'hMax'), 'the spin boxes are gone'
        tab.compute()
        assert tab.hklMax != (0, 0, 0), str(tab.hklMax)
        assert 'HKL searched' in tab.report.toPlainText(), tab.report.toPlainText()[:120]
        # widening the search must not find anything new -- that is what
        # "derived" has to mean
        n = len(tab.reflections)
        wider = dmc_gui.dmccore.reachableReflections(
            tab.df.sample, tab.df.Ki, tab.qMin, tab.qMax, radius=tab.df.radius,
            hklMax=tuple(x + 2 for x in tab.hklMax), a3Branch=tab.branch)
        assert len(wider) == n, '%d vs %d' % (len(wider), n)
    finally:
        settle(win)


@guiTest
def test_measurement_log_is_stamped_filled_and_saved():
    """The log, and the timeline now beside the plan rather than under it."""
    dmc_gui = gui()
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.measurementTab
    try:
        assert hasattr(tab, 'log'), 'there is a log'
        tab.log.setPlainText('')
        tab.stampLog()
        text = tab.log.toPlainText()
        assert len(text.strip()) >= 10, repr(text)
        import datetime
        assert datetime.datetime.now().strftime('%Y-%m-%d') in text, repr(text[:40])

        if not win.regions:
            win.regions.append(dmc_gui.dmccore.newRegion(50, 140, 0.3, 11000, 'r'))
            win.regionsChanged()
        tab.tempEdit.setText('1.5, 5')
        tab.refresh()
        tab.logPlan()
        text = tab.log.toPlainText()
        assert 'A3 50.0..140.0' in text, text[-200:]
        assert 'T = 1.5, 5 K' in text, text[-200:]
        assert 'counting' in text, text[-200:]

        # the log survives a settings round trip
        blob = win.configDict()
        assert blob['measurement'].get('log', '') == text, 'the log is saved'
        tab.log.setPlainText('')
        win.applyConfig(blob)
        assert tab.log.toPlainText() == text, 'the log is restored'

        del COMPLAINTS[:]
        tab.log.setPlainText('')
        tab.saveLog()
        assert len(COMPLAINTS) == 1, str(COMPLAINTS)
        tab.log.setPlainText(text)

        assert tab.canvas.parent() is not None, 'the timeline is a sibling of the plan, not stacked under it'
        assert len(tab.canvas.figure.axes) == 3, '%d axes' % len(tab.canvas.figure.axes)
    finally:
        settle(win)


@guiTest
def test_alignment_pick_refine_and_send_from_the_3d_viewer():
    """Pick, refine, send -- twice, without a UB."""
    dmc_gui = gui()
    QtWidgets = dmc_gui.QtWidgets
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    saved = remember(tab.spaceCombo, tab.dqx, tab.dqy, tab.dqz, tab.alignHKLEdit, tab.qEdit)
    lastRefine = tab._lastRefine
    try:
        tab.spaceCombo.setCurrentText('Q (1/AA)')
        tab.dqx.setValue(0.03)
        tab.dqy.setValue(0.03)
        tab.dqz.setValue(0.06)
        quiet(tab.rebuild)
        pump(40)
        assert tab.viewer is not None and not tab.rlu(), 'the viewer is in Q space'

        class FakeEvent(object):
            def __init__(self, x, y, axes):
                self.xdata, self.ydata, self.inaxes = x, y, axes

        # what counts is the space the viewer was BUILT in (Q here), not the combo: moving the combo does not
        # refuse a pick (the refusal for a viewer built in HKL is tested in GuiPlanner.py)
        tab.spaceCombo.setCurrentText('HKL')
        del COMPLAINTS[:]
        tab.pickButton.setChecked(True)
        assert COMPLAINTS == [] and tab.pickButton.isChecked(), str(COMPLAINTS)
        tab.pickButton.setChecked(False)
        tab.spaceCombo.setCurrentText('Q (1/AA)')
        quiet(tab.rebuild)
        pump(40)

        truth = {1: np.array([-1.41187, 1.01862, -0.00544]),      # (1 1 0)
                 2: np.array([-1.21300, -1.68140, -0.01740])}     # (0 0 6)
        hkls = {1: '1 1 0', 2: '0 0 6'}
        for which in (1, 2):
            target = truth[which]
            del COMPLAINTS[:]
            tab.pickButton.setChecked(True)
            assert tab.pickButton.isChecked(), 'pick %d arms: %s' % (which, COMPLAINTS)
            clicked = target + np.array([0.03, -0.025, 0.0])
            tab._clicked(FakeEvent(clicked[0], clicked[1], tab.viewer.ax))
            assert not tab.pickButton.isChecked(), 'pick %d disarms after one click' % which
            picked = tab.currentQ()
            assert picked is not None, 'pick %d: %s' % (which, tab.qEdit.text())
            assert tab._marker is not None, 'pick %d drew a marker' % which
            before = float(np.linalg.norm(picked - target))

            markerBefore = tab._marker
            tab.alignHKLEdit.setText(hkls[which])
            del COMPLAINTS[:]
            quiet(tab.refinePeak)
            pump(20)
            assert not COMPLAINTS, 'refine %d: %s' % (which, COMPLAINTS)
            after = float(np.linalg.norm(tab.currentQ() - target))
            assert after < before, 'refine %d: %.4f -> %.4f' % (which, before, after)
            assert all(n in tab.alignReport.toPlainText() for n in dmc_gui.dmccore.DIRECTION_NAMES), \
                'refine %d: %s' % (which, tab.alignReport.toPlainText()[:80])
            assert tab._marker is not None and tab._marker is not markerBefore, 'refine %d moved the marker' % which

            tab.sendToUB(which)
            sample = win.sampleTab
            qText = (sample.q1Edit if which == 1 else sample.q2Edit).text()
            hklText = (sample.hkl1Edit if which == 1 else sample.hkl2Edit).text()
            assert qText.strip() != '' and hklText.replace(' ', '') == hkls[which].replace(' ', ''), \
                'peak %d: %s | %s' % (which, qText, hklText)
            sent = np.asarray(dmc_gui.parseVector(qText), dtype=float)
            assert np.allclose(sent, tab.currentQ()), '%s vs %s' % (sent, tab.currentQ())

        # the two peaks must be different -- the second pick has to replace the first
        q1 = np.asarray(dmc_gui.parseVector(win.sampleTab.q1Edit.text()), float)
        q2 = np.asarray(dmc_gui.parseVector(win.sampleTab.q2Edit.text()), float)
        assert np.linalg.norm(q1 - q2) > 0.5, '%.3f apart' % np.linalg.norm(q1 - q2)

        # and the UB built from them must work
        del COMPLAINTS[:]
        quiet(win.sampleTab.applyUB)
        assert not COMPLAINTS, str(COMPLAINTS)

        # the three cuts must be inspectable afterwards
        del COMPLAINTS[:]
        captured = []
        realDraw = dmc_gui.Canvas.draw
        realExec = QtWidgets.QDialog.exec_

        def capture(self):
            realDraw(self)
            captured.append(self)

        dmc_gui.Canvas.draw = capture
        QtWidgets.QDialog.exec_ = lambda self: 0
        try:
            tab.showCuts()
        finally:
            dmc_gui.Canvas.draw = realDraw
            QtWidgets.QDialog.exec_ = realExec
        assert not COMPLAINTS, str(COMPLAINTS)
        assert len(captured) > 0, 'the cuts figure was drawn'
        axes = captured[-1].figure.axes
        assert len(axes) == 3, '%d' % len(axes)
        titles = ' '.join(a.get_title() for a in axes)
        for name in dmc_gui.dmccore.DIRECTION_NAMES:
            assert name in titles, titles[:100]
        assert 'gauss' in titles or 'flatTop' in titles, titles[:100]
        assert all(len(a.lines) + len(a.collections) > 0 for a in axes), 'every panel has data drawn'

        # and it refuses politely before any refinement
        del COMPLAINTS[:]
        refined = tab._lastRefine
        tab._lastRefine = None
        tab.showCuts()
        assert len(COMPLAINTS) == 1, str(COMPLAINTS)
        tab._lastRefine = refined

        del COMPLAINTS[:]
        tab.alignHKLEdit.setText('')
        tab.sendToUB(1)
        assert len(COMPLAINTS) == 1, str(COMPLAINTS)
        tab.discard()
        assert tab._marker is None, 'discard forgets the marker'
    finally:
        tab.discard()
        tab._lastRefine = lastRefine
        putBack(saved)
        settle(win)


@guiTest
def test_viewer_3d_colour_scale_and_peak_overlays():
    """Colour range, and seeing which peaks the UB uses and predicts."""
    win = loaded()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    saved = remember(tab.spaceCombo, tab.dqx, tab.dqy, tab.dqz, tab.scaleCombo, tab.cmin, tab.cmax,
                     tab.ubPeakBox, tab.predictedBox, tab.sliceTol, tab.labelPeaksBox)
    try:
        tab.spaceCombo.setCurrentText('Q (1/AA)')
        tab.dqx.setValue(0.04)
        tab.dqy.setValue(0.04)
        tab.dqz.setValue(0.08)
        quiet(tab.rebuild)
        pump(40)
        assert tab.viewer is not None, 'viewer built'

        full = None
        for rule in ['full range', '1 - 99 %', '5 - 95 %', '0 - 90 %']:
            tab.scaleCombo.setCurrentText(rule)
            pump(20)
            lo, hi = tab.viewer.caxis
            assert hi > lo, '%s: (%g, %g)' % (rule, lo, hi)
            if rule == 'full range':
                full = hi
            elif full is not None:
                assert hi < full, '%s: %g vs %g' % (rule, hi, full)
        tab.scaleCombo.setCurrentText('manual')
        tab.cmin.setValue(0.0)
        tab.cmax.setValue(0.02)
        pump(20)
        assert abs(tab.viewer.caxis[1] - 0.02) < 1e-9, str(tab.viewer.caxis)

        # overlays
        tab.ubPeakBox.setChecked(False)
        tab.predictedBox.setChecked(False)
        pump(20)
        assert len(tab._overlay) == 0, '%d' % len(tab._overlay)
        tab.ubPeakBox.setChecked(True)
        pump(20)
        peaks = tab.overlayPeaks()
        assert len(peaks) == 2, '%d' % len(peaks)
        assert all(p[1].strip() for p in peaks), str([p[1] for p in peaks])
        assert sorted(p[2] for p in peaks) == ['reference1', 'reference2'], str([p[2] for p in peaks])
        assert all(p[1].startswith('peak ') for p in peaks), str([p[1] for p in peaks])
        assert any(p[1].startswith('peak 1') for p in peaks) \
            and any(p[1].startswith('peak 2') for p in peaks), str([p[1] for p in peaks])

        tab.predictedBox.setChecked(True)
        tab.sliceTol.setValue(0.3)
        pump(20)
        both = tab.overlayPeaks()
        assert len(both) > 10, '%d' % len(both)
        assert len(tab._overlay) > 0, '%d' % len(tab._overlay)
        wide = len(tab._overlay)
        tab.sliceTol.setValue(0.01)
        pump(20)
        assert len(tab._overlay) < wide, '%d vs %d' % (len(tab._overlay), wide)

        tab.sliceTol.setValue(0.3)
        tab.labelPeaksBox.setChecked(False)
        pump(20)
        labels = sum(1 for a in tab._overlay if hasattr(a, 'get_text'))
        assert labels == 0, '%d labels' % labels
        tab.labelPeaksBox.setChecked(True)
        pump(20)
        assert sum(1 for a in tab._overlay if hasattr(a, 'get_text')) > 0, 'and back on'

        # the predicted positions must actually be where the UB says
        predicted = [p for p in tab.overlayPeaks() if p[2] == 'predicted']
        if predicted:
            pos, text, _ = predicted[0]
            hkl = [int(v) for v in text.split()]
            expect = np.ravel(win.ds[0].sample.calculateHKLToQxQyQz(*hkl))[:3]
            assert np.allclose(pos, expect, atol=1e-6), '%s vs %s' % (pos, expect)

        # The real check, and the one that catches a wrong coordinate system:
        # a marker must sit on intensity.  binData3D(rlu=True) rotates Q by
        # sample.ROT and stays in 1/AA -- it does not convert to HKL -- so
        # plotting a reflection at its raw indices puts it nowhere near the peak.
        def landsOnIntensity(space):
            tab.spaceCombo.setCurrentText(space)
            quiet(tab.rebuild)
            pump(40)
            tab.ubPeakBox.setChecked(True)
            volume = np.asarray(tab.viewer.Data, dtype=float)
            edges = tab.viewer.bins

            def centres(a):
                a = np.asarray(a, dtype=float)
                return 0.125 * (a[:-1, :-1, :-1] + a[1:, :-1, :-1] +
                                a[:-1, 1:, :-1] + a[:-1, :-1, 1:] +
                                a[1:, 1:, :-1] + a[1:, :-1, 1:] +
                                a[:-1, 1:, 1:] + a[1:, 1:, 1:])

            cx, cy, cz = [centres(e) for e in edges]
            finite = volume[np.isfinite(volume)]
            median = float(np.median(finite)) if finite.size else 1.0
            out = []
            for pos, lab, kind in tab.overlayPeaks():
                if not kind.startswith('reference'):
                    continue
                d = (cx - pos[0]) ** 2 + (cy - pos[1]) ** 2 + (cz - pos[2]) ** 2
                v = volume.ravel()[int(np.argmin(d))]
                out.append((lab, v / max(median, 1e-30)))
            return out

        for space in ('Q (1/AA)', 'HKL'):
            for lab, ratio in landsOnIntensity(space):
                assert ratio > 20, '%s: %s is at %.1f times the median' % (space, lab, ratio)

        tab.spaceCombo.setCurrentText('HKL')
        quiet(tab.rebuild)
        pump(40)
        crystal = win.ds[0].sample
        q = np.ravel(crystal.calculateHKLToQxQyQz(1, 1, 0))[:3]
        assert np.allclose(tab.viewerPosition(q, crystal), np.asarray(crystal.ROT, dtype=float).dot(q)), \
            'rlu positions go through ROT'
        tab.spaceCombo.setCurrentText('Q (1/AA)')
        quiet(tab.rebuild)                       # what counts is the space the viewer was built in
        assert np.allclose(tab.viewerPosition(q, crystal), q), 'Q positions are left alone'
        tab.ubPeakBox.setChecked(False)
        tab.predictedBox.setChecked(False)
        tab.discard()
        assert tab._overlay == [], 'discard clears the overlay'
    finally:
        tab.discard()
        putBack(saved)
        settle(win)
