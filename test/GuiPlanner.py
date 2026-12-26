# SPDX-License-Identifier: MPL-2.0
"""Planner defaults from the Sample tab, the wavelength hint, powder rings, and the 3D viewer's red cross.

Offscreen, as test/GuiProjection.py (its helpers are used).  Typing is done with
real key events where it matters; a test that calls setValue/setText on a planner
box stands for typing, since only the tab's own filling is guarded.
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

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GuiProjection import window, boxes, quiet, gui, skip, folder, CELL, HKL1, HKL2, _cache  # noqa: E402

try:
    from PyQt5.QtTest import QTest
except ImportError:                                   # pragma: no cover
    from PySide2.QtTest import QTest

OTHER = [4.0, 5.0, 6.0, 90.0, 90.0, 120.0]


def cells(t):
    return [w.value() for w in t.cellEdits]


def typeInto(edit, text):
    edit.clear()
    edit.setFocus()
    QTest.keyClicks(edit, text)


# --------------------------------------------------------------------------- #
#  1. cell, p1, p2 from the Sample tab
# --------------------------------------------------------------------------- #

def test_choosing_the_mode_fills_cell_p1_p2_from_the_sample_tab():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    s, t = win.sampleTab, win.plannerTab
    s.setUnitCell(OTHER)
    t.orientCombo.setCurrentIndex(1)
    assert cells(t) == OTHER
    assert t.p1Edit.text() == HKL1 and t.p2Edit.text() == HKL2       # p1, p2 empty there: the two reflections
    assert t.sourceLabel.text() == 'from the Sample tab' and t.follow
    s.p1Edit.setText('1 0 0')
    s.p2Edit.setText('0 1 0')
    t.orientCombo.setCurrentIndex(0)
    t.orientCombo.setCurrentIndex(1)
    assert t.p1Edit.text() == '1 0 0' and t.p2Edit.text() == '0 1 0' and t.sourceLabel.text() == 'from the Sample tab'


def test_the_planner_follows_the_sample_tab_while_nothing_is_typed():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    s, t = win.sampleTab, win.plannerTab
    t.orientCombo.setCurrentIndex(1)
    s.setUnitCell(OTHER)
    assert cells(t) == OTHER
    s.hkl1Edit.setText('2 0 0')
    assert t.p1Edit.text() == '2 0 0'
    s.p1Edit.setText('1 1 1')
    assert t.p1Edit.text() == '1 1 1'
    s.p1Edit.setText('')
    assert t.p1Edit.text() == '2 0 0'
    s.hkl2Edit.setText('0 3 0')
    assert t.p2Edit.text() == '0 3 0' and t.sourceLabel.text() == 'from the Sample tab'


def test_typing_in_a_planner_box_stops_following_and_the_button_starts_it_again():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    s, t = win.sampleTab, win.plannerTab
    t.orientCombo.setCurrentIndex(1)
    typeInto(t.p1Edit, '3 1 0')
    assert not t.follow and t.sourceLabel.text() == 'typed here' and t.p1Edit.text() == '3 1 0'
    s.setUnitCell(OTHER)
    s.hkl2Edit.setText('0 0 2')
    assert cells(t) != OTHER and t.p1Edit.text() == '3 1 0' and t.p2Edit.text() != '0 0 2'
    t.orientCombo.setCurrentIndex(0)
    t.orientCombo.setCurrentIndex(1)                                  # choosing the mode does not refill
    assert t.p1Edit.text() == '3 1 0' and t.sourceLabel.text() == 'typed here'
    t.fromSampleButton.click()
    assert t.follow and t.sourceLabel.text() == 'from the Sample tab'
    assert cells(t) == OTHER and t.p1Edit.text() == HKL1 and t.p2Edit.text() == '0 0 2'
    s.setUnitCell(CELL)
    assert cells(t) == CELL                                           # follows again
    t.cellEdits[0].setValue(9.0)                                      # a cell box counts as typing too
    assert not t.follow and t.sourceLabel.text() == 'typed here'


# --------------------------------------------------------------------------- #
#  2. the wavelength box
# --------------------------------------------------------------------------- #

def test_the_wavelength_box_shows_the_files_wavelength_or_says_type_it():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    assert t.wavelengthEdit.placeholderText() == 'type it' and t.wavelengthEdit.text() == ''
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    t = win.plannerTab
    assert t.wavelengthEdit.placeholderText() == '%.4f from the file' % float(win.ds[0].wavelength)
    assert t.wavelengthEdit.text() == ''


def test_a_typed_wavelength_overrides_in_both_modes_and_the_button_clears_it_only_with_files():
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    t = win.plannerTab
    with boxes() as (complaints, asked):
        t.wavelengthEdit.setText('2.5')
        quiet(t.compute)
        assert t.wavelengthSource == 'typed' and abs(t.Ki - 2.0 * np.pi / 2.5) < 1e-12
        t.orientCombo.setCurrentIndex(1)
        quiet(t.compute)
        assert complaints == [] and t.wavelengthSource == 'typed' and abs(t.Ki - 2.0 * np.pi / 2.5) < 1e-12
        t.fromSampleButton.click()
        assert t.wavelengthEdit.text() == '' and t.follow
    win2 = window(False)
    t2 = win2.plannerTab
    t2.wavelengthEdit.setText('2.5')
    t2.fromSampleButton.click()
    assert t2.wavelengthEdit.text() == '2.5'


# --------------------------------------------------------------------------- #
#  3. settings
# --------------------------------------------------------------------------- #

def test_settings_keep_typed_values_typed_and_following_values_following_and_old_ones_load():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    t.orientCombo.setCurrentIndex(1)
    for w, v in zip(t.cellEdits, OTHER):
        w.setValue(v)
    typeInto(t.p1Edit, '1 2 0')
    typeInto(t.p2Edit, '0 0 1')
    blob = json.loads(json.dumps(win.configDict()))
    assert blob['planner']['follow'] is False
    win2 = window(False)
    win2.applyConfig(blob)
    t2 = win2.plannerTab
    assert not t2.follow and t2.sourceLabel.text() == 'typed here'
    assert cells(t2) == OTHER and t2.p1Edit.text() == '1 2 0' and t2.p2Edit.text() == '0 0 1'
    win2.sampleTab.setUnitCell(CELL)
    assert cells(t2) == OTHER                                         # still typed

    t.fromSampleButton.click()
    blob = json.loads(json.dumps(win.configDict()))
    assert blob['planner']['follow'] is True
    blob['planner']['cell'] = OTHER                                   # what the file holds is not what is shown
    blob['planner']['p1'] = '5 5 5'
    win3 = window(False)
    win3.sampleTab.setUnitCell(CELL)
    win3.applyConfig(blob)
    t3 = win3.plannerTab
    assert t3.follow and t3.sourceLabel.text() == 'from the Sample tab'
    assert cells(t3) == [w.value() for w in win3.sampleTab.cellEdits] and t3.p1Edit.text() != '5 5 5'
    win3.sampleTab.setUnitCell(OTHER)
    assert cells(t3) == OTHER

    del blob['planner']['follow']                                     # an old file: values filled in, so they were typed
    win4 = window(False)
    win4.applyConfig(blob)
    assert not win4.plannerTab.follow and win4.plannerTab.p1Edit.text() == '5 5 5'
    assert win4.plannerTab.sourceLabel.text() == 'typed here'
    blob['planner']['p1'] = blob['planner']['p2'] = ''                 # an old file with nothing typed in the vectors
    win4 = window(False)
    win4.applyConfig(blob)
    assert win4.plannerTab.follow
    del blob['planner']                                               # an older one
    win5 = window(False)
    win5.applyConfig(blob)
    assert win5.plannerTab.follow and win5.plannerTab.sourceLabel.text() == 'from the Sample tab'


def test_settings_keep_the_ring_boxes():
    win = window(False)
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    assert not t.alRings.isChecked() and not t.cuRings.isChecked()
    t.alRings.setChecked(True)
    blob = json.loads(json.dumps(win.configDict()))
    assert blob['planner']['alRings'] is True and blob['planner']['cuRings'] is False
    win2 = window(False)
    win2.applyConfig(blob)
    assert win2.plannerTab.alRings.isChecked() and not win2.plannerTab.cuRings.isChecked()
    del blob['planner']['alRings']
    win3 = window(False)
    win3.applyConfig(blob)
    assert not win3.plannerTab.alRings.isChecked()


# --------------------------------------------------------------------------- #
#  4. powder rings
# --------------------------------------------------------------------------- #

def fcc_q(a, lo, hi):
    """Independent list of the fcc lines of lattice parameter a with lo <= |Q| <= hi, with their index sums."""
    sums = set()
    for h in range(0, 20):
        for k in range(0, 20):
            for l in range(0, 20):
                if (h, k, l) != (0, 0, 0) and len({h % 2, k % 2, l % 2}) == 1:
                    sums.add(h * h + k * k + l * l)
    out = [(n, 2.0 * np.pi * np.sqrt(n) / a) for n in sorted(sums)]
    return [(n, q) for n, q in out if lo <= q <= hi]


def ringWindow(cell=None, view=0):
    win = window(False)
    if win is None:
        return None
    t = win.plannerTab
    win.sampleTab.setUnitCell(cell or CELL)
    win.sampleTab.p1Edit.setText('1 1 0')
    win.sampleTab.p2Edit.setText('0 0 1')
    t.orientCombo.setCurrentIndex(1)
    t.wavelengthEdit.setText('2.4586')
    t.a3Start.setValue(0.0)
    t.a3Stop.setValue(360.0)
    t.viewCombo.setCurrentIndex(view)
    with boxes() as (complaints, asked):
        quiet(t.compute)
        assert complaints == []
    return win


def test_ring_positions_are_the_fcc_lines_of_the_table_within_the_reachable_q():
    from DMCpyZEBRA import UB
    win = ringWindow()
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    t.alRings.setChecked(True)
    t.cuRings.setChecked(True)
    lines = t.ringLines()
    for metal, key in (('Al', 'aluminium'), ('Cu', 'copper')):
        got = [l for l in lines if l[0] == metal]
        want = fcc_q(UB.RING_MATERIALS[key], t.qMin, t.qMax)
        assert len(want) >= 2 and len(got) == len(want), (metal, len(got), len(want))
        for line, (n, q) in zip(got, want):
            assert abs(line[2] - q) < 1e-9 and sum(v * v for v in line[1]) == n
    assert t.ringName([l for l in lines if l[0] == 'Al'][0]) == 'Al 111'
    assert all(t.qMin <= l[2] <= t.qMax for l in lines)
    text = t.report.toPlainText()
    q111 = 2.0 * np.pi * np.sqrt(3) / UB.RING_MATERIALS['aluminium']
    two = np.degrees(2.0 * np.arcsin(q111 / (2.0 * t.Ki)))
    assert 'Al 111' in text and 'Cu 111' in text and '%.4f 1/AA  2theta %.2f deg' % (q111, two) in text
    names = [a.get_text() for a in t.canvas.figure.axes[0].texts]
    assert 'Al 111' in names and 'Cu 200' in names


def test_ring_circles_are_drawn_on_the_map_without_changing_the_view_and_off_restores_everything():
    win = ringWindow()
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    ax = lambda: t.canvas.figure.axes[0]
    count = [0]
    original = t._search
    t._search = lambda *a, **k: count.__setitem__(0, count[0] + 1) or original(*a, **k)
    before = (t.report.toPlainText(), len(ax().lines), len(ax().texts), ax().get_xlim(), ax().get_ylim())
    t.alRings.setChecked(True)
    radii = []
    for line in ax().lines:
        x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
        r = np.hypot(x, y)
        if len(r) == 361 and np.ptp(r) < 1e-9 and line.get_linestyle() == '--':
            radii.append(r[0])
    want = [l[2] for l in t.ringLines()]
    assert len(want) >= 3 and all(any(abs(r - q) < 1e-9 for r in radii) for q in want)
    assert ax().get_xlim() == before[3] and ax().get_ylim() == before[4]
    t.alRings.setChecked(False)
    after = (t.report.toPlainText(), len(ax().lines), len(ax().texts), ax().get_xlim(), ax().get_ylim())
    assert after == before and count[0] == 0                          # no search on toggling
    assert 'powder' not in t.report.toPlainText()


def test_rings_in_the_a3_view_and_reflections_near_a_line_are_marked_in_the_list():
    from DMCpyZEBRA import UB
    a = UB.RING_MATERIALS['aluminium']
    win = ringWindow(cell=[a, a, a, 90.0, 90.0, 90.0], view=1)
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    t.alRings.setChecked(True)
    axis = t.canvas.figure.axes[0]
    heights = sorted(float(l.get_ydata()[0]) for l in axis.lines if len(l.get_ydata()) == 2 and l.get_ydata()[0] == l.get_ydata()[1])
    for l in t.ringLines():
        assert any(abs(h - l[2]) < 1e-9 for h in heights)
    rows = {}
    for row in t.report.toPlainText().splitlines():
        m = re.match(r'(-?\d+ -?\d+ -?\d+)\s+([\d.]+)\s.*?(powder: (.*))?$', row)
        if m and 'powder' not in row[:5]:
            rows[tuple(int(v) for v in m.group(1).split())] = (float(m.group(2)), m.group(4))
    near = 0
    for r in t.reflections:
        key = (r['H'], r['K'], r['L'])
        if key not in rows:
            continue
        expected = [t.ringName(l) for l in t.ringLines() if abs(r['q'] - l[2]) <= 0.05]
        got = rows[key][1]
        assert (got.split(', ') if got else []) == expected, (key, got, expected)
        near += bool(expected)
    assert near > 0 and any(g and 'Al 111' in g for _q, g in rows.values())


def test_rings_work_with_the_ub_of_the_data_mode_and_files():
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    t = win.plannerTab
    t.alRings.setChecked(True)
    with boxes() as (complaints, asked):
        quiet(t.compute)
    # the files' wavelength reaches |Q| 2.58 only: below the first Al line, so nothing to draw or list
    assert complaints == [] and t.orientCombo.currentIndex() == 0 and t.wavelengthSource == 'from the file'
    assert t.ringLines() == [] and 'powder' not in t.report.toPlainText()
    t.wavelengthEdit.setText('2.4586')
    with boxes() as (complaints, asked):
        quiet(t.compute)
    assert complaints == [] and t.orientCombo.currentIndex() == 0 and t.ringLines()
    assert 'powder lines' in t.report.toPlainText()


# --------------------------------------------------------------------------- #
#  5. the red cross of the 3D viewer
# --------------------------------------------------------------------------- #

class Click(object):
    def __init__(self, x, y, axes):
        self.xdata, self.ydata, self.inaxes = x, y, axes


def viewerWindow():
    win = window(True)
    if win is None:
        return None
    tab = win.viewerTab
    tab.spaceCombo.setCurrentText('Q (1/AA)')
    for w, v in ((tab.dqx, 0.03), (tab.dqy, 0.03), (tab.dqz, 0.06)):
        w.setValue(v)
    quiet(tab.rebuild)
    _cache['app'].processEvents()
    assert tab.viewer is not None and not tab.rlu()
    return win


def pick(tab, q):
    tab.pickButton.setChecked(True)
    tab._clicked(Click(q[0], q[1], tab.viewer.ax))
    assert tab._marker is not None and not tab.pickButton.isChecked()


PEAK = np.array([-1.41187, 1.01862, -0.00544])


def test_the_cross_goes_when_the_pick_is_used_or_cancelled():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    with boxes() as (complaints, asked):
        for which in (1, 2):
            pick(tab, PEAK)
            tab.alignHKLEdit.setText('1 1 0')
            tab.sendToUB(which)
            assert tab._marker is None, 'send %d' % which
        pick(tab, PEAK)
        tab.addToPeaks()
        assert tab._marker is None and complaints == []
        pick(tab, PEAK)
        tab.pickButton.setChecked(True)                               # arm again, then cancel: button off
        tab.pickButton.setChecked(False)
        assert tab._marker is None
        pick(tab, PEAK)
        tab.pickButton.setChecked(True)
        QTest.keyClick(tab, gui().QtCore.Qt.Key_Escape)
        assert not tab.pickButton.isChecked() and tab._marker is None
        pick(tab, PEAK)
        assert tab._marker is not None                                # a pick alone keeps its cross
    tab.discard()


def test_the_cross_is_drawn_only_inside_the_plotted_range_and_only_in_q_space():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    tab.qEdit.setText('-1.0 1.0 0.0')
    tab.qEdit.editingFinished.emit()
    assert tab._marker is not None
    tab.qEdit.setText('50 50 0')
    tab.qEdit.editingFinished.emit()
    assert tab._marker is None
    tab.qEdit.setText('-1.0 1.0 0.0')
    tab.qEdit.editingFinished.emit()
    assert tab._marker is not None
    tab.spaceCombo.setCurrentText('HKL')                              # built in Q, combo moved: judged by what was built
    tab.qEdit.setText('-1.0 1.0 0.0')
    tab.qEdit.editingFinished.emit()
    assert tab._marker is not None
    with boxes() as (complaints, asked):
        tab.pickButton.setChecked(True)
        assert tab.pickButton.isChecked() and complaints == []
        tab._clicked(Click(PEAK[0], PEAK[1], tab.viewer.ax))
        assert tab._marker is not None and not tab.pickButton.isChecked()
    tab.discard()


def test_built_in_hkl_the_combo_moved_to_q_still_refuses_to_pick_and_draws_no_cross():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    with boxes() as (complaints, asked):
        quiet(win.sampleTab.applyUB)
        assert win.sampleTab.ubApplied
        tab.spaceCombo.setCurrentText('HKL')
        quiet(tab.rebuild)
        assert tab.viewer is not None and tab.rlu() and complaints == []
        tab.spaceCombo.setCurrentText('Q (1/AA)')
        tab.pickButton.setChecked(True)
        assert not tab.pickButton.isChecked() and len(complaints) == 1
        tab.qEdit.setText('-1.0 1.0 0.0')
        tab.qEdit.editingFinished.emit()
        assert tab._marker is None
    tab.discard()


def test_editing_finished_without_a_change_draws_nothing_and_a_click_on_no_data_picks_nothing():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    pick(tab, PEAK)
    tab._clearMarker()
    tab.qEdit.editingFinished.emit()
    assert tab._marker is None
    tab.qEdit.setText(tab.qEdit.text() + ' ')
    tab.qEdit.editingFinished.emit()
    assert tab._marker is not None                                    # a changed text does draw
    tab._clearMarker()
    # a bin without data: found from the viewer's own mask
    v = tab.viewer
    idz = int(v.value)
    mask = np.ma.getmaskarray(v.masked_array[:, :, idz])
    assert mask.any(), 'the slice has masked bins'
    ix, iy = [int(i) for i in np.argwhere(mask)[len(np.argwhere(mask)) // 2]]
    xEdges, yEdges = v.X[:, 0, idz], v.Y[0, :, idz]                   # the bin edges as drawn
    x, y = 0.5 * (xEdges[ix] + xEdges[ix + 1]), 0.5 * (yEdges[iy] + yEdges[iy + 1])
    messages = []
    tab.statusMessage.connect(messages.append)
    tab.qEdit.setText('')
    tab.pickButton.setChecked(True)
    tab._clicked(Click(x, y, v.ax))
    assert tab.qEdit.text() == '' and tab._marker is None and tab.pickButton.isChecked()
    assert messages and 'no data' in messages[-1]
    tab.pickButton.setChecked(False)
    tab.discard()


# --------------------------------------------------------------------------- #
#  6. the second round
# --------------------------------------------------------------------------- #

def test_the_vectors_come_from_the_sample_tabs_boxes_then_the_ones_in_use_then_the_reflections():
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    s, t = win.sampleTab, win.plannerTab
    t.orientCombo.setCurrentIndex(1)
    assert t.p1Edit.text() == HKL1 and t.p2Edit.text() == HKL2        # nothing anywhere: the reflections
    with boxes() as (complaints, asked):
        quiet(s.applyUB)                                                # empty boxes: the planner takes the vectors in use
        use = s.projectionInUse()
        assert use is not None
        want = [' '.join('%g' % round(float(v), 4) for v in vec) for vec in use]
        assert [t.p1Edit.text(), t.p2Edit.text()] == want
        s.p1Edit.setText('')
        s.p2Edit.setText('')
        s.projection = None
        quiet(win.ubTab.findPeaks)
        quiet(win.ubTab.autoIndex)                                      # index without a seed, boxes empty
        assert s.ubSource.startswith('indexed without a seed'), complaints[-1:]
        P = np.asarray(s.projection, dtype=float)
        got = np.array([[float(v) for v in t.p1Edit.text().split()], [float(v) for v in t.p2Edit.text().split()]])
        assert np.allclose(got, P, atol=1e-3) and t.follow
        import tempfile                                                 # load a UB saved with other vectors, boxes empty
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        with tempfile.TemporaryDirectory() as folder_:
            path = os.path.join(folder_, 'ub.json')
            win.saveUB(path)
            s.p1Edit.setText('')
            s.p2Edit.setText('')
            s.projection = None
            quiet(win.loadUB, path)
        assert s.projection == ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0])
        assert t.p1Edit.text() == '0 0 1' and t.p2Edit.text() == '1 1 0' and t.follow


def test_boxes_changed_after_a_typed_compute_say_so_at_the_top_of_the_report_and_in_the_status_line():
    win = ringWindow()
    if win is None:
        return skip('no Qt binding')
    t, s = win.plannerTab, win.sampleTab
    said = []
    t.statusMessage.connect(said.append)
    reflections, lines = t.reflections, len(t.canvas.figure.axes[0].lines)
    report = t.report.toPlainText()
    assert 'the boxes changed' not in report and not t.isStale()
    s.setUnitCell(OTHER)                                               # a fill, not typing
    assert t.isStale() and t.follow
    first = t.report.toPlainText().splitlines()[0]
    assert 'the boxes changed since Compute' in first
    assert any('the boxes changed since Compute' in m for m in said)
    assert t.reflections is reflections and len(t.canvas.figure.axes[0].lines) == lines      # the map stays
    s.setUnitCell(CELL)
    assert not t.isStale() and t.report.toPlainText() == report
    t.wavelengthEdit.setText('2.0')
    assert t.isStale() and 'the boxes changed' in t.report.toPlainText().splitlines()[0]
    t.wavelengthEdit.setText('2.4586')
    assert not t.isStale()
    t.a3Shift.setValue(5.0)
    assert t.isStale()
    with boxes():
        quiet(t.compute)
    assert not t.isStale() and 'the boxes changed' not in t.report.toPlainText()


def test_the_wavelength_hint_and_the_button_ask_for_the_same_file_as_compute_and_the_box_is_wide_enough():
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    t = win.plannerTab
    t.orientCombo.setCurrentIndex(1)                                   # the button lives in the typed box
    df = win.ds[0]
    hint = t.wavelengthEdit.placeholderText()
    metrics = t.wavelengthEdit.fontMetrics()
    assert hint.endswith('from the file')
    assert t.wavelengthEdit.minimumWidth() >= metrics.horizontalAdvance(hint) + 8
    saved = df.fileType
    try:
        df.fileType = 'powder'                                         # compute and the typed mode refuse this file
        t.reset()
        assert t.wavelengthEdit.placeholderText() == 'type it' and t.usableFile() is None
        t.wavelengthEdit.setText('2.5')
        t.fromSampleButton.click()
        assert t.wavelengthEdit.text() == '2.5'                        # no usable file: nothing to fall back on
    finally:
        df.fileType = saved
    t.reset()
    assert t.wavelengthEdit.placeholderText() == hint
    t.fromSampleButton.click()
    assert t.wavelengthEdit.text() == ''


def test_the_ring_block_follows_the_plane_line_and_the_work_is_done_once_per_compute_and_tick():
    from DMCpyZEBRA import UB
    win = ringWindow()
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    calls = []
    original = UB.powderRings
    UB.powderRings = lambda *a, **k: calls.append(1) or original(*a, **k)
    try:
        t.alRings.setChecked(True)
        assert len(calls) == 1
        for v in (10.0, 20.0, 30.0, 40.0):
            t.a3Stop.setValue(v)
        t.viewCombo.setCurrentIndex(1)
        t.viewCombo.setCurrentIndex(0)
        assert len(calls) == 1                                         # A3 steps and view changes reuse it
        t.cuRings.setChecked(True)
        assert len(calls) == 3
    finally:
        UB.powderRings = original
    lines = t.report.toPlainText().splitlines()
    plane = [i for i, l in enumerate(lines) if 'of the plane' in l]
    powder = [i for i, l in enumerate(lines) if l.startswith('powder lines')]
    assert plane and powder and powder[0] == plane[0] + 1


def test_ring_labels_do_not_touch_the_index_labels_or_each_other():
    win = ringWindow()
    if win is None:
        return skip('no Qt binding')
    t = win.plannerTab
    t.alRings.setChecked(True)
    t.cuRings.setChecked(True)
    t.canvas.canvas.draw()
    renderer = t.canvas.canvas.get_renderer()
    texts = t.canvas.figure.axes[0].texts
    rings = [a for a in texts if a.get_text().startswith(('Al ', 'Cu '))]
    index = [a for a in texts if not a.get_text().startswith(('Al ', 'Cu '))]
    assert len(rings) >= 4 and len(index) > 20
    for a in rings:
        box = a.get_window_extent(renderer)
        assert not any(box.overlaps(b.get_window_extent(renderer)) for b in index), a.get_text()
    for i, a in enumerate(rings):
        assert not any(a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)) for b in rings[i + 1:]), a.get_text()


def test_a_click_outside_the_main_axes_or_with_zoom_on_or_outside_the_volume_picks_nothing():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    v = tab.viewer
    messages = []
    tab.statusMessage.connect(messages.append)
    tab.pickButton.setChecked(True)
    others = [v.Energy_slider.ax] + [a for a in v.ax.get_figure().axes if a is not v.ax][:3]
    for axes in others:
        tab._clicked(Click(PEAK[0], PEAK[1], axes))                    # a good place, but not the main axes
        assert tab._marker is None and tab.pickButton.isChecked() and tab.qEdit.text() == '', axes
    tab.toolbar.zoom()
    tab._clicked(Click(PEAK[0], PEAK[1], v.ax))
    assert tab._marker is None and tab.pickButton.isChecked()
    tab.toolbar.zoom()
    tab.toolbar.pan()
    tab._clicked(Click(PEAK[0], PEAK[1], v.ax))
    assert tab._marker is None and tab.pickButton.isChecked()
    tab.toolbar.pan()
    tab._clicked(Click(1000.0, 0.0, v.ax))
    assert tab._marker is None and tab.pickButton.isChecked() and 'outside' in messages[-1]
    tab._clicked(Click(PEAK[0], PEAK[1], v.ax))                       # and a good click still works
    assert tab._marker is not None and not tab.pickButton.isChecked()
    tab.discard()


def test_the_cross_belongs_to_its_slice_and_axis():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    pick(tab, PEAK)
    v = tab.viewer
    here = int(v.value)
    v.Energy_slider.set_val(here + 4)                                  # another slice: the cross is not there
    assert tab._marker is None
    v.Energy_slider.set_val(here)
    assert tab._marker is not None
    v.changeAxis(0)                                                    # another axis (as the 0/1/2 keys do)
    tab._drawMarker()
    assert tab._marker is None
    tab.discard()


def test_a_rebuild_does_not_draw_the_cross_again():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    pick(tab, PEAK)
    quiet(tab.rebuild)
    assert tab._marker is None and tab.qEdit.text() != ''             # the text stays, the mark does not
    tab.discard()


def test_escape_takes_the_cross_away_also_when_the_pick_is_not_armed():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    pick(tab, PEAK)
    assert not tab.pickButton.isChecked() and tab._marker is not None
    QTest.keyClick(tab, gui().QtCore.Qt.Key_Escape)
    assert tab._marker is None
    tab.discard()


# --------------------------------------------------------------------------- #
#  7. the last three cures
# --------------------------------------------------------------------------- #

def test_apply_refined_and_the_nominal_compute_take_the_vectors_in_use_before_the_reflections():
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    s, t = win.sampleTab, win.plannerTab
    with boxes() as (complaints, asked):
        # nominal compute (no UB): vectors kept on the Sample tab, boxes empty
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        s.p1Edit.setText('')
        s.p2Edit.setText('')
        assert not s.ubApplied and s.projectionInUse() is not None
        quiet(t.compute)
        assert complaints == [] and t.nominal
        assert np.allclose(t.nominalPlane[0], [0, 0, 1]) and np.allclose(t.nominalPlane[1], [1, 1, 0])
        # Apply refined with empty boxes
        quiet(s.applyUB)
        s.p1Edit.setText('0 0 1')
        s.p2Edit.setText('1 1 0')
        s.setProjection()
        s.p1Edit.setText('')
        s.p2Edit.setText('')
        sample = win.ds[0].sample
        win.ubTab.refined = {'ub': np.array(sample.UB, dtype=float), 'cell': list(CELL), 'count': 2, 'fit': {'rms': 0.0}}
        win.ubTab.refinedK = None
        quiet(win.ubTab.applyRefined)
        assert complaints == [] and s.projection == ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0]), (complaints, s.projection)


def dmc_shortest(v):
    return gui().shortest(v)


def test_a_non_typed_compute_forgets_the_snapshot_and_a_box_change_then_says_nothing():
    win = window(True)
    if win is None:
        return skip('no tutorial scans')
    t = win.plannerTab
    t.orientCombo.setCurrentIndex(1)
    t.wavelengthEdit.setText('2.4586')
    with boxes():
        quiet(t.compute)
    assert t.typed
    said = []
    t.statusMessage.connect(said.append)
    t.a3Shift.setValue(5.0)                                            # stale after the typed compute
    assert t._wasStale and t.isStale()
    t.orientCombo.setCurrentIndex(0)
    with boxes():
        quiet(t.compute)                                               # the nominal compute with the UB mode
    assert not t.typed and t._snapshot is None and t._wasStale is False
    report, n = t.report.toPlainText(), len(said)
    t.a3Shift.setValue(7.0)
    assert t.report.toPlainText() == report and len(said) == n and t._wasStale is False


def test_the_viewer_position_follows_the_space_the_viewer_was_built_in_not_the_combo():
    win = viewerWindow()
    if win is None:
        return skip('no tutorial scans')
    tab = win.viewerTab
    with boxes():
        quiet(win.sampleTab.applyUB)
    crystal = win.ds[0].sample
    rot = np.asarray(crystal.ROT, dtype=float)
    assert not np.allclose(rot, np.eye(3))                             # so that a rotation would show
    q = np.array([1.0, 2.0, 0.5])
    tab.spaceCombo.setCurrentText('HKL')                               # built in Q: the position stays Q
    assert np.allclose(tab.viewerPosition(q, crystal), q)
    tab.discard()
