# SPDX-License-Identifier: MPL-2.0
"""Collect peaks in the 3D viewer: click on the slice, measure, index, send to the UB tab and Integrate.

Offscreen, tutorial scans (skipped without them).  The clicks are real matplotlib mouse events through the canvas.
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

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GuiProjection import window, boxes, quiet, skip, _cache  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

_state = {}


def setup(hkl_space=False):
    """Window with the UB applied, the viewer built in Q or HKL, and three measured reflections as the truth."""
    win = window(True)
    if win is None:
        return None
    with boxes():
        quiet(win.sampleTab.applyUB)
    ub = win.ubTab
    if 'truth' not in _state:
        quiet(ub.predictReflections)
        quiet(ub.measurePositions)
        found = sorted((p for p in ub.peaks if p['state'] == 'found' and p['kind'] == 'main'), key=lambda p: -p['snr'])
        pairs = [(np.linalg.norm(np.array(a['q']) - b['q']), a, b) for i, a in enumerate(found[:40]) for b in found[:40][i + 1:]
                 if max(a['snr'], b['snr']) < 3 * min(a['snr'], b['snr'])]
        _, a, b = min(pairs, key=lambda t: t[0])
        _state['pairStrong'] = int(a['snr'] < b['snr'])
        _state['pair'] = [(list(p['hkl']), np.array(p['q'])) for p in (a, b)]
        _state['truth'] = [(list(p['hkl']), np.array(p['q'])) for p in found[:3]]
    ub.peaks = []
    ub._undo = []
    ub._fillPeakTable()
    tab = win.viewerTab
    tab.spaceCombo.setCurrentText('HKL' if hkl_space else 'Q (1/AA)')
    for w, v in ((tab.dqx, 0.03), (tab.dqy, 0.03), (tab.dqz, 0.06)):
        w.setValue(v)
    quiet(tab.rebuild)
    _cache['app'].processEvents()
    assert tab.viewer is not None and tab._builtRlu() == hkl_space
    return win


def click(tab, q, off=(0.0, 0.0, 0.0)):
    """A real left click on the slice that holds Q (+ an offset in the viewer's coordinates)."""
    pos = tab.viewerPosition(q, tab.main.ds[0].sample) + np.asarray(off)
    edges = np.asarray(tab.viewer.Z[0, 0], dtype=float)
    tab.viewer.setPlane(int(np.argmin(np.abs(0.5 * (edges[1:] + edges[:-1]) - pos[2]))))
    ax = tab.viewer.ax
    canvas = ax.get_figure().canvas
    canvas.draw()
    x, y = ax.transData.transform((pos[0], pos[1]))
    canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', canvas, x, y, button=1))
    _cache['app'].processEvents()


def rows(win):
    return [p for p in win.ubTab.peaks if p.get('clicked')]


def test_three_peaks_collected_in_q_and_in_hkl_have_the_same_centres_and_the_right_index():
    centres = []
    for hkl_space in (False, True):
        win = setup(hkl_space)
        if win is None:
            return skip('no tutorial scans')
        tab = win.viewerTab
        tab.collectButton.setChecked(True)
        for hkl, q in _state['truth']:
            click(tab, q)
        got = rows(win)
        assert len(got) == 3 and all(p['method'] == 'clicked' and p['state'] == 'found' and p['status'] == 'accepted'
                                     for p in got)
        assert [list(p['hkl']) for p in got] == [h for h, _ in _state['truth']]
        centres.append(np.array([p['q'] for p in got]))
        assert np.allclose(centres[-1], [q for _, q in _state['truth']], atol=0.03)
        tab.collectButton.setChecked(False)
    assert np.allclose(centres[0], centres[1], atol=0.03)


def test_a_click_off_the_peak_finds_the_same_centre_and_a_click_on_nothing_adds_nothing():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, (hkl, q) = win.viewerTab, _state['truth'][0]
    tab.collectButton.setChecked(True)
    click(tab, q, (0.05, 0.0, 0.0))
    first = rows(win)
    assert len(first) == 1 and np.allclose(first[0]['q'], q, atol=0.03)
    win.ubTab.peaks = []
    win.ubTab._fillPeakTable()
    click(tab, q, (0.0, 0.05, 0.0))
    assert np.allclose(rows(win)[0]['q'], first[0]['q'], atol=0.03)
    win.ubTab.peaks = []
    win.ubTab._fillPeakTable()
    messages = []
    tab.statusMessage.connect(messages.append)
    click(tab, q, (0.4, 0.3, 0.0))                       # data, but no peak
    assert win.ubTab.peaks == [] and len(tab._missed) == 1 and 'not found' in messages[-1]


def test_a_click_on_a_row_already_there_measures_it_again_and_undo_gives_the_row_back():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, ub, (hkl, q) = win.viewerTab, win.ubTab, _state['truth'][0]
    quiet(ub.predictReflections)
    before = len(ub.peaks)
    row = next(p for p in ub.peaks if list(p['hkl']) == hkl)
    assert row['state'] == 'predicted' and row['status'] == 'rejected'
    tab.collectButton.setChecked(True)
    click(tab, q, (0.03, 0.0, 0.0))
    assert len(ub.peaks) == before and row['state'] == 'found' and row['status'] == 'accepted' and row['clicked']
    click(tab, q)                                         # again: still the same row
    assert len(ub.peaks) == before
    tab.undoButton.click()
    tab.undoButton.click()
    assert row['state'] == 'predicted' and row['status'] == 'rejected' and not row.get('clicked')
    other = next(p for p in ub.peaks if list(p['hkl']) == _state['truth'][1][0])
    click(tab, _state['truth'][1][1])                     # another predicted row: measured again, not added
    assert len(ub.peaks) == before and other['state'] == 'found'
    tab.undoButton.click()
    assert len(ub.peaks) == before and other['state'] == 'predicted'


def test_predict_after_collecting_keeps_the_clicked_rows_and_adds_no_second_row():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, ub = win.viewerTab, win.ubTab
    tab.collectButton.setChecked(True)
    for hkl, q in _state['truth']:
        click(tab, q)
    quiet(ub.predictReflections)
    for hkl, q in _state['truth']:
        same = [p for p in ub.peaks if p.get('hkl') is not None and list(p['hkl']) == hkl]
        assert len(same) == 1 and same[0]['clicked']


def test_clicked_rows_go_into_the_refinement_and_a_row_without_index_does_not():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, ub = win.viewerTab, win.ubTab
    tab.collectButton.setChecked(True)
    for hkl, q in _state['truth']:
        click(tab, q)
    ub.peaks.append(dict(ub.peaks[0], hkl=None, residual=None, status='new'))      # no index
    ub._fillPeakTable()
    with boxes() as (complaints, asked):
        quiet(ub.refineUB)
    assert complaints == [] and ub.refined is not None
    assert sum(p.get('residual') is not None for p in rows(win)) == 3


def test_the_two_boxes_in_the_viewer_are_the_same_values_as_on_the_ub_tab_and_escape_ends_collecting():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, ub = win.viewerTab, win.ubTab
    ub.radius.setValue(0.2)
    ub.minSN.setValue(9.0)
    tab.collectSettings.click()
    assert ub.settingsDialog.isVisible() and ub.settingsDialog.isAncestorOf(ub.radius)
    ub.settingsDialog.hide()
    tab.collectButton.setChecked(True)
    tab.pickButton.setChecked(True)
    assert not tab.collectButton.isChecked()
    tab.collectButton.setChecked(True)
    assert not tab.pickButton.isChecked()
    tab._escape()
    assert not tab.collectButton.isChecked()


def rotated(win, degrees):
    sample = win.ds[0].sample
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    sample.UB = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.asarray(sample.UB, dtype=float)


def test_with_a_rough_ub_each_click_gives_its_own_hkl_and_q_even_when_a_neighbours_prediction_is_nearer():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, ub = win.viewerTab, win.ubTab
    rotated(win, 1.5)
    quiet(ub.predictReflections)
    n = len(ub.peaks)
    tab.collectButton.setChecked(True)
    for hkl, q in _state['truth']:
        click(tab, q)
    got = rows(win)
    assert len(got) == 3 and len(ub.peaks) == n
    for hkl, q in _state['truth']:
        same = [p for p in got if list(p['hkl']) == hkl]
        assert len(same) == 1 and np.allclose(same[0]['q'], q, atol=0.03)


def test_two_spots_closer_than_the_radius_give_two_rows_with_their_own_hkl_and_q():
    win = setup()
    if win is None:
        return skip('no tutorial scans')
    tab, ub = win.viewerTab, win.ubTab
    (h1, q1), (h2, q2) = _state['pair']          # the stronger first: the first click has no neighbour to share with
    if _state['pairStrong'] == 1:
        (h1, q1), (h2, q2) = (h2, q2), (h1, q1)
    ub.radius.setValue(1.02 * float(np.linalg.norm(q1 - q2)))     # each sphere holds the other spot
    tab.collectButton.setChecked(True)
    click(tab, q1)
    click(tab, q2)
    got = rows(win)
    assert len(got) == 2 and sorted(list(p['hkl']) for p in got) == sorted([h1, h2])
    by = {tuple(p['hkl']): p['q'] for p in got}
    assert np.allclose(by[tuple(h1)], q1, atol=0.12) and np.allclose(by[tuple(h2)], q2, atol=0.12)
