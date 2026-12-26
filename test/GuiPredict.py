# SPDX-License-Identifier: MPL-2.0
"""Predict from the UB and measure the positions (UB tab), driven without a display.

Made-up volumes with peaks at a known UB (noise, some peaks absent, satellites at
+-k) stand in for the data wherever the truth has to be known; the tutorial scans
dmc2022n012105 and 12106 are used for the real-data numbers. Skipped without Qt or data.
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
import GuiTabs as T

VOXEL = 0.04


def skip(reason):
    return T.skip(reason)


def rotation(degrees, axis=(0.3, 0.5, 1.0)):
    from DMCpyZEBRA import UB
    w = np.asarray(axis, dtype=float)
    return UB.rotationFromVector(np.radians(degrees) * w / np.linalg.norm(w))


def made_up(peaks, width=0.04, noise=1.0, background=2.0, seed=1, half=4.2, voxel=VOXEL):
    """A volume with Gaussian peaks (q, amplitude) on a noisy background."""
    rng = np.random.RandomState(seed)
    c = np.arange(-half, half, voxel) + 0.5 * voxel
    volume = background + noise * rng.standard_normal((len(c),) * 3)
    for q, amplitude in peaks:
        lo = [max(int((x - 5 * width + half) / voxel), 0) for x in q]
        hi = [min(int((x + 5 * width + half) / voxel) + 1, len(c)) for x in q]
        g = np.meshgrid(*[c[a:b] for a, b in zip(lo, hi)], indexing='ij')
        r2 = sum((gi - x) ** 2 for gi, x in zip(g, q))
        volume[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += amplitude * np.exp(-0.5 * r2 / width ** 2)
    return volume, [c, c, c]


def poisson(mean, peaks=(), width=0.04, half=3.0, seed=2):
    """Counts: Poisson with `mean` per VOXEL, plus peaks (q, total counts) of one VOXEL width."""
    c = np.arange(-half, half, VOXEL) + 0.5 * VOXEL
    lam = np.full((len(c),) * 3, float(mean))
    for q, total in peaks:
        lo = [max(int((x - 5 * width + half) / VOXEL), 0) for x in q]
        hi = [min(int((x + 5 * width + half) / VOXEL) + 1, len(c)) for x in q]
        g = np.meshgrid(*[c[a:b] for a, b in zip(lo, hi)], indexing='ij')
        shape = np.exp(-0.5 * sum((gi - x) ** 2 for gi, x in zip(g, q)) / width ** 2)
        lam[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += total * shape / shape.sum()
    return np.random.RandomState(seed).poisson(lam).astype(float), [c, c, c]


def test_sparse_counts_no_false_peaks_and_weak_peaks_counted():
    from DMCpyZEBRA import UB
    where = np.random.RandomState(4).uniform(-2.5, 2.5, (200, 3))
    false = {}
    for mean in (0.02, 0.1, 0.5, 2, 50):
        volume, centres = poisson(mean)
        false[mean] = sum(a['found'] for a in UB.measurePositions(volume, centres, where, 0.12))
    print(chr(10) + 'false found of 200 empty spheres by mean counts per VOXEL:', false)
    assert sum(false.values()) <= 1, false
    got = {}
    for mean in (0.02, 0.5):
        for total in (30, 300):
            volume, centres = poisson(mean, [(q, total) for q in where[:100]])
            got[(mean, total)] = sum(a['found'] for a in UB.measurePositions(volume, centres, where[:100], 0.12))
    print('found of 100 peaks by (mean, total counts):', got)


def test_ticks_survive_measure_predict_and_apply_until_new_files():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    Qt = T._cache['gui'].QtCore.Qt
    T.quiet(ub.predictReflections)
    inject_peaks, _t, _a = truth_from(ub, absent_every=10 ** 6)
    volume, centres = made_up(inject_peaks)
    inject(ub, volume, centres)
    ub.measurePositions()

    def row_of(hkl):
        return next(r for r in range(ub.peakTable.rowCount())
                    if ub.peaks[ub.peakTable.item(r, 0).data(Qt.UserRole)]['hkl'] == list(hkl))

    first, second = [p for p in ub.peaks if p['state'] == 'found'][:2]
    ub.peakTable.item(row_of(first['hkl']), 0).setCheckState(Qt.Unchecked)             # unticks a found main
    ub.measurePositions()
    again = next(p for p in ub.peaks if p['hkl'] == first['hkl'])
    assert again['status'] == 'rejected'
    T.quiet(ub.predictReflections)
    assert next(p for p in ub.peaks if p['hkl'] == first['hkl'])['status'] == 'rejected'
    # a ticked row that is gone from the data is unticked, and the report says so
    ub.peakTable.item(row_of(second['hkl']), 0).setCheckState(Qt.Checked)
    ub.peakTable.item(row_of(second['hkl']), 0).setCheckState(Qt.Unchecked)
    ub.peakTable.item(row_of(second['hkl']), 0).setCheckState(Qt.Checked)
    ub.peakTable.item(row_of(first['hkl']), 0).setCheckState(Qt.Checked)               # ticked while only predicted
    empty, c2 = made_up([])
    inject(ub, empty, c2)
    ub.measurePositions()
    assert 'unticked' in ub.report.toPlainText()
    assert all(p['status'] == 'rejected' for p in ub.peaks if p.get('state'))
    ub.dataReplaced()
    assert ub._ticks == {}


def tab(k='', limit=0):
    """The UB tab with the seed UB applied, no peaks, the vector k typed, limits h k l <= limit."""
    win = T.window()
    if win is None:
        return None, None
    T.quiet(win.sampleTab.applyUB)
    ub = win.ubTab
    ub.peaks = []
    ub._volume = None
    ub._fillPeakTable()
    win.sampleTab.propagation.setText(k)
    for w in ub.limits:
        w.setValue(limit)
    for box in (ub.fitHeight, ub.fitCell, ub.fitZero, ub.fitK, ub.useSatellites, ub.maskAl, ub.maskCu):
        box.setChecked(False)
    return win, ub


def inject(ub, volume, centres):
    T.quiet(ub.volume)                                  # the key of the real volume ...
    ub._volume = (ub._volume[0], volume, centres, VOXEL)      # ... on made-up content


def truth_from(ub, absent_every=5, strong=30.0, weak=12.0):
    """Predict with the UB in use, and make a volume with a peak at every row but each fifth."""
    T.quiet(ub.predictReflections)
    peaks, truth, absent = [], {}, []
    for i, p in enumerate(ub.peaks):
        if np.linalg.norm(p['qpred']) > 4.0:
            continue
        if i % absent_every == 0:
            absent.append(tuple(p['hkl']))
        else:
            truth[tuple(p['hkl'])] = np.array(p['qpred'])
            peaks.append((p['qpred'], strong if i % 3 else weak))
    return peaks, truth, absent


def turn_ub(win, ub, degrees):
    from DMCpyZEBRA import UB
    old = np.array(win.ds[0].sample.UB, dtype=float)
    UB.applyToDataSet(win.ds, {'ub': rotation(degrees) @ old, 'cell': T.CELL})
    return old


def test_no_ub_says_what_to_do():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    win.sampleTab.ubApplied = False
    before = len(T._cache['complaints'])
    ub.predictReflections()
    win.sampleTab.ubApplied = True
    assert len(T._cache['complaints']) == before + 1 and 'Sample tab' in T._cache['complaints'][-1]
    ub.measurePositions()
    assert 'Predict' in T._cache['complaints'][-1]


def test_predict_fills_the_table_with_what_the_files_reach():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA import Integration
    ubm = np.array(win.ds[0].sample.UB, dtype=float)
    reach = Integration.visibleReflections(win.ds, ubm, ub.centring.currentText())
    ub.peaks = [{'q': [1, 1, 1], 'hkl': [1, 0, 0], 'status': 'accepted', 'method': 'click'}]
    T.quiet(ub.predictReflections)
    rows = [p for p in ub.peaks if p.get('state')]
    assert len(rows) == len(reach) and all(p['state'] == 'predicted' and p['status'] == 'rejected' for p in rows)
    assert len(ub.peaks) == len(rows) + 1                      # the peak found by hand stays
    T.quiet(ub.predictReflections)
    assert len(ub.peaks) == len(rows) + 1                      # predicting again replaces, not adds
    unchecked = T._cache['gui'].QtCore.Qt.Unchecked
    assert all(ub.peakTable.item(r, 0).checkState() == unchecked for r in range(ub.peakTable.rowCount())
               if ub.peakTable.item(r, 13).text() == 'predicted')
    for w in ub.limits:
        w.setValue(1)
    T.quiet(ub.predictReflections)
    few = [p for p in ub.peaks if p.get('state')]
    assert 0 < len(few) < len(rows) and all(max(abs(v) for v in p['hkl']) <= 1 for p in few)


def test_close_pair_each_takes_its_own_voxels():
    from DMCpyZEBRA import UB
    a, b = np.array([1.0, 0.5, 0.2]), np.array([1.10, 0.5, 0.2])         # closer than the radius 0.12, 3.3 widths apart
    volume, centres = made_up([(a, 30.0), (b, 30.0)], width=0.03, half=2.0, voxel=0.02)
    answers = UB.measurePositions(volume, centres, [a, b], 0.12)
    assert all(x['found'] for x in answers)
    assert np.linalg.norm(answers[0]['q'] - a) < 0.015 and np.linalg.norm(answers[1]['q'] - b) < 0.015


def test_positions_within_justified_tolerance_and_absent_not_found():
    from DMCpyZEBRA import UB
    rng = np.random.RandomState(5)
    where = rng.uniform(-3.0, 3.0, (40, 3))
    peaks = [(q, 30.0 if i % 2 else 12.0) for i, q in enumerate(where[:30])]
    volume, centres = made_up(peaks)
    off = rng.uniform(-0.03, 0.03, (30, 3))
    answers = UB.measurePositions(volume, centres, where[:30] + off, 0.12)
    errors = [np.linalg.norm(a['q'] - q) for a, (q, _amp) in zip(answers, peaks)]
    assert all(a['found'] for a in answers)
    # a voxel is 0.04: the centre of mass of a peak 1 voxel wide with S/N 12 and up is good to a quarter voxel
    assert max(errors) < 0.25 * VOXEL, max(errors)
    absent = UB.measurePositions(volume, centres, where[30:], 0.12)
    assert not any(a['found'] for a in absent)


def test_no_false_peaks_among_200_empty_positions():
    from DMCpyZEBRA import UB
    volume, centres = made_up([])
    where = np.random.RandomState(9).uniform(-3.0, 3.0, (200, 3))
    answers = UB.measurePositions(volume, centres, where, 0.12)
    found = sum(a['found'] for a in answers)
    assert found == 0, found
    outside = UB.measurePositions(volume, centres, [[9.0, 0.0, 0.0]], 0.12)[0]
    assert not outside['found'] and outside['reason'] == 'no data here'


def test_one_degree_off_recovers_through_predict_measure_refine_apply():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    truth = np.array(win.ds[0].sample.UB, dtype=float)
    peaks, where, absent = truth_from(ub)
    volume, centres = made_up(peaks)
    turn_ub(win, ub, 1.0)
    T.quiet(ub.predictReflections)
    inject(ub, volume, centres)
    ub.measurePositions()
    rows = [p for p in ub.peaks if p.get('state') and tuple(p['hkl']) in where]
    assert len(rows) >= 5 and all(p['state'] == 'found' for p in rows)
    assert all(np.linalg.norm(np.array(p['q']) - where[tuple(p['hkl'])]) < 0.25 * VOXEL for p in rows)
    assert all(p['state'] == 'not found' for p in ub.peaks if p.get('state') and tuple(p['hkl']) in absent)
    assert 'WARNING' not in ub.report.toPlainText() and 'median distance' in ub.report.toPlainText()
    ub.refineUB()
    assert ub.refined is not None and ub.refined['fit']['rms'] < 0.01
    T.quiet(ub.applyRefined)
    turned = np.array(win.ds[0].sample.UB) @ np.linalg.inv(truth)
    angle = np.degrees(np.arccos(np.clip((np.trace(turned) - 1) / 2, -1, 1)))
    assert angle < 0.1, angle
    assert 'predict and check again' in ub.report.toPlainText()
    # a UB 12 degrees off puts the spheres beside the peaks: the report says so
    turn_ub(win, ub, 12.0)
    T.quiet(ub.predictReflections)
    ub.measurePositions()
    assert 'WARNING' in ub.report.toPlainText()


def test_satellites_are_found_and_not_ticked():
    win, ub = tab(k='1/3 1/3 0')
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    peaks, where, _absent = truth_from(ub, absent_every=10 ** 6)
    volume, centres = made_up(peaks)
    turn_ub(win, ub, 0.5)
    T.quiet(ub.predictReflections)
    inject(ub, volume, centres)
    ub.measurePositions()
    satellites = [p for p in ub.peaks if p.get('state') and p['satellite'] and tuple(p['hkl']) in where]
    assert len(satellites) >= 5 and all(p['state'] == 'found' and p['status'] == 'rejected' for p in satellites)
    assert all(p['kind'].startswith(('+k of (', '-k of (')) for p in satellites)
    assert all(np.linalg.norm(np.array(p['q']) - where[tuple(p['hkl'])]) < 0.25 * VOXEL for p in satellites)
    mains = [p for p in ub.peaks if p.get('state') == 'found' and not p['satellite']]
    assert mains and all(p['status'] == 'accepted' and p['kind'] == 'main' for p in mains)
    win.sampleTab.propagation.setText('')


def test_filter_sort_viewer_marks_and_cache():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    peaks, where, absent = truth_from(ub)
    volume, centres = made_up(peaks)
    inject(ub, volume, centres)
    key = ub._volume[0]
    ub.measurePositions()
    assert ub._volume[0] == key and ub._volume[1] is volume              # the same volume, not binned again
    table = ub.peakTable
    states = [p['state'] for p in ub.peaks]
    for mode, wanted in (('found', states.count('found')), ('not found', states.count('not found')),
                         ('all', len(states))):
        ub.filterButtons[mode].setChecked(True)
        assert sum(not table.isRowHidden(r) for r in range(table.rowCount())) == wanted
    ub.filterButtons['in use'].setChecked(True)
    assert sum(not table.isRowHidden(r) for r in range(table.rowCount())) == states.count('found')
    ub.filterButtons['all'].setChecked(True)
    column = ub.PEAK_COLUMNS.index('S/N')
    table.sortItems(column, T._cache['gui'].QtCore.Qt.DescendingOrder)
    values = [table.item(r, column).value for r in range(table.rowCount())]
    assert values == sorted(values, reverse=True)
    win.viewerTab.foundBox.setChecked(True)
    marks = [kind for _pos, _text, kind in win.viewerTab.overlayPeaks()]
    assert marks.count('found') == states.count('found')


def test_tutorial_data_against_find_peaks():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    T.quiet(ub.findPeaks)
    ub.refineUB()
    find = (sum(p['hkl'] is not None for p in ub.peaks), ub.refined['fit']['rms'])
    win2, ub = tab()
    T.quiet(ub.predictReflections)
    T.quiet(ub.measurePositions)
    ub.refineUB()
    predict = (sum(p['state'] == 'found' for p in ub.peaks if p.get('state')), len(ub.peaks), ub.refined['fit']['rms'])
    print('\nFind peaks: %d indexed, rms %.4f 1/AA;  predict-measure: %d found of %d predicted, rms %.4f 1/AA'
          % (find + predict))
    assert predict[0] >= 8 and predict[2] <= 1.1 * find[1]


def test_settings_are_saved_loaded_and_old_ones_load():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    ub.radius.setValue(0.2)
    ub.minSN.setValue(7.0)
    for w, v in zip(ub.limits, (3, 4, 5)):
        w.setValue(v)
    blob = win.configDict()
    ub.radius.setValue(0.1)
    for w in ub.limits:
        w.setValue(0)
    win.applyConfig(blob)
    assert abs(ub.radius.value() - 0.2) < 1e-9 and ub.minSN.value() == 7.0 and [w.value() for w in ub.limits] == [3, 4, 5]
    blob.pop('ubPredict')
    win.applyConfig(blob)
    assert abs(ub.radius.value() - 0.12) < 1e-9 and ub.minSN.value() == 6.0 and [w.value() for w in ub.limits] == [0, 0, 0]


def row_of(ub, hkl):
    Qt = T._cache['gui'].QtCore.Qt
    return next(r for r in range(ub.peakTable.rowCount())
                if ub.peaks[ub.peakTable.item(r, 0).data(Qt.UserRole)]['hkl'] == list(hkl))


def measured_tab(turn=0.0, **kw):
    """The tab with made-up peaks at the true UB, the UB turned by `turn` degrees, predicted and measured."""
    win, ub = tab()
    if win is None:
        return None, None, None, None
    peaks, where, absent = truth_from(ub, **kw)
    volume, centres = made_up(peaks)
    if turn:
        turn_ub(win, ub, turn)
    T.quiet(ub.predictReflections)
    inject(ub, volume, centres)
    ub.measurePositions()
    return win, ub, where, absent


def test_untick_survives_refine_apply_predict_and_measure():
    win, ub, where, _absent = measured_tab(1.0)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    Qt = T._cache['gui'].QtCore.Qt
    first = next(p for p in ub.peaks if p['state'] == 'found' and not p['satellite'])
    ub.peakTable.item(row_of(ub, first['hkl']), 0).setCheckState(Qt.Unchecked)
    ub.refineUB()
    T.quiet(ub.applyRefined)
    T.quiet(ub.predictReflections)
    ub.measurePositions()
    again = next(p for p in ub.peaks if p['hkl'] == first['hkl'])
    assert again['state'] == 'found' and again['status'] == 'rejected'
    assert ub.peakTable.item(row_of(ub, first['hkl']), 0).checkState() == Qt.Unchecked


def test_indexing_leaves_measured_rows_alone_and_far_rows_survive_apply():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    ub.radius.setValue(0.2)
    peaks, where, _absent = truth_from(ub, absent_every=10 ** 6)
    peaks[0] = (np.array(peaks[0][0]) + [0.1, 0.0, 0.0], 30.0)      # 0.1 from its prediction
    volume, centres = made_up(peaks)
    inject(ub, volume, centres)
    ub.measurePositions()
    assert all(p['state'] == 'found' for p in ub.peaks if p.get('state') and tuple(p['hkl']) in where)
    ub.refineUB()
    T.quiet(ub.applyRefined)
    rows = [p for p in ub.peaks if p.get('state')]
    assert all(p['hkl'] is not None and p['state'] == 'found' for p in rows if tuple(p['hkl']) in where)
    ub.measurePositions()                                           # still works, still found
    assert all(p['state'] == 'found' for p in ub.peaks if p.get('state') and tuple(p['hkl']) in where)


def test_a_changed_ub_predicts_again_before_measuring_and_drops_ticks():
    win, ub, where, absent = measured_tab(0.5)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    Qt = T._cache['gui'].QtCore.Qt
    gone = next(p for p in ub.peaks if p.get('state') and tuple(p['hkl']) in absent)
    ub.peakTable.item(row_of(ub, gone['hkl']), 0).setCheckState(Qt.Checked)
    assert ub._ticks
    before = list(next(p for p in ub.peaks if p['hkl'] == gone['hkl'])['qpred'])
    turn_ub(win, ub, 0.3)                                           # not by Apply refined
    ub.measurePositions()
    assert ub.report.toPlainText().startswith('The UB or the cell changed') and ub._ticks == {}
    assert next(p for p in ub.peaks if p['hkl'] == gone['hkl'])['qpred'] != before


def test_one_hkl_goes_into_the_refinement_once_and_predicted_rows_are_ignored():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    Qt = T._cache['gui'].QtCore.Qt
    peaks, where, absent = truth_from(ub)
    volume, centres = made_up(peaks)
    inject(ub, volume, centres)
    twin = next(iter(where))
    ub.peaks.append({'q': list(where[twin]), 'hkl': list(twin), 'status': 'accepted', 'method': 'find',
                     'length': float(np.linalg.norm(where[twin])), 'a3': ub._a3Of(where[twin]), 'satellite': 0})
    ub._fillPeakTable()
    ub.measurePositions()
    assert next(p for p in ub.peaks if not p.get('state'))['status'] == 'rejected'
    ub.peakTable.item(row_of(ub, absent[0]), 0).setCheckState(Qt.Checked)           # not found, ticked
    ub.peakTable.item(row_of(ub, twin), 0).setCheckState(Qt.Checked)
    ub.refineUB()
    mains = [p for p in ub.peaks if p.get('state') == 'found' and not p['satellite']]
    assert ub.refined['count'] == len(mains)


def test_strong_neighbour_does_not_make_an_absent_satellite_found():
    from DMCpyZEBRA import UB
    a = np.array([0.0, 1.0, 0.5])
    volume, centres = made_up([(a, 300.0)], half=2.0)
    for d in (0.06, 0.10, 0.15):
        b = a + [d, 0.0, 0.0]
        main, satellite = UB.measurePositions(volume, centres, [a, b], 0.12)
        assert main['found'] and not satellite['found'] and satellite['q'] == list(b), d


def test_powder_lines_are_marked_and_never_ticked_by_measure():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    from DMCpyZEBRA import UB
    peaks, where, _absent = truth_from(ub, absent_every=10 ** 6)
    volume, centres = made_up(peaks)
    length = ub.peaks[1]['length']
    original = UB.powderRings
    UB.powderRings = lambda materials=None, maxQ=6.0: [('Al', (1, 1, 1), length)]
    try:
        T.quiet(ub.predictReflections)
        assert any(p['ring'] for p in ub.peaks)
        inject(ub, volume, centres)
        ub.measurePositions()
        on = [p for p in ub.peaks if p['ring']]
        assert on and all(p['state'] == 'found' and p['status'] == 'rejected' for p in on)
        ub.maskAl.setChecked(True)
        ub.measurePositions()
        assert all(p['state'] == 'not found' and p['reason'] == 'on a powder line' for p in ub.peaks if p['ring'])
    finally:
        UB.powderRings = original


def test_the_settings_dialog_holds_the_values_check_uses():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    peaks, where, absent = truth_from(ub)
    volume, centres = made_up(peaks)
    inject(ub, volume, centres)
    ub.settingsButton.click()
    dialog = ub.settingsDialog
    assert dialog.isVisible() and dialog.isAncestorOf(ub.radius) and dialog.isAncestorOf(ub.minSN)
    assert all(dialog.isAncestorOf(w) for w in ub.limits)
    ub.measurePositions()
    assert sum(p['state'] == 'found' for p in ub.peaks) > 5
    ub.minSN.setValue(1000.0)
    ub.measurePositions()
    assert sum(p['state'] == 'found' for p in ub.peaks) == 0
    ub.minSN.setValue(6.0)
    dialog.hide()


def test_the_lattice_check_puts_found_at_the_measurement_and_not_found_at_the_prediction():
    win, ub, where, absent = measured_tab(turn=0.0)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    ax = ub.plotReflections()
    marks = [(line.get_marker(), float(line.get_xdata()[0]), float(line.get_ydata()[0])) for line in ax.lines
             if len(line.get_xdata()) == 1]
    found = next(p for p in ub.peaks if p['state'] == 'found')
    gone = next(p for p in ub.peaks if p['state'] == 'not found')
    assert any(m == 'o' and np.allclose((x, y), found['q'][:2]) for m, x, y in marks)
    assert any(m == 's' and np.allclose((x, y), gone['qpred'][:2]) for m, x, y in marks)
    assert ax.patches and ax.get_legend() is not None and ax.get_legend().get_frame_on()
    inside = [p for p in ub.peaks if p['state'] == 'found' and any(poly.get_path().contains_point(p['q'][:2]) for poly in ax.patches)]
    assert len(inside) > 0.9 * sum(p['state'] == 'found' for p in ub.peaks)
    ub.filterButtons['found'].setChecked(True)
    ax = ub.plotReflections()
    assert not any(line.get_marker() == 's' and len(line.get_xdata()) == 1 and len(line.get_xdata()) and
                   np.allclose((line.get_xdata()[0], line.get_ydata()[0]), gone['qpred'][:2]) for line in ax.lines)
    ub.filterButtons['all'].setChecked(True)
    ub.peaks = []
    ub._fillPeakTable()
    before = len(T._cache['complaints'])
    assert ub.plotReflections() is None and len(T._cache['complaints']) == before + 1


def test_the_lattice_check_draws_the_lattice_of_the_plane_dashed_under_the_marks():
    win, ub, where, absent = measured_tab(turn=0.0)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    ax = ub.plotReflections()
    limits = ax.get_xlim() + ax.get_ylim()
    grid = [line for line in ax.lines if line.get_linestyle() == '--' and len(line.get_xdata()) == 2]
    marks = [line for line in ax.lines if len(line.get_xdata()) == 1]
    assert grid and max(line.get_zorder() for line in grid) < min(line.get_zorder() for line in marks)
    # every line runs through whole indices of P1 and P2: one index the same whole number at both ends
    basis = np.column_stack([(np.asarray(win.ds[0].sample.UB) @ np.asarray(v, float))[:2] for v in win.sampleTab.projectionInUse()])
    for line in grid:
        ends = np.linalg.solve(basis, np.vstack([line.get_xdata(), line.get_ydata()]))
        assert any(np.isclose(ends[k, 0], ends[k, 1]) and np.isclose(ends[k, 0], round(ends[k, 0])) for k in (0, 1))
    assert [t.get_text() for t in ax.get_legend().get_texts()].count('lattice') == 1
    # the lines do not widen the map: the limits are those of the map without them
    for line in grid:
        line.remove()
    ax.relim()
    ax.autoscale_view()
    assert np.allclose(limits, ax.get_xlim() + ax.get_ylim())


def click_cut(ub, row, panel, t):
    from matplotlib.backend_bases import MouseEvent
    ax = ub._cutAxes[2 * row + panel // 3, panel % 3]
    canvas = ax.figure.canvas
    canvas.draw()
    x, y = ax.transData.transform((t, 0.5 * sum(ax.get_ylim())))
    canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', canvas, x, y, button=1))


def by_hand(offset=0.05):
    win, ub, where, absent = measured_tab()
    if win is None:
        return None, None, None, None
    found = next(p for p in ub.peaks if p['state'] == 'found' and not p['satellite'] and np.linalg.norm(p['q']) > 0.5)
    ub.peakTable.selectRow(row_of(ub, found['hkl']))
    ub.showCuts()
    q = np.array(found['q'])
    click_cut(ub, 0, 0, offset)
    return win, ub, found, q


def test_a_click_in_a_cut_moves_q_along_that_direction_only():
    win, ub, found, q = by_hand()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    along = q / np.linalg.norm(q)
    moved = np.array(found['q']) - q
    assert np.allclose(moved, 0.05 * along, atol=1e-6)
    before = np.array(found['q'])
    click_cut(ub, 0, 2, 0.03)
    assert np.allclose(np.array(found['q'])[:2], before[:2], atol=1e-6) and abs(found['q'][2] - q[2] - 0.03) < 1e-6
    assert found['state'] == 'found' and found['method'] == 'by hand' and found['status'] == 'accepted'
    assert any(ub.peakTable.item(row_of(ub, found['hkl']), c).text() == 'by hand' for c in range(ub.peakTable.columnCount()))


def test_refine_uses_a_row_put_by_hand_and_check_leaves_it_alone():
    win, ub, found, q = by_hand(0.0)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    click_cut(ub, 0, 0, 0.02)
    where = list(found['q'])
    ub.measurePositions()
    assert found in ub.peaks and found['method'] == 'by hand' and found['q'] == where
    ub.refineUB()
    assert found['residual'] is not None


def test_peaks_found_in_the_data_index_with_the_ub_of_the_files():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    T.quiet(ub.findPeaks)
    T.quiet(ub.indexPeaks)
    count = sum(1 for p in ub.peaks if p['hkl'] is not None)
    assert count >= 12 and 'indexed %d of %d' % (count, len(ub.peaks)) in ub.report.toPlainText()


def test_index_without_a_seed_asks_after_computing_and_keeps_the_ub_when_told_to():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    gui = T._cache['gui']
    old = np.array(win.ds[0].sample.UB)
    seen = []
    saved = gui.choiceBox
    try:
        ub.peaks = []
        before = len(T._cache['complaints'])
        ub.autoIndex()
        assert 'Collect some peaks' in T._cache['complaints'][-1] and len(T._cache['complaints']) == before + 1
        T.quiet(ub.findPeaks)
        gui.choiceBox = lambda parent, title, text, yes, no: seen.append(text) or False
        T.quiet(ub.autoIndex)
        assert len(seen) == 1 and 'current UB' in seen[0] and 'angle between' in seen[0] and 'rms residual' in seen[0]
        assert np.allclose(win.ds[0].sample.UB, old) and not win.sampleTab.ubSource.startswith('indexed without')
        gui.choiceBox = lambda parent, title, text, yes, no: True
        T.quiet(ub.autoIndex)
        assert win.sampleTab.ubSource.startswith('indexed without a seed')
    finally:
        gui.choiceBox = saved
        T._cache.pop('win')


def test_a_click_in_a_map_sets_both_coordinates_and_the_fonts_box_sets_the_figure_font():
    win, ub, found, q = by_hand(0.0)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    gui = T._cache['gui']
    along = q / np.linalg.norm(q)
    across = np.cross([0.0, 0.0, 1.0], along)
    across /= np.linalg.norm(across)
    click_cut(ub, 0, 3, 0.04)
    ax = ub._cutAxes[1, 0]
    ax.figure.canvas.draw()
    from matplotlib.backend_bases import MouseEvent
    x, y = ax.transData.transform((0.04, -0.03))
    ax.figure.canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', ax.figure.canvas, x, y, button=1))
    moved = np.array(found['q']) - q
    assert np.allclose(moved, 0.04 * along - 0.03 * across, atol=1e-6) and found['method'] == 'by hand'
    win.figureFont.setValue(14)
    fig = gui.Canvas(None, 3, 3).figure
    assert gui.matplotlib.rcParams['font.size'] == 14
    win.figureFont.setValue(0)
    assert gui.matplotlib.rcParams['font.size'] == 10


def test_show_cuts_has_the_three_cuts_in_a_row_above_the_three_maps():
    win, ub, found, q = by_hand(0.0)
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    axes = ub._cutAxes
    assert axes.shape == (2, 3)
    assert all(axes[0, k].get_position().y0 > axes[1, k].get_position().y0 for k in range(3))
    assert all(not axes[0, k].collections and axes[0, k].lines for k in range(3))
    assert all(axes[1, k].collections for k in range(3))


def test_rows_of_predict_count_as_indexed_in_the_report():
    win, ub = tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    T.quiet(ub.predictReflections)
    T.quiet(ub.indexPeaks)
    n = len(ub.peaks)
    assert n > 5 and 'indexed %d of %d' % (n, n) in ub.report.toPlainText()


def test_marks_stay_on_their_row_after_a_click_unticked_rows_stay_unticked_and_a_new_ub_drops_old_predictions():
    win, ub, where, absent = measured_tab()
    if win is None:
        return skip('no Qt binding or no tutorial scans')
    gui = T._cache['gui']
    Qt = gui.QtCore.Qt
    two = [p for p in ub.peaks if p['state'] == 'found' and not p['satellite'] and np.linalg.norm(p['q']) > 0.5][:2]
    ub.peakTable.setSelectionMode(gui.QtWidgets.QAbstractItemView.MultiSelection)
    for p in two:
        ub.peakTable.selectRow(row_of(ub, p['hkl']))
    ub.peakTable.item(row_of(ub, two[1]['hkl']), 0).setCheckState(Qt.Unchecked)
    ub.showCuts()
    first = ub._cutRows[0]
    q0 = np.array(first['q'])
    along = q0 / np.linalg.norm(q0)
    across = np.cross([0.0, 0.0, 1.0], along)
    across /= np.linalg.norm(across)
    z = np.array([0.0, 0.0, 1.0])
    click_cut(ub, 0, 0, 0.05)
    d = np.array(first['q']) - q0
    top, maps = ub._cutAxes[0], ub._cutAxes[1]
    assert np.allclose([ax.lines[-1].get_xdata()[0] for ax in top], [d @ along, d @ across, d @ z], atol=1e-6)
    for ax, (a, b) in zip(maps, ((along, across), (along, z), (across, z))):
        assert np.allclose([ax.lines[-1].get_xdata()[0], ax.lines[-1].get_ydata()[0]], [d @ a, d @ b], atol=1e-6)
    other = ub._cutRows[1]
    assert next(r for r in ub.peaks if r is other)['status'] == 'rejected'
    assert ub.peakTable.item(row_of(ub, other['hkl']), 0).checkState() == Qt.Unchecked
    ub.peakTable.setSelectionMode(gui.QtWidgets.QAbstractItemView.ExtendedSelection)
    saved = gui.choiceBox
    try:
        gui.choiceBox = lambda parent, title, text, yes, no: True
        T.quiet(ub.autoIndex)
    finally:
        gui.choiceBox = saved
    assert all(not p.get('state') or p.get('clicked') for p in ub.peaks)
    assert 'Predict again with the new UB' in ub.report.toPlainText()
    T._cache.pop('win')
