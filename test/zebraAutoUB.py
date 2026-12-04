"""A UB from the cell and the peaks alone (autoUB, UB.autoIndex, the threshold of UB.searchVolume).

Synthetic peak lists as the flat panel gives them: the reflections within a band of elevations, |Q| off by a common
scale and a little more, positions with noise, false peaks at the edge of the lit panel (flagged as the search flags
them), on aluminium rings and at half-integer positions (lambda/2).
"""
import numpy as np
import pytest

from DMCpyZEBRA import UB, autoUB
from zebraRefusals import PLACEHOLDER, load, made, window  # noqa: F401  (window is a fixture)

HEXAGONAL = [4.5, 4.5, 6.0, 90.0, 90.0, 120.0]          # made up


def turn(axis, degrees):
    return UB.rotationFromVector(np.radians(degrees) * np.asarray(axis, dtype=float) / np.linalg.norm(axis))


def randomTurn(rng):
    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def aligned(B, p1, p2, rng, tilt=2.0):
    """A U with the plane of p1 and p2 horizontal, then tilted by `tilt` about a horizontal axis and turned about z."""
    normal = np.cross(B @ np.asarray(p1, float), B @ np.asarray(p2, float))
    level = autoUB._turnOnto(normal, np.array([0.0, 0.0, 1.0]))
    side = rng.uniform(0, 2 * np.pi)
    return turn([0, 0, 1], rng.uniform(0, 360)) @ turn([np.cos(side), np.sin(side), 0], tilt) @ level


def peakList(cell, U, rng, band=(-10.0, 10.0), qRange=(0.8, 3.0), centring='P', keep=1.0, scale=1.0, spread=0.015,
             noise=0.03, edge=0.0, rings=0.0, half=0.0, most=None, radial=None, offset=None):
    """Peaks of the orientation U: the allowed reflections in the band of elevations and |Q| range, a part `keep`
    of them, with |Q| times `scale` and (1 + N(0, spread)), or (1 + U(radial)) when radial = (low, high) is given,
    plus U(offset) 1/AA along Q when offset = (low, high) is given,
    and N(0, noise/sqrt 3) on each component; then edge x n
    false peaks in a band at the upper edge (90 % flagged 'edge'), rings x n on aluminium (111) and (200), flagged
    'ring', and half x n at half-integer positions, not flagged. Returns (peaks, number of real ones)."""
    B = UB.bMatrix(cell)
    ub = U @ B
    real = []
    for hkl, q in UB.allowedReflections(ub, qRange[1], centring):
        length = np.linalg.norm(q)
        rise = np.degrees(np.arcsin(q[2] / length))
        if length >= qRange[0] and band[0] <= rise <= band[1] and rng.random() < keep:
            real.append(np.array(hkl, dtype=float))
    if most is not None:
        real = real[:most]
    peaks = []
    for hkl in real:
        factor = 1.0 + (rng.uniform(*radial) if radial is not None else rng.normal(0.0, spread))
        q = ub @ hkl * scale * factor
        if offset is not None:
            q = q * (1.0 + rng.uniform(*offset) / np.linalg.norm(q))
        q = q + rng.normal(0.0, noise / np.sqrt(3.0), 3)
        peaks.append({'q': list(q), 'intensity': float(rng.uniform(1.0, 10.0)), 'status': 'new', 'edge': False,
                      'ring': '', 'truth': [float(v) for v in hkl]})
    n = len(real)

    def somewhere(length, rise):
        a = rng.uniform(0, 2 * np.pi)
        r = np.radians(rise)
        return list(length * np.array([np.cos(r) * np.cos(a), np.cos(r) * np.sin(a), np.sin(r)]))

    for _ in range(int(round(edge * n))):
        flag = rng.random() < 0.9
        peaks.append({'q': somewhere(rng.uniform(2.4, 2.7), band[1] + rng.uniform(-0.5, 0.5)),
                      'intensity': float(rng.uniform(0.1, 1.5)), 'status': 'new', 'edge': flag,
                      'ring': 'edge of the data' if flag else '', 'truth': None})
    for _ in range(int(round(rings * n))):
        length = rng.choice([2 * np.pi * np.sqrt(3) / 4.0495, 2 * np.pi * 2 / 4.0495])
        peaks.append({'q': somewhere(length, rng.uniform(*band)), 'intensity': float(rng.uniform(0.3, 3.0)),
                      'status': 'new', 'edge': False, 'ring': 'aluminium', 'truth': None})
    for _ in range(int(round(half * n))):
        h = real[rng.integers(n)] + rng.choice([-0.5, 0.5], 3) * (rng.random(3) < 0.5) if n else np.zeros(3)
        if not np.allclose(h, np.round(h)):
            peaks.append({'q': list(ub @ h), 'intensity': float(rng.uniform(0.3, 3.0)), 'status': 'new',
                          'edge': False, 'ring': '', 'truth': None})
    return peaks, n


def apart(found, truth, cell, centring='P'):
    return autoUB.misorientation(found, truth, autoUB.latticeRotations(cell, centring))[0]


# --- the equivalent settings

@pytest.mark.parametrize('cell, centring, number', [
    (HEXAGONAL, 'P', 12), ([5.0, 5.0, 5.0, 90, 90, 90], 'P', 24), ([5.0, 5.0, 5.0, 90, 90, 90], 'F', 24),
    ([4.0, 5.0, 6.0, 90, 90, 90], 'P', 4), ([4.0, 4.0, 6.0, 90, 90, 90], 'I', 8), ([4.0, 5.0, 6.0, 90, 101, 90], 'P', 2),
    ([5.1, 5.1, 13.8, 90, 90, 120], 'R', 6)])
def test_the_equivalent_settings_are_the_proper_rotations_of_the_lattice(cell, centring, number):
    rotations = autoUB.latticeRotations(cell, centring)
    B = UB.bMatrix(cell)
    assert len(rotations) == number
    for M in rotations:
        R = B @ M @ np.linalg.inv(B)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)


def test_a_propagation_vector_keeps_only_the_settings_that_keep_it():
    # (0 0 1/2) survives every setting of the hexagonal lattice, (1/3 0 0) only those that keep a* or turn it round
    assert len(autoUB.latticeRotations(HEXAGONAL, propagation=[0, 0, 0.5])) == 12
    assert len(autoUB.latticeRotations(HEXAGONAL, propagation=[1 / 3, 0, 0])) == 4


def test_the_setting_nearest_the_reference_is_taken_and_without_one_that_nearest_U_1():
    rng = np.random.default_rng(3)
    B = UB.bMatrix(HEXAGONAL)
    rotations = autoUB.latticeRotations(HEXAGONAL)
    truth = randomTurn(rng) @ B
    for M in rotations:
        chosen, words = autoUB.chooseSetting(truth @ M, HEXAGONAL, rotations, reference=truth)
        np.testing.assert_allclose(chosen, truth, atol=1e-9)
        assert 'the UB of the file' in words
    chosen, words = autoUB.chooseSetting(turn([0, 0, 1], 100) @ B, HEXAGONAL, rotations)
    assert autoUB._angle(autoUB._nearestRotation(chosen @ np.linalg.inv(B))) <= 30.0 + 1e-6 and 'U = 1' in words


# --- the changes in UB.py

def test_peaks_whose_lengths_are_a_few_per_cent_off_are_indexed_with_a_relative_tolerance():
    rng = np.random.default_rng(5)
    U = randomTurn(rng)
    peaks, n = peakList(HEXAGONAL, U, rng, band=(-90, 90), qRange=(2.0, 3.0), scale=1.045, spread=0.0, noise=0.0, most=10)
    assert not UB.autoIndex(HEXAGONAL, peaks, tolerance=0.05)['ok']
    found = UB.autoIndex(HEXAGONAL, peaks, tolerance=0.05, relative=0.05)
    assert found['ok'] and found['count'] == n and len(found['candidates']) > 1


def test_the_search_starts_from_the_peaks_the_search_did_not_flag():
    # the eight strongest peaks are false ones flagged at the edge of the data; the real ones are weaker
    rng = np.random.default_rng(11)
    U = randomTurn(rng)
    peaks, n = peakList(HEXAGONAL, U, rng, band=(-90, 90), noise=0.005, spread=0.0, most=8)
    for p in peaks:
        p['intensity'] = 1.0
    for _ in range(8):
        a = rng.uniform(0, 2 * np.pi)
        peaks.append({'q': [2.5 * np.cos(a), 2.5 * np.sin(a), 0.6], 'intensity': 5.0, 'status': 'new',
                      'edge': True, 'ring': 'edge of the data'})
    found = UB.autoIndex(HEXAGONAL, peaks, tolerance=0.05, minIntensity=0.0)
    assert found['count'] >= n and apart(found['ub'], U @ UB.bMatrix(HEXAGONAL), HEXAGONAL) < 1.0, found['message']


def test_a_threshold_from_the_voxels_that_are_not_zero_when_most_are_zero():
    rng = np.random.default_rng(2)
    shape = (40, 40, 40)
    volume = np.where(rng.random(shape) < 0.3, rng.poisson(1.0, shape) + 1.0, 0.0)
    for c in ((10, 10, 10), (30, 12, 20), (20, 30, 28)):
        volume[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2, c[2] - 1:c[2] + 2] = 200.0
    centres = [np.linspace(-1, 1, 40)] * 3
    peaks, report = UB.searchVolume(volume, centres, maxExtent=None)
    assert len(peaks) == 3 and 'not 0' in report['thresholdRule'], report['message']


# --- not aligned: the cell alone

def test_not_aligned_the_orientation_comes_back_from_a_band_of_peaks_with_false_ones():
    rng = np.random.default_rng(21)
    B = UB.bMatrix(HEXAGONAL)
    U = randomTurn(rng)
    peaks, n = peakList(HEXAGONAL, U, rng, spread=0.015, noise=0.02, edge=3.0, rings=0.3, half=0.3)
    found = autoUB.findUB(HEXAGONAL, peaks)
    assert found['ok'], found['lines']
    assert apart(found['ub'], U @ B, HEXAGONAL) < 0.5
    assert not found['ambiguous'] and found['free']


def test_not_aligned_a_wrong_cell_and_a_single_peak_are_refused():
    rng = np.random.default_rng(4)
    U = randomTurn(rng)
    peaks, n = peakList(HEXAGONAL, U, rng, band=(-90, 90))
    assert not autoUB.findUB([6.3, 6.3, 11.0, 90, 90, 120], peaks)['ok']
    assert not autoUB.findUB(HEXAGONAL, peaks[:1])['ok']


def test_the_setting_follows_the_reference_UB():
    rng = np.random.default_rng(8)
    B = UB.bMatrix(HEXAGONAL)
    U = randomTurn(rng)
    peaks, n = peakList(HEXAGONAL, U, rng, noise=0.01, spread=0.0)
    found = autoUB.findUB(HEXAGONAL, peaks, reference=U @ B)
    assert found['ok'] and autoUB._angle(autoUB._nearestRotation(found['ub'] @ np.linalg.inv(U @ B))) < 0.5
    assert 'nearest the UB of the file' in found['setting']


# --- aligned: the plane of p1 and p2 horizontal

def test_aligned_one_reflection_is_enough_and_the_report_says_what_the_data_do_not_fix():
    rng = np.random.default_rng(31)
    B = UB.bMatrix(HEXAGONAL)
    U = aligned(B, [1, 0, 0], [0, 1, 0], rng)
    peaks, n = peakList(HEXAGONAL, U, rng, band=(-6, 6), qRange=(1.5, 2.1), most=1)
    assert n == 1
    found = autoUB.findUB(HEXAGONAL, peaks, plane=([1, 0, 0], [0, 1, 0]))
    assert found['ok'] and not found['free'], found['lines']
    assert apart(found['ub'], U @ B, HEXAGONAL) < 3.5
    assert any('along one line' in line for line in found['lines'])
    assert not autoUB.findUB(HEXAGONAL, peaks)['ok']                 # the cell alone cannot do it


def test_aligned_two_reflections_fix_the_tilt_too():
    rng = np.random.default_rng(32)
    B = UB.bMatrix(HEXAGONAL)
    U = aligned(B, [1, 0, 0], [0, 1, 0], rng)
    peaks, n = peakList(HEXAGONAL, U, rng, band=(-6, 6), qRange=(0.9, 2.1), noise=0.01, spread=0.0, edge=2.0)
    found = autoUB.findUB(HEXAGONAL, peaks, plane=([1, 0, 0], [0, 1, 0]))
    assert found['ok'] and found['free'], found['lines']
    assert apart(found['ub'], U @ B, HEXAGONAL) < 0.5 and abs(found['planeTilt'] - 2.0) < 0.5


@pytest.mark.parametrize('seed', [33, 34, 35])
def test_aligned_in_a_plane_that_not_every_setting_keeps_the_plane_stays_horizontal(seed):
    # hk0 is kept by all 12 settings of the hexagonal lattice, the plane of (1 1 0) and (0 0 1) by 4 of them: the setting
    # taken must be one of those, or the plane of p1 and p2 is no longer the horizontal one
    rotations = autoUB.latticeRotations(HEXAGONAL)
    hhl = ([1, 1, 0], [0, 0, 1])
    assert len(autoUB.keepingPlane(rotations, ([1, 0, 0], [0, 1, 0]))) == 12 and len(autoUB.keepingPlane(rotations, hhl)) == 4
    rng = np.random.default_rng(seed)
    B = UB.bMatrix(HEXAGONAL)
    U = aligned(B, *hhl, rng)
    peaks, n = peakList(HEXAGONAL, U, rng, band=(-6, 6), qRange=(0.9, 3.0), noise=0.01, spread=0.0, edge=1.0)
    found = autoUB.findUB(HEXAGONAL, peaks, plane=hhl)
    assert found['ok'] and found['free'], found['lines']
    assert apart(found['ub'], U @ B, HEXAGONAL) < 0.5 and abs(found['planeTilt'] - 2.0) < 0.5, found['lines']


def test_aligned_a_peak_two_different_reflections_fit_is_ambiguous():
    # cubic, plane hk0: (5 0 0) and (4 3 0) have the same length and both lie in the plane
    cell = [5.0, 5.0, 5.0, 90, 90, 90]
    B = UB.bMatrix(cell)
    q = turn([0, 0, 1], 37) @ B @ np.array([5.0, 0.0, 0.0])
    found = autoUB.findUB(cell, [{'q': list(q), 'intensity': 1.0}], plane=([1, 0, 0], [0, 1, 0]))
    assert found['ambiguous'] and not found['ok'] and 'ambiguous' in found['message']


def test_aligned_p1_parallel_to_p2_is_an_error():
    with pytest.raises(ValueError):
        autoUB.findUB(HEXAGONAL, [{'q': [1.0, 0, 0], 'intensity': 1.0}], plane=([1, 0, 0], [2, 0, 0]))


# --- the window

def test_the_UB_tab_uses_the_plane_when_the_box_is_ticked_and_the_cell_alone_when_not(window, tmp_path):
    # a peak collected by hand: the table is used as it is
    win = window
    rng = np.random.default_rng(41)
    load(win, made(tmp_path, **PLACEHOLDER))
    tab, sample = win.ubTab, win.sampleTab
    hint = tab.report.placeholderText()
    assert 'Index without a seed' in hint and 'finds the peaks itself' in hint and 'aligned' in hint and 'Find peaks' not in hint
    cell = sample.unitCell()
    B = UB.bMatrix(cell)
    U = aligned(B, [1, 0, 0], [0, 1, 0], rng)
    one, n = peakList(cell, U, rng, band=(-6, 6), qRange=(1.5, 2.1), most=1)
    tab.peaks = one
    tab.alignedBox.setChecked(False)
    tab.autoIndex()
    assert win.complaints and 'No orientation' in win.complaints[-1] and not sample.ubApplied
    sample.p1Edit.setText('1 0 0')
    sample.p2Edit.setText('0 1 0')
    tab.alignedBox.setChecked(True)
    tab.autoIndex()
    assert sample.ubApplied and sample.ubSource.startswith('indexed without a seed'), win.complaints
    text = tab.report.toPlainText()
    assert 'aligned in the plane of (1 0 0) and (0 1 0)' in text and 'along one line' in text
    assert 'from the peak you collected' in text and 'found automatically' not in text
    assert apart(win.ds[0].sample.UB, U @ B, cell) < 3.5


def test_with_an_empty_table_Index_without_a_seed_finds_the_peaks_itself_and_says_so(window, tmp_path, monkeypatch):
    win = window
    rng = np.random.default_rng(43)
    load(win, made(tmp_path, **PLACEHOLDER))
    tab, sample = win.ubTab, win.sampleTab
    cell = sample.unitCell()
    B = UB.bMatrix(cell)
    U = randomTurn(rng)
    peaks, n = peakList(cell, U, rng, noise=0.01, spread=0.0, edge=1.0)
    for p in peaks:
        p['method'] = 'search'
    calls = []

    def search(ds, **options):
        calls.append(options)
        return [dict(p) for p in peaks], {'message': 'synthetic search'}
    monkeypatch.setattr(win.gui.UB, 'findPeaks', search)
    tab.peaks = []
    tab.autoIndex()
    assert len(calls) == 1 and tab.peakTable.rowCount() == len(peaks), win.complaints
    flagged = sum(1 for p in peaks if p['edge'])
    text = tab.report.toPlainText()
    assert '%d peaks found automatically, %d flagged' % (len(peaks), flagged) in text
    assert sample.ubApplied and apart(win.ds[0].sample.UB, U @ B, cell) < 0.5
    # pressed again, the table (now indexed) is used, not searched again (the UB in use is kept when it asks)
    monkeypatch.setattr(win.gui, 'choiceBox', lambda *args: False)
    tab.autoIndex()
    assert len(calls) == 1 and 'The current UB was kept' in tab.report.toPlainText()


# --- a turn about the vertical (two orientations that differ only by a turn about the A3 axis)

def aboutVertical(first, second, rotations):
    """The smallest angle between two orientations over the settings and a turn about the vertical (A3 axis)."""
    def gap(d, M):
        return autoUB._angle(autoUB._nearestRotation(first @ np.linalg.inv(turn([0, 0, 1], d) @ second @ M)))
    best = 180.0
    for M in rotations:
        coarse = np.arange(-180.0, 180.0, 1.0)
        middle = coarse[int(np.argmin([gap(d, M) for d in coarse]))]
        best = min(best, min(gap(d, M) for d in middle + np.arange(-1.0, 1.0, 0.01)))
    return best


def test_a_turn_about_the_vertical_is_not_counted_and_a_tilt_is():
    rng = np.random.default_rng(9)
    ub = randomTurn(rng) @ UB.bMatrix(HEXAGONAL)
    rotations = autoUB.latticeRotations(HEXAGONAL)
    assert aboutVertical(turn([0, 0, 1], 34.1) @ ub, ub, rotations) < 0.02
    assert abs(aboutVertical(turn([1, 0, 0], 2.0) @ ub, ub, rotations) - 2.0) < 0.05
