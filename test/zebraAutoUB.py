# SPDX-License-Identifier: GPL-3.0-or-later
"""A UB from the cell and the peaks alone (autoUB, UB.autoIndex, the threshold of UB.searchVolume).

Synthetic peak lists as the flat panel gives them: the reflections within a band of elevations, |Q| off by a common
scale and a little more, positions with noise, false peaks at the edge of the lit panel (flagged as the search flags
them), on aluminium rings and at half-integer positions (lambda/2).
"""
import json

import numpy as np
import pytest

from DMCpyZEBRA import UB, autoUB, flatPanel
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


def ringVolume(rng, rings=(), reflections=(), halo=0.0, reach=3.2, step=0.05, band=0.6):
    """A made-up binned volume (sample frame, 1/AA): Poisson counts on a background of 2, powder rings (|Q|, height,
    width) that raise their whole shell, reflections (q, height) about a voxel wide, and a halo of the direct beam
    (halo x exp(-|Q| / 0.3)); measured only within |Q_z| <= band and |Q| <= reach, as on a detector band."""
    c = np.arange(-reach, reach + step / 2, step)
    X, Y, Z = np.meshgrid(c, c, c, indexing='ij')
    L = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    lam = 2.0 + halo * np.exp(-L / 0.3)
    for q0, height, width in rings:
        lam += height * np.exp(-0.5 * ((L - q0) / width) ** 2)
    for q, height in reflections:
        lam += height * np.exp(-0.5 * ((X - q[0]) ** 2 + (Y - q[1]) ** 2 + (Z - q[2]) ** 2) / (1.2 * step) ** 2)
    volume = rng.poisson(lam).astype(float)
    volume[(np.abs(Z) > band) | (L > reach) | (L < 0.3)] = np.nan
    return volume, [c, c, c]


def around(length, count, rng, rise=0.2):
    """count positions at |Q| = length, evenly spread in azimuth from a random start, within the band."""
    turns = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(count) / count
    z = rng.uniform(-rise, rise, count)
    r = np.sqrt(length ** 2 - z ** 2)
    return [[float(a), float(b), float(c)] for a, b, c in zip(r * np.cos(turns), r * np.sin(turns), z)]


def test_a_powder_ring_of_the_data_is_found_without_a_cell_and_its_pieces_flagged_not_the_reflections():
    """Seen on real scans: most of the peaks found were pieces of powder rings of no known metal (|Q| 2.5-2.7 at the
    high-angle edge of the panel, 2.86-3.04), counted and searched as reflections."""
    rng = np.random.default_rng(5)
    reflections = [(q, 300.0) for q in around(1.2, 3, rng) + around(1.9, 3, rng) + around(2.6, 3, rng)]
    volume, centres = ringVolume(rng, rings=[(2.25, 5.0, 0.03)], reflections=reflections)
    bands = UB.ringsInVolume(volume, centres)
    assert len(bands) == 1 and bands[0][0] < 2.25 < bands[0][1] and bands[0][1] - bands[0][0] < 0.3, bands
    peaks, report = UB.searchVolume(volume, centres)
    onRing = [p for p in peaks if abs(p['length'] - 2.25) <= 0.1]
    assert len(onRing) >= 3 and all(p['ring'].startswith('powder ring in the data') for p in onRing), report['message']
    assert sum(1 for p in peaks if not p['ring']) == len(reflections), [(round(p['length'], 2), p['ring']) for p in peaks]
    assert 'powder rings in the data at |Q| 2.2' in report['message'] and report['rings'] == bands
    # the reflections are kept when the list is cut: the pieces of the ring go first
    few, _report = UB.searchVolume(volume, centres, most=len(reflections) + 1)
    assert sum(1 for p in few if not p['ring']) == len(reflections)
    assert [p['intensity'] for p in few] == sorted((p['intensity'] for p in few), reverse=True)


def test_no_ring_from_the_halo_of_the_direct_beam_or_many_reflections_of_one_length_and_one_at_the_end_of_the_data():
    rng = np.random.default_rng(6)
    # a halo that falls off from the lowest |Q|, and 12 strong reflections at one |Q| (a form of a hexagonal hk0 plane): no ring
    volume, centres = ringVolume(rng, halo=40.0, reflections=[(q, 300.0) for q in around(1.8, 12, rng)])
    assert UB.ringsInVolume(volume, centres) == []
    peaks, report = UB.searchVolume(volume, centres)
    assert not any(p['ring'] for p in peaks) and 'powder rings in the data' not in report['message']
    # a ring at the end of the data (on the edge of a flat panel): there are no shells beyond it to compare with
    volume, centres = ringVolume(rng, rings=[(3.12, 5.0, 0.03)])
    bands = UB.ringsInVolume(volume, centres)
    assert len(bands) == 1 and bands[0][0] < 3.12 <= bands[0][1] + 0.05, bands


def test_find_peaks_names_a_known_line_and_flags_the_other_rings_as_rings_of_the_data(monkeypatch):
    rng = np.random.default_rng(7)
    aluminium = [q for _name, hkl, q in UB.powderRings(['aluminium']) if tuple(hkl) == (1, 1, 1)][0]
    volume, centres = ringVolume(rng, rings=[(2.0, 8.0, 0.03), (aluminium, 8.0, 0.03)])

    class File:
        Ki, A3, instrGeometry = 2 * np.pi / 1.178, np.array([0.0, 90.0]), 'nb'
        pixelPosition = np.ones((3, 2, 2))

    class Set(list):
        def binData3D(self, *args, **kwargs):
            edges = [np.append(c - 0.025, c[-1] + 0.025) for c in centres]
            return volume, edges, None

    peaks, report = UB.findPeaks(Set([File()]))
    named = {p['ring'] for p in peaks if abs(p['length'] - aluminium) <= 0.05}
    other = {p['ring'] for p in peaks if abs(p['length'] - 2.0) <= 0.05}
    assert named == {'aluminium (111)'} and other and all(r.startswith('powder ring in the data') for r in other), (named, other)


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


def test_not_aligned_peaks_that_all_have_one_length_are_refused_and_with_a_second_length_accepted():
    """Seen on a real scan: with the pieces of one powder ring flagged, five pieces of a weaker ring, all at one |Q|,
    were taken for one form of reflections, and that orientation was accepted."""
    rng = np.random.default_rng(12)
    B = UB.bMatrix(HEXAGONAL)
    U = randomTurn(rng)
    ub = U @ B
    form = [h for h, q in UB.allowedReflections(ub, 3.3) if abs(np.linalg.norm(q) - np.linalg.norm(B @ [1, 1, 0])) < 1e-6]
    peaks = [{'q': list(ub @ np.asarray(h, float)), 'intensity': 5.0, 'status': 'new'} for h in form[:5]]
    peaks += [{'q': q, 'intensity': 1.0, 'status': 'new', 'ring': 'powder ring in the data'} for q in around(2.9, 30, rng)]
    peaks += [{'q': [1.1, -0.4, 0.05], 'intensity': 1.0, 'status': 'new'}]
    found = autoUB.findUB(HEXAGONAL, peaks)
    assert not found['ok'] and found['oneLength'] and 'all have one length' in found['message'], found['lines']
    second = [h for h, q in UB.allowedReflections(ub, 3.3) if abs(np.linalg.norm(q) - np.linalg.norm(B @ [1, 0, 0])) < 1e-6]
    peaks += [{'q': list(ub @ np.asarray(h, float)), 'intensity': 5.0, 'status': 'new'} for h in second[:2]]
    found = autoUB.findUB(HEXAGONAL, peaks)
    assert found['ok'] and not found['oneLength'] and apart(found['ub'], ub, HEXAGONAL) < 0.5, found['lines']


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


def horizontal(ub, hkl, degrees=1.5):
    q = np.asarray(ub, dtype=float) @ np.asarray(hkl, dtype=float)
    return abs(q[2]) <= np.sin(np.radians(degrees)) * np.linalg.norm(q)


def hhlList(cell, rng, tilt=0.5, plane=([1, 1, 0], [0, 0, 1])):
    """A crystal with the plane of (1 1 0) and (0 0 1), or of the two of `plane`, horizontal (within `tilt`), and its
    peaks."""
    B = UB.bMatrix(cell)
    U = aligned(B, plane[0], plane[1], rng, tilt=tilt)
    peaks, n = peakList(cell, U, rng, band=(-6, 6), qRange=(0.8, 4.0), noise=0.01, spread=0.0, edge=1.0)
    return U @ B, peaks


@pytest.mark.parametrize('seed', [41, 42, 43, 44, 45, 46])
def test_without_a_reference_the_plane_hhl_comes_out_as_1_1_0_and_0_0_1_and_not_2_m1_0(seed):
    """Reported on DMC (the same autoUB): cell only, no reference, empty p1 and p2: the plane came out as (0 0 1) and
    (2 -1 0), the setting nearest U = 1, which says nothing about a plane that holds c."""
    truth, peaks = hhlList(HEXAGONAL, np.random.default_rng(seed))
    found = autoUB.findUB(HEXAGONAL, peaks)
    assert found['ok'] and apart(found['ub'], truth, HEXAGONAL) < 0.5, found['lines']
    assert horizontal(found['ub'], [1, 1, 0]) and horizontal(found['ub'], [0, 0, 1]), UB.planeVectors(found['ub'])
    p1, p2, tilt = found['scatteringPlane']
    assert (p1, p2) == ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0]) and tilt < 1.5, found['scatteringPlane']
    assert 'scattering plane (1 1 0), (0 0 1)' in found['message'] and 'simplest indices' in found['setting']


@pytest.mark.parametrize('seed', [41, 44])
def test_projection_vectors_choose_the_setting_and_win_over_the_UB_of_the_file(seed):
    truth, peaks = hhlList(HEXAGONAL, np.random.default_rng(seed))
    for reference in (None, truth):                  # the UB of the file has (1 1 0) horizontal
        found = autoUB.findUB(HEXAGONAL, peaks, projection=([2, -1, 0], [0, 0, 1]), reference=reference)
        assert found['ok'] and apart(found['ub'], truth, HEXAGONAL) < 0.5, found['lines']
        assert horizontal(found['ub'], [2, -1, 0]) and not horizontal(found['ub'], [1, 1, 0]), UB.planeVectors(found['ub'])
        assert found['projectionTilt'] < 1.5 and 'p1 (2 -1 0) and p2 (0 0 1) in the horizontal plane' in found['setting']
    found = autoUB.findUB(HEXAGONAL, peaks, projection=([1, 0, 0], [0, 1, 0]))
    assert found['ok'] and horizontal(found['ub'], [1, 1, 0]), found['lines']
    assert found['projectionTilt'] > 45.0 and found['scatteringPlane'][:2] == [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert any(line.startswith('p1 and p2') and 'not the scattering plane' in line for line in found['lines']), found['lines']


def test_the_scattering_plane_of_a_UB_in_its_simplest_indices_its_tilt_and_none_far_from_a_zone_axis():
    B = UB.bMatrix(HEXAGONAL)
    rng = np.random.default_rng(7)
    p1, p2, tilt = autoUB.scatteringPlane(aligned(B, [2, 2, 0], [0, 0, 3], rng, tilt=0.0) @ B)
    assert (p1, p2) == ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0]) and tilt < 1e-6
    assert abs(autoUB.scatteringPlane(aligned(B, [1, 1, 0], [0, 0, 1], rng, tilt=2.0) @ B)[2] - 2.0) < 1e-6
    # the plane of (1 3 7) and (5 -2 1) is that of the zone axis [1 2 -1]: h + 2 k - l = 0
    p1, p2, tilt = autoUB.scatteringPlane(aligned(B, [1, 3, 7], [5, -2, 1], rng, tilt=0.0) @ B)
    assert all(h + 2 * k - l == 0 for h, k, l in (p1, p2)) and np.linalg.norm(np.cross(p1, p2)) > 0 and tilt < 1e-6
    U = randomTurn(np.random.default_rng(8))
    real = np.array([[u, v, w] for u in range(-3, 4) for v in range(-3, 4) for w in range(-3, 4) if (u, v, w) != (0, 0, 0)],
                    dtype=float) @ np.linalg.inv(U @ B)
    nearest = np.degrees(np.arccos(np.abs(real[:, 2] / np.linalg.norm(real, axis=1)).max()))
    assert autoUB.scatteringPlane(U @ B, tilt=0.9 * nearest) is None
    assert abs(autoUB.scatteringPlane(U @ B, tilt=1.1 * nearest)[2] - nearest) < 1e-9


def test_with_0_0_1_in_the_plane_it_is_p2_upwards_in_the_figures_and_p1_makes_a_pair_of_axes_with_it():
    """(0 0 1) on the vertical axis of the figures, p2, whenever it lies in the scattering plane."""
    rng = np.random.default_rng(7)
    B = UB.bMatrix(HEXAGONAL)
    plane = lambda p1, p2, B=B: autoUB.scatteringPlane(aligned(B, p1, p2, rng, tilt=0.0) @ B)[:2]
    assert plane([1, 0, 0], [0, 0, 1]) == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    assert plane([0, 0, -1], [1, -1, 0]) == [[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    assert plane([0, 0, 2], [3, 0, 0]) == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    # without (0 0 1) nothing changes: the shortest first
    assert plane([0, 1, 0], [1, 0, 0]) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    # a made-up oblique cell in which (-2 0 1) is the shortest reflection not along (0 0 1): with it as p1, every other
    # row of reflections would lie half-way between the lines of the grid; p1 is one with (0 0 1) as a pair of axes
    cell = [6.0, 5.0, 3.0, 90.0, 165.0, 90.0]
    B = UB.bMatrix(cell)
    assert np.linalg.norm(B @ [-2, 0, 1]) < min(np.linalg.norm(B @ [1, 0, l]) for l in range(-6, 7))
    p1, p2 = plane([1, 0, 0], [0, 0, 1], B)
    assert p2 == [0.0, 0.0, 1.0] and abs(p1[0]) == 1.0 and p1[1] == 0.0, (p1, p2)


def test_of_the_equivalent_settings_one_with_0_0_1_in_the_horizontal_plane_is_preferred_without_a_UB_to_follow():
    cubic = [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]               # the one lattice whose settings turn c into the plane
    B, rotations, rng = UB.bMatrix(cubic), autoUB.latticeRotations(cubic), np.random.default_rng(12)
    for horizontal_, named in ((([1, 0, 0], [0, 1, 1]), [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                               (([0, 1, 2], [1, 0, 0]), [[2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                               (([1, 0, 0], [0, 1, 0]), [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])):
        ub = aligned(B, horizontal_[0], horizontal_[1], rng, tilt=0.0) @ B
        chosen, words = autoUB.chooseSetting(ub, cubic, rotations)
        assert autoUB.scatteringPlane(chosen)[:2] == named and '(0 0 1) in the horizontal plane' in words, words
        for M in rotations[:6]:                              # the UB to follow still decides when there is one
            np.testing.assert_allclose(autoUB.chooseSetting(ub @ M, cubic, rotations, reference=ub)[0], ub, atol=1e-9)
    # no setting has (0 0 1) in the plane perpendicular to [1 1 1]: it is named as before, by the simplest indices
    chosen, words = autoUB.chooseSetting(aligned(B, [1, -1, 0], [1, 0, -1], rng, tilt=0.0) @ B, cubic, rotations)
    assert autoUB.scatteringPlane(chosen)[:2] == [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]] and '(0 0 1)' not in words, words


def test_a_cubic_crystal_in_the_plane_1_0_0_and_0_1_1_is_named_1_1_0_and_0_0_1():
    cubic = [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]
    truth, peaks = hhlList(cubic, np.random.default_rng(48), plane=([1, 0, 0], [0, 1, 1]))
    found = autoUB.findUB(cubic, peaks)
    assert found['ok'] and apart(found['ub'], truth, cubic) < 0.5, found['lines']
    assert found['scatteringPlane'][:2] == [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], found['scatteringPlane']
    assert 'scattering plane (1 1 0), (0 0 1)' in found['message'] and '(0 0 1) in the horizontal plane' in found['setting']


def test_a_new_cell_is_one_with_a_length_more_than_5_per_cent_or_an_angle_more_than_5_degrees_from_the_old():
    old = [5.2, 5.2, 8.1, 90.0, 90.0, 120.0]                                          # made up
    assert not autoUB.newCell(old, old)
    assert not autoUB.newCell(old, [5.35, 5.2, 8.3, 90.0, 90.0, 120.0])               # adjusted, under 3 %
    assert not autoUB.newCell(old, [5.2, 5.2, 8.1, 90.0, 94.0, 120.0])
    assert autoUB.newCell(old, [5.55, 5.2, 8.1, 90.0, 90.0, 120.0])                   # 6.7 %
    assert autoUB.newCell(old, [5.2, 5.2, 8.1, 90.0, 90.0, 90.0])                     # another lattice type
    assert autoUB.newCell(old, [8.1, 5.2, 5.2, 90.0, 90.0, 120.0])                    # a and c the other way round
    assert not autoUB.newCell([5.0, 5.0, 5.0, 90.0, 90.0, 90.0], [5.0, 5.0, 5.1, 90.0, 90.0, 90.0])  # by 2 %: adjusted
    # typed box by box, a cell passes through mixtures of the old and the new: none is new when the new one is not
    new = [5.35, 5.1, 8.3, 92.0, 88.0, 117.0]
    assert not any(autoUB.newCell(old, [n if (k >> i) & 1 else o for i, (o, n) in enumerate(zip(old, new))])
                   for k in range(64))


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


def test_the_scattering_plane_goes_into_empty_projection_boxes_and_typed_ones_name_the_plane_or_are_kept(window, tmp_path,
                                                                                                         monkeypatch):
    """Reported on DMC (the same UB tab): Index without a seed named the plane (0 0 1), (2 -1 0) where (1 1 0) was
    expected, and p1 and p2 stayed empty."""
    win = window
    load(win, made(tmp_path, **PLACEHOLDER))                # no UB in the file to follow
    tab, sample = win.ubTab, win.sampleTab
    cell = sample.unitCell()
    truth, peaks = hhlList(cell, np.random.default_rng(47))
    monkeypatch.setattr(win.gui.UB, 'findPeaks', lambda ds, **options: ([dict(p, method='search') for p in peaks],
                                                                        {'message': 'synthetic search'}))
    monkeypatch.setattr(win.gui, 'choiceBox', lambda *args: True)
    for p1, p2 in (('', ''), ('2 -1 0', '0 0 1'), ('1 0 0', '0 1 0')):
        sample.p1Edit.setText(p1)
        sample.p2Edit.setText(p2)
        tab.peaks = []
        tab.alignedBox.setChecked(False)
        tab.autoIndex()
        text = tab.report.toPlainText()
        assert sample.ubSource.startswith('indexed without a seed') and apart(win.ds[0].sample.UB, truth, cell) < 0.5, (
            win.complaints[-1:], text)
        if not p1:
            assert (sample.p1Edit.text(), sample.p2Edit.text()) == ('1 1 0', '0 0 1'), text
            assert 'scattering plane (1 1 0), (0 0 1)' in text and 'put into the empty boxes p1 and p2' in text, text
            assert horizontal(win.ds[0].sample.UB, [1, 1, 0]) and sample.projection == ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        elif p1 == '2 -1 0':
            assert (sample.p1Edit.text(), sample.p2Edit.text()) == (p1, p2) and 'as typed on the Sample tab.' in text, text
            assert horizontal(win.ds[0].sample.UB, [2, -1, 0]) and 'p1 (2 -1 0) and p2 (0 0 1) in the horizontal plane' in text
        else:
            assert (sample.p1Edit.text(), sample.p2Edit.text()) == (p1, p2) and sample.projection == (
                [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            assert 'kept; they are not the scattering plane' in text and 'which is (1 1 0) and (0 0 1)' in text, text


def test_the_p1_and_p2_put_into_the_boxes_are_cleared_for_a_new_cell_only_and_typed_ones_never(window, tmp_path,
                                                                                                 monkeypatch):
    """Cleared when a completely new cell comes, kept when the cell is only adjusted."""
    win = window
    load(win, made(tmp_path, **PLACEHOLDER))
    tab, sample = win.ubTab, win.sampleTab
    cell = sample.unitCell()
    truth, peaks = hhlList(cell, np.random.default_rng(47))
    monkeypatch.setattr(win.gui.UB, 'findPeaks', lambda ds, **options: ([dict(p, method='search') for p in peaks],
                                                                        {'message': 'synthetic search'}))
    monkeypatch.setattr(win.gui, 'choiceBox', lambda *args: True)
    boxes = lambda s=sample: (s.p1Edit.text(), s.p2Edit.text())

    def index():
        sample.setUnitCell(cell)
        sample.p1Edit.setText('')
        sample.p2Edit.setText('')
        tab.peaks = []
        tab.autoIndex()
        assert boxes() == ('1 1 0', '0 0 1'), win.complaints[-1:]

    def typeCell(s, i, value):          # typed, and the box left: its editing is finished
        s.cellEdits[i].setValue(value)
        s.cellEdits[i].editingFinished.emit()

    index()
    sample.setUnitCell([cell[0] * 1.03, cell[1] * 1.03, cell[2] * 0.98] + list(cell[3:]))      # refined, say
    for i in range(3):
        typeCell(sample, i, cell[i] * 1.04)                                                   # adjusted by hand
    typeCell(sample, 5, cell[5] - 3.0)
    load(win, made(tmp_path, name='zebra2026n000002.hdf', **PLACEHOLDER))                    # another scan of it
    assert boxes() == ('1 1 0', '0 0 1')
    assert 'more than 5 %' in sample.p1Edit.toolTip() and 'typed' in sample.p1Edit.toolTip()
    # typed over, a box is no longer the one found and stays; the other goes with a new cell
    sample.p2Edit.setText('0 0 2')
    sample.p2Edit.textEdited.emit('0 0 2')
    typeCell(sample, 0, cell[0] * 1.2)
    assert boxes() == ('', '0 0 2') and 'new cell' in win.status.currentMessage(), win.status.currentMessage()
    # a file of another sample brings a new cell; another lattice type is a new cell
    index()
    load(win, made(tmp_path, name='zebra2026n000003.hdf', **dict(PLACEHOLDER, entry1__sample__cell=np.array(
        [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]))))
    assert boxes() == ('', '') and sample.unitCell() == pytest.approx([5.0, 5.0, 5.0, 90.0, 90.0, 90.0])
    index()
    typeCell(sample, 5, 90.0)
    assert boxes() == ('', '')
    # typed over with the very same text, a box is the user's too
    index()
    sample.p1Edit.setText('1 1 0')
    sample.p1Edit.textEdited.emit('1 1 0')
    typeCell(sample, 2, cell[2] * 2.0)
    assert boxes() == ('1 1 0', '')
    # typed by hand from the start, they are never cleared
    sample.setUnitCell(cell)
    for edit, text in ((sample.p1Edit, '1 0 0'), (sample.p2Edit, '0 1 0')):
        edit.setText(text)
        edit.textEdited.emit(text)
    typeCell(sample, 2, cell[2] * 2.0)
    assert boxes() == ('1 0 0', '0 1 0')
    # the settings keep which were put there, so a new cell clears them after a restart as well
    index()
    written = json.loads(json.dumps(win.configDict()))
    other = win.gui.MainWindow('')
    try:
        assert other.applySettingsFile(written, 'zebra_gui_config.json') == ''
        assert boxes(other.sampleTab) == ('1 1 0', '0 0 1')
        typeCell(other.sampleTab, 0, cell[0] * 1.02)
        assert boxes(other.sampleTab) == ('1 1 0', '0 0 1')
        typeCell(other.sampleTab, 1, cell[1] * 0.8)
        assert boxes(other.sampleTab) == ('', '')
    finally:
        other.viewerTab.discard()
        other.interactiveTab.discard()
        other.filesTab.shutdown()
        other.close()



def planarPeaks(cell, true, hkls, rng, noise=0.001):
    """Indexed, ticked peaks of the reflections hkls of a crystal with the cell `true`, turned anyhow."""
    ub = randomTurn(rng) @ UB.bMatrix(true)
    return [{'q': list(ub @ np.array(h, dtype=float) + rng.normal(0.0, noise, 3)), 'hkl': list(h), 'status': 'accepted',
             'intensity': 1.0, 'a3': None} for h in hkls]


def test_what_to_refine_has_a_tick_per_cell_parameter_greys_what_the_reflections_do_not_determine_and_is_saved(window,
                                                                                                             tmp_path):
    """(h k 0) reflections refine a of a hexagonal cell and hold c, named in words, with old -> new;
    a pop-up chooses what is refined, greys what the reflections do not determine (the reason in its tooltip), and
    the choice is saved key by key."""
    win = window
    load(win, made(tmp_path, **dict(PLACEHOLDER, entry1__sample__cell=np.array(HEXAGONAL))))
    tab, sample = win.ubTab, win.sampleTab
    assert sample.unitCell() == pytest.approx(HEXAGONAL)
    true = [4.53] * 2 + HEXAGONAL[2:]
    hk0 = [[h, k, 0] for h in range(-2, 3) for k in range(-2, 3) if (h, k) != (0, 0)]
    tab.peaks = planarPeaks(HEXAGONAL, true, hk0, np.random.default_rng(53))
    tab._fillPeakTable()
    tab.fitCell.setChecked(True)
    tab.refineUB()
    assert tab.refined is not None, win.complaints
    assert tab.refined['cell'][0] == pytest.approx(4.53, abs=2e-3) and tab.refined['cell'][2] == 6.0
    text = tab.report.toPlainText()
    assert 'cell (hexagonal)     : refined a = 4.5' in text and ' AA' in text, text
    assert '                       held c = 6 AA (not determined by (h k 0) reflections)' in text
    assert 'number' not in text and 'were held' not in text

    # the pop-up: a tick per free parameter of the lattice, c greyed with the reason, the extras of the flat panel too
    dialog = tab.whatToRefine()
    assert 'hexagonal' in dialog.cellBox.title() and dialog.cellBox.isChecked()
    assert [dialog.ticks[n].text() for n in ('a', 'c')] == ['a (= b)', 'c'] and 'b' not in dialog.ticks
    assert not dialog.ticks['c'].isEnabled() and dialog.ticks['c'].toolTip() == 'held: not determined by (h k 0) reflections'
    assert dialog.ticks['c'].isChecked()                       # the choice stays under the grey
    assert dialog.ticks['a'].isEnabled() and dialog.ticks['a'].isChecked()
    assert dialog.judged.text() == 'Judged on the %d indexed reflections ticked "use": (h k 0) reflections.' % len(hk0)
    assert not dialog.ticks['height'].isEnabled() and dialog.ticks['height'].toolTip() == 'held: ' + UB.HEIGHT_ON_PANEL
    # these peaks are not of the file's panel (made up without it): the panel's extras cannot be refined from them
    for key in ('zero', 'nuZero', 'distance'):
        assert not dialog.ticks[key].isEnabled() and 'seen on the panel' in dialog.ticks[key].toolTip()
    assert not dialog.ticks['propagation'].isEnabled()
    assert dialog.ticks['propagation'].toolTip() == 'held: none is set on the Sample tab'
    # Cancel changes nothing
    dialog.cellBox.setChecked(False)
    assert not dialog.ticks['a'].isEnabled() and dialog.ticks['height'].toolTip().startswith('held: ')
    dialog.reject()
    assert tab.fitCell.isChecked() and tab.refineCell['a']
    # a unticked: held by choice, and named so
    dialog = tab.whatToRefine()
    dialog.ticks['a'].setChecked(False)
    assert not dialog.ticks['c'].isEnabled()
    dialog.okButton.click()
    assert tab.refineCell['a'] is False and tab.refineCell['c'] is True and tab.fitCell.isChecked()
    tab.refineUB()
    assert tab.refined['cell'] == pytest.approx(HEXAGONAL)
    assert 'held a = 4.5 AA (unticked in What to refine)' in tab.report.toPlainText()
    # with reflections off the plane c is determined: not greyed
    tab.peaks = planarPeaks(HEXAGONAL, true, hk0 + [[1, 0, 1], [0, 1, 1], [1, 1, 1], [2, 0, 1], [1, 0, 2]],
                            np.random.default_rng(59))
    tab._fillPeakTable()
    dialog = tab.whatToRefine()
    assert dialog.ticks['c'].isEnabled() and 'reflections ticked "use": these reflections.' in dialog.judged.text()
    dialog.reject()

    # saved key by key, and back after a restart; an entry of the wrong kind is dropped and named
    written = json.loads(json.dumps(win.configDict()))
    assert written['ubRefine'] == {'cell': True, 'a': False, 'b': True, 'c': True, 'alpha': True, 'beta': True,
                                   'gamma': True, 'height': False, 'zero': False, 'propagation': False, 'nuZero': False,
                                   'distance': False}
    written['ubRefine']['beta'] = 'no'
    other = win.gui.MainWindow('')
    try:
        assert other.ubTab.refineChoices()['cell'] is False and other.ubTab.refineChoices()['a'] is True
        said = other.applySettingsFile(written, 'zebra_gui_config.json')
        assert 'ubRefine.beta' in said, said
        assert other.ubTab.refineChoices() == dict(written['ubRefine'], beta=True)
    finally:
        other.viewerTab.discard()
        other.interactiveTab.discard()
        other.filesTab.shutdown()
        other.close()


# --- the flat panel in Refine UB: its gamma and nu zeros and its distance, on the sample's own reflections

SIZE, OFFSET, SHAPE = (0.0007, 0.0014), (128.0, 64.0), (128, 256)        # made up


def panelPeaks(ub, geometries, k, true, rng=None, noise=0.0, maxIndex=4, lit=((12, 115), (24, 232)), indices=None):
    """The forward model: every reflection of ub that comes into the Bragg condition within a file's A3 and lands on
    the lit part of the panel as it REALLY is (the arm's gamma and nu plus true[0] and true[1] degrees, the distance
    plus true[2] metres), reported where the reduction's panel (geometries, nominal) puts that pixel. `indices`: those
    instead of every hkl up to maxIndex (satellites)."""
    gammaZero, nuZero, change = true
    peaks = []
    for geometry in geometries:
        nominal = geometry['panel']
        real = flatPanel.FlatPanel(nominal.gamma + gammaZero, nominal.nu + nuZero, nominal.distance + change, nominal.size,
                                   nominal.offset, shape=nominal.shape)
        for hkl in indices if indices is not None else [
                (h, kk, l) for h in range(-maxIndex, maxIndex + 1) for kk in range(-maxIndex, maxIndex + 1)
                for l in range(-maxIndex, maxIndex + 1) if (h, kk, l) != (0, 0, 0)]:
            q = ub @ np.array(hkl, dtype=float)
            rho, target = np.hypot(q[0], q[1]), -q @ q / (2.0 * k)
            if rho < 1e-9 or abs(target) > rho:
                continue
            for sign in (1.0, -1.0):
                a = np.arctan2(q[0], q[1]) + sign * np.arccos(target / rho)
                a3 = float(np.degrees(a))
                if (a3 - geometry['first']) % 360.0 > geometry['width']:
                    continue
                c, s = np.cos(a), np.sin(a)
                turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
                hit = real.pixelOf(turn.T @ q + np.array([0.0, k, 0.0]), geometry['origin'])
                if hit is None or not (lit[0][0] <= hit[0] <= lit[0][1] and lit[1][0] <= hit[1] <= lit[1][1]):
                    continue
                seen = nominal.at(hit[0], hit[1]) - geometry['origin']
                measured = turn @ (k * seen / np.linalg.norm(seen) - np.array([0.0, k, 0.0]))
                if noise:
                    measured = measured + rng.normal(0.0, noise, 3)
                peaks.append({'q': list(measured), 'hkl': list(hkl), 'status': 'accepted', 'a3': None, 'intensity': 1.0})
    return peaks


def handPanels(arms, distance=0.55):
    return [{'panel': flatPanel.FlatPanel(gamma, nu, distance, SIZE, OFFSET, shape=SHAPE), 'origin': np.zeros(3),
             'first': -180.0, 'width': 360.0} for gamma, nu in arms]


ORTHO = [5.0, 6.0, 7.0, 90.0, 90.0, 90.0]           # made up
K = 2 * np.pi / 1.2


def test_on_the_flat_panel_its_gamma_and_nu_zeros_and_distance_are_recovered_with_the_cell_and_called_provisional(
        monkeypatch):
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    rng = np.random.default_rng(61)
    ub = randomTurn(rng) @ UB.bMatrix(ORTHO)
    panels = handPanels([(25.0, 0.0), (50.0, 3.0), (75.0, 0.0), (100.0, -3.0)])
    peaks = panelPeaks(ub, panels, K, (0.15, 0.5, -0.03), rng, noise=0.0005)
    assert len(peaks) > 40
    plain = UB.refine(ORTHO, peaks, K)
    fit = UB.refine(ORTHO, peaks, K, fitZero=True, fitNuZero=True, fitDistance=True, panels=panels)
    assert fit['panel'] and fit['held'] == {} and fit['left'] == 0
    assert abs(fit['zero'] - 0.15) < max(3 * fit['zeroSigma'], 0.005) and abs(fit['nuZero'] - 0.5) < max(3 * fit['nuZeroSigma'], 0.005)
    assert abs(fit['distance'] + 0.03) < max(3 * fit['distanceSigma'], 2e-4), (fit['distance'], fit['distanceSigma'])
    assert fit['fit']['rms'] < 0.05 * plain['fit']['rms']
    assert 'PSI calibration' in fit['panelNote'] and 'pending' in fit['panelNote'] and 'provisional' in fit['panelNote']
    withCell = UB.refine(ORTHO, peaks, K, fitZero=True, fitNuZero=True, fitDistance=True, fitCell=True, panels=panels)
    assert withCell['held'] == {} and np.allclose(withCell['cell'][:3], ORTHO[:3], atol=2e-3)
    assert abs(withCell['distance'] + 0.03) < 5e-4
    # without a change the panel puts every peak back where it was seen; a peak on no panel has no place
    exact = panelPeaks(ub, panels, K, (0.0, 0.0, 0.0))
    places = [UB.panelPlace(p['q'], panels, K) for p in exact]
    assert all(place is not None for place in places)
    assert max(np.linalg.norm(UB.correctPanelQ(place, panels, K) - p['q']) for place, p in zip(places, exact)) < 1e-9
    assert UB.panelPlace(ub @ np.array([0.0, 0.0, 0.1]), panels, K) is None


def test_reflections_in_the_middle_of_the_panel_leave_its_distance_held_and_named(monkeypatch):
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    cell = [5.0, 5.0, 7.0, 90.0, 90.0, 90.0]            # made up; c up, so (h k 0) lie in the horizontal plane
    ub = turn([0, 0, 1], 17.0) @ UB.bMatrix(cell)
    arms, wanted = [], []
    for hkl in ([1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [1, 2, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [3, 1, 0]):
        twoTheta = 2 * np.degrees(np.arcsin(np.linalg.norm(ub @ np.array(hkl, dtype=float)) / (2 * K)))
        arms.append((twoTheta, 0.0))                     # an arm at each reflection: it lands in the middle
        wanted.append(hkl)
    panels = handPanels(arms)
    peaks = [p for p in panelPeaks(ub, panels, K, (0.0, 0.0, 0.0), maxIndex=3) if list(p['hkl']) in wanted]
    places = [UB.panelPlace(p['q'], panels, K) for p in peaks]
    assert len(peaks) >= 9 and all(abs(pl[1] - 64.0) < 0.01 and abs(pl[2] - 128.0) < 0.01 for pl in places)
    fit = UB.refine(cell, peaks, K, fitZero=True, fitNuZero=True, fitDistance=True, panels=panels)
    assert fit['held'] == {'distance': 'not determined by (h k 0) reflections'} and fit['distance'] is None
    assert fit['distanceRefused'] == 'not determined by (h k 0) reflections'
    assert fit['zero'] is not None and fit['nuZero'] is not None
    assert UB.undetermined(cell, peaks, K, fitCell=False, fitDistance=True, panels=panels) == {
        'distance': 'not determined by (h k 0) reflections'}


def test_a_zero_the_fit_cannot_tell_from_a_cell_length_is_held_and_named_and_with_more_lengths_it_is_fitted(monkeypatch):
    """Seen on real (h k 0) data: with a, the gamma zero and the distance all free, a and the zero traded
    (99 % correlated) and a went 5 % off. Of two parameters correlated above 98 % the first in HOLD_ORDER is held."""
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    ub = turn([0, 0, 1], 17.0) @ UB.bMatrix(HEXAGONAL)
    panels = handPanels([(15.0, 0.0), (25.0, 0.0), (35.0, 0.0), (45.0, 0.0)])
    peaks = panelPeaks(ub, panels, K, (0.1, 0.0, 0.0), np.random.default_rng(5), noise=0.001, maxIndex=3)
    one = [p for p in peaks if p['hkl'] in ([1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, -1, 0], [-1, 1, 0])]
    fit = UB.refine(HEXAGONAL, one, K, fitZero=True, fitCell=True, panels=panels)
    assert fit['zero'] is None and fit['zeroRefused'].startswith('not told apart from a by (h k 0) reflections (')
    assert fit['zeroRefused'].endswith('% correlated)') and fit['held']['zero'] == fit['zeroRefused']
    assert [row['name'] for row in fit['cellRefined']] == ['a']
    three = [p for p in peaks if p['hkl'][2] == 0 and max(abs(v) for v in p['hkl']) <= 2]
    fit = UB.refine(HEXAGONAL, three, K, fitZero=True, fitCell=True, panels=panels)
    assert 'zero' not in fit['held'] and abs(fit['zero'] - 0.1) < max(3 * fit['zeroSigma'], 0.01), fit['held']
    assert abs(fit['cell'][0] - HEXAGONAL[0]) < 3e-3

def test_with_fewer_than_two_reflections_on_the_panel_its_extras_are_held_and_the_rest_refined_from_all(monkeypatch):
    """Found on a real file: peaks put at UB hkl with one of them on the panel within the scan. The
    refinement stopped with an error; now the panel's extras are held with the reason and the rest uses every peak."""
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    rng = np.random.default_rng(73)
    ub = randomTurn(rng) @ UB.bMatrix(ORTHO)
    full = handPanels([(40.0, 0.0)])
    every = panelPeaks(ub, full, K, (0.0, 0.0, 0.0))
    a3 = UB.panelPlace(every[0]['q'], full, K)[3]
    panels = [dict(full[0], first=a3 - 0.5, width=1.0)]                # a short scan through one of them
    elsewhere = [p for p in every if UB.panelPlace(p['q'], panels, K) is None][:6]
    peaks = every[:1] + elsewhere
    assert len(elsewhere) == 6 and UB.panelPlace(every[0]['q'], panels, K) is not None
    fit = UB.refine(ORTHO, peaks, K, fitZero=True, fitDistance=True, panels=panels)
    why = 'only 1 of the %d reflections were seen on the panel within the A3 of the scans, and it takes two' % len(peaks)
    assert fit['zeroRefused'] == why and fit['distanceRefused'] == why and fit['nuZeroRefused'] == ''
    assert fit['held'] == {'distance': why, 'zero': why} and not fit['panel'] and fit['count'] == len(peaks)
    assert fit['zero'] is None and fit['distance'] is None and fit['left'] == 0

def test_each_detector_refuses_what_it_does_not_have(monkeypatch):
    rng = np.random.default_rng(67)
    ub = randomTurn(rng) @ UB.bMatrix(ORTHO)
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    panels = handPanels([(30.0, 0.0), (70.0, 0.0)])
    peaks = panelPeaks(ub, panels, K, (0.0, 0.0, 0.0))
    fit = UB.refine(ORTHO, peaks, K, fitHeight=True, panels=panels)
    assert fit['refused'] == UB.HEIGHT_ON_PANEL and fit['height'] is None
    assert UB.undetermined(ORTHO, peaks, K, fitHeight=True, panels=panels) == {'height': UB.HEIGHT_ON_PANEL}
    few = UB.undetermined(ORTHO, peaks[:4], K, fitNuZero=True, panels=panels)
    assert 'at least 6 reflections' in few['nuZero']
    assert UB.undetermined(ORTHO, peaks, K, fitZero=True)['zero'] == 'the geometry of the panel is not known: load the files'
    with pytest.raises(ValueError, match='panels=UB.panelGeometries'):
        UB.refine(ORTHO, peaks, K, fitZero=True)
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    assert UB.undetermined(ORTHO, peaks, K, fitNuZero=True, fitDistance=True) == {'nuZero': UB.PANEL_ONLY,
                                                                                  'distance': UB.PANEL_ONLY}
    with pytest.raises(ValueError, match='the detector of DMC is a cylinder'):
        UB.refine(ORTHO, peaks, K, fitDistance=True)


def test_on_zebra_refine_ub_fits_the_panel_and_apply_puts_it_on_the_files_and_in_the_calibration(window, tmp_path,
                                                                                                monkeypatch):
    """Refine UB must fit the 2theta correction on ZEBRA too. The panel's gamma zero, nu zero and distance are
    refined on the sample's reflections, said to be provisional, and Apply puts them where the panel is made."""
    monkeypatch.setattr(flatPanel, 'CALIBRATION', {})
    win = window
    load(win, made(tmp_path, n=72, omega=-180.0 + 5.0 * np.arange(72), **dict(
        PLACEHOLDER, entry1__sample__cell=np.array(HEXAGONAL), entry1__ZEBRA__area_detector2__distance=np.array([600.0]))))
    tab, df = win.ubTab, win.ds[0]
    assert abs(df.radius - 0.58) < 1e-9                 # the file's 600 mm, 20 mm less by default
    rng = np.random.default_rng(71)
    ub = randomTurn(rng) @ UB.bMatrix(HEXAGONAL)
    k = float(df.Ki)
    tab.peaks = panelPeaks(ub, UB.panelGeometries(win.ds), k, (0.15, 0.4, -0.012), rng, noise=0.0005)
    assert len(tab.peaks) >= 10
    tab._fillPeakTable()
    dialog = tab.whatToRefine()
    assert [dialog.ticks[n].text() for n in ('zero', 'nuZero', 'distance', 'height')] == [
        '2theta zero (gamma)', 'nu zero', 'panel distance', 'sample height']
    assert not dialog.ticks['height'].isEnabled() and dialog.ticks['height'].toolTip() == 'held: ' + UB.HEIGHT_ON_PANEL
    for name in ('zero', 'nuZero', 'distance'):
        assert dialog.ticks[name].isEnabled(), dialog.ticks[name].toolTip()
        dialog.ticks[name].setChecked(True)
    dialog.okButton.click()
    assert tab.fitZero.isChecked() and tab.refineExtra == {'nuZero': True, 'distance': True}
    tab.refineUB()
    fit = tab.refined
    assert fit is not None and fit['panel'], win.complaints
    assert abs(fit['zero'] - 0.15) < 0.01 and abs(fit['nuZero'] - 0.4) < 0.01 and abs(fit['distance'] + 0.012) < 5e-4
    text = tab.report.toPlainText()
    assert '2theta zero (gamma)  : +0.000 -> +0.1' in text and 'nu zero              : +0.000 -> +0.' in text, text
    assert 'panel distance       : 580 -> 567.9' in text and 'a change of -12.' in text and 'the files: 600 mm' in text
    assert "panel geometry       : refined on the sample's own reflections: the PSI calibration" in text
    # Apply: on the files, and in the calibration, so that files loaded later get the same; the status line says so
    monkeypatch.setattr(win.gui.UB, 'findPeaks', lambda ds, **options: ([], {'message': 'synthetic search'}))
    tab.volume()
    binned = tab._volume[0]                             # the volume Predict measures in, kept while nothing changes
    tab.volume()
    assert tab._volume[0] is binned
    tab.applyRefined()
    tab.volume()
    assert tab._volume[0] != binned                     # the panel moved: binned again, not the old volume
    assert not win.complaints, win.complaints
    calibration = flatPanel.CALIBRATION
    assert abs(calibration['gamma0'] - 0.15) < 0.01 and abs(calibration['nu0'] - 0.4) < 0.01
    assert abs(calibration['distanceChange'] + 32.0) < 0.5, calibration
    assert abs(df.radius - (0.6 + calibration['distanceChange'] / 1000.0)) < 1e-9
    assert df.panelGeometry['gamma'][2] == 'calibration' and abs(df.nu - calibration['nu0']) < 1e-9
    assert np.allclose(df.sample.UB, fit['ub'])
    status = win.statusLabel.text()
    assert 'gamma zero +0.1' in status and 'calibration, provisional' in status, status
    assert win.configDict()['ubRefine']['nuZero'] is True and win.configDict()['panelCalibration'] == calibration


def test_the_peaks_are_moved_by_the_panel_of_a_refinement_as_refine_moved_them(monkeypatch):
    """Ported from DMC, on ZEBRA's panel: what is indexed against a refined UB must be moved as
    refine moved what it fitted, on the panel by the gamma zero, nu zero and distance of the result. Forward model:
    the peaks a panel that is really turned and further off reports go back to where they are; nothing moves without
    extras; a result with the panel's extras needs the panels."""
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    rng = np.random.default_rng(81)
    ub = randomTurn(rng) @ UB.bMatrix(ORTHO)
    panels = handPanels([(25.0, 0.0), (50.0, 3.0), (75.0, 0.0), (100.0, -3.0)])
    seen = panelPeaks(ub, panels, K, (0.15, 0.5, -0.03))
    assert len(seen) > 40
    fit = {'panel': True, 'zero': 0.15, 'nuZero': 0.5, 'distance': -0.03, 'height': None, 'k': K}
    moved = UB.correctedPeaks(seen, fit, panels)
    assert max(np.linalg.norm(np.asarray(m['q']) - ub @ np.asarray(p['hkl'], float)) for m, p in zip(moved, seen)) < 1e-9
    assert all(m is not p and m['hkl'] == p['hkl'] for m, p in zip(moved, seen))
    assert min(np.linalg.norm(np.asarray(p['q']) - ub @ np.asarray(p['hkl'], float)) for p in seen) > 1e-3    # as seen
    kept = UB.correctedPeaks(seen, dict(fit, panel=False, zero=None, nuZero=None, distance=None), None)
    assert [m['q'] for m in kept] == [p['q'] for p in seen]
    with pytest.raises(ValueError, match='panelGeometries'):
        UB.correctedPeaks(seen, fit, None)


def test_on_zebra_the_propagation_vector_is_refined_on_the_positions_moved_by_the_panel_refined_with_it(window, tmp_path,
                                                                                                       monkeypatch):
    """Ported from DMC, on ZEBRA: with the panel's zeros and distance and the propagation vector
    ticked, Refine UB fitted the UB to the positions moved by the refined panel, and then refined k on the positions as
    seen, off by the nu zero along c*, times (n+ - n-) / (n+ + n-) of the satellites. Forward model: k = (1/3 1/3 0.085),
    the panel really 0.15 deg further in gamma, 0.4 deg higher in nu and 12 mm nearer, all satellites G + k on the lit
    panel and every third G - k."""
    monkeypatch.setattr(flatPanel, 'CALIBRATION', {})
    win = window
    load(win, made(tmp_path, n=72, omega=-180.0 + 5.0 * np.arange(72), **dict(
        PLACEHOLDER, entry1__sample__cell=np.array(HEXAGONAL), entry1__ZEBRA__area_detector2__distance=np.array([600.0]))))
    tab, sample, df = win.ubTab, win.sampleTab, win.ds[0]
    rng = np.random.default_rng(71)
    ub = turn([1.0, 0.0, 0.0], 25.0) @ turn([0.0, 0.0, 1.0], 20.0) @ UB.bMatrix(HEXAGONAL)       # c* 25 deg from up
    k, kz, true = float(df.Ki), 0.085, (0.15, 0.4, -0.012)
    geometries = UB.panelGeometries(win.ds)
    lattice = panelPeaks(ub, geometries, k, true, rng, noise=0.0002)
    vector = np.array([1.0 / 3.0, 1.0 / 3.0, kz])
    near = [(h, kk, l) for h in range(-4, 5) for kk in range(-4, 5) for l in range(-4, 5)]
    plus = panelPeaks(ub, geometries, k, true, rng, noise=0.0002, indices=[tuple(np.add(g, vector)) for g in near])
    minus = panelPeaks(ub, geometries, k, true, rng, noise=0.0002, indices=[tuple(np.subtract(g, vector)) for g in near])[::3]
    for sign, peaks in ((1, plus), (-1, minus)):
        for p in peaks:
            p.update(satellite=sign, vector=1)
    assert len(lattice) >= 10 and len(plus) >= 6 and len(plus) > 2 * len(minus) >= 4, (len(lattice), len(plus), len(minus))
    tab.peaks = lattice + plus + minus
    tab._fillPeakTable()
    sample.propagation.setText('1/3 1/3 0.085')
    sample.splitBox.setChecked(False)
    for box, on in ((tab.fitHeight, False), (tab.fitCell, False), (tab.fitZero, True), (tab.fitK, True),
                    (tab.useSatellites, False)):
        box.setChecked(on)
    tab.refineExtra.update(nuZero=True, distance=True)
    tab.refineUB()
    fit = tab.refined
    assert fit is not None and fit['panel'] and fit['held'] == {}, (win.complaints, fit and fit['held'])
    assert abs(fit['zero'] - 0.15) < 0.01 and abs(fit['nuZero'] - 0.4) < 0.01 and abs(fit['distance'] + 0.012) < 5e-4
    # what k comes out as on the positions as seen, indexed with the refined UB (as before this fix)
    seen = [dict(p) for p in tab.peaks]
    vectors = [[1.0 / 3.0, 1.0 / 3.0, kz]]
    UB.indexPeaks(fit['ub'], seen, tab.indexTolerance.value(), 'P', vectors)
    before = UB.refinePropagation(fit['ub'], seen, vectors, free=[[False, False, True]])['vectors'][0][2]
    assert abs(before - kz) > 0.003, before
    assert tab.refinedK, (tab.report.toPlainText(), win.complaints)
    found = float(tab.refinedK.split()[2])
    assert abs(found - kz) < 0.1 * abs(before - kz), (found, before, tab.report.toPlainText())
    assert not win.complaints, win.complaints


def test_on_zebra_the_refine_report_gives_the_panel_zeros_as_set_and_corrected_and_apply_puts_that_in_the_calibration(
        window, tmp_path, monkeypatch):
    """Ported from DMC, on ZEBRA's panel: the report printed the gamma and nu zeros as '0 -> x'
    whatever the calibration the panels were made with already set. Now 'set -> set + correction', and Apply puts that
    in the calibration. Forward model: a calibration with the gamma zero +0.1 and the nu zero -0.2 deg; the panel really
    0.15 and 0.4 deg further round and 12 mm nearer than that."""
    import re
    monkeypatch.setattr(flatPanel, 'CALIBRATION', {'gamma0': 0.1, 'nu0': -0.2})
    win = window
    load(win, made(tmp_path, n=72, omega=-180.0 + 5.0 * np.arange(72), **dict(
        PLACEHOLDER, entry1__sample__cell=np.array(HEXAGONAL), entry1__ZEBRA__area_detector2__distance=np.array([600.0]))))
    tab, df = win.ubTab, win.ds[0]
    assert flatPanel.calibrationOf(df) == {'gamma0': 0.1, 'nu0': -0.2}
    rng = np.random.default_rng(71)
    ub = randomTurn(rng) @ UB.bMatrix(HEXAGONAL)
    tab.peaks = panelPeaks(ub, UB.panelGeometries(win.ds), float(df.Ki), (0.15, 0.4, -0.012), rng, noise=0.0005)
    tab._fillPeakTable()
    for box, on in ((tab.fitHeight, False), (tab.fitCell, False), (tab.fitZero, True), (tab.fitK, False)):
        box.setChecked(on)
    tab.refineExtra.update(nuZero=True, distance=True)
    tab.refineUB()
    fit, text = tab.refined, tab.report.toPlainText()
    assert fit is not None and fit['panel'], win.complaints
    gamma = re.search(r'\n2theta zero \(gamma\)  : \+0\.100 -> ([+-][0-9.]+)\(\d+\) deg \(a correction of '
                      r'([+-][0-9.]+)\(\d+\) deg\)\n', text)
    nu = re.search(r'\nnu zero              : -0\.200 -> ([+-][0-9.]+)\(\d+\) deg \(a correction of ([+-][0-9.]+)\(\d+\) '
                   r'deg\)\n', text)
    assert gamma and nu, text
    assert abs(float(gamma.group(2)) - 0.15) < 0.01 and abs(float(nu.group(2)) - 0.4) < 0.01, (gamma.group(0), nu.group(0))
    monkeypatch.setattr(win.gui.UB, 'findPeaks', lambda ds, **options: ([], {'message': 'synthetic search'}))
    tab.applyRefined()
    assert not win.complaints, win.complaints
    for key, line in (('gamma0', gamma), ('nu0', nu)):
        assert abs(flatPanel.CALIBRATION[key] - float(line.group(1))) < 2e-3, (flatPanel.CALIBRATION, line.group(0))


def test_on_zebra_the_2theta_zero_says_which_way_it_goes(window, tmp_path):
    """Ported from DMC, on ZEBRA: the tooltip of the 2theta zero says which way a positive zero
    goes. On DMC it lowers |2theta| (DMC's wording, only there); on ZEBRA it is added to the gamma of the arm, as the
    gamma zero of the panel calibration: a file made again with gamma zero +0.1 has its gamma 0.1 deg further on."""
    tip = window.ubTab.fitZero.toolTip()
    assert 'positive zero is added to the gamma of the arm' in tip and 'lowers |2theta|' not in tip, tip
    df = made(tmp_path)
    flatPanel.recalibrate(df, {})
    before = float(df.twoThetaPosition)
    flatPanel.recalibrate(df, {'gamma0': 0.1})
    assert abs(float(df.twoThetaPosition) - (before + 0.1)) < 1e-9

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


def test_on_zebra_a_double_click_on_apply_refined_ub_applies_it_once(window, tmp_path, monkeypatch):
    """Found on DMC, here on ZEBRA: the second click of a double click on "Apply refined UB" ran
    inside the first (Busy processes the events), applied the refinement, and the first then found none: crash box.
    Here the second click is queued before the first and delivered inside it, as a double click is. The refined panel is
    added to the calibration once (forward model: the panel really 0.15 deg further in gamma, 0.4 deg in nu, 12 mm
    nearer), without a crash box."""
    monkeypatch.setattr(flatPanel, 'CALIBRATION', {})
    win = window
    load(win, made(tmp_path, n=72, omega=-180.0 + 5.0 * np.arange(72), **dict(
        PLACEHOLDER, entry1__sample__cell=np.array(HEXAGONAL), entry1__ZEBRA__area_detector2__distance=np.array([600.0]))))
    tab, df = win.ubTab, win.ds[0]
    rng = np.random.default_rng(71)
    ub = randomTurn(rng) @ UB.bMatrix(HEXAGONAL)
    tab.peaks = panelPeaks(ub, UB.panelGeometries(win.ds), float(df.Ki), (0.15, 0.4, -0.012), rng, noise=0.0005)
    tab._fillPeakTable()
    for box, on in ((tab.fitHeight, False), (tab.fitCell, False), (tab.fitZero, True), (tab.fitK, False)):
        box.setChecked(on)
    tab.refineExtra.update(nuZero=True, distance=True)
    tab.refineUB()
    refined = tab.refined
    assert refined is not None and refined['panel'] and tab.applyRefinedButton.isEnabled(), win.complaints
    monkeypatch.setattr(win.gui.UB, 'findPeaks', lambda ds, **options: ([], {'message': 'synthetic search'}))
    win.gui.QtCore.QTimer.singleShot(0, tab.applyRefinedButton.click)
    tab.applyRefinedButton.click()
    win.gui.QtWidgets.QApplication.instance().processEvents()
    assert win.complaints == [], win.complaints
    calibration = flatPanel.CALIBRATION
    assert abs(calibration['gamma0'] - refined['zero']) < 1e-9 and abs(calibration['nu0'] - refined['nuZero']) < 1e-9, calibration
    assert abs(calibration['distanceChange'] - (-20.0 + 1e3 * refined['distance'])) < 1e-6, calibration
    assert tab.refined is None and not tab.applyRefinedButton.isEnabled()
