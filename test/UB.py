# SPDX-License-Identifier: MPL-2.0
"""Tests of DMCpy.UB against a forward model of the instrument.

None of these needs data files. The forward model below is written from the
geometry (a cylinder of pixels round a sample that may sit off centre), not
from the functions under test.
"""
import re

import numpy as np
import pytest

from DMCpyZEBRA import flatPanel


@pytest.fixture(autouse=True)
def detectorOfDMC(monkeypatch):
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)

from DMCpyZEBRA import UB

K = 1.39            # 1/AA, lambda = 4.52 AA
RADIUS = 0.8
CELL = [7.218, 7.218, 18.183, 90.0, 90.0, 120.0]


def rotation(axis, degrees):
    return UB.rotationFromVector(np.deg2rad(degrees) * np.asarray(axis, dtype=float) / np.linalg.norm(axis))


def R3(a3):
    c, s = np.cos(np.deg2rad(a3)), np.sin(np.deg2rad(a3))
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def measure(qTrue, dz=0.0, zero=0.0, side=1.0):
    """What a reduction that knows nothing of dz and zero reports for a
    reflection really at qTrue: (q, a3), or None if out of reach."""
    qTrue = np.asarray(qTrue, dtype=float)
    rho = np.hypot(qTrue[0], qTrue[1])
    target = -qTrue @ qTrue / (2.0 * K)
    if rho < 1e-9 or abs(target) > rho:
        return None
    for sign in (1.0, -1.0):
        a3 = np.rad2deg(np.arctan2(qTrue[0], qTrue[1]) + sign * np.arccos(target / rho))
        kf = R3(a3).T @ qTrue + np.array([0.0, K, 0.0])
        if kf[0] * side >= 0:
            break
    d = kf / np.linalg.norm(kf)
    # the ray leaves the sample at (0, 0, dz) and meets the cylinder of pixels
    pixel = np.array([0.0, 0.0, dz]) + RADIUS / np.hypot(d[0], d[1]) * d
    if abs(pixel[2]) > 0.1:
        return None
    # a 2theta zero: the reduction believes the pixel is `zero` degrees further back
    c, s = np.cos(np.deg2rad(-zero)), np.sin(np.deg2rad(-zero))
    believed = np.array([c * pixel[0] - s * pixel[1], s * pixel[0] + c * pixel[1], pixel[2]])
    q = R3(a3) @ (K * believed / np.linalg.norm(believed) - np.array([0.0, K, 0.0]))
    return q, float(a3)


def simulate(U, cell=CELL, dz=0.0, zero=0.0, noise=0.0, seed=1, maxIndex=(3, 3, 8)):
    rng = np.random.default_rng(seed)
    ub = U @ UB.bMatrix(cell)
    peaks = []
    for h in range(-maxIndex[0], maxIndex[0] + 1):
        for k in range(-maxIndex[1], maxIndex[1] + 1):
            for l in range(-maxIndex[2], maxIndex[2] + 1):
                if (h, k, l) == (0, 0, 0):
                    continue
                seen = measure(ub @ np.array([h, k, l], dtype=float), dz=dz, zero=zero)
                if seen is None:
                    continue
                q = seen[0] + noise * rng.normal(size=3)
                peaks.append({'q': list(q), 'hkl': [h, k, l], 'intensity': 1.0, 'status': 'accepted',
                              'a3': UB.braggA3(q, K), 'trueA3': seen[1]})
    return ub, peaks


def test_powder_rings():
    rings = UB.powderRings(['aluminium'], maxQ=4.0)
    lengths = [q for _n, _h, q in rings]
    assert abs(lengths[0] - 2.687) < 2e-3 and abs(lengths[1] - 3.103) < 2e-3
    assert UB.ringAt(2.70, rings).startswith('aluminium (111)')
    assert UB.ringAt(2.90, rings) == ''


def test_bragg_a3_and_exact_correction_match_the_forward_model():
    U = rotation([0.2, -0.1, 1.0], 37.0)
    ub, clean = simulate(U)
    assert len(clean) > 20
    for p in clean:
        d = (p['a3'] - p['trueA3'] + 180.0) % 360.0 - 180.0
        assert abs(d) < 1e-8
    # a displaced sample and a zero: correctQ must take the reported position
    # back to where the reflection really is
    for dz, zero in ((0.004, 0.0), (0.0, 0.3), (-0.003, -0.2)):
        _ub, seen = simulate(U, dz=dz, zero=zero)
        for p in seen:
            true = ub @ np.array(p['hkl'], dtype=float)
            back = UB.correctQ(p['q'], p['trueA3'], K, dz=dz, zero=zero)
            assert np.linalg.norm(back - true) < 1e-10


def test_orientation_from_many_reflections():
    U = rotation([1.0, 2.0, 0.5], 63.0)
    ub, peaks = simulate(U, noise=0.002)
    fit = UB.refine(CELL, peaks, K)
    relative = fit['ub'] @ np.linalg.inv(ub)
    angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    assert angle < 0.05
    assert abs(np.linalg.det(fit['ub'] @ np.linalg.inv(UB.bMatrix(CELL))) - 1.0) < 1e-9
    assert 0.001 < fit['fit']['rms'] < 0.006


def test_a_mirrored_set_never_returns_a_mirror():
    U = rotation([0.0, 0.0, 1.0], 10.0)
    ub, peaks = simulate(U)
    for p in peaks:
        p['q'][2] = -p['q'][2]
    fit = UB.refine(CELL, peaks, K)
    assert np.linalg.det(fit['ub'] @ np.linalg.inv(UB.bMatrix(CELL))) > 0


def test_sample_height_is_recovered():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    for dz in (0.004, -0.0025):
        ub, peaks = simulate(U, dz=dz, noise=0.001)
        fit = UB.refine(CELL, peaks, K, fitHeight=True)
        assert fit['refused'] == ''
        assert abs(fit['height'] - dz) < max(3 * fit['heightSigma'], 2e-4)
        assert fit['heightSeen']
        assert fit['fit']['rms'] < fit['fitRotationOnly']['rms']


def test_no_height_is_seen_when_there_is_none():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    _ub, peaks = simulate(U, dz=0.0, noise=0.001)
    fit = UB.refine(CELL, peaks, K, fitHeight=True)
    assert abs(fit['height']) < 3 * fit['heightSigma']


def test_height_is_refused_on_a_narrow_arc():
    U = rotation([0.0, 0.0, 1.0], 20.0)
    _ub, peaks = simulate(U, dz=0.004)
    inPlane = [p for p in peaks if p['hkl'][2] == 0]
    q0 = np.array(inPlane[0]['q'])
    arc = [p for p in inPlane if np.dot(p['q'], q0) / (np.linalg.norm(p['q']) * np.linalg.norm(q0)) > np.cos(np.deg2rad(25))]
    assert len(arc) >= 3
    fit = UB.refine(CELL, arc, K, fitHeight=True)
    assert fit['refused'] != '' and fit['height'] is None


def test_friedel_pairs_give_the_height_without_a_model():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    dz = 0.004
    _ub, peaks = simulate(U, dz=dz)
    answer = UB.friedelOffset(peaks, k=K)
    assert len(answer['pairs']) >= 3
    assert abs(answer['height'] - dz) < 0.02 * dz         # first order in the elevation
    assert abs(answer['offset'] - K * dz / RADIUS) < 0.02 * K * dz / RADIUS
    # a tilt with no height: Friedel pairs must report nothing
    _ub, tilted = simulate(rotation([1.0, 0.0, 0.0], 2.0) @ U, dz=0.0)
    assert abs(UB.friedelOffset(tilted, k=K)['offset']) < 1e-9


def test_zero_and_cell_are_recovered():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    _ub, peaks = simulate(U, zero=0.25, noise=0.0005)
    fit = UB.refine(CELL, peaks, K, fitZero=True)
    assert abs(fit['zero'] - 0.25) < max(3 * fit['zeroSigma'], 0.01)
    trueCell = [7.25, 7.25, 18.05, 90.0, 90.0, 120.0]
    _ub, peaks = simulate(U, cell=trueCell, noise=0.0005)
    fit = UB.refine(CELL, peaks, K, fitCell=True)
    assert fit['latticeSystem'] == 'hexagonal'
    assert abs(fit['cell'][0] - 7.25) < 0.01 and abs(fit['cell'][2] - 18.05) < 0.03
    assert fit['cell'][0] == fit['cell'][1] and fit['cell'][5] == 120.0


def test_indexing_does_not_guess():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    ub, peaks = simulate(U, noise=0.002)
    truth = [p['hkl'] for p in peaks]
    for p in peaks:
        p['hkl'] = None
    stray = {'q': list(ub @ np.array([0.5, 0.37, 1.4])), 'hkl': None, 'status': 'new'}
    assert UB.indexPeaks(ub, peaks + [stray], tolerance=0.05) == len(peaks)
    assert [p['hkl'] for p in peaks] == truth and stray['hkl'] is None


def test_search_finds_peaks_and_ignores_a_ring():
    x = np.arange(-3.0, 3.0001, 0.04)
    X, Y, Z = np.meshgrid(x, x, np.arange(-0.2, 0.2001, 0.04), indexing='ij')
    rng = np.random.default_rng(3)
    volume = 1.0 + 0.1 * rng.normal(size=X.shape)
    wanted = [(1.0, 0.5, 0.0), (-1.4, 1.1, 0.04), (0.3, -2.0, -0.04)]
    for q in wanted:
        volume += 40.0 * np.exp(-((X - q[0]) ** 2 + (Y - q[1]) ** 2 + (Z - q[2]) ** 2) / (2 * 0.03 ** 2))
    length = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    volume += 15.0 * np.exp(-(length - 2.687) ** 2 / (2 * 0.02 ** 2))     # aluminium (111)
    centres = [x, x, np.arange(-0.2, 0.2001, 0.04)]
    unmasked, _ = UB.searchVolume(volume, centres, maxExtent=None)
    masked, report = UB.searchVolume(volume, centres, rings=UB.powderRings(['aluminium'], 4.0),
                                     ringTolerance=0.08)
    # unmasked, the ring is one huge cluster whose centre of gravity is nowhere
    # near the ring -- which is why it has to be masked before clustering
    assert unmasked[0]['voxels'] > 1000 and unmasked[0]['length'] < 0.5
    assert report['ringVoxels'] > 0
    assert len(masked) == 3
    for q in wanted:
        assert min(np.linalg.norm(np.array(p['q']) - q) for p in masked) < 0.02


def test_satellites_are_labelled_and_kept_out_of_the_fit():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    ub, peaks = simulate(U, noise=0.001)
    vector = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    extra = []
    for parent, sign in (((1, 0, 0), 1), ((0, 1, 1), -1), ((-1, 1, 2), 1)):
        q = ub @ (np.array(parent, dtype=float) + sign * vector)
        extra.append({'q': list(q), 'hkl': None, 'status': 'new', 'a3': UB.braggA3(q, K)})
    for p in peaks:
        p['hkl'] = None
    everything = peaks + extra
    assert UB.indexPeaks(ub, everything, tolerance=0.05) == len(peaks)
    assert all(p['hkl'] is None for p in extra)
    assert UB.indexPeaks(ub, everything, tolerance=0.05, propagation=vector) == len(everything)
    assert [p['satellite'] for p in extra] == [1, -1, 1]
    assert np.allclose(extra[0]['hkl'], [4.0 / 3.0, 1.0 / 3.0, 0.0])
    assert all(p['satellite'] == 0 for p in peaks)
    assert UB.refine(CELL, everything, K)['count'] == len(peaks)
    assert len(UB.pairsOf(everything)) == len(peaks)


def test_ring_wings_are_dropped_as_arcs():
    x = np.arange(-3.0, 3.0001, 0.04)
    zc = np.arange(-0.2, 0.2001, 0.04)
    X, Y, Z = np.meshgrid(x, x, zc, indexing='ij')
    volume = 1.0 + 0.1 * np.random.default_rng(5).normal(size=X.shape)
    volume += 40.0 * np.exp(-((X - 1.0) ** 2 + (Y - 0.5) ** 2 + Z ** 2) / (2 * 0.03 ** 2))
    # a ring twice as wide as the mask: its wings survive on both sides
    volume += 15.0 * np.exp(-(np.sqrt(X ** 2 + Y ** 2 + Z ** 2) - 2.687) ** 2 / (2 * 0.06 ** 2))
    rings = UB.powderRings(['aluminium'], 4.0)
    kept, report = UB.searchVolume(volume, [x, x, zc], rings=rings, maxExtent=None)
    assert any(p['voxels'] > 500 for p in kept)
    peaks, report = UB.searchVolume(volume, [x, x, zc], rings=rings)
    assert report['arcs'] >= 1
    assert len(peaks) == 1 and np.linalg.norm(np.array(peaks[0]['q']) - [1.0, 0.5, 0.0]) < 0.02


def test_satellites_can_carry_the_orientation_when_asked():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    ub, peaks = simulate(U, noise=0.001)
    vector = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    # only two lattice reflections in reach, the rest of what is seen are satellites
    lattice = [peaks[0]] + [p for p in peaks if abs(np.dot(p['q'], peaks[0]['q'])) <
                            0.9 * np.linalg.norm(p['q']) * np.linalg.norm(peaks[0]['q'])][:1]
    assert len(lattice) == 2
    rng = np.random.default_rng(7)
    satellites = []
    for parent, sign in (((1, 0, 0), 1), ((0, 1, 1), -1), ((-1, 1, 2), 1), ((1, 1, -2), -1), ((0, 0, 3), 1),
                         ((1, -1, 1), -1), ((0, 1, -3), 1), ((1, 0, 4), -1)):
        q = ub @ (np.array(parent, dtype=float) + sign * vector) + 0.001 * rng.normal(size=3)
        satellites.append({'q': list(q), 'hkl': None, 'status': 'new', 'a3': UB.braggA3(q, K)})
    for p in lattice:
        p['hkl'] = None
    everything = lattice + satellites
    assert UB.indexPeaks(ub, everything, tolerance=0.05, propagation=vector) == len(everything)

    def turned(fit):
        relative = fit['ub'] @ np.linalg.inv(ub)
        return np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    without = UB.refine(CELL, everything, K)
    using = UB.refine(CELL, everything, K, useSatellites=True)
    assert without['count'] == 2 and using['count'] == 10 and using['satellites'] == 8
    assert turned(using) < 0.05
    assert using['fit']['rms'] < 0.003


def test_a_height_set_on_purpose_and_its_correction():
    U = rotation([0.3, 0.1, 1.0], 20.0)
    ub, _clean = simulate(U)
    true, assumed = 0.033, 0.030          # mounted 33 mm low/high, reduced as 30 mm
    peaks = []
    for h in range(-3, 4):
        for k_ in range(-3, 4):
            for l in range(-8, 9):
                if (h, k_, l) == (0, 0, 0):
                    continue
                target = ub @ np.array([h, k_, l], dtype=float)
                seen = measure(target, dz=true)
                if seen is None:
                    continue
                # what the reduction reports knowing of 30 mm: the same pixel,
                # looked at from there
                q0, a3 = seen
                pixel = UB.correctQ(q0, a3, K, dz=0.0)           # identity: q as reduced with nothing
                direction = R3(a3).T @ np.asarray(q0) + np.array([0.0, K, 0.0])
                direction /= np.linalg.norm(direction)
                where = RADIUS * direction / np.hypot(direction[0], direction[1])
                looked = where - np.array([0.0, 0.0, assumed])
                q = R3(a3) @ (K * looked / np.linalg.norm(looked) - np.array([0.0, K, 0.0]))
                peaks.append({'q': list(q), 'hkl': [h, k_, l], 'status': 'accepted', 'a3': a3})
    assert len(peaks) > 15
    fit = UB.refine(CELL, peaks, K, fitHeight=True, reducedHeight=assumed)
    assert fit['refused'] == ''
    assert abs(fit['height'] - (true - assumed)) < 2e-4, fit['height']
    # On a cylinder the heights add exactly: looking at a pixel from 30 mm
    # and then from 3 mm further is looking at it from 33 mm. So the fit needs
    # not be told what the data were reduced with, as long as the beam is not
    # taken to follow the sample.
    untold = UB.refine(CELL, peaks, K, fitHeight=True)
    assert abs(untold['height'] - fit['height']) < 1e-9


def test_the_three_monoclinic_settings_keep_their_right_angles():
    for cell, name, free in (([5.0, 6.0, 7.0, 90.0, 100.0, 90.0], 'monoclinic', 4),
                             ([5.0, 6.0, 7.0, 90.0, 90.0, 100.0], 'monoclinic (c unique)', 4),
                             ([5.0, 6.0, 7.0, 100.0, 90.0, 90.0], 'monoclinic (a unique)', 4),
                             ([5.0, 6.0, 7.0, 95.0, 100.0, 105.0], 'triclinic', 6)):
        system, start, expand = UB.cellConstraint(cell)
        assert system == name and len(start) == free
        assert np.allclose(expand(start), cell)


def test_strong_reflections_joined_by_their_tails_are_not_lost():
    # What happened on a test set: the strongest reflections stand on tails and on
    # a ring that is above threshold, all of it one cluster wider than any
    # reflection, and the cluster was dropped whole.
    x = np.arange(-3.0, 3.0001, 0.03)
    zc = np.arange(-0.15, 0.1501, 0.03)
    X, Y, Z = np.meshgrid(x, x, zc, indexing='ij')
    radius = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    volume = 1.0 + 0.02 * np.random.default_rng(3).normal(size=X.shape)
    volume += 2.0 * np.exp(-0.5 * ((radius - 2.0) / 0.03) ** 2)             # a ring nobody masked
    places = [(2.0, 0.0, 0.0, 400.0), (0.0, 2.0, 0.0, 300.0), (-1.41, 1.41, 0.0, 60.0), (1.0, 1.0, 0.03, 200.0)]
    for px, py, pz, height in places:
        volume += height * np.exp(-0.5 * (((X - px) ** 2 + (Y - py) ** 2 + (Z - pz) ** 2) / 0.04 ** 2))
    peaks, report = UB.searchVolume(volume, [x, x, zc])
    assert report['arcs'] >= 1 and report['split'] >= 3, report
    for px, py, pz, height in places:
        nearest = min(np.linalg.norm(np.array(p['q']) - [px, py, pz]) for p in peaks)
        assert nearest < 0.03, ((px, py, pz), nearest)
    # and the ring itself gives nothing: every peak is one of the four
    assert len(peaks) == len(places), [np.round(p['q'], 2) for p in peaks]
    # a ring alone is still dropped
    alone = 1.0 + 0.02 * np.random.default_rng(4).normal(size=X.shape) + 2.0 * np.exp(-0.5 * ((radius - 2.0) / 0.03) ** 2)
    peaks, report = UB.searchVolume(alone, [x, x, zc])
    assert peaks == [] and report['arcs'] >= 1, (len(peaks), report)


def test_ring_materials_by_symbol_and_an_unknown_one_is_an_error():
    assert UB.powderRings(['Al'], 4.0) == UB.powderRings(['aluminium'], 4.0)
    assert UB.powderRings(['Cu'], 4.0) == UB.powderRings(['copper'], 4.0)
    try:
        UB.powderRings(['steel'], 4.0)
    except ValueError as error:
        assert 'aluminium' in str(error)
    else:
        raise AssertionError('an unknown material was accepted, which means no mask')


def test_two_arms_of_a_star_are_two_propagation_vectors():
    # (1/3 1/3 d) and (1/3 1/3 -d) are not each other's negative: with one of
    # them given, half the satellites stay unindexed
    cell = [7.2, 7.2, 18.2, 90.0, 90.0, 120.0]
    ub = UB.bMatrix(cell)
    d = 0.085
    wanted = [[1 / 3, 1 / 3, d], [-1 / 3, -1 / 3, -d], [1 / 3, 1 / 3, -d], [2 / 3, 2 / 3, 6 + d], [1 - 1 / 3, 1 - 1 / 3, d]]
    peaks = [{'q': list(ub @ np.array(h)), 'hkl': None, 'status': 'new'} for h in wanted + [[1, 1, 0]]]
    assert UB.indexPeaks(ub, peaks, tolerance=0.02, propagation=[1 / 3, 1 / 3, d]) == 3
    assert [p['satellite'] for p in peaks] == [1, -1, 0, 0, 0, 0] and peaks[2]['hkl'] is None
    assert UB.indexPeaks(ub, peaks, tolerance=0.02, propagation=[[1 / 3, 1 / 3, d], [1 / 3, 1 / 3, -d]]) == 6
    assert [p['vector'] for p in peaks] == [1, 1, 2, 2, 2, 0], [p['vector'] for p in peaks]
    assert [p['satellite'] for p in peaks] == [1, -1, 1, -1, -1, 0], [p['satellite'] for p in peaks]
    for p, h in zip(peaks, wanted):
        assert np.allclose(p['hkl'], h)
    # k and -k are one vector, and a zero vector is none
    assert len(UB.propagationVectors([[1 / 3, 1 / 3, d], [-1 / 3, -1 / 3, -d], [0, 0, 0]])) == 1
    assert UB.propagationVectors(None) == [] and len(UB.propagationVectors([0, 0, 0.5])) == 1


def _turned(seed=0):
    """A rotation that is nothing special."""
    rng = np.random.default_rng(seed)
    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_an_orientation_without_a_seed_and_none_for_a_wrong_cell():
    cell = [4.8, 4.8, 15.7, 90.0, 90.0, 120.0]                 # made up
    B = UB.bMatrix(cell)
    truth = _turned(7) @ B
    rng = np.random.default_rng(1)
    k = [0.0, 0.0, 0.6]
    lattice = [h for h, _q in UB.allowedReflections(B, 4.5, 'R')][:40]
    hkls = [np.array(h, dtype=float) for h in lattice[::3]] + [np.array(h, dtype=float) + k for h in lattice[1::4]]
    peaks = [{'q': list(truth @ h + rng.normal(0.0, 0.004, 3)), 'hkl': None, 'status': 'new',
              'intensity': float(rng.uniform(1.0, 10.0))} for h in hkls]
    # and some that belong to nothing, weak
    peaks += [{'q': list(rng.normal(0.0, 1.5, 3)), 'hkl': None, 'status': 'new', 'intensity': 0.1} for _ in range(8)]
    found = UB.autoIndex(cell, peaks, centring='R', propagation=k)
    assert found['ok'] and found['count'] >= len(hkls) and found['intensityFraction'] > 0.95, found['message']
    # the same lattice, possibly in another of its settings: every true peak
    # is on a lattice point or satellite of the UB found, and the UB is a
    # rotation of B, never a mirror
    assert UB.indexPeaks(found['ub'], peaks, tolerance=0.03, centring='R', propagation=k) >= len(hkls)
    assert np.linalg.det(found['ub'] @ np.linalg.inv(B)) > 0.99
    for peak in peaks[:len(hkls)]:
        assert peak['hkl'] is not None and peak['residual'] < 0.03
    # a wrong cell fits a few peaks by chance, and that is refused
    wrong = UB.autoIndex([6.3, 6.3, 11.0, 90.0, 90.0, 120.0], peaks, centring='R', propagation=k)
    assert not wrong['ok'] and 'cell' in wrong['message'], wrong
    # without the propagation vector the satellites are not explained, with too few peaks nothing is
    assert UB.autoIndex(cell, peaks[:1])['ok'] is False
    # the plane to look at: c is where the rotation put it; two directions in the horizontal plane come back
    flat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ B
    p1, p2 = UB.planeVectors(flat)
    assert p1[2] == 0 and p2[2] == 0 and abs(np.cross(p1, p2)[2]) > 0, (p1, p2)


def test_a_cell_parameter_that_moves_is_named():
    cell = [4.8, 4.8, 15.7, 90.0, 90.0, 120.0]                 # made up
    longer = [4.8, 4.8, 16.6, 90.0, 90.0, 120.0]
    truth = _turned(3) @ UB.bMatrix(longer)
    hkls = [[1, 0, 1], [0, 1, 2], [1, 1, 0], [1, 1, 3], [2, 0, 2], [-1, 1, 1], [0, 2, 1], [2, -1, 3], [1, -2, 0], [0, 0, 3]]
    peaks = [{'q': list(truth @ np.array(h, dtype=float)), 'hkl': h, 'status': 'indexed', 'a3': 0.0} for h in hkls]
    fit = UB.refine(cell, peaks, 2.5, fitCell=True)
    assert abs(fit['cell'][2] - 16.6) < 0.01
    told = [w for w in fit['warnings'] if w.startswith('c moved')]
    assert len(told) == 1 and '15.7' in told[0] and not any(w.startswith('a moved') for w in fit['warnings']), fit['warnings']



def _planar(typed, true, hkls, noise=0.0005, seed=4, a3=0.0):
    truth = _turned(3) @ UB.bMatrix(true)
    rng = np.random.default_rng(seed)
    return [{'q': list(truth @ np.array(h, dtype=float) + noise * rng.normal(size=3)), 'hkl': h, 'status': 'indexed',
             'a3': a3} for h in hkls]


HK0 = [[h, k, 0] for h in range(-3, 4) for k in range(-3, 4) if (h, k) != (0, 0)]
H0L = [[h, 0, l] for h in range(-3, 4) for l in range(-3, 4) if (h, l) != (0, 0)]
TYPED = [5.3, 5.3, 6.1, 90.0, 90.0, 120.0]          # made up
TRUE = [5.33, 5.33, 6.04, 90.0, 90.0, 120.0]


def test_from_h_k_0_reflections_a_of_a_hexagonal_cell_is_refined_and_c_held_and_named_in_words():
    fit = UB.refine(TYPED, _planar(TYPED, TRUE, HK0), 2.5, fitCell=True)
    assert abs(fit['cell'][0] - 5.33) < 1e-3 and fit['cell'][1] == fit['cell'][0] and fit['cell'][2] == 6.1, fit['cell']
    assert fit['held'] == {'c': 'not determined by (h k 0) reflections'}
    assert [row['name'] for row in fit['cellRefined']] == ['a'] and fit['cellRefined'][0]['old'] == 5.3
    lines = UB.refinedLines(fit)
    assert len(lines) == 2 and re.fullmatch(r'refined a = 5\.3 -> 5\.3[23]\d*\(\d+\) AA', lines[0]), lines
    assert lines[1] == 'held c = 6.1 AA (not determined by (h k 0) reflections)'
    assert not any('number' in w for w in fit['warnings']), fit['warnings']
    assert fit['fit']['rms'] < 0.5 * fit['fitRotationOnly']['rms']


def test_from_h_0_l_reflections_a_and_c_are_refined_and_a_parameter_held_by_hand_is_named():
    peaks = _planar(TYPED, TRUE, H0L)
    fit = UB.refine(TYPED, peaks, 2.5, fitCell=True)
    assert fit['held'] == {} and [row['name'] for row in fit['cellRefined']] == ['a', 'c'] and fit['cellHeld'] == []
    assert abs(fit['cell'][0] - 5.33) < 1e-3 and abs(fit['cell'][2] - 6.04) < 1e-3
    held = UB.refine(TYPED, peaks, 2.5, fitCell=True, hold=('a',))
    assert held['cell'][0] == 5.3 and [row['name'] for row in held['cellRefined']] == ['c']
    assert UB.refinedLines(held)[1] == 'held a = 5.3 AA (unticked in What to refine)'
    with pytest.raises(ValueError, match='hold names cell parameters'):
        UB.refine(TYPED, peaks, 2.5, fitCell=True, hold=('length',))


def test_a_monoclinic_cell_from_h_k_0_holds_beta_which_is_tied_to_a_and_c_which_nothing_moves():
    typed, true = [6.0, 7.0, 8.0, 90.0, 105.0, 90.0], [6.05, 7.04, 8.0, 90.0, 105.0, 90.0]    # made up
    fit = UB.refine(typed, _planar(typed, true, HK0), 2.5, fitCell=True)
    assert fit['held'] == {'beta': 'not told apart from a by (h k 0) reflections',
                           'c': 'not determined by (h k 0) reflections'}, fit['held']
    assert [row['name'] for row in fit['cellRefined']] == ['a', 'b'] and fit['cell'][2:5] == [8.0, 90.0, 105.0]
    assert abs(fit['cell'][0] - 6.05) < 2e-3 and abs(fit['cell'][1] - 7.04) < 2e-3


def test_a_zero_that_a_turn_and_the_cell_take_up_together_is_held_by_its_multiple_correlation():
    """Found in the GUI: six reflections of one length with noise. No exact tie shows before the
    fit, the zero is 100 % correlated with the turn about the vertical and only 96 % with a, so no pair was held, and
    the zero ran to -100 deg and a to 5.2. Its multiple correlation with all the others, the turn included, holds it."""
    cell = [8.0, 8.0, 7.0, 90.0, 90.0, 120.0]           # made up
    family = [[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [2, -2, 0], [-2, 2, 0]]
    U = rotation([0.0, 0.0, 1.0], 110.0) @ rotation([1.0, 0.0, 0.0], 1.5)
    _ub, peaks = simulate(U, cell=cell, noise=0.002, seed=3, maxIndex=(2, 2, 2))
    six = [p for p in peaks if p['hkl'] in family]
    assert len(six) == 6
    fit = UB.refine(cell, six, K, fitZero=True, fitCell=True)
    assert fit['zero'] is None and abs(fit['cell'][0] - 8.0) < 0.01, (fit['zero'], fit['cell'])
    assert re.fullmatch(r'not told apart from a turn of the crystal by \(h k 0\) reflections \(R = 99\.[89] %\)|'
                        r'not told apart from a turn of the crystal by \(h k 0\) reflections \(R = 100\.0 %\)',
                        fit['zeroRefused']), fit['zeroRefused']
    assert fit['held'] == {'zero': fit['zeroRefused'], 'c': 'not determined by (h k 0) reflections'}
    # with a second length the zero is told apart and fitted
    two = [p for p in peaks if p['hkl'] in family + [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, -1, 0], [-1, 1, 0]]]
    fit = UB.refine(cell, two, K, fitZero=True, fitCell=True)
    assert 'zero' not in fit['held'] and abs(fit['zero']) < 0.1 and abs(fit['cell'][0] - 8.0) < 0.01, fit['held']


def test_what_to_refine_greys_what_the_reflections_do_not_determine_and_not_what_is_held_by_hand(monkeypatch):
    planar = _planar(TYPED, TRUE, HK0)
    assert UB.undetermined(TYPED, planar, 2.5) == {'c': 'not determined by (h k 0) reflections'}
    assert UB.undetermined(TYPED, _planar(TYPED, TRUE, H0L), 2.5, hold=('a',)) == {}
    assert UB.undetermined(TYPED, planar[:1], 2.5) == {}
    few = UB.undetermined(TYPED, planar[:4], 2.5, fitHeight=True)
    assert 'at least 6 reflections' in few['height'] and few['c'] == 'not determined by (h k 0) reflections'
    monkeypatch.setattr(flatPanel, 'CYLINDER', False)
    flat = UB.undetermined(TYPED, planar, 2.5, fitHeight=True, fitZero=True)
    assert flat['height'] == UB.HEIGHT_ON_PANEL and 'c' in flat
    assert flat['zero'] == 'the geometry of the panel is not known: load the files'


def test_a_value_with_its_error_and_a_set_of_reflections_in_words():
    assert UB.withError(5.3412, 0.0021) == '5.341(2)' and UB.withError(5.3412, 0.0012) == '5.3412(12)'
    assert UB.withError(0.0523, 0.0091) == '0.052(9)' and UB.withError(123.4, 3.0) == '123(3)'
    assert UB.withError(1.2345, 0.0199) == '1.23(2)' and UB.withError(5.3412, float('nan')) == '5.341'
    assert UB.reflectionSet(HK0) == '(h k 0) reflections' and UB.reflectionSet(H0L) == '(h 0 l) reflections'
    assert UB.reflectionSet([[1, 1, 0], [2, 2, 1], [0, 0, 1]]) == '(h h l) reflections'
    assert UB.reflectionSet([[1, -1, 0], [1, -1, 2]]) == '(h -h l) reflections'
    assert UB.reflectionSet([[1, 0, 0], [2, 0, 0]]) == 'reflections along one line'
    assert UB.reflectionSet([[1, 1, 1], [1, 0, -1], [2, 1, 0]]) == 'reflections of one plane (zone axis [1 -2 1])'
    assert UB.reflectionSet([[1, 2, 3], [0, 1, 0], [1, 0, 1]]) == 'these reflections'


def _blobs(places, width=0.02, background=1.0, noise=0.02, seed=0, step=0.03, half=1.5, halfZ=0.3):
    x = np.arange(-half, half + 1e-9, step)
    zc = np.arange(-halfZ, halfZ + 1e-9, step)
    X, Y, Z = np.meshgrid(x, x, zc, indexing='ij')
    volume = background + noise * np.random.default_rng(seed).normal(size=X.shape)
    for px, py, pz, height in places:
        volume += height * np.exp(-0.5 * ((X - px) ** 2 + (Y - py) ** 2 + (Z - pz) ** 2) / width ** 2)
    return volume, [x, x, zc]


def test_close_reflections_are_two_and_a_weak_one_next_to_a_strong_one_is_found():
    # what the search is for: satellites of a small propagation vector
    for apart in (0.09, 0.12, 0.18):
        volume, centres = _blobs([(0.5, 0.0, 0.0, 20.0), (0.5 + apart, 0.0, 0.0, 20.0)])
        peaks, report = UB.searchVolume(volume, centres)
        # at 0.18 they are two clusters; closer they touch, and are divided at the dip
        assert len(peaks) == 2 and (report['divided'] >= 1 or apart > 0.15), (apart, len(peaks), report['message'])
        found = sorted(p['q'][0] for p in peaks)
        assert abs(found[0] - 0.5) < 0.012 and abs(found[1] - 0.5 - apart) < 0.012, (apart, found)
    # two voxels apart is one peak, and nothing can be done about it at this voxel
    volume, centres = _blobs([(0.5, 0.0, 0.0, 20.0), (0.56, 0.0, 0.0, 20.0)])
    assert len(UB.searchVolume(volume, centres)[0]) == 1
    # ... which is why the voxel follows the propagation vector: the pair of CsCuCl3 at +-0.085 along c*
    cell = [7.141, 7.141, 18.051, 90.0, 90.0, 120.0]
    voxel = UB.searchVoxel(cell, [[1 / 3, 1 / 3, 0.085], [1 / 3, 1 / 3, -0.085]])
    assert abs(voxel - 2 * 0.085 * 2 * np.pi / 18.051 / 4) < 1e-6 and UB.searchVoxel(cell, None) == 0.03
    assert UB.searchVoxel(cell, [0, 0, 0.5]) == 0.03                     # 0.17 1/AA apart: the usual voxel will do
    # (peaks of width 0.012: at 0.02 the two are three sigma apart and have no dip to speak of)
    volume, centres = _blobs([(0.5, 0.0, 0.0, 20.0), (0.56, 0.0, 0.0, 20.0)], width=0.012, step=0.015, half=1.0, halfZ=0.15)
    peaks, report = UB.searchVolume(volume, centres)
    assert len(peaks) == 2, report['message']
    # a weak reflection next to a strong one, a tenth of it, 0.18 1/AA away
    volume, centres = _blobs([(0.5, 0.0, 0.0, 200.0), (0.68, 0.0, 0.0, 20.0)])
    peaks, report = UB.searchVolume(volume, centres)
    assert len(peaks) == 2 and abs(sorted(p['q'][0] for p in peaks)[1] - 0.68) < 0.012, report['message']
    # noise on one broad peak does not make two of it
    volume, centres = _blobs([(0.5, 0.0, 0.0, 20.0)], width=0.08, noise=0.5, seed=3)
    assert len(UB.searchVolume(volume, centres)[0]) == 1


def test_a_peak_cut_by_the_end_of_the_data_is_marked():
    volume, centres = _blobs([(0.5, 0.0, 0.3, 20.0), (-0.5, 0.0, 0.0, 20.0), (0.0, 0.7, 0.12, 20.0)], width=0.04)
    peaks, _report = UB.searchVolume(volume, centres)
    assert len(peaks) == 3
    by = dict((round(p['q'][0], 1), p) for p in peaks)
    assert by[0.5]['edge'] and not by[-0.5]['edge'] and not by[0.0]['edge']
    # and it is pulled inwards, which is why it is marked
    assert by[0.5]['q'][2] < 0.29
    # the same next to voxels that were not measured
    volume[:, :, :] = np.where(np.abs(centres[0])[:, None, None] < 0.2, np.nan, volume)
    volume2, centres = _blobs([(0.24, 0.0, 0.0, 20.0)], width=0.04)
    volume2[np.abs(centres[0]) < 0.2] = np.nan
    peaks, _report = UB.searchVolume(volume2, centres)
    assert len(peaks) == 1 and peaks[0]['edge']


def test_the_propagation_vector_is_refined_on_its_satellites():
    cell = [7.2, 7.2, 18.2, 90.0, 90.0, 120.0]
    ub = _turned(5) @ UB.bMatrix(cell)
    d = 0.0853
    rng = np.random.default_rng(2)
    arms = [np.array([1 / 3, 1 / 3, d]), np.array([1 / 3, 1 / 3, -d])]
    hkls = [np.array(g, dtype=float) + s * arms[a] for a in (0, 1) for s in (1, -1)
            for g in ([0, 0, 0], [0, 0, 6], [1, 1, 0], [1, 0, 1], [0, 1, 2])]
    peaks = [{'q': list(ub @ h + rng.normal(0.0, 0.002, 3)), 'hkl': None, 'status': 'new'} for h in hkls]
    peaks += [{'q': list(ub @ np.array(g, dtype=float)), 'hkl': None, 'status': 'new'} for g in ([1, 1, 0], [0, 0, 6])]
    start = [[1 / 3, 1 / 3, 0.07], [1 / 3, 1 / 3, -0.07]]
    assert UB.indexPeaks(ub, peaks, 0.05, 'P', start) == len(peaks)
    found = UB.refinePropagation(ub, peaks, start)
    assert found['free'] == [[False, False, True]] * 2 and found['counts'] == [10, 10] and not found['message']
    for vector, sigma, sign in zip(found['vectors'], found['sigmas'], (1, -1)):
        assert vector[0] == 1 / 3 and vector[1] == 1 / 3                       # held
        assert abs(vector[2] - sign * d) < 4 * sigma[2] and sigma[2] < 0.004, (vector, sigma)
        assert np.isnan(sigma[0]) and np.isnan(sigma[1])
    assert found['rmsAfter'] < 0.7 * found['rmsBefore']
    # all three free, on request
    UB.indexPeaks(ub, peaks, 0.05, 'P', found['vectors'])
    every = UB.refinePropagation(ub, peaks, found['vectors'], free=[[True] * 3] * 2)
    assert np.allclose(every['vectors'][0], arms[0], atol=0.002) and np.isfinite(every['sigmas'][0]).all()
    # a commensurate vector has nothing free, and says what to do
    UB.indexPeaks(ub, peaks, 0.2, 'P', [1 / 3, 1 / 3, 0])
    nothing = UB.refinePropagation(ub, peaks, [1 / 3, 1 / 3, 0])
    assert 'simple fraction' in nothing['message'] and nothing['vectors'] == [[1 / 3, 1 / 3, 0.0]]
    assert UB.simpleFraction(1 / 3) == (1, 3) and UB.simpleFraction(0.5) == (1, 2) and UB.simpleFraction(0.085) is None



def test_the_friedel_spread_is_the_sample_one_and_one_pair_gives_no_error():
    """Ported from DMC to ZEBRA: the spread of the Friedel shifts was np.std with ddof = 0,
    and 0 for one pair. By hand: shifts 0.010 and 0.016 1/AA give a sample standard deviation of 0.006 / sqrt(2), an
    error of the mean of 0.003 1/AA, and so a height error of 0.003 R / K (beam on the centre)."""
    def pair(hkl, qz, shift):
        h = np.asarray(hkl, dtype=float)
        return [{'q': [0.5 * h[0], 0.5 * h[1], qz + shift], 'hkl': list(hkl), 'status': 'accepted'},
                {'q': [-0.5 * h[0], -0.5 * h[1], -qz + shift], 'hkl': [-v for v in hkl], 'status': 'accepted'}]
    found = UB.friedelOffset(pair([1, 0, 0], 0.2, 0.010) + pair([0, 1, 0], 0.1, 0.016), k=K)
    assert abs(found['offset'] - 0.013) < 1e-12 and abs(found['height'] - 0.013 * RADIUS / K) < 1e-12
    assert abs(found['spread'] - 0.006 / np.sqrt(2.0)) < 1e-12, found['spread']
    assert abs(found['heightSigma'] - 0.003 * RADIUS / K) < 1e-12, found
    one = UB.friedelOffset(pair([1, 0, 0], 0.2, 0.010), k=K)
    assert abs(one['height'] - 0.010 * RADIUS / K) < 1e-12
    assert one['spread'] is None and one['heightSigma'] is None, one



def _seenOnDMC(q, k, radius, side, dz=0.0, zero=0.0, reduced=0.0):
    """Forward model of DMC, beam on the centre: (q, a3) that a reduction which put the sample at the height `reduced`
    and knew no 2theta zero reports for a reflection really at q, with the sample really dz higher and the detector
    really `zero` deg further on (in the sense of DataFile.twoThetaOffset). The ray leaves (0, 0, reduced + dz) and
    meets the cylinder of pixels; the reduction sees that pixel from (0, 0, reduced), turned back by the zero."""
    q = np.asarray(q, dtype=float)
    a3 = UB.braggA3(q, k, side=side)
    turn = UB.rotationA3(a3)
    kf = turn.T @ q + np.array([0.0, k, 0.0])
    assert abs(np.linalg.norm(kf) - k) < 1e-9 * k
    d = kf / np.linalg.norm(kf)
    pixel = np.array([0.0, 0.0, reduced + dz]) + radius / np.hypot(d[0], d[1]) * d
    c, s = np.cos(np.deg2rad(-zero)), np.sin(np.deg2rad(-zero))
    believed = np.array([c * pixel[0] - s * pixel[1], s * pixel[0] + c * pixel[1], pixel[2] - reduced])
    return turn @ (k * believed / np.linalg.norm(believed) - np.array([0.0, k, 0.0])), float(a3)


def test_the_peaks_are_moved_by_the_height_and_zero_of_a_refinement_as_refine_moved_them():
    """Ported from DMC to ZEBRA's DMC code (DMC's test of the button needs DMC's tutorial
    scans, which this package does not read): Refine UB fitted the UB to the positions moved by the refined height and
    zero, and refined the propagation vector on the positions as measured. correctedPeaks moves copies of the peaks as
    refine moved them. Forward model: the sample 3 mm higher and the detector 0.05 deg further on than a reduction with
    the sample at 2 mm knew; refine finds both, and the moved peaks are where the reflections are."""
    cell = [5.0, 6.0, 7.0, 90.0, 90.0, 90.0]            # made up
    true = rotation((0.0, 0.0, 1.0), 20.0) @ UB.bMatrix(cell)
    dz, zero, reduced = 0.003, 0.05, 0.002
    peaks = []
    for hkl in [(1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (0, 2, 0), (-1, 2, 0), (2, -1, 0), (2, 1, 0)]:
        for sign in (1, -1):
            index = [sign * v for v in hkl]
            q, a3 = _seenOnDMC(true @ np.array(index, dtype=float), K, RADIUS, 1.0, dz=dz, zero=zero, reduced=reduced)
            peaks.append({'q': [float(v) for v in q], 'hkl': index, 'a3': a3, 'status': 'accepted'})
    fit = UB.refine(cell, peaks, K, fitHeight=True, fitZero=True, radius=RADIUS, reducedHeight=reduced)
    assert abs(fit['height'] - dz) < 1e-6 and abs(fit['zero'] - zero) < 1e-4, (fit['height'], fit['zero'])
    assert (fit['k'], fit['radius'], fit['reducedHeight']) == (K, RADIUS, reduced)
    moved = UB.correctedPeaks(peaks, fit)
    assert max(np.linalg.norm(np.asarray(m['q']) - true @ np.asarray(p['hkl'], float)) for m, p in zip(moved, peaks)) < 1e-5
    assert min(np.linalg.norm(np.asarray(p['q']) - true @ np.asarray(p['hkl'], float)) for p in peaks) > 1e-3   # as seen
    assert all(m is not p for m, p in zip(moved, peaks))
    # nothing refined that moves a peak, or a peak without its A3: copied as it is
    assert [m['q'] for m in UB.correctedPeaks(peaks, dict(fit, height=None, zero=None))] == [p['q'] for p in peaks]
    assert UB.correctedPeaks([dict(peaks[0], a3=None)], fit)[0]['q'] == peaks[0]['q']



def test_the_refine_report_gives_the_zero_and_the_friedel_height_on_top_of_what_is_set():
    """Ported from DMC to ZEBRA's DMC code (DMC's test needs its tutorial scans): the
    report printed the 2theta zero as '0 -> x' whatever zero the data carried, and the Friedel height as a total with
    the scatter of the pairs as its error. The zero is now 'set -> set + change', as Apply puts it on the data, and the
    Friedel height is on top of the height that is set, with the error of the mean, std(ddof=1) / sqrt(n), by hand
    from the pairs; one pair gives no error. Forward model: set height 2 mm and zero 0.1 deg; really 1 mm higher and
    0.05 deg further on."""
    import types
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    cell = [5.0, 6.0, 7.0, 90.0, 90.0, 90.0]            # made up
    true = rotation((0.0, 0.0, 1.0), 20.0) @ UB.bMatrix(cell)
    rng = np.random.RandomState(4)
    peaks = []
    for hkl in [(1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (0, 2, 0), (-1, 2, 0), (2, -1, 0), (2, 1, 0)]:
        for sign in (1, -1):
            index = [sign * v for v in hkl]
            q, a3 = _seenOnDMC(true @ np.array(index, dtype=float), K, RADIUS, 1.0, dz=0.001, zero=0.05, reduced=0.002)
            peaks.append({'q': [float(v) for v in q + rng.normal(0.0, 0.0002, 3)], 'hkl': index, 'a3': a3,
                          'status': 'accepted'})
    fit = UB.refine(cell, peaks, K, fitHeight=True, fitZero=True, radius=RADIUS, reducedHeight=0.002)
    df = types.SimpleNamespace(sample=types.SimpleNamespace(UB=fit['ubRotationOnly']), sampleOffsetZ=0.002,
                               twoThetaOffset=0.1)
    seed = UB.residuals(fit['ubRotationOnly'], [(p['hkl'], p['q']) for p in peaks])
    friedel = UB.friedelOffset(peaks, k=K, radius=RADIUS)
    tab = types.SimpleNamespace(main=types.SimpleNamespace(ds=[]))       # describeFit asks the window for nothing else
    text = '\n'.join(dmc_gui.UBTab.describeFit(tab, seed, fit, friedel, df))
    line = re.search(r'\n2theta zero          : \+0\.100 -> ([+-][0-9.]+)\(\d+\) deg \(a correction of ([+-][0-9.]+)'
                     r'\(\d+\) deg\)\n', text)
    assert line, text
    new, change = float(line.group(1)), float(line.group(2))
    assert abs(new - (0.1 + change)) < 2e-3 and abs(new - 0.15) < 0.01, (new, change)
    shifts = np.array([row['offset'] for row in friedel['pairs']])
    error = 1e3 * np.std(shifts, ddof=1) / np.sqrt(len(shifts)) * RADIUS / K
    line = re.search(r'\nFriedel pairs        : (\d+), height ([+-][0-9.]+) \+- ([0-9.]+) mm on top of the \+2\.00 mm '
                     r'that is set', text)
    assert line and int(line.group(1)) == len(shifts) == 8, text
    assert abs(float(line.group(2)) - 1.0) < 0.1 and line.group(3) == '%.2f' % error, (line.group(0), error)
    one = UB.friedelOffset([p for p in peaks if tuple(p['hkl']) in ((1, 0, 0), (-1, 0, 0))], k=K, radius=RADIUS)
    text = '\n'.join(dmc_gui.UBTab.describeFit(tab, seed, fit, one, df))
    assert re.search(r'\nFriedel pairs        : 1, height [+-][0-9.]+ mm on top of the \+2\.00 mm that is set \(no '
                     r'error from one pair\)', text), text
