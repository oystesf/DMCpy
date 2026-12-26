# SPDX-License-Identifier: GPL-3.0-or-later
"""The functions the planner of DMC calls, for the lit part of a flat panel where its arm stands: against brute force."""
import ast
import os

import numpy as np
import pytest
from matplotlib.path import Path

from DMCpyZEBRA import flatPanel
from DMCpyZEBRA.gui import dmccore
from zebraRefusals import BI, D, UB0, load, made, window

ROWS, COLUMNS = flatPanel.LIT_ROWS, flatPanel.LIT_COLUMNS
#: mm: the made-up files say 538 mm, and the panel is put at the file's distance less 20 mm
SIZE, OFFSET, DISTANCE = (0.734, 1.4809), (128.0, 64.0), 518.0
ARMS = [(24.0, 0.0), (24.0, 10.0), (24.0, 20.0), (-30.0, 10.0)]


@pytest.fixture(autouse=True)
def nothingInUse():
    dmccore.usePanel(None)
    yield
    dmccore.usePanel(None)


def scan(folder, gamma=24.0, nu=0.0, name='zebra2026n000001.hdf', **other):
    df = made(folder, name, **dict({D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([nu])}, **other))
    dmccore.usePanel(df)
    return df


def lit(kf, gamma, nu, margin=0.0):
    """Whether a scattered beam ends on the lit part, so many pixels inside its edge: with rotation matrices, not the package."""
    g, n = np.radians([gamma, nu])
    up = np.array([[1, 0, 0], [0, np.cos(n), -np.sin(n)], [0, np.sin(n), np.cos(n)]])
    about = np.array([[np.cos(g), np.sin(g), 0], [-np.sin(g), np.cos(g), 0], [0, 0, 1]])
    x, y, z = (about @ up).T @ kf
    column, row = DISTANCE * x / y / SIZE[0] + OFFSET[0], DISTANCE * z / y / SIZE[1] + OFFSET[1]
    return y > 0 and ROWS[0] - 0.5 + margin < row < ROWS[1] + 0.5 - margin and COLUMNS[0] - 0.5 + margin < column < COLUMNS[1] + 0.5 - margin


def beam(Q, a3, k):
    a = np.radians(a3)
    return np.array([np.cos(a) * Q[0] - np.sin(a) * Q[1], np.sin(a) * Q[0] + np.cos(a) * Q[1] + k, Q[2]])


def solutions(Q, k):
    """The A3 at which a place has a scattered beam of the right length, found by turning it in small steps."""
    grid = np.arange(0.0, 360.5, 0.5)
    off = lambda a3: np.linalg.norm(beam(Q, a3, k)) - k
    values = np.linalg.norm(beam(Q[:, None] * np.ones(len(grid)), grid, k), axis=0) - k
    found = []
    for i in np.flatnonzero(values[:-1] * values[1:] < 0):
        low, high = grid[i], grid[i + 1]
        for _ in range(45):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if off(low) * off(middle) > 0 else (low, middle)
        found.append(0.5 * (low + high))
    return found


@pytest.mark.parametrize('gamma, nu', ARMS)
@pytest.mark.parametrize('start, stop', [(0.0, 30.0), (350.0, 60.0), (0.0, 360.0)])
def test_a_place_of_the_map_is_in_the_region_exactly_if_the_lit_panel_sees_it(tmp_path, gamma, nu, start, stop):
    df = scan(tmp_path, gamma, nu)
    k = float(df.Ki)
    qz = k * np.sin(np.radians(nu))                         # the layer of the middle of the panel
    x, y = dmccore.sweptRegion(*dmccore.qRange(df.twoTheta, k), k, start, stop, qz=qz)
    shape, reach = Path(np.array([x, y]).T), 1.15 * np.hypot(x, y).max()
    width = stop - start if stop > start else stop + 360.0 - start
    seen = {True: 0, False: 0}
    for point in np.random.default_rng(1).uniform(-reach, reach, (800, 2)):
        Q = np.array([*point, qz])
        found = solutions(Q, k)
        safe = any(lit(beam(Q, a, k), gamma, nu, 1.0) and (width == 360 or 0.3 < (a - start) % 360 < width - 0.3) for a in found)
        possible = any(lit(beam(Q, a, k), gamma, nu, -1.0) and (width == 360 or (a - start + 0.3) % 360 < width + 0.6) for a in found)
        if safe == possible:                                # not within a pixel or 0.3 degree of an edge
            seen[safe] += 1
            assert bool(shape.contains_point(point)) == safe, point
    assert seen[True] > 10 and seen[False] > 100


def test_a_raised_panel_does_not_reach_the_horizontal_plane(tmp_path):
    df = scan(tmp_path, 24.0, 13.0)
    assert len(dmccore.sweptRegion(0.0, 9.0, df.Ki, 0.0, 30.0)[0]) == 0


@pytest.mark.parametrize('gamma, nu', ARMS)
def test_the_A3_of_a_place_is_that_at_which_the_panel_sees_it(tmp_path, gamma, nu):
    df = scan(tmp_path, gamma, nu)
    for row, column in ((20, 30), (64, 128), (110, 225)):
        for frame in (0, 7):
            Q = df.rotMat[:, :, frame] @ df.q_temp[:, row, column]
            a3, length = dmccore.a3OfPoint(Q[0], Q[1], df.Ki, qz=Q[2])
            assert abs((a3 - df.A3[frame] + 180) % 360 - 180) < 1e-4 and abs(length - np.hypot(Q[0], Q[1])) < 1e-9


@pytest.mark.parametrize('factor', [1.0, 1.4])
def test_the_range_of_Q_is_that_of_the_lit_pixels(tmp_path, factor):
    df = scan(tmp_path, 24.0, 10.0)
    q = np.linalg.norm(df.q_temp, axis=0)[ROWS[0]:ROWS[1] + 1, COLUMNS[0]:COLUMNS[1] + 1] * factor
    np.testing.assert_allclose(dmccore.qRange(df.twoTheta, factor * df.Ki), (q.min(), q.max()))


@pytest.mark.parametrize('gamma, nu', ARMS)
@pytest.mark.parametrize('factor', [1.0, 1.4])
def test_the_reflections_are_those_that_come_onto_the_lit_panel(tmp_path, gamma, nu, factor):
    df = scan(tmp_path, gamma, nu)
    k = factor * float(df.Ki)
    expected = []
    for hkl in ((h, k_, l) for h in range(-4, 5) for k_ in range(-4, 5) for l in range(-3, 4) if (h, k_, l) != (0, 0, 0)):
        Q = 2 * np.pi * UB0 @ np.array(hkl, float)
        expected += [(hkl, a3) for a3 in solutions(Q, k) if lit(beam(Q, a3, k), gamma, nu)]

    class Crystal(object):
        calculateHKLToQxQyQz = staticmethod(lambda H, K, L: 2 * np.pi * UB0 @ np.array([H, K, L], float))
    every = dmccore.reachableReflections(Crystal, k, 0.0, 99.0, radius=df.radius, hklMax=(4, 4, 3), a3Branch=-30.0)
    found = [r for r in every if r['reached']]
    assert len(found) == len(expected) > 0
    for r in found:
        assert -30.0 <= r['A3'] < 330.0
        assert any(hkl == (r['H'], r['K'], r['L']) and abs((a3 - r['A3'] + 180) % 360 - 180) < 1e-4 for hkl, a3 in expected)
    middle = np.median([r['q'] for r in every])
    assert dmccore.reachableReflections(Crystal, k, 0.0, middle, hklMax=(4, 4, 3), a3Branch=-30.0) == [r for r in every if r['q'] <= middle]


@pytest.mark.parametrize('gamma, nu', ARMS)
def test_the_planner_has_the_layer_of_the_shell_within_the_half_height_of_the_panel_whatever_the_arm(tmp_path, gamma, nu):
    # the planner predicts all the peaks around; a reflection the lit panel does not reach where the arm
    # stands is there with the A3 that brings it to the side of the arm, and is not 'reached'
    df = scan(tmp_path, gamma, nu)
    k = float(df.Ki)
    qMin, qMax = dmccore.qRange(df.twoTheta, k)
    found = dmccore.reachableReflections(df.sample, k, qMin, qMax, hklMax=(6, 6, 3), a3Branch=-30.0)
    half = np.arctan(max(OFFSET[1] - ROWS[0] + 0.5, ROWS[1] + 0.5 - OFFSET[1]) * SIZE[1] / DISTANCE)
    layer, reached = set(), set()
    for hkl in ((h, k_, l) for h in range(-6, 7) for k_ in range(-6, 7) for l in range(-3, 4) if (h, k_, l) != (0, 0, 0)):
        Q = 2 * np.pi * UB0 @ np.array(hkl, float)
        if not qMin <= np.linalg.norm(Q) <= qMax or not solutions(Q, k):
            continue
        if abs(Q[2]) <= k * np.sin(half):
            layer.add(hkl)
        if any(lit(beam(Q, a3, k), gamma, nu) for a3 in solutions(Q, k)):
            reached.add(hkl)
    assert {(h, k_, 0) for h, k_, l in layer} == {hkl for hkl in layer} and len(layer) > 10
    assert {(r['H'], r['K'], r['L']) for r in found} == layer | reached
    assert {(r['H'], r['K'], r['L']) for r in found if r['reached']} == reached
    for r in found:
        if not r['reached']:
            kf = beam(2 * np.pi * UB0 @ np.array([r['H'], r['K'], r['L']], float), r['A3'], k)
            assert abs(np.linalg.norm(kf) - k) < 1e-9 * k and np.sign(kf[0]) == np.sign(gamma) and -30.0 <= r['A3'] < 330.0


@pytest.mark.parametrize('name', ['qRange', 'reachableReflections', 'sweptRegion', 'a3OfPoint', 'hklBounds', 'inPlane', 'wrapInto', 'mergeSegments'])
def test_the_arguments_are_those_of_DMC(name):
    theirs = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'DMCpy', 'DMCpy', 'src', 'DMCpy', 'gui', 'dmccore.py')
    if not os.path.exists(theirs):
        pytest.skip('no DMCpy beside')

    def arguments(path):
        node, = [n for n in ast.parse(open(path, encoding='utf8').read()).body if isinstance(n, ast.FunctionDef) and n.name == name]
        return [a.arg for a in node.args.args], [ast.unparse(d) for d in node.args.defaults]
    (names, defaults), (ours, oursDefaults) = arguments(theirs), arguments(dmccore.__file__)
    more = len(ours) - len(names)
    assert ours[:len(names)] == names and oursDefaults[:len(oursDefaults) - more] == defaults


CALLS = {'qRange': lambda df: dmccore.qRange(df.twoTheta, df.Ki), 'sweptRegion': lambda df: dmccore.sweptRegion(0.0, 5.0, df.Ki, 0.0, 30.0),
         'a3OfPoint': lambda df: dmccore.a3OfPoint(1.0, 0.0, df.Ki), 'reachableReflections': lambda df: dmccore.reachableReflections(df.sample, df.Ki, 0.0, 5.0)}


@pytest.mark.parametrize('name', sorted(CALLS))
def test_a_bisecting_scan_and_no_file_are_refused_with_words(tmp_path, name):
    df = scan(tmp_path, **BI)
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*bisecting'):
        CALLS[name](df)
    dmccore.usePanel(None)
    with pytest.raises(ValueError, match='arm of the detector'):
        CALLS[name](df)


def test_the_window_gives_the_arm_of_the_first_file(window, tmp_path):
    one, two = scan(tmp_path, 24.0), scan(tmp_path, 60.0, name='zebra2026n000002.hdf')
    expected = dmccore.qRange(two.twoTheta, two.Ki)
    load(window, one, two)
    assert dmccore.qRange(two.twoTheta, two.Ki)[1] < expected[0]
    load(window, two, one)
    assert dmccore.qRange(two.twoTheta, two.Ki) == expected


def test_the_planner_follows_the_centring_of_the_ub_tab(window, tmp_path):
    """The centring is taken from the UB tab: the Planner tab listed reflections the
    centring forbids. With I only h + k + l even, with R only -h + k + l a multiple of 3, with P all; with the UB of the
    file and with the typed cell."""
    load(window, scan(tmp_path))
    window.sampleTab.ubApplied = True                   # the file's UB, as after Apply UB
    planner, ub = window.plannerTab, window.ubTab

    def listed():
        planner.reflections = []
        planner.compute()
        return [(int(round(r['H'])), int(round(r['K'])), int(round(r['L']))) for r in planner.reflections]
    for mode in (0, 1):
        planner.orientCombo.setCurrentIndex(mode)
        ub.centring.setCurrentText('P')
        every = listed()
        assert sum(1 for hkl in every if sum(hkl) % 2) > 3 and sum(1 for h, k, l in every if (-h + k + l) % 3) > 3, (mode, every)
        ub.centring.setCurrentText('I')
        assert listed() == [hkl for hkl in every if sum(hkl) % 2 == 0], mode
        ub.centring.setCurrentText('R')
        assert listed() == [(h, k, l) for h, k, l in every if (-h + k + l) % 3 == 0], mode
    assert window.complaints == []
