# SPDX-License-Identifier: GPL-3.0-or-later
"""Our own reflection list for the point detector. It holds the reflections a lattice allows (its centring only) and
their satellites, inside limits of hkl, of sin(theta)/lambda and of the angles of ZEBRA, with their angles in normal
beam or bisecting. The list is sorted in steps with a snake order, and read and written as the .hkl and .mhkl lists
that NICOS reads.

There are no space-group extinctions beyond the centring, and no structure factors: F2 is written as 1.

Angles (degrees) from v = UB h (UB without 2 pi; Busing and Levy, Acta Cryst. 22, 457 (1967)), lambda the wavelength:
  normal beam: nu = asin(lambda v_z), cos gamma = (2 - lambda^2 |v|^2) / (2 cos nu) with gamma > 0, and omega the
  rotation about z that turns Q(gamma, nu) onto v (cclPlane: v = Rz(omega) Q). The 20 real lists that give angles agree
  to 0.0005 degrees, the rounding of their three decimals.
  bisecting: 2theta from Bragg's law, omega = theta, chi = 180 - atan2(v_z, sqrt(v_x^2 + v_y^2)), phi = atan2(v_y, v_x)
  + 180. This is the setting ZEBRA uses; pyzebra 0.7.12's angles of a reflection, run from outside, are the same.
An angle that turns (omega, chi, phi) is moved by 360 degrees into its limits when that helps.

Sort. The levels are angles in an order, each with a step. At every level but the last, the reflections of a group go
into bins of the step: from floor(min) upward when the level runs up, from ceil(max) downward when it runs down. The
level below runs up in the first bin passed at this level, down in the next, and so on through the whole list (empty
bins count). The last level is in order of its value. This is pyzebra 0.7.12's order: 20 sorts of 4 real lists, run
from outside, are the same. Every reflection is kept, where pyzebra drops one that lies exactly on the upper edge of
its bins.

The files: one reflection per line, h k l F2 and the angles (gamma omega nu, or 2theta omega chi phi), as NICOS's lists
of ZEBRA. Whole-number h k l as %4d (.hkl), others as %9.4f (.mhkl); F2 %12.5f; angles %10.3f; no header (a
line starting with ! is a comment when read).
"""
import os

import numpy as np

from DMCpyZEBRA.UB import CENTRING

#: the angles of each mode, in the order of the files
ANGLES = {'nb': ('gamma', 'omega', 'nu'), 'bi': ('2theta', 'omega', 'chi', 'phi')}
#: limits of a new list: normal beam from ZEBRA's zebraNB.geom (without its offsets); bisecting wide open
LIMITS = {'nb': {'gamma': (-5.0, 110.0), 'omega': (-180.0, 120.0), 'nu': (-21.0, 21.65)},
          'bi': {'2theta': (0.0, 120.0), 'omega': (-180.0, 180.0), 'chi': (-360.0, 360.0), 'phi': (-360.0, 360.0)}}
#: the angles that turn, and can be moved by 360 degrees
TURNING = ('omega', 'chi', 'phi')
#: the sort of a new list: angles in order and their steps (degrees)
SORT = {'nb': (('gamma', 5.0), ('nu', 5.0), ('omega', 5.0)),
        'bi': (('2theta', 5.0), ('chi', 5.0), ('phi', 5.0), ('omega', 5.0))}
CENTRINGS = tuple(CENTRING)
F2 = 1.0
#: the least step of the sort (degrees): finer bins only take time
MIN_STEP = 0.001
#: the most lattice points a list may look through
MAX_POINTS = 2000000


def normalBeam(ub, wavelength, hkl):
    """gamma, omega, nu (n x 3, degrees) of hkl (n x 3); nan where they cannot be reached."""
    v = np.atleast_2d(np.asarray(hkl, dtype=float)) @ np.asarray(ub, dtype=float).T
    with np.errstate(invalid='ignore'):
        nu = np.arcsin(wavelength * v[:, 2])
        gamma = np.arccos((2.0 - (wavelength * np.linalg.norm(v, axis=1)) ** 2) / (2.0 * np.cos(nu)))
    q = np.column_stack([np.sin(gamma) * np.cos(nu), np.cos(gamma) * np.cos(nu) - 1.0])
    omega = np.degrees(np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(q[:, 1], q[:, 0]))
    return np.column_stack([np.degrees(gamma), (omega + 180.0) % 360.0 - 180.0, np.degrees(nu)])


def bisecting(ub, wavelength, hkl):
    """2theta, omega, chi, phi (n x 4, degrees) of hkl in ZEBRA's setting; nan where 2theta cannot be reached."""
    v = np.atleast_2d(np.asarray(hkl, dtype=float)) @ np.asarray(ub, dtype=float).T
    with np.errstate(invalid='ignore'):
        theta = np.degrees(np.arcsin(np.linalg.norm(v, axis=1) * wavelength / 2.0))
    chi = 180.0 - np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))
    phi = np.degrees(np.arctan2(v[:, 1], v[:, 0])) + 180.0
    return np.column_stack([2.0 * theta, theta, chi, (phi + 180.0) % 360.0 - 180.0])


def angles(ub, wavelength, hkl, mode):
    """{angle: array} of hkl in a mode ('nb' or 'bi')."""
    values = normalBeam(ub, wavelength, hkl) if mode == 'nb' else bisecting(ub, wavelength, hkl)
    return dict(zip(ANGLES[mode], values.T))


def inLimits(values, limits):
    """(inside, values): which reflections have every angle inside its (min, max), and the angles, the turning ones
    moved by 360 degrees into their limits where that puts them inside."""
    moved, inside = {}, None
    for name, v in values.items():
        lo, hi = limits[name]
        v = np.asarray(v, dtype=float).copy()
        if name in TURNING:
            for shift in (-360.0, 360.0):
                outside = ~((v >= lo) & (v <= hi))
                trial = v + shift
                v = np.where(outside & (trial >= lo) & (trial <= hi), trial, v)
        ok = np.isfinite(v) & (v >= lo) & (v <= hi)
        inside = ok if inside is None else inside & ok
        moved[name] = v
    return inside, moved


def sinThetaOverLambda(ub, hkl):
    """sin(theta)/lambda = |UB h| / 2 (1/AA)."""
    return np.linalg.norm(np.atleast_2d(np.asarray(hkl, dtype=float)) @ np.asarray(ub, dtype=float).T, axis=1) / 2.0


class ReflectionList(object):
    """Reflections: hkl (n x 3), k (n; -1 for a lattice point, i for a satellite of the i-th k-vector), s
    (sin(theta)/lambda), angles ({angle: array}), mode; given (the angles a file gave, or None); f2 (the F2 a file
    gave, written again; None: F2 for all)."""

    def __init__(self, hkl, k, s, values, mode, given=None, f2=None):
        self.hkl, self.k, self.s, self.angles, self.mode, self.given = hkl, k, s, values, mode, given
        self.f2 = f2

    def __len__(self):
        return len(self.hkl)

    def take(self, order):
        order = np.asarray(order, dtype=int)
        return ReflectionList(self.hkl[order], self.k[order], self.s[order], {n: v[order] for n, v in self.angles.items()},
                              self.mode, None if self.given is None else self.given[order],
                              None if self.f2 is None else np.asarray(self.f2)[order])

    def sorted(self, levels):
        """The list in snake order of levels ((angle, step), ...)."""
        return self.take(snakeOrder(self.angles, [n for n, _ in levels], [s for _, s in levels]))


def latticePoints(ub, hklLimits, sMax, centring='P'):
    """Whole-number hkl (n x 3, not 0 0 0) that the centring allows, within hklLimits ((hmin, hmax), (kmin, kmax),
    (lmin, lmax); None: as far as sMax reaches, plus one)."""
    ub = np.asarray(ub, dtype=float)
    if hklLimits is None:
        direct = np.linalg.inv(ub).T                         # columns a, b, c (AA)
        reach = [int(np.floor(2.0 * sMax * np.linalg.norm(direct[:, i]))) + 1 for i in range(3)]
        hklLimits = [(-r, r) for r in reach]
    ranges = [np.arange(int(np.ceil(lo)), int(np.floor(hi)) + 1) for lo, hi in hklLimits]
    count = int(np.prod([len(r) for r in ranges], dtype=float))
    if count > MAX_POINTS:
        raise ValueError('the list would look through %d lattice points (at most %d): narrow the hkl or sin(theta)/lambda '
                         'limits' % (count, MAX_POINTS))
    grid = np.stack(np.meshgrid(*ranges, indexing='ij'), -1).reshape(-1, 3)
    allowed = CENTRING[centring]
    keep = [bool(np.any(p != 0)) and allowed(int(p[0]), int(p[1]), int(p[2])) for p in grid]
    return grid[np.array(keep, dtype=bool)].astype(float) if len(grid) else np.zeros((0, 3))


def make(ub, wavelength, mode='nb', limits=None, hklLimits=None, sRange=(0.0, 0.7), centring='P', kVectors=(),
         nuclear=True):
    """The reflections inside the limits: the lattice points the centring allows (if nuclear) and their satellites
    G + k and G - k of each k-vector that is not 0 0 0, each with hkl inside hklLimits (when given) and sin(theta)/lambda
    inside sRange, and every angle inside limits ({angle: (min, max)}; default LIMITS). In the order made."""
    limits = dict(LIMITS[mode], **(limits or {}))
    lo, hi = sRange
    hi = min(hi, 1.0 / wavelength)                  # sin(theta) is at most 1
    lattice = latticePoints(ub, None if hklLimits is None else [(a - 1, b + 1) for a, b in hklLimits], hi, centring)
    rows, kinds = [], []
    if nuclear:
        rows.append(lattice)
        kinds.append(np.full(len(lattice), -1))
    for i, k in enumerate(kVectors):
        k = np.asarray(k, dtype=float)
        if not np.any(k):
            continue
        for sign in (1.0, -1.0):
            rows.append(lattice + sign * k)
            kinds.append(np.full(len(lattice), i))
    hkl = np.vstack(rows) if rows else np.zeros((0, 3))
    kind = np.concatenate(kinds) if kinds else np.zeros(0, dtype=int)
    hkl[np.abs(hkl) < 1e-12] = 0.0
    keep = np.ones(len(hkl), dtype=bool)
    if hklLimits is not None:
        for axis, (a, b) in enumerate(hklLimits):
            keep &= (hkl[:, axis] >= a - 1e-9) & (hkl[:, axis] <= b + 1e-9)
    hkl, kind = hkl[keep], kind[keep]
    _, first = np.unique(np.round(hkl, 6), axis=0, return_index=True)       # one satellite reached from two lattice points
    first = np.sort(first)
    hkl, kind = hkl[first], kind[first]
    s = sinThetaOverLambda(ub, hkl)
    keep = (s >= lo - 1e-12) & (s <= hi + 1e-12) & np.any(hkl != 0, axis=1)
    hkl, kind, s = hkl[keep], kind[keep], s[keep]
    inside, values = inLimits(angles(ub, wavelength, hkl, mode), limits)
    return ReflectionList(hkl[inside], kind[inside], s[inside], {n: v[inside] for n, v in values.items()}, mode)


def snakeOrder(values, priority, steps):
    """The order (indices) of the reflections in snake order: levels priority (angle names) with steps (degrees, at
    least MIN_STEP; that of the last level is not used). Reflections with an angle that is not a number (out of reach)
    come last, in the order given."""
    columns = [np.asarray(values[name], dtype=float) for name in priority]
    for name, step in zip(priority[:-1], steps[:-1]):
        if not np.isfinite(float(step)) or float(step) < MIN_STEP:
            raise ValueError('the step of %s in the sort is a number of at least %g degrees, not %r' % (name, MIN_STEP, step))
    counters = [0] * len(columns)

    def group(idx, level, down):
        v = columns[level][idx]
        if level == len(columns) - 1:
            order = np.argsort(-v if down else v, kind='stable')
            return list(idx[order])
        step = float(steps[level])
        if down:
            b = np.floor((np.ceil(v.max()) - v) / step + 1e-9).astype(int)
        else:
            b = np.floor((v - np.floor(v.min())) / step + 1e-9).astype(int)
        out, first = [], counters[level]
        for n in np.unique(b):                  # each bin passed turns the direction below, the empty ones too
            out += group(idx[b == n], level + 1, bool((first + n) % 2))
        counters[level] = first + int(b.max()) + 1
        return out

    count = len(columns[0]) if columns else 0
    if not count or not columns:
        return np.arange(count)
    reachable = np.all([np.isfinite(c) for c in columns], axis=0)
    order = group(np.where(reachable)[0], 0, False) if reachable.any() else []
    return np.array(list(order) + list(np.where(~reachable)[0]), dtype=int)


def _whole(hkl):
    return bool(np.all(np.abs(np.asarray(hkl) - np.round(hkl)) < 1e-9))


def lines(reflections, f2=F2):
    """The lines of a list file."""
    out = []
    names = ANGLES[reflections.mode]
    whole = _whole(reflections.hkl)
    for i, h in enumerate(reflections.hkl):
        first = '%4d%4d%4d' % tuple(int(round(v)) for v in h) if whole else '%9.4f%9.4f%9.4f' % tuple(h + 0.0)
        out.append(first + '%12.5f' % (f2 if reflections.f2 is None else reflections.f2[i]) + ''.join('%10.3f' % (reflections.angles[n][i] + 0.0) for n in names))
    return out


def write(path, reflections):
    """Write a list file (LF line ends, as NICOS's)."""
    with open(path, 'w', newline='\n') as fh:
        fh.write(''.join(line + '\n' for line in lines(reflections)))
    return path


def read(path):
    """(hkl n x 3, F2 n or None, angles n x m or None) of a list file; '!' lines and empty lines are left out. ValueError,
    with the line, for a line that is not numbers or has another number of columns."""
    rows = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for number, line in enumerate(fh, 1):
            words = line.split()
            if not words or words[0].startswith('!'):
                continue
            try:
                rows.append([float(w) for w in words])
            except ValueError:
                raise ValueError('%s line %d is not numbers: %r' % (os.path.basename(path), number, line.rstrip()))
            if len(rows[-1]) < 3 or len(rows[-1]) != len(rows[0]):
                raise ValueError('%s line %d has %d numbers, not %d' % (os.path.basename(path), number, len(rows[-1]),
                                                                       max(3, len(rows[0]))))
    table = np.array(rows, dtype=float).reshape(len(rows), -1) if rows else np.zeros((0, 3))
    return table[:, :3], (table[:, 3] if table.shape[1] > 3 else None), (table[:, 4:] if table.shape[1] > 4 else None)


def readCfl(path):
    """What a .cfl file of Sxtal_Refgen gives for a list: {'cell', 'ub', 'wavelength', 'hklLimits', 'sRange',
    'centring', 'kVectors'} (those it has)."""
    with open(path, encoding='utf-8', errors='replace') as fh:
        found, lines_ = {}, fh.read().splitlines()
    for i, line in enumerate(lines_):
        words = line.split('!')[0].split()
        if not words:
            continue
        key = words[0].upper()
        try:
            if key == 'CELL':
                found['cell'] = [float(w) for w in words[1:7]]
            elif key == 'WAVE':
                found['wavelength'] = float(words[1])
            elif key == 'UBMAT':
                found['ub'] = np.array([[float(w) for w in lines_[i + j].split()[:3]] for j in (1, 2, 3)])
            elif key == 'HLIM':
                v = [float(w) for w in words[1:7]]
                found['hklLimits'] = [(v[0], v[1]), (v[2], v[3]), (v[4], v[5])]
            elif key == 'SRANG':
                found['sRange'] = (float(words[1]), float(words[2]))
            elif key == 'SPGR':
                found['centring'] = words[1][0].upper() if words[1][0].upper() in CENTRING else 'P'
            elif key == 'KVECT':
                found.setdefault('kVectors', []).append(tuple(float(w) for w in words[1:4]))
        except (IndexError, ValueError):
            raise ValueError('%s line %d cannot be read: %r' % (os.path.basename(path), i + 1, line))
    if 'cell' in found and len(found['cell']) != 6:
        raise ValueError('%s: CELL needs six numbers, a b c alpha beta gamma, not %d' % (os.path.basename(path),
                                                                                       len(found['cell'])))
    if 'wavelength' in found and not found['wavelength'] > 0:
        raise ValueError('%s: WAVE is a wavelength above 0, not %g' % (os.path.basename(path), found['wavelength']))
    return found
