# SPDX-License-Identifier: GPL-3.0-or-later
"""Point-detector scans in a plane of the reciprocal lattice: the hkl of every point of a scan, from its angles and the
UB of its file, and where the points lie in a plane that is chosen.

Angles (degrees) to hkl, with the UB of the file (without 2 pi; Busing and Levy, Acta Cryst. 22, 457 (1967)):

    UB h = Rz(phi) Ry(-chi) Rz(omega) Q,    Q = (sin g cos nu, cos g cos nu - 1, sin nu) / lambda

    Rz(a) = [[cos a, -sin a, 0], [sin a, cos a, 0], [0, 0, 1]],  Ry(a) = [[cos a, 0, sin a], [0, 1, 0], [-sin a, 0, cos a]]

with g = gamma and chi = phi = 0 in normal beam, g = 2theta and nu = 0 in bisecting. This gives back the hkl that NICOS
wrote for each scan of a set of real files (normal beam) to 1.1e-3, which is the rounding of their angles.
It equals pyzebra 0.7.12's angles-to-hkl for any angles (2000 random sets, run from outside).

The plane is a layer of the lattice: the hkl with u h + v k + w l = offset, for a direction [u v w] of the crystal,
within a tolerance. pyzebra takes the normal as a vector of the reciprocal lattice instead. The two give the same plane
for 0 0 1 of a hexagonal, tetragonal, orthorhombic or cubic crystal, and for 0 1 0 of a monoclinic one (b unique);
the layer also exists where the other gives a plane with no lattice points in it. Two vectors X and Y in the plane give
the axes. A point a X + b Y (plus its part along the normal) is drawn at (a + b cos phi, b sin phi), where phi is the
angle between X and Y. Each axis is in units of its own vector, as pyzebra draws them.
"""
import os

import numpy as np
from scipy.integrate import trapezoid

from DMCpyZEBRA import cclRead

#: reflection lists that can be drawn in the plane: NICOS's .hkl (nuclear) and .mhkl (magnetic)
LIST_SUFFIXES = ('.hkl', '.mhkl')
#: the angle of the detector in each mode
DETECTOR = {'nb': 'gamma', 'bi': 'twoTheta'}
#: the tolerance on the hkl of the plane's vectors (being in the plane, being parallel)
SMALL = 1e-6


class PlaneError(ValueError):
    """A plane that cannot be drawn, and why."""


def scatteringVector(wavelength, gamma, nu=0.0):
    """Q / 2 pi (1/AA) of a detector at gamma (2theta) and nu, in the laboratory: z up, the beam along y."""
    g, n = np.radians(gamma), np.radians(nu)
    return np.stack(np.broadcast_arrays(np.sin(g) * np.cos(n), np.cos(g) * np.cos(n) - 1.0, np.sin(n)), axis=-1) / wavelength


def hklFromAngles(ub, wavelength, gamma, omega, nu=0.0, chi=0.0, phi=0.0):
    """hkl (shape of the angles + (3,)) of the angles in degrees (numbers or arrays of one shape)."""
    gamma, omega, nu, chi, phi = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in (gamma, omega, nu, chi, phi)])
    x, y, z = np.moveaxis(scatteringVector(wavelength, gamma, nu), -1, 0)
    c, s = np.cos(np.radians(omega)), np.sin(np.radians(omega))
    x, y = c * x - s * y, s * x + c * y
    c, s = np.cos(np.radians(chi)), np.sin(np.radians(chi))
    x, z = c * x - s * z, s * x + c * z
    c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    x, y = c * x - s * y, s * x + c * y
    return np.stack([x, y, z], axis=-1) @ np.linalg.inv(np.asarray(ub, dtype=float)).T


def pointAngles(scan):
    """The angles (degrees) of every point of a scan, {gamma (2theta in bisecting), omega, nu, chi, phi: array}. The
    scanned motors move their angles, and o2t moves the detector by twice the step of omega. chi and phi are 0 in normal
    beam."""
    a, n = scan.angles, scan.points
    detector = float(a.get(DETECTOR.get(scan.mode, 'gamma'), np.nan))
    angles = {'gamma': np.full(n, detector), 'omega': np.asarray(scan.omega, dtype=float),
              'nu': np.full(n, float(a.get('nu', 0.0))), 'chi': np.full(n, float(a.get('chi', 0.0))),
              'phi': np.full(n, float(a.get('phi', 0.0)))}
    for motor, (values, _) in scan.scanned.items():
        angle = cclRead.MOTOR_ANGLES.get(motor)
        if angle in ('nu', 'chi', 'phi') and len(values) == n:
            angles[angle] = np.asarray(values, dtype=float)
    if scan.motor == 'o2t':
        angles['gamma'] = detector + 2.0 * (angles['omega'] - float(a['omega']))
    if scan.mode == 'nb':
        angles['chi'], angles['phi'] = np.zeros(n), np.zeros(n)
    return angles


def problem(scan):
    """Why the points of a scan have no hkl, or ''."""
    source = scan.source
    why = source.ubProblem()
    if why:
        return why
    if not source.wavelength or not np.isfinite(source.wavelength) or source.wavelength <= 0:
        return 'the file has no wavelength'
    if not all(np.all(np.isfinite(v)) for v in pointAngles(scan).values()):
        return 'the file does not give all the angles of the scan'
    return ''


def scanHkl(scan):
    """hkl (points x 3) of every point of a scan, with the UB and the wavelength of its file."""
    a = pointAngles(scan)
    return hklFromAngles(scan.source.UB, scan.source.wavelength, a['gamma'], a['omega'], a['nu'], a['chi'], a['phi'])


def mostCounts(scan):
    """The index of the point of most counts (per monitor: the scan's points share one)."""
    return int(np.argmax(scan.counts))


def area(scan, monitor=cclRead.MONITOR):
    """The counts per `monitor` summed over the scan (trapezoid, times the motor's unit) above a straight background
    through the means of the first three and the last three points: a measure for the size of a point, without a fit."""
    order = np.argsort(scan.x)
    x, y = np.asarray(scan.x, dtype=float)[order], scan.normalised(monitor)[0][order]
    if len(x) < 2 or x[-1] == x[0]:
        return 0.0
    m = min(3, len(x) // 2) or 1
    (x0, y0), (x1, y1) = (x[:m].mean(), y[:m].mean()), (x[-m:].mean(), y[-m:].mean())
    background = y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else np.full(len(x), y0)
    return float(trapezoid(y - background, x=x))


def kIndex(hkl, kVectors, tolerance=0.01):
    """The index of the first k-vector of which hkl is a satellite (hkl - k or hkl + k whole numbers to within the
    tolerance), or None."""
    hkl = np.asarray(hkl, dtype=float)
    for i, k in enumerate(kVectors):
        for sign in (1.0, -1.0):
            d = hkl - sign * np.asarray(k, dtype=float)
            if np.all(np.abs(d - np.round(d)) <= tolerance):
                return i
    return None


def readList(path):
    """hkl (n x 3) of a reflection list (.hkl, .mhkl): lines of h k l and more numbers; '!' and '#' lines are left out.
    ValueError, with the line, for one that has no h k l."""
    rows = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for number, line in enumerate(fh, 1):
            words = line.split()
            if not words or words[0][0] in '!#':
                continue
            try:
                if len(words) < 3:
                    raise ValueError
                rows.append([float(w) for w in words[:3]])
            except ValueError:
                raise ValueError('%s line %d is not h k l ...: %r' % (os.path.basename(path), number, line.rstrip()))
    return np.array(rows, dtype=float).reshape(-1, 3)


def _parallel(a, b):
    return np.linalg.norm(np.cross(a, b)) <= SMALL * max(1.0, np.linalg.norm(a) * np.linalg.norm(b))


def automaticY(ub, normal, x):
    """Y for X in the plane of a normal: the shortest whole-number hkl in the plane that is not parallel to X, the one
    nearest to 90 degrees from X, with the fewest and positive components; for a normal of other numbers, the direction
    perpendicular to X in the plane, scaled to a largest component of 1."""
    ub, normal, x = (np.asarray(v, dtype=float) for v in (ub, normal, x))
    xc = ub @ x
    best = None
    if np.allclose(normal, np.round(normal)):
        r = np.arange(-4, 5)
        grid = np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3).astype(float)
        grid = grid[(np.abs(grid @ normal) < 0.5) & np.any(grid != 0, axis=1)]
        for v in grid:
            if _parallel(v, x):
                continue
            vc = ub @ v
            length = np.linalg.norm(vc)
            cosine = abs(vc @ xc) / (length * np.linalg.norm(xc))
            key = (round(length, 9), round(cosine, 9), int(np.count_nonzero(v)), int(np.sum(v < 0)), tuple(-v))
            if best is None or key < best[0]:
                best = (key, v)
    if best is not None:
        return best[1]
    n = np.linalg.inv(ub).T @ normal
    yc = np.cross(n, xc)
    y = np.linalg.solve(ub, yc)
    return y / np.abs(y).max()


def _vector(text, what):
    """Three numbers typed for a vector; PlaneError if not."""
    if isinstance(text, str):
        words = text.replace(',', ' ').split()
        try:
            values = [float(w) for w in words]
        except ValueError:
            values = []
        if len(values) != 3:
            raise PlaneError('%s is three numbers, not %r' % (what, text))
        return np.array(values)
    return np.asarray(text, dtype=float)


class Plane(object):
    """A layer of the lattice, u h + v k + w l = offset (within tolerance), with the axes X and Y (hkl; Y None: chosen by
    automaticY). ub without 2 pi. Vectors may be given as text ('0 0 1'). PlaneError when it cannot be drawn."""

    def __init__(self, ub, normal=(0, 0, 1), offset=0.0, tolerance=0.1, x=(1, 0, 0), y=None):
        self.ub = np.asarray(ub, dtype=float)
        self.normal = _vector(normal, 'the normal [u v w]')
        self.x = _vector(x, 'X')
        self.offset, self.tolerance = float(offset), float(tolerance)
        if not np.any(self.normal):
            raise PlaneError('the normal [u v w] is 0 0 0')
        if not np.any(self.x):
            raise PlaneError('X is 0 0 0')
        if abs(self.normal @ self.x) > SMALL * max(1.0, np.abs(self.normal).max() * np.abs(self.x).max()):
            raise PlaneError('X = %s is not in the plane: u h + v k + w l = %g for it, not 0' % (
                _text(self.x), self.normal @ self.x))
        self.y = automaticY(self.ub, self.normal, self.x) if y is None or (isinstance(y, str) and not y.strip()) else \
            _vector(y, 'Y')
        if abs(self.normal @ self.y) > SMALL * max(1.0, np.abs(self.normal).max() * np.abs(self.y).max()):
            raise PlaneError('Y = %s is not in the plane: u h + v k + w l = %g for it, not 0' % (
                _text(self.y), self.normal @ self.y))
        if _parallel(self.x, self.y):
            raise PlaneError('X and Y are parallel')
        self._n = np.linalg.inv(self.ub).T @ self.normal          # perpendicular to the layer; n . q = u h + v k + w l
        self._xc, self._yc = self.ub @ self.x, self.ub @ self.y
        cosine = self._xc @ self._yc / (np.linalg.norm(self._xc) * np.linalg.norm(self._yc))
        self.cos, self.sin = float(np.clip(cosine, -1, 1)), float(np.sqrt(max(0.0, 1 - cosine ** 2)))
        self.angle = float(np.degrees(np.arccos(self.cos)))
        self._coefficients = np.linalg.inv(np.column_stack([self._xc, self._yc, self._n / np.linalg.norm(self._n)]))

    def layer(self, hkl):
        """u h + v k + w l."""
        return np.asarray(hkl, dtype=float) @ self.normal

    def inside(self, hkl):
        """Whether hkl is in the plane, within the tolerance."""
        return np.abs(self.layer(hkl) - self.offset) <= self.tolerance + 1e-12

    def coefficients(self, hkl):
        """(a, b) of hkl = a X + b Y + (a part along the normal)."""
        q = np.asarray(hkl, dtype=float) @ self.ub.T
        return (q @ self._coefficients.T)[..., :2]

    def coordinates(self, hkl):
        """Where hkl is drawn: (a + b cos phi, b sin phi)."""
        ab = self.coefficients(hkl)
        return np.stack([ab[..., 0] + ab[..., 1] * self.cos, ab[..., 1] * self.sin], axis=-1)

    def hklAt(self, x, y):
        """The hkl in the plane (u h + v k + w l = offset) drawn at x, y."""
        b = y / self.sin
        a = x - b * self.cos
        q = a * self._xc + b * self._yc + self.offset / (self._n @ self._n) * self._n
        return np.linalg.solve(self.ub, q)

    def origin(self):
        """(a, b) of a whole-number hkl of the layer nearest to the offset, or (0, 0) if there is none near."""
        layer = round(self.offset)
        r = np.arange(-6, 7)
        grid = np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3).astype(float)
        found = grid[np.abs(grid @ self.normal - layer) < 1e-9]
        if not len(found):
            return 0.0, 0.0
        a, b = self.coefficients(found[np.argmin(np.abs(found).sum(axis=1))])
        return float(a - np.floor(a)), float(b - np.floor(b))

    def gridLines(self, xlim, ylim, most=200):
        """Segments ((x0, y0), (x1, y1)) of the lattice in the view: a and b whole numbers (plus those of a lattice point
        of the layer). None in a direction with more than `most` lines."""
        corners = np.array([(x, y) for x in xlim for y in ylim], dtype=float)
        b = corners[:, 1] / self.sin
        a = corners[:, 0] - b * self.cos
        a0, b0 = self.origin()
        segments = []
        for alongY, lo, hi, start, other in ((True, a.min(), a.max(), a0, (b.min(), b.max())),
                                             (False, b.min(), b.max(), b0, (a.min(), a.max()))):
            values = np.arange(np.ceil(lo - start), np.floor(hi - start) + 1) + start
            if len(values) > most:
                continue
            for v in values:
                ends = [(v, other[0]), (v, other[1])] if alongY else [(other[0], v), (other[1], v)]
                segments.append([(p + q * self.cos, q * self.sin) for p, q in ends])
        return segments


def _text(v):
    return ' '.join('%g' % c for c in v)


def resolutionEllipse(scan, index, plane, across=0.3, along=1.0, magnification=10.0, vertices=48):
    """The outline (vertices x 2, in the plane's coordinates) of an ellipse of resolution at point `index` of a scan:
    full widths `across` (degrees of the rotation omega, along the direction a rotation moves the point) and `along`
    (per cent of |Q|, along Q), both times `magnification`, put through the plane along its normal."""
    a = {k: v[index] for k, v in pointAngles(scan).items()}
    ub, wavelength = scan.source.UB, scan.source.wavelength
    h = lambda omega: hklFromAngles(ub, wavelength, a['gamma'], omega, a['nu'], a['chi'], a['phi'])  # noqa: E731
    q = ub @ h(a['omega'])
    tangent = ub @ (h(a['omega'] + 0.01) - h(a['omega'] - 0.01))
    radial = q / np.linalg.norm(q)
    tangent = tangent - (tangent @ radial) * radial
    tangent /= np.linalg.norm(tangent)
    size = np.linalg.norm(q) * magnification / 2.0
    s = np.linspace(0, 2 * np.pi, vertices)
    points = q + np.outer(np.cos(s), size * np.radians(across) * tangent) + np.outer(np.sin(s), size * along / 100.0 * radial)
    return plane.coordinates(np.linalg.solve(ub, points.T).T)
