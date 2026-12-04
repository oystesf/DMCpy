# SPDX-License-Identifier: MPL-2.0
"""Integrated intensities of single-crystal reflections, from a UB alone.

With an orientation every number `DataSet.boxIntegration` asks for by hand can
be predicted: the A3 at which a reflection crosses the Ewald sphere, the pixel
it lands in, and how far it extends in both. So integration takes a list of
hkl and nothing else:

    predict  ->  cut the window out of the scan  ->  sum  ->  background  ->  Lorentz

Conventions are those of DMCpy.UB: q = k_f - k_i, the vertical and rotation
axis is z, Q_sample = R(A3) q_lab, Q = UB hkl in 1/AA.

The measured quantity is the same for every method,

    I = sum over steps and pixels of  dA3 * C / (eps * m)   -   background

with C the counts, eps the detector normalization, m the monitor of the step
and dA3 the width of the step in radians; masked pixels, and pixels with no
normalization, are left out. For a reflection of total weight S in Q
(S = integral of the scattering density over d3Q) this is I = S L / k, L being
`lorentzFactor`. The methods differ in the region and in the background:

    box        a window in (A3, 2theta, z); background linear in A3, from the
               two ends of the A3 window
    ellipsoid  an ellipsoid in Q; background from the shell around it
    profile    the rocking curve of the box, fitted with a Gaussian on a line
    intArea    the same fit, used for its background only: the rocking curve
               is integrated numerically and the fitted line is subtracted
               (the 'int_area' of pyzebra; 'profile' is its 'fit_area')
    adaptive   the box, with the A3 window of each reflection as wide as its
               rocking curve is: four times the width that the reflections
               strong enough to be fitted have, about the fitted centre or,
               for a reflection too weak for that, the predicted one. The
               window of the box is sized for the widest peak the radii
               allow, and what it holds beyond the peak is noise.

The limits are not chosen reflection by reflection from its own counts, as
Lehmann and Larsen (1974) do by minimising sigma(I)/I: on a forward model with
Poisson noise that gave weak reflections 17 % low and absent ones 2.3 sigma
above zero, the limits following the noise.

Where the free fit of 'profile' and 'intArea' finds no peak -- a reflection
that is absent or too weak to locate -- the fit is repeated with the centre at
the predicted A3 and the width of the reflections that did fit, which leaves
a linear problem with an honest error. Such results carry 'constrained'.

The size of the region is given once, in 1/AA, as the three radii of an
ellipsoid round the reflection: `radial` (in the horizontal plane, along Q),
`transverse` (in the plane, across Q: this is the one a mosaic spread fills)
and `vertical`. The box is the box round that ellipsoid.

A result is a dict:

    hkl, file, fileIndex, method
    intensity, sigma      I and its error from counting statistics, including
                          the background; nan if nothing could be measured
    lorentz, F2, sigmaF2  F2 = intensity / lorentz
    a3, gamma, nu         degrees; gamma in the plane from the direct beam,
                          nu the elevation of k_f
    step, row, column     where it was predicted
    count                 pixel-steps in the peak region that were used
    background            per pixel-step, in the units of C / (eps m)
    edgeA3                the region was cut by the range of the scan (for a
                          box: the A3 window with its two background ends)
    edgeDetector          the region was cut by the edge of the detector
    masked                fraction of the peak region masked
    onRing                name of the Al/Cu powder line at this |Q|, or ''
    neighbour             hkl of another reflection inside the region, or None
    badFit                profile only (None otherwise); with centre, width
                          (degrees) and chi2 of the fit

Errors assume C are counts. After a background subtraction on the DataFile
they are not, and sigma is then too small (the cuts, sums and volumes of
DataSet have the errors of what was counted).

Nothing here depends on Qt.
"""
import os
import warnings
import numpy as np
from DMCpy import UB
from DMCpy.FileStructure import checkSteps

#: Radii (1/AA) of the region round a reflection, and the outer edge of the
#: background shell in units of them.
RADIAL = 0.06
TRANSVERSE = 0.06
VERTICAL = 0.08
SHELL = 1.5

#: Width of each of the two background ends of the A3 window of a box, as a
#: fraction of the half width of the peak part.
BACKGROUND = 0.5

#: Reduced chi2 above which a profile fit is called bad. On a strong
#: reflection the counting errors are so small that a rocking curve which
#: departs from a Gaussian by a few per cent of its height is far above it
#: (chi2 goes as I / sigma): the flag then says that the peak is no Gaussian,
#: and the fitted area is short of the summed one by the tails.
CHI2_LIMIT = 10.0

#: Share of a peak that may fall on masked pixel-steps before the measurement
#: is treated like one cut by the scan or by the detector.
MASKED_LIMIT = 0.02


def lorentzFactor(gamma, nu):
    """L = 1 / (|sin gamma| cos nu) for a rotation about the vertical axis.

    A point of reciprocal space moves through the Ewald sphere at
    k sin gamma cos nu per radian of A3, so a reflection of weight S in Q
    gives an integrated intensity S L / k.

    Args:

        - gamma (float): angle in the plane from the direct beam, degrees
        - nu (float): elevation of k_f, degrees

    Returns:

        - L (float): the Lorentz factor
    """
    gamma, nu = np.deg2rad(gamma), np.deg2rad(nu)
    return 1.0 / (np.abs(np.sin(gamma)) * np.cos(nu))


# ---------------------------------------------------------------------------
# Where a reflection is
# ---------------------------------------------------------------------------

def _efficiency(df, shape, solidAngle):
    """The detector normalization, per pixel. The vanadium it comes from
    scatters isotropically, so it is the efficiency TIMES the solid angle of
    the pixel, and dividing by it takes the solid angle out as well. A sum
    over pixels wants it back: with solidAngle the pixel's own, cos^3(nu) on a
    cylinder relative to a pixel in the plane, is divided out of the
    normalization here."""
    efficiency = np.asarray(df.normalization, dtype=float).reshape(shape)
    if not solidAngle:
        return efficiency
    position = np.asarray(df.pixelPosition, dtype=float).reshape((3,) + tuple(shape))
    cosNu = np.hypot(position[0], position[1]) / np.linalg.norm(position, axis=0)
    return efficiency / cosNu ** 3


def _scanData(df, solidAngle):
    """Counts, monitor, efficiency and mask of a scan, as `_Cut` takes them."""
    counts = np.asarray(df.counts)
    checkSteps(df, counts)
    return {'counts': counts, 'monitor': np.asarray(df.monitor, dtype=float).reshape(-1),
            'normalization': _efficiency(df, counts.shape[-2:], solidAngle),
            'mask': np.asarray(df.mask, dtype=bool).reshape(counts.shape)}


def _geometry(df):
    """What is needed of a DataFile, read once."""
    position = np.asarray(df.pixelPosition, dtype=float)
    # one continuous axis, also for a scan that passes through 360 degrees:
    # a step of 0.3 degrees must not look like one of 359.7
    a3 = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(df.A3, dtype=float).reshape(-1))))
    return {'k': float(df.Ki), 'ki': np.asarray(df.ki, dtype=float).reshape(3),
            'side': UB.detectorSide(df), 'a3': a3,
            'weight': np.deg2rad(np.abs(np.gradient(a3))) if len(a3) > 1 else np.ones(1),
            'step': float(np.mean(np.abs(np.diff(a3)))) if len(a3) > 1 else 0.0,
            'height': position[2, :, 0], 'angle': np.arctan2(position[0, 0, :], position[1, 0, :]),
            'radius': float(np.hypot(position[0, 0, 0], position[1, 0, 0])),
            'offset': float(df.sampleOffsetZ)}


def _braggA3(q, ki, side):
    """UB.braggA3 for an incoming beam that may be tilted out of the plane
    (DataFile.beamFollowsSample): |R^T q + k_i| = k."""
    k = float(np.linalg.norm(ki))
    if abs(ki[2]) < 1e-12 * k:
        return UB.braggA3(q, k, side)
    qx, qy, qz = [float(v) for v in q]
    rho = np.hypot(qx, qy)
    target = -(0.5 * (qx * qx + qy * qy + qz * qz) + ki[2] * qz) / ki[1]
    if rho < 1e-12 or abs(target) > rho:
        return None
    phi = np.arctan2(qx, qy)
    for sign in (1.0, -1.0):
        a3 = phi + sign * np.arccos(target / rho)
        if (np.cos(a3) * qx - np.sin(a3) * qy) * side >= 0:
            return float((np.rad2deg(a3) + 180.0) % 360.0 - 180.0)
    return None


def _fractionalIndex(value, axis):
    """Index, with fraction, at which a monotonic axis takes a value; None
    outside it."""
    order = np.argsort(axis)
    if value < axis[order[0]] or value > axis[order[-1]]:
        return None
    return float(np.interp(value, axis[order], order.astype(float)))


def _place(q, geo):
    """A3 and scattered beam of a sample-frame position, or None if it cannot
    be reached. A3 is given in the turn that is nearest to the scan."""
    a3 = _braggA3(q, geo['ki'], geo['side'])
    if a3 is None:
        return None
    middle = 0.5 * (geo['a3'].min() + geo['a3'].max())
    a3 += 360.0 * np.round((middle - a3) / 360.0)
    lab = UB.rotationA3(a3).T @ q
    kf = lab + geo['ki']
    direction = kf / np.linalg.norm(kf)
    return {'a3': float(a3), 'lab': lab, 'direction': direction,
            'gamma': float(np.arctan2(direction[0], direction[1])),
            'nu': float(np.arcsin(np.clip(direction[2], -1.0, 1.0)))}


def predictReflection(df, ub, hkl):
    """Where the reflection hkl is in the scan of one DataFile.

    Args:

        - df (DataFile): the file
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkl (list): (h, k, l)

    Returns:

        - dict:

          hkl, q            q = UB hkl, sample frame, 1/AA
          a3                degrees at which it is on the Ewald sphere, in the turn
                            nearest to the scan (A3 is only defined modulo 360), or
                            None if it cannot be reached at this wavelength
          step              index of the scan step nearest to a3, None if a3 is
                            outside the scan
          row, column       pixel, with fraction, None if it misses the detector
          gamma, nu         degrees: angle in the plane from the direct beam (the
                            sign is that of the detector's side) and elevation
          lorentz
          reachable, inScan, onDetector    flags
    """
    return _predict(df, ub, hkl, _geometry(df))[0]


def _predict(df, ub, hkl, geo):
    """predictReflection, and the scattered beam it was made from."""
    q = np.asarray(ub, dtype=float) @ np.asarray(hkl, dtype=float)
    answer = {'hkl': [float(v) for v in hkl], 'q': q, 'a3': None, 'step': None, 'row': None,
              'column': None, 'gamma': None, 'nu': None, 'lorentz': None,
              'reachable': False, 'inScan': False, 'onDetector': False}
    place = _place(q, geo)
    if place is None:
        return answer, None
    a3 = geo['a3']
    nearest = int(np.argmin(np.abs(a3 - place['a3'])))
    inScan = a3.min() - 0.5 * geo['step'] <= place['a3'] <= a3.max() + 0.5 * geo['step']
    height = geo['offset'] + geo['radius'] * np.tan(place['nu'])
    row = _fractionalIndex(height, geo['height'])
    column = _fractionalIndex(place['gamma'], geo['angle'])
    onDetector = row is not None and column is not None
    gamma, nu = np.rad2deg(place['gamma']), np.rad2deg(place['nu'])
    answer.update({'a3': place['a3'], 'step': nearest if inScan else None,
                   'row': row if onDetector else None, 'column': column if onDetector else None,
                   'gamma': float(gamma), 'nu': float(nu), 'lorentz': float(lorentzFactor(gamma, nu)),
                   'reachable': True, 'inScan': bool(inScan), 'onDetector': onDetector})
    return answer, place


def visibleReflections(ds, ub, centring='P', propagation=None):
    """hkl of every reflection the lattice allows that crosses the Ewald sphere on the detector within the scan of at least one file.

    Args:

        - ds (DataSet): a DataSet, or any sequence of single-crystal DataFiles
        - ub (array): UB matrix (2 pi inside), sample frame

    Kwargs:

        - centring (str): of the lattice (default 'P')
        - propagation (array): With a propagation vector (r.l.u.) the
          satellites G + k and G - k of every allowed lattice point G are
          looked for as well, and follow the lattice reflections in the list.
          (default None)

    Returns:

        - list of hkl, nearest to the origin first
    """
    files = [(df, _geometry(df)) for df in ds]
    reach = 2.0 * max(geo['k'] for _df, geo in files)

    def seenIn(hkl):
        for df, geo in files:
            seen = _predict(df, ub, hkl, geo)[0]
            if seen['step'] is not None and seen['onDetector']:
                return True
        return False
    vectors = UB.propagationVectors(propagation)
    # a satellite can be in reach when its lattice point is not
    longest = reach + max([float(np.linalg.norm(np.asarray(ub, dtype=float) @ v)) for v in vectors] + [0.0])
    lattice = [hkl for hkl, _q in UB.allowedReflections(ub, longest, centring, most=10 ** 6)]
    found = [hkl for hkl in lattice if seenIn(hkl)]
    for vector in vectors:
        twice = np.abs(2.0 * vector - np.round(2.0 * vector)).max() < 1e-6    # then G - k is another G + k
        for hkl in [(0, 0, 0)] + lattice:
            for sign in ((1.0,) if twice else (1.0, -1.0)):
                satellite = tuple(float(v) for v in np.asarray(hkl, dtype=float) + sign * vector)
                if seenIn(satellite) and satellite not in found:
                    found.append(satellite)
    return found


# ---------------------------------------------------------------------------
# The region of a reflection in the scan
# ---------------------------------------------------------------------------

def _axes(q):
    """Unit vectors radial and transverse in the horizontal plane, and
    vertical, at a position q; as columns."""
    radial = np.array([q[0], q[1], 0.0]) / np.hypot(q[0], q[1])
    return np.column_stack([radial, np.cross([0.0, 0.0, 1.0], radial), [0.0, 0.0, 1.0]])


def _extent(place, geo, radii):
    """Half widths in A3 (degrees), in the in-plane angle (radians) and in
    height on the detector (metres) of an ellipsoid in Q with the given radii
    as it passes through the Ewald sphere, and the three functionals of a
    displacement in Q (laboratory frame) they are the largest values of.

    To first order a point displaced by d from the reflection is on the sphere
    dA3 = -(kf_hat . d) / (kf_hat . a) later, a = z x q being the velocity of
    the reflection, and is then seen displaced by d + a dA3 on the sphere. The
    largest value of a linear function g . d over an ellipsoid with semi-axes
    E is |E^T g|.
    """
    lab, direction = place['lab'], place['direction']
    k = geo['k']
    cg, sg = np.cos(place['gamma']), np.sin(place['gamma'])
    cn, sn = np.cos(place['nu']), np.sin(place['nu'])
    velocity = np.cross([0.0, 0.0, 1.0], lab)
    rate = direction @ velocity                         # = k sin gamma cos nu
    alongGamma = np.array([cg, -sg, 0.0])
    alongNu = np.array([-sg * sn, -cg * sn, cn])
    turn = -direction / rate
    inPlane = (alongGamma + turn * (velocity @ alongGamma)) / (k * cn)
    upward = (alongNu + turn * (velocity @ alongNu)) / k * geo['radius'] / cn ** 2
    semi = _axes(lab) * np.asarray(radii, dtype=float)
    functionals = (np.rad2deg(turn), inPlane, upward)
    return [float(np.linalg.norm(semi.T @ g)) for g in functionals], functionals


def _span(axis, centre, half, pad=0):
    """Index range of the axis values within `half` of `centre`, widened by
    `pad` entries, and whether the axis ends before the window does."""
    inside = np.flatnonzero(np.abs(axis - centre) <= half)
    if len(inside) == 0:
        inside = np.array([int(np.argmin(np.abs(axis - centre)))])
    low, high = max(int(inside.min()) - pad, 0), min(int(inside.max()) + 1 + pad, len(axis))
    cut = centre - half < axis.min() or centre + half > axis.max()
    return low, high, bool(cut)


class _Cut(object):
    """The part of a scan round one reflection: y = C / (eps m) and its
    variance per pixel-step, zero where `good` is False."""

    def __init__(self, data, geo, steps, rows, columns):
        self.steps, self.rows, self.columns = steps, rows, columns
        window = (slice(*steps), slice(*rows), slice(*columns))
        counts = data['counts'][window]
        efficiency = data['normalization'][window[1:]][None] * data['monitor'][window[0]][:, None, None]
        self.good = ~data['mask'][window] & (efficiency > 0) & np.isfinite(counts)
        efficiency = np.where(self.good, efficiency, 1.0)
        self.y = np.where(self.good, counts / efficiency, 0.0)
        self.variance = np.where(self.good, np.abs(counts) / efficiency ** 2, 0.0)
        # the variance one count has here: the floor of an error, and what
        # turns a model of y into a model of its variance
        self.unit = float(np.mean(1.0 / efficiency[self.good])) if self.good.any() else 0.0
        self.a3 = geo['a3'][window[0]]
        self.weight = geo['weight'][window[0]]

    def q(self, df, q0):
        """Displacement from q0 of every pixel-step, along the radial,
        transverse and vertical axes at q0: (3, steps, rows, columns)."""
        lab = np.asarray(df.q_temp)[:, slice(*self.rows), slice(*self.columns)]
        turn = np.stack([UB.rotationA3(a3) for a3 in self.a3])
        sample = np.einsum('sij,jrc->isrc', turn, lab) - np.asarray(q0).reshape(3, 1, 1, 1)
        return np.einsum('ji,jsrc->isrc', _axes(q0), sample)


def _lost(x, perStep, used, window, pixels, weight, level, fraction):
    """Share of the intensity of a peak that fell on masked pixel-steps.

    The count of masked pixel-steps says little: one masked A3 step is a few
    per cent of the window and a quarter of a peak that is one step wide. So
    the rocking curve is completed -- a step with some pixels masked scaled up
    to all of them, a step with none left interpolated from its neighbours --
    and what was seen is compared with it. Without a peak to speak of the
    count of pixel-steps, `fraction`, is returned."""
    if not window.any() or (used[window] == pixels).all():
        return 0.0
    have = used > 0
    if have.sum() < 2:
        return float(fraction)
    order = np.argsort(x[have])
    full = np.interp(x, x[have][order], (perStep[have] * pixels / used[have])[order])
    complete = float((weight * (full - level * pixels))[window].sum())
    seen = float((weight * (perStep - level * used))[window & have].sum())
    if not complete > 0:
        return float(fraction)
    return float(np.clip(1.0 - seen / complete, 0.0, 1.0))


def _box(cut, centre, half, background):
    """Sum of a box, with a background linear in A3 fitted to the steps of the
    window further than `half` (degrees) from `centre`."""
    perStep = cut.y.sum(axis=(1, 2))
    variance = cut.variance.sum(axis=(1, 2))
    used = cut.good.sum(axis=(1, 2))
    x = cut.a3 - centre
    peak = (np.abs(x) <= half) & (used > 0)
    ends = (np.abs(x) > half) & (used > 0)
    pixels = cut.good.shape[1] * cut.good.shape[2]
    answer = {'count': int(used[peak].sum()), 'background': 0.0,
              'masked': 1.0 - used[np.abs(x) <= half].sum() / float(max((np.abs(x) <= half).sum() * pixels, 1)),
              'intensity': float('nan'), 'sigma': float('nan')}
    if not peak.any():
        return answer, None
    # the estimate is linear in the per-step sums, so its variance follows
    # from the coefficients each of them enters with
    coefficient = np.where(peak, cut.weight, 0.0)
    if ends.any() and background:
        twoSided = (x[ends] < 0).any() and (x[ends] > 0).any()
        design = np.column_stack([np.ones(ends.sum()), x[ends]]) if twoSided else np.ones((ends.sum(), 1))
        atPeak = np.column_stack([np.ones(peak.sum()), x[peak]])[:, :design.shape[1]]
        solve = np.linalg.pinv(design)                              # per-pixel background from the ends
        coefficient[ends] = -((cut.weight[peak] * used[peak]) @ atPeak @ solve) / used[ends]
        line = solve @ (perStep[ends] / used[ends])
        answer['background'] = float(line[0])
        answer['slope'] = float(line[1]) if twoSided else 0.0
    answer['intensity'] = float(coefficient @ perStep)
    answer['sigma'] = float(np.sqrt(coefficient ** 2 @ np.maximum(variance, cut.unit ** 2)))
    if answer['intensity'] > 3.0 * answer['sigma']:
        answer['masked'] = _lost(x, perStep, used, np.abs(x) <= half, pixels, cut.weight,
                                 answer['background'], answer['masked'])
    return answer, (x, perStep, variance, used, peak, ends)


def _gaussianOnLine(x, area, centre, width, level, slope):
    return area * np.exp(-0.5 * ((x - centre) / width) ** 2) / (abs(width) * np.sqrt(2.0 * np.pi)) \
        + level + slope * x


def _profile(cut, centre, half, step, chi2Limit, numerical=False, flat=False):
    """Area of a Gaussian on a linear background fitted to the rocking curve
    of the box. The error of the area is scaled by sqrt(chi2) when chi2 > 1.

    With `numerical` the fit only supplies the background: the intensity is
    the integral of the rocking curve over the whole A3 window minus that of
    the fitted line, as pyzebra's int_area does. The peak need not be a
    Gaussian for that, so a large chi2 does not make it a bad fit.

    Two things are not pyzebra's. The integral is the trapezoidal one, not
    Simpson's: a rocking curve here is about one A3 step wide, and Simpson's
    alternating weights (4/3, 2/3) then make the result depend on which kind
    of point the maximum falls on -- 8 % low on (1 1 0) of the tutorial
    crystal. And the error is that of the counts summed plus that of the
    line; pyzebra's sqrt(area) depends on the scale of the intensities."""
    from scipy.optimize import curve_fit
    box, curve = _box(cut, centre, half, True)
    answer = dict(box, intensity=float('nan'), sigma=float('nan'), badFit=True,
                  centre=None, width=None, chi2=None, noPeak=True)
    if curve is None:
        return answer
    x, perStep, variance, used, peak, _ends = curve
    kept = used > 0
    if kept.sum() < 6:
        return answer
    pixels = float(used.max())
    x, y = x[kept], perStep[kept] * pixels / used[kept]
    floor = cut.unit ** 2
    variance = np.maximum(variance[kept] * (pixels / used[kept]) ** 2, floor)
    level = box['background'] * pixels
    above = np.clip(y - level, 0.0, None) * (np.abs(x) <= half)
    start = [np.rad2deg(box['intensity']) if np.isfinite(box['intensity']) else 0.0, 0.0, 0.5 * half, level, 0.0]
    if above.sum() > 0:
        start[1] = float(above @ x / above.sum())
        start[2] = float(np.clip(np.sqrt(above @ (x - start[1]) ** 2 / above.sum()), 0.5 * step, half))
    # With the background on one side only (the other side holds a neighbour)
    # its slope is not determined, and left free it takes up the flank of the
    # neighbour: the level alone is fitted then.
    model = _gaussianOnLine if not flat else (lambda x, a, c, w, level: _gaussianOnLine(x, a, c, w, level, 0.0))
    if flat:
        start = start[:4]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')     # a fit that fails is reported as badFit
            best, _covariance = curve_fit(model, x, y, p0=start, sigma=np.sqrt(variance),
                                          absolute_sigma=True, maxfev=4000)
            # Errors taken from the counts themselves pull a fit down, low
            # points weighing most. Take them from the fitted curve and fit
            # once more.
            variance = np.maximum(model(x, *best) * cut.unit * pixels / used[kept], floor)
            best, covariance = curve_fit(model, x, y, p0=best, sigma=np.sqrt(variance),
                                         absolute_sigma=True, maxfev=4000)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return answer
    if flat:
        best = np.append(best, 0.0)
        wider = np.zeros((5, 5))
        wider[:4, :4] = covariance
        covariance = wider
    width = abs(float(best[2]))
    chi2 = float(np.sum((y - _gaussianOnLine(x, *best)) ** 2 / variance) / (len(x) - 5))
    sigma = float(np.sqrt(covariance[0, 0])) if np.isfinite(covariance[0, 0]) else float('nan')
    answer.update({
        'intensity': float(np.deg2rad(best[0])), 'sigma': float(np.deg2rad(sigma) * np.sqrt(max(chi2, 1.0))),
        'centre': float(best[1] + centre), 'width': width, 'chi2': chi2,
        'background': float(best[3] / pixels), 'slope': float(best[4] / pixels), 'count': int(used[kept].sum()),
        'badFit': bool(not np.isfinite(sigma) or abs(best[1]) > half or width > half
                       or width < 0.5 * step or chi2 > chi2Limit)})
    # A peak that is not significant cannot say where it is or how wide: the
    # free fit then follows the noise, and its error can be anything. (A peak
    # that is there and is no Gaussian, chi2 large, is another matter.)
    answer['noPeak'] = bool(not np.isfinite(sigma) or abs(best[1]) > half or width > half
                            or width < 0.5 * step or not answer['intensity'] > 3.0 * answer['sigma'])
    if numerical:
        from scipy.integrate import trapezoid
        order = np.argsort(x)
        xr, ys, vs = np.deg2rad(x[order]), y[order], variance[order]
        line = best[3] + best[4] * x[order]
        # trapezoid weights, for the error of the sum
        edges = np.concatenate([[xr[0]], 0.5 * (xr[1:] + xr[:-1]), [xr[-1]]])
        weights = np.diff(edges)
        # The line comes from the same points that are summed, so the two
        # errors are not independent. To first order the fitted parameters
        # move by C J^T W dy, which makes the result linear in the points:
        # I = sum_i c_i y_i with c = w - W J C g, g picking out what the line
        # contributes to the integral.
        ofLine = np.zeros(5)
        ofLine[3], ofLine[4] = trapezoid(np.ones_like(xr), x=xr), trapezoid(x[order], x=xr)
        jacobian = np.empty((len(xr), 5))
        for index in range(5):
            step_ = 1e-6 * max(abs(best[index]), 1e-6)
            moved = np.array(best, dtype=float)
            moved[index] += step_
            jacobian[:, index] = (_gaussianOnLine(x[order], *moved) - _gaussianOnLine(x[order], *best)) / step_
        finite = bool(np.all(np.isfinite(covariance)))
        coefficient = weights - (jacobian @ (covariance @ ofLine)) / vs if finite else weights
        answer.update({
            'intensity': float(trapezoid(ys - line, x=xr)),
            'sigma': float(np.sqrt(coefficient ** 2 @ vs)),
            'badFit': bool(not finite or abs(best[1]) > half)})
    return answer


def _fixedProfile(cut, centre, half, width, numerical=False):
    """The fit of `_profile` with the centre at the predicted A3 and the
    width given: area, level and slope are then a linear least-squares problem
    and a reflection that is not there comes out as zero within its error."""
    box, curve = _box(cut, centre, half, True)
    answer = dict(box, intensity=float('nan'), sigma=float('nan'), badFit=True,
                  centre=None, width=None, chi2=None)
    if curve is None:
        return answer
    x, perStep, variance, used, _peak, _ends = curve
    kept = used > 0
    if kept.sum() < 4:
        return answer
    pixels = float(used.max())
    order = np.argsort(x[kept])
    x = x[kept][order]
    y = (perStep[kept] * pixels / used[kept])[order]
    floor = cut.unit ** 2
    variance = np.maximum((variance[kept] * (pixels / used[kept]) ** 2)[order], floor)
    design = np.column_stack([np.exp(-0.5 * (x / width) ** 2) / (width * np.sqrt(2.0 * np.pi)),
                              np.ones_like(x), x])
    for _pass in range(2):
        weighted = design / variance[:, None]
        try:
            covariance = np.linalg.inv(design.T @ weighted)
        except np.linalg.LinAlgError:
            return answer
        best = covariance @ (weighted.T @ y)
        # as in the free fit: errors from the fitted curve, then once more
        variance = np.maximum(design @ best * cut.unit * pixels / used[kept][order], floor)
    chi2 = float(np.sum((y - design @ best) ** 2 / variance) / max(len(x) - 3, 1))
    area, sigma = float(best[0]), float(np.sqrt(covariance[0, 0]))
    if numerical:
        from scipy.integrate import trapezoid
        xr = np.deg2rad(x)
        edges = np.concatenate([[xr[0]], 0.5 * (xr[1:] + xr[:-1]), [xr[-1]]])
        weights = np.diff(edges)
        ofLine = np.array([0.0, trapezoid(np.ones_like(xr), x=xr), trapezoid(x, x=xr)])
        coefficient = weights - (design @ (covariance @ ofLine)) / variance
        intensity = float(trapezoid(y - best[1] - best[2] * x, x=xr))
        error = float(np.sqrt(coefficient ** 2 @ variance))
    else:
        intensity, error = float(np.deg2rad(area)), float(np.deg2rad(sigma) * np.sqrt(max(chi2, 1.0)))
    answer.update({'intensity': intensity, 'sigma': error, 'centre': float(centre), 'width': float(width),
                   'chi2': chi2, 'background': float(best[1] / pixels), 'slope': float(best[2] / pixels),
                   'count': int(used[kept].sum()),
                   'badFit': bool(not np.isfinite(error)), 'constrained': True})
    return answer


def _ellipsoid(cut, u, shell):
    """Sum of the pixel-steps with u <= 1, minus what the same number of
    pixel-steps holds on average in the shell 1 < u <= shell^2."""
    weight = cut.weight[:, None, None]
    inside = (u <= 1.0)
    ring = (u > 1.0) & (u <= shell ** 2) & cut.good
    used = inside & cut.good
    answer = {'count': int(used.sum()), 'background': 0.0, 'intensity': float('nan'),
              'sigma': float('nan'), 'masked': 1.0 - used.sum() / float(max(inside.sum(), 1))}
    if not used.any():
        return answer
    total = float((weight * cut.y)[used].sum())
    variance = float((weight ** 2 * np.maximum(cut.variance, 0.0))[used].sum())
    width = float(np.broadcast_to(weight, used.shape)[used].sum())
    if ring.any():
        answer['background'] = float(cut.y[ring].mean())
        variance += width ** 2 * max(float(cut.variance[ring].sum()), cut.unit ** 2) / ring.sum() ** 2
    answer['intensity'] = total - width * answer['background']
    answer['sigma'] = float(np.sqrt(max(variance, (cut.unit * cut.weight.mean()) ** 2)))
    return answer


def _reaches(cut, centre, half, level, axis):
    """Whether a peak whose window the scan cuts is itself cut: is the rocking
    curve still above the background where the scan ends?

    The window is generous -- it is sized for the widest peak the radii allow
    -- so a scan ending inside it has usually not touched the peak. The two
    steps next to the end are compared with the top of the curve: below 5 %
    of it the peak is whole. A peak too weak to say (top below five times its
    own error) is taken as cut."""
    used = cut.good.sum(axis=(1, 2))
    have = used > 0
    if have.sum() < 3:
        return True
    perPixel = cut.y.sum(axis=(1, 2))[have] / used[have] - level
    error = np.sqrt(cut.variance.sum(axis=(1, 2))[have]) / used[have]
    x = cut.a3[have] - centre
    top = int(np.argmax(perPixel))
    if not perPixel[top] > 5.0 * max(error[top], cut.unit / used[have][top]):
        return True
    order = np.argsort(x)
    ends = []
    if centre - half < axis.min():
        ends.append(order[:2])
    if centre + half > axis.max():
        ends.append(order[-2:])
    return any(perPixel[end].mean() > 0.05 * perPixel[top] for end in ends)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

def integrate(ds, ub, hkls, method='intArea', radial=RADIAL, transverse=TRANSVERSE, vertical=VERTICAL,
              shell=SHELL, background=BACKGROUND, a3Width=None, twoThetaWidth=None, zWidth=None,
              centring='P', ringTolerance=0.05, chi2Limit=CHI2_LIMIT, solidAngle=True, stitch=True,
              reference=None, narrow=True, a3Widths=None, centres=None):
    """Integrated intensity of every reflection of `hkls` in every file of `ds` in which it crosses the Ewald sphere on the detector.

    Args:

        - ds (DataSet): a DataSet, or any sequence of single-crystal DataFiles
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkls (list): list of (h, k, l), or of peak dicts as DMCpy.UB makes
          them (the unindexed ones are skipped); fractional indices are fine,
          only Q matters

    Kwargs:

        - method (str): 'box', 'ellipsoid', 'profile', 'intArea' or 'adaptive'
          (see the module docstring) (default 'intArea')
        - radial (float): radius of the region, 1/AA (default RADIAL)
        - transverse (float): radius of the region, 1/AA (default TRANSVERSE)
        - vertical (float): radius of the region, 1/AA (default VERTICAL)
        - shell (float): outer edge of the background shell of 'ellipsoid', in
          units of the radii (default SHELL)
        - background (float): width of each background end of the A3 window of
          'box' and 'profile', as a fraction of the half width of the peak
          part (at least two steps); 0 for no background under a box
          (default BACKGROUND)
        - a3Width (float): half width of the box in degrees, instead of that
          which follows from the radii (default None)
        - twoThetaWidth (float): half width of the box in degrees, instead of
          that which follows from the radii (default None)
        - zWidth (float): half width of the box in metres, instead of that
          which follows from the radii (default None)
        - centring (str): of the lattice, for the `neighbour` flag (default 'P')
        - ringTolerance (float): distance in |Q| (1/AA) from an Al/Cu powder line within which `onRing` names it (default 0.05)
        - chi2Limit (float): reduced chi2 above which a profile fit is called bad (default CHI2_LIMIT)
        - solidAngle (bool): weight every pixel by its solid angle relative to
          a pixel in the scattering plane, cos^3(nu). On by default: the
          vanadium normalization removes the solid angle together with the
          efficiency, and this puts it back. Nothing in the plane, 2.3 % at
          the edge of the detector. (default True)
        - stitch (bool): a reflection cut by the end of one scan and by the
          start of the next, where the two scans join, is integrated once
          more over the joined scans (the step they share counted once). That
          result carries 'stitched' and both file names, and `merge` takes it
          in place of the two parts. (default True)
        - reference (dict): {hkl: (centre, width)}, the centre (A3, degrees)
          and width of reflections as found elsewhere, e.g. at the lowest
          temperature of a series, for where a reflection cannot say where it
          is; see `series` (default None)
        - narrow (bool): keep the other reflections of `hkls` out of the
          window. Where one would fall inside it (two satellites a few
          hundredths of 1/AA apart), the window is drawn in to 0.45 of the
          distance along the coordinate that separates the two best (A3, the
          angle in the plane or the height on the detector); along A3 the
          background is then taken from the other side only. The result
          carries 'narrowed'. Not for 'ellipsoid'. (default True)
        - a3Widths (dict): {hkl: half-width in degrees} for single
          reflections, instead of the half-width the radii give (default None)
        - centres (dict): {hkl: (A3 in degrees, angle in the plane in degrees,
          height on the detector in m)}, the centre of the region of single
          reflections set by hand, for data that show a reflection where it
          is not predicted; None for a part keeps the predicted one. The
          result carries 'centreByHand'. Not for 'ellipsoid'. (default None)

    Returns:

        - list of result dicts (module docstring), one per reflection and
          file, in the order of the files and then of hkls. A reflection that
          is in two files is integrated in each: see `merge`.
    """
    if method not in ('box', 'ellipsoid', 'profile', 'intArea', 'adaptive'):
        raise ValueError("method is 'box', 'ellipsoid', 'profile', 'intArea' or 'adaptive', not %r" % (method,))
    fitted = []
    ub = np.asarray(ub, dtype=float)
    radii = np.array([radial, transverse, vertical], dtype=float)
    hkls = [hkl.get('hkl') if isinstance(hkl, dict) else hkl for hkl in hkls]
    hkls = [tuple(float(v) for v in hkl) for hkl in hkls if hkl is not None]
    lattice = {}
    results = []
    for index, df in enumerate(ds):
        checkSteps(df, df.counts)
        geo = _geometry(df)
        if geo['k'] not in lattice:
            others = [hkl for hkl, _q in UB.allowedReflections(ub, 2.0 * geo['k'], centring, most=10 ** 6)] + hkls
            others = np.array(others, dtype=float).reshape(-1, 3)
            lattice[geo['k']] = (others, others @ ub.T, UB.powderRings(maxQ=2.0 * geo['k']))
        others, othersQ, rings = lattice[geo['k']]
        data = None
        for hkl in hkls:
            seen, place = _predict(df, ub, hkl, geo)
            if seen['step'] is None or not seen['onDetector']:
                continue
            if data is None:
                data = _scanData(df, solidAngle)
            q = seen['q']
            (halfA3, halfGamma, halfZ), functionals = _extent(place, geo, radii)
            height = geo['offset'] + geo['radius'] * np.tan(place['nu'])
            apart = othersQ - q
            # where every other reflection is, seen from this one: in A3
            # (degrees), in the angle in the plane (radians) and in height (m)
            offsets = np.array([(apart @ UB.rotationA3(place['a3'])) @ g for g in functionals])
            extent = np.array([halfA3, halfGamma, halfZ])
            if method == 'ellipsoid':
                # the linear extent is not exact, so the cut is taken wider
                # than the shell and the region decided pixel by pixel in Q
                steps = _span(geo['a3'], place['a3'], 1.1 * shell * halfA3, 1)
                rows = _span(geo['height'], height, 1.1 * shell * halfZ, 1)
                columns = _span(geo['angle'], place['gamma'], 1.1 * shell * halfGamma, 1)
                cut = _Cut(data, geo, steps[:2], rows[:2], columns[:2])
                u = ((cut.q(df, q) / radii.reshape(3, 1, 1, 1)) ** 2).sum(axis=0)
                found = _ellipsoid(cut, u, shell)
                found['badFit'] = None
                # the flags are those of the ellipsoid; a shell that is cut
                # still gives a background
                edgeA3 = _span(geo['a3'], place['a3'], halfA3)[2]
                edgeBackground = False
                edgeDetector = _span(geo['height'], height, halfZ)[2] or                     _span(geo['angle'], place['gamma'], halfGamma)[2]
                near = (((apart @ _axes(q)) / radii) ** 2).sum(axis=1) <= shell ** 2
                # the region is decided in Q; on the detector and in A3 it is,
                # to first order, the image of the ellipsoid under the three
                # functionals: `shadow` times a unit vector
                found['region'] = {'shape': 'ellipsoid', 'steps': steps[:2], 'rows': rows[:2],
                                   'columns': columns[:2], 'centre': (float(place['a3']), float(place['gamma']),
                                                                      float(height)),
                                   'halves': (float(halfA3), float(halfGamma), float(halfZ)), 'blocked': [],
                                   'shadow': np.array(functionals) @ (_axes(place['lab']) * radii),
                                   'shell': float(shell)}
            else:
                halfA3 = halfA3 if a3Width is None else float(a3Width)
                halfGamma = halfGamma if twoThetaWidth is None else np.deg2rad(float(twoThetaWidth))
                halfZ = halfZ if zWidth is None else float(zWidth)
                own = dict((_key(h), w) for h, w in (a3Widths or {}).items()).get(_key(hkl))
                if own is not None:
                    halfA3 = float(own)
                hand = dict((_key(h), c) for h, c in (centres or {}).items()).get(_key(hkl))
                if hand is not None:
                    before = np.array([place['a3'], place['gamma'], height])
                    place = dict(place, **dict((name, float(v) if name == 'a3' else np.deg2rad(float(v)))
                                               for name, v in zip(('a3', 'gamma'), hand[:2]) if v is not None))
                    height = height if hand[2] is None else float(hand[2])
                    offsets = offsets - (np.array([place['a3'], place['gamma'], height]) - before)[:, None]
                distance = np.linalg.norm(apart, axis=1)
                blocked, narrowed = set(), False
                if narrow:
                    whole = halfA3 + max(background * halfA3, 2.0 * geo['step']) if background else halfA3
                    inside = (distance > 1e-6) & (np.abs(offsets[0]) <= whole) \
                        & (np.abs(offsets[1]) <= halfGamma) & (np.abs(offsets[2]) <= halfZ)
                    pixel = float(np.mean(np.abs(np.diff(geo['angle'])))) if len(geo['angle']) > 1 else 0.0
                    row = float(np.mean(np.abs(np.diff(geo['height'])))) if len(geo['height']) > 1 else 0.0
                    for j in np.flatnonzero(inside)[np.argsort(distance[inside])]:
                        d = np.abs(offsets[:, j])
                        if d[1] > halfGamma or d[2] > halfZ:
                            continue                   # an earlier neighbour already drew the window in
                        best = int(np.argmax(d / np.array([halfA3, halfGamma, halfZ])))
                        if best == 0:
                            if own is None:
                                halfA3 = min(halfA3, max(0.45 * d[0], 1.5 * geo['step']))
                            blocked.add(float(np.sign(offsets[0, j])))
                        elif best == 1:
                            halfGamma = min(halfGamma, max(0.45 * d[1], 2.0 * pixel))
                        else:
                            halfZ = min(halfZ, max(0.45 * d[2], 2.0 * row))
                        narrowed = True
                wholeA3 = halfA3 + max(background * halfA3, 2.0 * geo['step']) if background else halfA3
                steps = _span(geo['a3'], place['a3'], wholeA3)
                rows = _span(geo['height'], height, halfZ)
                columns = _span(geo['angle'], place['gamma'], halfGamma)
                cut = _Cut(data, geo, steps[:2], rows[:2], columns[:2])
                if blocked:
                    # no background from the side the neighbour is on
                    x = cut.a3 - place['a3']
                    for side in blocked:
                        gone = side * x > halfA3
                        cut.good[gone] = False
                        cut.y[gone] = 0.0
                        cut.variance[gone] = 0.0
                if method == 'box':
                    found, _curve = _box(cut, place['a3'], halfA3, background)
                    found['badFit'] = None
                else:
                    found = _profile(cut, place['a3'], halfA3, geo['step'], chi2Limit,
                                     numerical=method == 'intArea', flat=bool(blocked))
                    fitted.append((found, cut, place['a3'], halfA3, geo['step'], found.pop('noPeak')))
                # cut is a peak that reaches past the scan. A window that does
                # is a lesser thing: the other end still gives a background,
                # and the reflection is whole
                edgeA3 = _span(geo['a3'], place['a3'], halfA3)[2] and                     _reaches(cut, place['a3'], halfA3, found['background'], geo['a3'])
                edgeBackground = bool(steps[2]) and not edgeA3
                edgeDetector = rows[2] or columns[2]
                # another reflection is in the box if it crosses the sphere
                # within the A3 window and is then seen within the detector
                # window: the same three functionals that gave the extent
                inPeak = np.abs(offsets[0]) <= halfA3
                inBackground = (np.abs(offsets[0]) <= wholeA3) & ~np.isin(np.sign(offsets[0]), list(blocked))
                near = (inPeak | inBackground) & (np.abs(offsets[1]) <= halfGamma) & (np.abs(offsets[2]) <= halfZ)
                found['narrowed'] = bool(narrowed)
                found['centreByHand'] = hand is not None
                found['a3HalfWidth'] = float(halfA3)
                # What the number was made from, so that it can be looked at:
                # the rocking curve of exactly the pixels and steps used, and
                # where the background line (found['background'] and
                # found['slope'], per pixel) has its origin in A3.
                found['curve'] = {'a3': cut.a3.copy(), 'y': cut.y.sum(axis=(1, 2)),
                                  'sigma': np.sqrt(cut.variance.sum(axis=(1, 2))),
                                  'used': cut.good.sum(axis=(1, 2)), 'predicted': float(place['a3']),
                                  'half': float(halfA3), 'blocked': sorted(blocked)}
                found['lineOrigin'] = float(place['a3'])
                found.setdefault('slope', 0.0)
                # and the region itself: the steps, rows and columns that were cut out
                found['region'] = {'shape': 'box', 'steps': steps[:2], 'rows': rows[:2], 'columns': columns[:2],
                                   'centre': (float(place['a3']), float(place['gamma']), float(height)),
                                   'halves': (float(halfA3), float(halfGamma), float(halfZ)),
                                   'blocked': sorted(blocked)}
            gap = np.linalg.norm(apart, axis=1)
            near &= gap > 1e-6
            # the other reflections round this one, to be drawn with the region
            around = np.flatnonzero((gap > 1e-6) & (np.abs(offsets) <= 6.0 * extent[:, None]).all(axis=0))
            found['nearby'] = []
            for j in around[np.argsort(gap[around])][:12]:
                # found with the first-order offsets, placed exactly
                there = _place(othersQ[j], geo)
                if there is not None:
                    found['nearby'].append({'hkl': [float(v) for v in others[j]], 'a3': there['a3'],
                                            'gamma': there['gamma'],
                                            'height': float(geo['offset'] + geo['radius'] * np.tan(there['nu']))})
            neighbour = [float(v) for v in others[np.flatnonzero(near)[np.argmin(gap[near])]]] if near.any() else None
            lorentz = seen['lorentz']
            found.update({
                'hkl': list(hkl), 'file': getattr(df, 'fileName', ''), 'fileIndex': index, 'method': method,
                'lorentz': lorentz, 'F2': found['intensity'] / lorentz, 'sigmaF2': found['sigma'] / lorentz,
                'a3': seen['a3'], 'gamma': seen['gamma'], 'nu': seen['nu'], 'step': seen['step'],
                'row': seen['row'], 'column': seen['column'], 'q': q,
                'edgeA3': bool(edgeA3), 'edgeBackground': bool(edgeBackground),
                'edgeDetector': bool(edgeDetector), 'masked': float(found['masked']),
                'onRing': UB.ringAt(float(np.linalg.norm(q)), rings, ringTolerance),
                'neighbour': neighbour})
            results.append(found)
    # Where a reflection cannot say where it is, `reference` can: its centre
    # (A3, degrees) and width as found elsewhere, e.g. at the lowest
    # temperature of a series. {hkl: (centre, width)}, see `series`.
    known = dict((_key(hkl), value) for hkl, value in (reference or {}).items())
    located = [f[0] for f in fitted if not f[5] and not f[0]['badFit'] and f[0]['intensity'] > 10.0 * f[0]['sigma']]
    if method in ('profile', 'intArea', 'adaptive') and known:
        for found, cut, centre, half, step, noPeak in fitted:
            if any(found is r for r in located) or _key(found['hkl']) not in known:
                continue
            middle, width = known[_key(found['hkl'])]
            width = float(np.clip(width, 0.5 * step, max(half, 0.5 * step)))
            if method == 'adaptive':
                window = min(half, 4.0 * width + 0.5 * step)
                found.update(_box(cut, middle, window, background)[0], window=float(window),
                             centre=float(middle), width=width, chi2=None, badFit=None, fromReference=True,
                             lineOrigin=float(middle))
            elif noPeak:
                again = _fixedProfile(cut, middle, half, width, numerical=method == 'intArea')
                if not again['badFit']:
                    found.update(again, fromReference=True, lineOrigin=float(middle))
    if method == 'adaptive':
        for found, cut, centre, half, step, noPeak in fitted:
            found['badFit'] = None
        if not located:
            # no reflection says how wide a rocking curve is: the box as it is
            for found, cut, centre, half, step, noPeak in fitted:
                found.update(_box(cut, centre, half, background)[0], window=float(half), centre=None, width=None,
                             chi2=None)
    if located:
        if True:
            # the width of a rocking curve: a part that is an angle (mosaic)
            # and a part that is a thickness in Q, which the crystal crosses
            # at a rate set by the Lorentz factor
            widths = np.array([r['width'] for r in located])
            factors = np.array([r['lorentz'] for r in located])
            parts = None
            if len(located) >= 4 and np.ptp(factors) > 0.2 * factors.mean():
                from scipy.optimize import nnls
                parts = nnls(np.column_stack([np.ones_like(factors), factors ** 2]), widths ** 2)[0]
            for found, cut, centre, half, step, noPeak in fitted:
                if found.get('fromReference'):
                    continue
                width = float(np.median(widths)) if parts is None else \
                    float(np.sqrt(parts[0] + parts[1] * found['lorentz'] ** 2))
                width = float(np.clip(width, 0.5 * step, max(half, 0.5 * step)))
                if method == 'adaptive':
                    # the reflection's own width where it has one worth the
                    # name, and its own centre; else those of the others
                    own = any(found is r for r in located)
                    middle = found['centre'] if own else centre
                    window = min(half, 4.0 * (max(width, found['width']) if own else width) + 0.5 * step)
                    found.update(_box(cut, middle, window, background)[0], window=float(window),
                                 centre=float(middle), width=found['width'] if own else width, chi2=None,
                                 lineOrigin=float(middle))
                elif noPeak:
                    again = _fixedProfile(cut, centre, half, width, numerical=method == 'intArea')
                    if again['badFit']:
                        continue
                    found.update(again)
    for found, cut, centre, half, step, noPeak in fitted:
        found['F2'] = found['intensity'] / found['lorentz']
        found['sigmaF2'] = found['sigma'] / found['lorentz']
    if stitch and len(ds) > 1:
        settings = dict(method=method, radial=radial, transverse=transverse, vertical=vertical, shell=shell,
                        background=background, a3Width=a3Width, twoThetaWidth=twoThetaWidth, zWidth=zWidth,
                        centring=centring, ringTolerance=ringTolerance, chi2Limit=chi2Limit, solidAngle=solidAngle,
                        reference=reference, narrow=narrow, a3Widths=a3Widths, centres=centres)
        results += _stitched(ds, ub, results, settings)
    return results


# ---------------------------------------------------------------------------
# A series: the same reflections at many temperatures or fields
# ---------------------------------------------------------------------------

#: what a series can run along, and where a DataFile keeps it
PARAMETERS = {'temperature': 'temperature', 'field': 'magneticField', 'electric field': 'electricField'}


def _key(hkl):
    return tuple(float(np.round(v, 4)) + 0.0 for v in hkl)


def parameterOf(df, parameter='temperature'):
    """The temperature (K), field (T) or electric field of a file.

    Args:

        - df (DataFile): the file

    Kwargs:

        - parameter (str): 'temperature', 'field', 'electric field', 'file number' or 'file' (default 'temperature')

    Returns:

        - the mean of what the file holds (float), or nan. 'file number' is
          the scan number in the file name (dmc2022n012105.hdf: 12105). 'file'
          gives nan: the series then runs along the order of the files.
    """
    if parameter == 'file number':
        try:
            return float(int(os.path.splitext(os.path.basename(str(df.fileName)))[0].split('n')[-1]))
        except (AttributeError, ValueError):
            return float('nan')
    value = getattr(df, PARAMETERS.get(parameter, ''), None)
    try:
        value = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return float('nan')
    value = value[np.isfinite(value)]
    return float(value.mean()) if value.size else float('nan')


def series(ds, ub, hkls, parameter='temperature', method='intArea', reference=None, values=None, **settings):
    """Integrate the same reflections in every file of `ds`, each file on its own, and say for every result at which temperature (or field) it was measured.

    An order parameter, a rocking curve followed through a transition. Files
    are never merged or stitched.

    Args:

        - ds (DataSet): a DataSet, or any sequence of single-crystal DataFiles
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkls (list): as for `integrate`

    Kwargs:

        - parameter (str): 'temperature', 'field', 'electric field', 'file
          number', or 'file' for the order of the files; with `values` the
          name of what they are (default 'temperature')
        - method (str): any method of `integrate` (default 'intArea')
        - reference (str or int): None, 'lowest', 'highest', or the index of a
          file. With a reference the methods that fit ('profile', 'intArea',
          'adaptive') take centre and width of a reflection they cannot
          locate from the same reflection in that file, where it could be
          located, instead of the predicted centre and the width of other
          reflections. Above a transition this integrates where the peak was.
          'box' and 'ellipsoid' use a fixed region and do not need it.
          (default None)
        - values (list): one value per file, typed by hand (nan: none), instead
          of what the files hold (default None)
        - settings: passed on to `integrate` (radial, transverse, ...)

    Returns:

        - the rows of `integrate`, each with 'x' (the parameter), 'parameter',
          'temperature', 'field' and 'referenceFile', sorted by reflection and
          then by x.
    """
    settings = dict(settings, method=method, stitch=False)
    files = list(ds)
    if values is not None:
        if len(values) != len(files):
            raise ValueError('%d values typed for %d files' % (len(values), len(files)))
        values = [float(v) for v in values]
    elif parameter == 'file':
        values = [float(i) for i in range(len(files))]
    elif parameter in PARAMETERS or parameter == 'file number':
        values = [parameterOf(df, parameter) for df in files]
    else:
        raise ValueError("a series runs along %s, 'file number' or 'file', not %r" % (', '.join(repr(p) for p in PARAMETERS), parameter))
    chosen = None
    if reference is not None and method in ('profile', 'intArea', 'adaptive'):
        finite = [i for i, v in enumerate(values) if np.isfinite(v)]
        if reference == 'lowest':
            chosen = min(finite, key=lambda i: values[i]) if finite else None
        elif reference == 'highest':
            chosen = max(finite, key=lambda i: values[i]) if finite else None
        else:
            chosen = int(reference)
            if not 0 <= chosen < len(files):
                raise ValueError('the reference is file %d, and there are %d files' % (chosen, len(files)))
    known = {}
    if chosen is not None:
        for row in integrate([files[chosen]], ub, hkls, **settings):
            if row.get('width') and row.get('centre') is not None and not row.get('badFit') \
                    and not row.get('constrained') and row['intensity'] > 10.0 * row['sigma']:
                known[_key(row['hkl'])] = (float(row['centre']), float(row['width']))
    rows = integrate(files, ub, hkls, reference=known or None, **settings)
    for row in rows:
        df = files[row['fileIndex']]
        row.update({'x': values[row['fileIndex']], 'parameter': parameter,
                    'temperature': parameterOf(df, 'temperature'), 'field': parameterOf(df, 'field'),
                    'referenceFile': None if chosen is None else getattr(files[chosen], 'fileName', ''),
                    'fromReference': bool(row.get('fromReference'))})
    rows.sort(key=lambda row: (_key(row['hkl']), row['x'] if np.isfinite(row['x']) else np.inf, row['fileIndex']))
    return rows


def seriesCurves(rows):
    """The rows of `series` reflection by reflection.

    Args:

        - rows (list): the rows of `series`

    Returns:

        - {hkl: {'x', 'intensity', 'sigma', 'F2', 'sigmaF2', 'centre',
          'width', 'file', 'flags'}}, each a list along the series. Centre
          (A3, degrees) and width (degrees) are nan where the method does not
          give them.
    """
    curves = {}
    for row in rows:
        curve = curves.setdefault(_key(row['hkl']), dict((name, []) for name in (
            'x', 'intensity', 'sigma', 'F2', 'sigmaF2', 'centre', 'width', 'file', 'flags')))
        for name in ('x', 'intensity', 'sigma', 'F2', 'sigmaF2', 'centre', 'width'):
            value = row.get(name)
            curve[name].append(float('nan') if value is None else float(value))
        curve['file'].append(row.get('file', ''))
        curve['flags'].append(flags(row))
    return curves


def _name(hkl):
    return '(%s)' % ' '.join('%d' % round(v) if abs(v - round(v)) < 1e-6 else '%.4g' % v for v in hkl)


def writeSeries(path, rows, wide=False, quantity='intensity', header=''):
    """Write the rows of `series` as a text table.

    Args:

        - path (str): a file name
        - rows (list): the rows of `series`

    Kwargs:

        - wide (bool): Long (the default): one line per reflection and file,
          with h k l, the file, x, temperature, field, I, sigma(I), F2,
          sigma(F2), centre, width and flags. Wide: one line per file, x
          first, then `quantity` and its sigma for every reflection: the shape
          a plotting program wants. (default False)
        - quantity (str): 'intensity' or 'F2' (default 'intensity')
        - header (str): `header` is written first, every line of it as a comment (default '')

    Returns:

        - the number of lines of data written (int)
    """
    lines = ['# ' + line for line in str(header).splitlines()]
    parameter = rows[0].get('parameter', 'x') if rows else 'x'
    if not wide:
        lines.append('# h k l file %s temperature field I sigma(I) F2 sigma(F2) centre width flags' % parameter.replace(' ', '_'))
        for row in rows:
            hkl = ['%d' % round(v) if _whole(row['hkl']) else '%.4f' % v for v in row['hkl']]
            numbers = [row.get(name) for name in ('x', 'temperature', 'field', 'intensity', 'sigma', 'F2', 'sigmaF2',
                                                  'centre', 'width')]
            lines.append(' '.join(hkl + [os.path.basename(str(row.get('file', '-'))) or '-'] +
                                  ['%.6g' % (float('nan') if v is None else v) for v in numbers] +
                                  [','.join(flags(row)) or '-']))
        count = len(rows)
    else:
        error = {'intensity': 'sigma', 'F2': 'sigmaF2'}[quantity]
        curves = seriesCurves(rows)
        files = []
        for row in rows:
            if (row['fileIndex'], row.get('file', ''), row['x']) not in files:
                files.append((row['fileIndex'], row.get('file', ''), row['x']))
        files.sort(key=lambda f: (f[2] if np.isfinite(f[2]) else np.inf, f[0]))
        lines.append('# %s file ' % parameter.replace(' ', '_') + ' '.join(
            '%s%s sigma%s' % ('I' if quantity == 'intensity' else 'F2', _name(hkl).replace(' ', ','),
                              _name(hkl).replace(' ', ',')) for hkl in curves))
        table = dict(((_key(row['hkl']), row['fileIndex']), row) for row in rows)
        for index, name, x in files:
            cells = ['%.6g' % x, os.path.basename(str(name)) or '-']
            for hkl in curves:
                row = table.get((hkl, index))
                cells += ['nan', 'nan'] if row is None else ['%.6g' % row[quantity], '%.6g' % row[error]]
            lines.append(' '.join(cells))
        count = len(files)
    with _opened(path) as handle:
        handle.write('\n'.join(lines) + '\n')
    return count


class _Joined(object):
    """The end of one scan and the start of the next as one scan: what
    `integrate` reads of a DataFile, for the steps round the joint."""

    def __init__(self, first, second, steps=80):
        a3First = np.asarray(first.A3, dtype=float).reshape(-1)
        a3Second = np.asarray(second.A3, dtype=float).reshape(-1)
        step = float(np.mean(np.abs(np.diff(a3First))))
        rising = a3First[-1] >= a3First[0]
        # the step the scans share is measured twice; it is taken once
        new = (a3Second - a3First[-1]) * (1.0 if rising else -1.0) > 0.5 * step
        start = int(np.argmax(new)) if new.any() else len(a3Second)
        low, high = max(len(a3First) - steps, 0), min(start + steps, len(a3Second))
        self.A3 = np.concatenate([a3First[low:], a3Second[start:high]])
        self.counts = np.concatenate([np.asarray(first.counts)[low:], np.asarray(second.counts)[start:high]])
        self.monitor = np.concatenate([np.asarray(first.monitor, dtype=float).reshape(-1)[low:],
                                       np.asarray(second.monitor, dtype=float).reshape(-1)[start:high]])
        self.mask = np.concatenate([np.asarray(first.mask, dtype=bool)[low:],
                                    np.asarray(second.mask, dtype=bool)[start:high]])
        for name in ('normalization', 'pixelPosition', 'Ki', 'ki', 'q_temp', 'sampleOffsetZ'):
            setattr(self, name, getattr(first, name))
        self.fileName = '%s + %s' % (getattr(first, 'fileName', ''), getattr(second, 'fileName', ''))


def _join(first, second):
    """Whether `second` starts where `first` ends, with the same geometry."""
    a, b = np.asarray(first.A3, dtype=float).reshape(-1), np.asarray(second.A3, dtype=float).reshape(-1)
    if len(a) < 2 or len(b) < 2:
        return False
    step = float(np.mean(np.abs(np.diff(a))))
    same = abs(float(first.Ki) - float(second.Ki)) < 1e-6 * float(first.Ki) \
        and np.shape(first.pixelPosition) == np.shape(second.pixelPosition) \
        and np.allclose(first.pixelPosition, second.pixelPosition) \
        and abs(float(first.sampleOffsetZ) - float(second.sampleOffsetZ)) < 1e-9 \
        and np.sign(a[-1] - a[0]) == np.sign(b[-1] - b[0])
    gap = ((b[0] - a[-1] + 180.0) % 360.0 - 180.0) * np.sign(a[-1] - a[0])
    return bool(same and -0.5 * step <= gap <= 1.5 * step)


def _stitched(ds, ub, results, settings):
    """Results over joined scans for the reflections two adjacent scans each
    cut."""
    extra = []
    for i, first in enumerate(ds):
        for j, second in enumerate(ds):
            if i == j or not _join(first, second):
                continue
            cutFirst = set(tuple(np.round(r['hkl'], 4)) for r in results if r['fileIndex'] == i and r['edgeA3'])
            both = [r['hkl'] for r in results if r['fileIndex'] == j and r['edgeA3']
                    and tuple(np.round(r['hkl'], 4)) in cutFirst]
            if not both:
                continue
            joined = _Joined(first, second)
            for result in integrate([joined], ub, both, stitch=False, **settings):
                if result['edgeA3']:
                    continue
                result.update({'stitched': True, 'fileIndex': None, 'source': joined})
                extra.append(result)
    return extra


def merge(results):
    """One row per reflection and method from the per-file results: the mean weighted by 1/sigma^2, and how well the files agree.

    A measurement cut by the scan range or by the detector, or with more than
    MASKED_LIMIT of the peak masked, is not a measurement of the same thing as
    a complete one, so such ones are left out whenever a complete one exists;
    if all are cut the row is marked `incomplete`. A reflection cut by the
    scan in every one of several files is `split` between them -- the end of
    one scan and the start of the next -- and gets no number at all: the mean
    of two halves is not the reflection, and their sum counts the step the
    scans share twice. Results that are nan, and bad profile fits when a good
    one exists, are left out as well.

    Args:

        - results (list): the per-file results of `integrate`

    Returns:

        - list of rows. Each row: hkl, method, intensity, sigma, F2, sigmaF2,
          lorentz, files (the file names used), count (how many), scatter (the
          standard deviation of F2 between the files, None for one file), chi2
          (scatter against the errors, per degree of freedom; about 1 when the
          files agree), incomplete.
    """
    groups = {}
    for result in results:
        key = (result['method'],) + tuple(np.round(result['hkl'], 4))
        groups.setdefault(key, []).append(result)
    rows = []
    for key, group in groups.items():
        group = [r for r in group if np.isfinite(r['intensity']) and np.isfinite(r['sigma']) and r['sigma'] > 0]
        if not group:
            continue
        cut = lambda r: r['edgeA3'] or r['edgeDetector'] or r.get('masked', 0.0) > MASKED_LIMIT
        for bad in (cut, lambda r: bool(r.get('badFit'))):
            if any(not bad(r) for r in group):
                group = [r for r in group if not bad(r)]
        split = len(group) > 1 and all(r['edgeA3'] for r in group)
        weight = np.array([1.0 / r['sigmaF2'] ** 2 for r in group])
        f2 = np.array([r['F2'] for r in group])
        mean = float(weight @ f2 / weight.sum())
        row = {'hkl': list(group[0]['hkl']), 'method': key[0],
               'F2': mean, 'sigmaF2': float(1.0 / np.sqrt(weight.sum())),
               'files': [r['file'] for r in group], 'count': len(group), 'scatter': None, 'chi2': None,
               'incomplete': bool(any(cut(r) for r in group)), 'split': bool(split)}
        weight = np.array([1.0 / r['sigma'] ** 2 for r in group])
        row['intensity'] = float(weight @ np.array([r['intensity'] for r in group]) / weight.sum())
        row['sigma'] = float(1.0 / np.sqrt(weight.sum()))
        row['lorentz'] = float(np.mean([r['lorentz'] for r in group]))
        if len(group) > 1:
            row['scatter'] = float(np.std(f2, ddof=1))
            row['chi2'] = float(np.sum((f2 - mean) ** 2 / np.array([r['sigmaF2'] ** 2 for r in group]))
                                / (len(group) - 1))
        if split:
            row.update({'F2': float('nan'), 'sigmaF2': float('nan'), 'intensity': float('nan'),
                        'sigma': float('nan')})
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# The rocking curve of a reflection
# ---------------------------------------------------------------------------

def rockingCurve(df, ub, hkl, radial=RADIAL, transverse=TRANSVERSE, vertical=VERTICAL,
                 background=BACKGROUND, a3Width=None, twoThetaWidth=None, zWidth=None, details=False,
                 solidAngle=True):
    """The rocking curve of one reflection in one DataFile: C / (eps m) summed over the detector window of the box, at every step of its A3 window.

    The arguments are those of `integrate`, and the window is the one that
    method='box' cuts with them.

    Args:

        - df (DataFile): the file
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkl (list): (h, k, l)

    Kwargs:

        - radial (float): as for `integrate` (default RADIAL)
        - transverse (float): as for `integrate` (default TRANSVERSE)
        - vertical (float): as for `integrate` (default VERTICAL)
        - background (float): as for `integrate` (default BACKGROUND)
        - a3Width (float): as for `integrate` (default None)
        - twoThetaWidth (float): as for `integrate` (default None)
        - zWidth (float): as for `integrate` (default None)
        - details (bool): return the dict below as well (default False)
        - solidAngle (bool): as for `integrate` (default True)

    Returns:

        - (a3, profile, sigma), a3 in degrees and sigma from counting
          statistics, or None if the reflection does not cross the Ewald
          sphere on the detector within the scan. With details=True a dict
          follows:

          a3        degrees at which the reflection is predicted
          half      half width of the peak part of the window, degrees; the steps
                    further from a3 than this are the two background ends
          weight    width of every step, radians
          used      pixels summed at every step
    """
    geo = _geometry(df)
    seen, place = _predict(df, ub, hkl, geo)
    if seen['step'] is None or not seen['onDetector']:
        return None
    data = _scanData(df, solidAngle)
    radii = np.array([radial, transverse, vertical], dtype=float)
    (halfA3, halfGamma, halfZ), _functionals = _extent(place, geo, radii)
    halfA3 = halfA3 if a3Width is None else float(a3Width)
    halfGamma = halfGamma if twoThetaWidth is None else np.deg2rad(float(twoThetaWidth))
    halfZ = halfZ if zWidth is None else float(zWidth)
    wholeA3 = halfA3 + max(background * halfA3, 2.0 * geo['step']) if background else halfA3
    steps = _span(geo['a3'], place['a3'], wholeA3)
    rows = _span(geo['height'], geo['offset'] + geo['radius'] * np.tan(place['nu']), halfZ)
    columns = _span(geo['angle'], place['gamma'], halfGamma)
    cut = _Cut(data, geo, steps[:2], rows[:2], columns[:2])
    curve = (cut.a3.copy(), cut.y.sum(axis=(1, 2)), np.sqrt(cut.variance.sum(axis=(1, 2))))
    if not details:
        return curve
    return curve + ({'a3': place['a3'], 'half': float(halfA3), 'weight': cut.weight.copy(),
                     'used': cut.good.sum(axis=(1, 2))},)


def _edges(axis, low, high):
    """Outer edges of the entries low..high-1 of an evenly spaced axis."""
    step = float(np.median(np.diff(axis))) if len(axis) > 1 else 0.0
    return sorted([float(axis[low] - 0.5 * step), float(axis[high - 1] + 0.5 * step)])


def _rectangle(x, y):
    return (np.array([x[0], x[1], x[1], x[0], x[0]]), np.array([y[0], y[0], y[1], y[1], y[0]]))


def regionImages(df, result, margin=0.5, solidAngle=True):
    """The data round one integrated reflection, with the region it was integrated over.

    Three views of the scan round the reflection, each wider than the region
    by `margin` times its size on either side (3 to 25 steps, rows or
    columns; the time taken goes with the volume): the detector summed over
    the A3 steps of the peak, and the scan against A3 summed over the rows and
    over the columns of the region. With them the outline of the region in
    each view, and where the other reflections of the list are predicted.

    Args:

        - df (DataFile): the file the result is from (for a result over two joined scans, result['source'])
        - result (dict): one result of `integrate`

    Kwargs:

        - margin (float): how much wider than the region the views are, in units of its size (default 0.5)
        - solidAngle (bool): as it was for `integrate` (default True)

    Returns:

        - dict, or None for a result without a region:

          a3, twoTheta, height   axes of the views: degrees, degrees (absolute), mm on the detector (up positive)
          detector               (height, twoTheta) C / (eps m) summed over the A3 steps of the peak; NaN where masked
          a3TwoTheta             (a3, twoTheta) summed over the rows of the region
          a3Height               (a3, height) summed over the columns of the region
          outlines               {view: [(x, y, 'peak' or 'background'), ...]}, closed lines in the units of the axes
          nearby                 [{'hkl', 'a3', 'twoTheta', 'height', 'inside': {view: bool}}]: the other
                                 reflections; 'inside' says whether one is within the region along the direction
                                 a view is summed over
          window                 (centre, half width) of the peak in A3, degrees
          exact                  False for the ellipsoid, whose outline is its image to first order

    For the box methods the outline is that of the pixels and steps used;
    'profile' and 'intArea' fit every step of the window, which is then one
    outline of the kind 'peak'. The
    ellipsoid is decided pixel by pixel in Q; its outline here is the shadow
    of the ellipsoid (solid) and of the outside of its background shell.
    """
    region = result.get('region')
    if region is None:
        return None
    geo = _geometry(df)
    data = _scanData(df, solidAngle)
    box = region['shape'] == 'box'
    a0, g0, z0 = region['centre']
    halfA3, halfGamma, halfZ = region['halves']
    middle = result['centre'] if result.get('method') == 'adaptive' and result.get('centre') is not None else a0
    half = result.get('window') or result.get('a3HalfWidth') or halfA3

    def wider(span, size):
        pad = int(np.clip(np.ceil(margin * (span[1] - span[0])), 3, 25))
        return max(span[0] - pad, 0), min(span[1] + pad, size)

    shape = data['counts'].shape
    steps, rows, columns = [wider(region[name], size) for name, size in zip(('steps', 'rows', 'columns'), shape)]
    cut = _Cut(data, geo, steps, rows, columns)
    side = 1.0 if g0 >= 0 else -1.0
    scale = np.array([1.0, side * 180.0 / np.pi, 1000.0])       # to degrees, degrees of |2 theta|, mm
    angle, high = geo['angle'][slice(*columns)], geo['height'][slice(*rows)]
    inA3 = np.abs(cut.a3 - middle) <= half
    if not inA3.any():
        inA3[int(np.argmin(np.abs(cut.a3 - middle)))] = True
    if box:
        inRows = (np.arange(*rows) >= region['rows'][0]) & (np.arange(*rows) < region['rows'][1])
        inColumns = (np.arange(*columns) >= region['columns'][0]) & (np.arange(*columns) < region['columns'][1])
    else:
        inRows, inColumns = np.abs(high - z0) <= halfZ, np.abs(angle - g0) <= halfGamma
    detector = cut.y[inA3].sum(axis=0)
    detector[~cut.good[inA3].any(axis=0)] = np.nan
    views = {'a3': cut.a3.copy(), 'twoTheta': angle * scale[1], 'height': high * scale[2],
             'detector': detector, 'a3TwoTheta': cut.y[:, inRows, :].sum(axis=1),
             'a3Height': cut.y[:, :, inColumns].sum(axis=2), 'window': (float(middle), float(half)),
             'exact': bool(box)}
    planes = {'detector': (1, 2), 'a3TwoTheta': (0, 1), 'a3Height': (0, 2)}
    outlines = dict((name, []) for name in planes)
    if box:
        whole = _edges(geo['a3'], *region['steps'])
        for blocked in region['blocked']:               # no background from the side a neighbour is on
            whole[1 if blocked > 0 else 0] = a0 + blocked * halfA3
        spans = {'peak': [(middle - half, middle + half), None, None], 'background': [tuple(whole), None, None]}
        if result.get('method') in ('profile', 'intArea'):
            # a fit to every step of the window: there is no part of it that
            # is peak and another that is background
            spans = {'peak': [tuple(whole), None, None]}
        for kind in spans:
            spans[kind][1] = tuple(sorted(v * scale[1] for v in _edges(geo['angle'], *region['columns'])))
            spans[kind][2] = tuple(v * scale[2] for v in _edges(geo['height'], *region['rows']))
        for name, (i, j) in planes.items():
            for kind in (('peak',) if name == 'detector' else [k for k in ('background', 'peak') if k in spans]):
                outlines[name].append(_rectangle(spans[kind][i], spans[kind][j]) + (kind,))
    else:
        turn = np.linspace(0.0, 2.0 * np.pi, 121)
        circle = np.array([np.cos(turn), np.sin(turn)])
        shadow = np.asarray(region['shadow']) * scale[:, None]
        centre = np.array([a0, g0, z0]) * scale
        for name, (i, j) in planes.items():
            part = shadow[[i, j]]
            lower = np.linalg.cholesky(part @ part.T + 1e-30 * np.eye(2))
            for kind, factor in (('background', region['shell']), ('peak', 1.0)):
                x, y = centre[[i, j]][:, None] + factor * (lower @ circle)
                outlines[name].append((x, y, kind))
    views['outlines'] = outlines
    limits = np.array(region['halves']) * (1.0 if box else region['shell'])
    limits[0] = max(limits[0], half) if box else limits[0]
    nearby = []
    for other in result.get('nearby') or []:
        offset = np.array([other['a3'] - (middle if box else a0), other['gamma'] - g0, other['height'] - z0])
        within = np.abs(offset) <= limits
        nearby.append({'hkl': other['hkl'], 'a3': other['a3'], 'twoTheta': other['gamma'] * scale[1],
                       'height': other['height'] * scale[2],
                       'inside': {'detector': bool(within[0]), 'a3TwoTheta': bool(within[2]),
                                  'a3Height': bool(within[1])}})
    views['nearby'] = nearby
    return views


# ---------------------------------------------------------------------------
# Writing results to a file
# ---------------------------------------------------------------------------

def flags(result):
    """Names of the flags that are set in a result of `integrate` or in a row of `merge`.

    Args:

        - result (dict): a result of `integrate` or a row of `merge`

    Returns:

        - list of the names (str)
    """
    return [name for name in ('edgeA3', 'edgeBackground', 'edgeDetector', 'masked', 'onRing', 'neighbour',
                              'badFit', 'incomplete', 'split')
            if result.get(name)]


def _measured(rows, skipFlagged):
    """The rows that hold a measurement; with skipFlagged without those cut by
    the scan or by the detector, those with a neighbour in the region and
    those with more than MASKED_LIMIT of the peak masked. A background end cut
    by the scan (edgeBackground) does not disqualify."""
    rows = [row for row in rows if np.isfinite(row['F2']) and np.isfinite(row['sigmaF2'])]
    if skipFlagged:
        rows = [row for row in rows if not {'edgeA3', 'edgeDetector', 'neighbour', 'incomplete'} & set(flags(row))
                and not row.get('masked', 0.0) > MASKED_LIMIT]
    return rows


def _whole(hkl):
    return bool(np.abs(np.asarray(hkl, dtype=float) - np.round(hkl)).max() < 1e-4)


def _opened(path):
    """A file name opened for writing; an open file as it is."""
    return _Open(path) if hasattr(path, 'write') else open(path, 'w')


class _Open(object):
    """A file that is already open, for a `with`: left open at the end, it is
    the caller's. (contextlib.nullcontext, which is Python 3.7.)"""

    def __init__(self, handle):
        self.handle = handle

    def __enter__(self):
        return self.handle

    def __exit__(self, *_exc):
        return False


def writeTable(path, rows, skipFlagged=False):
    """Write results of `integrate`, or rows of `merge`, as a text table.

    A header line starting with '#', then h k l F2 sigma(F2) I sigma(I) A3
    gamma nu flags, one reflection per line. What a row does not have (the
    angles of a merged one) is written as nan, no flag as '-'.

    Args:

        - path (str): a file name or an open file
        - rows (list): results of `integrate`, or rows of `merge`

    Kwargs:

        - skipFlagged (bool): Rows without a measurement are left out, and
          with skipFlagged those cut by the scan or by the detector and those
          with a neighbour in the region. (default False)

    Returns:

        - the number of reflections written (int)
    """
    rows = _measured(rows, skipFlagged)
    with _opened(path) as handle:
        handle.write('# h k l F2 sigma(F2) I sigma(I) A3 gamma nu flags\n')
        for row in rows:
            hkl = ['%d' % round(v) if _whole(row['hkl']) else '%.4f' % v for v in row['hkl']]
            numbers = [row['F2'], row['sigmaF2'], row['intensity'], row['sigma']]
            numbers += [float('nan') if row.get(key) is None else row[key] for key in ('a3', 'gamma', 'nu')]
            handle.write(' '.join(hkl + ['%.6g' % v for v in numbers] + [','.join(flags(row)) or '-']) + '\n')
    return len(rows)


def writeFullProf(path, rows, wavelength, title='', propagation=None, ub=None, scale=None, skipFlagged=False):
    """Write F2 and its error as a FullProf single-crystal .int file.

    In the layout of the files DataRed makes: a title, the format, the
    wavelength, and then h k l F2 sigma code 2theta and three angles that
    stay at zero.

    Args:

        - path (str): a file name, or an open file
        - rows (list): results of `integrate` or rows of `merge`
        - wavelength (float): AA

    Kwargs:

        - title (str): the title line of the file (default '')
        - propagation (array): None for the reflections with integer hkl,
          which is all this layout can hold. With a propagation vector k
          (r.l.u.) the file is the one for satellites instead: k is in the
          header as vector 1, and a reflection G + k is written as G with the
          number 1. A satellite G - k is written as G with the number 2, and
          -k is then listed as a second vector -- which is how FullProf places
          it (checked by running it: "h k l 2" lands at |G - k|). The PCR file
          must list the same two vectors. (default None)
        - ub (array): for 2theta of rows that carry neither q nor gamma and nu (default None)
        - scale (float): F2 and sigma are multiplied by this, since F14.4
          keeps four decimals; None takes the power of ten that puts the
          largest F2 between 1e4 and 1e5. It is noted in the title.
          (default None)
        - skipFlagged (bool): as for `writeTable` (default False)

    Returns:

        - dict: written, leftOut (measured rows this file cannot hold) and
          scale.
    """
    rows = _measured(rows, skipFlagged)
    # the vectors FullProf is given, in order: k1, -k1, k2, -k2, ... of which
    # only those that carry a reflection are written, numbered as they come
    arms = [sign * v for v in UB.propagationVectors(propagation) for sign in (1.0, -1.0)]
    if propagation is not None and not arms:
        arms = [np.zeros(3)]
    which = {}
    for index, row in enumerate(rows):
        hkl = np.asarray(row['hkl'], dtype=float)
        if propagation is None:
            if _whole(hkl):
                which[index] = None
            continue
        for arm, shift in enumerate(arms):
            if _whole(hkl - shift):
                which[index] = arm
                break
    used = sorted(set(arm for arm in which.values() if arm is not None))
    numberOf = dict((arm, number) for number, arm in enumerate(used, start=1))
    kept = [row for index, row in enumerate(rows) if index in which]
    armsOf = [which[index] for index in sorted(which)]
    numbersOf = [numberOf.get(arm, 1) for arm in armsOf]
    if scale is None:
        largest = max([abs(row['F2']) for row in kept] + [0.0])
        scale = 10.0 ** (4 - int(np.floor(np.log10(largest)))) if largest > 0 else 1.0
    lines = ['TITLE   %s (F2 and sigma multiplied by %g)' % (title, scale),
             '(3i4,2F14.4,i5,4f8.2)' if propagation is None else '(3i4,i5,2F14.4,i5,4f8.2)',
             '%9.5f%4d%4d' % (wavelength, 0, 0)]
    if propagation is not None:
        listed = used if used else [0]
        lines.append('%6d  ! Number of Propagation vectors' % len(listed))
        for number, arm in enumerate(listed, start=1):
            lines.append('%4d%10.4f%10.4f%10.4f' % ((number,) + tuple(arms[arm] + 0.0)))
    for row, number, arm in zip(kept, numbersOf, armsOf):
        if row.get('q') is not None or ub is not None:
            q = row['q'] if row.get('q') is not None else np.asarray(ub, dtype=float) @ np.asarray(row['hkl'], dtype=float)
            twoTheta = 2.0 * np.arcsin(np.linalg.norm(q) * wavelength / (4.0 * np.pi))
        elif row.get('gamma') is not None and row.get('nu') is not None:
            twoTheta = np.arccos(np.cos(np.deg2rad(row['gamma'])) * np.cos(np.deg2rad(row['nu'])))
        else:
            raise ValueError('2theta of %s needs q, gamma and nu, or the ub' % (row['hkl'],))
        hkl = tuple(int(v) for v in np.round(np.asarray(row['hkl'], dtype=float)
                                              - (arms[arm] if arm is not None else 0.0)))
        numbers = (scale * row['F2'], scale * row['sigmaF2'], 1, np.rad2deg(twoTheta), 0.0, 0.0, 0.0)
        if propagation is None:
            lines.append('%4d%4d%4d%14.4f%14.4f%5d%8.2f%8.2f%8.2f%8.2f' % (hkl + numbers))
        else:
            # the two columns after the format are copied from a file
            # FullProf has read; what they hold is not known here
            lines.append('%4d%4d%4d%5d%14.4f%14.4f%5d%8.2f%8.2f%8.2f%8.2f%13.2f%5d'
                         % (hkl + (number,) + numbers + (0.0, 1)))
    with _opened(path) as handle:
        handle.write('\n'.join(lines) + '\n')
    return {'written': len(kept), 'leftOut': len(rows) - len(kept), 'scale': scale,
            'vectors': len(used) if propagation is not None else 0,
            'listed': [[float(x) + 0.0 for x in arms[arm]] for arm in used] if propagation is not None else []}
