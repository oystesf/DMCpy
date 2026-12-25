# SPDX-License-Identifier: MPL-2.0
"""Peak finding, indexing and UB refinement for single-crystal data.

The loop is the one of the PANTHER reduction GUI, from which the orientation
fit, the offset/tilt degeneracy test, the Friedel-pair check and the powder
ring masking are ported:

    seed UB  ->  find peaks  ->  index  ->  refine  ->  check  ->  repeat

Conventions (those of DMCpy, not of PANTHER):

- q = k_f - k_i, with k_i = k y_hat in the laboratory frame;
- the vertical axis, and the A3 rotation axis, is z;
- Q_sample = R(A3) q_lab with R as in DataFile.calculateQ;
- Q = UB hkl in 1/AA, UB containing the factor 2 pi.

A peak is a dict. The keys this module reads and writes are

    q           (3,) measured position, sample frame, 1/AA -- always
    hkl         (3,) assigned index, or None
    intensity   summed intensity of the peak
    a3          A3 at which the peak is in the Bragg condition, degrees, or None
    status      'new' | 'accepted' | 'rejected' | 'not found'
    method      how the position was obtained
    ring        name of the powder line it sits on, or ''
    residual    |q - UB hkl| from the last refinement, or None

Nothing here depends on Qt, and only `findPeaks` and `applyToDataSet` touch a
DataSet.
"""
import warnings
import numpy as np

from DMCpyZEBRA import flatPanel
from DMCpyZEBRA import TasUBlibDEG

#: fcc lattice constants (AA) of what is usually in the beam besides the sample
RING_MATERIALS = {
    'aluminium': 4.0495,   # sample can, cryostat tails
    'copper': 3.6149,      # sample holders, cold fingers
}
#: other spellings of the same metals
RING_ALIASES = {'al': 'aluminium', 'aluminum': 'aluminium', 'cu': 'copper'}

#: A fitted height and a tilt correlated by this much or more are one number,
#: and the height is refused rather than reported.
OFFSET_TILT_CORRELATION_LIMIT = 0.95

#: Sigmas a fitted offset has to clear before it is called seen.
OFFSET_DETECTION_SIGMAS = 2.0

#: Fewest reflections a height is fitted from. With eight the scatter of the
#: fitted height over repeated noise is 1.7 times its reported error.
MIN_FOR_HEIGHT = 6

DETECTOR_RADIUS = 0.8          # m
MONOCHROMATOR_DISTANCE = 2.82  # m


# ---------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------

def bMatrix(cell):
    """B for a cell, including the factor 2 pi, exactly as DMCpy.Sample builds it.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)

    Returns:

        - B (array): the 3 x 3 matrix
    """
    cell = np.asarray(cell, dtype=float)
    return TasUBlibDEG.calculateBMatrix(TasUBlibDEG.calcCell(cell))


def cellConstraint(cell, tol=1e-3):
    """The lattice system a cell is consistent with.

    Read from the numbers: refining the cell must not break a symmetry the
    starting cell has, and a refinement has no other way of knowing it.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)

    Kwargs:

        - tol (float): relative difference up to which two cell parameters are taken to be equal (default 1e-3)

    Returns:

        - system (str): name of the lattice system
        - free (list): the free parameters
        - expand (function): expands the free parameters to six numbers
    """
    a, b, c, al, be, ga = [float(x) for x in cell]
    same = lambda x, y: abs(x - y) <= tol * max(abs(x), abs(y), 1.0)
    right = lambda x: abs(x - 90.0) <= 1e-2
    if right(al) and right(be) and right(ga):
        if same(a, b) and same(b, c):
            return 'cubic', [a], lambda p: [p[0], p[0], p[0], 90.0, 90.0, 90.0]
        if same(a, b):
            return 'tetragonal', [a, c], lambda p: [p[0], p[0], p[1], 90.0, 90.0, 90.0]
        return 'orthorhombic', [a, b, c], lambda p: [p[0], p[1], p[2], 90.0, 90.0, 90.0]
    if right(al) and right(be) and abs(ga - 120.0) <= 1e-2 and same(a, b):
        return 'hexagonal', [a, c], lambda p: [p[0], p[0], p[1], 90.0, 90.0, 120.0]
    if same(a, b) and same(b, c) and same(al, be) and same(be, ga):
        return 'rhombohedral', [a, al], lambda p: [p[0], p[0], p[0], p[1], p[1], p[1]]
    if right(al) and right(ga):
        return 'monoclinic', [a, b, c, be], lambda p: [p[0], p[1], p[2], 90.0, p[3], 90.0]
    if right(al) and right(be):
        return 'monoclinic (c unique)', [a, b, c, ga], lambda p: [p[0], p[1], p[2], 90.0, 90.0, p[3]]
    if right(be) and right(ga):
        return 'monoclinic (a unique)', [a, b, c, al], lambda p: [p[0], p[1], p[2], p[3], 90.0, 90.0]
    return 'triclinic', [a, b, c, al, be, ga], lambda p: list(p)


#: the names of the free parameters of each lattice system, in the order of `cellConstraint`
CELL_PARAMETERS = {'cubic': ('a',), 'tetragonal': ('a', 'c'), 'orthorhombic': ('a', 'b', 'c'), 'hexagonal': ('a', 'c'),
                   'rhombohedral': ('a', 'alpha'), 'monoclinic': ('a', 'b', 'c', 'beta'),
                   'monoclinic (c unique)': ('a', 'b', 'c', 'gamma'), 'monoclinic (a unique)': ('a', 'b', 'c', 'alpha'),
                   'triclinic': ('a', 'b', 'c', 'alpha', 'beta', 'gamma')}
#: what a free parameter stands for where the lattice ties others to it
CELL_LABELS = {('cubic', 'a'): 'a (= b = c)', ('tetragonal', 'a'): 'a (= b)', ('hexagonal', 'a'): 'a (= b)',
               ('rhombohedral', 'a'): 'a (= b = c)', ('rhombohedral', 'alpha'): 'alpha (= beta = gamma)'}
#: what the lattice keeps, for the title of the cell in "What to refine"
CELL_KEPT = {'cubic': 'a = b = c, all angles 90', 'tetragonal': 'a = b, all angles 90', 'orthorhombic': 'all angles 90',
             'hexagonal': 'a = b; alpha = beta = 90 and gamma = 120 kept', 'rhombohedral': 'a = b = c, alpha = beta = gamma',
             'monoclinic': 'alpha = gamma = 90', 'monoclinic (c unique)': 'alpha = beta = 90',
             'monoclinic (a unique)': 'beta = gamma = 90', 'triclinic': 'nothing kept'}
#: Of parameters the reflections tie together, the first in this order is held (an angle before the lengths it is tied
#: to, an offset of the instrument before the cell, the panel distance before the zeros it can mimic, c before b before a)
HOLD_ORDER = ('alpha', 'beta', 'gamma', 'height', 'distance', 'nuZero', 'zero', 'c', 'b', 'a')
#: a cell parameter whose error comes out above this part of its value is held and the fit repeated
LOOSE = 0.02
#: why a parameter was held, for the report
CHOSEN = 'unticked in What to refine'
LOOSE_REASON = 'its error came out above %g %% of it with these reflections' % (100 * LOOSE)
#: of two parameters correlated above this after the fit, the first in HOLD_ORDER is held and the fit repeated: the
#: reflections do not tell them apart, though no exact tie shows before it (a cell length and a 2theta zero from a few
#: reflections at a few |Q|). The same limit holds for the multiple correlation R of a parameter with all the others,
#: the turn included (a 2theta zero from reflections of one length, which a turn about the vertical and a take up)
CORRELATED = 0.98
#: why a sample height is not fitted on the flat panel of ZEBRA
HEIGHT_ON_PANEL = ('on the flat panel of ZEBRA a sample height moves the reflections as the nu zero of the panel does '
                   '(to first order): refine the nu zero')
#: why a nu zero or a panel distance is not fitted on DMC
PANEL_ONLY = 'it is for the flat panel of ZEBRA; the detector of DMC is a cylinder'
#: what a refinement of the panel says of itself
PANEL_NOTE = ("refined on the sample's own reflections: the PSI calibration of the ZEBRA panel is still pending, "
              "so this is provisional")


def cellParameters(cell):
    """The lattice system of a cell and the names of its free parameters (`cellConstraint`, `CELL_PARAMETERS`).

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)

    Returns:

        - system (str), names (tuple)
    """
    system = cellConstraint(cell)[0]
    return system, CELL_PARAMETERS[system]


def reflectionSet(hkl):
    """Words for a set of reflections, to say what it does not determine: '(h k 0) reflections', '(h 0 l)', '(0 k l)',
    '(h h l)', '(h -h l)', 'reflections of one plane (zone axis [u v w])', 'reflections along one line', else 'these
    reflections'.

    Args:

        - hkl (array): the indices, (n, 3); fractional ones (satellites) too
    """
    H = np.asarray(hkl, dtype=float).reshape(-1, 3)
    if not len(H):
        return 'these reflections'
    rank = np.linalg.matrix_rank(H, tol=1e-6)
    if rank == 1:
        return 'reflections along one line'
    zero = lambda v: bool(np.all(np.abs(v) < 1e-6))
    for values, words in ((H[:, 2], '(h k 0)'), (H[:, 1], '(h 0 l)'), (H[:, 0], '(0 k l)'), (H[:, 0] - H[:, 1], '(h h l)'),
                          (H[:, 0] + H[:, 1], '(h -h l)')):
        if zero(values):
            return words + ' reflections'
    if rank == 2:
        _u, _s, vt = np.linalg.svd(H)
        axis = vt[-1] / np.max(np.abs(vt[-1]))
        for scale in range(1, 13):
            whole = np.round(axis * scale)
            if np.allclose(axis * scale, whole, atol=1e-4 * scale) and np.any(whole):
                whole = whole * (1 if whole[np.nonzero(whole)[0][0]] > 0 else -1)
                return 'reflections of one plane (zone axis [%s])' % ' '.join('%d' % v for v in whole)
        return 'reflections of one plane'
    return 'these reflections'


def withError(value, sigma, least=3):
    """A value with its error in the last digits: 5.3412 and 0.0021 give '5.341(2)'; an error that starts with 1 keeps two
    digits ('5.3412(12)'). Without a finite error, the value to `least` decimals.

    Args:

        - value (float), sigma (float)

    Kwargs:

        - least (int): decimals without an error (default 3)
    """
    value = float(value)
    if sigma is None or not np.isfinite(sigma) or sigma <= 0:
        return '%.*f' % (least, value)
    digits = -int(np.floor(np.log10(sigma)))
    if sigma * 10.0 ** digits < 2.0:
        digits += 1
    digits = max(digits, 0)
    error = int(round(sigma * 10.0 ** digits))
    if error >= 20 and digits > 0 and error % 10 == 0:   # 0.0199 rounds to 20: one digit less
        digits, error = digits - 1, error // 10
    return '%.*f(%d)' % (digits, value, error)


def _plain(value):
    """A number as typed: 6.1, 90, 120."""
    return ('%.6f' % float(value)).rstrip('0').rstrip('.')


def _numericJacobian(residual, p0):
    """Central differences of a residual function at p0, (len(residual), len(p0))."""
    p0 = np.asarray(p0, dtype=float)
    r0 = np.asarray(residual(p0), dtype=float)
    J = np.zeros((len(r0), len(p0)))
    for i in range(len(p0)):
        step = 1e-6 * max(abs(p0[i]), 1.0)
        up, down = p0.copy(), p0.copy()
        up[i] += step
        down[i] -= step
        J[:, i] = (np.asarray(residual(up), dtype=float) - np.asarray(residual(down), dtype=float)) / (2.0 * step)
    return J


def tiedParameters(J, names, holdable, order=HOLD_ORDER, tolerance=1e-7):
    """The parameters to hold so that every one left moves the reflections in a way no other does.

    A null direction of J (columns scaled to unit length) is a change of parameters that moves no reflection. Of the
    holdable parameters with weight in one, the first in `order` is held, until there is none left.

    Args:

        - J (array): Jacobian of the residuals, one column per name
        - names (list): of the columns; those not in holdable (the turn 'wx', 'wy', 'wz') are never held
        - holdable (set): names that may be held

    Kwargs:

        - order (tuple): which of tied parameters is held first (default HOLD_ORDER)
        - tolerance (float): a singular value below this times the largest is zero (default 1e-7)

    Returns:

        - dict: {held name: [names of the parameters it is tied to; 'turn' for the orientation; empty when it moves no
          reflection at all]}, in the order they were held
    """
    J = np.asarray(J, dtype=float)
    held = {}
    while True:
        keep = [i for i, name in enumerate(names) if name not in held]
        if not keep:
            return held
        A = J[:, keep]
        norm = np.linalg.norm(A, axis=0)
        big = float(norm.max()) if norm.size else 0.0
        if big == 0.0:
            scaled = A
        else:
            scaled = A / np.where(norm > tolerance * big, norm, big)
        _u, s, vt = np.linalg.svd(scaled, full_matrices=True)
        rank = int(np.sum(s > tolerance * max(float(s.max()) if s.size else 0.0, 1e-300)))
        null = vt[rank:]
        if not len(null):
            return held
        weight = np.sqrt((null ** 2).sum(axis=0))
        involved = [names[keep[j]] for j in range(len(keep)) if weight[j] > 1e-3]
        choices = [name for name in order if name in involved and name in holdable]
        if not choices:
            return held
        pick = choices[0]
        # what it is tied to: the null directions it has weight in, projected on it
        along = null.T @ null[:, keep.index(names.index(pick))]
        partners = []
        for j, value in enumerate(along):
            other = names[keep[j]]
            if other != pick and abs(value) > 1e-3 * max(abs(float(along[keep.index(names.index(pick))])), 1e-300):
                word = 'turn' if other in ('wx', 'wy', 'wz') else other
                if word not in partners:
                    partners.append(word)
        held[pick] = partners


def tiedReason(partners, reflections):
    """Why a tied parameter is held, in words: 'not determined by (h k 0) reflections', 'not told apart from a by ...',
    'not told apart from a turn of the crystal by ...'.

    Args:

        - partners (list): as `tiedParameters` gives them
        - reflections (str): as `reflectionSet` gives them
    """
    others = [p for p in partners if p != 'turn']
    if others:
        return 'not told apart from %s by %s' % (others[0] if len(others) == 1 else
                                                  '%s and %s' % (', '.join(others[:-1]), others[-1]), reflections)
    if partners:
        return 'not told apart from a turn of the crystal by %s' % reflections
    return 'not determined by %s' % reflections


CENTRING = {
    'P': lambda h, k, l: True,
    'I': lambda h, k, l: (h + k + l) % 2 == 0,
    'F': lambda h, k, l: (h + k) % 2 == 0 and (k + l) % 2 == 0,
    'A': lambda h, k, l: (k + l) % 2 == 0,
    'B': lambda h, k, l: (h + l) % 2 == 0,
    'C': lambda h, k, l: (h + k) % 2 == 0,
    'R': lambda h, k, l: (-h + k + l) % 3 == 0,   # obverse, hexagonal axes
}


def allowedReflections(ub, maxQ, centring='P', most=2000):
    """Every reflection the lattice allows out to maxQ, nearest first.

    Only the lattice centring is applied: glide and screw absences are not, so
    a predicted reflection may be extinct.

    Args:

        - ub (array): UB matrix, Q = UB hkl in 1/AA
        - maxQ (float): largest |Q|, 1/AA

    Kwargs:

        - centring (str): lattice centring, a key of CENTRING: 'P', 'I', 'F', 'A', 'B', 'C' or 'R' (default 'P')
        - most (int): at most this many, the nearest, are returned (default 2000)

    Returns:

        - list of (hkl, q), nearest first
    """
    ub = np.asarray(ub, dtype=float)
    allowed = CENTRING[centring]
    # the index range follows from the cell: |h| <= maxQ |a| / 2 pi and so on
    direct = 2.0 * np.pi * np.linalg.inv(ub).T      # columns: a, b, c in the sample frame
    reach = [int(np.floor(maxQ * np.linalg.norm(direct[:, i]) / (2.0 * np.pi))) + 1 for i in range(3)]
    found = []
    for h in range(-reach[0], reach[0] + 1):
        for k in range(-reach[1], reach[1] + 1):
            for l in range(-reach[2], reach[2] + 1):
                if (h, k, l) == (0, 0, 0) or not allowed(h, k, l):
                    continue
                q = ub @ np.array([h, k, l], dtype=float)
                length = float(np.linalg.norm(q))
                if length <= maxQ:
                    found.append((length, (h, k, l), q))
    found.sort(key=lambda row: row[0])
    return [(hkl, q) for _length, hkl, q in found[:most]]


# ---------------------------------------------------------------------------
# Powder rings
# ---------------------------------------------------------------------------

def powderRings(materials=None, maxQ=6.0):
    """Every fcc powder line of the given metals out to maxQ.

    A ring is a sphere of constant |Q| in every frame, so masking against this
    list costs nothing and holds at every A3.

    Kwargs:

        - materials (list): names of the metals (keys of RING_MATERIALS or RING_ALIASES), or cubic lattice parameters in AA; None takes all of RING_MATERIALS (default None)
        - maxQ (float): largest |Q|, 1/AA (default 6.0)

    Returns:

        - list of (name, hkl, |Q|), in the order of |Q|
    """
    wanted = list(materials) if materials is not None else list(RING_MATERIALS)
    found = []
    for name in wanted:
        if isinstance(name, str):
            key = RING_ALIASES.get(name.lower(), name.lower())
            if key not in RING_MATERIALS:
                # not a silent 'no mask': the rings would be found as peaks
                raise ValueError('no powder lines known for %r; known: %s, or give a cubic lattice '
                                 'parameter in AA' % (name, ', '.join(sorted(RING_MATERIALS))))
            a, name = RING_MATERIALS[key], key
        else:
            a = float(name)
        reach = int(np.ceil(maxQ * a / (2.0 * np.pi))) + 1
        seen = set()
        for h in range(reach + 1):
            for k in range(h + 1):
                for l in range(k + 1):
                    if (h, k, l) == (0, 0, 0) or not CENTRING['F'](h, k, l):
                        continue
                    length = 2.0 * np.pi * np.sqrt(h * h + k * k + l * l) / a
                    key = round(length, 6)
                    if length <= maxQ and key not in seen:
                        seen.add(key)
                        found.append((str(name), (h, k, l), float(length)))
    found.sort(key=lambda row: row[2])
    return found


def ringAt(length, rings, tolerance=0.05):
    """Name and index of the powder line at a |Q|.

    Args:

        - length (float): |Q|, 1/AA
        - rings (list): output of powderRings

    Kwargs:

        - tolerance (float): 1/AA (default 0.05)

    Returns:

        - name and index (str) of the powder line within tolerance of |Q|, or ''
    """
    best, gap = '', float(tolerance)
    for name, hkl, q in rings:
        if abs(q - length) <= gap:
            best, gap = '%s (%d%d%d)' % ((name,) + tuple(hkl)), abs(q - length)
    return best


def ringsInVolume(volume, centres, minQ=0.0, core=2.0, flank=1.4, near=0.12, far=0.45, degrees=2.0):
    """Powder rings found in the data themselves, of any material and without a cell: the bands of |Q| whose level
    stands out of the shells around them.

    A ring is a sphere of constant |Q| in every frame, so it raises a whole shell of |Q|; a reflection raises the few
    voxels it is in. The level of a shell (one voxel thick) is therefore the lower quartile, over bins of `degrees` of
    azimuth about z, of the mean of the measured voxels in each bin: the reflections in a shell, even many of one form,
    do not move it unless they fill three quarters of its azimuth, and averaging within a bin gives sparse counts a
    level that is not 0. A shell is in a ring when its
    level is `core` times the level around it (the larger of the median levels of the shells from `near` to `far` 1/AA
    below and above it), and so are the shells next to it while theirs is `flank` times. There have to be shells
    below: at the lowest |Q| the halo of the direct beam falls off, and the shells above it are lower without any
    ring. A ring at the end of the data (at the high-angle edge of a flat panel) is compared with the shells below it
    alone. Seen on ZEBRA: rings at 2.5-2.7 and 2.86-3.04 1/AA, 2 to 12 times the level below them; the halo of DMC's
    tutorial scans rises 1.8 times towards the lowest |Q|.

    Args:

        - volume (array): (nx, ny, nz) intensities, NaN where nothing was measured
        - centres (list): three 1D arrays of bin centres, 1/AA, sample frame

    Kwargs:

        - minQ (float): voxels with |Q| below this are left out (default 0.0)
        - core, flank (float): see above (default 2.0, 1.4)
        - near, far (float): 1/AA, see above (default 0.12, 0.45)
        - degrees (float): width of the bins of azimuth (default 2.0)

    Returns:

        - list of (low, high): the |Q| bands of the rings, 1/AA, lowest first
    """
    field = np.asarray(volume, dtype=float)
    measured = np.isfinite(field)
    x, y, z = [np.asarray(c, dtype=float) for c in centres]
    step = max(float(np.mean(np.abs(np.diff(c)))) if len(c) > 1 else 0.0 for c in (x, y, z))
    if not measured.any() or step <= 0:
        return []
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij', sparse=True)
    length = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    use = measured & (length >= minQ)
    turn = np.broadcast_to(np.arctan2(Y, X), field.shape)[use]
    shell = np.floor(length[use] / step).astype(int)
    width = int(np.ceil(360.0 / degrees)) + 1
    key = shell * width + np.floor((np.degrees(turn) + 180.0) / degrees).astype(int)
    size = (shell.max() + 1) * width
    sums = np.bincount(key, weights=field[use], minlength=size).reshape(-1, width)
    counts = np.bincount(key, minlength=size).reshape(-1, width)
    q, level = [], []
    for s in np.unique(shell):
        good = counts[s] >= 5
        if good.sum() >= 3:
            q.append((s + 0.5) * step)
            level.append(float(np.percentile(sums[s][good] / counts[s][good], 25)))
    q, level = np.array(q), np.array(level)
    floor = 0.05 * float(np.median(level[level > 0])) if (level > 0).any() else 0.0
    ratio = np.zeros(len(q))
    for i, at in enumerate(q):
        below = level[(q >= at - far) & (q <= at - near)]
        above = level[(q >= at + near) & (q <= at + far)]
        if len(below) < 3:
            continue
        around = max(float(np.median(below)), float(np.median(above)) if len(above) >= 3 else 0.0, floor)
        ratio[i] = level[i] / around if around > 0 else 0.0
    inside = ratio >= core
    for i in np.flatnonzero(ratio >= core):
        for direction in (-1, 1):
            j = i + direction
            while 0 <= j < len(q) and ratio[j] >= flank and not inside[j]:
                inside[j] = True
                j += direction
    bands, i = [], 0
    while i < len(q):
        if inside[i]:
            j = i
            while j + 1 < len(q) and inside[j + 1]:
                j += 1
            bands.append((float(q[i] - step / 2), float(q[j] + step / 2)))
            i = j + 1
        else:
            i += 1
    return bands


# ---------------------------------------------------------------------------
# Peak search
# ---------------------------------------------------------------------------

def searchVolume(volume, centres, threshold=None, rings=None, ringTolerance=0.05,
                 minVoxels=2, most=200, sigmas=5.0, minQ=0.0, maxExtent=0.5, minDip=0.7, findRings=True):
    """Find peaks in a binned 3D intensity volume without any orientation.

    Voxels above threshold that touch (faces, edges or corners) form one
    cluster; a peak is its intensity-weighted centre of gravity.

    Args:

        - volume (array): (nx, ny, nz) intensities, NaN where nothing was measured
        - centres (list): three 1D arrays of bin centres, 1/AA, sample frame

    Kwargs:

        - threshold (float): voxels above it are candidates. None: median +
          `sigmas` sigma of the measured voxels, sigma from the median absolute
          deviation. (default None)
        - rings (list): output of powderRings; voxels within ringTolerance of a
          line are removed BEFORE clustering, because the centre of gravity of
          an arc does not lie on the ring it came from and could not be
          recognised afterwards. (default None)
        - ringTolerance (float): 1/AA (default 0.05)
        - minVoxels (int): clusters smaller than this are dropped as noise (default 2)
        - most (int): at most this many peaks, the strongest, are returned (default 200)
        - sigmas (float): see threshold (default 5.0)
        - minQ (float): voxels with |Q| below this are ignored (the halo of the
          direct beam is the strongest "peak" of most scans) (default 0.0)
        - maxExtent (float): a cluster spanning more than this (1/AA) along any
          axis is not one reflection. The reflections that stand out of it are
          taken (see `_standingOut`) and the rest, an arc of a ring or the
          tails that joined them, is dropped; 0 or None keeps it whole
          (default 0.5)
        - minDip (float): a cluster with two maxima is two reflections if the
          field between them falls below this fraction of the lower one (see
          `_basins`); 0 or None never divides (default 0.7)
        - findRings (bool): the powder rings of the data themselves
          (`ringsInVolume`, any material) are found, and a peak within
          ringTolerance of one is flagged in 'ring', not removed; when the list
          is cut to `most`, those peaks go first (default True)

    Returns:

        - peaks (list): peak dicts, strongest first
        - report (dict): what the search did. An empty result is not an error:
          the report says why.
    """
    from scipy import ndimage
    field = np.array(volume, dtype=float)
    measured = np.isfinite(field)
    field[~np.isfinite(field)] = 0.0
    x, y, z = [np.asarray(c, dtype=float) for c in centres]
    report = {'threshold': None, 'thresholdRule': '', 'above': 0, 'ringVoxels': 0,
              'clusters': 0, 'divided': 0, 'dropped': 0, 'arcs': 0, 'split': 0, 'found': 0, 'rings': [],
              'onRings': 0, 'message': ''}
    if not measured.any():
        report['message'] = 'the volume is empty'
        return [], report

    if threshold is None:
        values = field[measured]
        of = ''
        counted = values[values != 0]
        if 0.05 * values.size <= counted.size < 0.5 * values.size and np.median(np.abs(counted - np.median(counted))) > 0:
            # few counts: most voxels are 0, and so is their median absolute deviation; the others are the background
            # (when they are only a few, they are the peaks themselves, and the threshold stays at 0)
            values, of = counted, ' of the voxels that are not 0'
        median = float(np.median(values))
        sigma = 1.4826 * float(np.median(np.abs(values - median)))
        threshold = median + float(sigmas) * sigma
        report['thresholdRule'] = 'median %.3g + %g x %.3g%s' % (median, sigmas, sigma, of)
    report['threshold'] = float(threshold)
    above = measured & (field > threshold)
    report['above'] = int(above.sum())

    length = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
    if minQ:
        above &= length >= minQ
    if rings:
        onRing = np.zeros(field.shape, dtype=bool)
        for _name, _hkl, q in rings:
            onRing |= np.abs(length - q) <= ringTolerance
        report['ringVoxels'] = int((above & onRing).sum())
        above &= ~onRing

    labels, count = ndimage.label(above, structure=np.ones((3, 3, 3)))
    report['clusters'] = int(count)
    peaks = []

    def keep(q, summed, voxels, edge=False):
        peaks.append({'q': q, 'hkl': None, 'intensity': float(summed),
                      'voxels': int(voxels), 'length': float(np.linalg.norm(q)),
                      'a3': None, 'status': 'new', 'method': 'search',
                      'ring': '', 'residual': None, 'edge': bool(edge)})

    if count:
        index = np.arange(1, count + 1)
        sizes = ndimage.sum(above, labels, index)
        step = [float(np.mean(np.diff(c))) if len(c) > 1 else 0.0 for c in (x, y, z)]
        boxes = ndimage.find_objects(labels)
        ones = np.ones((3, 3, 3))
        for label, (size, box) in enumerate(zip(sizes, boxes), start=1):
            if size < minVoxels:
                report['dropped'] += 1
                continue
            # one voxel of margin, so that what is next to the cluster is seen
            wide = tuple(slice(max(sl.start - 1, 0), min(sl.stop + 1, n)) for sl, n in zip(box, field.shape))
            inside, values = labels[wide] == label, field[wide]
            # What is left of a powder ring after masking is its wings: long
            # arcs. A reflection is compact, so a cluster that spans more than
            # maxExtent along any axis is not one. (Decided on the cluster as
            # it is: the pieces of an arc are compact, and are not reflections.)
            extent = max((sl.stop - sl.start) * abs(s) for sl, s in zip(box, step))
            if maxExtent and extent > maxExtent:
                report['arcs'] += 1
                before = len(peaks)
                for corner, taken, summed in _standingOut(values, inside, step, minVoxels, maxExtent, minDip=minDip):
                    keep([float(c[sl.start] + i * s) for c, sl, i, s in zip((x, y, z), wide, corner, step)],
                         summed, taken)
                report['split'] += len(peaks) - before
                continue
            # A cluster is one reflection only if it has one maximum: two
            # satellites a few voxels apart touch, and their centre of gravity
            # is a place where there is nothing.
            parts, number = _basins(values, inside, minDip)
            report['divided'] += number - 1
            for part in range(1, number + 1):
                member = parts == part
                voxels = int(member.sum())
                if voxels < minVoxels:
                    report['dropped'] += 1
                    continue
                weight = values * member
                centre = ndimage.center_of_mass(weight)
                # Cut by the end of the data: its centre of gravity is then pulled
                # inwards. A tail that reaches the end does not count; the
                # peak does when it is still above half its maximum there.
                last = np.zeros(member.shape, dtype=bool)
                for axis, (sl, n) in enumerate(zip(wide, field.shape)):
                    ends = [slice(None)] * 3
                    if sl.start == 0:
                        ends[axis] = 0
                        last[tuple(ends)] = True
                    if sl.stop == n:
                        ends[axis] = -1
                        last[tuple(ends)] = True
                atEnd = member & (last | ndimage.binary_dilation(~measured[wide], structure=ones))
                edge = bool(atEnd.any() and values[atEnd].max() > 0.5 * values[member].max())
                keep([float(c[sl.start] + i * s) for c, sl, i, s in zip((x, y, z), wide, centre, step)],
                     weight.sum(), voxels, edge)
    if findRings:
        # Pieces of a powder ring of no known metal were most of the peaks of some real scans, flagged at most as the
        # edge of the data where the ring met the end of the panel. Flagged here, kept in the list, cut first.
        report['rings'] = ringsInVolume(np.where(measured, field, np.nan), (x, y, z), minQ=minQ)
        for peak in peaks:
            for low, high in report['rings']:
                if low - ringTolerance <= peak['length'] <= high + ringTolerance:
                    peak['ring'] = 'powder ring in the data, |Q| %.2f-%.2f' % (low, high)
    peaks.sort(key=lambda p: (bool(p['ring']), -p['intensity']))
    peaks = sorted(peaks[:most], key=lambda p: -p['intensity'])
    report['onRings'] = sum(1 for p in peaks if p['ring'])
    report['found'] = len(peaks)
    report['message'] = ('%d voxels above %.3g (%s); %d on powder rings removed; '
                         '%d clusters, %d of them divided at a dip, %d parts below %d voxels dropped, '
                         '%d too extended for a reflection (%d reflections taken out of them); %d peaks'
                         % (report['above'], threshold, report['thresholdRule'] or 'given',
                            report['ringVoxels'], count, report['divided'], report['dropped'], minVoxels,
                            report['arcs'], report['split'], len(peaks)))
    if report['rings']:
        report['message'] += ('; powder rings in the data at |Q| %s (%d peaks on them flagged)'
                              % (', '.join('%.2f-%.2f' % band for band in report['rings']), report['onRings']))
    return peaks, report


def _basins(field, member, minDip=0.7):
    """Divide a cluster where there is a real dip between two maxima.

    Every local maximum of the (lightly smoothed) field starts a basin, and
    the cluster is flooded from them. Two basins that touch are one
    reflection unless the highest point of the border between them is below
    `minDip` times the lower of the two maxima: noise on a plateau makes
    maxima without dips, two reflections make a dip. Returns (labels, number)
    with labels 1..number on the members and 0 elsewhere.
    """
    from scipy import ndimage
    one = member.astype(np.int32)
    if member.sum() < 4 or not minDip:
        return one, 1
    smooth = ndimage.gaussian_filter(np.where(member, field, 0.0), 0.6)
    tops = member & (smooth >= ndimage.maximum_filter(smooth, size=3))
    markers, number = ndimage.label(tops, structure=np.ones((3, 3, 3)))
    if number <= 1:
        return one, 1
    highest = float(smooth[member].max())
    if not highest > 0:
        return one, 1
    # Flood from the top: the voxels in order of falling height, each joining
    # the basin of its highest neighbour that is already in one, or starting
    # a basin if there is none (it is a maximum).
    padded = np.zeros(tuple(n + 2 for n in member.shape), dtype=np.int32)
    level = np.full(padded.shape, -np.inf)
    level[1:-1, 1:-1, 1:-1] = np.where(member, smooth, -np.inf)
    where = np.argwhere(member)
    number = 0
    for i, j, k in where[np.argsort(-smooth[member], kind='stable')]:
        around = padded[i:i + 3, j:j + 3, k:k + 3]
        if around.any():
            best = np.argmax(np.where(around > 0, level[i:i + 3, j:j + 3, k:k + 3], -np.inf))
            padded[i + 1, j + 1, k + 1] = around.flat[best]
        else:
            number += 1
            padded[i + 1, j + 1, k + 1] = number
    basins = padded[1:-1, 1:-1, 1:-1]
    if number <= 1:
        return one, 1
    height = np.asarray(ndimage.maximum(smooth, basins, np.arange(1, number + 1)), dtype=float)
    # the highest point of the border between every two basins that touch
    border = {}
    shape = basins.shape
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue                     # each pair of neighbours once
                first = tuple(slice(max(-d, 0), n - max(d, 0)) for d, n in zip((dx, dy, dz), shape))
                second = tuple(slice(max(d, 0), n - max(-d, 0)) for d, n in zip((dx, dy, dz), shape))
                a, b = basins[first], basins[second]
                differ = (a > 0) & (b > 0) & (a != b)
                if not differ.any():
                    continue
                low = np.minimum(smooth[first][differ], smooth[second][differ])
                code = np.minimum(a[differ], b[differ]).astype(np.int64) * (number + 1) + np.maximum(a[differ], b[differ])
                for value in np.unique(code):
                    border[value] = max(border.get(value, 0.0), float(low[code == value].max()))
    parent = list(range(number + 1))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    top = [0.0] + list(height)
    for code, saddle in sorted(border.items(), key=lambda item: -item[1]):
        i, j = root(int(code // (number + 1))), root(int(code % (number + 1)))
        if i != j and saddle > minDip * min(top[i], top[j]):
            parent[j] = i
            top[i] = max(top[i], top[j])
    roots = sorted(set(root(i) for i in range(1, number + 1)))
    relabel = np.zeros(number + 1, dtype=np.int32)
    for new, old in enumerate(roots, start=1):
        relabel[old] = new
    relabel = relabel[[root(i) for i in range(number + 1)]]
    relabel[0] = 0
    return relabel[basins], len(roots)


def searchVoxel(cell, propagation, largest=0.03, smallest=0.01):
    """The voxel (1/AA) a peak search needs to tell the satellites of a propagation vector apart from each other and from the lattice points.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)
        - propagation (array): one propagation vector (r.l.u.), several, or None

    Kwargs:

        - largest (float): upper limit of the voxel, 1/AA (default 0.03)
        - smallest (float): lower limit of the voxel, 1/AA (default 0.01)

    Returns:

        - voxel (float): a quarter of the shortest distance between two of
          them, between `smallest` and `largest`. `largest` without a
          propagation vector.
    """
    vectors = propagationVectors(propagation)
    if not vectors:
        return float(largest)
    B = bMatrix(cell)
    points = [np.zeros(3)] + [sign * v for v in vectors for sign in (1.0, -1.0)]
    shortest = np.inf
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            for h in range(-1, 2):
                for k in range(-1, 2):
                    for l in range(-1, 2):
                        d = float(np.linalg.norm(B @ (points[i] - points[j] + np.array([h, k, l], dtype=float))))
                        if d > 1e-6:
                            shortest = min(shortest, d)
    return float(np.clip(shortest / 4.0, smallest, largest))


def _standingOut(field, member, step, minVoxels, maxExtent, rounds=6, fraction=0.25, above=4.0, minDip=0.7):
    """The reflections in a cluster that is too extended to be one.

    Strong reflections sit on tails, and on what is left of powder rings,
    which join them into one cluster many reflections wide. Dropped whole,
    the strongest reflections of a scan were the ones lost (on a test set:
    most of the strongest reflections). So the level is raised inside the cluster:
    to a quarter of its maximum, and at least four times its median. What is
    then compact, and a maximum, is a reflection; it is taken away with the
    voxels next to it and the rest is looked at again for weaker ones. An arc
    of a ring has no part four times its own median, and gives nothing. What
    is left around a reflection that was taken is no maximum (the reflection
    is next to it and brighter), so it is not taken for a second one, and a
    weak reflection close to a strong one, which is a maximum, is found.

    `field` and `member` are the box of the cluster and which of its voxels
    belong to it. Yields (centre in voxels of the box, voxels, summed intensity).
    """
    from scipy import ndimage
    left = member.copy()
    for _round in range(rounds):
        if left.sum() < minVoxels:
            break
        values = field[left]
        level = max(fraction * float(values.max()), above * float(np.median(values)))
        core = left & (field > level)
        parts, count = ndimage.label(core, structure=np.ones((3, 3, 3)))
        accepted = np.zeros(core.shape, dtype=bool)
        for index, box in enumerate(ndimage.find_objects(parts), start=1):
            part = parts[box] == index
            if part.sum() < minVoxels:
                continue
            if max((sl.stop - sl.start) * abs(s) for sl, s in zip(box, step)) > maxExtent:
                continue
            weight = field[box] * part
            # A reflection is a maximum. A part with something brighter right
            # next to it is a slope: the halo of the direct beam where minQ
            # cuts it, or the flank of a ring where the mask does.
            whole = parts == index
            around = ndimage.binary_dilation(whole, structure=np.ones((3, 3, 3))) & ~whole
            if around.any() and float(field[around].max()) > float(weight.max()):
                continue
            accepted[box] |= part
            # and it may be two that touch
            pieces, number = _basins(field[box], part, minDip)
            for piece in range(1, number + 1):
                own = pieces == piece
                if own.sum() < minVoxels:
                    continue
                weight = field[box] * own
                yield ([float(c + sl.start) for c, sl in zip(ndimage.center_of_mass(weight), box)],
                       int(own.sum()), float(weight.sum()))
        if not accepted.any():
            break
        left &= ~(ndimage.binary_dilation(accepted, structure=np.ones((3, 3, 3))) | core)


def findPeaks(ds, dqx=0.03, dqy=0.03, dqz=0.03, threshold=None, materials=(),
              ringTolerance=0.05, minVoxels=3, most=200, steps=20, sigmas=8.0, minQ=0.25,
              maxExtent=0.5, minDip=0.7, propagation=None):
    """Bin a DataSet in Q (sample frame, 1/AA) and search it for peaks.

    Each peak also gets the A3 at which it is in the Bragg condition
    (`braggA3`).

    With a propagation vector (or several) the voxel is made small enough to
    tell its satellites apart (`searchVoxel`, with the cell of the data), and
    a peak then has to fill as much of reciprocal space as before, so more
    voxels. report['voxel'] says what was used.

    Args:

        - ds (DataSet): single-crystal data

    Kwargs:

        - dqx (float): bin size along x in 1/AA (default 0.03)
        - dqy (float): bin size along y in 1/AA (default 0.03)
        - dqz (float): bin size along z in 1/AA (default 0.03)
        - threshold (float): as for `searchVolume` (default None)
        - materials (tuple): names the metals whose powder lines are masked,
          e.g. ('aluminium', 'copper'); empty by default, because which of
          them is in the beam is the experimenter's knowledge (default ())
        - ringTolerance (float): as for `searchVolume` (default 0.05)
        - minVoxels (int): as for `searchVolume` (default 3)
        - most (int): as for `searchVolume` (default 200)
        - steps (int): number of simultaneously treated scan steps in the binning (default 20)
        - sigmas (float): as for `searchVolume` (default 8.0)
        - minQ (float): as for `searchVolume` (default 0.25)
        - maxExtent (float): as for `searchVolume` (default 0.5)
        - minDip (float): as for `searchVolume` (default 0.7)
        - propagation (array): one propagation vector (r.l.u.), or several (default None)

    Returns:

        - peaks (list): peak dicts, strongest first
        - report (dict): as from `searchVolume`, with 'voxel'
    """
    voxel = searchVoxel(np.ravel(ds[0].sample.unitCell), propagation, largest=min(dqx, dqy, dqz)) \
        if propagation is not None else None
    if voxel is not None and voxel < min(dqx, dqy, dqz):
        minVoxels = int(np.ceil(minVoxels * (min(dqx, dqy, dqz) / voxel) ** 2))
        dqx = dqy = dqz = voxel
    intensity, bins, _errors = ds.binData3D(dqx, dqy, dqz, rlu=False, steps=steps)
    centres = []
    for axis, edges in enumerate(bins):
        edges = np.asarray(edges)
        line = edges[(slice(None),) + (0,) * (edges.ndim - 1)] if edges.ndim == 1 else \
            np.moveaxis(edges, axis, 0).reshape(edges.shape[axis], -1)[:, 0]
        centres.append(0.5 * (line[:-1] + line[1:]))
    df = ds[0]
    rings = powderRings(materials, maxQ=2.0 * float(df.Ki)) if materials else None
    peaks, report = searchVolume(intensity, centres, threshold=threshold, rings=rings,
                                 ringTolerance=ringTolerance, minVoxels=minVoxels, most=most,
                                 sigmas=sigmas, minQ=minQ, maxExtent=maxExtent, minDip=minDip)
    report['voxel'] = (float(dqx), float(dqy), float(dqz))
    if voxel is not None:
        report['message'] += '; voxels of %.3g 1/AA for the propagation vector' % dqx
    allRings = powderRings(maxQ=2.0 * float(df.Ki))
    middle = 0.5 * (min(float(np.min(d.A3)) for d in ds) + max(float(np.max(d.A3)) for d in ds))
    for peak in peaks:
        # in bisecting mode A3 is not what brings a peak into the Bragg condition
        peak['a3'] = None if any(d.instrGeometry == 'bi' for d in ds) else \
            braggA3(peak['q'], float(df.Ki), side=detectorSide(df))
        if peak['a3'] is not None:
            # in the turn the scans are in, so that it reads as the A3 measured
            peak['a3'] += 360.0 * float(np.round((middle - peak['a3']) / 360.0))
        # a known metal's line by its name, else the ring of the data searchVolume found
        peak['ring'] = ringAt(peak['length'], allRings, ringTolerance) or peak.get('ring', '')
        if peak.get('edge') and not peak['ring']:
            peak['ring'] = 'edge of the data'
    return peaks, report


# ---------------------------------------------------------------------------
# Geometry of one peak: A3, and the exact effect of a sample height / 2theta zero
# ---------------------------------------------------------------------------

def rotationA3(a3):
    """R(A3) of DataFile.calculateQ: Q_sample = R q_lab.

    Args:

        - a3 (float): A3 in degrees

    Returns:

        - R (array): the 3 x 3 rotation matrix
    """
    c, s = np.cos(np.deg2rad(a3)), np.sin(np.deg2rad(a3))
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def detectorSide(df):
    """The side of the direct beam the detector is on.

    Args:

        - df (DataFile): the file

    Returns:

        - +1 if the detector covers positive x in the laboratory frame, else -1.
    """
    return 1.0 if float(np.mean(df.pixelPosition[0])) >= 0 else -1.0


def braggA3(q, k, side=1.0):
    """The A3 at which a sample-frame position q is on the Ewald sphere with the scattered beam on the detector's side.

    q_lab = R^T q has to satisfy |q_lab + k y| = k, i.e. q_lab_y = -|q|^2/2k.
    That has two solutions; they differ in the sign of q_lab_x, and the
    detector is on one side only.

    Args:

        - q (array): position in the sample frame, 1/AA
        - k (float): length of the wave vector, 1/AA

    Kwargs:

        - side (float): the detector's side, as `detectorSide` gives it (default 1.0)

    Returns:

        - a3 (float): degrees, in [-180, 180), or None if it cannot be reached
          at this wavelength
    """
    qx, qy, qz = [float(v) for v in q]
    rho = np.hypot(qx, qy)
    target = -(qx * qx + qy * qy + qz * qz) / (2.0 * k)
    if rho < 1e-12 or abs(target) > rho:
        return None
    phi = np.arctan2(qx, qy)
    for sign in (1.0, -1.0):
        a3 = phi + sign * np.arccos(target / rho)
        labX = np.cos(a3) * qx - np.sin(a3) * qy
        if labX * side >= 0:
            return float((np.rad2deg(a3) + 180.0) % 360.0 - 180.0)
    return None


def correctQ(q, a3, k, dz=0.0, zero=0.0, beamFollowsSample=False,
             radius=DETECTOR_RADIUS, monochromatorDistance=MONOCHROMATOR_DISTANCE, reducedHeight=0.0):
    """Where a peak seen at q (sample frame) really is, for a sample `dz` metres further along +z and a 2theta zero `zero` degrees larger than the data were reduced with.

    Exact, not first order: the pixel the peak was seen in is recovered from q
    and A3, moved, and converted back.

    Args:

        - q (array): where the peak was seen, sample frame, 1/AA
        - a3 (float): A3 at which it was seen, degrees
        - k (float): length of the wave vector, 1/AA

    Kwargs:

        - dz (float): metres along +z. dz moves the sample, so the pixel is
          seen from (0, 0, dz): the scattered direction becomes
          (x, y, z_pixel - dz). On DMC the beam is focused on the centre of the
          goniometer and is NOT tilted by this; with beamFollowsSample=True (a
          flat monochromator) k_i is tilted by atan(dz / monochromatorDistance)
          as well. (default 0.0)
        - zero (float): degrees, in the sense of DataFile.twoThetaOffset. zero
          rotates the pixel about z. (default 0.0)
        - beamFollowsSample (bool): the incident beam follows the sample, see dz (default False)
        - radius (float): radius of the detector, metres (default DETECTOR_RADIUS)
        - monochromatorDistance (float): distance from the monochromator to the sample, metres (default MONOCHROMATOR_DISTANCE)
        - reducedHeight (float): the sample height the reduction already used
          (DataFile.sampleOffsetZ when q was made), as when the sample was
          mounted off centre on purpose. On the cylinder of the detector
          heights add exactly, so for the scattered beam it makes no
          difference whether it is given; it is needed for the incident beam
          when that follows the sample. (default 0.0)

    Returns:

        - q (array): where the peak really is, sample frame, 1/AA
    """
    flatPanel.onlyForCylinder('correctQ')
    R = rotationA3(a3)
    lab = R.T @ np.asarray(q, dtype=float)
    if beamFollowsSample and reducedHeight:
        nu0 = np.arctan2(reducedHeight, monochromatorDistance)
        kf = lab + k * np.array([0.0, np.cos(nu0), np.sin(nu0)])
    else:
        kf = lab + np.array([0.0, k, 0.0])
    direction = kf / np.linalg.norm(kf)
    inPlane = np.hypot(direction[0], direction[1])
    # on the cylinder of the detector, seen from where the reduction put the sample
    pixel = radius * direction / inPlane + np.array([0.0, 0.0, reducedHeight])
    if zero:
        c, s = np.cos(np.deg2rad(zero)), np.sin(np.deg2rad(zero))
        pixel = np.array([c * pixel[0] - s * pixel[1], s * pixel[0] + c * pixel[1], pixel[2]])
    seen = pixel - np.array([0.0, 0.0, reducedHeight + dz])
    kfTrue = k * seen / np.linalg.norm(seen)
    if beamFollowsSample and (reducedHeight + dz):
        nu = np.arctan2(reducedHeight + dz, monochromatorDistance)
        ki = k * np.array([0.0, np.cos(nu), np.sin(nu)])
    else:
        ki = np.array([0.0, k, 0.0])
    return R @ (kfTrue - ki)


def panelGeometries(ds):
    """What the flat-panel model of `refine` needs of each normal-beam ZEBRA file: its panel as the data were reduced
    with (DataFile.panel, the geometry the cuts use), where the sample sits, and the A3 the usable frames cover (half a
    step beyond the ends).

    Args:

        - ds (DataSet): the files

    Returns:

        - list of dicts, one per file: 'panel', 'origin', 'first', 'width', 'name'
    """
    geometries = []
    for df in ds:
        if getattr(df, 'instrGeometry', 'nb') != 'nb':
            raise ValueError('%s: the panel is refined from normal-beam scans only; a bisecting scan turns the crystal '
                             'about other axes than A3' % getattr(df, 'fileName', 'a file'))
        a3 = np.asarray(df.A3, dtype=float).ravel()
        mask = np.asarray(getattr(df, 'frameMask', np.zeros(len(a3), dtype=bool)), dtype=bool).ravel()
        a3 = np.sort(a3[~mask] if (~mask).any() else a3)
        half = 0.5 * float(np.median(np.diff(a3))) if len(a3) > 1 else 0.0
        geometries.append({'panel': df.panel(), 'origin': np.array([0.0, 0.0, float(df.sampleOffsetZ)]),
                           'first': float(a3[0]) - half, 'width': float(a3[-1] - a3[0]) + 2.0 * half,
                           'name': getattr(df, 'fileName', '')})
    return geometries


def panelPlace(q, geometries, k):
    """Where on which panel a peak at q (sample frame) was seen: (number of the geometry, row, column, A3 in degrees),
    not whole; the panel where it is nearest the pixel at the arm's gamma and nu when several saw it; None when none.

    Args:

        - q (array): the peak, sample frame, 1/AA
        - geometries (list): from `panelGeometries`
        - k (float): length of the wave vector, 1/AA
    """
    qx, qy, qz = [float(v) for v in q]
    rho, target = np.hypot(qx, qy), -(qx * qx + qy * qy + qz * qz) / (2.0 * k)
    if rho < 1e-12 or abs(target) > rho:
        return None
    turn = np.arccos(target / rho)
    best = None
    for number, geometry in enumerate(geometries):
        for angle in (np.arctan2(qx, qy) + turn, np.arctan2(qx, qy) - turn):
            degrees = float(np.rad2deg(angle))
            into = (degrees - geometry['first']) % 360.0
            if into > geometry['width'] + 1e-9:
                continue
            lab = np.array([np.cos(angle) * qx - np.sin(angle) * qy, target + k, qz])
            hit = geometry['panel'].pixelOf(lab, geometry['origin'])
            if hit is None:
                continue
            off = float(np.hypot(hit[0] - geometry['panel'].offset[1], hit[1] - geometry['panel'].offset[0]))
            if best is None or off < best[0]:
                best = (off, (number, float(hit[0]), float(hit[1]), geometry['first'] + into))
    return None if best is None else best[1]


def correctPanelQ(place, geometries, k, gammaZero=0.0, nuZero=0.0, distanceChange=0.0):
    """Where a peak seen at `place` (`panelPlace`) really is, sample frame, 1/AA, for a panel `gammaZero` and `nuZero`
    degrees further round than the arm says (added to its gamma and nu, as flatPanel.CALIBRATION gamma0 and nu0) and
    `distanceChange` metres further from the sample. Exact: the pixel is put where the moved panel has it and seen from
    the sample.

    Args:

        - place (tuple): (geometry, row, column, A3) from `panelPlace`
        - geometries (list): from `panelGeometries`
        - k (float): length of the wave vector, 1/AA

    Kwargs:

        - gammaZero, nuZero (float): degrees (default 0.0)
        - distanceChange (float): metres (default 0.0)
    """
    number, row, column, a3 = place
    geometry = geometries[number]
    panel = geometry['panel']
    moved = flatPanel.FlatPanel(panel.gamma + gammaZero, panel.nu + nuZero, panel.distance + distanceChange, panel.size,
                                panel.offset, shape=panel.shape)
    seen = moved.at(row, column) - geometry['origin']
    return rotationA3(a3) @ (k * seen / np.linalg.norm(seen) - np.array([0.0, k, 0.0]))


def _heightFromOffset(c, k, beamFollowsSample=False, radius=DETECTOR_RADIUS,
                     monochromatorDistance=MONOCHROMATOR_DISTANCE):
    """Sample height in metres for a constant vertical shift c (1/AA) of every
    reflection as reduced with no height: c = +k dz / radius, plus
    k dz / monochromatorDistance when the beam follows the sample. (With
    q = k_f - k_i a sample above the centre is seen by pixels that the
    reduction places too high, so the reported Q_z is too large.) First order,
    valid near the scattering plane."""
    factor = 1.0 / radius + (1.0 / monochromatorDistance if beamFollowsSample else 0.0)
    return float(c) / (k * factor)


# ---------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------

def pairsOf(peaks):
    """(hkl, q) for the peaks that are indexed and not rejected.

    Args:

        - peaks (list): peak dicts

    Returns:

        - list of (hkl, q), both arrays
    """
    return [(np.asarray(p['hkl'], dtype=float), np.asarray(p['q'], dtype=float))
            for p in peaks if p.get('hkl') is not None and p.get('status') != 'rejected'
            and p.get('status') != 'not found' and not p.get('satellite')]


def ubFromManyReflections(B, pairs):
    """UB = U B with U the proper rotation minimising sum |U B hkl - q|^2 (orthogonal Procrustes).

    The determinant is forced positive: the unconstrained optimum can be a
    reflection, which is not an orientation a crystal can be in.

    Args:

        - B (array): B matrix of the cell (`bMatrix`)
        - pairs (list): (hkl, q) of the reflections, q in the sample frame, 1/AA

    Returns:

        - UB (array): the 3 x 3 matrix
    """
    B = np.asarray(B, dtype=float)
    if len(pairs) < 2:
        raise ValueError('an orientation needs at least two reflections')
    lattice = np.column_stack([B @ np.asarray(hkl, dtype=float) for hkl, _q in pairs])
    measured = np.column_stack([np.asarray(q, dtype=float) for _hkl, q in pairs])
    if np.linalg.matrix_rank(lattice, tol=1e-6) < 2:
        raise ValueError('those reflections are all along one line, so they fix a '
                         'direction but not an orientation')
    left, _strength, right = np.linalg.svd(measured @ lattice.T)
    turn = left @ right
    if np.linalg.det(turn) < 0:
        turn = left @ np.diag([1.0, 1.0, -1.0]) @ right
    return turn @ B


def residuals(ub, pairs):
    """How far each reflection sits from where the UB puts it, in 1/AA and in degrees, with the worst one named.

    With two reflections there is always a UB through both, so only many
    reflections make this evidence.

    Args:

        - ub (array): UB matrix
        - pairs (list): (hkl, q) of the reflections, q in the sample frame, 1/AA

    Returns:

        - dict: 'each' (per reflection 'hkl', 'gap' in 1/AA, 'angle' in
          degrees and 'dq'), 'rms' (of the gaps), 'worst' (its number in
          pairs) and 'worstGap'
    """
    ub = np.asarray(ub, dtype=float)
    rows = []
    for hkl, q in pairs:
        wanted = ub @ np.asarray(hkl, dtype=float)
        seen = np.asarray(q, dtype=float)
        gap = float(np.linalg.norm(seen - wanted))
        lw, ls = np.linalg.norm(wanted), np.linalg.norm(seen)
        angle = 0.0
        if lw > 1e-9 and ls > 1e-9:
            angle = float(np.degrees(np.arccos(np.clip(np.dot(seen, wanted) / (lw * ls), -1.0, 1.0))))
        rows.append({'hkl': [float(v) for v in hkl], 'gap': gap, 'angle': angle,
                     'dq': [float(v) for v in seen - wanted]})
    gaps = [row['gap'] for row in rows]
    worst = int(np.argmax(gaps))
    return {'each': rows, 'rms': float(np.sqrt(np.mean(np.square(gaps)))),
            'worst': worst, 'worstGap': float(gaps[worst])}


def _skewMatrix(v):
    x, y, z = [float(c) for c in v]
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotationFromVector(w):
    """exp([w]_x), Rodrigues.

    Args:

        - w (array): rotation vector: its direction the axis, its length the angle in radians

    Returns:

        - R (array): the 3 x 3 rotation matrix
    """
    angle = float(np.linalg.norm(w))
    if angle < 1e-14:
        return np.eye(3)
    K = _skewMatrix(np.asarray(w, dtype=float) / angle)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _offsetTiltCorrelation(positions, up=2):
    """How well a small turn of these reflections mimics shifting all of them
    along the vertical axis: 0 not at all, 1 exactly.

    A height offset moves every reflection by the same vector; a small rotation
    w moves reflection i by w x p_i. They can be told apart only as far as the
    constant vector lies outside what the three rotations span over these
    positions. Reflections spread round the horizontal plane separate them; a
    narrow arc of directions does not, whatever its |Q|.
    """
    points = np.asarray(positions, dtype=float).reshape(-1, 3)
    count = len(points)
    if count == 0:
        return 1.0
    turning = np.zeros((3 * count, 3))
    for i, point in enumerate(points):
        turning[3 * i:3 * i + 3, :] = -_skewMatrix(point)
    shift = np.zeros(3 * count)
    shift[int(up)::3] = 1.0
    left, strength, _right = np.linalg.svd(turning, full_matrices=False)
    kept = strength > 1e-9 * max(float(strength[0]), 1e-300)
    projected = left[:, kept].T @ shift
    return float(np.linalg.norm(projected) / np.linalg.norm(shift))


def refine(cell, peaks, k, fitHeight=False, fitCell=False, fitZero=False,
           beamFollowsSample=False, radius=DETECTOR_RADIUS,
           monochromatorDistance=MONOCHROMATOR_DISTANCE, useSatellites=False, reducedHeight=0.0,
           hold=(), fitNuZero=False, fitDistance=False, panels=None, _onlyJudge=False):
    """Orientation from all indexed, accepted peaks, with the sample height, the cell and a 2theta zero as explicit extras.

    The wavelength is fixed.

    The model: for a trial height dz and zero, every measured position is moved
    to where it really is (`correctQ`, exact, needs each peak's 'a3'), and the
    proper rotation U minimising sum |U B hkl - q_true|^2 is sought together
    with them.

    The height is REFUSED, not fitted, when the reflections cannot tell it from
    a tilt (`_offsetTiltCorrelation` >= OFFSET_TILT_CORRELATION_LIMIT) or when
    there are fewer than MIN_FOR_HEIGHT (six) reflections.

    On the flat panel of ZEBRA (flatPanel.CYLINDER False) the extras are the
    panel's: the 2theta zero is a gamma zero, with a nu zero and a change of
    the panel distance (`correctPanelQ`, on the geometry of each file as
    `panelGeometries` gives it). The nu zero moves every reflection up or down
    as a height does on DMC, and is refused the same way; a sample height is
    refused there (HEIGHT_ON_PANEL). The result says that the panel was
    refined on the sample's own reflections (PANEL_NOTE).

    What is refined is what is asked for and what the reflections determine:

    1. Before the fit, a parameter that moves no reflection in a way the others
       do not is held: `tiedParameters` on the Jacobian at the start, the first
       in HOLD_ORDER of parameters tied together. c from (h k 0) reflections;
       beta of a monoclinic cell from (h k 0), where only a sin(beta) shows.
    2. After it, of two parameters (not the turn) correlated above
       CORRELATED (98 %) the first in HOLD_ORDER is held and the fit
       repeated; then, of the parameters whose multiple correlation R with
       all the other free ones, the turn included, is above CORRELATED
       (R^2 = 1 - 1/(C_ii F_ii), F = J^T J, C its inverse, plain errors),
       the first in HOLD_ORDER is held and the fit repeated; then a cell
       parameter whose error is above LOOSE (2 %) of its value is held and
       the fit repeated.

    Every parameter held is named with the reason in 'held'; `refinedLines`
    puts the cell in words.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)
        - peaks (list): peak dicts; the indexed, accepted ones are used
        - k (float): length of the wave vector, 1/AA

    Kwargs:

        - fitHeight (bool): fit the sample height (default False)
        - fitCell (bool): The cell is held unless fitCell, and then refined
          only within the lattice system the starting cell has
          (`cellConstraint`), and only in the parameters the reflections
          determine (see above). (default False)
        - fitZero (bool): fit a 2theta zero (default False)
        - beamFollowsSample (bool): as for `correctQ` (default False)
        - radius (float): as for `correctQ` (default DETECTOR_RADIUS)
        - monochromatorDistance (float): as for `correctQ` (default MONOCHROMATOR_DISTANCE)
        - useSatellites (bool): Satellites (peaks indexed as G + k or G - k by
          `indexPeaks`) are left out unless useSatellites. With few lattice
          reflections in reach they are worth having: a satellite is at
          UB (G +- k) just as a lattice point is at UB G. But that is only as
          true as k is, so use them when the propagation vector is known
          (commensurate), not when it is itself what is being looked for.
          (default False)
        - reducedHeight (float): the sample height the peaks were found with
          (DataFile.sampleOffsetZ); the fitted height is the correction to it
          (default 0.0)
        - hold (tuple): names of cell parameters held by choice, of those
          `cellParameters` gives: 'a' is a = b of a hexagonal cell (default ())
        - fitNuZero (bool): fit a nu zero of the flat panel (default False)
        - fitDistance (bool): fit a change of the distance of the flat panel (default False)
        - panels (list): the files' panels (`panelGeometries`), needed for the
          extras of the flat panel (default None)
        - _onlyJudge (bool): return what step 1 holds, {name: reason}, without the fit (`undetermined`) (default False)

    Returns:

        - dict:

          ub, cell          the result
          ubRotationOnly    orientation with nothing else fitted
          height, heightSigma    metres along +z, or None when not fitted / refused
          zero, zeroSigma        degrees, or None when not fitted / held (on ZEBRA the gamma zero)
          nuZero, nuZeroSigma    degrees, or None (ZEBRA)
          distance, distanceSigma    change of the panel distance, metres, or None (ZEBRA)
          panel             True when the extras were those of the flat panel
          cellSigma              per refined cell parameter, or None
          cellRefined       per refined cell parameter {'name', 'old', 'new', 'sigma'}, or None
          cellHeld          per held cell parameter {'name', 'value', 'reason'}, or None
          held              {name: why it was held}: cell parameters, 'height', 'zero'
          reflections       the set in words (`reflectionSet`)
          refused           why the height was not fitted, or ''
          zeroRefused, nuZeroRefused, distanceRefused   why they were not fitted, or ''
          left              reflections left out: seen on no panel within the scans (ZEBRA); with
                            fewer than two on it the panel's extras are held instead
          correlation       offset/tilt correlation of these reflections
          tiltAbsorbed      degrees by which the rotation-only fit had turned the
                            crystal to take up what the extras now explain
          fit, fitRotationOnly   as `residuals`
          warnings          parameter pairs correlated above 0.95
          count, dof, scatter    scatter = rms residual per coordinate, 1/AA
          k, radius, monochromatorDistance, reducedHeight, beamFollowsSample
                            the geometry the positions were moved with (`correctedPeaks`)
    """
    onPanel = not flatPanel.CYLINDER
    if not onPanel and (fitNuZero or fitDistance):
        raise ValueError('a nu zero or a panel distance is refused: ' + PANEL_ONLY)
    if onPanel and (fitZero or fitNuZero or fitDistance) and panels is None:
        raise ValueError('the zeros and the distance of the flat panel need its geometry: panels=UB.panelGeometries(ds)')
    from scipy.optimize import least_squares
    used = [p for p in peaks if p.get('hkl') is not None
            and p.get('status') not in ('rejected', 'not found')
            and (useSatellites or not p.get('satellite'))]
    if len(used) < 2:
        raise ValueError('an orientation needs at least two indexed reflections')
    hkl = np.array([p['hkl'] for p in used], dtype=float)
    seen = np.array([p['q'] for p in used], dtype=float)
    count = len(used)
    cell = [float(c) for c in cell]
    system, cellStart, expand = cellConstraint(cell)
    cellNames = CELL_PARAMETERS[system]
    unknown = sorted(set(hold) - set(CELL_PARAMETERS['triclinic']))
    if unknown:
        raise ValueError('hold names cell parameters (%s), not %s' % (', '.join(CELL_PARAMETERS['triclinic']),
                                                                     ', '.join(unknown)))

    B0 = bMatrix(cell)
    start = ubFromManyReflections(B0, list(zip(hkl, seen)))
    U0 = start @ np.linalg.inv(B0)
    reflections = reflectionSet(hkl)
    answer = {'ubRotationOnly': start, 'fitRotationOnly': residuals(start, list(zip(hkl, seen))),
              'height': None, 'heightSigma': None, 'zero': None, 'zeroSigma': None,
              'nuZero': None, 'nuZeroSigma': None, 'distance': None, 'distanceSigma': None,
              'panel': bool(onPanel and (fitZero or fitNuZero or fitDistance)),
              'cellSigma': None, 'cellRefined': None, 'cellHeld': None, 'held': {}, 'reflections': reflections,
              'refused': '', 'zeroRefused': '', 'nuZeroRefused': '', 'distanceRefused': '', 'left': 0,
              'warnings': [], 'count': count, 'latticeSystem': system}

    correlation = _offsetTiltCorrelation((start @ hkl.T).T)
    answer['correlation'] = correlation
    if fitHeight and onPanel:
        answer['refused'] = HEIGHT_ON_PANEL
        fitHeight = False
    if fitHeight:
        if count < MIN_FOR_HEIGHT:
            answer['refused'] = ('a height needs at least %d reflections: with fewer its error '
                                 'comes out too small to be believed' % MIN_FOR_HEIGHT)
        elif correlation >= OFFSET_TILT_CORRELATION_LIMIT:
            answer['refused'] = ('with these %d reflections a height offset and a tilt are '
                                 '%.0f%% correlated (the limit is %.0f%%), so a fit would return '
                                 'whichever of the two the noise preferred'
                                 % (count, 100 * correlation, 100 * OFFSET_TILT_CORRELATION_LIMIT))
        elif any(p.get('a3') is None for p in used):
            answer['refused'] = 'a height needs the A3 of every reflection'
        if answer['refused']:
            fitHeight = False
    if fitZero and not onPanel and any(p.get('a3') is None for p in used):
        raise ValueError('a 2theta zero needs the A3 of every reflection')
    if fitNuZero:
        # a nu zero lifts every reflection alike, as a height does on DMC
        if count < MIN_FOR_HEIGHT:
            answer['nuZeroRefused'] = ('a nu zero needs at least %d reflections: with fewer its error comes out too '
                                       'small to be believed' % MIN_FOR_HEIGHT)
        elif correlation >= OFFSET_TILT_CORRELATION_LIMIT:
            answer['nuZeroRefused'] = ('with these %d reflections a nu zero and a tilt are %.0f%% correlated (the limit '
                                       'is %.0f%%), so a fit would return whichever of the two the noise preferred'
                                       % (count, 100 * correlation, 100 * OFFSET_TILT_CORRELATION_LIMIT))
        if answer['nuZeroRefused']:
            fitNuZero = False
    places = None
    if answer['panel']:
        places = [panelPlace(q, panels, k) for q in seen]
        keep = [i for i, place in enumerate(places) if place is not None]
        if len(keep) < 2:
            # the panel cannot be refined from them: its extras are held and named, the rest from all the reflections
            why = ('only %d of the %d reflections were seen on the panel within the A3 of the scans, and it takes two'
                   % (len(keep), len(places)))
            for name, key, asked in (('zero', 'zeroRefused', fitZero), ('nuZero', 'nuZeroRefused', fitNuZero),
                                     ('distance', 'distanceRefused', fitDistance)):
                if asked:
                    answer[key] = why
            fitZero = fitNuZero = fitDistance = False
            answer['panel'], places = False, None
        elif len(keep) < len(places):
            answer['left'] = len(places) - len(keep)
            answer['warnings'].append('%d reflection(s) were seen on no panel within the scans and were left out'
                                      % answer['left'])
            used, hkl, seen = [used[i] for i in keep], hkl[keep], seen[keep]
            places = [places[i] for i in keep]
            count = len(used)
            answer['count'] = count

    held = {name: CHOSEN for name in cellNames if fitCell and name in hold}
    held.update((name, answer[key]) for name, key in (('zero', 'zeroRefused'), ('nuZero', 'nuZeroRefused'),
                                                       ('distance', 'distanceRefused')) if answer[key])

    def model(fitH, fitZ, fitN, fitD, free):
        names = ['wx', 'wy', 'wz'] + (['height'] if fitH else []) + (['zero'] if fitZ else []) + \
            (['nuZero'] if fitN else []) + (['distance'] if fitD else []) + [cellNames[i] for i in free]
        # heights and distances in mm inside the fit so that all parameters are of order one
        p0 = [0.0, 0.0, 0.0] + [0.0] * (int(fitH) + int(fitZ) + int(fitN) + int(fitD)) + [cellStart[i] for i in free]

        def unpack(p):
            i = 3
            dz = zero = nu = dd = 0.0
            if fitH:
                dz = p[i] * 1e-3
                i += 1
            if fitZ:
                zero = p[i]
                i += 1
            if fitN:
                nu = p[i]
                i += 1
            if fitD:
                dd = p[i] * 1e-3
                i += 1
            if free:
                full = list(cellStart)
                for j, index in enumerate(free):
                    full[index] = p[i + j]
                trialCell = expand(full)
            else:
                trialCell = cell
            return rotationFromVector(p[:3]) @ U0, (dz, zero, nu, dd), trialCell

        def trueQ(extras):
            dz, zero, nu, dd = extras
            if places is not None and (fitZ or fitN or fitD):
                return np.array([correctPanelQ(place, panels, k, gammaZero=zero, nuZero=nu, distanceChange=dd)
                                 for place in places])
            if not (fitH or fitZ):
                return seen
            return np.array([correctQ(p['q'], p['a3'], k, dz=dz, zero=zero,
                                      beamFollowsSample=beamFollowsSample, radius=radius,
                                      monochromatorDistance=monochromatorDistance,
                                      reducedHeight=reducedHeight) for p in used])

        def residual(p):
            U, extras, trialCell = unpack(p)
            return (trueQ(extras) - (U @ bMatrix(trialCell) @ hkl.T).T).reshape(-1)

        return names, p0, unpack, trueQ, residual

    # 1. what moves no reflection in its own way is held before the fit
    free = [i for i, name in enumerate(cellNames) if fitCell and name not in held]
    names, p0, _unpack, _trueQ, residual = model(fitHeight, fitZero, fitNuZero, fitDistance, free)
    holdable = set(cellNames) | {'height', 'zero', 'nuZero', 'distance'}

    def drop(name, reason):
        nonlocal fitHeight, fitZero, fitNuZero, fitDistance
        held[name] = reason
        if name == 'height':
            answer['refused'] = reason
            fitHeight = False
        elif name == 'zero':
            answer['zeroRefused'] = reason
            fitZero = False
        elif name == 'nuZero':
            answer['nuZeroRefused'] = reason
            fitNuZero = False
        elif name == 'distance':
            answer['distanceRefused'] = reason
            fitDistance = False

    tied = tiedParameters(_numericJacobian(residual, p0), names, holdable)
    for name, partners in tied.items():
        drop(name, tiedReason(partners, reflections))
    if _onlyJudge:
        judged = {name: reason for name, reason in held.items() if reason != CHOSEN}
        for name, key in (('height', 'refused'), ('nuZero', 'nuZeroRefused')):
            if answer[key]:
                judged[name] = answer[key]
        return judged

    # 2. the fit, and again without a cell parameter whose error is too large or one of two the fit cannot tell apart
    while True:
        free = [i for i, name in enumerate(cellNames) if fitCell and name not in held]
        names, p0, unpack, trueQ, residual = model(fitHeight, fitZero, fitNuZero, fitDistance, free)
        solution = least_squares(residual, p0, method='lm', x_scale='jac', xtol=1e-14, ftol=1e-14)
        U, extras, finalCell = unpack(solution.x)
        dz, zero, nu, dd = extras
        dof = 3 * count - len(p0)
        sigma = np.full(len(p0), np.nan)
        warnings, norm, multiple, plain = [], None, None, None
        if dof > 0:
            try:
                # The scatter is not the same along the three axes: a cell that is
                # off by a per cent leaves large in-plane residuals that say
                # nothing about Q_z, and one common scatter would blow up the
                # error of the height with them. So each axis is weighted by its
                # own residual variance (sandwich form of the covariance).
                J = solution.jac
                normal = J.T @ J
                bread = np.linalg.inv(normal)
                # the multiple correlation of each parameter with all the others, on plain errors
                multiple = np.sqrt(np.clip(1.0 - 1.0 / (np.diag(bread) * np.diag(normal)), 0.0, 1.0))
                plain = bread / np.sqrt(np.abs(np.outer(np.diag(bread), np.diag(bread))))
                perAxis = solution.fun.reshape(-1, 3)
                variance = (perAxis ** 2).sum(axis=0) / max(count - len(p0) / 3.0, 1.0)
                weight = np.tile(variance, count)
                covariance = bread @ (J.T * weight) @ J @ bread
                # few degrees of freedom: Student's t rather than the normal
                from scipy import stats
                spread = np.sqrt(np.diag(covariance))
                sigma = spread * float(stats.t.ppf(0.841345, dof))
                norm = covariance / np.outer(spread, spread)          # not by sigma: Student's t is no correlation
                for i in range(len(p0)):
                    for j in range(i + 1, len(p0)):
                        if abs(norm[i, j]) > 0.95:
                            warnings.append('%s and %s are %.0f%% correlated' % (names[i], names[j], 100 * abs(norm[i, j])))
            except np.linalg.LinAlgError:
                warnings.append('the fit is singular: some parameter is not determined')
        # two the fit cannot tell apart first: the one held is then the first in HOLD_ORDER, not the one whose error
        # the other blew up
        pairs = [] if norm is None else sorted(
            ((abs(float(norm[i, j])), names[i], names[j]) for i in range(len(p0)) for j in range(i + 1, len(p0))
             if names[i] in holdable and names[j] in holdable and abs(float(norm[i, j])) > CORRELATED), reverse=True)
        if pairs:
            strength, one, other = pairs[0]
            name = min((one, other), key=HOLD_ORDER.index)
            drop(name, 'not told apart from %s by %s (%.1f %% correlated)' % (other if name == one else one, reflections,
                                                                               100 * strength))
            continue
        # no two alike, but one the others together take up (the turn among them)
        tangled = [] if multiple is None else [names[i] for i in range(len(p0))
                                               if names[i] in holdable and multiple[i] > CORRELATED]
        if tangled:
            name = min(tangled, key=HOLD_ORDER.index)
            i = names.index(name)
            partner = max((j for j in range(len(p0)) if j != i), key=lambda j: abs(float(plain[i, j])))
            drop(name, 'not told apart from %s by %s (R = %.1f %%)' % (
                names[partner] if names[partner] in holdable else 'a turn of the crystal', reflections, 100 * multiple[i]))
            continue
        first = 3 + int(fitHeight) + int(fitZero) + int(fitNuZero) + int(fitDistance)
        loose = [(cellNames[index], s) for index, s, value in zip(free, sigma[first:], solution.x[first:])
                 if not np.isfinite(s) or s > LOOSE * abs(value)]
        if not loose:
            break
        for name, s in loose:
            held[name] = LOOSE_REASON if np.isfinite(s) else 'its error could not be found with these reflections'
    answer['warnings'] += warnings
    answer['held'] = {name: held[name] for name in HOLD_ORDER if name in held}
    ub = U @ bMatrix(finalCell)
    corrected = trueQ(extras)
    scatter = float(np.sqrt(solution.fun @ solution.fun / dof)) if dof > 0 else float('nan')

    i = 3
    if fitHeight:
        answer['height'], answer['heightSigma'] = float(dz), float(sigma[i] * 1e-3)
        answer['heightSeen'] = abs(dz) >= OFFSET_DETECTION_SIGMAS * answer['heightSigma']
        i += 1
    if fitZero:
        answer['zero'], answer['zeroSigma'] = float(zero), float(sigma[i])
        i += 1
    if fitNuZero:
        answer['nuZero'], answer['nuZeroSigma'] = float(nu), float(sigma[i])
        i += 1
    if fitDistance:
        answer['distance'], answer['distanceSigma'] = float(dd), float(sigma[i] * 1e-3)
        i += 1
    if fitCell:
        answer['cellSigma'] = [float(s) for s in sigma[i:]]
        answer['cellFree'] = list(free)
        answer['cellRefined'] = [{'name': cellNames[index], 'old': float(cellStart[index]), 'new': float(value),
                                  'sigma': float(s)} for index, value, s in zip(free, solution.x[i:], sigma[i:])]
        answer['cellHeld'] = [{'name': name, 'value': float(cellStart[index]), 'reason': held[name]}
                              for index, name in enumerate(cellNames) if name in held]
    if fitHeight and correlation > 0.9:
        answer['warnings'].append('height and tilt are %.0f%% correlated with these reflections: the error '
                                  'of the height is a lower bound' % (100 * correlation))
    if fitCell:
        # An overall change of |Q| is all a wrong wavelength does, so the two
        # cannot be told apart, however small the error of the cell comes out.
        scale = float((np.linalg.det(bMatrix(finalCell)) / np.linalg.det(B0)) ** (1.0 / 3.0))
        answer['qScale'] = scale
        if abs(scale - 1.0) > 0.003:
            answer['warnings'].append('the refined cell changes |Q| by %+.2f%% overall; a wavelength off by '
                                      '%+.2f%% does the same and these data cannot tell which'
                                      % (100 * (scale - 1.0), 100 * (1.0 / scale - 1.0)))
        # ... and a parameter that moves by itself is not a scale: say which.
        # (c can move alone, for example on satellites off their true place,
        # and naming only the overall scale would hide it.)
        told = set()
        for name, old, new, isLength in zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), cell, finalCell,
                                            (True, True, True, False, False, False)):
            moved = 100.0 * (new / old - 1.0) if isLength else new - old
            if abs(moved) > (1.0 if isLength else 0.5) and (round(old, 6), round(new, 6)) not in told:
                told.add((round(old, 6), round(new, 6)))
                answer['warnings'].append(
                    '%s moved from %.4f to %.4f (%+.1f %s): more than a cell that is known should. Look at '
                    'the reflections that carry it before believing it'
                    % (name, old, new, moved, '%' if isLength else 'deg'))
    if fitZero and abs(zero) > 0.3:
        answer['warnings'].append('a 2theta zero of %+.2f deg is more than a detector is usually off by; '
                                  'a cell or a wavelength that is off fits the same way' % zero)
    answer['panel'] = bool(answer['panel'] and (fitZero or fitNuZero or fitDistance))
    if answer['panel']:
        answer['panelNote'] = PANEL_NOTE
    relative = ub @ np.linalg.inv(bMatrix(finalCell)) @ U0.T
    answer.update({
        'ub': ub, 'cell': [float(c) for c in finalCell], 'dof': dof, 'scatter': scatter,
        'tiltAbsorbed': float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))),
        'fit': residuals(ub, list(zip(hkl, corrected))),
        'satellites': int(sum(1 for p in used if p.get('satellite'))),
        'beamFollowsSample': bool(beamFollowsSample),
        'k': float(k), 'radius': float(radius), 'monochromatorDistance': float(monochromatorDistance),
        'reducedHeight': float(reducedHeight),
    })
    for peak, row in zip(used, answer['fit']['each']):
        peak['residual'] = row['gap']
    return answer


def correctedPeaks(peaks, fit, panels=None):
    """Copies of the peaks moved to where a `refine` result puts them, as `refine` moved the reflections it fitted the
    UB to: on DMC by its height and its zero (`correctQ`), on the flat panel of ZEBRA by its gamma zero, nu zero and
    distance (`correctPanelQ`, from the place on the panels where each peak was seen).

    What is indexed against the refined UB must be moved the same way: satellites indexed on the positions as
    measured are off by what the extras move (on DMC k_i dz / R in Q_z), which biases a propagation vector refined on
    them by that shift times (n+ - n-) / (n+ + n-) of its satellites G + k and G - k. A peak without an A3 on DMC, a
    peak seen on no panel on ZEBRA, and every peak of a result with no extra refined, is copied as it is.

    Args:

        - peaks (list): peak dicts
        - fit (dict): what `refine` returned

    Kwargs:

        - panels (list): (ZEBRA) the panels the result was refined with, `panelGeometries`; needed when it holds a
          refined panel (default None)

    Returns:

        - list of peak dicts, copies
    """
    dz, zero = fit.get('height') or 0.0, fit.get('zero') or 0.0
    nu, change = fit.get('nuZero') or 0.0, fit.get('distance') or 0.0
    onPanel = bool(fit.get('panel'))
    if onPanel and panels is None:
        raise ValueError('the result holds a refined flat panel: its peaks are moved on the panels, '
                         'panels=UB.panelGeometries(ds)')
    moved = []
    for peak in peaks:
        copy = dict(peak)
        if onPanel and (zero or nu or change):
            place = panelPlace(peak['q'], panels, fit['k'])
            if place is not None:
                copy['q'] = [float(v) for v in correctPanelQ(place, panels, fit['k'], gammaZero=zero, nuZero=nu,
                                                             distanceChange=change)]
        elif not onPanel and (dz or zero) and peak.get('a3') is not None:
            copy['q'] = [float(v) for v in correctQ(peak['q'], peak['a3'], fit['k'], dz=dz, zero=zero,
                                                    beamFollowsSample=fit.get('beamFollowsSample', False),
                                                    radius=fit['radius'],
                                                    monochromatorDistance=fit['monochromatorDistance'],
                                                    reducedHeight=fit['reducedHeight'])]
        moved.append(copy)
    return moved


def refinedLines(fit):
    """The cell of a `refine` result in words, one line per parameter: 'refined a = 5.3 -> 5.331(2) AA' (the old value
    as it was given), 'held c = 6.1 AA (not determined by (h k 0) reflections)'. Empty when the cell was not refined.

    Args:

        - fit (dict): from `refine`
    """
    lines = []
    for row in fit.get('cellRefined') or []:
        lines.append('refined %s = %s -> %s %s' % (row['name'], _plain(row['old']), withError(row['new'], row['sigma']),
                                                  'AA' if row['name'] in ('a', 'b', 'c') else 'deg'))
    for row in fit.get('cellHeld') or []:
        lines.append('held %s = %s %s (%s)' % (row['name'], _plain(row['value']),
                                               'AA' if row['name'] in ('a', 'b', 'c') else 'deg', row['reason']))
    return lines


def undetermined(cell, peaks, k, fitHeight=False, fitCell=True, fitZero=False, useSatellites=False, hold=(),
                 fitNuZero=False, fitDistance=False, **geometry):
    """What a `refine` with these choices would hold before its fit and why, {name: reason}, the choices by hand (`hold`)
    left out: what "What to refine" greys.

    Step 1 of `refine` and the refusals of the height and the nu zero, without the fit. With fewer than two indexed
    reflections nothing is judged ({}) but what the detector refuses: a sample height on ZEBRA's flat panel
    (HEIGHT_ON_PANEL), a nu zero and a panel distance on DMC's cylinder (PANEL_ONLY).

    Args:

        - cell (list), peaks (list), k (float): as for `refine`

    Kwargs:

        - fitHeight, fitCell, fitZero, useSatellites, hold, fitNuZero, fitDistance: as for `refine`
        - geometry: beamFollowsSample, radius, monochromatorDistance, reducedHeight, panels, as for `refine`
    """
    used = [p for p in peaks if p.get('hkl') is not None and p.get('status') not in ('rejected', 'not found')
            and (useSatellites or not p.get('satellite'))]
    judged = {}
    if flatPanel.CYLINDER:
        judged.update({name: PANEL_ONLY for name, asked in (('nuZero', fitNuZero), ('distance', fitDistance)) if asked})
        fitNuZero = fitDistance = False
    else:
        if fitHeight:
            judged['height'] = HEIGHT_ON_PANEL
            fitHeight = False
        if (fitZero or fitNuZero or fitDistance) and geometry.get('panels') is None:
            judged.update({name: 'the geometry of the panel is not known: load the files' for name, asked in
                           (('zero', fitZero), ('nuZero', fitNuZero), ('distance', fitDistance)) if asked})
            fitZero = fitNuZero = fitDistance = False
    if len(used) < 2:
        return judged
    if fitZero and flatPanel.CYLINDER and any(p.get('a3') is None for p in used):
        judged['zero'] = 'a 2theta zero needs the A3 of every reflection'
        fitZero = False
    judged.update(refine(cell, used, k, fitHeight=fitHeight, fitCell=fitCell, fitZero=fitZero, fitNuZero=fitNuZero,
                         fitDistance=fitDistance, useSatellites=useSatellites, hold=hold, _onlyJudge=True, **geometry))
    return judged


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def propagationVectors(propagation):
    """A list of propagation vectors (r.l.u.) from None, one vector, or several.

    The arms of a star that are not each other's negative have to be given one
    by one, e.g. (1/3 1/3 d) and (1/3 1/3 -d).

    Args:

        - propagation (array): None, one vector, or several

    Returns:

        - list of vectors (arrays). Zero vectors and repeats, k and -k counted
          as one, are left out.
    """
    if propagation is None:
        return []
    array = np.asarray(propagation, dtype=float)
    if array.size == 0:
        return []
    kept = []
    for vector in array.reshape(-1, 3):
        if np.any(vector) and not any(np.allclose(vector, other) or np.allclose(vector, -other) for other in kept):
            kept.append(vector)
    return kept


def indexPeaks(ub, peaks, tolerance=0.1, centring='P', propagation=None):
    """Give every peak the lattice point nearest to it, if that is within `tolerance` (1/AA) and allowed by the centring.

    A peak that is too far from every lattice point is left unindexed (hkl
    None) -- not guessed. Peaks already rejected are left alone.

    Args:

        - ub (array): UB matrix
        - peaks (list): peak dicts; 'hkl', 'residual', 'satellite' and 'vector' are set on them

    Kwargs:

        - tolerance (float): 1/AA (default 0.1)
        - centring (str): lattice centring, a key of CENTRING (default 'P')
        - propagation (array): With a propagation vector (in r.l.u.) a peak
          that is not on the lattice is also tried as a satellite G + k or
          G - k of an allowed lattice point G. A satellite gets a fractional
          hkl and peak['satellite'] = +1 or -1; it is labelled, but `refine`
          and `friedelPairs` leave it out, because a propagation vector that
          is only approximately known would otherwise pull the orientation.
          Several vectors can be given (see `propagationVectors`);
          peak['vector'] is then the number, from 1, of the one that fitted.
          (default None)

    Returns:

        - the number indexed (int)
    """
    ub = np.asarray(ub, dtype=float)
    inverse = np.linalg.inv(ub)
    allowed = CENTRING[centring]
    vectors = propagationVectors(propagation)
    indexed = 0
    for peak in peaks:
        if peak.get('status') == 'rejected' or (peak.get('state') and not peak.get('clicked')):
            continue          # rows of predict/measure keep the index they were predicted with
        q = np.asarray(peak['q'], dtype=float)
        fractional = inverse @ q
        peak['hkl'] = None
        peak['residual'] = None
        peak['satellite'] = 0
        peak['vector'] = 0
        nearest = np.round(fractional)
        gap = float(np.linalg.norm(ub @ nearest - q))
        h, k, l = [int(v) for v in nearest]
        if gap <= tolerance and (h, k, l) != (0, 0, 0) and allowed(h, k, l):
            peak['hkl'] = [h, k, l]
            peak['residual'] = gap
            indexed += 1
            continue
        best = None
        for number, vector in enumerate(vectors, start=1):
            for sign in (1, -1):
                parent = np.round(fractional - sign * vector)
                h, k, l = [int(v) for v in parent]
                if not allowed(h, k, l):
                    continue
                gap = float(np.linalg.norm(ub @ (parent + sign * vector) - q))
                if gap <= tolerance and (best is None or gap < best[0]):
                    best = (gap, parent + sign * vector, sign, number)
        if best is not None:
            peak['hkl'] = [float(v) for v in best[1]]
            peak['residual'] = best[0]
            peak['satellite'] = best[2]
            peak['vector'] = best[3]
            indexed += 1
    return indexed


def simpleFraction(value, largest=8, within=2e-3):
    """Whether a value is a simple fraction n/d.

    A component of a propagation vector that is a simple fraction is taken to
    be fixed by symmetry or commensurate; one that is not is incommensurate.

    Args:

        - value (float): the number

    Kwargs:

        - largest (int): largest d that is tried (default 8)
        - within (float): how close value has to be to n/d (default 2e-3)

    Returns:

        - (n, d) if value is n/d with d up to `largest`, to `within`; else None.
    """
    for d in range(1, largest + 1):
        n = int(round(value * d))
        if abs(value - n / float(d)) <= within:
            return n, d
    return None


def refinePropagation(ub, peaks, propagation, free=None):
    """Refine propagation vectors on the satellites indexed with them.

    A satellite at q indexed as G + s k (s = +-1) says k = s (UB^-1 q - G).
    The refined k is the mean of that over the satellites of the vector, in
    the components that are free; the others are kept.

    Every vector is refined on its own satellites: the arms (1/3 1/3 d) and
    (1/3 1/3 -d) of a star give two values of d, which should agree.

    Args:

        - ub (array): UB matrix
        - peaks (list): peak dicts. They must have been indexed with the same
          `propagation` (`indexPeaks` sets 'satellite' and 'vector'); index
          them again with the result.
        - propagation (array): one propagation vector (r.l.u.), or several

    Kwargs:

        - free (list): Free by default are the components that are not simple
          fractions (the incommensurate ones: of (1/3 1/3 0.085) only the
          third). `free` overrides it: one list of three booleans per vector.
          (default None)

    Returns:

        - dict: 'vectors', 'sigmas' (error of the mean, nan where a component
          is held or there is one satellite), 'counts', 'free', 'rmsBefore'
          and 'rmsAfter' (1/AA, over the satellites used), 'message'.
    """
    ub = np.asarray(ub, dtype=float)
    inverse = np.linalg.inv(ub)
    vectors = propagationVectors(propagation)
    answer = {'vectors': [], 'sigmas': [], 'counts': [], 'free': [], 'rmsBefore': None, 'rmsAfter': None,
              'message': ''}
    before, after = [], []
    for number, vector in enumerate(vectors, start=1):
        mask = np.array([simpleFraction(float(c)) is None for c in vector]) if free is None \
            else np.asarray(free[number - 1], dtype=bool)
        used = [p for p in peaks if p.get('satellite') and p.get('vector', 1) == number
                and p.get('hkl') is not None and p.get('status') != 'rejected']
        new, sigma = np.array(vector, dtype=float), np.full(3, np.nan)
        if used and mask.any():
            signs = np.array([float(p['satellite']) for p in used])
            parents = np.array([np.round(np.asarray(p['hkl'], dtype=float) - s * vector) for p, s in zip(used, signs)])
            measured = np.array([inverse @ np.asarray(p['q'], dtype=float) for p in used])
            each = signs[:, None] * (measured - parents)
            new = np.where(mask, each.mean(axis=0), vector)
            if len(used) > 1:
                sigma = np.where(mask, each.std(axis=0, ddof=1) / np.sqrt(len(used)), np.nan)
            for s, parent, p in zip(signs, parents, used):
                q = np.asarray(p['q'], dtype=float)
                before.append(np.linalg.norm(ub @ (parent + s * vector) - q))
                after.append(np.linalg.norm(ub @ (parent + s * new) - q))
        answer['vectors'].append([float(v) for v in new])
        answer['sigmas'].append([float(v) for v in sigma])
        answer['counts'].append(len(used))
        answer['free'].append([bool(m) for m in mask])
    if before:
        answer['rmsBefore'] = float(np.sqrt(np.mean(np.square(before))))
        answer['rmsAfter'] = float(np.sqrt(np.mean(np.square(after))))
    if not vectors:
        answer['message'] = 'no propagation vector given'
    elif not any(any(f) for f in answer['free']):
        answer['message'] = ('every component is a simple fraction, so none is free; give the incommensurate '
                             'component a starting value that is not one (e.g. 0.08), or say which are free')
    elif not before:
        answer['message'] = 'no satellite is indexed with these vectors: index the peaks first'
    return answer


def autoIndex(cell, peaks, centring='P', propagation=None, tolerance=0.05, strongest=8, angle=1.5,
              minIntensity=0.5, minCount=4, relative=0.0):
    """A UB for a known cell without a seed.

    Every pair of the `strongest` peaks is given every pair of indices
    (lattice points, and satellites if a propagation vector is given) whose
    lengths fit within `tolerance` (1/AA) and whose angle fits within `angle`
    (degrees); each gives a UB, and the one that puts most peaks within
    `tolerance` of a lattice point or satellite wins.

    The pairs are taken from the peaks the search did not flag first (on a
    powder ring or at the edge of the data, see `findPeaks`), then from the
    flagged ones; every peak counts for the score.

    The winner is one of the symmetry-equivalent settings of the lattice, and
    which one is arbitrary. It is accepted only if it explains the data: at
    least `minCount` peaks and the fraction `minIntensity` of the summed
    intensity of all peaks. With a wrong cell a few peaks always fit by
    chance, and that must not pass for an orientation.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)
        - peaks (list): peak dicts. The peaks are not changed; index them with `indexPeaks`.

    Kwargs:

        - centring (str): lattice centring, a key of CENTRING (default 'P')
        - propagation (array): one propagation vector (r.l.u.), or several (default None)
        - tolerance (float): 1/AA (default 0.05)
        - strongest (int): how many of the strongest peaks the pairs are taken from (default 8)
        - angle (float): degrees (default 1.5)
        - minIntensity (float): fraction of the summed intensity of all peaks the UB has to explain (default 0.5)
        - minCount (int): number of peaks the UB has to explain (default 4)
        - relative (float): the tolerance of a peak is at least this part of its |Q|,
          for positions whose lengths are off by a few per cent (default 0.0)

    Returns:

        - dict: 'ub' (None if nothing fitted), 'ok', 'count', 'peaks',
          'intensityFraction', 'pair' (the two indices the UB was built on),
          'message', 'candidates' (every UB tried, as (count, intensity, ub,
          pair), best first, at most 200).
    """
    usable = [p for p in peaks if p.get('status') != 'rejected']
    answer = {'ub': None, 'ok': False, 'count': 0, 'peaks': len(usable), 'intensityFraction': 0.0,
              'pair': None, 'message': '', 'candidates': []}
    if len(usable) < 2:
        answer['message'] = 'indexing needs at least two peaks'
        return answer
    B = bMatrix(cell)
    measured = np.array([p['q'] for p in usable], dtype=float)
    weight = np.array([max(float(p.get('intensity') or 0.0), 0.0) for p in usable])
    within = np.maximum(float(tolerance), float(relative) * np.linalg.norm(measured, axis=1))
    reach = float(np.linalg.norm(measured, axis=1).max()) + 2.0 * float(within.max())
    vectors = propagationVectors(propagation)
    reach += max([float(np.linalg.norm(B @ v)) for v in vectors] + [0.0])
    hkls = [np.asarray(h, dtype=float) for h, _q in allowedReflections(B, reach, centring, most=10 ** 5)]
    hkls = hkls + [h + sign * v for v in vectors for h in hkls + [np.zeros(3)] for sign in (1.0, -1.0)]
    hkls = np.array([h for h in hkls if np.linalg.norm(B @ h) > 1e-6])
    ideal = hkls @ B.T
    length = np.linalg.norm(ideal, axis=1)
    inverse = np.linalg.inv(B)
    flagged = np.array([bool(p.get('edge') or p.get('ring')) for p in usable])
    order = np.argsort(-weight, kind='stable')
    order = np.concatenate([order[~flagged[order]], order[flagged[order]]])[:strongest]
    best = (0, 0.0, None, None)
    tried = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            q1, q2 = measured[order[i]], measured[order[j]]
            n1, n2 = np.linalg.norm(q1), np.linalg.norm(q2)
            between = np.degrees(np.arccos(np.clip(q1 @ q2 / (n1 * n2), -1.0, 1.0)))
            if between < 10.0 or between > 170.0:
                continue
            for c1 in np.flatnonzero(np.abs(length - n1) < within[order[i]]):
                cosine = np.clip(ideal @ ideal[c1] / (length * length[c1]), -1.0, 1.0)
                fits = (np.abs(length - n2) < within[order[j]]) & (np.abs(np.degrees(np.arccos(cosine)) - between) < angle)
                for c2 in np.flatnonzero(fits):
                    try:
                        trial = ubFromManyReflections(B, [(hkls[c1], q1), (hkls[c2], q2)])
                    except ValueError:
                        continue
                    trial = trial[0] if isinstance(trial, tuple) else trial
                    placed = ideal @ inverse.T @ trial.T
                    near = np.linalg.norm(measured[:, None, :] - placed[None, :, :], axis=2).min(axis=1) < within
                    score = (int(near.sum()), float(weight[near].sum()))
                    tried.append(score + (trial, (hkls[c1], hkls[c2])))
                    if score > best[:2]:
                        best = score + (trial, (hkls[c1], hkls[c2]))
    tried.sort(key=lambda row: (-row[0], -row[1]))
    answer['candidates'] = tried[:200]
    count, explained, ub, pair = best
    if ub is None:
        answer['message'] = ('no pair of the strongest peaks fits two reflections of this cell in length and '
                             'angle: the cell, the centring or the propagation vector is not that of the crystal')
        return answer
    fraction = explained / weight.sum() if weight.sum() > 0 else count / float(len(usable))
    answer.update({'ub': ub, 'count': count, 'intensityFraction': float(fraction),
                   'pair': [[float(v) for v in h] for h in pair]})
    answer['ok'] = bool(count >= minCount and fraction >= minIntensity)
    answer['message'] = ('%d of %d peaks, %.0f %% of their intensity, within %.2g 1/AA of a reflection'
                         % (count, len(usable), 100.0 * fraction, tolerance))
    if not answer['ok']:
        answer['message'] += ('. That is too little to be the orientation (it takes %d peaks and %.0f %% of the '
                              'intensity): a few peaks fit any cell by chance. Is the cell right?'
                              % (minCount, 100.0 * minIntensity))
    return answer


def planeVectors(ub, most=3):
    """Two short reciprocal-lattice directions in the horizontal plane of a UB, for looking at the scattering plane.

    Args:

        - ub (array): UB matrix

    Kwargs:

        - most (int): largest index that is tried (default 3)

    Returns:

        - the shortest hkl within 3 degrees of the plane, and the shortest one
          not parallel to it. Falls back to (1 0 0) and (0 1 0).
    """
    ub = np.asarray(ub, dtype=float)
    found = []
    for h in range(-most, most + 1):
        for k in range(-most, most + 1):
            for l in range(-most, most + 1):
                if (h, k, l) == (0, 0, 0):
                    continue
                q = ub @ np.array([h, k, l], dtype=float)
                if abs(q[2]) <= np.sin(np.deg2rad(3.0)) * np.linalg.norm(q):
                    # among equals: positive indices first, then h before k before l
                    found.append((round(float(np.linalg.norm(q)), 4), -(h + k + l), -h, -k, [float(h), float(k), float(l)]))
    found.sort()
    for row in found:
        first = np.array(found[0][4])
        if np.linalg.norm(np.cross(ub @ first, ub @ np.array(row[4]))) > 1e-6 * np.linalg.norm(ub @ first) ** 2:
            return found[0][4], row[4]
    return [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]


# ---------------------------------------------------------------------------
# Friedel pairs
# ---------------------------------------------------------------------------

def friedelPairs(peaks):
    """Every reflection measured at both h and -h.

    Args:

        - peaks (list): peak dicts

    Returns:

        - list of (hkl, peak, mate)
    """
    byIndex = {}
    for peak in peaks:
        if peak.get('hkl') is None or peak.get('status') in ('rejected', 'not found')                 or peak.get('satellite'):
            continue
        byIndex[tuple(int(round(v)) for v in peak['hkl'])] = peak
    pairs, done = [], set()
    for index in sorted(byIndex):
        mate = tuple(-v for v in index)
        if index in done or mate in done or mate not in byIndex:
            continue
        done.update((index, mate))
        pairs.append((index, byIndex[index], byIndex[mate]))
    return pairs


def friedelOffset(peaks, k=None, beamFollowsSample=False, radius=DETECTOR_RADIUS,
                  monochromatorDistance=MONOCHROMATOR_DISTANCE):
    """The vertical sample offset from Friedel pairs, with no model of the crystal at all.

    A sample off centre shifts the vertical Q of every reflection by the same
    c. For h and -h, Q_z(h) = Q_true + c and Q_z(-h) = -Q_true + c, so
    c = [Q_z(h) + Q_z(-h)] / 2. The crystal cancels, and so does every
    rotation about any axis, since R(-Q) = -R(Q): a wrong UB, a tilt or an A3
    offset drops out. That is what makes it a check on `refine` rather than a
    second fit of the same thing.

    Args:

        - peaks (list): peak dicts

    Kwargs:

        - k (float): length of the wave vector, 1/AA; needed for the height (default None)
        - beamFollowsSample (bool): as for `correctQ` (default False)
        - radius (float): as for `correctQ` (default DETECTOR_RADIUS)
        - monochromatorDistance (float): as for `correctQ` (default MONOCHROMATOR_DISTANCE)

    Returns:

        - {'pairs': [...], 'offset': mean c in 1/AA, 'spread': the standard
          deviation of c over the pairs (ddof = 1; None for one pair),
          'height': metres (when k is given), 'heightSigma': the error of the
          height from the error of the mean, spread / sqrt(n) (None for one
          pair or without k)}; offset None when no pair was measured.
    """
    flatPanel.onlyForCylinder('the sample height from Friedel pairs')
    rows = []
    for index, up, down in friedelPairs(peaks):
        rows.append({'hkl': index, 'up': float(up['q'][2]), 'down': float(down['q'][2]),
                     'offset': 0.5 * (float(up['q'][2]) + float(down['q'][2]))})
    answer = {'pairs': rows, 'offset': None, 'spread': None, 'height': None, 'heightSigma': None}
    if not rows:
        return answer
    values = np.array([row['offset'] for row in rows])
    answer['offset'] = float(values.mean())
    answer['spread'] = float(values.std(ddof=1)) if len(values) > 1 else None
    if k:
        answer['height'] = _heightFromOffset(answer['offset'], k, beamFollowsSample,
                                            radius, monochromatorDistance)
        if answer['spread'] is not None:
            answer['heightSigma'] = abs(_heightFromOffset(answer['spread'] / np.sqrt(len(values)), k,
                                                          beamFollowsSample, radius, monochromatorDistance))
    return answer


# ---------------------------------------------------------------------------
# Handing the result to a DataSet
# ---------------------------------------------------------------------------

def applyToDataSet(ds, result, p1=None, p2=None):
    """Put a refined orientation (and cell, height, zero) on every file of a DataSet, through the same attributes DataSet.alignToRefs sets.

    A fitted height or zero is relative to what the peaks were reduced with,
    so it is ADDED to what the file already carries. The zeros and distance of
    ZEBRA's flat panel (result['panel']) are added to the calibration each
    file's panel was made with (flatPanel.calibrationOf, flatPanel.recalibrate). After that the peak
    positions the fit was made from are stale: find the peaks again before
    refining again, or the same correction is applied twice.

    Args:

        - ds (DataSet): the files
        - result (dict): what `refine` returned

    Kwargs:

        - p1 (array): first projection vector (hkl), set on the DataSet together with p2 (default None)
        - p2 (array): second projection vector (hkl) (default None)
    """
    panel = bool(result.get('panel'))
    if result.get('height') is not None or (result.get('zero') is not None and not panel):
        flatPanel.onlyForCylinder('a sample height or a 2theta zero from a fit')
    from DMCpyZEBRA import _tools
    # everything is worked out and checked first and set last, so that a UB that cannot be applied leaves the files as
    # they were (on DMC the UB stayed on the data when the rotation raised, after the height and zero were set; on ZEBRA
    # the panel of the first files stayed when that of a later one could not be made)
    ub = np.asarray(result['ub'], dtype=float)
    cell = np.asarray(result['cell'], dtype=float).ravel()
    problem = orientationProblem(ub, cell)
    if problem:
        raise ValueError(problem)
    extras = dict((name, None if result.get(name) is None else float(result[name]))
                  for name in ('zero', 'height', 'nuZero', 'distance'))
    if not all(np.isfinite(v) for v in extras.values() if v is not None):
        raise ValueError('the height, the zeros and the distance must be finite numbers, not %s' % extras)
    if p1 is not None and p2 is not None:
        a, b = ub @ np.asarray(p1, dtype=float), ub @ np.asarray(p2, dtype=float)
        if not np.linalg.norm(np.cross(a, b)) > 1e-9 * np.linalg.norm(a) * np.linalg.norm(b):
            raise ValueError('the projection vectors %s and %s are parallel or zero' % (list(p1), list(p2)))
    points = np.asarray([[0.0, 0.0, 0.0], ub @ np.array([1.0, 0.0, 0.0]), ub @ np.array([0.0, 1.0, 0.0])])
    rot, _tr = _tools.calculateRotationMatrixAndOffset2(points)
    calibrations = []
    if panel:
        for df in ds:
            # the flat panel: the gamma and nu zeros and the change of distance join the calibration it was made with
            calibration = flatPanel.calibrationOf(df)
            for key, name, scale in (('gamma0', 'zero', 1.0), ('nu0', 'nuZero', 1.0), ('distanceChange', 'distance', 1e3)):
                if extras[name] is not None:
                    base = calibration.get(key, float(df.panelGeometry['distance'][0]) - float(df.panelGeometry['distance'][1])
                                           if key == 'distanceChange' else 0.0)
                    calibration[key] = float(base) + scale * extras[name]
            calibrations.append(flatPanel.readCalibration(calibration, [df]))      # ValueError where the panel cannot take it
    for number, df in enumerate(ds):
        # both setters rebuild the geometry and, with it, an empty mask
        mask = np.array(df.mask, copy=True)
        if panel:
            flatPanel.recalibrate(df, calibrations[number])
        elif extras['zero'] is not None:
            df.twoThetaOffset = float(df.twoThetaOffset) + extras['zero']
        if extras['height'] is not None:
            df.beamFollowsSample = bool(result.get('beamFollowsSample', False))
            df.sampleOffsetZ = float(df.sampleOffsetZ) + extras['height']
        df.mask = mask
        sample = df.sample
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Updating UB matrix with B', category=UserWarning)     # 'Updating UB matrix with B': it is set just below
            sample.unitCell = cell
        sample.UB = ub
        sample.P1, sample.P2, sample.P3 = np.eye(3)
        sample.ROT = rot
    if p1 is not None and p2 is not None:
        ds.setProjectionVectors(p1, p2, p3=None)


def orientationProblem(ub, cell=None):
    """Why a UB (and a cell) cannot be put on the data, or None.

    A UB is nine finite numbers with a positive determinant: a singular matrix has no cell, and a negative one is a
    mirror image. A cell is three positive lengths and three angles between 0 and 180 degrees that make a cell (the
    Gram determinant 1 - cos^2 alpha - cos^2 beta - cos^2 gamma + 2 cos alpha cos beta cos gamma is positive).
    (ZEBRA) zebraUB.problem judges a UB against its cell as well, where a file or a UB file gives one.
    """
    ub = np.asarray(ub, dtype=float)
    if ub.shape != (3, 3) or not np.all(np.isfinite(ub)):
        return 'a UB is nine finite numbers'
    det = np.linalg.det(ub)
    if not det > 1e-12 * np.abs(ub).max() ** 3:
        return ('the UB has the determinant %.3g; it must be positive: a singular matrix has no cell, and a negative '
                'one is a mirror image' % det)
    if cell is not None:
        cell = np.asarray(cell, dtype=float).ravel()
        if (cell.shape != (6,) or not np.all(np.isfinite(cell)) or not np.all(cell[:3] > 0)
                or not np.all((cell[3:] > 0) & (cell[3:] < 180))):
            return 'a cell is three positive lengths and three angles between 0 and 180 degrees, not %s' % cell.tolist()
        c = np.cos(np.radians(cell[3:]))
        if not 1.0 - np.sum(c ** 2) + 2.0 * np.prod(c) > 0:
            return 'the angles %g, %g, %g of the cell do not make a cell' % tuple(cell[3:])
    return None


# ---------------------------------------------------------------------------
# Predict from the UB, then look where the predicted peaks really are
# ---------------------------------------------------------------------------

def binVolume(ds, propagation=None, step=0.03, steps=20):
    """The volume `findPeaks` searches: the data binned in Q (sample frame, 1/AA), with the voxel `searchVoxel` gives when there is a propagation vector.

    Returns:

        - intensity (array), centres (three 1D arrays of bin centres), voxel (float)
    """
    voxel = float(step)
    if propagation is not None:
        voxel = min(voxel, searchVoxel(np.ravel(ds[0].sample.unitCell), propagation, largest=step))
    intensity, bins, _errors = ds.binData3D(voxel, voxel, voxel, rlu=False, steps=steps)
    centres = []
    for axis, edges in enumerate(bins):
        edges = np.asarray(edges)
        line = edges[(slice(None),) + (0,) * (edges.ndim - 1)] if edges.ndim == 1 else \
            np.moveaxis(edges, axis, 0).reshape(edges.shape[axis], -1)[:, 0]
        centres.append(0.5 * (line[:-1] + line[1:]))
    return intensity, centres, voxel


def measurePositions(intensity, centres, predicted, radius, minSN=6.0, minFraction=0.5, rings=None,
                     ringTolerance=0.05):
    """Where is the peak that is predicted at each position? Only the voxels in a sphere of `radius` (1/AA) round the prediction are used, and a shell from `radius` to 1.5 `radius` gives the background.

    Background and noise: mean of the shell, and the larger of 1.4826 x MAD and the standard deviation of the shell (never less
    than the noise of the whole volume, top 1 % left out), without the voxels near another
    prediction. Where two predictions are closer than `radius`, each takes the
    voxels that are nearer to itself. Signal to noise: the largest 3x3x3 box
    mean above background in the sphere, over sigma/sqrt(27). Centre: the
    centre of mass of the excess over background, in the voxels above
    max(sigma, a quarter of the largest excess) -- the same centre of mass
    PANTHER takes in `peak_centre_3d`, with the noise cut away.

    Found: signal to noise at least `minSN`, at least two voxels carrying the
    centre, the centre within 0.9 `radius` of the prediction, the top of the
    peak more than a voxel inside the sphere and from the plane between two predictions, and at least
    `minFraction` of the sphere measured. Otherwise the reason is 'no data
    here', 'too weak', 'at the edge' or 'on a powder line' (`rings`, a list
    from `powderRings`, when given).

    Returns:

        - list of dicts, one per prediction: found, reason, q (centre, or the prediction), snr,
          distance (1/AA), intensity (sum of the excess), voxels (measured in the sphere)
    """
    from scipy.ndimage import uniform_filter
    field = np.asarray(intensity, dtype=float)
    predicted = np.asarray(predicted, dtype=float).reshape(-1, 3)
    finite = field[np.isfinite(field)]
    globalSigma = 0.0
    if finite.size:
        # the spread of the voxels without the top 1 %: with mostly zero voxels the MAD is 0 and this is the counting noise
        globalSigma = max(1.4826 * float(np.median(np.abs(finite - np.median(finite)))),
                          float(np.std(finite[finite <= np.percentile(finite, 99)])))
    cellVolume = float(np.prod([np.median(np.diff(c)) for c in centres]))
    sphere = 4.0 / 3.0 * np.pi * radius ** 3 / cellVolume
    reach = 1.5 * radius
    answers = []
    for number, p in enumerate(predicted):
        answer = {'found': False, 'reason': '', 'q': [float(v) for v in p], 'snr': None, 'distance': None,
                  'intensity': None, 'voxels': 0}
        answers.append(answer)
        if rings and ringAt(float(np.linalg.norm(p)), rings, ringTolerance):
            answer['reason'] = 'on a powder line'
            continue
        window = [slice(np.searchsorted(c, x - reach), np.searchsorted(c, x + reach, side='right'))
                  for c, x in zip(centres, p)]
        if any(s.stop <= s.start for s in window):
            answer['reason'] = 'no data here'
            continue
        sub = field[tuple(window)]
        X = np.stack(np.meshgrid(*[c[s] for c, s in zip(centres, window)], indexing='ij'), axis=-1)
        own = np.linalg.norm(X - p, axis=-1)
        other = np.full(own.shape, np.inf)
        neighbours = [j for j in np.flatnonzero(np.linalg.norm(predicted - p, axis=1) < 2.5 * radius) if j != number]
        for j in neighbours:
            other = np.minimum(other, np.linalg.norm(X - predicted[j], axis=-1))
        good = np.isfinite(sub)
        mine = (own <= radius) & (own <= other)
        shell = (own > radius) & (own <= reach) & (other > radius) & good
        answer['voxels'] = int((mine & good).sum())
        if answer['voxels'] < max(4.0, minFraction * sphere) or shell.sum() < 10:
            answer['reason'] = 'no data here'
            continue
        background = float(np.mean(sub[shell]))     # not the median: with mostly zero voxels that is 0 and the mean is not
        shellSigma = 1.4826 * float(np.median(np.abs(sub[shell] - np.median(sub[shell]))))
        # sparse data: more than half the voxels are 0, the MAD is 0, and the spread of the shell is the counting noise
        sigma = max(shellSigma, globalSigma, float(np.std(sub[shell])), 1e-12)
        excess = np.where(good & mine, sub - background, 0.0)      # nothing from outside this prediction's own voxels
        smooth = np.where(mine & good, uniform_filter(excess, size=3, mode='constant'), -np.inf)
        peak = float(smooth.max())
        answer['snr'] = peak * np.sqrt(27.0) / sigma
        top = np.linalg.norm(X[np.unravel_index(np.argmax(smooth), smooth.shape)] - p)
        where = X[np.unravel_index(np.argmax(np.where(mine & good, excess, -np.inf)), excess.shape)]
        # distance of the strongest voxel from the plane half way to the nearest other prediction
        plane = min([(np.linalg.norm(where - predicted[j]) ** 2 - np.linalg.norm(where - p) ** 2)
                     / (2.0 * np.linalg.norm(predicted[j] - p))
                     for j in neighbours] + [np.inf])
        answer['intensity'] = float(excess[mine & good].sum())
        cut = max(sigma, 0.25 * float(excess[mine & good].max()))
        weights = np.where(mine & good & (excess > cut), excess, 0.0)
        if (weights > 0).sum() < 2 or answer['snr'] < minSN:
            answer['reason'] = 'too weak'
            continue
        centre = (X * weights[..., None]).sum(axis=(0, 1, 2)) / weights.sum()
        answer['distance'] = float(np.linalg.norm(centre - p))
        # the tail of a strong neighbour rises towards the edge of the sphere or the plane between two predictions
        voxel = cellVolume ** (1.0 / 3.0)
        if answer['distance'] > 0.9 * radius or top > radius - voxel or plane < voxel:
            answer['reason'] = 'at the edge'
            continue
        answer['q'] = [float(v) for v in centre]
        answer['found'] = True
    return answers
