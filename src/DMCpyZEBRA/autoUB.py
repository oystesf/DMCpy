# SPDX-License-Identifier: GPL-3.0-or-later
"""A UB from the cell and the peaks alone, for a crystal that is not aligned or one that is aligned in a plane.

- Not aligned (`findUB` without `plane`): `UB.autoIndex`, pairs of peaks
  against pairs of reflections by length and angle.
- Aligned (`plane` = (p1, p2), the plane of p1 and p2 horizontal, the turn
  about the A3 axis unknown): the normal of the plane is put along the A3 axis
  and only the turn about it is searched, so one reflection is enough.

Then, for both: the best few different solutions are refined (index, best
rotation from the indexed reflections, weighted by how near they lie, index
again) and compared by how near the peaks lie to their reflections. When the
next best explains the peaks nearly as well (MARGIN), the answer is ambiguous
and is not accepted. Of the equivalent settings the result takes the one
with typed p1 and p2 horizontal, or the one nearest a reference UB (that of
the file), or else one with (0 0 1) in the horizontal plane where a setting
has it, the simplest indices, and nearest U = 1 (`chooseSetting`).

Conventions as in UB.py: Q = UB hkl in 1/AA with 2 pi in UB, sample frame, z
the A3 axis. Nothing here starts by itself and nothing is applied to a
DataSet: the caller decides.
"""
import itertools

import numpy as np

from DMCpyZEBRA import UB

#: two orientations closer than this (degrees, over the equivalent settings) are one solution
SAME_SOLUTION = 3.0
#: degrees by which the plane of p1 and p2 may be off the horizontal
TILT = 5.0
#: the tolerance of a peak is at least this part of its |Q|, for the peaks far out (the panel is not calibrated)
RELATIVE = 0.03
#: strong peaks that are not indexed, named in the report
UNINDEXED = 5
#: the best so many different solutions are refined before they are compared
CANDIDATES = 5
#: the winner has to explain the peaks this much better (by `_closeness`) than the next solution, or it is ambiguous
MARGIN = 0.15
#: a cell is a new one (`newCell`) when a length differs by more than this part, or an angle by more than so many degrees
NEW_CELL_LENGTH = 0.05
NEW_CELL_ANGLE = 5.0

_ALL = None


def newCell(old, new, length=NEW_CELL_LENGTH, angle=NEW_CELL_ANGLE):
    """True when `new` (a b c alpha beta gamma) is another cell than `old`, not an adjustment of it: a, b or c differs
    by more than `length` of the old value, or alpha, beta or gamma by more than `angle` degrees. Another lattice type
    changes an angle by more, or a length (a, b and c of a hexagonal cell made orthohexagonal, say). Each number is
    compared alone, so a cell typed box by box is not new on the way unless it is new at the end."""
    old, new = np.ravel(old).astype(float)[:6], np.ravel(new).astype(float)[:6]
    return bool(np.any(np.abs(new[:3] - old[:3]) > length * np.abs(old[:3])) or np.any(np.abs(new[3:] - old[3:]) > angle))


def _signedPermutations():
    global _ALL
    if _ALL is None:
        every = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=9))).reshape(-1, 3, 3)
        _ALL = every[np.abs(np.linalg.det(every) - 1.0) < 1e-6]
    return _ALL


def latticeRotations(cell, centring='P', propagation=None, tol=2e-3):
    """The settings of a lattice that are equivalent to each other.

    Integer matrices M on hkl (det 1) for which B M B^-1 is a rotation, that
    keep the centring and send every propagation vector to plus or minus one of
    them: UB and UB M index the same peaks, with hkl' = M^-1 hkl.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)

    Kwargs:

        - centring (str): a key of UB.CENTRING (default 'P')
        - propagation (array): one propagation vector (r.l.u.), several, or None (default None)
        - tol (float): relative difference of the metric up to which it is the same (default 2e-3)

    Returns:

        - list of 3 x 3 arrays, the identity among them
    """
    B = UB.bMatrix(cell)
    G = B.T @ B
    every = _signedPermutations()
    kept = every[np.all(np.abs(np.einsum('nji,jk,nkl->nil', every, G, every) - G) <= tol * np.abs(G).max(), axis=(1, 2))]
    allowed = UB.CENTRING[centring]
    probe = [h for h in itertools.product(range(-2, 3), repeat=3) if any(h) and allowed(*h)]
    vectors = UB.propagationVectors(propagation)
    result = []
    for M in kept:
        inverse = np.round(np.linalg.inv(M))
        if not all(allowed(*[int(v) for v in inverse @ np.array(h)]) for h in probe):
            continue
        if not all(any(np.allclose(d, np.round(d)) for other in vectors for d in (inverse @ k - other, inverse @ k + other))
                   for k in vectors):
            continue
        result.append(M)
    return result


def _nearestRotation(X):
    left, _s, right = np.linalg.svd(X)
    turn = left @ right
    if np.linalg.det(turn) < 0:
        turn = left @ np.diag([1.0, 1.0, -1.0]) @ right
    return turn


def _angle(turn):
    return float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))))


def misorientation(first, second, rotations):
    """The smallest angle (degrees) between two orientations over the equivalent settings.

    Args:

        - first, second (array): UB matrices (their cells may differ a little)
        - rotations (list): output of `latticeRotations`

    Returns:

        - (angle, M): first is nearest R second M, R a rotation by that angle
    """
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    stack = np.asarray(rotations, dtype=float)
    left, _s, right = np.linalg.svd(first @ np.linalg.inv(second @ stack))
    flip = np.linalg.det(left @ right) < 0
    left[flip, :, 2] *= -1.0
    turns = left @ right
    angles = np.degrees(np.arccos(np.clip((np.trace(turns, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))
    best = int(np.argmin(angles))
    return float(angles[best]), stack[best]


def keepingPlane(rotations, plane):
    """The settings M that map the plane of p1 and p2 (hkl) onto itself, so that UB M has it where UB has it."""
    p1, p2 = [np.asarray(p, dtype=float) for p in plane]
    span = np.column_stack([p1, p2])
    kept = [M for M in rotations
            if all(abs(np.linalg.det(np.column_stack([span, M @ p]))) <= 1e-9 * max(1.0, np.abs(span).max() ** 3)
                   for p in (p1, p2))]
    return kept or [np.eye(3)]


def hklText(h):
    return ' '.join('%g' % v for v in h)


def planeTilt(ub, plane):
    """The angle (degrees) between the plane of UB p1 and UB p2 and the horizontal; 90 when p1 and p2 are parallel."""
    normal = np.cross(ub @ np.asarray(plane[0], dtype=float), ub @ np.asarray(plane[1], dtype=float))
    size = np.linalg.norm(normal)
    return 90.0 if size < 1e-12 else float(np.degrees(np.arccos(min(1.0, abs(normal[2]) / size))))


def scatteringPlane(ub, most=3, tilt=TILT):
    """The horizontal plane of a UB as a plane of the lattice, given by its two simplest reflections.

    The plane is that of the zone axis [u v w] (|u|, |v|, |w| <= most) nearest the vertical, when it is within `tilt`
    degrees of it; its reflections are the hkl with u h + v k + w l = 0.

    Returns:

        - [p1, p2, degrees]: the shortest reflection of the plane, the shortest one not parallel to it (among equally
          short ones positive indices first, then h before k before l), and the angle between the plane and the
          horizontal; None when no zone axis of such low indices is within `tilt` of the vertical. When (0 0 1) is in
          the plane it is p2, upwards in the figures, and p1 the shortest reflection that makes a pair of axes with it
          (every reflection of the plane at whole numbers of p1 and p2)
    """
    ub = np.asarray(ub, dtype=float)
    span = np.arange(-most, most + 1)
    W = np.array(list(itertools.product(span, span, span)))
    W = W[np.any(W != 0, axis=1)]
    W = W[np.gcd.reduce(np.abs(W), axis=1) == 1]
    real = W @ np.linalg.inv(ub)                    # rows along the lattice directions [u v w] in the sample frame
    angles = np.degrees(np.arccos(np.clip(np.abs(real[:, 2]) / np.linalg.norm(real, axis=1), 0.0, 1.0)))
    best = int(np.argmin(angles))
    if angles[best] > tilt:
        return None
    # [u v w] x (1 0 0), x (0 1 0) and x (0 0 1) lie in the plane with indices up to `most`: 2 most reaches past them
    span = np.arange(-2 * most, 2 * most + 1)
    H = np.array(list(itertools.product(span, span, span)))
    H = H[(H @ W[best] == 0) & np.any(H != 0, axis=1)]
    H = H[np.gcd.reduce(np.abs(H), axis=1) == 1]
    length = np.linalg.norm(H @ ub.T, axis=1)
    order = sorted(range(len(H)), key=lambda i: (round(float(length[i]), 6), -int(H[i].sum()), -int(H[i, 0]), -int(H[i, 1])))
    if W[best][2] == 0:
        for i in order:
            pair = np.cross(H[i], [0, 0, 1])
            if np.array_equal(pair, W[best]) or np.array_equal(pair, -W[best]):
                return [[float(v) for v in H[i]], [0.0, 0.0, 1.0], float(angles[best])]
    first = H[order[0]]
    for i in order[1:]:
        if np.any(np.cross(first, H[i]) != 0):
            return [[float(v) for v in first], [float(v) for v in H[i]], float(angles[best])]
    return None


def _simplicity(plane):
    """Positive indices first, then h before k before l: the smaller the better."""
    return tuple(v for p in plane[:2] for v in (-sum(p), -p[0], -p[1]))


def chooseSetting(ub, cell, rotations, reference=None, referenceName='the UB of the file', projection=None, tilt=TILT):
    """The equivalent setting of a UB.

    - With the projection vectors p1 and p2 (`projection`): only the settings that put them in the horizontal plane,
      within `tilt` degrees, if any does; otherwise they are said not to be the plane and play no part.
    - Then, with a reference UB, the one nearest it.
    - Without one, unless p1 and p2 chose already: those with (0 0 1) in the horizontal plane when some have it and
      some not (a cubic cell, say), so that it is p2, upwards in the figures; of them those whose horizontal plane has
      the simplest indices (`scatteringPlane`); and of them the one nearest U = 1 (a* along x, c along z, the A3 axis).
      Nearest U = 1 alone named a plane that holds c by whichever turn about c lay nearest: (0 0 1) and (2 -1 0) where
      (1 1 0) was expected.

    Returns:

        - (UB M, words for the report)
    """
    ub = np.asarray(ub, dtype=float)
    candidates = list(rotations)
    parts, note, matched = [], '', False
    if projection is not None:
        tilts = np.array([planeTilt(ub @ M, projection) for M in candidates])
        named = 'p1 (%s) and p2 (%s)' % (hklText(projection[0]), hklText(projection[1]))
        if tilts.min() <= tilt:
            candidates = [M for M, t in zip(candidates, tilts) if t <= tilts.min() + 0.01]
            parts.append('with %s in the horizontal plane (%.2f deg from it)' % (named, tilts.min()))
            matched = True
        else:
            note = '%s are in the horizontal plane of no equivalent setting (%.1f deg from it at best); ' % (named, tilts.min())
    if reference is None and not matched:
        planes = [scatteringPlane(ub @ M, tilt=tilt) for M in candidates]
        if all(p is not None for p in planes):
            upright = [i for i, p in enumerate(planes) if p[1] == [0.0, 0.0, 1.0]]
            if 0 < len(upright) < len(planes):
                candidates, planes = [candidates[i] for i in upright], [planes[i] for i in upright]
                parts.append('with (0 0 1) in the horizontal plane, as p2')
            simplest = min(_simplicity(p) for p in planes)
            keep = [i for i, p in enumerate(planes) if _simplicity(p) == simplest]
            candidates = [candidates[i] for i in keep]
            parts.append('whose horizontal plane has the simplest indices, (%s) and (%s)'
                         % (hklText(planes[keep[0]][0]), hklText(planes[keep[0]][1])))
    target = UB.bMatrix(cell) if reference is None else np.asarray(reference, dtype=float)
    best = min(candidates, key=lambda M: _angle(_nearestRotation(ub @ M @ np.linalg.inv(target))))
    chosen = ub @ best
    if reference is None:
        parts.append('nearest U = 1 (a* along x, c along the A3 axis); there is no UB to follow')
    else:
        parts.append('nearest %s (%.2f deg from it)' % (referenceName, _angle(_nearestRotation(chosen @ np.linalg.inv(target)))))
    return chosen, note + 'of the equivalent settings, the one ' + ', and of those the one '.join(parts)


def _within(Q, tolerance, relative):
    return np.maximum(float(tolerance), float(relative) * np.linalg.norm(Q, axis=1))


def _allowed(centring, H):
    """UB.CENTRING for every row of H."""
    rows = np.asarray(H).astype(int)
    rule = UB.CENTRING[centring]
    try:
        return np.broadcast_to(np.asarray(rule(*rows.T), dtype=bool), (len(rows),))
    except ValueError:                      # a rule written with 'and' takes one row at a time
        return np.array([bool(rule(*row)) for row in rows], dtype=bool)


def _explained(ub, Q, within, centring, vectors):
    """Which peaks a UB puts within their tolerance of an allowed lattice point or satellite, and those indices."""
    F = Q @ np.linalg.inv(ub).T
    H = np.round(F)
    gap = np.linalg.norm(H @ ub.T - Q, axis=1)
    ok = _allowed(centring, H) & np.any(H != 0, axis=1) & (gap <= within)
    satellite = np.zeros(len(Q), dtype=bool)
    for k in vectors:
        for sign in (1.0, -1.0):
            P = np.round(F - sign * k)
            g = np.linalg.norm((P + sign * k) @ ub.T - Q, axis=1)
            satellite |= ~ok & _allowed(centring, P) & (g <= within)
    return ok | satellite, H, ok


def _turnOnto(a, b):
    """The smallest rotation that turns the direction of a onto that of b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis), float(a @ b)
    if s < 1e-12:
        return np.eye(3) if c > 0 else UB.rotationFromVector(np.pi * _perpendicular(a))
    return UB.rotationFromVector(axis / s * np.arctan2(s, c))


def _perpendicular(a):
    other = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = np.cross(a, other)
    return v / np.linalg.norm(v)


def _rotationZ(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _planeCandidates(B, Q, weight, within, order, plane, centring, vectors, tilt):
    """Every turn about the vertical that puts a reflection of the right length and elevation on one of the seed peaks."""
    p1, p2 = [np.asarray(p, dtype=float) for p in plane]
    normal = np.cross(B @ p1, B @ p2)
    if np.linalg.norm(normal) < 1e-9:
        raise ValueError('p1 and p2 are parallel, so they do not span a plane')
    normal /= np.linalg.norm(normal)
    reach = float(np.linalg.norm(Q, axis=1).max() + within.max())
    hkls = [np.asarray(h, dtype=float) for h, _q in UB.allowedReflections(B, reach + 1.0, centring, most=10 ** 5)]
    hkls += [h + s * k for k in vectors for h in hkls + [np.zeros(3)] for s in (1.0, -1.0)]
    hkls = np.array([h for h in hkls if np.linalg.norm(B @ h) > 1e-6])
    lengths = np.linalg.norm(Q, axis=1)
    rise = np.degrees(np.arcsin(np.clip(Q[:, 2] / lengths, -1.0, 1.0)))
    around = np.arctan2(Q[:, 1], Q[:, 0])
    found = []
    for up in (1.0, -1.0):
        level = _turnOnto(normal, np.array([0.0, 0.0, up]))
        V = hkls @ (level @ B).T
        size = np.linalg.norm(V, axis=1)
        elevation = np.degrees(np.arcsin(np.clip(V[:, 2] / size, -1.0, 1.0)))
        azimuth = np.arctan2(V[:, 1], V[:, 0])
        for i in order:
            match = np.flatnonzero((np.abs(size - lengths[i]) <= within[i]) & (np.abs(elevation - rise[i]) <= tilt))
            for j in match:
                turned = _rotationZ(around[i] - azimuth[j]) @ level @ B
                # the plane is exactly horizontal here, the crystal only within `tilt`: turn the reflection onto its peak
                found.append((_turnOnto(turned @ hkls[j], Q[i]) @ turned, (hkls[j], None)))
    return found


def _fraction(near, weight, counted):
    total = float(weight[counted].sum())
    return float(weight[near & counted].sum()) / total if total > 0 else float((near & counted).sum()) / max(counted.sum(), 1)


def _rank(candidates, Q, weight, within, centring, vectors):
    scored = []
    for ub, pair in candidates:
        near, _H, _lattice = _explained(ub, Q, within, centring, vectors)
        scored.append((int(near.sum()), float(weight[near].sum()), ub, pair))
    scored.sort(key=lambda row: (-row[0], -row[1]))
    return scored


def _closeness(ub, Q, within, centring, vectors, share):
    """How well a UB explains the peaks: every peak within its tolerance counts with its share (`share`: 0 for the
    flagged peaks, the same for the others) times 1 up to half its tolerance and exp(-2 ((gap / tolerance)^2 - 1/4))
    beyond. A wrong orientation that catches peaks near the end of their tolerance scores less than the right one
    with the same peaks; a fit closer than half the tolerance counts no more than one at half of it, since one peak
    can always be turned exactly onto a reflection."""
    near, H, _lattice = _explained(ub, Q, within, centring, vectors)
    gap = np.linalg.norm(H @ ub.T - Q, axis=1)
    satellite = near & (gap > within)               # satellites: their gap to the lattice point says nothing
    lattice = np.minimum(1.0, np.exp(-2.0 * ((gap / within) ** 2 - 0.25)))
    score = np.where(near & ~satellite, lattice, np.where(satellite, np.exp(-0.5), 0.0))
    return float((share * score).sum())


def _rotationFit(B, H, Q, weight):
    """U B with U the rotation that best puts the weighted B h on the q (weighted orthogonal Procrustes)."""
    lattice = H @ B.T
    if np.linalg.matrix_rank(lattice[weight > 1e-3], tol=1e-6) < 2:
        raise ValueError('one direction only')
    return _nearestRotation((Q * weight[:, None]).T @ lattice) @ B


def _refine(ub, B, Q, within, centring, vectors, aligned, rounds=6):
    """Index, best rotation from the indexed lattice reflections, index again. From the second round on every
    reflection counts with exp(-2 (gap / tolerance)^2), so that a false peak that happens to lie within the tolerance
    pulls the orientation less than a true one near its place.

    Returns (ub, free): free is False when the indexed reflections all lie
    along one line, so the turn about that line is not fixed by the data."""
    free = True
    for number in range(rounds):
        _near, H, lattice = _explained(ub, Q, within, centring, vectors)
        if not lattice.any():
            return ub, False
        gap = np.linalg.norm(H @ ub.T - Q, axis=1)
        weight = np.where(lattice, np.exp(-2.0 * (gap / within) ** 2) if number else 1.0, 0.0)
        try:
            new = _rotationFit(B, H, Q, weight)
            free = True
        except ValueError:
            # one direction only (one peak, or h and 2h): turn the strongest of them onto its peak, nothing more
            if not aligned:
                return ub, False
            i = max(np.flatnonzero(lattice), key=lambda j: np.linalg.norm(Q[j]))
            new = _turnOnto(ub @ H[i], Q[i]) @ ub
            free = False
        done = np.abs(new - ub).max() < 1e-7
        ub = new
        if done:
            break
    return ub, free


def findUB(cell, peaks, centring='P', propagation=None, plane=None, reference=None, projection=None, tolerance=0.05,
           relative=RELATIVE, angle=1.5, tilt=TILT, strongest=None, minIntensity=0.5, minCount=None):
    """A UB from the cell and the peaks, with no reflection named.

    Args:

        - cell (list): [a, b, c, alpha, beta, gamma] (AA, degrees)
        - peaks (list): peak dicts with 'q' (sample frame, 1/AA), 'intensity' and, from
          `UB.findPeaks`, 'edge' and 'ring'. They are not changed.

    Kwargs:

        - centring (str): a key of UB.CENTRING (default 'P')
        - propagation (array): one propagation vector (r.l.u.), several, or None (default None)
        - plane (tuple): (p1, p2) when the crystal is aligned with the plane of p1 and p2 horizontal; None when it
          is not aligned (default None)
        - reference (array): a UB whose setting the result takes (that of the file), or None (default None)
        - projection (tuple): (p1, p2), the projection vectors typed or given by the file: of the equivalent settings
          those that put them in the horizontal plane are taken, if any does (default None)
        - tolerance (float): 1/AA (default 0.05)
        - relative (float): the tolerance of a peak is at least this part of its |Q| (default RELATIVE)
        - angle (float): degrees, for the angle between two peaks without a plane (default 1.5)
        - tilt (float): degrees the plane may be off the horizontal (default TILT)
        - strongest (int): peaks the search starts from; None: 8 without a plane, 12 with one (default None)
        - minIntensity (float): part of the summed intensity the UB has to explain (default 0.5)
        - minCount (int): peaks the UB has to explain; None: 3 without a plane, 1 with one (default None)

    Returns:

        - dict: 'ub' (None if nothing fitted), 'ok', 'aligned', 'count', 'peaks', 'intensityFraction',
          'runnerUp' (None or dict 'count', 'intensityFraction', 'angle', 'closeness': how well it explains the
          peaks, as a part of how well the result does), 'ambiguous', 'free' (False when
          the data leave the turn about one direction to the plane), 'planeTilt' (degrees, with a plane),
          'setting', 'scatteringPlane' ([p1, p2, degrees] of `scatteringPlane`, or None), 'projectionTilt' (degrees
          of the plane of `projection`, or None), 'oneLength' (True when, without a plane, the peaks it explains
          all have one length: refused), 'pair', 'unindexed' (list of dicts 'q', 'length', 'rank',
          'intensity'), 'message',
          'lines' (the report)
    """
    usable = [p for p in peaks if p.get('status') != 'rejected']
    aligned = plane is not None
    strongest = (12 if aligned else 8) if strongest is None else int(strongest)
    minCount = (1 if aligned else 3) if minCount is None else int(minCount)
    answer = {'ub': None, 'ok': False, 'aligned': aligned, 'count': 0, 'peaks': len(usable), 'intensityFraction': 0.0,
              'runnerUp': None, 'ambiguous': False, 'free': False, 'planeTilt': None, 'setting': '',
              'scatteringPlane': None, 'projectionTilt': None, 'oneLength': False, 'pair': None, 'unindexed': [],
              'message': '', 'lines': []}
    if len(usable) < (1 if aligned else 2):
        answer['message'] = 'that needs at least %s' % ('one peak' if aligned else 'two peaks')
        return answer
    B = UB.bMatrix(cell)
    vectors = UB.propagationVectors(propagation)
    Q = np.array([p['q'] for p in usable], dtype=float)
    weight = np.array([max(float(p.get('intensity') or 0.0), 0.0) for p in usable])
    within = _within(Q, tolerance, relative)
    flagged = np.array([bool(p.get('edge') or p.get('ring')) for p in usable])
    # the intensity a UB has to explain is that of the peaks the search did not flag (edge of the data, powder ring)
    counted = ~flagged if (~flagged).any() else np.ones(len(usable), dtype=bool)
    share = counted / float(counted.sum())
    if aligned:
        order = np.argsort(-weight, kind='stable')
        order = np.concatenate([order[~flagged[order]], order[flagged[order]]])[:strongest]
        ranked = _rank(_planeCandidates(B, Q, weight, within, order, plane, centring, vectors, tilt),
                       Q, weight, within, centring, vectors)
    else:
        found = UB.autoIndex(cell, usable, centring, propagation, tolerance=tolerance, strongest=strongest,
                             angle=angle, minIntensity=0.0, minCount=0, relative=relative)
        ranked = found['candidates']
    if not ranked:
        answer['message'] = ('no %s fits a reflection of this cell: the cell, the centring, the propagation vector%s '
                             'is not that of the crystal' % ('peak' if aligned else 'pair of the strongest peaks',
                                                             ' or the plane' if aligned else ''))
        return answer
    rotations = latticeRotations(cell, centring, propagation)
    # The counts before refining are those of a UB through one or two peaks (and, aligned, with the plane exactly
    # horizontal): the best few different solutions are refined first, and compared after.
    distinct = []
    for row in ranked:
        if all(misorientation(row[2], other[2], rotations)[0] > SAME_SOLUTION for other in distinct):
            distinct.append(row)
            if len(distinct) == CANDIDATES:
                break
    refined = []
    for _count, _explainedBefore, start, pair in distinct:
        ub, free = _refine(start, B, Q, within, centring, vectors, aligned)
        near = _explained(ub, Q, within, centring, vectors)[0]
        refined.append((_closeness(ub, Q, within, centring, vectors, share), int(near.sum()),
                        _fraction(near, weight, counted), ub, free, pair))
    refined.sort(key=lambda row: -row[0])
    score, count, fraction, ub, free, pair = refined[0]
    for other in refined[1:]:
        apart = misorientation(other[3], ub, rotations)[0]
        if apart > SAME_SOLUTION:
            answer['runnerUp'] = {'count': other[1], 'angle': apart, 'intensityFraction': other[2],
                                  'closeness': other[0] / score if score > 0 else 1.0}
            break
    # aligned: only the settings that keep the plane of p1 and p2 that plane (a turn of 60 deg about c of a hexagonal
    # lattice makes (1 1 0) (-1 2 0), and the plane of p1 and p2 would no longer be the horizontal one)
    ub, setting = chooseSetting(ub, cell, keepingPlane(rotations, plane) if aligned else rotations, reference,
                                projection=projection, tilt=tilt)
    near, H, lattice = _explained(ub, Q, within, centring, vectors)
    answer['ambiguous'] = bool(answer['runnerUp'] is not None and answer['runnerUp']['closeness'] >= 1.0 - MARGIN)
    answer.update({'ub': ub, 'count': count, 'intensityFraction': fraction, 'free': bool(free), 'setting': setting,
                   'pair': [[float(v) for v in h] for h in pair if h is not None]})
    # Seen on a real scan: with the pieces of one powder ring flagged, five pieces of a weaker ring, all at one |Q|, were
    # taken for one form of reflections and accepted. Without a plane, the peaks explained have to hold more than one
    # length: one length is no test of the cell, and the pieces of a ring look the same.
    explained = near & counted
    lengths = np.linalg.norm(Q[explained], axis=1)
    answer['oneLength'] = bool(not aligned and len(lengths) > 0 and np.ptp(lengths) <= within[explained].max())
    answer['ok'] = bool(count >= minCount and fraction >= minIntensity and not answer['ambiguous']
                        and not answer['oneLength'])
    if aligned:
        answer['planeTilt'] = planeTilt(ub, plane)
    answer['scatteringPlane'] = scatteringPlane(ub, tilt=tilt)
    if projection is not None:
        answer['projectionTilt'] = planeTilt(ub, projection)
    order = np.argsort(-weight, kind='stable')
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    for i in order:
        if not near[i] and not usable[i].get('edge') and len(answer['unindexed']) < UNINDEXED:
            answer['unindexed'].append({'q': [float(v) for v in Q[i]], 'length': float(np.linalg.norm(Q[i])),
                                        'rank': rank[int(i)], 'intensity': float(weight[i])})
    answer['message'] = ('%d of %d peaks, %.0f %% of the intensity of the %d not flagged (edge, ring), within %.2g 1/AA '
                         'or %.2g of |Q| of a reflection' % (count, len(usable), 100.0 * fraction, int(counted.sum()),
                                                            tolerance, relative))
    if answer['ambiguous']:
        answer['message'] += ('. Another orientation, %.1f deg away, explains the peaks nearly as well: ambiguous, '
                              'give more peaks%s'
                              % (answer['runnerUp']['angle'], '' if aligned else ' or the plane'))
    elif answer['oneLength'] and count >= minCount and fraction >= minIntensity:
        answer['message'] += ('. The peaks it explains all have one length, |Q| %.2f: that is no test of the cell, and '
                              'the pieces of a powder ring look the same; give peaks of other lengths, or the plane'
                              % float(np.median(lengths)))
    elif not answer['ok']:
        answer['message'] += ('. That is too little to be the orientation (it takes %d peaks and %.0f %% of the '
                              'intensity): is the cell right?' % (minCount, 100.0 * minIntensity))
    if answer['ok']:
        found = answer['scatteringPlane']
        answer['message'] += ('; scattering plane (%s), (%s)' % (hklText(found[0]), hklText(found[1])) if found else
                              '; the horizontal plane is not one of low indices')
    answer['lines'] = _report(answer, plane, tilt, projection)
    return answer


def _report(answer, plane, tilt, projection=None):
    lines = ['%s: %s' % ('aligned in the plane of (%s) and (%s)' % tuple(' '.join('%g' % v for v in p) for p in plane)
                         if plane is not None else 'not aligned, from the cell alone', answer['message'])]
    if answer['runnerUp'] is not None:
        r = answer['runnerUp']
        lines.append('next best orientation : %d peaks, %.0f %% of the intensity, %.1f deg away; it explains the peaks '
                     '%.0f %% as well (ambiguous from %.0f %%)' % (r['count'], 100.0 * r['intensityFraction'], r['angle'],
                                                               100.0 * r['closeness'], 100.0 * (1.0 - MARGIN)))
    else:
        lines.append('next best orientation : none')
    if plane is not None:
        lines.append('plane of p1 and p2    : %.2f deg from the horizontal (allowed in the search: %g)' % (answer['planeTilt'], tilt))
    if not answer['free']:
        lines.append('the indexed reflections lie along one line: the turn about it is that of the plane, not of the data'
                     if plane is not None else 'the indexed reflections lie along one line')
    lines.append('setting               : ' + answer['setting'])
    found = answer['scatteringPlane']
    if answer['ok']:                                # a refused orientation names no plane
        lines.append('scattering plane      : ' + ('(%s) and (%s), %.2f deg from the horizontal'
                                                   % (hklText(found[0]), hklText(found[1]), found[2]) if found else
                                                   'not one of low indices (no zone axis [u v w] up to 3 within %g deg '
                                                   'of the vertical)' % tilt))
    if answer['ok'] and projection is not None and answer['projectionTilt'] > tilt:
        lines.append('p1 and p2             : (%s) and (%s) are %.1f deg from the horizontal, not the scattering plane'
                     % (hklText(projection[0]), hklText(projection[1]), answer['projectionTilt']))
    if answer['unindexed']:
        lines.append('strong peaks not indexed: ' + ';  '.join('|Q| %.3f (strongest no. %d)' % (u['length'], u['rank'])
                                                             for u in answer['unindexed']))
    return lines
