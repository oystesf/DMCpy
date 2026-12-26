# SPDX-License-Identifier: GPL-3.0-or-later
"""Merging point-detector scans that measured the same thing, and undoing it.

Two scans are of the same reflection (sameReflection) when they have the same mode, the same wavelength (to WAVELENGTH:
at another the same angles are another reflection) and the same kind of motor (om and o2t are both omega), their UB
agree element by element to UB_SAME, every angle that does not move agrees to SAME, and the ranges of the scanned angle
overlap or are at most GAP apart; an angle that is not known (not in the file) in either scan is not the same angle. Unlike pyzebra, which compares only the median of the nine numbers of the UB and
never the temperature or the field, they must also agree in temperature to TEMPERATURE (5 %) of their mean temperature,
never less than TEMPERATURE_MIN (0.04 K), and in field to FIELD (unless that test is turned off): a scan at 0.8 K is not
merged into one at 5 K, nor one at 0.10 K into one at 0.15 K. A scan is compared with the first scan of its group (the
scan it would be merged into), not with the last one merged, so that small steps do not chain into one wide group.

Merging B into A puts all points of A (as it was) and of every scan merged into it, per monitor MONITOR, in the order
of the scanned values; points closer than POINT to the first of their group become one: their summed counts over their
summed monitors, with the Poisson error of the summed counts (1 count where nothing was counted), and one count of it
MONITOR / the summed monitors (for the weights of the fit; see PointScan.countScale). A merged point taken into another
merge is its summed counts and monitors again. B is then no longer exported. Restoring A gives it back
its own points and exports the scans that were merged into it again.

When files are opened, each scan of a file is merged into the first scan open of the same reflection (mergeInto), as
on Append, and those of its scans that are not, into each other (mergeDuplicates), whatever the order of the files;
then all are listed. A scan is only merged
into a scan that is not itself merged into another (its holder, holderOf): else its counts would be in no exported scan.
A scan merged into another is taken out of it again by unmerge. The same counts read twice (a file opened again, or a
copy of it) are the same measurement, not a second one: newScans leaves them out instead of merging them.
"""
import numpy as np

from DMCpyZEBRA.cclRead import ANGLES, MONITOR, MOTOR_ANGLES

#: how far the angles that do not move may differ (degrees)
SAME = {'twoTheta': 0.1, 'chi': 0.1, 'nu': 0.1, 'phi': 0.05, 'omega': 0.05, 'gamma': 0.05}
#: how far the elements of the UB may differ
UB_SAME = 0.01
#: how far apart the ranges of the scanned angle may be (degrees): omega
GAP = {'omega': 0.5}
#: points of the scanned motor closer than this to the first point of their group are one point
POINT = 0.01
#: temperature of the same measurement: this share of the mean of the two, and at least TEMPERATURE_MIN (K); field (T)
#: (0.04 K: scans near 0.08 K of one condition scatter by 0.02 K and are one measurement)
TEMPERATURE, TEMPERATURE_MIN, FIELD = 0.05, 0.04, 0.001
#: how far the wavelengths of two scans may differ (AA)
WAVELENGTH = 1e-3


def _kind(motor):
    return MOTOR_ANGLES.get(motor, motor)


def _differ(a, b, tolerance):
    """Two numbers that are both known and further apart than the tolerance."""
    return np.isfinite(a) and np.isfinite(b) and abs(a - b) > tolerance


def _temperatureDiffers(a, b):
    """Two temperatures that are both known and further apart than TEMPERATURE of their mean, or TEMPERATURE_MIN."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return False
    return abs(a - b) > max(TEMPERATURE * abs(a + b) / 2.0, TEMPERATURE_MIN) + 1e-12


def _angleDiffers(a, b, tolerance):
    """Two angles further apart than the tolerance, or one of them not known (not in the file): nothing then says that
    the detector or the sample stood at the same place."""
    return not (np.isfinite(a) and np.isfinite(b)) or abs(a - b) > tolerance


def wavelengthOf(scan):
    """The wavelength of the file of a scan (AA), or None when it is not known."""
    value = getattr(getattr(scan, 'source', None), 'wavelength', None)
    return float(value) if value is not None and np.isfinite(value) else None


def sameWavelength(a, b):
    """Whether two scans were measured at one wavelength, to WAVELENGTH; not known in both counts as one, known in one
    only as two."""
    la, lb = wavelengthOf(a), wavelengthOf(b)
    if la is None or lb is None:
        return la is None and lb is None
    return abs(la - lb) <= WAVELENGTH + 1e-12


def wavelengths(scans):
    """The wavelengths of these scans, each once (to WAVELENGTH), in order of the scans; None for not known."""
    first = []
    for scan in scans:
        if not any(sameWavelength(scan, f) for f in first):
            first.append(scan)
    return [wavelengthOf(f) for f in first]


def sameReflection(a, b, temperatureAndField=True):
    """Whether scans a and b measured the same reflection (see the module)."""
    if a.mode != b.mode or not sameWavelength(a, b) or _kind(a.motor) != _kind(b.motor):
        return False
    ua, ub = a.source.UB, b.source.UB
    if (ua is None) != (ub is None) or (ua is not None and np.abs(ua - ub).max() > UB_SAME):
        return False
    moved = _kind(a.motor)
    for name in ANGLES[a.mode]:
        if name == moved:
            gap = max(a.x.min() - b.x.max(), b.x.min() - a.x.max())
            if gap > GAP.get(name, 0.0):
                return False
        elif _angleDiffers(a.angles[name], b.angles[name], SAME[name]):
            return False
    if temperatureAndField and (_temperatureDiffers(a.temperature, b.temperature) or
                                _differ(a.field, b.field, FIELD)):
        return False
    return True


def _sumsOf(x, counts, monitor, scale):
    """x, counts and monitor of each point as counted; a merged point (scale: one count of it in its counts, MONITOR / its
    summed monitors) is taken apart into its summed counts and summed monitors again."""
    scale = np.ones(len(x)) if scale is None else np.asarray(scale, dtype=float)
    return np.asarray(x, dtype=float), np.asarray(counts, dtype=float) / scale, float(monitor) / scale


def merge(into, other):
    """Merge scan `other` into scan `into` (no test of whether they are the same reflection; the motor must be of the
    same kind). Returns False when there is nothing to do."""
    if other is into or any(other is m for m in into.merged):
        return False
    if _kind(into.motor) != _kind(other.motor):
        raise ValueError('scan %d moves %s and scan %d %s: they cannot be merged' % (into.number, into.motor,
                                                                                     other.number, other.motor))
    if into.original is None:
        into.original = (into.x, into.counts, into.givenErrors, into.monitor, into.givenScale)
    into.merged.append(other)
    own = into.original
    parts = [_sumsOf(own[0], own[1], own[3], own[4])] + [_sumsOf(m.x, m.counts, m.monitor, m.givenScale)
                                                         for m in into.merged]
    x = np.concatenate([p[0] for p in parts])
    counts = np.concatenate([p[1] for p in parts])
    monitors = np.concatenate([p[2] for p in parts])
    order = np.argsort(x, kind='stable')
    x, counts, monitors = x[order], counts[order], monitors[order]
    groups = [0]
    for i in range(1, len(x)):
        if x[i] - x[groups[-1]] >= POINT:
            groups.append(i)
    counts, monitors = np.add.reduceat(counts, groups), np.add.reduceat(monitors, groups)
    into.setPoints(x[groups], MONITOR * counts / monitors, MONITOR * np.sqrt(np.maximum(counts, 1.0)) / monitors,
                   MONITOR, MONITOR / monitors)
    other.export = False
    return True


def restore(scan):
    """Undo the merges into a scan: its own points again, and the scans merged into it exported again."""
    for other in scan.merged:
        other.export = True
    if scan.original is not None:
        scan.setPoints(*scan.original)
        scan.original = None
    scan.merged = []
    scan.export = True


def holderOf(scans, scan):
    """The scan of `scans` that `scan` is merged into, or None."""
    return next((s for s in scans if any(m is scan for m in s.merged)), None)


def unmerge(holder, scan):
    """Take `scan` out of the scan it is merged into: the holder keeps its own points and those of the others merged
    into it; `scan` is exported again with its own points."""
    others = [m for m in holder.merged if m is not scan]
    restore(holder)
    for other in others:
        merge(holder, other)
    scan.export = True


def _asRead(scan):
    """x, counts and monitor of a scan as it was read, before any merge into it."""
    if scan.original is not None:
        return scan.original[0], scan.original[1], scan.original[3]
    return scan.x, scan.counts, scan.monitor


def _known(a, b):
    """Two numbers equal, or both not known."""
    try:
        return a == b or (not np.isfinite(a) and not np.isfinite(b))
    except TypeError:
        return a is None and b is None


def sameCounts(a, b):
    """Whether a and b are one measurement read twice: the same motor, hkl, angles, temperature and field, and the same
    points, counts and monitor as they were read."""
    xa, ca, ma = _asRead(a)
    xb, cb, mb = _asRead(b)
    return (a.mode == b.mode and a.motor == b.motor and ma == mb and len(ca) == len(cb) and np.array_equal(ca, cb)
            and np.allclose(xa, xb, rtol=0, atol=1e-9) and np.array_equal(np.nan_to_num(a.hkl), np.nan_to_num(b.hkl))
            and all(_known(a.angles.get(k, np.nan), b.angles.get(k, np.nan)) for k in set(a.angles) | set(b.angles))
            and _known(a.temperature, b.temperature) and _known(a.field, b.field))


def newScans(scans, new):
    """The new scans that are not a scan of `scans` (or an earlier new one) read again, and the pairs (repeat, the scan
    it repeats) of those that are."""
    kept, repeated = [], []
    for b in new:
        first = next((a for a in list(scans) + kept if sameCounts(a, b)), None)
        if first is None:
            kept.append(b)
        else:
            repeated.append((b, first))
    return kept, repeated


def mergeDuplicates(scans, temperatureAndField=True):
    """Merge each scan into the first earlier one of the same reflection that is not merged itself; return the pairs
    (into, merged) by index."""
    done, pairs = set(), []
    for i, a in enumerate(scans):
        if i in done:
            continue
        for j in range(i + 1, len(scans)):
            if j not in done and sameReflection(a, scans[j], temperatureAndField):
                merge(a, scans[j])
                done.add(j)
                pairs.append((i, j))
    return pairs


def mergeInto(scans, new, temperatureAndField=True):
    """Merge each of the new scans into the first of `scans` of the same reflection that is not merged into another;
    return the pairs (index in scans, index in new). The new scans are not added to `scans`: that is the caller's (all
    of them, merged or not)."""
    held = {id(m) for s in scans for m in s.merged}
    done, pairs = set(), []
    for i, a in enumerate(scans):
        if id(a) in held:
            continue
        for j, b in enumerate(new):
            if j not in done and sameReflection(a, b, temperatureAndField):
                merge(a, b)
                done.add(j)
                pairs.append((i, j))
    return pairs
