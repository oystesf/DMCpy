# SPDX-License-Identifier: MPL-2.0
"""Numba-accelerated inner kernels for single-crystal reduction.

- ``rotateTubeGather`` : fused rotate + tube filter + gather inside
  ``DataSet.cut1D``. Rotates the three cut axes instead of the pixels, so the
  (3, nA3, nZ, nTwoTheta) q array is never built, and returns counts, monitor
  and normalization per surviving pixel.

- ``rotateFilterGather`` : fused rotate + slab filter + gather inside
  ``DataSet.cutQPlane``. Composes the A3 rotation with the plane rotation into
  one matrix per A3 step and applies it to the A3-independent detector vectors
  on the fly, so the two full (3, nA3, nZ, nTwoTheta) float64 arrays -- over
  1 GB per chunk on a 301 x 128 x 1152 scan -- are never built.

- ``histogramUniform`` : fast path for ``_tools.histogramdd`` when the bins are
  equally spaced, which is the case for every binning DMCpy generates with
  np.arange. Replaces np.searchsorted plus one np.bincount per weight with a
  single fused, threaded pass using an arithmetic bin index.

- ``bin3D`` and ``extents3D`` : fused rotate + 3D uniform histogram for
  ``DataSet.binData3D``, which is what the 3D viewer and the peak search wait
  for. Every pixel is rotated on the fly and binned; sums are accumulated in
  sample order, so the result is the one np.bincount gives.

Every kernel has a pure-numpy fallback used when numba is not installed. No
fastmath is enabled anywhere, and the histogram bin index is corrected against
the actual edges, so results match the unaccelerated code to float roundoff.
"""
import os
import numpy as np

try:
    from numba import njit, prange
    HAS_NUMBA = True
    try:
        from numba import get_num_threads as _numThreads
    except ImportError:          # numba older than 0.49
        _numThreads = None
except ImportError:  # pragma: no cover
    HAS_NUMBA = False
    _numThreads = None
    prange = range

    def njit(*args, **kwargs):  # no-op decorator fallback
        if len(args) == 1 and callable(args[0]):
            return args[0]
        def _wrap(fn):
            return fn
        return _wrap


def _threadCount(nBinsTotal, nWeights, budgetBytes=256 * 1024 ** 2):
    """Number of histogram threads whose private accumulators fit inside
    budgetBytes. Falls back to 1 when numba is absent or the grid is large."""
    if not HAS_NUMBA:
        return 1
    perThread = max(1, int(nBinsTotal) * (int(nWeights) + 1)) * 8
    # the threads numba will use, which NUMBA_NUM_THREADS or the caller may have limited
    cpu = _numThreads() if _numThreads is not None else (os.cpu_count() or 1)
    return int(max(1, min(cpu, budgetBytes // perThread)))


@njit(cache=True, parallel=True)
def _rotateTubeGatherNumba(R, qTemp, counts, mask, monitor, normFlat,
                           origin, d, u, v, invA, invB, lo, hi):
    nA3 = counts.shape[0]
    P = qTemp.shape[1]
    dO = d[0] * origin[0] + d[1] * origin[1] + d[2] * origin[2]
    uO = u[0] * origin[0] + u[1] * origin[1] + u[2] * origin[2]
    vO = v[0] * origin[0] + v[1] * origin[1] + v[2] * origin[2]

    # d.(R q - origin) = (R^T d).q - d.origin, so the three cut axes are
    # rotated once per A3 step and the pixels are never rotated at all.
    axes = np.empty((nA3, 9))
    for a in range(nA3):
        for k in range(3):
            axes[a, k] = d[0] * R[0, k, a] + d[1] * R[1, k, a] + d[2] * R[2, k, a]
            axes[a, 3 + k] = u[0] * R[0, k, a] + u[1] * R[1, k, a] + u[2] * R[2, k, a]
            axes[a, 6 + k] = v[0] * R[0, k, a] + v[1] * R[1, k, a] + v[2] * R[2, k, a]

    # First pass: per-A3 survivor counts
    perA3 = np.zeros(nA3, dtype=np.int64)
    for a in prange(nA3):
        c = 0
        for p in range(P):
            if mask[a, p]:
                continue
            x = qTemp[0, p]
            y = qTemp[1, p]
            z = qTemp[2, p]
            along = axes[a, 0] * x + axes[a, 1] * y + axes[a, 2] * z - dO
            if not (along > lo and along < hi):
                continue
            s = (axes[a, 3] * x + axes[a, 4] * y + axes[a, 5] * z - uO) * invA
            t = (axes[a, 6] * x + axes[a, 7] * y + axes[a, 8] * z - vO) * invB
            if not (s * s + t * t < 1.0):
                continue
            c += 1
        perA3[a] = c

    offset = np.zeros(nA3 + 1, dtype=np.int64)
    for a in range(nA3):
        offset[a + 1] = offset[a] + perA3[a]
    n = offset[nA3]

    posOut = np.empty(n, dtype=np.float64)
    IOut = np.empty(n, dtype=counts.dtype)
    monOut = np.empty(n, dtype=monitor.dtype)
    normOut = np.empty(n, dtype=normFlat.dtype)

    # Second pass: write, each A3 step into its own window
    for a in prange(nA3):
        mon = monitor[a]
        k = offset[a]
        for p in range(P):
            if mask[a, p]:
                continue
            x = qTemp[0, p]
            y = qTemp[1, p]
            z = qTemp[2, p]
            along = axes[a, 0] * x + axes[a, 1] * y + axes[a, 2] * z - dO
            if not (along > lo and along < hi):
                continue
            s = (axes[a, 3] * x + axes[a, 4] * y + axes[a, 5] * z - uO) * invA
            t = (axes[a, 6] * x + axes[a, 7] * y + axes[a, 8] * z - vO) * invB
            if not (s * s + t * t < 1.0):
                continue
            posOut[k] = along
            IOut[k] = counts[a, p]
            monOut[k] = mon
            normOut[k] = normFlat[p]
            k += 1

    return posOut, IOut, monOut, normOut


def rotateTubeGather(R, qTemp, counts, mask, monitor, normFlat,
                     origin, d, u, v, width, widthZ, margin, length):
    """Rotate detector pixels by the per-A3 matrix, keep those inside a tube
    along a cut, and gather (position, counts, monitor, normalization).

    - R         : (3, 3, nA3) A3 rotation, df.rotMat[:,:,chunk]
    - qTemp     : (3, P) A3-independent detector Q vectors, P = nZ*nTwoTheta
    - counts    : (nA3, P) counts
    - mask      : (nA3, P) bool, True = excluded
    - monitor   : (nA3,) monitor per A3 step
    - normFlat  : (P,) detector normalization
    - origin    : (3,) start of the cut
    - d, u, v   : (3,) orthonormal; d along the cut, u and v across it
    - width     : full extent of the tube along u
    - widthZ    : full extent of the tube along v
    - margin    : the cut reaches from -margin to length + margin along d
    - length    : distance between the two end points

    The cross-section is the ellipse (s/(width/2))^2 + (t/(widthZ/2))^2 < 1,
    which is a circular cylinder when width == widthZ.

    Returns (pos, I, monitor, normalization) for the surviving pixels in flat
    (a3-major) order; pos is the distance from origin along d.
    """
    invA = 2.0 / float(width)
    invB = 2.0 / float(widthZ)
    lo = -float(margin)
    hi = float(length) + float(margin)
    origin = np.ascontiguousarray(origin, dtype=np.float64).ravel()
    d = np.ascontiguousarray(d, dtype=np.float64).ravel()
    u = np.ascontiguousarray(u, dtype=np.float64).ravel()
    v = np.ascontiguousarray(v, dtype=np.float64).ravel()
    if HAS_NUMBA:
        return _rotateTubeGatherNumba(
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(qTemp, dtype=np.float64),
            np.ascontiguousarray(counts),
            np.ascontiguousarray(mask, dtype=np.bool_),
            np.ascontiguousarray(monitor),
            np.ascontiguousarray(normFlat),
            origin, d, u, v, invA, invB, lo, hi,
        )
    # numpy fallback -- looped over A3 so that no (3, nA3, P) array is built
    posL, IL, monL, normL = [], [], [], []
    for a in range(counts.shape[0]):
        Ra = R[:, :, a]
        along = (d @ Ra) @ qTemp - d @ origin
        s = ((u @ Ra) @ qTemp - u @ origin) * invA
        t = ((v @ Ra) @ qTemp - v @ origin) * invB
        inside = (along > lo) & (along < hi) & (s * s + t * t < 1.0) & (~mask[a])
        if not inside.any():
            continue
        posL.append(along[inside])
        IL.append(counts[a][inside])
        monL.append(np.full(int(inside.sum()), monitor[a], dtype=monitor.dtype))
        normL.append(normFlat[inside])
    if len(posL) == 0:
        return (np.empty(0), np.empty(0, counts.dtype),
                np.empty(0, monitor.dtype), np.empty(0, normFlat.dtype))
    return (np.concatenate(posL), np.concatenate(IL),
            np.concatenate(monL), np.concatenate(normL))


# ---------------------------------------------------------------------------
# Fused rotate + band-filter + gather for DataSet.cutQPlane
# ---------------------------------------------------------------------------
# The A3 rotation matrix R[:,:,a] and the plane rotation T compose into a
# single 3x3 per A3 step, M[:,:,a] = T @ R[:,:,a]. Applying M to the
# A3-independent detector vectors q_temp lets us evaluate only the out-of-plane
# component q_z (3 FLOPs) for the band test, and compute q_x, q_y only for the
# pixels that survive it. The previous code built the full
# (3, nA3, nZ, nTwoTheta) float64 q array twice -- >1 GB per chunk for a
# standard 301 x 128 x 1152 scan -- and then discarded most of it.


@njit(cache=True, parallel=True)
def _rotateFilterGatherNumba(M, qTemp, counts, mask, monitor, normFlat,
                             translation, halfWidth):
    nA3 = counts.shape[0]
    P = qTemp.shape[1]

    # First pass: per-A3 survivor counts (parallel, no contention)
    perA3 = np.zeros(nA3, dtype=np.int64)
    for a in prange(nA3):
        m20 = M[2, 0, a]
        m21 = M[2, 1, a]
        m22 = M[2, 2, a]
        c = 0
        for p in range(P):
            if mask[a, p]:
                continue
            d = m20 * qTemp[0, p] + m21 * qTemp[1, p] + m22 * qTemp[2, p] - translation
            if not (d > -halfWidth and d < halfWidth):
                continue
            c += 1
        perA3[a] = c

    # Exclusive prefix sum gives each A3 step a private output window, so the
    # write pass parallelises without locks and preserves the flat (a3-major)
    # ordering of the original implementation.
    offset = np.zeros(nA3 + 1, dtype=np.int64)
    for a in range(nA3):
        offset[a + 1] = offset[a] + perA3[a]
    n = offset[nA3]

    qxOut = np.empty(n, dtype=np.float64)
    qyOut = np.empty(n, dtype=np.float64)
    IOut = np.empty(n, dtype=counts.dtype)
    monOut = np.empty(n, dtype=monitor.dtype)
    normOut = np.empty(n, dtype=normFlat.dtype)

    # Second pass: write
    for a in prange(nA3):
        m00 = M[0, 0, a]
        m01 = M[0, 1, a]
        m02 = M[0, 2, a]
        m10 = M[1, 0, a]
        m11 = M[1, 1, a]
        m12 = M[1, 2, a]
        m20 = M[2, 0, a]
        m21 = M[2, 1, a]
        m22 = M[2, 2, a]
        mon = monitor[a]
        k = offset[a]
        for p in range(P):
            if mask[a, p]:
                continue
            x = qTemp[0, p]
            y = qTemp[1, p]
            z = qTemp[2, p]
            d = m20 * x + m21 * y + m22 * z - translation
            if not (d > -halfWidth and d < halfWidth):
                continue
            qxOut[k] = m00 * x + m01 * y + m02 * z
            qyOut[k] = m10 * x + m11 * y + m12 * z
            IOut[k] = counts[a, p]
            monOut[k] = mon
            normOut[k] = normFlat[p]
            k += 1

    return qxOut, qyOut, IOut, monOut, normOut


def rotateFilterGather(M, qTemp, counts, mask, monitor, normFlat,
                       translation, width):
    """Rotate detector pixels by a per-A3 matrix, keep those inside the plane
    slab, and gather (qx, qy, counts, monitor, normalization) onto them.

    - M         : (3, 3, nA3) combined rotation, T @ rotMat[:,:,chunk]
    - qTemp     : (3, P) A3-independent detector Q vectors, P = nZ*nTwoTheta
    - counts    : (nA3, P) intensities
    - mask      : (nA3, P) bool, True = excluded
    - monitor   : (nA3,) monitor per A3 step
    - normFlat  : (P,) detector normalization
    - translation, width : plane offset and total slab thickness

    Returns (qx, qy, I, monitor, normalization) for the surviving pixels, in
    the same flat order as the previous full-array implementation.
    """
    halfWidth = float(width) * 0.5
    if HAS_NUMBA:
        return _rotateFilterGatherNumba(
            np.ascontiguousarray(M, dtype=np.float64),
            np.ascontiguousarray(qTemp, dtype=np.float64),
            np.ascontiguousarray(counts),
            np.ascontiguousarray(mask, dtype=np.bool_),
            np.ascontiguousarray(monitor),
            np.ascontiguousarray(normFlat),
            float(translation), halfWidth,
        )
    # numpy fallback -- looped over A3 to avoid the >1 GB temporary
    qxL, qyL, IL, monL, normL = [], [], [], [], []
    nA3 = counts.shape[0]
    for a in range(nA3):
        Ma = M[:, :, a]
        qz = Ma[2, 0] * qTemp[0] + Ma[2, 1] * qTemp[1] + Ma[2, 2] * qTemp[2]
        inside = (np.abs(qz - translation) < halfWidth) & (~mask[a])
        if not inside.any():
            continue
        qt = qTemp[:, inside]
        qxL.append(Ma[0, 0] * qt[0] + Ma[0, 1] * qt[1] + Ma[0, 2] * qt[2])
        qyL.append(Ma[1, 0] * qt[0] + Ma[1, 1] * qt[1] + Ma[1, 2] * qt[2])
        IL.append(counts[a][inside])
        monL.append(np.full(int(inside.sum()), monitor[a], dtype=monitor.dtype))
        normL.append(normFlat[inside])
    if len(qxL) == 0:
        e = np.empty(0)
        return (e, e.copy(), np.empty(0, counts.dtype),
                np.empty(0, monitor.dtype), np.empty(0, normFlat.dtype))
    return (np.concatenate(qxL), np.concatenate(qyL), np.concatenate(IL),
            np.concatenate(monL), np.concatenate(normL))


# ---------------------------------------------------------------------------
# Uniform-bin histogram kernels for _tools.histogramdd
# ---------------------------------------------------------------------------
# DMCpy always bins onto edges produced by np.arange, i.e. uniform ones. The
# generic path spends O(N log B) in np.searchsorted per dimension plus a
# separate np.bincount pass per weight. Here the bin index is computed
# arithmetically and all weights are accumulated in a single fused pass.
#
# The weights are passed as up to four separate 1-D arrays rather than one
# stacked (W, N) array on purpose: stacking three 44M-element weights costs a
# 1 GB memcpy per chunk, which was larger than the histogram itself. Unused
# slots are filled by repeating an earlier array, which costs nothing.
#
# The arithmetic bin index is only a starting guess: the two correction loops
# make the result bit-identical to np.searchsorted(edges, x, side='right') - 1
# even when (x - edges[0])/dx lands on the wrong side of an edge by one ULP.

MAXWEIGHTS = 4


@njit(cache=True, inline='always')
def _binIndex(x, edges, invDx, nBins):
    if not (x >= edges[0]):  # also rejects NaN, as np.searchsorted does
        return -1
    if x >= edges[nBins]:
        # Points exactly on the rightmost edge belong to the last bin.
        if x == edges[nBins]:
            return nBins - 1
        return -1
    j = int((x - edges[0]) * invDx)
    if j < 0:
        j = 0
    elif j > nBins - 1:
        j = nBins - 1
    while j > 0 and x < edges[j]:
        j -= 1
    while j < nBins - 1 and x >= edges[j + 1]:
        j += 1
    return j


@njit(cache=True, inline='always')
def _accumulate(acc, b, W, w0, w1, w2, w3, j):
    if W > 0:
        acc[0, b] += w0[j]
    if W > 1:
        acc[1, b] += w1[j]
    if W > 2:
        acc[2, b] += w2[j]
    if W > 3:
        acc[3, b] += w3[j]
    acc[MAXWEIGHTS, b] += 1.0


@njit(cache=True, parallel=True)
def _histogram1DNumba(x, w0, w1, w2, w3, W, edges, invDx, nBins, nThread):
    N = x.size
    acc = np.zeros((nThread, MAXWEIGHTS + 1, nBins))
    chunk = (N + nThread - 1) // nThread
    for t in prange(nThread):
        lo = t * chunk
        hi = min(lo + chunk, N)
        a = acc[t]
        for j in range(lo, hi):
            b = _binIndex(x[j], edges, invDx, nBins)
            if b < 0:
                continue
            _accumulate(a, b, W, w0, w1, w2, w3, j)
    return acc.sum(axis=0)


@njit(cache=True, parallel=True)
def _histogram2DNumba(x, y, w0, w1, w2, w3, W,
                      xEdges, invDx, nX, yEdges, invDy, nY, nThread):
    N = x.size
    acc = np.zeros((nThread, MAXWEIGHTS + 1, nX * nY))
    chunk = (N + nThread - 1) // nThread
    for t in prange(nThread):
        lo = t * chunk
        hi = min(lo + chunk, N)
        a = acc[t]
        for j in range(lo, hi):
            bx = _binIndex(x[j], xEdges, invDx, nX)
            if bx < 0:
                continue
            by = _binIndex(y[j], yEdges, invDy, nY)
            if by < 0:
                continue
            _accumulate(a, bx * nY + by, W, w0, w1, w2, w3, j)
    return acc.sum(axis=0).reshape(MAXWEIGHTS + 1, nX, nY)


# ---------------------------------------------------------------------------
# Fused rotate + 3D histogram for DataSet.binData3D
# ---------------------------------------------------------------------------
# binData3D built the (3, n, nZ, nTwoTheta) position array four to five times
# per chunk and binned with np.searchsorted and np.bincount: 7 to 12 s and up
# to 10 GB for two scans. Here each pixel is rotated when it is needed.
#
# The arithmetic is kept the one np.einsum does -- ((r0 x + r1 y) + r2 z), in
# two stages when the sample rotation is applied -- and every bin is summed in
# sample order, so the numbers are those of the code this replaces, bit for
# bit. That is what the second pass is for: each thread owns a slab of the
# output grid and scans all samples in order.


@njit(cache=True, parallel=True)
def _extents3DNumba(R, ROT, useRot, qTemp):
    nA3 = R.shape[2]
    P = qTemp.shape[1]
    mins = np.empty((nA3, 3))
    maxs = np.empty((nA3, 3))
    for a in prange(nA3):
        lo0 = lo1 = lo2 = np.inf
        hi0 = hi1 = hi2 = -np.inf
        r00 = R[0, 0, a]; r01 = R[0, 1, a]; r02 = R[0, 2, a]
        r10 = R[1, 0, a]; r11 = R[1, 1, a]; r12 = R[1, 2, a]
        r20 = R[2, 0, a]; r21 = R[2, 1, a]; r22 = R[2, 2, a]
        for p in range(P):
            x = qTemp[0, p]; y = qTemp[1, p]; z = qTemp[2, p]
            q0 = r00 * x + r01 * y + r02 * z
            q1 = r10 * x + r11 * y + r12 * z
            q2 = r20 * x + r21 * y + r22 * z
            if useRot:
                p0 = ROT[0, 0] * q0 + ROT[0, 1] * q1 + ROT[0, 2] * q2
                p1 = ROT[1, 0] * q0 + ROT[1, 1] * q1 + ROT[1, 2] * q2
                p2 = ROT[2, 0] * q0 + ROT[2, 1] * q1 + ROT[2, 2] * q2
            else:
                p0 = q0; p1 = q1; p2 = q2
            if p0 < lo0: lo0 = p0
            if p0 > hi0: hi0 = p0
            if p1 < lo1: lo1 = p1
            if p1 > hi1: hi1 = p1
            if p2 < lo2: lo2 = p2
            if p2 > hi2: hi2 = p2
        mins[a, 0] = lo0; mins[a, 1] = lo1; mins[a, 2] = lo2
        maxs[a, 0] = hi0; maxs[a, 1] = hi1; maxs[a, 2] = hi2
    return mins, maxs


def extents3D(R, ROT, qTemp):
    """Smallest and largest position along each axis of every pixel of a scan
    after the A3 rotation R (3, 3, nA3) and, if ROT is given, the sample
    rotation ROT (3, 3). Returns (minima, maxima), each (3,), or None when
    numba is absent."""
    if not HAS_NUMBA:
        return None
    useRot = ROT is not None
    mins, maxs = _extents3DNumba(np.ascontiguousarray(R, dtype=np.float64),
                                 np.ascontiguousarray(ROT if useRot else np.eye(3), dtype=np.float64), useRot,
                                 np.ascontiguousarray(qTemp, dtype=np.float64))
    return mins.min(axis=0), maxs.max(axis=0)


@njit(cache=True, parallel=True)
def _bin3DNumba(R, ROT, useRot, qTemp, counts, normFlat, mask, monitor, raw,
                xE, invDx, nX, yE, invDy, nY, zE, invDz, nZ, nScatter):
    nA3 = counts.shape[0]
    P = qTemp.shape[1]
    N = nA3 * P
    B = nX * nY * nZ
    # pass 1: flat bin index of every pixel-step, -1 when masked or outside
    idx = np.empty(N, dtype=np.int64)
    for a in prange(nA3):
        r00 = R[0, 0, a]; r01 = R[0, 1, a]; r02 = R[0, 2, a]
        r10 = R[1, 0, a]; r11 = R[1, 1, a]; r12 = R[1, 2, a]
        r20 = R[2, 0, a]; r21 = R[2, 1, a]; r22 = R[2, 2, a]
        base = a * P
        for p in range(P):
            if mask[a, p]:
                idx[base + p] = -1
                continue
            x = qTemp[0, p]; y = qTemp[1, p]; z = qTemp[2, p]
            q0 = r00 * x + r01 * y + r02 * z
            q1 = r10 * x + r11 * y + r12 * z
            q2 = r20 * x + r21 * y + r22 * z
            if useRot:
                p0 = ROT[0, 0] * q0 + ROT[0, 1] * q1 + ROT[0, 2] * q2
                p1 = ROT[1, 0] * q0 + ROT[1, 1] * q1 + ROT[1, 2] * q2
                p2 = ROT[2, 0] * q0 + ROT[2, 1] * q1 + ROT[2, 2] * q2
            else:
                p0 = q0; p1 = q1; p2 = q2
            bx = _binIndex(p0, xE, invDx, nX)
            if bx < 0:
                idx[base + p] = -1
                continue
            by = _binIndex(p1, yE, invDy, nY)
            if by < 0:
                idx[base + p] = -1
                continue
            bz = _binIndex(p2, zE, invDz, nZ)
            if bz < 0:
                idx[base + p] = -1
                continue
            idx[base + p] = (bx * nY + by) * nZ + bz
    # pass 2: intensity, monitor, number of pixel-steps and variance per bin
    acc = np.zeros((4, B))
    slab = (B + nScatter - 1) // nScatter
    for t in prange(nScatter):
        lo = t * slab
        hi = min(lo + slab, B)
        for j in range(N):
            b = idx[j]
            if b < lo or b >= hi:
                continue
            a = j // P
            p = j - a * P
            c = counts[a, p]
            if raw:
                acc[0, b] += c
                acc[3, b] += abs(c)
            else:
                acc[0, b] += c / normFlat[p]
                acc[3, b] += abs(c) / (normFlat[p] * normFlat[p])
            acc[1, b] += monitor[a]
            acc[2, b] += 1.0
    return acc


def bin3D(R, ROT, qTemp, counts, normFlat, mask, monitor, raw, edges):
    """Rotate the pixels of a chunk of a scan and bin them on a uniform 3D
    grid. Returns four arrays shaped like the grid -- intensity (counts, or
    counts over normalization unless raw), monitor, number of pixel-steps and
    the variance of the intensity from counting statistics -- or None when
    numba is absent or the edges are not equally spaced.

    - R       : (3, 3, nA3) A3 rotation of the chunk
    - ROT     : (3, 3) sample rotation applied after it, or None
    - qTemp   : (3, P) A3-independent detector Q vectors
    - counts, mask : (nA3, P); mask True = excluded
    - normFlat : (P,) detector normalization
    - monitor : (nA3,)
    - edges   : three arrays of bin edges
    """
    if not HAS_NUMBA or not all(_isUniform(e) for e in edges):
        return None
    xE, yE, zE = [np.ascontiguousarray(e, dtype=np.float64) for e in edges]
    shape = (len(xE) - 1, len(yE) - 1, len(zE) - 1)
    useRot = ROT is not None
    try:
        from numba import get_num_threads
        threads = int(get_num_threads())
    except ImportError:  # pragma: no cover
        threads = 1
    acc = _bin3DNumba(np.ascontiguousarray(R, dtype=np.float64),
                      np.ascontiguousarray(ROT if useRot else np.eye(3), dtype=np.float64), useRot,
                      np.ascontiguousarray(qTemp, dtype=np.float64),
                      np.ascontiguousarray(counts), np.ascontiguousarray(normFlat, dtype=np.float64),
                      np.ascontiguousarray(mask, dtype=np.bool_), np.ascontiguousarray(monitor), bool(raw),
                      xE, 1.0 / (xE[1] - xE[0]), shape[0], yE, 1.0 / (yE[1] - yE[0]), shape[1],
                      zE, 1.0 / (zE[1] - zE[0]), shape[2], threads)
    return [acc[i].reshape(shape) for i in range(4)]


def _isUniform(edges, rtol=1e-9):
    """True if edges are (numerically) equally spaced -- the case for every
    binning DMCpy generates with np.arange."""
    edges = np.asarray(edges)
    if edges.ndim != 1 or edges.size < 3:
        return False
    d = np.diff(edges)
    if not np.all(d > 0):
        return False
    return bool(np.all(np.abs(d - d[0]) <= rtol * abs(d[0])))


def histogramUniform(sampleColumns, edges, weights):
    """Fast path for _tools.histogramdd with uniform bins in 1 or 2 dimensions.

    - sampleColumns : list of D coordinate arrays, each (N,)
    - edges         : list of D edge arrays
    - weights       : list of at most MAXWEIGHTS weight arrays, each (N,)

    Returns (histograms, counts) with histograms a list of len(weights) arrays
    shaped (nBins_0[, nBins_1]) and counts the per-bin sample count, or None if
    the fast path does not apply.
    """
    D = len(edges)
    W = len(weights)
    if D not in (1, 2) or W == 0 or W > MAXWEIGHTS or not HAS_NUMBA:
        return None
    if not all(_isUniform(e) for e in edges):
        return None

    nBins = [len(e) - 1 for e in edges]
    nThread = _threadCount(int(np.prod(nBins)), MAXWEIGHTS)
    # Pad the weight slots by repeating the first array -- no copy, and the
    # kernel never reads past index W-1. The dtype is deliberately left alone:
    # numba specialises per argument type and always accumulates in float64, so
    # coercing e.g. a float32 monitor array here would only buy a memcpy.
    wArr = [np.ascontiguousarray(w).ravel() for w in weights]
    w0, w1, w2, w3 = (wArr + [wArr[0]] * MAXWEIGHTS)[:MAXWEIGHTS]

    e0 = np.ascontiguousarray(edges[0], dtype=np.float64)
    x = np.ascontiguousarray(sampleColumns[0], dtype=np.float64)
    if D == 1:
        out = _histogram1DNumba(x, w0, w1, w2, w3, W,
                                e0, 1.0 / (e0[1] - e0[0]), nBins[0], nThread)
    else:
        e1 = np.ascontiguousarray(edges[1], dtype=np.float64)
        y = np.ascontiguousarray(sampleColumns[1], dtype=np.float64)
        out = _histogram2DNumba(x, y, w0, w1, w2, w3, W,
                                e0, 1.0 / (e0[1] - e0[0]), nBins[0],
                                e1, 1.0 / (e1[1] - e1[0]), nBins[1], nThread)

    histograms = [out[i].astype(np.asarray(weights[i]).dtype) for i in range(W)]
    return histograms, out[MAXWEIGHTS].astype(int)

def warmup():
    """Trigger JIT compilation on tiny inputs so the first real call doesn't
    pay the compile cost. Safe to call repeatedly. No-op if numba is absent.

    numba compiles one specialisation per argument-type combination, so the
    dummy arrays here must carry the dtypes a real DataFile does -- counts and
    normalization float64, monitor float32, mask bool. Warming with float64
    throughout compiles signatures that are never used again and leaves the
    real ones to be compiled inside the user's first cut.
    """
    if not HAS_NUMBA:
        return
    f8 = np.zeros(2, dtype=np.float64)
    f4 = np.zeros(1, dtype=np.float32)
    b1 = np.zeros(2, dtype=np.bool_)

    eye = np.zeros((3, 3, 1))
    eye[0, 0, 0] = eye[1, 1, 0] = eye[2, 2, 0] = 1.0
    _rotateTubeGatherNumba(eye, np.zeros((3, 2)), np.zeros((1, 2)),
                           np.zeros((1, 2), dtype=np.bool_), f4, f8,
                           np.zeros(3), np.array([1.0, 0.0, 0.0]),
                           np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]),
                           1.0, 1.0, -1.0, 1.0)

    M = np.zeros((3, 3, 1))
    M[0, 0, 0] = M[1, 1, 0] = M[2, 2, 0] = 1.0
    _rotateFilterGatherNumba(M, np.zeros((3, 2)), np.zeros((1, 2)),
                             np.zeros((1, 2), dtype=np.bool_), f4, f8,
                             0.0, 1.0)

    e = np.array([0.0, 1.0, 2.0])
    w4 = np.zeros(2, dtype=np.float32)
    # cut1D and cutQPlane both bin intensity (f8), monitor (f4) and
    # normalization (f8), with the unused fourth slot repeating the first.
    _histogram1DNumba(f8, f8, w4, f8, f8, 3, e, 1.0, 2, 1)
    _histogram2DNumba(f8, f8, f8, w4, f8, f8, 3, e, 1.0, 2, e, 1.0, 2, 1)
    _extents3DNumba(M, np.eye(3), False, np.zeros((3, 2)))
    _bin3DNumba(M, np.eye(3), False, np.zeros((3, 2)), np.zeros((1, 2)), np.ones(2),
                np.zeros((1, 2), dtype=np.bool_), f4, False, e, 1.0, 2, e, 1.0, 2, e, 1.0, 2, 1)
