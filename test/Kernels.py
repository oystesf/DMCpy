# SPDX-License-Identifier: MPL-2.0
"""Tests of the compiled kernels and of the single-crystal cuts built on them.

The references are numpy itself (np.histogramdd, a plain loop over the scan
through DataFile.q), never the functions under test. The first tests need no
data. The others need one single-crystal tutorial scan, looked for in
data/SC (where the tutorials expect it), in the folder named by the
environment variable DMCPY_TEST_DATA, and next to the repository; without it
they are skipped.
"""
import os
import numpy as np
from DMCpyZEBRA import _numba, _tools, UB

SCAN = 'dmc2022n012153.hdf'
_cache = {}


def dataFile(name=SCAN):
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (os.path.join('data', 'SC'), os.environ.get('DMCPY_TEST_DATA', ''),
                   os.path.join(here, '..', 'data', 'SC'),
                   os.path.join(here, '..', '..', 'DMCpy_tutorial_data', 'SC')):
        if folder and os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None


def skip(reason):
    try:
        import pytest
    except ImportError:
        return 'skipped'
    pytest.skip(reason)


def scan():
    """The tutorial scan, loaded once; None if it is not there."""
    if 'df' not in _cache:
        path = dataFile()
        _cache['df'] = None
        if path is not None:
            import contextlib
            import io
            from DMCpyZEBRA import DataFile
            with contextlib.redirect_stdout(io.StringIO()):
                _cache['df'] = DataFile.loadDataFile(path)
    return _cache['df']


def quiet(function, *args, **kwargs):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def bothWays(function):
    """Run with the compiled kernels and with the numpy fallback."""
    had = _numba.HAS_NUMBA
    results = []
    try:
        for flag in ([True, False] if had else [False]):
            _numba.HAS_NUMBA = flag
            results.append(function())
    finally:
        _numba.HAS_NUMBA = had
    return results


def close(a, b, rtol=1e-12):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.isnan(a), np.isnan(b)
    if a.shape != b.shape or not np.array_equal(na, nb):
        return False
    scale = np.abs(a[~na]).max() if (~na).any() else 1.0
    return bool(np.all(np.abs(a[~na] - b[~na]) <= rtol * max(scale, 1e-300)))


# ---------------------------------------------------------------- no data
def test_uniform_histogram_is_numpys_including_the_edges():
    rng = np.random.default_rng(1)
    edgesX = np.arange(-1.0, 1.0001, 0.05)
    edgesY = np.arange(0.0, 2.0001, 0.1)
    x = rng.uniform(-1.3, 1.3, 20000)
    y = rng.uniform(-0.3, 2.3, 20000)
    # points exactly on edges, on the last edge, outside, and not numbers
    x[:len(edgesX)] = edgesX
    y[:len(edgesY)] = edgesY
    x[len(edgesX)], y[len(edgesX)] = edgesX[-1], edgesY[-1]
    x[len(edgesX) + 1:60] = np.nan
    y[60:70] = np.nan
    weights = [rng.random(20000), rng.random(20000).astype(np.float32), rng.integers(0, 5, 20000).astype(float)]

    ok = np.isfinite(x) & np.isfinite(y)
    reference2 = [np.histogramdd(np.column_stack([x[ok], y[ok]]), bins=(edgesX, edgesY), weights=w[ok])[0] for w in weights]
    count2 = np.histogramdd(np.column_stack([x[ok], y[ok]]), bins=(edgesX, edgesY))[0]
    fine = np.isfinite(x)
    reference1 = np.histogram(x[fine], bins=edgesX, weights=weights[0][fine])[0]
    for got2, got1 in bothWays(lambda: (_tools.histogramdd([x, y], bins=(edgesX, edgesY), weights=weights, returnCounts=True),
                                        _tools.histogramdd(x.reshape(-1, 1), bins=[edgesX], weights=[weights[0]], returnCounts=True))):
        for g, r in zip(got2[:3], reference2):
            assert close(g, r, 1e-5 if g.dtype == np.float32 else 1e-12)
        assert np.array_equal(got2[3], count2)
        assert close(got1[0], reference1)
    # non-uniform edges take the general path and must agree as well
    uneven = np.array([-1.0, -0.5, -0.4, 0.3, 1.0])
    got = _tools.histogramdd(x[fine].reshape(-1, 1), bins=[uneven], weights=[weights[0][fine]])
    assert close(got[0], np.histogram(x[fine], bins=uneven, weights=weights[0][fine])[0])


def turns(angles):
    c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
    zero, one = np.zeros_like(c), np.ones_like(c)
    return np.array([[c, s, zero], [-s, c, zero], [zero, zero, one]])


def test_plane_kernel_is_the_plain_rotation_and_selection():
    rng = np.random.default_rng(2)
    nA3, P = 7, 500
    R = turns(np.linspace(10.0, 40.0, nA3))
    T = UB.rotationFromVector([0.2, -0.4, 0.3])
    M = np.einsum('ij,jka->ika', T, R)
    qTemp = rng.normal(size=(3, P))
    qTemp[0, ::50] = np.nan
    counts = rng.poisson(5.0, size=(nA3, P)).astype(float)
    mask = rng.random((nA3, P)) < 0.1
    monitor = rng.uniform(1e4, 2e4, nA3).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, P)
    translation, width = 0.1, 0.6

    q = np.einsum('ika,kp->iap', M, qTemp)                       # (3, nA3, P), the array the kernel avoids
    inside = (np.abs(q[2] - translation) < 0.5 * width) & ~mask
    expected = (q[0][inside], q[1][inside], counts[inside],
                np.broadcast_to(monitor[:, None], inside.shape)[inside], np.broadcast_to(norm[None], inside.shape)[inside])
    for got in bothWays(lambda: _numba.rotateFilterGather(M, qTemp, counts, mask, monitor, norm, translation, width)):
        assert all(np.allclose(g, e, rtol=1e-12, atol=1e-14) and g.shape == e.shape for g, e in zip(got, expected))


def test_tube_kernel_is_the_plain_rotation_and_selection():
    rng = np.random.default_rng(3)
    nA3, P = 6, 800
    R = turns(np.linspace(-20.0, 30.0, nA3))
    qTemp = rng.normal(scale=0.6, size=(3, P))
    qTemp[1, ::40] = np.nan
    counts = rng.poisson(5.0, size=(nA3, P)).astype(float)
    mask = rng.random((nA3, P)) < 0.1
    monitor = rng.uniform(1e4, 2e4, nA3).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, P)
    origin = np.array([0.1, -0.2, 0.05])
    d = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    u = np.cross(d, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    width, widthZ, margin, length = 0.5, 0.3, 0.05, 0.8

    rel = np.einsum('ika,kp->iap', R, qTemp) - origin.reshape(3, 1, 1)
    along, s, t = [np.tensordot(axis, rel, 1) for axis in (d, u, v)]
    inside = (along > -margin) & (along < length + margin) & ((2 * s / width) ** 2 + (2 * t / widthZ) ** 2 < 1.0) & ~mask
    expected = (along[inside], counts[inside], np.broadcast_to(monitor[:, None], inside.shape)[inside],
                np.broadcast_to(norm[None], inside.shape)[inside])
    assert inside.sum() > 50
    for got in bothWays(lambda: _numba.rotateTubeGather(R, qTemp, counts, mask, monitor, norm, origin, d, u, v,
                                                        width, widthZ, margin, length)):
        assert all(np.allclose(g, e, rtol=1e-12, atol=1e-14) and g.shape == e.shape for g, e in zip(got, expected))


# -------------------------------------------------------------- with data
def test_cut1D_does_not_depend_on_the_chunks_and_is_a_loop_over_the_scan():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataSet
    ds = DataSet.DataSet([df])
    P1, P2 = np.array([-0.60, -0.90, -0.02]), np.array([-0.30, -0.95, 0.02])
    kw = dict(rlu=False, stepSize=0.01, width=0.08, widthZ=0.05)
    results = bothWays(lambda: quiet(ds.cut1D, P1, P2, **kw))
    position, intensity, error = results[0]
    assert np.isfinite(intensity).sum() > 10
    for other in results[1:]:
        assert close(intensity, other[1], 1e-6) and close(error, other[2], 1e-6)
    _p, chunked, chunkedError = quiet(ds.cut1D, P1, P2, steps=37, **kw)
    assert close(intensity, chunked, 1e-6) and close(error, chunkedError, 1e-6)
    _p, flagged, _e = quiet(ds.cut1D, P1, P2, optimize=False, **kw)
    assert close(intensity, flagged, 1e-12)

    # the same cut from the Q of every pixel
    d = (P2 - P1) / np.linalg.norm(P2 - P1)
    u = np.cross(d, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    length = np.linalg.norm(P2 - P1)
    bins = np.arange(-0.005, length + 0.0051, 0.01)
    sums = np.zeros((4, len(bins) - 1))
    for i0 in range(0, len(df), 20):
        i1 = min(i0 + 20, len(df))
        rel = df.q[i0:i1] - P1.reshape(3, 1, 1, 1)
        along, s, t = [np.tensordot(axis, rel, 1) for axis in (d, u, v)]
        inside = (along > -0.01) & (along < length + 0.01) & ((s / 0.04) ** 2 + (t / 0.025) ** 2 < 1.0) & ~df.mask[i0:i1]
        columns = (df.counts[i0:i1][inside],
                   np.broadcast_to(np.asarray(df.monitor[i0:i1], dtype=float).reshape(-1, 1, 1), inside.shape)[inside],
                   np.broadcast_to(df.normalization, inside.shape)[inside], np.ones(int(inside.sum())))
        for k, w in enumerate(columns):
            sums[k] += np.histogram(along[inside], bins=bins, weights=w)[0]
    with np.errstate(all='ignore'):
        expected = sums[0] * sums[3] / (sums[1] * sums[2])
    expected[sums[3] == 0] = np.nan
    expected[sums[0] == 0] = np.nan
    assert close(intensity, expected, 1e-6)


def test_cut1D_leaves_out_masked_pixels_and_uses_both_widths():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataSet
    ds = DataSet.DataSet([df])
    P1, P2 = np.array([-0.60, -0.90, -0.02]), np.array([-0.30, -0.95, 0.02])
    kw = dict(rlu=False, stepSize=0.01, width=0.08)
    _p, wide, _e = quiet(ds.cut1D, P1, P2, widthZ=0.20, **kw)
    _p, narrow, _e = quiet(ds.cut1D, P1, P2, widthZ=0.02, **kw)
    assert not close(wide, narrow, 1e-6)
    kept = df.mask.copy()
    try:
        df.mask[:, 40:90, :] = True
        _p, masked, _e = quiet(ds.cut1D, P1, P2, widthZ=0.20, **kw)
    finally:
        df.mask = kept
    assert not close(wide, masked, 1e-6)


def test_cutQPlane_is_a_loop_over_the_scan():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataSet
    ds = DataSet.DataSet([df])
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    width = 0.2
    results = bothWays(lambda: quiet(ds.cutQPlane, points=points, width=width, dQx=0.03, dQy=0.03, steps=60, rlu=False))
    data, bins, rotation, translation = results[0]
    for other in results[1:]:
        assert all(close(a, b, 1e-6) for a, b in zip(data, other[0]))
    xBins, yBins = np.asarray(bins[0])[:, 0], np.asarray(bins[1])[0, :]
    sums = np.zeros((4, len(xBins) - 1, len(yBins) - 1))
    for i0 in range(0, len(df), 20):
        i1 = min(i0 + 20, len(df))
        q = np.einsum('ij,j...->i...', np.asarray(rotation), df.q[i0:i1])
        inside = (np.abs(q[2] - translation) < 0.5 * width) & ~df.mask[i0:i1]
        columns = (df.counts[i0:i1][inside],
                   np.broadcast_to(np.asarray(df.monitor[i0:i1], dtype=float).reshape(-1, 1, 1), inside.shape)[inside],
                   np.broadcast_to(df.normalization, inside.shape)[inside], np.ones(int(inside.sum())))
        for k, w in enumerate(columns):
            sums[k] += np.histogram2d(q[0][inside], q[1][inside], bins=(xBins, yBins), weights=w)[0]
    assert sums[3].sum() > 1e5
    for got, expected in zip(data, sums):
        assert close(got, expected, 1e-6)


def test_a_background_in_memory_is_subtracted_and_the_cache_follows():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataSet, DataFile
    fresh = quiet(DataFile.loadDataFile, dataFile())
    ds = DataSet.DataSet([fresh])
    before = float(fresh.counts.sum())
    rate = fresh.counts[0:10].mean(axis=0) / fresh.monitor[0:10].mean()
    monitor = np.asarray(fresh.monitor, dtype=float)
    ds.subtractBkgRange(0, 10)
    after = fresh.counts
    assert after.shape == fresh.countShape
    assert abs(float(after.sum()) - (before - monitor.sum() * float(rate.sum()))) < 1e-6 * before
    assert close(fresh.countsSliced(slice(5, 7)), after[5:7])


def test_geometry_setters_reach_q_and_keep_the_mask():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataFile
    fresh = quiet(DataFile.loadDataFile, dataFile())
    # the bad detector row of 2022 is masked at every step, not only the first
    assert fresh.mask[0, -2].all() and fresh.mask[len(fresh) // 2, -2].all() and fresh.mask[-1, -2].all()
    assert fresh.mask[:, np.asarray(fresh.normalization) <= 0].all()
    fresh.mask[:, 10:12, 100:110] = True
    masked = int(fresh.mask.sum())
    k, step, pixel = float(fresh.Ki), 10, (64, 600)
    q0 = fresh.q[step:step + 1][:, 0, pixel[0], pixel[1]].copy()
    fresh.twoThetaOffset = 0.5
    q1 = fresh.q[step:step + 1][:, 0, pixel[0], pixel[1]].copy()
    assert np.linalg.norm(q1 - q0) > 5e-3
    assert np.linalg.norm(q1 - UB.correctQ(q0, float(fresh.A3[step]), k, zero=0.5, radius=float(fresh.radius))) < 1e-6
    fresh.sampleOffsetZ = 0.003
    q2 = fresh.q[step:step + 1][:, 0, pixel[0], pixel[1]].copy()
    assert np.linalg.norm(q2 - UB.correctQ(q0, float(fresh.A3[step]), k, zero=0.5, dz=0.003, radius=float(fresh.radius))) < 1e-6
    assert int(fresh.mask.sum()) == masked


def test_binData3D_is_the_general_code_with_and_without_the_kernel():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataSet
    ds = DataSet.DataSet([df])
    for kw in (dict(rlu=False), dict(rlu=False, raw=True)):
        results = bothWays(lambda: quiet(ds.binData3D, 0.06, 0.06, 0.06, steps=60, **kw))
        if len(results) < 2:
            return skip('numba is not installed')
        (fast, fastBins, fastErrors), (slow, slowBins, slowErrors) = results
        assert np.isfinite(fast).sum() > 1000
        # the same numbers, bit for bit, and the same empty bins
        assert np.array_equal(np.isnan(fast), np.isnan(slow))
        assert np.array_equal(fast[np.isfinite(fast)], slow[np.isfinite(slow)])
        assert all(np.array_equal(a, b) for a, b in zip(fastBins, slowBins))
        assert close(fastErrors, slowErrors, 1e-12)
    # the errors are those of the counts: sqrt(sum C / eps^2) / sum m in one bin,
    # from a loop over the scan
    intensity, bins, errors = quiet(ds.binData3D, 0.06, 0.06, 0.06, steps=60, rlu=False)
    edges = [bins[0][:, 0, 0], bins[1][0, :, 0], bins[2][0, 0, :]]
    target = np.unravel_index(np.nanargmax(intensity), intensity.shape)
    sums = np.zeros(3)
    for i0 in range(0, len(df), 20):
        i1 = min(i0 + 20, len(df))
        q = df.q[i0:i1]
        inside = ~df.mask[i0:i1]
        for axis in range(3):
            inside &= (q[axis] >= edges[axis][target[axis]]) & (q[axis] < edges[axis][target[axis] + 1])
        c = df.counts[i0:i1][inside]
        eps = np.broadcast_to(df.normalization, inside.shape)[inside]
        sums += [np.sum(c / eps), np.sum(np.abs(c) / eps ** 2),
                 np.sum(np.broadcast_to(np.asarray(df.monitor[i0:i1], dtype=float).reshape(-1, 1, 1), inside.shape)[inside])]
    assert abs(intensity[target] - sums[0] / sums[2]) < 1e-6 * intensity[target]
    assert abs(errors[target] - np.sqrt(sums[1]) / sums[2]) < 1e-6 * errors[target]


def test_the_counts_are_read_as_h5py_reads_them():
    path = dataFile()
    if path is None:
        return skip('no single-crystal tutorial scan')
    import h5py
    from DMCpyZEBRA import DataFile
    from DMCpyZEBRA.FileStructure import HDFCounts
    with h5py.File(path, 'r') as f:
        plain = np.array(f.get(HDFCounts))
    fast = DataFile.readCounts(path)
    assert fast.dtype == plain.dtype and np.array_equal(fast, plain)


def test_Q_is_what_it_was_without_the_copies():
    df = scan()
    if df is None:
        return skip('no single-crystal tutorial scan')
    expected = np.repeat(np.linalg.norm(df.q[0], axis=0), df.countShape[0], axis=0)
    assert df.Q.shape == tuple(df.countShape) and np.array_equal(df.Q, expected)
    assert df.Q.base is not None                           # a view
    one = df.intensitySliced(5)
    assert one.shape == tuple(df.countShape[1:]) and np.array_equal(one, df.intensity[5], equal_nan=True)


def test_the_counts_cache_can_be_released_and_comes_back_the_same():
    path = dataFile()
    if path is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataFile, DataSet
    fresh = quiet(DataFile.loadDataFile, path)
    before = fresh.counts[7].copy()
    assert fresh._counts is not None
    DataSet.DataSet([fresh]).clearCache()
    assert fresh._counts is None
    assert np.array_equal(fresh.counts[7], before)


def test_a_data_file_can_be_copied_and_told_which_beam_model_to_use():
    path = dataFile()
    if path is None:
        return skip('no single-crystal tutorial scan')
    from DMCpyZEBRA import DataFile
    fresh = quiet(DataFile.loadDataFile, path)
    # the copy constructor used to stop on the 0-d detector position of a single-crystal file
    copy = quiet(DataFile.DataFile, fresh)
    assert copy.fileName == fresh.fileName and np.array_equal(np.asarray(copy.A3), np.asarray(fresh.A3))
    # the beam model belongs with the sample height, and the loader takes both
    follows = quiet(DataFile.loadDataFile, path, sampleOffsetZ=0.004, beamFollowsSample=True)
    fixed = quiet(DataFile.loadDataFile, path, sampleOffsetZ=0.004)
    assert follows.beamFollowsSample and not getattr(fixed, 'beamFollowsSample', False)
    assert not np.allclose(follows.q[5:6], fixed.q[5:6])


def test_dead_pixels_are_masked_in_powder_files_too():
    # the normalization of a powder file has a leading axis that of a
    # single-crystal file has not, and the mask was only set for the latter
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in ('data', os.environ.get('DMCPY_TEST_DATA', ''), os.path.join(here, '..', 'data'),
                   os.path.join(here, '..', '..', 'DMCpy_tutorial_data')):
        path = os.path.join(folder, 'dmc2021n000565.hdf') if folder else ''
        if path and os.path.exists(path):
            break
    else:
        return skip('no powder file dmc2021n000565.hdf')
    from DMCpyZEBRA import DataFile
    df = quiet(DataFile.loadDataFile, path)
    dead = np.asarray(df.normalization).reshape(df.mask.shape[1:]) <= 0
    assert dead.any(), 'this file was chosen because its calibration has dead pixels'
    assert df.mask[:, dead].all()
