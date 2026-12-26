# SPDX-License-Identifier: MPL-2.0
"""Tests of DMCpy.Integration against a forward model of the measurement.

The geometry is that of a real tutorial scan (pixel positions, A3 steps,
monitor, normalization); its counts are replaced, in memory only, by what a
known scattering density in Q would give. The forward model below is written
from the definition of what a pixel counts, not from the functions under test:

    C = m * eps * [ flat + rho(Q) k^2 dOmega ]

with rho(Q) the density in the sample frame, Q = R(A3) (k_f - k_i), and dOmega
the solid angle of the pixel. A Gaussian rho of total weight S (its integral
over d3Q) must then be returned as S L / k.

Without the tutorial data the tests that need it are skipped.
"""
import os
import numpy as np
import pytest

from DMCpyZEBRA import flatPanel


@pytest.fixture(autouse=True)
def detectorOfDMC(monkeypatch):
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)

from DMCpyZEBRA import Integration, UB

def _find(name):
    """data/SC, where the tutorials expect the data; the folder named by
    DMCPY_TEST_DATA; next to the repository."""
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (os.path.join('data', 'SC'), os.environ.get('DMCPY_TEST_DATA', ''),
                   os.path.join(here, '..', 'data', 'SC'),
                   os.path.join(here, '..', '..', 'DMCpy_tutorial_data', 'SC')):
        if folder and os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return ''


DATA = _find('dmc2022n012105.hdf')


def skip(reason='no tutorial scan dmc2022n012105.hdf (data/SC, DMCPY_TEST_DATA, or next to the repository)'):
    """Skipped, and counted as skipped: a test that returns without its data
    is reported as passed, and a run without any data is then all green."""
    try:
        import pytest
    except ImportError:
        return 'skipped'
    pytest.skip(reason)
_cache = {}


def scan():
    """The tutorial DataFile, loaded once; None if it is not there."""
    if 'df' not in _cache:
        _cache['df'] = None
        if os.path.exists(DATA):
            import contextlib
            import io
            from DMCpyZEBRA import DataFile
            with contextlib.redirect_stdout(io.StringIO()):
                _cache['df'] = DataFile.loadDataFile(DATA)
            _cache['mask'] = _cache['df'].mask.copy()
    return _cache['df']


def R3(a3):
    c, s = np.cos(np.deg2rad(a3)), np.sin(np.deg2rad(a3))
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def pixels(df):
    """Unit vector from the sample to every pixel and the solid angle of each,
    for a sample at the centre: a pixel is a patch of a vertical cylinder,
    (radius dphi) wide and dz high, seen at the elevation nu from a distance
    radius / cos nu."""
    position = np.asarray(df.pixelPosition, dtype=float)
    distance = np.linalg.norm(position, axis=0)
    radius = np.hypot(position[0], position[1])
    dphi = np.abs(np.gradient(np.arctan2(position[0], position[1]), axis=1))
    dz = np.abs(np.gradient(position[2], axis=0))
    return position / distance, radius * dphi * dz * (radius / distance) / distance ** 2


def qAt(df, a3, gamma, nu):
    """Sample-frame Q that is on the Ewald sphere at A3 = a3 and scatters to
    the in-plane angle gamma and the elevation nu (degrees)."""
    k = float(df.Ki)
    g, n = np.deg2rad(gamma), np.deg2rad(nu)
    kf = k * np.array([np.sin(g) * np.cos(n), np.cos(g) * np.cos(n), np.sin(n)])
    return R3(a3) @ (kf - np.array([0.0, k, 0.0]))


def frame(q):
    """Rows: unit vectors radial and transverse in the plane, and vertical."""
    radial = np.array([q[0], q[1], 0.0]) / np.hypot(q[0], q[1])
    return np.array([radial, [-radial[1], radial[0], 0.0], [0.0, 0.0, 1.0]])


def synthetic(df, blobs, flat=0.0):
    """Counts of the whole scan for Gaussian blobs [(q0, sigmas, total)] in Q
    on a flat background. sigmas are along the radial, transverse and vertical
    directions at q0 (1/AA); total is the integral of the blob over d3Q."""
    k = float(df.Ki)
    a3 = np.asarray(df.A3, dtype=float)
    direction, solid = pixels(df)
    lab = k * direction - np.array([0.0, k, 0.0]).reshape(3, 1, 1)
    y = np.full(df.countShape, float(flat))
    for q0, sigmas, total in blobs:
        q0, sigmas = np.asarray(q0, dtype=float), np.asarray(sigmas, dtype=float) * np.ones(3)
        norm = total / ((2.0 * np.pi) ** 1.5 * np.prod(sigmas))
        for i, angle in enumerate(a3):
            centre = R3(angle).T @ q0
            # the blob is nowhere near the sphere at this step
            if abs(np.linalg.norm(centre + np.array([0.0, k, 0.0])) - k) > 8.0 * sigmas.max():
                continue
            axes = frame(q0) @ R3(angle)                 # the blob's axes, in the laboratory frame
            along = np.einsum('ij,jrc->irc', axes, lab - centre.reshape(3, 1, 1))
            y[i] += norm * np.exp(-0.5 * ((along / sigmas.reshape(3, 1, 1)) ** 2).sum(axis=0)) * k ** 2 * solid
    # The normalization of a file is what vanadium left in each pixel:
    # efficiency times solid angle, relative to a pixel in the plane. The
    # efficiency alone is that over cos^3(nu).
    position = np.asarray(df.pixelPosition, dtype=float)
    cosNu = np.hypot(position[0], position[1]) / np.linalg.norm(position, axis=0)
    efficiency = np.asarray(df.normalization, dtype=float).reshape(df.countShape[1:]) / cosNu ** 3
    return y * efficiency[None] * np.asarray(df.monitor, dtype=float)[:, None, None]


def put(df, counts):
    df._counts = counts
    df.mask = _cache['mask'].copy()


def trueLorentz(gamma, nu):
    return 1.0 / (np.sin(np.deg2rad(gamma)) * np.cos(np.deg2rad(nu)))


METHODS = ('box', 'ellipsoid', 'profile', 'intArea', 'adaptive')


# ---------------------------------------------------------------------------

def test_prediction_agrees_with_the_Q_of_the_DataFile():
    df = scan()
    if df is None:
        return skip()
    rng = np.random.default_rng(3)
    k = float(df.Ki)
    try:
        for offset, follows in ((0.0, False), (0.004, False), (-0.003, True)):
            df.beamFollowsSample = follows
            df.sampleOffsetZ = offset
            for _ in range(20):
                step, row, column = int(rng.integers(len(df))), int(rng.integers(3, 125)), int(rng.integers(3, 1149))
                # DataFile's own Q of that pixel at that step is the reference
                q = np.asarray(df.q[step:step + 1])[:, 0, row, column]
                seen = Integration.predictReflection(df, np.eye(3), q)
                assert seen['reachable'] and seen['inScan'] and seen['onDetector']
                # A3 is single precision in the file: 8e-6 deg at 120 deg
                assert abs(seen['a3'] - float(df.A3[step])) < 2e-5
                assert seen['step'] == step
                assert abs(seen['row'] - row) < 2e-4 and abs(seen['column'] - column) < 2e-4
                kf = R3(df.A3[step]).T @ q + np.asarray(df.ki).reshape(3)
                assert abs(np.linalg.norm(kf) - k) < 1e-6
                assert abs(seen['gamma'] - np.rad2deg(np.arctan2(kf[0], kf[1]))) < 2e-5
                assert abs(seen['nu'] - np.rad2deg(np.arcsin(kf[2] / k))) < 2e-5
    finally:
        df.beamFollowsSample = False
        df.sampleOffsetZ = 0.0
        df.mask = _cache['mask'].copy()


def test_a3_is_taken_modulo_360_and_out_of_reach_is_said():
    df = scan()
    if df is None:
        return skip()
    original = np.array(df.A3, dtype=float)
    q = np.asarray(df.q[150:151])[:, 0, 60, 500]
    try:
        for turn in (-720.0, -360.0, 0.0, 360.0):
            df.A3 = original + turn
            # the same crystal direction is in the beam at the same step
            seen = Integration.predictReflection(df, np.eye(3), q)
            assert seen['step'] == 150 and abs(seen['a3'] - (original[150] + turn)) < 1e-4
    finally:
        df.A3 = original
    k = float(df.Ki)
    far = Integration.predictReflection(df, np.eye(3), [2.1 * k, 0.0, 0.0])
    assert far['a3'] is None and far['step'] is None and not far['reachable']
    # reachable, but at an A3 the scan does not contain
    other = Integration.predictReflection(df, np.eye(3), qAt(df, 250.0, 60.0, 0.0))
    assert other['reachable'] and not other['inScan'] and other['step'] is None
    assert abs((other['a3'] - 250.0 + 180.0) % 360.0 - 180.0) < 1e-6
    # in the scan, but above the detector
    above = Integration.predictReflection(df, np.eye(3), qAt(df, 100.0, 60.0, 12.0))
    assert above['inScan'] and not above['onDetector'] and above['row'] is None
    put(df, np.zeros(df.countShape))
    for method in METHODS:
        assert Integration.integrate([df], np.eye(3), [[2.1 * k, 0.0, 0.0], qAt(df, 250.0, 60.0, 0.0),
                                                       qAt(df, 100.0, 60.0, 12.0)], method=method) == []


def test_lorentz_factor_is_what_a_blob_swept_through_the_sphere_gives():
    """The numerical experiment: a narrow blob of known weight S, the whole
    scan summed with no region and no background, at several gamma and nu.
    Compared with the formula and with two that it could be mistaken for."""
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    weight = np.deg2rad(np.abs(np.gradient(np.asarray(df.A3, dtype=float))))
    # the efficiency alone: the normalization holds the solid angle as well
    position = np.asarray(df.pixelPosition, dtype=float)
    cosNu = np.hypot(position[0], position[1]) / np.linalg.norm(position, axis=0)
    efficiency = (np.asarray(df.normalization, dtype=float) / cosNu ** 3)[None]         * np.asarray(df.monitor, dtype=float)[:, None, None]
    live = efficiency > 0
    total, sigma = 0.5, 0.008
    print('    gamma    nu   measured  1/(sin g cos n)  ratio   1/sin g  ratio  1/sin 2th  ratio   integrate(box)/S L/k')
    worst = {'formula': 0.0, 'noNu': 0.0, 'twoTheta': 0.0, 'box': 0.0}
    for gamma in (20.0, 40.0, 75.0, 110.0, 130.0):
        for nu in (-5.0, 0.0, 2.5, 5.0):
            q0 = qAt(df, 95.0, gamma, nu)
            counts = synthetic(df, [(q0, sigma, total)])
            y = np.where(live, counts / np.where(live, efficiency, 1.0), 0.0)
            measured = float((y.sum(axis=(1, 2)) * weight).sum()) * k / total
            formula = trueLorentz(gamma, nu)
            noNu = 1.0 / np.sin(np.deg2rad(gamma))
            twoTheta = 1.0 / np.sqrt(1.0 - (np.cos(np.deg2rad(gamma)) * np.cos(np.deg2rad(nu))) ** 2)
            put(df, counts)
            box = Integration.integrate([df], np.eye(3), [q0], method='box')[0]
            assert abs(box['lorentz'] - formula) < 1e-9 * formula
            assert abs(float(Integration.lorentzFactor(gamma, nu)) - formula) < 1e-12 * formula
            boxRatio = box['intensity'] * k / total / formula
            print('    %5.1f  %5.1f  %9.5f  %9.5f      %7.5f  %7.5f  %7.5f  %7.5f  %7.5f   %7.5f'
                  % (gamma, nu, measured, formula, measured / formula, noNu, measured / noNu,
                     twoTheta, measured / twoTheta, boxRatio))
            worst['formula'] = max(worst['formula'], abs(measured / formula - 1.0))
            worst['noNu'] = max(worst['noNu'], abs(measured / noNu - 1.0))
            worst['twoTheta'] = max(worst['twoTheta'], abs(measured / twoTheta - 1.0))
            worst['box'] = max(worst['box'], abs(boxRatio - 1.0))
    print('    worst deviation: 1/(sin g cos n) %.2e, 1/sin g %.2e, 1/sin 2theta %.2e; integrate(box) %.2e'
          % (worst['formula'], worst['noNu'], worst['twoTheta'], worst['box']))
    assert worst['formula'] < 1e-3
    # What is left has two causes, neither of them the formula. The A3 of the
    # real scan are read back from the motor and jitter by 0.001 degrees,
    # which costs a sum over steps about 2e-4. On evenly spaced steps the rest
    # is the size of the blob (L varies over it): it grows as sigma^2.
    original = np.array(df.A3, dtype=float)
    small, large = [], []
    try:
        df.A3 = np.linspace(original.min(), original.max(), len(original))
        weight = np.deg2rad(np.abs(np.gradient(np.asarray(df.A3, dtype=float))))
        for width, kept in ((0.008, small), (0.016, large)):
            for gamma in (75.0, 130.0):
                counts = synthetic(df, [(qAt(df, 95.0, gamma, 0.0), width, total)])
                y = np.where(live, counts / np.where(live, efficiency, 1.0), 0.0)
                kept.append(float((y.sum(axis=(1, 2)) * weight).sum()) * k / total / trueLorentz(gamma, 0.0) - 1.0)
    finally:
        df.A3 = original
    print('    evenly spaced A3, deviation at gamma 75, 130: sigma 0.008 %.2e %.2e; sigma 0.016 %.2e %.2e'
          % (small[0], small[1], large[0], large[1]))
    assert all(3.0 < b / a < 5.0 for a, b in zip(small, large))
    assert small[0] < 1e-4


def test_every_method_returns_the_known_intensity_without_noise():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    cases = [(95.0, 97.0, -0.9, (0.012, 0.012, 0.012), 0.4),
             (70.0, 45.0, 3.0, (0.008, 0.008, 0.018), 0.25),
             (120.0, 125.0, -3.5, (0.010, 0.012, 0.016), 0.9),
             (100.0, 30.0, 1.0, (0.012, 0.008, 0.012), 0.1)]
    blobs = [(qAt(df, a3, gamma, nu), sigmas, total) for a3, gamma, nu, sigmas, total in cases]
    for flat in (0.0, 3.0e-5):
        put(df, synthetic(df, blobs, flat=flat))
        for method in METHODS:
            results = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method)
            assert len(results) == len(blobs)
            for result, (a3, gamma, nu, sigmas, total) in zip(results, cases):
                expected = total * trueLorentz(gamma, nu) / k
                assert abs(result['intensity'] / expected - 1.0) < 0.01, (method, gamma, result['intensity'], expected)
                assert abs(result['F2'] * k / total - 1.0) < 0.01
                assert abs(result['a3'] - a3) < 1e-6 and abs(result['gamma'] - gamma) < 1e-6
                # the adaptive window ends at four widths: the tail beyond is background to it
                assert abs(result['background'] - flat) < 0.02 * flat + (1e-6 if method == 'adaptive' else 1e-7)
                assert not result['edgeA3'] and not result['edgeDetector'] and result['masked'] == 0.0
                if method == 'profile':
                    # the blob is as thick along k_f as its three sigmas make
                    # it, and passes the sphere at k sin(gamma) cos(nu) per radian
                    g, n = np.deg2rad(gamma), np.deg2rad(nu)
                    kf = np.array([np.sin(g) * np.cos(n), np.cos(g) * np.cos(n), np.sin(n)])
                    thickness = np.linalg.norm((frame(qAt(df, a3, gamma, nu)) @ R3(a3) @ kf) * sigmas)
                    width = np.rad2deg(thickness * trueLorentz(gamma, nu) / k)
                    assert abs(result['centre'] - a3) < 0.02 and abs(result['width'] / width - 1.0) < 0.02


def test_every_method_is_right_within_its_error_with_poisson_noise():
    """Thirty blobs from strong to barely there, counted once: the pulls
    (measured - true) / sigma must scatter like a unit normal."""
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    rng = np.random.default_rng(11)
    cases, blobs = [], []
    for i, a3 in enumerate(np.linspace(62.0, 128.0, 6)):
        for j, gamma in enumerate((30.0, 52.0, 74.0, 96.0, 118.0)):
            nu = [-3.0, -1.0, 1.0, 3.0][(i + j) % 4]
            total = [0.0002, 0.001, 0.005, 0.03, 0.2][(i + 2 * j) % 5]
            cases.append((gamma, nu, total))
            blobs.append((qAt(df, a3, gamma, nu), (0.010, 0.010, 0.016), total))
    put(df, rng.poisson(synthetic(df, blobs, flat=3.0e-5)).astype(float))
    for method in METHODS:
        results = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method)
        assert len(results) == len(blobs)
        expected = np.array([total * trueLorentz(gamma, nu) / k for gamma, nu, total in cases])
        measured = np.array([r['intensity'] for r in results])
        sigma = np.array([r['sigma'] for r in results])
        good = np.array([not r['badFit'] for r in results])
        pull = (measured - expected) / sigma
        print('    %-9s %2d results: pulls mean %+.2f rms %.2f worst %.1f; median sigma/I %.3f; bad fits %d'
              % (method, good.sum(), pull[good].mean(), np.sqrt(np.mean(pull[good] ** 2)),
                 np.abs(pull[good]).max(), np.median(sigma[good] / expected[good]), (~good).sum()))
        assert good.sum() >= (28 if method == 'profile' else 30)
        assert np.abs(pull[good]).max() < 4.0
        assert 0.6 < np.sqrt(np.mean(pull[good] ** 2)) < 1.5
        assert abs(pull[good].mean()) < 0.6


def test_the_regions_are_the_ones_a_slow_loop_over_the_scan_selects():
    """Box and ellipsoid on the real counts, against sums written out pixel by
    pixel from DataFile's own Q, twoTheta and pixel positions. The region is
    tested, not the background: the background of the detector is off
    (detectorBackground=False), since the slow loop sums the raw counts and a
    map that varies from pixel to pixel moves the ellipsoid."""
    df = scan()
    if df is None:
        return skip()
    df._counts = None
    df.mask = _cache['mask'].copy()
    counts = np.asarray(df.counts)
    step, row, column = np.unravel_index(int(np.argmax(counts[:, 10:118, 10:1142])), (len(df), 108, 1132))
    row, column = row + 10, column + 10
    q0 = np.asarray(df.q[step:step + 1])[:, 0, row, column]
    a3 = np.asarray(df.A3, dtype=float)
    weight = np.deg2rad(np.abs(np.gradient(a3)))
    position = np.asarray(df.pixelPosition, dtype=float)
    cosNu = np.hypot(position[0], position[1]) / np.linalg.norm(position, axis=0)
    efficiency = np.asarray(df.normalization, dtype=float) / cosNu ** 3
    monitor = np.asarray(df.monitor, dtype=float)
    radii, shell = np.array([0.05, 0.04, 0.07]), 1.6
    axes = frame(q0)

    inside = outside = total = variance = ringVariance = 0.0
    nInside = nOutside = 0
    for i in range(max(step - 25, 0), min(step + 26, len(df))):
        q = np.asarray(df.q[i:i + 1])[:, 0]
        u = ((np.einsum('ij,jrc->irc', axes, q - q0.reshape(3, 1, 1)) / radii.reshape(3, 1, 1)) ** 2).sum(axis=0)
        usable = ~df.mask[i] & (efficiency > 0)
        y = np.where(usable, counts[i] / np.where(usable, efficiency * monitor[i], 1.0), 0.0)
        inner, ring = (u <= 1.0) & usable, (u > 1.0) & (u <= shell ** 2) & usable
        v = np.where(usable, counts[i] / np.where(usable, efficiency * monitor[i], 1.0) ** 2, 0.0)
        total += weight[i] * y[inner].sum()
        variance += weight[i] ** 2 * v[inner].sum()
        ringVariance += v[ring].sum()
        inside += weight[i] * inner.sum()
        outside += y[ring].sum()
        nInside += int(inner.sum())
        nOutside += int(ring.sum())
    slow = total - inside * outside / nOutside
    fast = Integration.integrate([df], np.eye(3), [q0], method='ellipsoid', radial=radii[0],
                                 transverse=radii[1], vertical=radii[2], shell=shell, detectorBackground=False,
                                 search=False)[0]
    print('    ellipsoid: slow loop %.6g (%d pixel-steps), integrate %.6g (%d)'
          % (slow, nInside, fast['intensity'], fast['count']))
    assert fast['count'] == nInside
    assert abs(fast['intensity'] - slow) < 1e-9 * abs(slow)
    assert abs(fast['background'] - outside / nOutside) < 1e-12
    assert abs(fast['sigma'] - np.sqrt(variance + inside ** 2 * ringVariance / nOutside ** 2)) < 1e-9 * fast['sigma']

    halfA3, halfTwoTheta, halfZ = 1.3, 2.0, 0.02
    twoTheta, height = np.asarray(df.twoTheta, dtype=float)[0], np.asarray(df.pixelPosition)[2, :, 0]
    kf = R3(a3[step]).T @ q0 + np.array([0.0, float(df.Ki), 0.0])
    columns = np.abs(twoTheta + np.rad2deg(np.arctan2(kf[0], kf[1]))) <= halfTwoTheta
    rows = np.abs(height - 0.8 * kf[2] / np.hypot(kf[0], kf[1])) <= halfZ
    slow, variance, used = 0.0, 0.0, 0
    for i in np.flatnonzero(np.abs(a3 - a3[step]) <= halfA3):
        usable = (~df.mask[i] & (efficiency > 0))[np.ix_(rows, columns)]
        window, scale = counts[i][np.ix_(rows, columns)], efficiency[np.ix_(rows, columns)] * monitor[i]
        slow += weight[i] * (window / scale)[usable].sum()
        variance += weight[i] ** 2 * (window / scale ** 2)[usable].sum()
        used += int(usable.sum())
    fast = Integration.integrate([df], np.eye(3), [q0], method='box', background=0, a3Width=halfA3,
                                 twoThetaWidth=halfTwoTheta, zWidth=halfZ, detectorBackground=False, search=False)[0]
    print('    box:       slow loop %.6g (%d pixel-steps), integrate %.6g (%d)'
          % (slow, used, fast['intensity'], fast['count']))
    assert fast['count'] == used
    assert abs(fast['intensity'] - slow) < 1e-9 * abs(slow)
    assert abs(fast['sigma'] - np.sqrt(variance)) < 1e-9 * fast['sigma']


def test_flags():
    df = scan()
    if df is None:
        return skip()
    a3 = np.asarray(df.A3, dtype=float)
    centre = qAt(df, 95.0, 80.0, 0.5)
    atStart = qAt(df, a3.min() + 0.5, 80.0, 0.5)
    atEnd = qAt(df, a3.max() - 0.3, 60.0, -1.0)
    atTop = qAt(df, 100.0, 60.0, 6.6)
    atSide = qAt(df, 110.0, 135.4, 0.0)
    blobs = [(q, 0.012, 0.3) for q in (centre, atStart, atEnd, atTop, atSide)]
    put(df, synthetic(df, blobs, flat=3.0e-5))
    for method in METHODS:
        results = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method)
        flags = [(r['edgeA3'], r['edgeDetector']) for r in results]
        assert flags == [(False, False), (True, False), (True, False), (False, True), (False, True)], (method, flags)
        assert all(r['masked'] == 0.0 for r in results[:3])

    # half of the detector masked, the boundary through the reflection
    seen = Integration.predictReflection(df, np.eye(3), centre)
    column = int(round(seen['column']))
    mask = _cache['mask'].copy()
    mask[:, :, column:] = True
    df.mask = mask
    for method in METHODS:
        result = Integration.integrate([df], np.eye(3), [centre], method=method)[0]
        assert 0.4 < result['masked'] < 0.6, (method, result['masked'])
    # one whole step of the scan masked: a box loses exactly that step
    mask = _cache['mask'].copy()
    mask[seen['step']] = True
    df.mask = mask
    box = Integration.integrate([df], np.eye(3), [centre], method='box')[0]
    whole = Integration.integrate([df], np.eye(3), [centre], method='box', background=0)[0]
    df.mask = _cache['mask'].copy()
    free = Integration.integrate([df], np.eye(3), [centre], method='box', background=0)[0]
    assert 0.0 < box['masked'] < 0.5 and whole['count'] < free['count']
    # `masked` is the share of the peak that was lost, not of the pixel-steps:
    # one step of twenty is 6 % of the window and far more of the peak
    lost = 1.0 - whole['intensity'] / free['intensity']
    assert lost > 2.0 * (1.0 - whole['count'] / float(free['count']))
    assert abs(whole['masked'] - lost) < 0.25 * lost, (whole['masked'], lost)
    assert whole['masked'] > Integration.MASKED_LIMIT
    assert Integration._measured([whole], True) == [] and Integration._measured([free], True) == [free]

    # a powder line: the (111) of aluminium at 2 pi sqrt(3) / 4.0495, which
    # this wavelength does not reach on the detector, so a shorter one is used
    original = float(df.Ki)
    try:
        df.Ki = 2.5
        length = 2.0 * np.pi * np.sqrt(3.0) / 4.0495
        gamma = np.rad2deg(2.0 * np.arcsin(length / (2.0 * 2.5)))
        onLine = Integration.integrate([df], np.eye(3), [qAt(df, 95.0, gamma, 0.0), qAt(df, 95.0, gamma - 5.0, 0.0)])
        assert 'aluminium' in onLine[0]['onRing'] and onLine[1]['onRing'] == ''
    finally:
        df.Ki = original


@pytest.mark.parametrize('method', METHODS)
def test_a_clean_spot_whose_region_reaches_masked_columns_four_and_a_half_sigma_away_lost_nothing(method):
    # the masked share is that of the spot, not of the pixel-steps of the region
    df = scan()
    if df is None:
        return skip()
    centre = qAt(df, 95.0, 80.0, 0.5)
    put(df, synthetic(df, [(centre, 0.012, 0.3)], flat=3.0e-5))
    df.mask = _cache['mask'].copy()
    free = Integration.integrate([df], np.eye(3), [centre], method=method)[0]
    edge = Integration.predictReflection(df, np.eye(3), qAt(df, 95.0, 80.0 + np.rad2deg(4.5 * 0.012 / float(df.Ki)), 0.5))
    first = int(np.ceil(edge['column']))
    assert free['masked'] == 0.0 and first < free['region']['columns'][1], (first, free['region'])
    mask = _cache['mask'].copy()
    mask[:, :, first:] = True
    df.mask = mask
    result = Integration.integrate([df], np.eye(3), [centre], method=method)[0]
    df.mask = _cache['mask'].copy()
    assert result['masked'] < Integration.MASKED_LIMIT and 'masked' not in Integration.flags(result), (method, result['masked'])
    assert abs(result['intensity'] - free['intensity']) < 0.01 * free['intensity'], (method, result['intensity'] / free['intensity'])


@pytest.mark.parametrize('method', METHODS)
def test_a_reflection_beside_a_strong_one_just_outside_its_peak_region_does_not_take_its_intensity(method):
    # the simulation's absent reflection 6.3 spot rms from a strong one: the ellipsoid took 45 % of it
    df = scan()
    if df is None:
        return skip()
    strong = qAt(df, 95.0, 80.0, 0.5)
    radial = np.array([strong[0], strong[1], 0.0]) / np.hypot(strong[0], strong[1])
    absent = strong - 1.05 * Integration.RADIAL * radial
    put(df, synthetic(df, [(strong, 0.010, 0.3)], flat=3.0e-5))
    df.mask = _cache['mask'].copy()
    results = Integration.integrate([df], np.eye(3), [absent, strong], method=method)
    there, it = [r for r in results if np.allclose(r['hkl'], absent)][0], [r for r in results if np.allclose(r['hkl'], strong)][0]
    assert abs(there['intensity']) < 0.01 * it['intensity'] or there['neighbour'] is not None, \
        (method, there['intensity'] / it['intensity'], Integration.flags(there))


def absentBesideStrong(**kwargs):
    """The probe case: an absent reflection 1.05 radial radii from a strong one along its radial direction, with the box."""
    df = scan()
    if df is None:
        return None
    strong = qAt(df, 95.0, 80.0, 0.5)
    radial = np.array([strong[0], strong[1], 0.0]) / np.hypot(strong[0], strong[1])
    absent = strong - 1.05 * Integration.RADIAL * radial
    put(df, synthetic(df, [(strong, 0.010, 0.3)], flat=3.0e-5))
    results = Integration.integrate([df], np.eye(3), [absent, strong], method='box', **kwargs)
    there, it = [r for r in results if np.allclose(r['hkl'], absent)][0], [r for r in results if np.allclose(r['hkl'], strong)][0]
    return df, absent, there, it


def test_the_box_of_a_reflection_beside_a_strong_one_gives_it_back_what_lies_nearer_it_and_says_its_own_share_there():
    # the strong one's share on the absent one's side of the plane half-way between them is
    # Phi(-3.15), 0.08 %: the box kept a third of it
    case = absentBesideStrong()
    if case is None:
        return skip()
    _df, _absent, there, it = case
    assert abs(there['intensity']) < 0.01 * it['intensity'], there['intensity'] / it['intensity']
    assert 0.0 < there['trimmed'] < 0.5 and it['trimmed'] < 0.5, (there['trimmed'], it['trimmed'])
    assert there['masked'] < Integration.MASKED_LIMIT, there['masked']


def test_the_rocking_curve_of_a_trimmed_box_is_what_the_box_summed():
    case = absentBesideStrong(search=False)
    if case is None:
        return skip()
    df, absent, there, it = case
    # the strong one is no reflection of the lattice: it is a neighbour as one asked with it (others), as the Integrate
    # tab passes its list
    a3, profile, sigma, window = Integration.rockingCurve(df, np.eye(3), absent, details=True, trim=True, others=[it['hkl']])
    assert there['trimmed'] > 0.0
    assert np.array_equal(np.asarray(there['curve']['used']), window['used'])
    np.testing.assert_allclose(np.asarray(there['curve']['y'], dtype=float), profile, rtol=1e-12, atol=1e-12 * np.abs(profile).max())


def besideStrong(method, apart, weak=0.01, strong=0.5, rms=0.015):
    """A weak blob and one 50 times stronger `apart` (1/AA) from it along its radial direction, both `rms` 1/AA, integrated
    with `method`: the stronger one's share on the weak one's side of the plane half-way between them is
    Phi(-apart / (2 rms)). Apart more than RADIAL: the stronger one's centre is outside the weak one's peak region.
    Returns the two results, the file and the stronger blob."""
    df = scan()
    if df is None:
        return None
    there = qAt(df, 95.0, 80.0, 0.5)
    radial = np.array([there[0], there[1], 0.0]) / np.hypot(there[0], there[1])
    here = there - apart * radial
    put(df, synthetic(df, [(here, rms, weak), (there, rms, strong)], flat=3.0e-5))
    results = Integration.integrate([df], np.eye(3), [here, there], method=method)
    return ([r for r in results if np.allclose(r['hkl'], here)][0], [r for r in results if np.allclose(r['hkl'], there)][0],
            df, (there, rms, strong))


def keptBox(df, result, blob, other):
    """Forward model: the share of `blob` (q0, rms, total) in the peak window of a box result (its steps within the A3 half
    width of its centre, its rows and columns), less the pixel-steps that lie in the window of `other` (a 'nearby' entry:
    a3, gamma, height; of the same half widths) and nearer that one, in the metric of the half widths, from the counts
    it alone gives, per efficiency and monitor, on the unmasked pixel-steps."""
    base = synthetic(df, [], flat=1.0)
    alone = np.where(base > 0, synthetic(df, [blob]) / np.where(base > 0, base, 1.0), 0.0)
    alone[np.asarray(df.mask, dtype=bool).reshape(alone.shape)] = 0.0
    geo = Integration._geometry(df)
    (a3, gamma, height), halves = result['region']['centre'], np.array(result['region']['halves'])
    rows, columns = result['region']['rows'], result['region']['columns']
    own = [(np.asarray(df.A3, dtype=float) - a3)[:, None, None], (geo['angle'][columns[0]:columns[1]] - gamma)[None, None, :],
           (geo['height'][rows[0]:rows[1]] - height)[None, :, None]]
    theirs = [own[0] - (other['a3'] - a3), own[1] - (other['gamma'] - gamma), own[2] - (other['height'] - height)]
    inside = (np.abs(theirs[0]) <= halves[0]) & (np.abs(theirs[1]) <= halves[1]) & (np.abs(theirs[2]) <= halves[2])
    nearer = sum((t / h) ** 2 for t, h in zip(theirs, halves)) < sum((o / h) ** 2 for o, h in zip(own, halves))
    keep = np.broadcast_to(np.abs(own[0]) <= halves[0], inside.shape) & ~(inside & nearer)
    return float(alone[:, rows[0]:rows[1], columns[0]:columns[1]][keep].sum() / alone.sum())


def inWindow(df, result, blob):
    """Forward model: the share of `blob` (q0, rms, total) in the peak window of a result of the box family (its steps
    within the A3 half width of its line's origin, its rows and columns), from the counts it alone gives, per efficiency
    and monitor, on the unmasked pixel-steps."""
    base = synthetic(df, [], flat=1.0)
    alone = np.where(base > 0, synthetic(df, [blob]) / np.where(base > 0, base, 1.0), 0.0)
    alone[np.asarray(df.mask, dtype=bool).reshape(alone.shape)] = 0.0
    a3 = np.asarray(df.A3, dtype=float)
    centre = result.get('lineOrigin', result['region']['centre'][0])
    half = result.get('window') or result['region']['halves'][0]
    rows, columns = result['region']['rows'], result['region']['columns']
    return float(alone[np.abs(a3 - centre) <= half][:, rows[0]:rows[1], columns[0]:columns[1]].sum() / alone.sum())


@pytest.mark.parametrize('method', METHODS)
def test_a_weak_reflection_with_half_a_percent_of_a_neighbour_fifty_times_stronger_in_its_peak_is_flagged_neighbour(method):
    # 0.5 % of the stronger one beyond the half-way plane is a quarter of the weak one: more
    # than its sigma. The box family's windows take in more of it than the half-way plane leaves
    pair = besideStrong(method, 2.0 * 2.576 * 0.015)
    if pair is None:
        return skip()
    weak, strong = pair[:2]
    assert weak['neighbour'] is not None and np.allclose(weak['neighbour'], strong['hkl']), \
        (method, weak['neighbour'], weak.get('trimmed'), weak['intensity'] / strong['intensity'])


@pytest.mark.parametrize('method', METHODS)
def test_a_weak_reflection_with_a_hundredth_of_a_percent_of_a_neighbour_fifty_times_stronger_beside_it_is_not(method):
    # 4.0 widths to the half-way plane, not 3.72, where what adaptive's window keeps of the stronger one was sigma
    # itself, 1.02, nor 3.82, where profile and intArea kept 0.767 and 0.763 of it, at the edge of x1.3
    pair = besideStrong(method, 2.0 * 4.0 * 0.015)
    if pair is None:
        return skip()
    weak, strong, df, blob = pair
    # 3.2e-5 of the stronger one beyond the half-way plane is a sixth of a percent of the weak one: below its sigma only
    # while I/sigma is below 600; the bound stays, since it comes from the rule
    assert 5.0 < weak['intensity'] / weak['sigma'] < 150.0, (method, weak['intensity'] / weak['sigma'])
    if method in ('ellipsoid', 'box'):
        # these give the neighbour's side away: what is left of it is below sigma
        assert weak['neighbour'] is None and abs(weak['intensity'] / strong['intensity'] - 0.02) < 0.002, \
            (method, weak['neighbour'], weak['intensity'] / strong['intensity'], weak.get('trimmed'))
    else:
        # profile, intArea and adaptive keep their whole window: the flag says whether what of the stronger one lies in it
        # (a forward model of its counts) times its intensity exceeds sigma
        left = inWindow(df, weak, blob) * strong['intensity']
        assert abs(np.log(left / weak['sigma'])) > np.log(1.3), (method, left / weak['sigma'])
        assert (weak['neighbour'] is not None) == (left > weak['sigma']), (method, left / weak['sigma'], weak['neighbour'])


def trimmedShare(own, other, rms, n=400000):
    """Forward model: the share of a round Gaussian spot of `rms` at `own` (in its ellipsoid of the radii, u <= 1) that
    lies in `other`'s ellipsoid and nearer that one (its u smaller), by drawing from the spot."""
    radii = np.array(Integration.defaultRadii(), dtype=float)
    p = np.asarray(own, dtype=float) + rms * np.random.default_rng(3).standard_normal((n, 3))
    u = ((((p - own) @ Integration._axes(np.asarray(own, dtype=float))) / radii) ** 2).sum(axis=1)
    t = ((((p - other) @ Integration._axes(np.asarray(other, dtype=float))) / radii) ** 2).sum(axis=1)
    return float(((u <= 1.0) & (t <= 1.0) & (t < u)).sum() / (u <= 1.0).sum())


def keptShare(own, other, rms, n=400000):
    """Forward model: the share of a round Gaussian spot of `rms` at `other` that lies in the peak `own`'s ellipsoid keeps
    (u <= 1, less what lies in `other`'s ellipsoid and nearer that one), by drawing from the spot."""
    radii = np.array(Integration.defaultRadii(), dtype=float)
    p = np.asarray(other, dtype=float) + rms * np.random.default_rng(4).standard_normal((n, 3))
    u = ((((p - own) @ Integration._axes(np.asarray(own, dtype=float))) / radii) ** 2).sum(axis=1)
    t = ((((p - other) @ Integration._axes(np.asarray(other, dtype=float))) / radii) ** 2).sum(axis=1)
    return float(((u <= 1.0) & ~((t <= 1.0) & (t < u))).sum() / n)


def test_an_ellipsoid_beside_another_one_radius_away_gives_away_the_share_of_its_measured_spot_and_is_flagged_trimmed():
    # 'trimmed' is treated as masked: the share of the spot as measured (the file's spot
    # covariance, from the strong whole spot here), not of the Gaussian of the radii, three times wider; a flag above
    # MASKED_LIMIT, with the consequences of masked
    df = scan()
    if df is None:
        return skip()
    a = qAt(df, 95.0, 80.0, 0.5)
    radial = np.array([a[0], a[1], 0.0]) / np.hypot(a[0], a[1])
    b, lone, rms = a + Integration.RADIAL * radial, qAt(df, 100.0, 60.0, -1.0), 0.02
    put(df, synthetic(df, [(a, rms, 0.3), (b, rms, 0.3), (lone, rms, 0.3)], flat=3.0e-5))
    results = Integration.integrate([df], np.eye(3), [a, b, lone], method='ellipsoid')
    r = [r for r in results if np.allclose(r['hkl'], a)][0]
    forward = trimmedShare(a, b, rms)
    assert forward > 2.0 * Integration.MASKED_LIMIT, forward
    assert 'trimmed' in Integration.flags(r) and abs(r['trimmed'] / forward - 1.0) < 0.2, (r['trimmed'], forward)
    assert r not in Integration._measured([r], True), Integration.flags(r)


def test_a_neighbouring_reflection_is_named():
    df = scan()
    if df is None:
        return skip()
    put(df, np.zeros(df.countShape))
    # a UB whose c* lies along the radial direction of the reflection that is
    # integrated: with c* = 0.05 1/AA the next (0 0 l) are inside the region,
    # with 0.5 they are not
    q0 = qAt(df, 95.0, 80.0, 0.0)
    radial, transverse, vertical = frame(q0)
    for spacing, expected in ((0.05, True), (0.5, False)):
        ub = np.column_stack([1.3 * transverse, 1.7 * vertical, spacing * radial])
        index = np.linalg.norm(q0) / spacing
        hkl = [0.0, 0.0, index]
        for method in METHODS:
            result = Integration.integrate([df], ub, [hkl], method=method, narrow=False)[0]
            if expected:
                assert result['neighbour'] is not None, method
                # the nearest lattice points along the line are the ones named
                assert abs(result['neighbour'][2] - index) < 1.0 + 1e-9 and result['neighbour'][:2] == [0.0, 0.0]
            else:
                assert result['neighbour'] is None, (method, result['neighbour'])
            # by default the window is drawn in until the neighbour is out of it
            result = Integration.integrate([df], ub, [hkl], method=method)[0]
            if method != 'ellipsoid':
                assert result['neighbour'] is None and result['narrowed'] == expected, (method, spacing, result['neighbour'])
            else:
                assert (result['neighbour'] is not None) == expected
    # two requested reflections that are not lattice points see each other by what of the other lies in the peak each keeps,
    # times its intensity, against sigma (the mass rule; on an empty file they were 'neighbour' by the centre rule only,
    # and by the mass rule an empty neighbour is none)
    b, rms = q0 + 0.03 * radial, 0.02
    put(df, synthetic(df, [(q0, rms, 0.3), (b, rms, 0.3)], flat=3.0e-5))
    pair = Integration.integrate([df], np.eye(3), [q0, b], method='ellipsoid')
    for r, s, own, other in ((pair[0], pair[1], q0, b), (pair[1], pair[0], b, q0)):
        left = keptShare(own, other, rms) * max(s['intensity'], 0.0)
        assert abs(np.log(left / r['sigma'])) > np.log(1.3), left / r['sigma']
        assert (r['neighbour'] is not None) == (left > r['sigma']), (r['neighbour'], left / r['sigma'])


def test_merge_is_the_weighted_mean_and_leaves_out_cut_measurements():
    def one(f2, sigma, name, **extra):
        row = {'hkl': [1.0, 1.0, 0.0], 'method': 'box', 'file': name, 'intensity': 2.0 * f2, 'sigma': 2.0 * sigma,
               'F2': f2, 'sigmaF2': sigma, 'lorentz': 2.0, 'edgeA3': False, 'edgeDetector': False, 'badFit': None}
        row.update(extra)
        return row
    rows = Integration.merge([one(10.0, 1.0, 'a'), one(13.0, 2.0, 'b'), one(40.0, 0.1, 'c', edgeA3=True),
                              one(float('nan'), float('nan'), 'd'),
                              dict(one(5.0, 1.0, 'a'), hkl=[0.0, 0.0, 6.0]),
                              dict(one(7.0, 1.0, 'a'), method='profile', badFit=True)])
    assert len(rows) == 3
    first = [r for r in rows if r['hkl'] == [1.0, 1.0, 0.0] and r['method'] == 'box'][0]
    mean = (10.0 / 1.0 + 13.0 / 4.0) / (1.0 + 0.25)
    assert first['files'] == ['a', 'b'] and first['count'] == 2 and not first['incomplete']
    assert abs(first['F2'] - mean) < 1e-12 and abs(first['sigmaF2'] - 1.0 / np.sqrt(1.25)) < 1e-12
    assert abs(first['intensity'] - 2.0 * mean) < 1e-12
    assert abs(first['scatter'] - np.std([10.0, 13.0], ddof=1)) < 1e-12
    assert abs(first['chi2'] - ((10.0 - mean) ** 2 / 1.0 + (13.0 - mean) ** 2 / 4.0)) < 1e-12
    single = [r for r in rows if r['hkl'] == [0.0, 0.0, 6.0]][0]
    assert single['F2'] == 5.0 and single['scatter'] is None and single['count'] == 1
    # the only measurement there is is kept, bad or cut, and says so
    assert [r for r in rows if r['method'] == 'profile'][0]['F2'] == 7.0
    cut = Integration.merge([one(40.0, 0.1, 'c', edgeDetector=True)])
    assert cut[0]['incomplete'] and cut[0]['F2'] == 40.0


def test_the_same_scan_twice_merges_to_itself():
    df = scan()
    if df is None:
        return skip()
    q0 = qAt(df, 95.0, 80.0, 0.5)
    put(df, synthetic(df, [(q0, 0.012, 0.3)], flat=3.0e-5))
    results = Integration.integrate([df, df], np.eye(3), [q0])
    assert [r['fileIndex'] for r in results] == [0, 1]
    merged = Integration.merge(results)
    assert len(merged) == 1 and merged[0]['count'] == 2
    assert abs(merged[0]['F2'] - results[0]['F2']) < 1e-12 * results[0]['F2']
    assert abs(merged[0]['sigmaF2'] - results[0]['sigmaF2'] / np.sqrt(2.0)) < 1e-12 * results[0]['sigmaF2']
    assert merged[0]['scatter'] < 1e-12 * results[0]['F2']
    # the peak list of DMCpy.UB is taken as it is; unindexed peaks are skipped
    peaks = [{'q': list(q0), 'hkl': list(q0)}, {'q': [1.0, 0.0, 0.0], 'hkl': None}]
    fromPeaks = Integration.integrate([df], np.eye(3), peaks)
    assert len(fromPeaks) == 1 and fromPeaks[0]['intensity'] == results[0]['intensity']


def test_visible_reflections_are_the_ones_that_can_be_integrated():
    df = scan()
    if df is None:
        return skip()
    put(df, np.zeros(df.countShape))
    ub = UB.rotationFromVector([0.2, -0.1, 0.7]) @ UB.bMatrix([11.1, 12.3, 13.4, 90.0, 90.0, 90.0])
    visible = Integration.visibleReflections([df], ub)
    everything = [hkl for hkl, _q in UB.allowedReflections(ub, 2.0 * float(df.Ki), most=10 ** 6)]
    integrated = Integration.integrate([df], ub, everything, method='ellipsoid')
    assert len(visible) > 5
    assert sorted(visible) == sorted(tuple(int(v) for v in r['hkl']) for r in integrated)
    # each of them really is on the sphere at a pixel of this scan
    k = float(df.Ki)
    for result in integrated:
        q = np.asarray(df.q[result['step']:result['step'] + 1])[:, 0, int(round(result['row'])), int(round(result['column']))]
        assert np.linalg.norm(q - ub @ np.array(result['hkl'])) < 0.02 * k


def test_the_rocking_curve_sums_to_the_intensity_of_the_box():
    df = scan()
    if df is None:
        return skip()
    blobs = [(qAt(df, 95.0, 80.0, 0.5), 0.012, 0.3), (qAt(df, 60.0, 40.0, -3.0), 0.015, 0.2)]
    put(df, synthetic(df, blobs, flat=3.0e-5))
    for q0, _sigmas, _total in blobs:
        box = Integration.integrate([df], np.eye(3), [q0], method='box')[0]
        assert not box['edgeA3']
        a3, profile, sigma, window = Integration.rockingCurve(df, np.eye(3), q0, details=True)
        assert abs(window['a3'] - box['a3']) < 1e-12 and len(a3) == len(profile) == len(sigma)
        # the background of the box, written out: a line through the mean
        # per pixel of the steps at the two ends
        x = a3 - window['a3']
        peak = np.abs(x) <= window['half']
        assert peak.any() and (x[~peak] < 0).any() and (x[~peak] > 0).any()
        slope, level = np.polyfit(x[~peak], (profile / window['used'])[~peak], 1)
        above = profile - window['used'] * (level + slope * x)
        total = float(np.sum((window['weight'] * above)[peak]))
        assert abs(total - box['intensity']) < 1e-9 * abs(box['intensity'])
        # the box's background is the level of its line at its own origin, the peak the search found (lineOrigin), and
        # the line here has its origin at the predicted A3: read at the box's origin (a trace gave 0.003 and
        # 0.005 degrees apart, the levels then 2e-7 apart, and equal to 1e-16 read there)
        assert abs(level + slope * (box['lineOrigin'] - window['a3']) - box['background']) < 1e-9 * abs(box['background'])
        # the steps of this scan are nearly equal, so it is the sum times the step
        step = np.deg2rad(np.mean(np.abs(np.diff(a3))))
        assert abs(step * above[peak].sum() - box['intensity']) < 1e-3 * abs(box['intensity'])
        # without a background the window is the peak part alone
        whole = Integration.integrate([df], np.eye(3), [q0], method='box', background=0)[0]
        a3, profile, sigma, window = Integration.rockingCurve(df, np.eye(3), q0, background=0, details=True)
        assert abs(float(window['weight'] @ profile) - whole['intensity']) < 1e-9 * abs(whole['intensity'])
        assert np.all(np.abs(a3 - window['a3']) <= window['half'])
        assert np.all(sigma >= 0) and len(Integration.rockingCurve(df, np.eye(3), q0)) == 3
    k = float(df.Ki)
    assert Integration.rockingCurve(df, np.eye(3), [2.1 * k, 0.0, 0.0]) is None
    assert Integration.rockingCurve(df, np.eye(3), qAt(df, 250.0, 60.0, 0.0)) is None


def exported(**extra):
    row = {'hkl': [1.0, 1.0, 0.0], 'method': 'box', 'file': 'a', 'intensity': 3.5, 'sigma': 0.25, 'F2': 1.75,
           'sigmaF2': 0.125, 'lorentz': 2.0, 'a3': 12.5, 'gamma': 30.0, 'nu': -1.5, 'q': [1.0, 0.5, 0.0],
           'edgeA3': False, 'edgeDetector': False, 'masked': 0.0, 'onRing': '', 'neighbour': None, 'badFit': None}
    row.update(extra)
    return row


def test_flags_and_the_text_table():
    import io
    rows = [exported(), exported(hkl=[0.0, 0.0, 6.0], edgeA3=True, masked=0.25, onRing='Al 111'),
            exported(hkl=[1.0 / 3.0, 1.0 / 3.0, 2.0], neighbour=[1.0, 0.0, 2.0], badFit=True),
            exported(hkl=[2.0, 0.0, 0.0], F2=float('nan'), sigmaF2=float('nan')),
            dict(exported(hkl=[0.0, 0.0, 2.0], incomplete=True), a3=None, gamma=None, nu=None)]
    assert Integration.flags(rows[0]) == []
    assert Integration.flags(rows[1]) == ['edgeA3', 'masked', 'onRing']
    assert Integration.flags(rows[2]) == ['neighbour', 'badFit']
    handle = io.StringIO()
    assert Integration.writeTable(handle, rows) == 4
    lines = handle.getvalue().splitlines()
    # the box can trim: its column trimmed is there, 0 where nothing was
    assert lines[0] == '# h k l F2 sigma(F2) I sigma(I) A3 gamma nu trimmed flags' and len(lines) == 5
    assert lines[1].split() == ['1', '1', '0', '1.75', '0.125', '3.5', '0.25', '12.5', '30', '-1.5', '0', '-']
    assert lines[2].split()[:3] == ['0', '0', '6'] and lines[2].split()[-1] == 'edgeA3,masked,onRing'
    assert lines[3].split()[:3] == ['0.3333', '0.3333', '2.0000'] and lines[3].split()[-1] == 'neighbour,badFit'
    assert lines[4].split()[7:] == ['nan', 'nan', 'nan', '0', 'incomplete']
    assert all(len(line.split()) == 12 for line in lines[1:])
    handle = io.StringIO()
    assert Integration.writeTable(handle, rows, skipFlagged=True) == 1
    assert len(handle.getvalue().splitlines()) == 2


@pytest.mark.parametrize('method', METHODS)
def test_the_text_table_has_the_column_trimmed_where_the_method_can_trim_whatever_was_trimmed(method):
    """The column trimmed neither appears nor vanishes with the data. It is there for the methods that give pixel-steps
    away (ellipsoid and box on DMC), 0 where nothing was given, the share where some was, and not there for profile,
    intArea and adaptive; the same for the rows of merge, which carry the largest share of the files they used."""
    import io
    trims = method in ('ellipsoid', 'box')
    for given in (None, 0.0, 0.015):
        rows = [exported(method=method, file=name, trimmed=given) for name in ('a', 'b')]
        if given is not None:
            rows[0]['trimmed'] = 0.5 * given
        for table in (rows, Integration.merge(rows)):
            handle = io.StringIO()
            assert Integration.writeTable(handle, table) == len(table)
            lines = handle.getvalue().splitlines()
            assert lines[0] == '# h k l F2 sigma(F2) I sigma(I) A3 gamma nu %sflags' % ('trimmed ' if trims else ''), \
                (method, given, lines[0])
            if trims:
                written = [float(line.split()[-2]) for line in lines[1:]]
                assert written == [round(r.get('trimmed') or 0.0, 6) for r in table] and written[-1] == (given or 0.0), \
                    (method, given, written)
            assert all(len(line.split()) == (12 if trims else 11) for line in lines[1:]), lines


def test_the_int_file_is_laid_out_as_the_files_fullprof_has_read():
    """The lines below are laid out as in .int files that DataRed wrote and
    FullProf read, one of nuclear reflections and, for satellites, a magnetic
    one; the numbers are made up."""
    import io

    def atAngle(twoTheta, wavelength):
        return [4.0 * np.pi * np.sin(np.deg2rad(0.5 * twoTheta)) / wavelength, 0.0, 0.0]
    rows = [exported(hkl=[0.0, 1.0, 0.0], F2=1234.5678, sigmaF2=123.4567, q=atAngle(7.50, 0.793)),
            exported(hkl=[1.0, 1.0, 1.0], F2=12345.6789, sigmaF2=987.6543, q=atAngle(16.00, 0.793)),
            exported(hkl=[1.0, 1.0, 0.5], F2=5.0, sigmaF2=1.0),
            exported(hkl=[2.0, 0.0, 0.0], F2=float('nan'), sigmaF2=float('nan'))]
    handle = io.StringIO()
    done = Integration.writeFullProf(handle, rows, 0.793, title='test', scale=1.0)
    assert (done['written'], done['leftOut'], done['scale'], done['vectors']) == (2, 1, 1.0, 0)
    lines = handle.getvalue().splitlines()
    assert lines[0].startswith('TITLE   test') and len(lines) == 5
    assert lines[1] == '(3i4,2F14.4,i5,4f8.2)'
    assert lines[2] == '  0.79300   0   0'
    # the reference has three more angles of the four-circle; they are zero here
    assert lines[3] == '   0   1   0     1234.5678      123.4567    1    7.50' + 3 * '    0.00'
    assert lines[4] == '   1   1   1    12345.6789      987.6543    1   16.00' + 3 * '    0.00'

    rows = [exported(hkl=[1.0, 1.0, 0.5], F2=1111.2222, sigmaF2=111.3333, q=atAngle(18.00, 1.178)),
            exported(hkl=[-2.0, 2.0, 0.5], F2=2222.3333, sigmaF2=222.4444, q=atAngle(21.50, 1.178)),
            exported(hkl=[1.0, 1.0, 0.0]), exported(hkl=[1.0, 1.0, 0.25])]
    handle = io.StringIO()
    done = Integration.writeFullProf(handle, rows, 1.178, propagation=[0.0, 0.0, 0.5], scale=1.0)
    assert done['written'] == 2 and done['leftOut'] == 2
    lines = handle.getvalue().splitlines()
    assert lines[1] == '(3i4,i5,2F14.4,i5,4f8.2)'
    assert lines[2] == '  1.17800   0   0'
    assert lines[3].startswith('     1  ! Number of Propagation vectors')
    assert lines[4] == '   1    0.0000    0.0000    0.5000'
    assert lines[5] == '   1   1   0    1     1111.2222      111.3333    1   18.00    0.00    0.00    0.00         0.00    1'
    assert lines[6] == '  -2   2   0    1     2222.3333      222.4444    1   21.50    0.00    0.00    0.00         0.00    1'
    # G - k is G' + k only when 2k is a lattice vector
    handle = io.StringIO()
    assert Integration.writeFullProf(handle, [exported(hkl=[1.0, 1.0, -0.5])], 1.178, propagation=[0.0, 0.0, 0.5])['written'] == 1
    assert handle.getvalue().splitlines()[5].startswith('   1   1  -1    1')
    # otherwise it is G with the number 2, and -k is listed as a second vector.
    # That is what FullProf itself does with it: run on such a file it places
    # "h k l 2" at |G - k| (checked with FullProf).
    third = [exported(hkl=[4.0 / 3.0, 1.0 / 3.0, 0.0]), exported(hkl=[2.0 / 3.0, -1.0 / 3.0, 0.0]),
             exported(hkl=[1.0, 1.0, 0.25])]
    handle = io.StringIO()
    done = Integration.writeFullProf(handle, third, 1.178, propagation=[1.0 / 3.0, 1.0 / 3.0, 0.0], scale=1.0)
    assert (done['written'], done['leftOut'], done['vectors']) == (2, 1, 2)
    lines = handle.getvalue().splitlines()
    assert lines[3].startswith('     2  ! Number of Propagation vectors')
    assert lines[4] == '   1    0.3333    0.3333    0.0000' and lines[5] == '   2   -0.3333   -0.3333    0.0000'
    assert lines[6].startswith('   1   0   0    1') and lines[7].startswith('   1   0   0    2')

    # the scale brings small numbers into the four decimals, and reads back
    small = [exported(F2=4.2156e-1, sigmaF2=8.5e-5), exported(hkl=[0.0, 0.0, 2.0], F2=3.5363e-5, sigmaF2=4.5732e-5)]
    handle = io.StringIO()
    done = Integration.writeFullProf(handle, small, 4.5153)
    assert done['scale'] == 1.0e5 and '100000' in handle.getvalue().splitlines()[0]
    for line, row in zip(handle.getvalue().splitlines()[3:], small):
        assert abs(float(line[12:26]) / done['scale'] - row['F2']) < 0.5e-4 / done['scale']
        assert abs(float(line[26:40]) / done['scale'] - row['sigmaF2']) < 0.5e-4 / done['scale']
    # rows of merge have neither q nor angles: 2theta then needs the UB
    merged = Integration.merge([exported()])
    try:
        Integration.writeFullProf(io.StringIO(), merged, 1.178)
        raise AssertionError('2theta was made up')
    except ValueError:
        pass
    handle = io.StringIO()
    Integration.writeFullProf(handle, merged, 1.178, ub=np.diag([0.5, 0.5, 1.0]))
    # |Q| = 0.5 sqrt(2) for (1 1 0)
    assert handle.getvalue().splitlines()[3][45:53] == '%8.2f' % np.rad2deg(
        2.0 * np.arcsin(0.5 * np.sqrt(2.0) * 1.178 / (4.0 * np.pi)))


if __name__ == '__main__':
    import time
    passed = failed = skipped = 0
    for name, function in sorted(globals().items()):
        if not name.startswith('test_') or not callable(function):
            continue
        start = time.time()
        try:
            outcome = function()
        except Exception as error:      # noqa: BLE001
            failed += 1
            print('FAIL  %s: %s %s' % (name, type(error).__name__, error))
            continue
        if outcome == 'skipped':
            skipped += 1
            print('skip  %s (no tutorial data)' % name)
        else:
            passed += 1
            print('pass  %s (%.1f s)' % (name, time.time() - start))
    print('%d passed, %d failed, %d skipped' % (passed, failed, skipped))


def test_solid_angle_puts_back_what_a_vanadium_normalization_removes():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    cases = [(95.0, 97.0, 0.0, (0.012, 0.012, 0.012), 0.4),
             (70.0, 45.0, 5.0, (0.008, 0.008, 0.012), 0.25),
             (120.0, 125.0, -5.5, (0.010, 0.012, 0.012), 0.9)]
    blobs = [(qAt(df, a3, gamma, nu), sigmas, total) for a3, gamma, nu, sigmas, total in cases]
    # synthetic() takes the normalization of the file for what a vanadium run
    # leaves in each pixel, efficiency times solid angle
    put(df, synthetic(df, blobs))
    pure = np.array(df.normalization, dtype=float)
    try:
        for method in ('box', 'ellipsoid'):
            on = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method)
            off = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method, solidAngle=False)
            for a, b, (a3, gamma, nu, sigmas, total) in zip(on, off, cases):
                expected = total * trueLorentz(gamma, nu) / k
                assert abs(a['intensity'] / expected - 1.0) < 0.002, (method, nu, a['intensity'], expected)
                excess = 1.0 / np.cos(np.deg2rad(nu)) ** 3
                assert abs(b['intensity'] / expected / excess - 1.0) < 0.002, (method, nu)
            print('    %-9s nu 0, 5, -5.5 deg: off/true = %s, on/true = %s'
                  % (method, ' '.join('%.4f' % (b['intensity'] * k / (c[4] * trueLorentz(c[1], c[2]))) for b, c in zip(off, cases)),
                     ' '.join('%.4f' % (a['intensity'] * k / (c[4] * trueLorentz(c[1], c[2]))) for a, c in zip(on, cases))))
    finally:
        df.normalization = pure


def test_a_cut_background_end_does_not_disqualify_a_whole_peak():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    a3 = np.asarray(df.A3, dtype=float)
    # at three places on the detector, so that none sits in another's window
    cases = [(a3.max() - 1.8, 80.0, False), (a3.max() - 0.3, 50.0, True), (a3.min() + 1.8, 110.0, False)]
    blobs = [(qAt(df, angle, gamma, 0.5), 0.010, 0.3) for angle, gamma, _cut in cases]
    put(df, synthetic(df, blobs, flat=3.0e-5))
    for method in ('box', 'intArea'):
        results = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method)
        for result, (angle, gamma, cut) in zip(results, cases):
            assert result['edgeA3'] == cut, (method, angle, result['edgeA3'])
            if not cut:
                # the window reaches past the scan, the peak does not
                assert result['edgeBackground']
                expected = 0.3 * trueLorentz(gamma, 0.5) / k
                assert abs(result['intensity'] / expected - 1.0) < 0.01, (method, angle)
                assert Integration._measured([result], True) == [result]
            else:
                assert Integration._measured([result], True) == []


def test_a_reflection_split_between_two_scans_gets_no_number():
    df = scan()
    if df is None:
        return skip()
    a3 = np.asarray(df.A3, dtype=float)
    blobs = [(qAt(df, a3.max(), 80.0, 0.5), 0.010, 0.3), (qAt(df, 100.0, 60.0, 0.5), 0.010, 0.2)]
    put(df, synthetic(df, blobs))
    results = Integration.integrate([df, df], np.eye(3), [b[0] for b in blobs])
    rows = Integration.merge(results)
    split = [row for row in rows if row['split']]
    whole = [row for row in rows if not row['split']]
    assert len(split) == 1 and len(whole) == 1
    assert np.isnan(split[0]['F2']) and split[0]['incomplete'] and 'split' in Integration.flags(split[0])
    assert np.isfinite(whole[0]['F2']) and whole[0]['count'] == 2
    # one cut measurement alone keeps its number and its flag
    alone = Integration.merge(Integration.integrate([df], np.eye(3), [blobs[0][0]]))[0]
    assert np.isfinite(alone['F2']) and alone['incomplete'] and not alone['split']


class Wrapped(object):
    """A DataFile whose A3 is read modulo 360."""

    def __init__(self, df, shift):
        self._df, self._shift = df, shift

    def __getattr__(self, name):
        return getattr(self._df, name)

    @property
    def A3(self):
        return (np.asarray(self._df.A3, dtype=float) + self._shift) % 360.0


def test_a_scan_through_360_degrees_is_one_continuous_scan():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    a3 = np.asarray(df.A3, dtype=float)
    shift = 360.0 - a3[len(a3) // 2]                     # the wrap falls in the middle of the scan
    wrapped = Wrapped(df, shift)
    assert wrapped.A3.max() - wrapped.A3.min() > 300.0
    middle = a3[len(a3) // 2] + 0.5
    blob = (qAt(df, middle, 80.0, 0.5), 0.010, 0.3)
    put(df, synthetic(df, [blob]))
    plain = Integration.integrate([df], np.eye(3), [blob[0]])[0]
    # the same counts, labelled with the wrapped angles: the reflection is the
    # one that is turned by the shift
    turned = UB.rotationA3(shift) @ blob[0]
    through = Integration.integrate([wrapped], np.eye(3), [turned])[0]
    expected = 0.3 * trueLorentz(80.0, 0.5) / k
    assert abs(plain['intensity'] / expected - 1.0) < 0.01
    assert abs(through['intensity'] / plain['intensity'] - 1.0) < 1e-6, (through['intensity'], plain['intensity'])
    assert not through['edgeA3']


class Masked(object):
    """A DataFile with one frame masked, as the loader masks a frame whose angle is off the scan; wrong=True also stores
    that frame's A3 as the start of the scan, a number stores that A3."""

    def __init__(self, df, bad, wrong):
        self._df, self._bad, self._wrong = df, bad, wrong

    def __getattr__(self, name):
        return getattr(self._df, name)

    @property
    def A3(self):
        a3 = np.array(self._df.A3, dtype=float)
        if self._wrong is True:
            a3[self._bad] = a3[0]
        elif self._wrong is not False:
            a3[self._bad] = float(self._wrong)
        return a3

    @property
    def frameMask(self):
        frames = np.zeros(len(np.asarray(self._df.A3).reshape(-1)), dtype=bool)
        frames[self._bad] = True
        return frames

    @property
    def mask(self):
        mask = np.array(self._df.mask)
        mask[self._bad] = True
        return mask


def test_a_masked_frame_whose_A3_is_out_of_sequence_takes_the_A3_it_should_have():
    """The step and the weight of each frame came from the A3 of every frame, masked or not, so that one frame stored
    with the angle of the start of the scan made the step and the weights beside it wrong. It now takes the A3 the
    other frames say it should have, with a warning that names it, and the scan integrates as the same scan with that
    A3 stored, which is the true one within the jitter of the steps."""
    df = scan()
    if df is None:
        return skip()
    a3 = np.asarray(df.A3, dtype=float)
    bad = len(a3) // 2
    blob = (qAt(df, a3[bad], 80.0, 0.5), 0.010, 0.3)
    put(df, synthetic(df, [blob], flat=0.2))
    wrong = Masked(df, bad, True)
    geo = Integration._geometry(wrong)
    step = float(np.median(np.abs(np.diff(a3))))
    assert abs(geo['step'] - step) < 1e-9 and abs(geo['a3'][bad] - a3[bad]) < 0.05 * step, (geo['step'], step, geo['a3'][bad])
    right = Masked(df, bad, float(geo['a3'][bad]))
    want = Integration._geometry(right)
    assert np.allclose(geo['a3'], want['a3'], rtol=0, atol=1e-12) \
        and np.allclose(geo['weight'], want['weight'], rtol=0, atol=1e-15)
    for method in ('box', 'profile'):
        with pytest.warns(UserWarning, match='frame %d .*out of sequence' % bad):
            got = Integration.integrate([wrong], np.eye(3), [blob[0]], method=method)[0]
        ref = Integration.integrate([right], np.eye(3), [blob[0]], method=method)[0]
        assert np.isclose(got['intensity'], ref['intensity'], rtol=1e-9) and np.isclose(got['sigma'], ref['sigma'], rtol=1e-9), \
            (method, got['intensity'], ref['intensity'], got['sigma'], ref['sigma'])


class Part(object):
    """Some of the steps of a DataFile, as a scan of its own."""

    def __init__(self, df, steps, name):
        self._df, self._steps, self.fileName = df, steps, name

    def __getattr__(self, name):
        return getattr(self._df, name)

    @property
    def A3(self):
        return np.asarray(self._df.A3, dtype=float)[self._steps]

    @property
    def counts(self):
        return np.asarray(self._df.counts)[self._steps]

    @property
    def monitor(self):
        return np.asarray(self._df.monitor)[self._steps]

    @property
    def mask(self):
        return np.asarray(self._df.mask)[self._steps]


def test_a_reflection_at_the_joint_of_two_scans_is_integrated_over_both():
    df = scan()
    if df is None:
        return skip()
    a3 = np.asarray(df.A3, dtype=float)
    joint = len(a3) // 2
    blobs = [(qAt(df, a3[joint] + 0.05, 80.0, 0.5), 0.010, 0.3), (qAt(df, a3[joint] - 12.0, 60.0, 0.5), 0.010, 0.2)]
    put(df, synthetic(df, blobs, flat=3.0e-5))
    # two scans that share the step at the joint, as consecutive scans do
    parts = [Part(df, slice(0, joint + 1), 'first'), Part(df, slice(joint, len(a3)), 'second')]
    for method in ('box', 'ellipsoid', 'intArea'):
        whole = Integration.integrate([df], np.eye(3), [b[0] for b in blobs], method=method)
        results = Integration.integrate(parts, np.eye(3), [b[0] for b in blobs], method=method)
        stitched = [r for r in results if r.get('stitched')]
        assert len(stitched) == 1 and stitched[0]['file'] == 'first + second'
        assert abs(stitched[0]['intensity'] / whole[0]['intensity'] - 1.0) < 1e-9, method
        assert abs(stitched[0]['sigma'] / whole[0]['sigma'] - 1.0) < 1e-9
        rows = Integration.merge(results)
        atJoint = [row for row in rows if np.allclose(row['hkl'], blobs[0][0])][0]
        assert not atJoint['split'] and not atJoint['incomplete'] and atJoint['files'] == ['first + second']
        assert abs(atJoint['intensity'] / whole[0]['intensity'] - 1.0) < 1e-9
        # without stitching the same reflection gets no number
        apart = Integration.merge(Integration.integrate(parts, np.eye(3), [blobs[0][0]], method=method, stitch=False))
        assert apart[0]['split'] and np.isnan(apart[0]['F2'])


def test_satellites_are_among_the_reflections_the_scans_reach():
    df = scan()
    if df is None:
        return skip()
    ub = UB.rotationFromVector([0.2, 0.1, 0.4]) @ UB.bMatrix([7.14, 7.14, 18.05, 90.0, 90.0, 120.0])
    vector = [1.0 / 3.0, 1.0 / 3.0, 0.0]
    lattice = Integration.visibleReflections([df], ub)
    both = Integration.visibleReflections([df], ub, propagation=vector)
    assert both[:len(lattice)] == lattice and len(both) > len(lattice)
    for hkl in both[len(lattice):]:
        parent = [np.asarray(hkl) - sign * np.asarray(vector) for sign in (1.0, -1.0)]
        assert any(np.abs(p - np.round(p)).max() < 1e-9 for p in parent)
        seen = Integration.predictReflection(df, ub, hkl)
        assert seen['inScan'] and seen['onDetector']
    # k = (0 0 1/2): G - k is another G + k, and nothing is listed twice
    half = Integration.visibleReflections([df], ub, propagation=[0.0, 0.0, 0.5])
    assert len(set(half)) == len(half)


def test_a_reflection_that_is_not_there_is_zero_within_its_error():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    rng = np.random.default_rng(11)
    strong = [(95.0 + 4.0 * i, 40.0 + 9.0 * i, 0.5) for i in range(6)]
    absent = [(72.0 + 4.0 * i, 55.0 + 9.0 * i, -0.8) for i in range(8)]
    weak = [(120.0, 70.0, 1.5, 0.002), (124.0, 95.0, -1.5, 0.003)]
    blobs = [(qAt(df, a3, gamma, nu), 0.010, 0.2) for a3, gamma, nu in strong]
    blobs += [(qAt(df, a3, gamma, nu), 0.010, total) for a3, gamma, nu, total in weak]
    put(df, rng.poisson(synthetic(df, blobs, flat=3.0e-5)).astype(float))
    nowhere = [qAt(df, a3, gamma, nu) for a3, gamma, nu in absent]
    for method in ('profile', 'intArea'):
        results = Integration.integrate([df], np.eye(3), [b[0] for b in blobs] + nowhere, method=method)
        found, missing = results[:len(blobs)], results[len(blobs):]
        box = Integration.integrate([df], np.eye(3), nowhere, method='box')
        assert all(not r['badFit'] for r in found[:len(strong)])
        pulls = []
        for r, b in zip(missing, box):
            # a sane number with a sane error, not 137 +- 7239
            assert np.isfinite(r['intensity']) and np.isfinite(r['sigma']) and not r['badFit'], (method, r)
            assert r['sigma'] < 5.0 * b['sigma'], (method, r['sigma'], b['sigma'])
            pulls.append(r['intensity'] / r['sigma'])
        assert np.sqrt(np.mean(np.square(pulls))) < 2.0 and abs(np.mean(pulls)) < 1.2, (method, pulls)
        for r, (a3, gamma, nu, total) in zip(found[len(strong):], weak):
            expected = total * trueLorentz(gamma, nu) / k
            assert abs(r['intensity'] - expected) < 4.0 * r['sigma'], (method, r['intensity'], expected, r['sigma'])


def test_a_window_as_wide_as_the_strong_reflections_are():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    cases = [(95.0 + 4.0 * i, 40.0 + 9.0 * i, 0.5, 0.2) for i in range(6)]
    cases += [(120.0, 70.0, 1.5, 0.002), (124.0, 95.0, -1.5, 0.003), (110.0, 50.0, 2.5, 0.001)]
    cases += [(72.0 + 4.0 * i, 55.0 + 9.0 * i, -0.8, 0.0) for i in range(8)]
    q = [qAt(df, a3, gamma, nu) for a3, gamma, nu, total in cases]
    model = synthetic(df, [(qi, 0.010, c[3]) for qi, c in zip(q, cases) if c[3] > 0], flat=3.0e-5)
    pulls, gain = [], []
    for seed in (5, 6, 7):
        put(df, np.random.default_rng(seed).poisson(model).astype(float))
        adaptive = Integration.integrate([df], np.eye(3), q, method='adaptive')
        box = Integration.integrate([df], np.eye(3), q, method='box')
        for a, b, (a3, gamma, nu, total) in zip(adaptive, box, cases):
            expected = total * trueLorentz(gamma, nu) / k
            assert a['badFit'] is None and a['window'] > 0 and a['sigma'] <= 1.0001 * b['sigma']
            pulls.append((a['intensity'] - expected) / a['sigma'])
            if total < 0.01:
                gain.append(b['sigma'] / a['sigma'])
            else:
                assert abs(a['intensity'] / expected - 1.0) < 0.01
    # unbiased, with an honest error, and a smaller one where it matters
    assert abs(np.mean(pulls)) < 0.4 and 0.7 < np.sqrt(np.mean(np.square(pulls))) < 1.3, \
        (np.mean(pulls), np.sqrt(np.mean(np.square(pulls))))
    assert np.median(gain) > 1.25, np.median(gain)
    # with no reflection to take a width from it is the box
    put(df, np.random.default_rng(8).poisson(model).astype(float))
    for a, b in zip(Integration.integrate([df], np.eye(3), q[9:], method='adaptive'),
                    Integration.integrate([df], np.eye(3), q[9:], method='box')):
        assert a['intensity'] == b['intensity'] and a['sigma'] == b['sigma']


def test_fullprof_export_with_two_propagation_vectors():
    import tempfile
    d = 0.085
    arms = [[1 / 3, 1 / 3, d], [1 / 3, 1 / 3, -d]]
    hkls = [[1 / 3, 1 / 3, d], [2 / 3, 2 / 3, -d], [1 / 3, 1 / 3, -d], [4 / 3, 1 / 3, d], [1, 1, 0]]
    rows = [{'hkl': h, 'F2': 10.0 + i, 'sigmaF2': 1.0, 'intensity': 1.0, 'sigma': 0.1, 'gamma': 30.0 + i, 'nu': 0.0}
            for i, h in enumerate(hkls)]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'two.int')
        done = Integration.writeFullProf(path, rows, 2.46, propagation=arms)
        text = open(path).read().splitlines()
    # (1/3 1/3 d) = 0 + k1; (2/3 2/3 -d) = (1 1 0) - k1; (1/3 1/3 -d) = 0 + k2; (4/3 1/3 d) = (1 0 0) + k1
    assert done['written'] == 4 and done['leftOut'] == 1 and done['vectors'] == 3, done
    assert np.allclose(done['listed'], [arms[0], [-v for v in arms[0]], arms[1]])
    assert text[3].split()[0] == '3'
    listed = [[float(v) for v in line.split()[1:4]] for line in text[4:7]]
    assert np.allclose(listed, done['listed'], atol=1e-4)
    body = [line.split()[:4] for line in text[7:]]
    assert body == [['0', '0', '0', '1'], ['1', '1', '0', '2'], ['0', '0', '0', '3'], ['1', '0', '0', '1']], body


def test_a_series_through_a_transition():
    # One reflection that dies with temperature and one that does not, in four
    # "files": the same scan with other counts and another temperature.
    import copy
    import tempfile
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    temperatures = [1.5, 20.0, 40.0, 60.0]
    order = [1.0, 0.6, 0.05, 0.0]                         # the magnetic one, relative
    places = [(95.0, 60.0, 0.5), (120.0, 100.0, -1.0)]    # A3, gamma, nu: magnetic, nuclear
    q = [qAt(df, *place) for place in places]
    totals = (0.02, 0.2)
    files = []
    for index, (temperature, m) in enumerate(zip(temperatures[::-1], order[::-1])):   # not in order of T
        one = copy.copy(df)
        blobs = [(q[1], 0.010, totals[1])] + ([(q[0], 0.010, totals[0] * m)] if m else [])
        one._counts = np.random.default_rng(40 + index).poisson(synthetic(df, blobs, flat=3.0e-5)).astype(float)
        one.mask = _cache['mask'].copy()
        one.temperature = np.array([temperature])
        one.fileName = 'T%g.hdf' % temperature
        files.append(one)
    truth = dict((t, totals[0] * m * trueLorentz(places[0][1], places[0][2]) / k) for t, m in zip(temperatures, order))
    for method in METHODS:
        rows = Integration.series(files, np.eye(3), q, parameter='temperature', method=method, reference='lowest')
        assert len(rows) == 8 and all(not r.get('stitched') for r in rows)
        curves = Integration.seriesCurves(rows)
        magnetic, nuclear = curves[Integration._key(q[0])], curves[Integration._key(q[1])]
        assert magnetic['x'] == temperatures and nuclear['x'] == temperatures, (method, magnetic['x'])
        for t, value, sigma in zip(magnetic['x'], magnetic['intensity'], magnetic['sigma']):
            assert np.isfinite(value) and np.isfinite(sigma), (method, t)
            assert abs(value - truth[t]) < 4.0 * sigma + 0.01 * truth[t], (method, t, value, truth[t], sigma)
        # gone at 60 K: zero within its error, and an error no worse than at 40 K by much
        assert abs(magnetic['intensity'][-1]) < 3.0 * magnetic['sigma'][-1], (method, magnetic['intensity'][-1])
        assert magnetic['sigma'][-1] < 3.0 * magnetic['sigma'][0], (method, magnetic['sigma'])
        expected = totals[1] * trueLorentz(places[1][1], places[1][2]) / k
        assert all(abs(v / expected - 1.0) < 0.02 for v in nuclear['intensity']), (method, nuclear['intensity'])
        if method in ('profile', 'intArea', 'adaptive'):
            # where the peak is gone, centre and width are those of 1.5 K
            low = [r for r in rows if r['x'] == 1.5 and Integration._key(r['hkl']) == Integration._key(q[0])][0]
            high = [r for r in rows if r['x'] == 60.0 and Integration._key(r['hkl']) == Integration._key(q[0])][0]
            assert high['fromReference'] and not low['fromReference'], method
            assert abs(high['centre'] - low['centre']) < 1e-9 and abs(high['width'] - low['width']) < 1e-9, method
            assert high['referenceFile'] == 'T1.5.hdf'
    # the two tables
    with tempfile.TemporaryDirectory() as folder:
        long, wide = os.path.join(folder, 'long.txt'), os.path.join(folder, 'wide.txt')
        assert Integration.writeSeries(long, rows, header='made in a test') == 8
        assert Integration.writeSeries(wide, rows, wide=True) == 4
        text = open(long).read().splitlines()
        assert text[0] == '# made in a test' and text[1].startswith('# h k l file temperature')
        table = [line.split() for line in open(wide).read().splitlines()]
        assert table[0][:3] == ['#', 'temperature', 'file'] and len(table) == 5
        assert [float(line[0]) for line in table[1:]] == temperatures and all(len(line) == 6 for line in table[1:])
    # along the files, and a parameter that does not exist
    rows = Integration.series(files, np.eye(3), q[:1], parameter='file')
    assert [r['x'] for r in rows] == [0.0, 1.0, 2.0, 3.0] and [r['temperature'] for r in rows] == temperatures[::-1]
    try:
        Integration.series(files, np.eye(3), q[:1], parameter='pressure')
    except ValueError:
        pass
    else:
        raise AssertionError('an unknown parameter was accepted')


def test_two_reflections_close_together_are_kept_apart():
    # two satellites 0.05 1/AA apart, as (1/3 1/3 +-d) of CsCuCl3: each window
    # would hold both
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    q0 = qAt(df, 95.0, 80.0, 0.5)
    radial, transverse, vertical = frame(q0)
    for direction in (transverse, radial):
        q1 = q0 + 0.05 * direction
        totals = (0.05, 0.02)
        put(df, np.random.default_rng(9).poisson(synthetic(df, [(q0, 0.008, totals[0]), (q1, 0.008, totals[1])],
                                                           flat=3.0e-5)).astype(float))
        truth = []
        for q, total in zip((q0, q1), totals):
            place = Integration.predictReflection(df, np.eye(3), q)
            truth.append(total * trueLorentz(place['gamma'], place['nu']) / k)
        for method in ('box', 'profile', 'intArea', 'adaptive'):
            apart = Integration.integrate([df], np.eye(3), [q0, q1], method=method)
            together = Integration.integrate([df], np.eye(3), [q0, q1], method=method, narrow=False)
            blobs = [(q1, 0.008, totals[1]), (q0, 0.008, totals[0])]
            for found, mixed, expected, partner, blob, other in zip(apart, together, truth, together[::-1], blobs,
                                                                     apart[::-1]):
                # narrowed too, 'neighbour' goes by what of the other is in what it keeps, times its intensity, against
                # sigma: the box gives away the pixel-steps nearer the other, the others sum their whole window
                if method == 'box':
                    there = [n for n in found['nearby'] if np.allclose(n['hkl'], other['hkl'], atol=1e-6)][0]
                    share = keptBox(df, found, blob, there)
                else:
                    share = inWindow(df, found, blob)
                left = share * max(other['intensity'], 0.0)
                assert found['narrowed'] and abs(np.log(left / found['sigma'])) > np.log(1.3), (method,
                                                                                               left / found['sigma'])
                assert (found['neighbour'] is not None) == (left > found['sigma']), (method, left / found['sigma'],
                                                                                    found['neighbour'])
                if method == 'box':
                    # the box gives away what lies in the other's window and nearer it; 'neighbour' goes by what of
                    # the other is in what it keeps, times its intensity, against sigma
                    there = [n for n in mixed['nearby'] if np.allclose(n['hkl'], partner['hkl'], atol=1e-6)][0]
                    left = keptBox(df, mixed, blob, there) * max(partner['intensity'], 0.0)
                    assert abs(np.log(left / mixed['sigma'])) > np.log(1.3), (left / mixed['sigma'], mixed['hkl'])
                    assert (mixed['neighbour'] is not None) == (left > mixed['sigma']),                         (left / mixed['sigma'], mixed['neighbour'])
                else:
                    assert mixed['neighbour'] is not None, method
                assert abs(found['intensity'] / expected - 1.0) < 0.06 + 4.0 * found['sigma'] / expected,                     (method, found['intensity'], expected, found['sigma'])
            # without it the box's weak one carried the strong one (wrong by far more); now the box gives away what
            # lies in the strong one's window and nearer it, and is right without narrowing too
            if method == 'box':
                assert abs(together[1]['intensity'] / truth[1] - 1.0) < 0.06 + 4.0 * together[1]['sigma'] / truth[1] \
                    and together[1]['trimmed'] > 0.0, (together[1]['intensity'] / truth[1], together[1]['trimmed'])
    # a half-width set by hand for one reflection is the one used
    wide = Integration.integrate([df], np.eye(3), [q0], method='box')[0]
    narrow = Integration.integrate([df], np.eye(3), [q0], method='box', a3Widths={tuple(q0): 0.4 * wide['a3HalfWidth']})[0]
    assert abs(narrow['a3HalfWidth'] - 0.4 * wide['a3HalfWidth']) < 1e-12 and not narrow['narrowed']


def test_the_region_of_a_reflection_can_be_looked_at():
    df = scan()
    if df is None:
        return skip()
    # a blob at a known place, and a second one 3 degrees of A3 further on at
    # the same place on the detector: the forward model says where both are
    q0, q1 = qAt(df, 95.0, 80.0, 0.5), qAt(df, 98.0, 80.0, 0.5)
    put(df, synthetic(df, [(q0, 0.012, 0.3), (q1, 0.012, 0.1)], flat=3.0e-5))
    step = float(np.mean(np.abs(np.diff(np.asarray(df.A3, dtype=float)))))
    position = np.asarray(df.pixelPosition, dtype=float)
    pixel = float(np.rad2deg(np.abs(np.median(np.diff(np.arctan2(position[0, 0], position[1, 0]))))))
    row = 1000.0 * float(np.abs(np.median(np.diff(position[2, :, 0]))))
    radius = float(np.hypot(position[0, 0, 0], position[1, 0, 0]))
    height = 1000.0 * radius * np.tan(np.deg2rad(0.5))
    for method in METHODS:
        result = Integration.integrate([df], np.eye(3), [q0, q1], method=method)[0]
        views = Integration.regionImages(df, result)
        a3, twoTheta, high = views['a3'], views['twoTheta'], views['height']
        assert views['detector'].shape == (len(high), len(twoTheta)), method
        assert views['a3TwoTheta'].shape == (len(a3), len(twoTheta)) and views['a3Height'].shape == (len(a3), len(high))
        # the blob is where the forward model put it, in all three pictures
        i, j = np.unravel_index(np.nanargmax(views['detector']), views['detector'].shape)
        assert abs(twoTheta[j] - 80.0) <= pixel and abs(high[i] - height) <= row, (method, twoTheta[j], high[i])
        window = np.abs(a3 - 95.0) < 1.5
        i, j = np.unravel_index(np.argmax(views['a3TwoTheta'][window]), views['a3TwoTheta'][window].shape)
        assert abs(a3[window][i] - 95.0) <= step and abs(twoTheta[j] - 80.0) <= pixel, method
        i, j = np.unravel_index(np.argmax(views['a3Height'][window]), views['a3Height'][window].shape)
        assert abs(a3[window][i] - 95.0) <= step and abs(high[j] - height) <= row, method
        # and inside the outline of the peak in each of them
        for name, point in (('detector', (80.0, height)), ('a3TwoTheta', (95.0, 80.0)), ('a3Height', (95.0, height))):
            kinds = [kind for _x, _y, kind in views['outlines'][name]]
            # a fit takes every step of the window: one outline, no background part
            assert 'peak' in kinds and ('background' in kinds) == (
                method in ('box', 'adaptive') and name != 'detector' or method == 'ellipsoid'), (method, name, kinds)
            for x, y, kind in views['outlines'][name]:
                assert x.min() < point[0] < x.max() and y.min() < point[1] < y.max(), (method, name, kind)
        # the second blob is named, at the A3 the forward model put it
        other = [n for n in views['nearby'] if np.allclose(n['hkl'], q1)]
        assert len(other) == 1 and abs(other[0]['a3'] - 98.0) < 0.5 * step, (method, views['nearby'])
        assert abs(other[0]['twoTheta'] - 80.0) < pixel and abs(other[0]['height'] - height) < row
        seen = np.abs(a3 - 98.0) < 1.0
        if seen.any():
            assert abs(a3[seen][np.argmax(views['a3TwoTheta'][seen].max(axis=1))] - 98.0) <= step
        assert views['exact'] == (method != 'ellipsoid')
        if method == 'ellipsoid':
            # the shadow of the ellipsoid is as wide as the extent derived
            # from its largest values along the three directions
            halves = np.array(result['region']['halves']) * [1.0, 180.0 / np.pi, 1000.0]
            for name, (i, j) in (('detector', (1, 2)), ('a3TwoTheta', (0, 1)), ('a3Height', (0, 2))):
                x, y = [o[:2] for o in views['outlines'][name] if o[2] == 'peak'][0]
                assert abs(0.5 * np.ptp(x) - halves[i]) < 2e-3 * halves[i], (name, np.ptp(x), halves[i])
                assert abs(0.5 * np.ptp(y) - halves[j]) < 2e-3 * halves[j]
            # and the pixel-steps that count as peak, found here by a slow
            # test in Q, lie inside that shadow
            radii = np.array([Integration.RADIAL, Integration.TRANSVERSE, Integration.VERTICAL])
            x, y = [o[:2] for o in views['outlines']['a3TwoTheta'] if o[2] == 'peak'][0]
            k = float(df.Ki)
            direction, _solid = pixels(df)
            for a in a3[::3]:
                lab = k * direction[:, 64, :] - np.array([0.0, k, 0.0])[:, None]
                d = frame(q0) @ (R3(a) @ lab - q0[:, None])
                inside = ((d / radii[:, None]) ** 2).sum(axis=0) <= 1.0
                if inside.any():
                    angle = np.rad2deg(np.abs(np.arctan2(position[0, 64], position[1, 64])))[inside]
                    assert x.min() - step <= a <= x.max() + step, (a, x.min(), x.max())
                    assert angle.min() >= y.min() - pixel and angle.max() <= y.max() + pixel
        else:
            # the pictures hold the numbers the integration used: the columns
            # inside the outline, summed, are its rocking curve
            x, y = [o[:2] for o in views['outlines']['a3TwoTheta'] if o[2] == 'peak'][0]
            columns = (twoTheta > y.min()) & (twoTheta < y.max())
            curve = result['curve']
            common = np.isin(np.round(a3, 6), np.round(curve['a3'], 6))
            assert common.sum() == len(curve['a3'])
            again = views['a3TwoTheta'][common][:, columns].sum(axis=1)
            # (the steps left out on the side of the neighbour are in the picture, not in the curve)
            kept = curve['used'] > 0
            assert kept.sum() >= 5 and np.allclose(again[kept], curve['y'][kept], rtol=1e-12, atol=1e-18), method
            # ... and the background part of the outline is its A3 window
            x, y = [o[:2] for o in views['outlines']['a3TwoTheta']
                    if o[2] == ('background' if method in ('box', 'adaptive') else 'peak')][0]
            assert curve['a3'].min() - 0.6 * step < x.min() < curve['a3'].min()
            assert ((curve['a3'] > x.min()) & (curve['a3'] < x.max()))[curve['used'] > 0].all()
    # a masked pixel is shown as not seen, a result without a region gives nothing
    result = Integration.integrate([df], np.eye(3), [q0], method='box')[0]
    df.mask[:, int(round(result['row'])), int(round(result['column']))] = True
    views = Integration.regionImages(df, Integration.integrate([df], np.eye(3), [q0], method='box')[0])
    assert np.isnan(views['detector']).sum() == 1
    df.mask = _cache['mask'].copy()
    assert Integration.regionImages(df, {'hkl': [1, 0, 0]}) is None


def test_a_centre_set_by_hand_is_where_the_region_goes(monkeypatch):
    """For a reflection the data show elsewhere than predicted. A file whose A3 is shifted by d (twice the
    half-width of the window), integrated with its A3 centre put d further by hand, gives what the unshifted file
    gives at the prediction; an angle and a height given by hand are those of the region."""
    df = scan()
    if df is None:
        return skip()
    q0 = qAt(df, 95.0, 80.0, 0.5)
    put(df, synthetic(df, [(q0, 0.012, 0.3)], flat=3.0e-5))
    original = np.array(df.A3, dtype=float)
    seen = []
    background = Integration._detectorBackground

    def spy(data, windows, *a, **k):
        seen.append(list(windows))
        return background(data, windows, *a, **k)
    monkeypatch.setattr(Integration, '_detectorBackground', spy)
    for method in ('box', 'intArea'):
        plain = Integration.integrate([df], np.eye(3), [q0], method=method)[0]
        d = 2.0 * plain['a3HalfWidth']
        try:
            df.A3 = original + d
            astray = Integration.integrate([df], np.eye(3), [q0], method=method)[0]
            del seen[:]
            hand = Integration.integrate([df], np.eye(3), [q0], method=method,
                                         centres={tuple(q0): (plain['region']['centre'][0] + d, None, None)})[0]
        finally:
            df.A3 = original
        # on the windows themselves: every pixel-step of the region put there by hand is left
        # out of the background of the detector, so that the spot set by hand is not in its own background
        (s0, s1), (r0, r1), (c0, c1) = hand['region']['steps'], hand['region']['rows'], hand['region']['columns']
        inside = np.zeros(np.shape(df.counts), dtype=bool)
        for w0, w1, b0, b1, k0, k1 in seen[0]:
            inside[w0:w1, b0:b1, k0:k1] = True
        assert len(seen) == 1 and inside[s0:s1, r0:r1, c0:c1].all(), method
        assert abs(astray['intensity'] / plain['intensity'] - 1.0) > 0.05, method
        assert np.isclose(hand['intensity'], plain['intensity'], rtol=1e-6), (method, hand['intensity'], plain['intensity'])
        # the error to 1e-3: the background of the detector leaves out a window round the centre set by hand as well, and
        # the windows of the other reflections and of the prediction fall on other frames of the shifted file, so the map
        # rests on other frames (17 frames fewer over the region, exposure 5.72e6 against 6.10e6,
        # sigma 3.4e-4 off); that the spot set by hand is out of its map is asserted on the windows below
        assert np.isclose(hand['sigma'], plain['sigma'], rtol=1e-3), method
        assert hand['centreByHand'] and not plain['centreByHand'] and not astray['centreByHand']
    a0, g0, z0 = plain['region']['centre']
    given = Integration.integrate([df], np.eye(3), [q0], method='box', centres={tuple(q0): (None, 80.3, z0 + 0.004)})[0]
    # an axis not given keeps the predicted value (None for a part keeps the predicted one): A3 95.0 of the forward model,
    # not where the search found the peak
    assert np.allclose(given['region']['centre'], (95.0, np.deg2rad(80.3), z0 + 0.004), rtol=0, atol=1e-12)
    # the same centre in every file
    twice = Integration.integrate([df, df], np.eye(3), [q0], method='box', stitch=False,
                                  centres={tuple(q0): (None, 80.3, z0 + 0.004)})
    assert len(twice) == 2 and all(r['region']['centre'] == given['region']['centre'] for r in twice)



def test_the_chi2_of_a_profile_fit_is_divided_by_its_own_degrees_of_freedom():
    """A known bug, also found on DMC and fixed here for ZEBRA: _profile divided chi2 by len(x) - 5 also for the flat
    fit, which has four free parameters. On a rocking curve symmetric about the window centre the free slope comes out
    zero, so the flat fit and the free one leave the same residuals, and by hand chi2 flat / chi2 free = (N - 5) /
    (N - 4)."""
    import types
    n, step, centre = 15, 0.1, 40.0
    x = (np.arange(n) - (n - 1) // 2) * step
    # a Gaussian on a level, and a ripple symmetric about the centre that no Gaussian on a line follows
    y = 60.0 * np.exp(-0.5 * (x / 0.15) ** 2) / (0.15 * np.sqrt(2.0 * np.pi)) + 20.0 + 3.0 * np.cos(np.pi * x / 0.4)
    cut = types.SimpleNamespace(y=y.reshape(n, 1, 1), variance=y.reshape(n, 1, 1).copy(),
                                good=np.ones((n, 1, 1), dtype=bool), unit=1.0, a3=centre + x,
                                weight=np.full(n, np.deg2rad(step)),
                                fixed=np.zeros((n, 1, 1)), mapVariance=lambda weights: 0.0)   # a cut without the background of the detector
    free = Integration._profile(cut, centre, 0.35, step, 1e9)
    flat = Integration._profile(cut, centre, 0.35, step, 1e9, flat=True)
    assert np.isfinite(free['chi2']) and abs(free['slope']) < 1e-6 * free['background'], free
    assert abs(flat['chi2'] / free['chi2'] - (n - 5.0) / (n - 4.0)) < 1e-6, (flat['chi2'], free['chi2'])


# --- close pairs in the window methods (DMC): each spot found at its own place, and the window not drawn in below the spot

#: the flags that drop a row or warn: a number far off has one of them
DROPPING = ('edgeA3', 'edgeDetector', 'masked', 'neighbour', 'incomplete', 'badFit', 'trimmed')


def lorentzOf(df, q):
    """L of the beam of a Q on the Ewald sphere, from |Q| and its height alone: sin nu = Q_z / k, cos 2theta = cos gamma
    cos nu."""
    k = float(df.Ki)
    nu = np.arcsin(q[2] / k)
    gamma = np.arccos((1.0 - float(q @ q) / (2.0 * k * k)) / np.cos(nu))
    return trueLorentz(np.degrees(gamma), np.degrees(nu))


def closePair(df, second, totals, sigma=0.010):
    """Counts without noise of a round spot of rms `sigma` (1/AA) at A3 95, gamma 80, nu 0.5, another at its Q plus
    `second` (1/AA radial, transverse, vertical), of `totals`, and three lone spots of the first total far from them; the
    hkl (Q: the UB is the identity) of the two and of the lone ones, and S L / k of the two."""
    k = float(df.Ki)
    q0 = qAt(df, 95.0, 80.0, 0.5)
    q1 = q0 + frame(q0).T @ np.asarray(second, dtype=float)
    lone = [qAt(df, a3, gamma, nu) for a3, gamma, nu in ((60.0, 40.0, 0.0), (100.0, 60.0, -1.0), (250.0, 60.0, 0.0))]
    put(df, synthetic(df, [(q0, sigma, totals[0]), (q1, sigma, totals[1])] + [(q, sigma, totals[0]) for q in lone],
                      flat=3.0e-5))
    return [q0, q1] + lone, [t * lorentzOf(df, q) / k for q, t in zip((q0, q1), totals)]


def test_two_equal_spots_three_widths_apart_along_A3_are_each_found_at_their_own_spot_and_right_or_flagged():
    """Two equal spots 3 rms apart along A3: the search averaged them into one centre between them, and the window drawn in
    to 0.45 of the distance put each spot into its own background end. Each search now counts only the pixel-steps nearer
    its own prediction, and the window is no narrower than the spot. Forward model: each spot at its prediction (a centre
    found within half a spot rms along A3) and S L / k (3 sigma or 5 %), or a flag that drops or warns."""
    df = scan()
    if df is None:
        return skip()
    hkls, truth = closePair(df, (0.0, 0.030, 0.0), (0.05, 0.05))
    rms = np.degrees(0.010 / np.hypot(hkls[0][0], hkls[0][1]))        # the spot rms along A3, degrees
    for method in ('box', 'profile', 'intArea', 'adaptive'):
        results = Integration.integrate([df], np.eye(3), hkls, method=method)
        for hkl, true in zip(hkls[:2], truth):
            r = [r for r in results if np.allclose(r['hkl'], hkl)][0]
            if r.get('centreFrom') == 'found':
                assert abs(r['shift'][0]) < 0.5 * rms, (method, r['shift'], rms)
            right = abs(r['intensity'] - true) < max(3.0 * r['sigma'], 0.05 * true)
            assert right or set(Integration.flags(r)) & set(DROPPING), (
                method, r['intensity'] / true, r['sigma'] / true, Integration.flags(r))


def test_a_strong_spot_with_a_weaker_one_two_widths_above_is_right_or_flagged_and_the_weaker_one_right_or_a_neighbour():
    """A strong spot with one of 1/10 or 1/50 of it 2 rms above (4 rows on ZEBRA's baseline): the window drawn in to the
    floor of 2 rows cut the strong one, and the weak one held its tail with no 'neighbour'. Forward model: S L / k of
    each; the strong one within 5 % or flagged, the weak one within 3 sigma or 'neighbour'."""
    df = scan()
    if df is None:
        return skip()
    for ratio in (10.0, 50.0):
        hkls, truth = closePair(df, (0.0, 0.0, 0.020), (0.05, 0.05 / ratio))
        for method in ('box', 'profile', 'intArea', 'adaptive'):
            results = Integration.integrate([df], np.eye(3), hkls, method=method)
            main, partner = ([r for r in results if np.allclose(r['hkl'], h)][0] for h in hkls[:2])
            assert abs(main['intensity'] / truth[0] - 1.0) < 0.05 or set(Integration.flags(main)) & set(DROPPING), (
                ratio, method, main['intensity'] / truth[0], Integration.flags(main))
            assert (abs(partner['intensity'] - truth[1]) < 3.0 * partner['sigma']
                    or 'neighbour' in Integration.flags(partner)), (
                ratio, method, partner['intensity'] / truth[1], partner['sigma'] / truth[1], Integration.flags(partner))


def test_a_medium_spot_three_widths_from_an_equal_one_on_the_detector_is_right_or_flagged():
    """Two equal medium spots 3 rms apart radially, with strong spots of the same shape elsewhere in the file: the window
    of the medium one was drawn in to 0.45 of the offset, below the spot, because only a strong spot had a shape to hold
    it (grid: 0.80 to 0.37 of the truth, unflagged). Forward model: S L / k, within 3 sigma or 5 %, or a flag that drops
    or warns (wideSpot, which only says the window is narrower than the spot, does not count)."""
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    q0 = qAt(df, 95.0, 80.0, 0.5)
    q1 = q0 + frame(q0).T @ np.array([0.030, 0.0, 0.0])
    lone = [qAt(df, a3, gamma, nu) for a3, gamma, nu in ((60.0, 40.0, 0.0), (100.0, 60.0, -1.0), (250.0, 60.0, 0.0))]
    medium = 0.0015
    put(df, synthetic(df, [(q0, 0.010, medium), (q1, 0.010, medium)] + [(q, 0.010, 0.05) for q in lone], flat=3.0e-5))
    truth = medium * lorentzOf(df, q0) / k
    for method in ('box', 'profile', 'intArea', 'adaptive'):
        results = Integration.integrate([df], np.eye(3), [q0, q1] + lone, method=method)
        r = [r for r in results if np.allclose(r['hkl'], q0)][0]
        assert not r['ownStrong'], (method, truth / r['sigma'])   # medium: not strong in the shape step
        right = abs(r['intensity'] - truth) < max(3.0 * r['sigma'], 0.05 * truth)
        assert right or set(Integration.flags(r)) & set(DROPPING), (
            method, r['intensity'] / truth, r['sigma'] / truth, Integration.flags(r))


#: held positions: three strong spots (S of the box family's other tests), two medium and two weak (widths: each test),
#: all inside the A3 of the tutorial scan (50 to 140 degrees) and at least 0.54 1/AA apart
HELD_SPOTS = [((60.0, 40.0, 0.0), 0.05), ((95.0, 80.0, 0.5), 0.05), ((66.0, 60.0, 0.0), 0.05),
              ((130.0, 50.0, 0.0), 0.003), ((82.0, 70.0, 0.5), 0.003),
              ((128.0, 100.0, 0.0), 0.0006), ((102.0, 45.0, 0.0), 0.0006)]


@pytest.mark.parametrize('method', ['box', 'ellipsoid', 'profile', 'intArea', 'adaptive'])
def test_with_the_UB_turned_a_degree_and_held_positions_every_method_is_right_or_flagged(method):
    """Broad spots, integrated with a UB turned 1 degree about the vertical and ubPositions: the box and the ellipsoid
    sat at the off predictions and missed part of the spot, unflagged (grid: box strong 0.934, the ellipsoid 0.92 to
    0.94). Profile, intArea and adaptive are right here before the change and guard it: right, or flagged. Forward
    model: S L / k; every result with no flag that drops or warns (heldOffset included) has |pull| below 5, and the
    strong ones are within 10 %."""
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    qs = [qAt(df, *place) for place, _S in HELD_SPOTS]
    put(df, synthetic(df, [(q, 0.020, S) for q, (_p, S) in zip(qs, HELD_SPOTS)], flat=3.0e-5))
    truth = [S * lorentzOf(df, q) / k for q, (_p, S) in zip(qs, HELD_SPOTS)]
    results = Integration.integrate([df], R3(1.0), qs, method=method, ubPositions=True)
    missing = [n for n, q in enumerate(qs) if not any(np.allclose(r['hkl'], q) for r in results)]
    assert not missing, ('premise: every held spot has a result', method, missing)
    for n, (q, true, (_p, S)) in enumerate(zip(qs, truth, HELD_SPOTS)):
        r = [r for r in results if np.allclose(r['hkl'], q)][0]
        if method == 'profile' and abs(r['intensity'] / true - 1.0) < 0.02:
            # its free fit follows the spot: a right result is not one to drop
            assert 'heldOffset' not in Integration.flags(r), (n, r['intensity'] / true, r['heldShare'])
        if set(Integration.flags(r)) & set(DROPPING + ('heldOffset',)) or not np.isfinite(r['intensity']):
            continue
        pull = (r['intensity'] - true) / r['sigma']
        assert abs(pull) < 5.0, (method, n, r['intensity'] / true, pull, Integration.flags(r))
        if S == 0.05:
            assert abs(r['intensity'] / true - 1.0) < 0.10, (method, n, r['intensity'] / true, Integration.flags(r))


def test_the_held_share_of_a_profile_whose_centre_is_held_is_what_a_gaussian_fitted_that_far_off_holds():
    """A profile fitted with its centre held at the prediction (centre = found['a3']), the spot d degrees away: the
    share is that of the spot's Gaussian fitted there. Forward model: the least-squares amplitude of a Gaussian of the
    spot's width at the prediction fitted to the spot (unit area) d away, on a fine grid of A3."""
    width = 0.8
    covariance = np.diag([width ** 2, 4.0, 4.0])
    toPixels = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    found = {'method': 'profile', 'region': {'halves': (3.0, 20.0, 20.0)}, 'curve': {}, 'lineOrigin': 50.0, 'a3': 50.0,
             'centre': 50.0}
    at = Integration._windowShare(found, covariance, toPixels)
    x = np.linspace(-10.0, 10.0, 4001)

    def gaussian(c):
        return np.exp(-0.5 * ((x - c) / width) ** 2)
    for d in (0.4, 0.8, 1.2):
        held = Integration._windowShare(found, covariance, toPixels, spotA3=50.0 + d)
        amplitude = float(gaussian(0.0) @ gaussian(d) / (gaussian(0.0) @ gaussian(0.0)))
        assert abs(held / at - amplitude) < 1e-3, (d, held / at, amplitude)


def test_with_the_UB_turned_a_small_part_of_the_window_and_held_positions_the_box_is_not_flagged_and_right():
    """Narrow spots (0.006 1/AA) and a UB turned 0.5 degree, held: the strong spots sit off their predictions by more
    than their width (ubOffset found), but the held window still holds the spot, so the sum is right and nothing is
    dropped. Forward model: S L / k; every box result has heldShare at least HELD_SHARE and no heldOffset, and the
    strong ones are within 2 %."""
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    qs = [qAt(df, *place) for place, _S in HELD_SPOTS]
    put(df, synthetic(df, [(q, 0.006, S) for q, (_p, S) in zip(qs, HELD_SPOTS)], flat=3.0e-5))
    truth = [S * lorentzOf(df, q) / k for q, (_p, S) in zip(qs, HELD_SPOTS)]
    results = Integration.integrate([df], R3(0.5), qs, method='box', ubPositions=True)
    missing = [n for n, q in enumerate(qs) if not any(np.allclose(r['hkl'], q) for r in results)]
    assert not missing, ('premise: every held spot has a result', 'box', missing)
    for n, (q, true, (_p, S)) in enumerate(zip(qs, truth, HELD_SPOTS)):
        r = [r for r in results if np.allclose(r['hkl'], q)][0]
        assert r['ubOffset'] is not None, (n, r['ubOffset'])                 # the case is a held offset
        assert r['heldShare'] is not None and r['heldShare'] >= Integration.HELD_SHARE, (n, r['heldShare'])
        assert not r['heldOffset'], (n, r['heldShare'], Integration.flags(r))
        if S == 0.05:
            assert abs(r['intensity'] / true - 1.0) < 0.02, (n, r['intensity'] / true, Integration.flags(r))


def test_adaptive_with_no_reflection_located_is_the_box_also_where_the_box_gives_pixel_steps_away():
    """With no reflection located adaptive is the box as it is; but the box gives away the pixel-steps of its window
    that lie in another reflection's window and nearer that one, and adaptive summed its own cut without doing so
    (-1.18e-4 against the box's -1.06e-4). An absent reflection 0.08 1/AA radially from a lattice point, not asked, on a
    flat background: nothing is located, the box gives pixel-steps away, and adaptive's number, sigma and trimmed are
    the box's."""
    df = scan()
    if df is None:
        return skip()
    beside = qAt(df, 95.0, 80.0, 0.5)
    asked = beside + frame(beside).T @ np.array([0.08, 0.0, 0.0])
    # a lattice of which the point beside is (1, 0, 0) and no other point is near: b* and c* longer than the sphere is wide
    across = np.cross(beside, [0.0, 0.0, 1.0])
    ub = np.column_stack([beside, 30.0 * across / np.linalg.norm(across),
                          30.0 * np.cross(beside, across) / np.linalg.norm(np.cross(beside, across))])
    put(df, np.random.default_rng(3).poisson(synthetic(df, [], flat=3.0e-5)).astype(float))
    hkl = list(np.linalg.solve(ub, asked))
    box = Integration.integrate([df], ub, [hkl], method='box')[0]
    adaptive = Integration.integrate([df], ub, [hkl], method='adaptive')[0]
    assert box['trimmed'] > 0, box['trimmed']                       # the box gave pixel-steps away
    assert adaptive['intensity'] == box['intensity'] and adaptive['sigma'] == box['sigma'], (
        adaptive['intensity'], box['intensity'], adaptive['sigma'], box['sigma'])
    assert adaptive.get('trimmed') == box['trimmed'], (adaptive.get('trimmed'), box['trimmed'])

# --- the rules DMCpy has on DMC as well: never a background of 0 where the window is wider than the scan, adaptive's
# flag from its own box, and the full box named where no reflection is located


def test_a_window_wider_than_the_scan_gives_no_intensity_unless_a_fit_has_flat_steps_beside_the_peak():
    df = scan()
    if df is None:
        return skip()
    k = float(df.Ki)
    a3 = np.asarray(df.A3, dtype=float)
    middle = a3[len(a3) // 2]
    step = float(np.median(np.abs(np.diff(a3))))
    blob = (qAt(df, middle + 0.05, 80.0, 0.5), 0.010, 0.3)
    put(df, synthetic(df, [blob], flat=3.0e-5))
    expected = 0.3 * trueLorentz(80.0, 0.5) / k
    fitted = Integration.integrate([df], np.eye(3), [blob[0]], method='profile')[0]
    # a short scan of the steps inside the window, with flat steps beside the peak; and one of the peak alone
    beside = np.flatnonzero(np.abs(a3 - middle) <= 0.8 * fitted['a3HalfWidth'])
    alone = np.flatnonzero(np.abs(a3 - fitted['centre']) <= Integration.SIDE_WIDTHS * fitted['width'] + step)
    for method in ('box', 'profile', 'intArea', 'adaptive'):
        # the whole scan: background on both sides, and the number as before
        whole = Integration.integrate([df], np.eye(3), [blob[0]], method=method)[0]
        assert np.isfinite(whole['intensity']) and not whole.get('noBackground'), method
        assert 'noBackground' not in Integration.flags(whole) and whole.get('backgroundFrom') is None
        assert abs(whole['intensity'] / expected - 1.0) < 0.01, method
        for steps in (beside, alone):
            short = Part(df, steps, 'short')
            r = Integration.integrate([short], np.eye(3), [blob[0]], method=method)[0]
            if steps is beside and method != 'box':
                # profile and intArea: the fitted line on the flat steps; adaptive: its own narrower window has ends
                assert not r.get('noBackground') and abs(r['intensity'] / expected - 1.0) < 0.01, (method, r['intensity'])
                assert r.get('backgroundFrom') == ('fit' if method in ('profile', 'intArea') else None), method
                if method in ('profile', 'intArea'):
                    assert min(r['backgroundSteps']) >= Integration.SIDE_STEPS
            else:
                # no background, so no number (not one with a background of 0)
                assert r.get('noBackground') is True and 'noBackground' in Integration.flags(r), (method, r['intensity'])
                assert np.isnan(r['intensity']) and np.isnan(r['sigma']) and np.isnan(r['F2']), method
                assert Integration._measured([r], False) == []
                if method in ('profile', 'intArea'):
                    assert min(r['backgroundSteps']) < Integration.SIDE_STEPS
            # the window is drawn as far as the scan goes
            edge = 0.5 * step + 1e-6
            views = Integration.regionImages(short, r)
            for x, _y, _kind in views['outlines']['a3Height']:
                assert a3[steps].min() - edge <= min(x) and max(x) <= a3[steps].max() + edge, (method, min(x), max(x))


def test_adaptive_takes_its_noBackground_flag_from_its_own_box():
    """Zebra's adaptive once kept the flag of a refused first pass on the number of its second box. Here: in one short
    scan a narrow reflection that is located and a broad one whose first pass has no background; the window adaptive
    gives the broad one, from the narrow one, has a background, so a number and no flag."""
    df = scan()
    if df is None:
        return skip()
    a3 = np.asarray(df.A3, dtype=float)
    middle = a3[len(a3) // 2]
    narrow = (qAt(df, middle + 0.05, 80.0, 0.5), 0.006, 0.3)
    broad = (qAt(df, middle + 0.05, 50.0, -1.0), 0.012, 0.3)
    put(df, synthetic(df, [narrow, broad], flat=3.0e-5))
    short = Part(df, np.flatnonzero(np.abs(a3 - middle - 0.05) <= 1.6), 'short')
    first = Integration.integrate([short], np.eye(3), [narrow[0], broad[0]], method='profile')
    assert not first[0].get('noBackground') and first[1].get('noBackground') is True
    last = Integration.integrate([short], np.eye(3), [narrow[0], broad[0]], method='adaptive')
    assert all(np.isfinite(r['intensity']) and r.get('noBackground') is False for r in last), last
    assert all('noBackground' not in Integration.flags(r) for r in last)


FAINT = [(95.0, 60.0, 0.5), (120.0, 100.0, -1.0)]          # A3, gamma, nu of two made-up reflections


def faint(df, name, rng, total=0.0):
    """A copy of the tutorial scan with counts and their noise in which the two reflections of FAINT cannot be located
    (above a transition, say), or with total=0.2 one in which they can."""
    import copy
    one = copy.copy(df)
    q = [qAt(df, *place) for place in FAINT]
    one._counts = rng.poisson(synthetic(df, [(p, 0.010, total) for p in q] if total else [], flat=3.0e-5)).astype(float)
    one.mask = _cache['mask'].copy()
    one.fileName = name
    return one, q


def test_adaptive_with_no_reflection_located_takes_the_full_box_and_says_in_which_files_with_and_without_a_reference():
    """As ZEBRA's test of the same name: where no reflection is located, adaptive falls back to the full box and says so."""
    df = scan()
    if df is None:
        return skip()
    import copy
    rng = np.random.default_rng(5)
    one, q = faint(df, 'dmc2026n000001.hdf', rng)
    two = copy.copy(one)                    # a second file with the same counts (and no second copy of them in memory)
    two.fileName = 'dmc2026n000002.hdf'
    files = [one, two]
    fits = Integration.integrate(files, np.eye(3), q, method='profile')
    assert not any(not r['badFit'] and r['intensity'] > 10.0 * r['sigma'] for r in fits)        # nothing located
    box = Integration.integrate(files, np.eye(3), q, method='box')
    plain = Integration.integrate(files, np.eye(3), q, method='adaptive')
    # a window from elsewhere, 0.3 degrees off the prediction: not used, as there is no width here
    reference = dict((tuple(h), (place[0] + 0.3, 0.1)) for h, place in zip(q, FAINT))
    given = Integration.integrate(files, np.eye(3), q, method='adaptive', reference=reference)
    assert len(box) == len(plain) == len(given) == 4
    for b, p, g in zip(box, plain, given):
        for r in (p, g):
            # the full box: the window of the radii, the box's number, and its line drawn from the box's centre
            assert r['noneLocated'] is True and r['window'] == r['a3HalfWidth'] and r['centre'] is None and r['width'] is None
            assert np.array_equal([r['intensity'], r['sigma']], [b['intensity'], b['sigma']], equal_nan=True)
            assert r['lineOrigin'] == b['lineOrigin'] and not r.get('fromReference')
        assert g['referenceNotUsed'] is True and not p.get('referenceNotUsed')
    said = Integration.fullBoxMessage(plain)
    assert 'dmc2026n000001.hdf' in said and 'dmc2026n000002.hdf' in said and 'no reflection located' in said
    assert 'full box' in said and 'reference' not in said
    assert 'not the window of the reference' in Integration.fullBoxMessage(given)
    # one scan in which they are located: the faint one takes their width, no full box and nothing to say
    strong, _q = faint(df, 'dmc2026n000003.hdf', rng, total=0.2)
    both = Integration.integrate([strong, one], np.eye(3), q, method='adaptive')
    assert not any(r['noneLocated'] for r in both) and Integration.fullBoxMessage(both) == ''
    assert all(r['width'] is not None for r in both if r['fileIndex'] == 1)
    for r in box + both:
        assert not r.get('noneLocated') and not r.get('referenceNotUsed')
    # a series with a reference file runs the same path: there the reference file has them located, so nothing is said
    rows = Integration.series([strong, one], np.eye(3), q, parameter='file', method='adaptive', reference=0)
    assert Integration.fullBoxMessage(rows) == '' and any(r['fromReference'] for r in rows)
