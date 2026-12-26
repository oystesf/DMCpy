# SPDX-License-Identifier: GPL-3.0-or-later
"""Bisecting scans on the flat panel of ZEBRA (with the cradle, the 2D detector is used in bisecting mode as well). A scan
whose crystal turns about the vertical axis, an omega-scan at any chi and phi or a phi-scan at chi 0 or 180, is a
normal-beam scan with an effective UB and A3 (Integration._axisFrame), exactly. A phi-scan at another chi is a
normal-beam scan seen from a tilted
instrument (Integration._axisFrame); its Lorentz factor is 1 / |n . (k_i x k_f)|, n the axis. A scan in which chi moves, or
omega and phi both, is refused with the axes named.

The spots of the made-up files are written with pyzebra's rotations (xtal.ang2hkl_det: Q = Phi(phi) Chi(chi) Omega(omega)
(k_f - k_i), Busing and Levy), on the panel of zebraIntegrate's forward model, not with the package."""
import numpy as np
import pytest

from DMCpyZEBRA import UB, Integration
from zebraIntegrate import PLACES, SIGMA, SMALL, STRONG, TILTED, covariance, one, points, quiet
from zebraRefusals import D, made

STEPS = 20.0 + 0.2 * np.arange(150)        # the angle scanned, degrees
#: (angle scanned, the other two) as on a real sample in the cradle: omega-scans at chi 90, phi-scans at chi 180, and chi 0
SCANS = {'omega at chi 90': ('omega', dict(chi=90.0, phi=215.0)),
         'omega at chi 190': ('omega', dict(chi=190.0, phi=72.8)),
         'phi at chi 180': ('phi', dict(omega=9.0, chi=180.0)),
         'phi at chi 0': ('phi', dict(omega=9.0, chi=0.0))}
#: phi-scans about a tilted axis, as on a real sample in the cradle (chi 120 to 205)
TILTS = {'phi at chi 150': ('phi', dict(omega=9.0, chi=150.0)),
         'phi at chi 120': ('phi', dict(omega=9.0, chi=120.0)),
         'phi at chi 205': ('phi', dict(omega=9.0, chi=205.0))}
#: a pixel near the blind region of the axis at chi 150 (omega 9, phi 35, the arm at 24 degrees): L about 4
BLIND = (48, 56)
#: L above which a spot is longer in phi than the 30 degrees of the scan allow (at chi 120 the pixel 20, 40: L 26): it is
#: cut by the end of the scan, and says so
LONG = 20.0


def phiOf(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def chiOf(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def turned(omega, chi, phi):
    """pyzebra: Phi(phi) Chi(chi) Omega(omega), Omega as Phi (xtal.ang2hkl_det)."""
    return phiOf(phi) @ chiOf(chi) @ phiOf(omega)


def angles(axis, fixed, n=len(STEPS)):
    values = dict(fixed)
    values[axis] = STEPS[:n]
    return [np.broadcast_to(np.asarray(values[a], float), (n,)) for a in ('omega', 'chi', 'phi')]


def bisecting(folder, name, axis, fixed, gamma=24.0, spots=(), n=len(STEPS), flat=2.0):
    """A bisecting scan with Gaussian spots [(Q in the crystal's frame, S, covariance)] written with pyzebra's rotations."""
    omega, chi, phi = angles(axis, fixed, n)
    df = made(folder, name, n=n, mode='bi', omega=omega, chi=chi, phi=phi,
              **{D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([0.0])})
    if spots:
        k = float(df.Ki)
        rows, columns = np.meshgrid(np.arange(df.countShape[1]), np.arange(df.countShape[2]), indexing='ij')
        p = points(gamma, 0.0, rows, columns)
        r = np.linalg.norm(p, axis=0)
        lab = k * p / r - np.array([0.0, k, 0.0]).reshape(3, 1, 1)
        normal = np.cross(points(gamma, 0.0, 0, 1) - points(gamma, 0.0, 0, 0), points(gamma, 0.0, 1, 0) - points(gamma, 0.0, 0, 0))
        solid = np.abs(np.einsum('i,irc->rc', normal, p)) / r ** 3
        y = np.full(df.countShape, float(flat))
        for i in range(n):
            Q = np.einsum('ij,jrc->irc', turned(omega[i], chi[i], phi[i]), lab)
            for centre, S, c in spots:
                inverse = np.linalg.inv(c)
                d = Q - np.reshape(centre, (3, 1, 1))
                d2 = np.einsum('irc,ij,jrc->rc', d, inverse, d)
                if d2.min() < 64.0:
                    y[i] += S * np.sqrt(np.linalg.det(inverse)) / (2 * np.pi) ** 1.5 * np.exp(-0.5 * d2) * k ** 2 * solid
        df._counts = y * np.asarray(df.monitor, float).reshape(-1, 1, 1)
    return df


def axisOf(axis, values):
    """The axis the crystal turns about as the angle scanned moves, in the laboratory: Q = Phi Chi Omega q_lab, so omega turns
    about z and phi about (Chi Omega)^T z."""
    if axis == 'omega':
        return np.array([0.0, 0.0, 1.0])
    return (chiOf(values['chi']) @ phiOf(values['omega'])).T @ np.array([0.0, 0.0, 1.0])


def placedOn(df, axis, fixed, gamma, row, column, after=0.07):
    """Q (crystal frame) that scatters onto the middle of this pixel when the angle scanned is `after` degrees past the middle
    of the scan, and the Lorentz factor of its beam: a point turning about n crosses the Ewald sphere at the rate
    k |n . (k_i x k_f)| / k per radian, so L = 1 / |n . (k_i_hat x k_f_hat)|."""
    k = float(df.Ki)
    values = dict(fixed)
    values[axis] = float(STEPS[len(STEPS) // 2]) + after
    n = points(gamma, 0.0, row, column)
    n = n / np.linalg.norm(n)
    Q = turned(values['omega'], values['chi'], values['phi']) @ (k * n - np.array([0.0, k, 0.0]))
    return Q, 1.0 / abs(axisOf(axis, values) @ np.cross([0.0, 1.0, 0.0], n))


@pytest.mark.parametrize('scan', sorted(SCANS))
def test_every_frame_of_a_scan_about_the_vertical_axis_maps_to_the_hkl_of_the_file(tmp_path, scan):
    """The effective UB and A3 give, at every frame and pixel, the hkl the package's own bisecting mapping gives
    (DataFile.calculateRotationMatrix: Phi Chi R(A3)), to 1e-9."""
    axis, fixed = SCANS[scan]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed, n=12)
    ub = np.asarray(df.sample.UB, float)
    ubEff, a3Eff, frame = Integration._axisFrame(df, ub)
    assert frame is None
    rotations = df.calculateRotationMatrix()
    q = np.asarray(df.q_temp, float).reshape(3, -1)
    for i in range(len(a3Eff)):
        own = np.linalg.solve(ub, rotations[:, :, i] @ q)
        normal = np.linalg.solve(ubEff, UB.rotationA3(a3Eff[i]) @ q)
        np.testing.assert_allclose(normal, own, atol=1e-9)


@pytest.mark.parametrize('scan', sorted(SCANS))
@pytest.mark.parametrize('method', ['box', 'intArea', 'ellipsoid'])
def test_a_spot_of_known_weight_in_a_bisecting_scan_comes_out_as_S_L_over_k(tmp_path, scan, method):
    axis, fixed = SCANS[scan]
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    spots = [placedOn(probe, axis, fixed, 24.0, row, column) for row, column in PLACES]
    weights = [800.0, 1500.0, 3000.0, 5000.0]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed,
                   spots=[(Q, S, SIGMA ** 2 * np.eye(3)) for (Q, _L), S in zip(spots, weights)])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _L in spots]
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method, narrow=False, **SMALL)
    assert len(results) == len(PLACES)
    for (Q, L), S, hkl, (row, column) in zip(spots, weights, hkls, PLACES):
        r = one(results, hkl)
        assert abs(r['row'] - row) <= 1 and abs(r['column'] - column) <= 1, (r['row'], r['column'], row, column)
        assert not r['edgeA3'] and not r['edgeDetector']
        assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k, (row, column, r['intensity'] / (S * L / k))


@pytest.mark.parametrize('scan', ['omega at chi 90', 'phi at chi 180'])
@pytest.mark.parametrize('method', ['shape', 'gaussian'])
def test_a_tilted_spot_in_a_bisecting_scan_comes_out_as_S_L_over_k_with_its_own_shape(tmp_path, scan, method):
    axis, fixed = SCANS[scan]
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    spots = [placedOn(probe, axis, fixed, 24.0, row, column) for row, column in PLACES]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed,
                   spots=[(Q, S, covariance(Q, TILTED)) for (Q, _L), S in zip(spots, STRONG)])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _L in spots]
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    for (Q, L), S, hkl in zip(spots, STRONG, hkls):
        r = one(results, hkl)
        assert r['shapeFrom'] == 'own' and not r['edgeA3'] and not r['edgeDetector']
        assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k, r['intensity'] / (S * L / k)


@pytest.mark.parametrize('axis, fixed, words', [
    ('chi', dict(omega=12.0, phi=3.0), r'chi moves'),
    ('omega and phi', dict(chi=150.0), None)])
def test_a_bisecting_scan_in_which_chi_or_two_axes_move_is_refused_with_the_axes_named(tmp_path, axis, fixed, words):
    if axis == 'omega and phi':
        # the loader refuses such a file already, naming the two
        with pytest.raises(Exception, match='more than one angle moves: omega, phi'):
            made(tmp_path, n=12, mode='bi', omega=STEPS[:12], chi=150.0, phi=10.0 + STEPS[:12],
                 **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([0.0])})
        return
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed, n=12)
    for call in (lambda: Integration.integrate([df], df.sample.UB, [[1, 0, 0]]),
                 lambda: Integration.visibleReflections([df], df.sample.UB),
                 lambda: Integration.rockingCurve(df, df.sample.UB, [1, 0, 0])):
        with pytest.raises(ValueError, match='bisecting.*' + words):
            quiet(call)


def test_normal_beam_goes_through_unchanged(tmp_path):
    df = made(tmp_path, n=12)
    ub = np.asarray(df.sample.UB, float)
    ubEff, a3Eff, frame = Integration._axisFrame(df, ub)
    assert frame is None
    assert ubEff is ub or np.array_equal(ubEff, ub)
    assert np.array_equal(a3Eff, np.asarray(df.A3, float).reshape(-1))


def test_the_planner_still_refuses_bisecting_scans(tmp_path):
    # the planner plans A3 ranges of normal beam; a scan about the vertical axis of the cradle is not planned (yet)
    from DMCpyZEBRA.gui import dmccore
    from zebraPanel import Crystal
    from zebraRefusals import CELL
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', 'omega', dict(chi=90.0, phi=215.0), n=12)
    with pytest.raises(ValueError, match='bisecting'):
        dmccore.reachableOnPanel(df, Crystal(UB.bMatrix(CELL)), (1, 1, 1))


@pytest.mark.parametrize('scan', sorted(TILTS))
def test_every_frame_of_a_scan_about_a_tilted_axis_maps_to_the_hkl_of_the_file(tmp_path, scan):
    """In the frame of the axis the crystal turns as in normal beam: UB_eff^-1 R(A3_eff) M q is, at every frame and pixel, the
    hkl of the package's own bisecting mapping (DataFile.calculateRotationMatrix), to 1e-9."""
    axis, fixed = TILTS[scan]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed, n=12)
    ub = np.asarray(df.sample.UB, float)
    ubEff, a3Eff, frame = Integration._axisFrame(df, ub)
    rotations = df.calculateRotationMatrix()
    q = np.asarray(df.q_temp, float).reshape(3, -1)
    for i in range(len(a3Eff)):
        own = np.linalg.solve(ub, rotations[:, :, i] @ q)
        tilted = np.linalg.solve(ubEff, UB.rotationA3(a3Eff[i]) @ frame @ q)
        np.testing.assert_allclose(tilted, own, atol=1e-9)


@pytest.mark.parametrize('scan', sorted(TILTS))
def test_a_reflection_in_a_scan_about_a_tilted_axis_is_predicted_at_the_frame_and_pixel_it_was_written_to(tmp_path, scan):
    axis, fixed = TILTS[scan]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed)
    ub = np.asarray(df.sample.UB, float)
    for row, column in PLACES:
        Q, _L = placedOn(df, axis, fixed, 24.0, row, column)
        seen = quiet(Integration.predictReflection, df, ub, np.linalg.solve(ub, Q))
        assert seen['step'] == len(STEPS) // 2 and seen['onDetector'], (row, column, seen)
        assert abs(seen['row'] - row) <= 0.3 and abs(seen['column'] - column) <= 0.3, (row, column, seen['row'], seen['column'])


@pytest.mark.parametrize('scan', ['phi at chi 150', 'phi at chi 120'])
@pytest.mark.parametrize('method', ['box', 'intArea', 'ellipsoid'])
def test_a_spot_of_known_weight_in_a_scan_about_a_tilted_axis_comes_out_as_S_L_over_k(tmp_path, scan, method):
    axis, fixed = TILTS[scan]
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    spots = [placedOn(probe, axis, fixed, 24.0, row, column) for row, column in PLACES]
    weights = [800.0, 1500.0, 3000.0, 5000.0]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed,
                   spots=[(Q, S, SIGMA ** 2 * np.eye(3)) for (Q, _L), S in zip(spots, weights)])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _L in spots]
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method, narrow=False, **SMALL)
    assert len(results) == len(PLACES)
    for (Q, L), S, hkl, (row, column) in zip(spots, weights, hkls, PLACES):
        r = one(results, hkl)
        assert abs(r['row'] - row) <= 1 and abs(r['column'] - column) <= 1, (r['row'], r['column'], row, column)
        assert abs(r['lorentz'] - L) < 1e-6 * L, (r['lorentz'], L)
        if L > LONG and method != 'intArea':     # intArea takes its window from the rocking curve it fits: within the scan
            assert r['edgeA3'], (row, column, L)
            continue
        assert not r['edgeA3'] and not r['edgeDetector']
        assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k, (row, column, r['intensity'] / (S * L / k))


@pytest.mark.parametrize('scan', ['phi at chi 150', 'phi at chi 120'])
@pytest.mark.parametrize('method', ['shape', 'gaussian'])
def test_a_tilted_spot_in_a_scan_about_a_tilted_axis_comes_out_as_S_L_over_k_with_its_own_shape(tmp_path, scan, method):
    axis, fixed = TILTS[scan]
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    spots = [placedOn(probe, axis, fixed, 24.0, row, column) for row, column in PLACES]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed,
                   spots=[(Q, S, covariance(Q, TILTED)) for (Q, _L), S in zip(spots, STRONG)])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _L in spots]
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    for (Q, L), S, hkl in zip(spots, STRONG, hkls):
        r = one(results, hkl)
        assert r['shapeFrom'] == 'own' and not r['edgeDetector'] and r['edgeA3'] == (L > LONG), (L, r['edgeA3'])
        assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k, r['intensity'] / (S * L / k)


@pytest.mark.parametrize('method', ['box', 'shape'])
def test_a_spot_near_the_blind_region_of_a_tilted_axis_comes_out_as_S_L_over_k(tmp_path, method):
    """Where the axis lies nearly in the scattering plane the spot crosses the sphere slowly: L about 5."""
    axis, fixed = TILTS['phi at chi 150']
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    (Q, L), = [placedOn(probe, axis, fixed, 24.0, *BLIND)]
    assert 3.5 < L < 7.0, L
    S = 3000.0
    shape = SIGMA ** 2 * np.eye(3) if method == 'box' else covariance(Q, TILTED)
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed, spots=[(Q, S, shape)])
    ub = np.asarray(df.sample.UB, float)
    k = float(df.Ki)
    settings = dict(narrow=False, **SMALL) if method == 'box' else {}
    r, = quiet(Integration.integrate, [df], ub, [np.linalg.solve(ub, Q)], method=method, **settings)
    assert not r['edgeA3'] and not r['edgeDetector']
    assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k, r['intensity'] / (S * L / k)


@pytest.mark.parametrize('scan', ['phi at chi 180', 'omega at chi 90'])
def test_on_a_vertical_axis_the_lorentz_factor_of_the_axis_is_that_of_normal_beam(tmp_path, scan):
    axis, fixed = SCANS[scan]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed, n=12)
    for row, column in PLACES:
        n = points(24.0, 0.0, row, column)
        n = n / np.linalg.norm(n)
        _Q, L = placedOn(df, axis, fixed, 24.0, row, column)
        assert abs(L - 1.0 / (abs(np.sin(np.arctan2(n[0], n[1]))) * np.cos(np.arcsin(n[2])))) < 1e-9 * L


@pytest.mark.parametrize('scan', ['phi at chi 180', 'phi at chi 0'])
def test_the_path_of_a_tilted_axis_gives_on_a_vertical_one_what_the_normal_beam_path_gives(tmp_path, monkeypatch, scan):
    axis, fixed = SCANS[scan]
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    spots = [placedOn(probe, axis, fixed, 24.0, row, column) for row, column in PLACES]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed,
                   spots=[(Q, S, covariance(Q, TILTED)) for (Q, _L), S in zip(spots, STRONG)])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _L in spots]
    for method in ('box', 'ellipsoid', 'profile', 'intArea', 'adaptive', 'shape', 'gaussian'):
        monkeypatch.setattr(Integration, '_VERTICAL_SHORTCUT', True)
        assert Integration._axisFrame(df, ub)[2] is None
        short = quiet(Integration.integrate, [df], ub, hkls, method=method)
        monkeypatch.setattr(Integration, '_VERTICAL_SHORTCUT', False)
        assert Integration._axisFrame(df, ub)[2] is not None
        general = quiet(Integration.integrate, [df], ub, hkls, method=method)
        assert len(general) == len(short) == len(PLACES)
        for a, b in zip(short, general):
            # a fit stops at its own tolerance: what it gives changes in the fifth digit with the last digits of its input
            within = 1e-4 if method in ('profile', 'intArea', 'gaussian') else 1e-6
            for name in ('intensity', 'sigma', 'row', 'column', 'lorentz'):
                assert abs(a[name] - b[name]) <= within * max(abs(a[name]), 1e-12), (method, name, a[name], b[name])
            assert Integration.flags(a) == Integration.flags(b), (method, Integration.flags(a), Integration.flags(b))


@pytest.mark.parametrize('name', ['predictReflection', 'visibleReflections', 'integrate', 'series', 'rockingCurve'])
def test_every_integration_call_runs_on_a_scan_about_a_tilted_axis(tmp_path, name):
    axis, fixed = TILTS['phi at chi 150']
    probe = bisecting(tmp_path, 'zebra2026n000009.hdf', axis, fixed, n=12)
    (Q, _L), = [placedOn(probe, axis, fixed, 24.0, *PLACES[0])]
    df = bisecting(tmp_path, 'zebra2026n000001.hdf', axis, fixed, spots=[(Q, 3000.0, SIGMA ** 2 * np.eye(3))])
    ub = np.asarray(df.sample.UB, float)
    hkl = np.linalg.solve(ub, Q)
    calls = {'predictReflection': lambda: Integration.predictReflection(df, ub, hkl),
             'visibleReflections': lambda: Integration.visibleReflections([df], ub),
             'integrate': lambda: Integration.integrate([df], ub, [hkl]),
             'series': lambda: Integration.series([df], ub, [hkl]),
             'rockingCurve': lambda: Integration.rockingCurve(df, ub, hkl)}
    assert quiet(calls[name]) is not None
