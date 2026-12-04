"""Integration on the flat panel of ZEBRA (UNVERIFIED geometry, flatPanel) against a forward model written from what a pixel
counts, not from the functions under test:

    C = m [flat + rho(Q) k^2 dOmega]

with rho the density in Q (sample frame), Q = R(A3) (k_f - k_i), m the monitor and dOmega the solid angle of the pixel: its area
times the cosine to the panel's normal over the distance squared. The files have no detector normalisation. A Gaussian rho of
weight S (its integral over d3Q) must come out as S L / k, L = 1 / (|sin gamma| cos nu) of the scattered beam. Made-up files;
the pixels are placed with my own rotations (zebraPanel.about), not with the package."""
import numpy as np
import pytest

from DMCpyZEBRA import DataSet, Integration, flatPanel
from zebraPanel import about
from zebraPredict import wide
from zebraRefusals import BI, D, load, made, quiet, window  # noqa: F401 (window is a fixture)

OMEGA = 20.0 + 0.2 * np.arange(150)                     # A3 from -20 down to -49.8, steps of 0.2 degrees
ARMS = [(24.0, 0.0), (24.0, 13.0), (-30.0, 10.0)]
#: mm: the made-up files say 538, and the package puts the panel at the file's distance less 20 mm
DISTANCE, SIZE, OFFSET = 518.0, (0.734, 1.4809), (128.0, 64.0)
SIGMA = 0.015                                           # 1/AA, of every blob: the radii of the region are four times this or more
PLACES = [(64, 128), (20, 40), (108, 216), (40, 200)]   # (row, column): the middle, and near the edges of the lit part
WEIGHTS = [800.0, 1500.0, 3000.0, 5000.0]
SMALL = dict(radial=0.06, transverse=0.06, vertical=0.08)   # DMC's radii: four sigma of the blobs, which are narrower than real spots
#: a spot like real ones (a streak tilted in A3 against the height): rms in 1/AA radial,
#: transverse and vertical at its Q, and the correlation of the transverse with the vertical
TILTED = (0.018, 0.03, 0.033, 0.6)
STRONG = [6000.0, 6000.0, 6000.0, 6000.0]


def zebraScan(folder, gamma, nu, name='zebra2026n000001.hdf'):
    return made(folder, name, n=len(OMEGA), omega=OMEGA, **{D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([nu])})


def R3(a3):
    c, s = np.cos(np.radians(a3)), np.sin(np.radians(a3))
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def points(gamma, nu, row, column):
    """Where pixels are (mm, 3 x the shape of row and column): the panel at the distance along the beam, raised by nu about x,
    turned by gamma about z."""
    row, column = np.broadcast_arrays(np.asarray(row, float), np.asarray(column, float))
    flat = np.stack([(column - OFFSET[0]) * SIZE[0], np.full(row.shape, DISTANCE), (row - OFFSET[1]) * SIZE[1]])
    return np.einsum('ij,j...->i...', about('gamma', gamma) @ about('nu', nu), flat)


def pixels(df):
    """Unit vector to every pixel and its solid angle: area times the cosine to the normal over r^2 = |n . p| / r^3."""
    rows, columns = np.meshgrid(np.arange(df.countShape[1]), np.arange(df.countShape[2]), indexing='ij')
    p = points(df.twoThetaPosition, df.nu, rows, columns)
    normal = np.cross(points(df.twoThetaPosition, df.nu, 0, 1) - points(df.twoThetaPosition, df.nu, 0, 0),
                      points(df.twoThetaPosition, df.nu, 1, 0) - points(df.twoThetaPosition, df.nu, 0, 0))
    r = np.linalg.norm(p, axis=0)
    return p / r, np.abs(np.einsum('i,irc->rc', normal, p)) / r ** 3


def placed(df, row, column, after=0.07):
    """Q (sample frame) that is on the Ewald sphere a little after the middle of the scan and scatters onto the middle of this
    pixel, that A3, and the Lorentz factor of its beam."""
    k = float(df.Ki)
    a3 = float(np.asarray(df.A3, float)[len(df.A3) // 2]) + after
    n = points(df.twoThetaPosition, df.nu, row, column)
    n = n / np.linalg.norm(n)
    gamma, nu = np.arctan2(n[0], n[1]), np.arcsin(n[2])
    return R3(a3) @ (k * n - [0.0, k, 0.0]), a3, 1.0 / (abs(np.sin(gamma)) * np.cos(nu))


def covariance(q, shape=TILTED):
    """The covariance in Q (sample frame) of a spot at q: rms radial, transverse and vertical, and the correlation of the last
    two."""
    radial = np.array([q[0], q[1], 0.0]) / np.hypot(q[0], q[1])
    axes = np.column_stack([radial, np.cross([0.0, 0.0, 1.0], radial), [0.0, 0.0, 1.0]])
    r, t, v, rho = shape
    return axes @ np.array([[r * r, 0.0, 0.0], [0.0, t * t, rho * t * v], [0.0, rho * t * v, v * v]]) @ axes.T


def synthetic(df, blobs, flat=2.0):
    """Counts of the whole scan for Gaussian blobs on a flat background, per monitor as above: [(Q, S)] isotropic with SIGMA,
    or [(Q, S, covariance)]."""
    k = float(df.Ki)
    direction, solid = pixels(df)
    lab = k * direction - np.array([0.0, k, 0.0]).reshape(3, 1, 1)
    y = np.full(df.countShape, float(flat))
    shapes = [np.linalg.inv(blob[2] if len(blob) > 2 else SIGMA ** 2 * np.eye(3)) for blob in blobs]
    for i, angle in enumerate(np.asarray(df.A3, float)):
        Q = np.einsum('ij,jrc->irc', R3(angle), lab)
        for blob, inverse in zip(blobs, shapes):
            d = Q - np.reshape(blob[0], (3, 1, 1))
            d2 = np.einsum('irc,ij,jrc->rc', d, inverse, d)
            if d2.min() < 64.0:
                y[i] += blob[1] * np.sqrt(np.linalg.det(inverse)) / (2 * np.pi) ** 1.5 * np.exp(-0.5 * d2) * k ** 2 * solid
    return y * np.asarray(df.monitor, float).reshape(-1, 1, 1)


def withBlobs(folder, gamma, nu):
    df = zebraScan(folder, gamma, nu)
    places = [placed(df, row, column) for row, column in PLACES]
    df._counts = synthetic(df, [(Q, S) for (Q, _a3, _L), S in zip(places, WEIGHTS)])
    ub = np.asarray(df.sample.UB, float)
    return df, ub, places, [np.linalg.solve(ub, Q) for Q, _a3, _L in places]


def tilted(folder, gamma, nu, weights=STRONG, places=PLACES, name='zebra2026n000001.hdf', shape=TILTED, after=0.07, **scan):
    """A scan with tilted spots (TILTED) of these weights at these pixels, `after` degrees after the middle of the scan; also the
    counts without noise."""
    df = made(folder, name, **dict({'n': len(OMEGA), 'omega': OMEGA, D + 'polar_angle': np.float64([gamma]),
                                    D + 'tilt_angle': np.float64([nu])}, **scan))
    spots = [placed(df, row, column, after) for row, column in places]
    expected = synthetic(df, [(Q, S, covariance(Q, shape)) for (Q, _a3, _L), S in zip(spots, weights) if S > 0])
    df._counts = expected.copy()
    ub = np.asarray(df.sample.UB, float)
    return df, ub, spots, [np.linalg.solve(ub, Q) for Q, _a3, _L in spots], expected


def trueShape(df, expected, a3, row, column, flat=2.0):
    """Centre and covariance in (A3 in degrees, row, column) of what a spot adds to the flat background, by brute force from
    the counts without noise: what the package is to find."""
    net = expected / np.asarray(df.monitor, float).reshape(-1, 1, 1) - flat
    A3 = np.asarray(df.A3, float)
    steps = np.abs(A3 - a3) < 8.0
    rows = np.arange(max(int(row) - 40, 0), min(int(row) + 41, net.shape[1]))
    columns = np.arange(max(int(column) - 60, 0), min(int(column) + 61, net.shape[2]))
    part = net[steps][:, rows][:, :, columns]
    grid = np.meshgrid(A3[steps], rows, columns, indexing='ij')
    w = part / part.sum()
    centre = np.array([(w * x).sum() for x in grid])
    d = [x - m for x, m in zip(grid, centre)]
    return centre, np.array([[(w * a * b).sum() for b in d] for a in d])


def correlation(c):
    return c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]), c[0, 2] / np.sqrt(c[0, 0] * c[2, 2]), c[1, 2] / np.sqrt(c[1, 1] * c[2, 2])


def one(results, hkl):
    return [r for r in results if np.allclose(r['hkl'], hkl)][0]


@pytest.mark.parametrize('method', ['box', 'intArea', 'ellipsoid'])
@pytest.mark.parametrize('gamma, nu', ARMS)
def test_a_reflection_of_known_weight_comes_out_as_S_L_over_k(tmp_path, gamma, nu, method):
    df, ub, places, hkls = withBlobs(tmp_path, gamma, nu)
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method, narrow=False, **SMALL)
    assert len(results) == len(PLACES)
    for (Q, a3, L), S, hkl in zip(places, WEIGHTS, hkls):
        r = [r for r in results if np.allclose(r['hkl'], hkl)][0]
        assert np.isfinite(r['sigma']) and r['sigma'] > 0 and not r['edgeA3'] and not r['edgeDetector']
        assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k, (r['row'], r['column'], r['intensity'], S * L / k)
        assert abs(r['F2'] - S / k) < 0.01 * S / k


def test_with_counting_noise_the_intensity_is_within_three_sigma(tmp_path):
    df, ub, places, hkls = withBlobs(tmp_path, 24.0, 13.0)
    df._counts = np.random.default_rng(3).poisson(df._counts / 50.0).astype(float)      # monitor of about 20: few counts
    k = float(df.Ki)
    for r, (Q, a3, L), S in zip(quiet(Integration.integrate, [df], ub, hkls, method='intArea', narrow=False, **SMALL), places, WEIGHTS):
        assert abs(50.0 * r['intensity'] - S * L / k) < 3.0 * 50.0 * r['sigma']


@pytest.mark.parametrize('gamma, nu', ARMS)
def test_a_reflection_is_predicted_at_the_A3_and_the_pixel_its_Bragg_beam_meets(tmp_path, gamma, nu):
    df = zebraScan(tmp_path, gamma, nu)
    ub = np.asarray(df.sample.UB, float)
    for row, column in PLACES:
        Q, a3, L = placed(df, row, column)
        seen = Integration.predictReflection(df, ub, np.linalg.solve(ub, Q))
        assert seen['inScan'] and seen['onDetector'] and abs(seen['a3'] - a3) < 1e-6
        assert abs(seen['row'] - row) < 1e-6 and abs(seen['column'] - column) < 1e-6 and abs(seen['lorentz'] - L) < 1e-9 * L


@pytest.mark.parametrize('gamma, nu', ARMS)
def test_every_reflection_predict_lists_is_integrated(tmp_path, gamma, nu):
    df = wide(tmp_path, gamma, nu)
    ub = np.asarray(df.sample.UB, float)
    listed = Integration.visibleReflections([df], ub)
    results = quiet(Integration.integrate, [df], ub, listed, method='box')
    assert len(listed) > 3
    assert sorted(tuple(r['hkl']) for r in results) == sorted(tuple(float(v) for v in hkl) for hkl in listed)


def test_the_solid_angle_setting_changes_nothing_on_ZEBRA(tmp_path):
    df, ub, places, hkls = withBlobs(tmp_path, 24.0, 0.0)
    on, off = [quiet(Integration.integrate, [df], ub, hkls, method='box', solidAngle=flag, **SMALL) for flag in (True, False)]
    assert [r['intensity'] for r in on] == [r['intensity'] for r in off]


def test_a_flat_field_divides_the_counts_and_the_integrated_ones_no_longer_say_uncorrected(tmp_path, monkeypatch):
    df, ub, places, hkls = withBlobs(tmp_path, 24.0, 0.0)
    field = 0.8 + 0.4 * np.random.default_rng(1).random(df.countShape[1:])
    df._counts = df._counts * field
    monkeypatch.setattr(flatPanel, 'FLAT_FIELD', field)
    k = float(df.Ki)
    for r, (Q, a3, L), S in zip(quiet(Integration.integrate, [df], ub, hkls, method='box', narrow=False, **SMALL), places, WEIGHTS):
        assert abs(r['intensity'] - S * L / k) < 0.01 * S * L / k
    words = flatPanel.integrationStatus()
    assert flatPanel.EFFICIENCY not in words and flatPanel.UNVERIFIED in words and flatPanel.EFFICIENCY in flatPanel.status()


# --- the region from the spot's own shape, a 3D Gaussian, windows inside the scan

@pytest.mark.parametrize('method', ['shape', 'gaussian'])
@pytest.mark.parametrize('gamma, nu', ARMS)
def test_a_tilted_spot_comes_out_as_S_L_over_k_with_the_shape_it_has(tmp_path, gamma, nu, method):
    df, ub, spots, hkls, expected = tilted(tmp_path, gamma, nu)
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    assert len(results) == len(PLACES)
    for (Q, a3, L), S, hkl, (row, column) in zip(spots, STRONG, hkls, PLACES):
        r = one(results, hkl)
        assert r['method'] == method and r['shapeFrom'] == 'own'
        assert not r['edgeA3'] and not r['edgeDetector'] and r['masked'] <= Integration.MASKED_LIMIT and np.isfinite(r['sigma'])
        assert abs(r['intensity'] - S * L / k) < 0.003 * S * L / k, (row, column, r['intensity'] / (S * L / k))
        centre, true = trueShape(df, expected, a3, row, column)
        widths = np.sqrt(np.diag(true))
        np.testing.assert_allclose(np.sqrt(np.diag(r['covariance'])), widths, rtol=0.1)
        np.testing.assert_allclose(correlation(r['covariance']), correlation(true), atol=0.1)
        assert np.all(np.abs(np.asarray(r['spotCentre']) - centre) < 0.1 * widths)


def test_the_A3_against_height_tilt_of_a_spot_is_found_with_its_sign(tmp_path):
    for sign in (1.0, -1.0):
        df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1],
                                               name='zebra2026n00000%d.hdf' % (2 if sign > 0 else 3), shape=TILTED[:3] + (sign * 0.6,))
        r = quiet(Integration.integrate, [df], ub, hkls, method='shape')[0]
        _centre, true = trueShape(df, expected, spots[0][1], *PLACES[0])
        assert abs(correlation(true)[0]) > 0.3 and np.sign(correlation(r['covariance'])[0]) == np.sign(correlation(true)[0])


def test_with_counting_noise_weak_spots_take_the_shape_of_strong_ones_and_are_neither_high_nor_low(tmp_path):
    # weak reflections take the shape of strong neighbours, not their own, so that they are not biased
    # (Lehmann and Larsen: weak ones 17 % low when the region follows their own counts). The strong spots are in one scan and the
    # weak ones in another with the same arm and A3, so that each weak one has a strong one where it is on the panel.
    # I/sigma about 200 and 4 with these weights and counts: the strong ones have an error of half a per cent, above the
    # systematic one of a sum on a spot that is not quite a Gaussian in A3, row and column (0.1 % without noise)
    strong, ub, spots, hkls, high = tilted(tmp_path, 24.0, 13.0, weights=[30.0] * 4)
    weak, _ub, _spots, _hkls, low = tilted(tmp_path, 24.0, 13.0, weights=[0.3, 0.3, 0.3, 0.3], name='zebra2026n000002.hdf')
    k, scale, draws = float(strong.Ki), 20.0, 40
    rng = np.random.default_rng(7)
    pulls = dict((method, {'own': [], 'neighbours': []}) for method in ('shape', 'gaussian'))
    for _draw in range(draws):
        strong._counts = rng.poisson(high / scale).astype(float)
        weak._counts = rng.poisson(low / scale).astype(float)
        for method in pulls:
            results = quiet(Integration.integrate, [strong, weak], ub, hkls, method=method)
            for (Q, a3, L), hkl in zip(spots, hkls):
                for index, S in ((0, 30.0), (1, 0.3)):
                    r = [r for r in results if np.allclose(r['hkl'], hkl) and r['fileIndex'] == index][0]
                    assert r['shapeFrom'] == ('own' if index == 0 else 'neighbours')
                    pulls[method][r['shapeFrom']].append((scale * r['intensity'] - S * L / k) / (scale * r['sigma']))
    for method, kinds in pulls.items():
        for kind, values in kinds.items():
            values = np.array(values)
            # within two sigma as often as a normal error is, and no bias: the mean pull within three of its errors
            assert np.mean(np.abs(values) <= 2.0) > 0.9, (method, kind, values)
            assert abs(values.mean()) < 3.0 / np.sqrt(len(values)), (method, kind, values.mean())
            assert 0.75 < values.std() < 1.3, (method, kind, values.std())


def test_a_weak_spot_takes_the_shape_of_the_strong_ones_round_it_on_the_panel(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.0] + STRONG[1:])
    weakQ, a3, L = spots[0]
    df._counts = expected + synthetic(df, [(weakQ, 0.1, covariance(weakQ))], flat=0.0)
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], ub, hkls, method=method)
        assert [one(results, hkl)['shapeFrom'] for hkl in hkls] == ['neighbours', 'own', 'own', 'own']
        _centre, true = trueShape(df, synthetic(df, [(weakQ, 1.0, covariance(weakQ))]), a3, *PLACES[0])
        np.testing.assert_allclose(np.sqrt(np.diag(one(results, hkls[0])['covariance'])), np.sqrt(np.diag(true)), rtol=0.25)


def test_a_strong_spot_partly_masked_by_the_edge_of_the_lit_part_keeps_its_own_shape(tmp_path):
    # its own shape settles, and a few per cent of its ellipsoid are masked
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=[(15, 128)])
    for method in ('shape', 'gaussian'):
        r = quiet(Integration.integrate, [df], ub, hkls, method=method)[0]
        assert r['shapeFrom'] == 'own' and 'masked' in Integration.flags(r)


def test_without_a_strong_spot_the_shape_is_that_of_the_radii_and_says_so(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.01, 0.01, 0.01, 0.01])
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], ub, hkls, method=method)
        assert len(results) == 4 and all(r['shapeFrom'] == 'radii' for r in results)
        # the region of the radii, now taller: 0.24 1/AA up, a third of that a standard deviation (more than 4 rows here)
        assert method == 'gaussian' or all(np.sqrt(r['covariance'][1, 1]) > 4.0 for r in results)


@pytest.mark.parametrize('method', ['box', 'intArea', 'profile', 'adaptive'])
def test_a_window_wider_than_the_scan_gives_no_intensity_and_says_why_and_is_drawn_inside_the_scan(tmp_path, method):
    short = 20.0 + 0.2 * np.arange(12)                  # 2.2 degrees; the window of DMC's radii is wider
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1], n=len(short), omega=short)
    r = quiet(Integration.integrate, [df], ub, hkls, method=method)[0]
    assert not np.isfinite(r['intensity']) and not np.isfinite(r['sigma']) and r['noBackground'] is True
    assert 'noBackground' in Integration.flags(r)
    a3 = np.sort(np.asarray(df.A3, float))
    views = Integration.regionImages(df, r)
    for x, _y, _kind in views['outlines']['a3Height']:
        assert a3[0] - 0.1 - 1e-5 <= min(x) and max(x) <= a3[-1] + 0.1 + 1e-5      # half a step; A3 is float32
    whole, _ub, _spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1], name='zebra2026n000002.hdf')
    r = quiet(Integration.integrate, [whole], ub, hkls, method=method)[0]
    assert np.isfinite(r['intensity']) and not r.get('noBackground') and 'noBackground' not in Integration.flags(r)


def test_the_region_of_the_shape_is_drawn_as_its_tilted_ellipse_three_widths_out(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    r = quiet(Integration.integrate, [df], ub, hkls, method='shape')[0]
    views = Integration.regionImages(df, r)
    assert views['exact'] is True
    c = np.asarray(r['covariance'])
    peak = [(x, y) for x, y, kind in views['outlines']['a3Height'] if kind == 'peak'][0]
    x, y = np.asarray(peak[0]), np.asarray(peak[1])
    assert abs(0.5 * np.ptp(x) - Integration.SHAPE_PEAK * np.sqrt(c[0, 0])) < 0.02 * np.ptp(x)
    assert abs(0.5 * np.ptp(y) - Integration.SHAPE_PEAK * np.sqrt(c[1, 1]) * SIZE[1]) < 0.02 * np.ptp(y)
    top = int(np.argmax(y))
    assert np.sign(x[top] - x.mean()) == np.sign(c[0, 1])          # tilted as the spot is
    shell = [(x, y) for x, y, kind in views['outlines']['a3Height'] if kind == 'background'][0]
    assert abs(np.ptp(shell[0]) / np.ptp(x) - Integration.SHAPE_SHELL / Integration.SHAPE_PEAK) < 0.02


def test_ZEBRA_integrates_with_the_shape_by_default_and_DMC_keeps_intArea_and_its_methods(tmp_path, monkeypatch):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    assert quiet(Integration.integrate, [df], ub, hkls)[0]['method'] == 'shape'
    assert Integration.defaultMethod() == 'shape'
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    assert Integration.defaultMethod() == 'intArea'


def test_on_ZEBRA_the_vertical_radius_is_0_24_by_default_and_DMC_keeps_its_own(tmp_path, monkeypatch):
    # spots on ZEBRA are tall: 5 to 6.5 rows rms on the scans tried, about 0.08 1/AA; the other two radii stay DMC's
    df, ub, places, hkls = withBlobs(tmp_path, 24.0, 0.0)
    given = dict(radial=0.06, transverse=0.06, vertical=0.24)
    alone, told = [quiet(Integration.integrate, [df], ub, hkls[:1], method='box', **radii)[0] for radii in ({}, given)]
    assert alone['region'] == told['region'] and alone['intensity'] == told['intensity']
    assert Integration.defaultRadii() == (0.06, 0.06, 0.24)
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    assert Integration.defaultRadii() == (0.06, 0.06, 0.08)


def test_the_tab_starts_on_ZEBRA_with_the_shape_and_DMCs_radii_and_on_DMC_as_it_was(window, monkeypatch):
    tab = window.integrateTab
    assert tab.method() == 'shape' and tab.methods == ('intArea', 'profile', 'box', 'adaptive', 'ellipsoid', 'shape', 'gaussian')
    assert tab.methodButtons['gaussian'].text() == '3D Gaussian'
    assert [box.value() for box in (tab.radial, tab.transverse, tab.vertical)] == pytest.approx([0.06, 0.06, 0.24])
    assert 'three times' not in tab.radial.toolTip()
    assert (tab.searchA3.value(), tab.searchPixels.value()) == (Integration.SEARCH_A3, Integration.SEARCH_PIXELS)
    assert 'shift (A3 row col)' in [tab.table.horizontalHeaderItem(i).text() for i in range(tab.table.columnCount())]
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    dmc = window.gui.MainWindow('')
    try:
        other = dmc.integrateTab
        assert other.method() == 'intArea' and other.methods == ('intArea', 'profile', 'box', 'adaptive', 'ellipsoid')
        assert set(other.methodButtons) == set(other.methods)
        assert [box.value() for box in (other.radial, other.transverse, other.vertical)] == pytest.approx([0.06, 0.06, 0.08])
        assert not hasattr(other, 'searchA3') and other.table.columnCount() == len(other.COLUMNS)
    finally:
        dmc.viewerTab.discard()
        dmc.interactiveTab.discard()
        dmc.filesTab.shutdown()


def test_the_peak_and_the_shell_of_the_shape_are_settings_3_and_4_5_by_default_and_used(window, tmp_path, monkeypatch):
    tab = window.integrateTab
    assert (tab.peakSigmas.value(), tab.shellSigmas.value()) == (3.0, 4.5)
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('%.7f %.7f %.7f' % tuple(hkls[0]))
    tab.peakSigmas.setValue(4.0)
    tab.shellSigmas.setValue(6.0)
    quiet(tab.integrate)
    r = tab.results[0]
    assert window.complaints == [] and r['method'] == 'shape'
    assert abs(r['curve']['half'] - 4.0 * np.sqrt(r['covariance'][0, 0])) < 1e-9 and r['region']['shell'] == pytest.approx(1.5)
    tab.shellSigmas.setValue(3.5)                   # not beyond the peak: said, and nothing integrated
    quiet(tab.integrate)
    assert window.complaints and 'shell' in window.complaints[-1]
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    dmc = window.gui.MainWindow('')
    try:
        assert not hasattr(dmc.integrateTab, 'peakSigmas')
    finally:
        dmc.viewerTab.discard()
        dmc.interactiveTab.discard()
        dmc.filesTab.shutdown()


def test_a_shell_that_does_not_reach_beyond_the_peak_is_refused_with_words(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    for peak, shell in ((3.0, 3.0), (4.0, 3.5), (0.0, 4.5)):
        with pytest.raises(ValueError, match='shell'):
            Integration.integrate([df], ub, hkls, method='shape', peakSigmas=peak, shellSigmas=shell)


def test_the_tab_says_where_the_error_of_the_shape_is_too_small(window):
    # no correction of sigma: the limit is said where users see it
    tab = window.integrateTab
    assert '18 %' in tab.methodButtons['shape'].toolTip() and 'right' in tab.methodButtons['gaussian'].toolTip()
    assert '18 %' in tab.HELP_ZEBRA


def test_on_ZEBRA_shape_3D_Gaussian_and_intArea_are_shown_and_the_other_methods_are_in_the_settings(window, tmp_path, monkeypatch):
    # after an evaluation of the methods against a known structure
    tab = window.integrateTab
    shown = [w for w in tab.methodButtons.values() if w.parent() is tab.methodButtons['shape'].parent()]
    assert sorted(w.text() for w in shown) == sorted(['shape', '3D Gaussian', 'intArea']) and tab.method() == 'shape'
    others = [name for name, w in tab.methodButtons.items() if w.window() is tab.settingsDialog]
    assert sorted(others) == sorted(['box', 'ellipsoid', 'profile', 'adaptive'])
    assert len(tab.methodGroup.buttons()) == 7 and tab.methods == ('intArea', 'profile', 'box', 'adaptive', 'ellipsoid', 'shape', 'gaussian')
    # one choice among all seven, wherever its button is, and a method from the settings works as before
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('%.7f %.7f %.7f' % tuple(hkls[0]))
    tab.methodButtons['box'].setChecked(True)
    assert tab.method() == 'box' and not tab.methodButtons['shape'].isChecked()
    quiet(tab.integrate)
    assert window.complaints == [] and tab.results[0]['method'] == 'box'
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    dmc = window.gui.MainWindow('')
    try:
        other = dmc.integrateTab
        row = other.methodButtons['box'].parent()
        assert all(w.parent() is row and w.window() is not other.settingsDialog for w in other.methodButtons.values())
        assert sorted(other.methodButtons) == sorted(['box', 'ellipsoid', 'profile', 'intArea', 'adaptive'])
    finally:
        dmc.viewerTab.discard()
        dmc.interactiveTab.discard()
        dmc.filesTab.shutdown()


def test_shape_and_gaussian_are_refused_on_DMC_where_they_are_not_tried(tmp_path, monkeypatch):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    for method in ('shape', 'gaussian'):
        with pytest.raises(ValueError, match='ZEBRA'):
            Integration.integrate([df], ub, hkls, method=method)


def test_a_bisecting_scan_is_refused_with_words(tmp_path):
    ds = DataSet.DataSet([made(tmp_path, **BI)])
    with pytest.raises(ValueError, match='bisecting'):
        quiet(Integration.integrate, ds, ds[0].sample.UB, [[1, 0, 0]])


def test_the_integrate_tab_integrates_a_ZEBRA_scan_draws_it_and_writes_files_that_say_UNVERIFIED(window, tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.integrateTab
    assert not tab.solidAngleBox.isEnabled() and not tab.solidAngleBox.isChecked()
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(hkl) for hkl in hkls))
    for method in ('shape', 'gaussian', 'box'):
        tab.methodButtons[method].setChecked(True)
        quiet(tab.integrate)
        assert window.complaints == [] and tab.table.rowCount() == len(PLACES)
        tab.regionBox.setChecked(True)
        tab.table.selectRow(0)
        quiet(tab._replot)
        assert window.complaints == [] and len([ax for ax in tab.canvas.figure.axes if ax.get_visible()]) == 4
    for name in ('z.txt', 'z.int'):
        quiet(tab.exportTo, str(tmp_path / name))
        assert window.complaints == [] and flatPanel.UNVERIFIED in (tmp_path / name).read_text(encoding='utf8').splitlines()[0]


# --- integrate at the peak, not at the UB; taller regions on ZEBRA

#: a tall spot as on ZEBRA (5.5 rows rms up), tilted in A3 against the height: rms 1/AA radial, transverse, vertical, correlation
TALL = (0.015, 0.012, 0.08, 0.6)
TALL_PLACES = [(64, 128), (50, 60), (80, 200)]


def beside(ub, spots, shift=(0.0, 0.024, 0.12)):
    """hkl predicted beside the spots, as by a UB that is off: Q moved by `shift` (1/AA radial, transverse, vertical at the spot;
    two widths across, one and a half up)."""
    out = []
    for Q, _a3, _L in spots:
        radial = np.array([Q[0], Q[1], 0.0]) / np.hypot(Q[0], Q[1])
        axes = np.column_stack([radial, np.cross([0.0, 0.0, 1.0], radial), [0.0, 0.0, 1.0]])
        out.append(np.linalg.solve(ub, Q + axes @ np.asarray(shift)))
    return out


def truth(df, ub, hkl, a3, row, column):
    """(A3, row, column) of the spot less those of its prediction."""
    seen = Integration.predictReflection(df, ub, hkl)
    return np.array([a3, row, column]) - [seen['a3'], seen['row'], seen['column']]


@pytest.mark.parametrize('method', ['box', 'intArea', 'shape', 'gaussian'])
def test_a_spot_beside_its_prediction_is_found_and_integrated_where_it_is(tmp_path, method):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:3], places=TALL_PLACES, shape=TALL)
    k = float(df.Ki)
    wrong = beside(ub, spots)
    results = quiet(Integration.integrate, [df], ub, wrong, method=method)
    assert len(results) == len(TALL_PLACES)
    for (Q, a3, L), S, hkl, (row, column) in zip(spots, STRONG, wrong, TALL_PLACES):
        r = one(results, hkl)
        assert r['moved'] and not r['twoPeaks'] and not r['peakNotFound'] and 'moved' in Integration.flags(r)
        off = truth(df, ub, hkl, a3, row, column)
        assert np.all(np.abs(np.asarray(r['shift']) - off) <= [0.1, 1.0, 1.0]), (method, r['shift'], off)
        assert abs(r['intensity'] - S * L / k) < 0.02 * S * L / k, (method, row, column, r['intensity'] / (S * L / k))


def test_a_weak_spot_beside_its_prediction_is_found_when_it_stands_out_and_else_the_prediction_is_kept(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.5, 0.004], places=TALL_PLACES[:2], shape=TALL)
    k = float(df.Ki)
    wrong = beside(ub, spots)
    for method in ('box', 'shape'):
        results = quiet(Integration.integrate, [df], ub, wrong, method=method)
        weak, absent = one(results, wrong[0]), one(results, wrong[1])
        assert weak['moved'] and not weak['peakNotFound'] and weak['searchSignificance'] > Integration.SEARCH_SIGNIFICANCE
        off = truth(df, ub, wrong[0], spots[0][1], *TALL_PLACES[0])
        assert np.all(np.abs(np.asarray(weak['shift']) - off) <= [0.1, 1.5, 1.5]), (method, weak['shift'], off)
        assert abs(weak['intensity'] - 0.5 * spots[0][2] / k) < 3.0 * weak['sigma'] + 0.02 * 0.5 * spots[0][2] / k
        # far too weak to stand out: integrated where it is predicted, and said
        assert absent['peakNotFound'] and absent['shift'] is None and not absent['moved'] and 'peakNotFound' in Integration.flags(absent)
        seen = Integration.predictReflection(df, ub, wrong[1])
        centre = absent['region']['centre'][0] if method == 'box' else absent['spotCentre'][0]
        assert abs(centre - seen['a3']) < 1e-6 or method == 'shape'


def test_an_empty_window_in_noise_is_seldom_taken_for_a_peak(tmp_path):
    # the search looks at many places; its threshold must allow for that, or an absent reflection is integrated on its noise
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.0] * 4, shape=TALL)
    rng = np.random.default_rng(5)
    found, values = 0, []
    for _draw in range(25):
        df._counts = rng.poisson(expected / 20.0).astype(float)
        for r in quiet(Integration.integrate, [df], ub, hkls, method='box'):
            found += not r['peakNotFound']
            values.append(r['intensity'] / r['sigma'])
    assert found <= 0.05 * len(values), found
    assert abs(np.mean(values)) < 3.0 / np.sqrt(len(values))


def test_two_peaks_in_the_window_are_said_and_the_prediction_is_kept(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:2], places=[(64, 120), (64, 135)], shape=TALL)
    for method in ('box', 'shape'):
        r = one(quiet(Integration.integrate, [df], ub, hkls[:1], method=method), hkls[0])
        assert r['twoPeaks'] and 'twoPeaks' in Integration.flags(r) and r['shift'] is None and not r['moved']


@pytest.mark.parametrize('method', ['shape', 'gaussian'])
def test_a_strong_spot_cut_by_the_end_of_the_scan_still_gives_its_own_shape(tmp_path, method):
    # a strong spot whose region reaches past the scan: that must not stop its own shape
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=TALL_PLACES[:1], shape=TALL, after=14.4)
    k = float(df.Ki)
    r = quiet(Integration.integrate, [df], ub, hkls, method=method)[0]
    assert r['shapeFrom'] == 'own' and r['edgeA3']
    # the part beyond the scan comes from the Gaussian: an extrapolation, and the result says edgeA3
    assert abs(r['intensity'] - STRONG[0] * spots[0][2] / k) < 0.05 * STRONG[0] * spots[0][2] / k, r['intensity'] / (STRONG[0] * spots[0][2] / k)


def test_the_search_is_a_setting_and_off_when_both_are_0(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=TALL_PLACES[:1], shape=TALL)
    wrong = beside(ub, spots)
    r = quiet(Integration.integrate, [df], ub, wrong, method='box', searchA3=0.0, searchPixels=0)[0]
    assert r['shift'] is None and not r['moved'] and not r['peakNotFound']
    seen = Integration.predictReflection(df, ub, wrong[0])
    assert abs(r['region']['centre'][0] - seen['a3']) < 1e-6
