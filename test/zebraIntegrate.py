# SPDX-License-Identifier: GPL-3.0-or-later
"""Integration on the flat panel of ZEBRA (UNVERIFIED geometry, flatPanel) against a forward model written from what a pixel
counts, not from the functions under test:

    C = m [flat + rho(Q) k^2 dOmega]

with rho the density in Q (sample frame), Q = R(A3) (k_f - k_i), m the monitor and dOmega the solid angle of the pixel: its area
times the cosine to the panel's normal over the distance squared. The files have no detector normalisation. A Gaussian rho of
weight S (its integral over d3Q) must come out as S L / k, L = 1 / (|sin gamma| cos nu) of the scattered beam. Made-up files;
the pixels are placed with my own rotations (zebraPanel.about), not with the package."""
import numpy as np
import pytest

from DMCpyZEBRA import UB, DataSet, Integration, flatPanel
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


# --- masked: the share of the spot on masked pixel-steps, not of the region

BOX_FAMILY = ['box', 'profile', 'intArea', 'adaptive', 'ellipsoid']


def compact(df, q, pixels=2.0, a3Steps=1.5):
    """The covariance in Q of a spot `pixels` pixels (rms) on the panel and `a3Steps` A3 steps (rms) in the scan."""
    k = float(df.Ki)
    step = abs(OMEGA[1] - OMEGA[0])
    return covariance(q, (k * pixels * SIZE[0] / DISTANCE, np.hypot(q[0], q[1]) * np.deg2rad(a3Steps * step),
                          k * pixels * SIZE[1] / DISTANCE, 0.0))


def oneSpot(folder, row, column=128, weight=6000.0):
    df = zebraScan(folder, 24.0, 13.0)
    Q, a3, L = placed(df, row, column)
    df._counts = synthetic(df, [(Q, weight, compact(df, Q))])
    ub = np.asarray(df.sample.UB, float)
    return df, ub, weight * L / float(df.Ki), np.linalg.solve(ub, Q)


@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_clean_spot_four_sigma_inside_the_lit_part_lost_nothing_where_its_region_reaches_the_mask(tmp_path, method):
    df, ub, truth, hkl = oneSpot(tmp_path, flatPanel.LIT_ROWS[0] + 8)
    r = quiet(Integration.integrate, [df], ub, [hkl], method=method)[0]
    assert r['region']['rows'][0] < flatPanel.LIT_ROWS[0], r['region']['rows']
    assert r['masked'] < Integration.MASKED_LIMIT and 'masked' not in Integration.flags(r), (method, r['masked'])
    assert abs(r['intensity'] - truth) < 0.02 * truth, (method, r['intensity'] / truth)


@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_spot_half_off_the_lit_part_lost_half_and_is_flagged(tmp_path, method):
    df, ub, truth, hkl = oneSpot(tmp_path, flatPanel.LIT_ROWS[0])
    r = quiet(Integration.integrate, [df], ub, [hkl], method=method)[0]
    assert 0.35 < r['masked'] < 0.65 and 'masked' in Integration.flags(r), (method, r['masked'])


@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_spot_in_a_region_that_is_all_lit_lost_nothing(tmp_path, method):
    df, ub, truth, hkl = oneSpot(tmp_path, 64)
    r = quiet(Integration.integrate, [df], ub, [hkl], method=method)[0]
    assert flatPanel.LIT_ROWS[0] <= r['region']['rows'][0] and r['region']['rows'][1] <= flatPanel.LIT_ROWS[1] + 1
    assert r['masked'] == 0.0 and 'masked' not in Integration.flags(r), (method, r['masked'])


def lowMonitor(folder):
    """The scan of `zebraScan` with the monitor 2.8e-6 of it: counts like a weak real scan (the benchmark's ZEBRA baseline)."""
    df = zebraScan(folder, 24.0, 13.0)
    return made(folder, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
                **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0]),
                   'entry1__control__Monitor': np.float32(np.asarray(df.monitor, float) * 2.8e-6)})


def spread(folder, layout):
    """Spots of `compact` at (row, column, weight, A3 after the middle of the scan), counts without noise."""
    df = lowMonitor(folder)
    spots = [placed(df, row, column, after) for row, column, _weight, after in layout]
    df._counts = synthetic(df, [(Q, weight, compact(df, Q)) for (Q, _a3, _L), (_r, _c, weight, _a) in zip(spots, layout)])
    ub = np.asarray(df.sample.UB, float)
    return df, ub, [np.linalg.solve(ub, Q) for Q, _a3, _L in spots]


@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_weak_spot_four_sigma_inside_the_lit_part_lost_nothing_by_the_widths_of_the_strong_ones(tmp_path, method):
    layout = [(64, 60, 6000.0, -6.0), (64, 200, 6000.0, -2.0), (flatPanel.LIT_ROWS[0] + 8, 40, 6000.0, 2.0),
              (flatPanel.LIT_ROWS[0] + 8, 128, 30.0, 6.0)]
    df, ub, hkls = spread(tmp_path, layout)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    weak, edge = one(results, hkls[3]), one(results, hkls[2])
    assert weak['intensity'] < 3.0 * weak['sigma'] and weak['region']['rows'][0] < flatPanel.LIT_ROWS[0], \
        (weak['intensity'] / weak['sigma'], weak['region']['rows'])
    for r in (weak, edge):
        assert r['masked'] < Integration.MASKED_LIMIT and 'masked' not in Integration.flags(r), (method, r['masked'])


@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_weak_spot_half_off_the_lit_part_lost_half_by_the_widths_of_the_strong_ones_and_is_flagged(tmp_path, method):
    layout = [(64, 60, 6000.0, -6.0), (64, 200, 6000.0, -2.0), (flatPanel.LIT_ROWS[0], 128, 30.0, 6.0)]
    df, ub, hkls = spread(tmp_path, layout)
    weak = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[2])
    assert weak['intensity'] < 3.0 * weak['sigma'], weak['intensity'] / weak['sigma']
    assert 0.35 < weak['masked'] < 0.65 and 'masked' in Integration.flags(weak), (method, weak['masked'])


@pytest.mark.parametrize('method', ['box', 'profile', 'intArea', 'adaptive'])
def test_a_second_spot_no_reflection_predicts_in_the_box_gives_no_share_from_a_fit_to_both(tmp_path, method):
    df = zebraScan(tmp_path, 24.0, 13.0)
    Q, a3, L = placed(df, flatPanel.LIT_ROWS[0] + 8, 128)
    other, _a3, _L = placed(df, flatPanel.LIT_ROWS[0] + 22, 128)
    df._counts = synthetic(df, [(Q, 6000.0, compact(df, Q)), (other, 1000.0, compact(df, other))])
    ub = np.asarray(df.sample.UB, float)
    r = quiet(Integration.integrate, [df], ub, [np.linalg.solve(ub, Q)], method=method)[0]
    rows, columns = r['region']['rows'], r['region']['columns']
    lit = ~flatPanel.edgeMask()[rows[0]:rows[1], columns[0]:columns[1]]
    count = 1.0 - lit.sum() / float(lit.size)
    assert r['region']['rows'][1] > flatPanel.LIT_ROWS[0] + 22 and count > Integration.MASKED_LIMIT, (r['region'], count)
    assert r['masked'] < Integration.MASKED_LIMIT or abs(r['masked'] - count) < 1e-9, (method, r['masked'], count)



@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_strong_spot_on_a_background_that_rises_and_falls_along_A3_in_its_region_keeps_the_share_of_its_gaussian(tmp_path, method):
    # a hump of background along A3 three times as wide as the spot, a twentieth of its peak, about it in A3 and on the
    # panel: the background of the detector, from the frames away from the reflections, does not take it away, and a
    # constant under the spot does not follow it; over the whole region beyond the spot it adds up to more than a tenth of
    # the spot as the noise does not (a whole-region check refused the fits of DMC's adaptive windows, and the share
    # became the count share). Two strong whole spots far away in A3 give the file its covariance.
    df = zebraScan(tmp_path, 24.0, 13.0)
    layout = [(64, 60, -6.0), (64, 200, -4.0), (flatPanel.LIT_ROWS[0] + 8, 128, 4.0)]
    spots = [placed(df, row, column, after) for row, column, after in layout]
    df._counts = synthetic(df, [(Q, 6000.0, compact(df, Q)) for Q, _a3, _L in spots])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _a3, _L in spots]
    step = abs(OMEGA[1] - OMEGA[0])
    a3 = np.asarray(df.A3, float) - spots[2][1]
    columns = np.arange(df._counts.shape[-1], dtype=float)
    hump = np.exp(-0.5 * (a3 / (4.5 * step)) ** 2)[:, None, None] * np.exp(-0.5 * ((columns - 128.0) / 20.0) ** 2)[None, None, :]
    df._counts = df._counts + 0.05 * float(df._counts.max()) * hump
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    r = one(results, hkls[2])
    assert r['region']['rows'][0] < flatPanel.LIT_ROWS[0] and r['intensity'] > 10.0 * r['sigma'], \
        (r['region']['rows'], r['intensity'] / r['sigma'])
    assert r['masked'] < Integration.MASKED_LIMIT and 'masked' not in Integration.flags(r), (method, r['masked'])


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


def test_on_a_background_of_a_twentieth_of_a_count_the_error_of_a_weak_spot_is_its_scatter(tmp_path):
    # ZEBRA's background is about 0.05 counts a pixel-step. A fit that takes the error of every pixel-step as at least one
    # count makes the error of a weak spot several times its scatter. Counts here: the spots of weight 1 (I/sigma about 400)
    # and 0.001 (about 3 to 5) on 0.05 counts, Poisson; the expected counts written from the forward model.
    strong, ub, spots, hkls, _high = tilted(tmp_path, 24.0, 13.0, weights=[1.0] * 4)
    weak = tilted(tmp_path, 24.0, 13.0, weights=[1.0] * 4, name='zebra2026n000002.hdf')[0]
    unit = synthetic(strong, [(Q, 1.0, covariance(Q)) for Q, _a3, _L in spots], flat=0.0)
    k, level, draws = float(strong.Ki), 0.05, 30
    rng = np.random.default_rng(11)
    pulls = dict((method, []) for method in ('shape', 'gaussian'))
    for _draw in range(draws):
        strong._counts = rng.poisson(unit + level).astype(float)
        weak._counts = rng.poisson(0.001 * unit + level).astype(float)
        for method in pulls:
            results = quiet(Integration.integrate, [strong, weak], ub, hkls, method=method)
            for (Q, a3, L), hkl in zip(spots, hkls):
                r = [r for r in results if np.allclose(r['hkl'], hkl) and r['fileIndex'] == 1][0]
                assert r['shapeFrom'] == 'neighbours'
                pulls[method].append((r['intensity'] - 0.001 * L / k) / r['sigma'])
    for method, values in pulls.items():
        values = np.array(values)
        assert abs(values.mean()) < 3.0 / np.sqrt(len(values)), (method, values.mean())
        assert 0.8 < values.std() < 1.25, (method, values.std())


def test_a_weak_spot_fitted_with_a_borrowed_shape_says_so_where_the_A3_step_is_wider_than_the_spot(tmp_path):
    # on steps of 3 degrees the spot's A3 width (its rms from the counts without noise, below 2 degrees) is not measured; on
    # steps of 0.2 degrees it is. Only 'gaussian', which fits with the shape it is given, depends on that width
    for name, omega in (('zebra2026n000001.hdf', OMEGA), ('zebra2026n000002.hdf', 20.0 + 3.0 * np.arange(11))):
        df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.1] + STRONG[1:], name=name, n=len(omega),
                                               omega=omega)
        coarse = omega[1] - omega[0] > 1.0
        if not coarse:
            _centre, true = trueShape(df, expected, spots[1][1], *PLACES[1])
            assert 0.2 < np.sqrt(true[0, 0]) < 2.0
        for method in ('shape', 'gaussian'):
            r = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])
            assert r['shapeFrom'] == 'neighbours'
            assert r['coarseA3'] == (coarse and method == 'gaussian'), (name, method)
            assert ('coarseA3' in Integration.flags(r)) == r['coarseA3']


def test_on_steps_of_0_97_degrees_gaussian_gives_the_sum_of_shape_for_a_weak_spot_and_says_so(tmp_path):
    # the fixed-shape fit is for fine steps only: on a ZEBRA scan (0.97 degree steps)
    # it gave a fifth of the sum. Where the step is as wide as the spot's A3 standard deviation, 'gaussian' gives the sum of
    # 'shape' for a spot without a shape of its own, with its error. Spots half as wide as TILTED, the weak one of weight 0.3
    omega = 20.0 + 0.97 * np.arange(31)
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.3] + STRONG[1:], n=len(omega), omega=omega,
                                           shape=(0.009, 0.015, 0.0165, 0.6))
    shape, gaussian = [one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0]) for method in ('shape', 'gaussian')]
    assert gaussian['shapeFrom'] == 'neighbours' and gaussian['coarseA3'] and gaussian['sumUsed']
    assert 'sumUsed' in Integration.flags(gaussian) and not shape.get('sumUsed')
    assert gaussian['intensity'] == shape['intensity'] and gaussian['sigma'] == shape['sigma']
    truth = 0.3 * spots[0][2] / float(df.Ki)
    assert abs(gaussian['intensity'] - truth) < 0.05 * truth, gaussian['intensity'] / truth


LEVEL = 0.05                                # counts a pixel-step of ZEBRA's background
FEATURE_METHODS = ['shape', 'gaussian', 'box', 'intArea', 'profile', 'adaptive']


def lump(df, row, column, height=LEVEL, width=4.0):
    """A feature of the detector: counts in every frame alike, a Gaussian `width` pixels round (row, column) of `height` at
    its middle. On the ZEBRA scans tried such features stand 5 to 15 standard deviations out of the background, in blocks of
    4 x 4 pixels against the median of 31, and do not change from frame to frame (dispersion 0.9 to 1.0)."""
    r, c = np.meshgrid(np.arange(df.countShape[1]), np.arange(df.countShape[2]), indexing='ij')
    return height * np.exp(-0.5 * ((r - row) ** 2 + (c - column) ** 2) / width ** 2)


def featured(folder, omega=OMEGA, weak=0.003):
    """A weak spot at PLACES[0] and strong ones (weight 1) at the others on LEVEL, the counts without noise; and a feature of
    the detector under the weak spot, two rows and three columns off its middle."""
    df, ub, spots, hkls, _e = tilted(folder, 24.0, 13.0, weights=[1.0] * 4, n=len(omega), omega=omega)
    clean = synthetic(df, [(Q, w, covariance(Q)) for (Q, _a3, _L), w in zip(spots, [weak, 1.0, 1.0, 1.0])], flat=0.0) + LEVEL
    row, column = PLACES[0]
    return df, ub, spots, hkls, clean, lump(df, row + 2, column + 3)[None]


@pytest.mark.parametrize('method', FEATURE_METHODS)
def test_a_feature_of_the_detector_in_every_frame_is_taken_out_with_the_frames_away_from_the_spots(tmp_path, method):
    # Fix the cause, not the errors. A feature under a weak spot that the shell of 'shape' and 'gaussian'
    # does not see the same of is counted as intensity; with the background of every pixel from the frames of the same scan
    # away from the reflections it is not, and the error is the scatter. The methods with A3 ends take the background from
    # the same pixels already: for them this says that the map changes nothing that matters. The same counts with and
    # without the feature's (a Poisson sum is Poisson), so that what the feature does is not hidden in the noise of the spot;
    # and the pulls against each method's own number on the counts without noise and without the feature
    df, ub, spots, hkls, clean, feature = featured(tmp_path)
    df._counts = clean.copy()
    reference = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])['intensity']
    rng = np.random.default_rng(13)
    moved, pulls = [], []
    for _draw in range(40):
        counts = rng.poisson(clean).astype(float)
        df._counts = counts.copy()
        without = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])
        df._counts = counts + rng.poisson(np.broadcast_to(feature, clean.shape))
        r = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])
        moved.append((r['intensity'] - without['intensity']) / without['sigma'])
        pulls.append((r['intensity'] - reference) / r['sigma'])
    moved, pulls = np.array(moved), np.array(pulls)
    # the feature moves the number by nothing on average: within three standard errors of its mean (40 draws; with 20
    # the scatter of a window widened to the spot, 0.34 to 0.45 of the error, put one seed 3 standard errors off)
    assert abs(moved.mean()) < 3.0 * moved.std() / np.sqrt(len(moved)) + 0.05, (method, moved.mean(), moved.std())
    # the scatter of 20 pulls: three standard deviations of a sample's (1 / sqrt(2 x 19)) either side of 1
    assert 0.55 < pulls.std() < 1.45, (method, pulls.std())


def test_a_weak_spot_does_not_get_into_the_background_it_is_integrated_on(tmp_path):
    # the frames within reach of every reflection are left out of the background of the detector pixel by pixel, so that a
    # spot too weak to be clipped is not in its own background. A short scan (80 frames), where a spot that leaked in would
    # take several per cent of itself away. Without noise, against S L / k
    omega = 20.0 + 0.2 * np.arange(80)
    df, ub, spots, hkls, clean, feature = featured(tmp_path, omega, weak=0.01)
    df._counts = clean + feature
    truth = 0.01 * spots[0][2] / float(df.Ki)
    for method in ('shape', 'gaussian'):
        r = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])
        assert abs(r['intensity'] - truth) < 0.015 * truth, (method, r['intensity'] / truth)


def test_on_a_clean_background_the_background_of_the_detector_changes_little_and_adds_its_own_error(tmp_path):
    # on a flat Poisson background the map of the detector has nothing to take out: the numbers move by its own noise only,
    # and the errors grow by what the map adds (it is subtracted in every frame of a pixel alike); the strong spots, whose
    # errors are 18 % small (README, Limit), keep theirs
    df, ub, spots, hkls, clean, _feature = featured(tmp_path)
    rng = np.random.default_rng(17)
    for method in ('shape', 'gaussian'):
        shifts, ratios = [], []
        for _draw in range(8):
            df._counts = rng.poisson(clean).astype(float)
            on = quiet(Integration.integrate, [df], ub, hkls, method=method)
            off = quiet(Integration.integrate, [df], ub, hkls, method=method, detectorBackground=False)
            for hkl in hkls:
                a, b = one(on, hkl), one(off, hkl)
                shifts.append((a['intensity'] - b['intensity']) / b['sigma'])
                ratios.append(a['sigma'] / b['sigma'])
        assert np.sqrt(np.mean(np.square(shifts))) < 0.5, (method, shifts)
        assert 0.99 < np.median(ratios) < 1.1 and min(ratios) > 0.95, (method, ratios)


def unpredicted(df, after=-8.0, weight=1.0):
    """The counts of a spot that no reflection predicts (Q off the lattice), as strong as the strong spots of `featured`, that
    crosses the pixels of PLACES[0] `after` degrees before the reflection there: outside its window, inside its pixels."""
    Q, _a3, _L = placed(df, *PLACES[0], after=after)
    return synthetic(df, [(Q, weight, covariance(Q))], flat=0.0)


def test_a_spot_no_reflection_predicts_crossing_the_pixels_of_a_weak_one_is_left_out_of_its_background(tmp_path):
    """On DMC, satellites not asked for raised the map of the pixels of a reflection, and shape and gaussian moved up to 62
    and 71 sigma: the clipping of single high pixel-steps takes the middle of
    such a spot out of the background of the detector but not its tails. Peaks no window predicts are found as patches the
    size of a spot with counts beyond chance over the map and left out. Without noise, against S L / k: before, 0.906 of it
    (shape) and 0.967 (gaussian)."""
    df, ub, spots, hkls, clean, _feature = featured(tmp_path, weak=0.01)
    df._counts = clean + unpredicted(df)
    truth = 0.01 * spots[0][2] / float(df.Ki)
    for method in ('shape', 'gaussian'):
        r = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])
        assert abs(r['intensity'] - truth) < 0.015 * truth, (method, r['intensity'] / truth)


def test_without_peaks_that_no_reflection_predicts_the_background_of_the_detector_is_as_before(tmp_path, monkeypatch):
    # on Poisson counts with only the reflections asked for, the search for unpredicted peaks finds none and the map is the
    # one made without it: a patch is taken for a peak by chance in less than one scan in ten (MAP_CHANCE over the patches
    # tested), so in eight scans at most two (at one over them it was four)
    df, ub, spots, hkls, clean, _feature = featured(tmp_path)
    taken = []
    background = Integration._detectorBackground

    def spy(data, windows, *a, **k):
        found = background(data, windows, *a, **k)
        taken.append((background(data, windows), found))
        return found
    monkeypatch.setattr(Integration, '_detectorBackground', spy)
    rng = np.random.default_rng(23)
    peaks = 0
    for _draw in range(8):
        df._counts = rng.poisson(clean).astype(float)
        del taken[:]
        quiet(Integration.integrate, [df], ub, hkls, method='shape')
        (plain, found), = taken
        peaks += len(found['fixedPeaks'])
        if not found['fixedPeaks']:
            assert found['fixedRounds'] == 1 and np.array_equal(found['fixed'], plain['fixed'])
    assert peaks <= 2, peaks


def doubled(folder, apart=0.6, weight=3000.0):
    """A strong spot that is no Gaussian in A3: two tilted ones `apart` degrees apart at PLACES[0], the reflection asked for
    between them; the counts without noise (per a monitor 20 times smaller), the UB and the hkl."""
    df = zebraScan(folder, 24.0, 13.0)
    first, second = (placed(df, *PLACES[0], after=a) for a in (-0.5 * apart, 0.5 * apart))
    expected = synthetic(df, [(first[0], weight, covariance(first[0])), (second[0], weight, covariance(second[0]))],
                         flat=0.5) / 20.0
    ub = np.asarray(df.sample.UB, float)
    return df, ub, np.linalg.solve(ub, 0.5 * (first[0] + second[0])), expected


def test_a_spot_that_is_no_Gaussian_keeps_the_error_of_its_counts_in_profile_and_is_flagged(tmp_path):
    """Poisson sigma for all: a fit that the counts reject is flagged badFit (its p below
    0.001, the chi2 test of its points), and its error stays that of the counts, not scaled by sqrt(chi2). Over Poisson draws
    the scatter of the intensity is what the error says; before, profile said 3.5 times that (chi2 about 13)."""
    df, ub, hkl, expected = doubled(tmp_path)
    rng = np.random.default_rng(5)
    found = []
    for _draw in range(20):
        df._counts = rng.poisson(expected).astype(float)
        found.append(one(quiet(Integration.integrate, [df], ub, [hkl], method='profile'), hkl))
    intensity = np.array([r['intensity'] for r in found])
    ratio = np.median([r['sigma'] for r in found]) / intensity.std(ddof=1)
    assert 0.7 < ratio < 1.4, ratio
    assert all(r['badFit'] and r['pValue'] < 1e-3 for r in found)


def test_a_spot_that_is_a_Gaussian_is_seldom_flagged_and_says_how_likely_its_chi2_is(tmp_path):
    # I/sigma about 370; at ten times the counts (3700) the rocking curve of this spot is no longer a Gaussian within them
    # (chi2 about 5) and every draw is flagged, as it should be
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[3000.0, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(6)
    flagged = 0
    for _draw in range(20):
        df._counts = rng.poisson(expected / 2000.0).astype(float)
        r = one(quiet(Integration.integrate, [df], ub, hkls[:1], method='profile'), hkls[0])
        assert 0.0 < r['pValue'] <= 1.0 and r['chi2'] is not None
        flagged += bool(r['badFit'])
    assert flagged <= 1, flagged


def test_the_p_of_a_bad_fit_is_a_setting_and_chi2Limit_says_it_is_no_longer_used(tmp_path):
    df, ub, hkl, expected = doubled(tmp_path)
    df._counts = np.random.default_rng(7).poisson(expected).astype(float)
    with pytest.warns(DeprecationWarning, match='badFitP'):
        Integration.integrate([df], ub, [hkl], method='profile', chi2Limit=10.0)
    r = one(quiet(Integration.integrate, [df], ub, [hkl], method='profile', badFitP=0.0), hkl)
    assert r['pValue'] < 1e-3 and not r['badFit']


def test_a_weak_spot_fitted_with_the_shape_of_strong_ones_says_how_likely_its_chi2_is(tmp_path):
    strong, ub, spots, hkls, high = tilted(tmp_path, 24.0, 13.0, weights=[30.0] * 4)
    weak, _ub, _spots, _hkls, low = tilted(tmp_path, 24.0, 13.0, weights=[0.3] * 4, name='zebra2026n000002.hdf')
    rng = np.random.default_rng(8)
    strong._counts = rng.poisson(high / 20.0).astype(float)
    weak._counts = rng.poisson(low / 20.0).astype(float)
    for r in quiet(Integration.integrate, [strong, weak], ub, hkls, method='gaussian'):
        assert 0.0 < r['pValue'] <= 1.0 and r['chi2'] is not None, (r['shapeFrom'], r.get('pValue'))


def test_a_fit_with_the_shape_held_says_how_likely_its_chi2_is_and_is_not_flagged_by_it(tmp_path):
    """On the nulls of the test sets, 2 of 151 held 'gaussian' fits had p below 0.001 (1.3 %, against 0.1 %
    if the model and the counting errors held; the limit set beforehand was 0.3 %). A held fit keeps its pValue, but only
    a free fit is flagged by it: with badFitP 1 every free fit is flagged and no held one."""
    strong, ub, spots, hkls, high = tilted(tmp_path, 24.0, 13.0, weights=[30.0] * 4)
    weak, _ub, _spots, _hkls, low = tilted(tmp_path, 24.0, 13.0, weights=[0.3] * 4, name='zebra2026n000002.hdf')
    rng = np.random.default_rng(8)
    strong._counts = rng.poisson(high / 20.0).astype(float)
    weak._counts = rng.poisson(low / 20.0).astype(float)
    results = quiet(Integration.integrate, [strong, weak], ub, hkls, method='gaussian', badFitP=1.0)
    held = [r for r in results if r['shapeFrom'] in Integration.HELD and not r['sumUsed']]
    free = [r for r in results if r['shapeFrom'] not in Integration.HELD]
    assert held and free
    assert all(r['pValue'] < 1.0 and r['badFit'] is False for r in held), [(r['pValue'], r['badFit']) for r in held]
    assert all(r['badFit'] for r in free)


def test_a_number_no_fit_gave_has_no_p_and_adaptive_says_the_p_of_the_fit_that_gave_its_width(tmp_path):
    """Adaptive's box and shape's sum set chi2 None but kept dof and pValue of the profile
    fit before them, which a reader takes for the box's own. They are None there; adaptive keeps the reflection's own fit as
    widthDof and widthPValue, the same as profile gives for it, and None where the width is that of the others."""
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[3000.0, 0.0, 0.0, 0.0])
    df._counts = np.random.default_rng(6).poisson(expected / 2000.0).astype(float)
    fit = one(quiet(Integration.integrate, [df], ub, hkls, method='profile'), hkls[0])
    adaptive = quiet(Integration.integrate, [df], ub, hkls, method='adaptive')
    own, others = one(adaptive, hkls[0]), one(adaptive, hkls[1])
    assert fit['pValue'] is not None
    for r in (own, others):
        assert r['chi2'] is None and r['dof'] is None and r['pValue'] is None, r
    assert own['widthPValue'] == fit['pValue'] and own['widthDof'] == fit['dof']
    assert others['widthPValue'] is None and others['widthDof'] is None
    for r in quiet(Integration.integrate, [df], ub, hkls, method='shape'):
        assert r['chi2'] is None and r['dof'] is None and r['pValue'] is None, r


# the hkls of these synthetic scans are not integer: given as k = 0 (no satellites), the split-peak rule may merge them
KNOWN = (0.0, 0.0, 0.0)


def parted(folder, apart, weight=3000.0, second=None):
    """Strong tilted spots at PLACES[1:] and two more places (they give the shape of a spot: each takes it from the
    others, SPLIT_SPOTS at least) and at PLACES[0] two tilted parts, of `weight` and `second` (the same by default),
    `apart` spot widths apart along A3 at the same pixel (u, in the covariance of one part found by brute force); the
    counts without noise, the UB, the hkl of the middle and of the two parts, and I of the first part (S L / k)."""
    second = weight if second is None else second
    probe, _ub, _s, _h, alone = tilted(folder, 24.0, 13.0, weights=[weight, 0.0, 0.0, 0.0], name='zebra2026n000009.hdf')
    Q, a3, L = placed(probe, *PLACES[0])
    _centre, c = trueShape(probe, alone, a3, *PLACES[0])
    degrees = apart / np.sqrt(np.linalg.inv(c)[0, 0])
    df = zebraScan(folder, 24.0, 13.0)
    one_, two_ = (placed(df, *PLACES[0], after=0.07 + a) for a in (-0.5 * degrees, 0.5 * degrees))
    others = [placed(df, row, column) for row, column in PLACES[1:] + [(88, 96), (30, 120)]]
    expected = synthetic(df, [(one_[0], weight, covariance(one_[0])), (two_[0], second, covariance(two_[0]))]
                         + [(q, 6000.0, covariance(q)) for q, _a, _l in others])
    df._counts = expected.copy()
    ub = np.asarray(df.sample.UB, float)
    middle, first, last = (np.linalg.solve(ub, q) for q in (0.5 * (one_[0] + two_[0]), one_[0], two_[0]))
    return df, ub, middle, first, last, [np.linalg.solve(ub, q) for q, _a, _l in others], weight * L / float(df.Ki)


@pytest.mark.parametrize('method', ['box', 'shape'])
@pytest.mark.parametrize('apart', [3.0, 6.0])
def test_a_second_maximum_no_prediction_explains_is_added_to_the_reflection_and_flagged(tmp_path, method, apart):
    """A second maximum where no reflection is predicted, a split or a second grain alike (no cut-off in separation), is
    added to the reflection's intensity, and the flag secondMaximum carries its share and offset. On by default, after the
    CsCuCl3 and ZEBRA checks. Forward model: two tilted parts of one weight; the number is both (S L / k each)."""
    df, ub, middle, _one, _two, strong, part = parted(tmp_path, apart)
    hkls = [middle] + strong
    on = quiet(Integration.integrate, [df], ub, hkls, method=method, propagation=KNOWN)
    off = quiet(Integration.integrate, [df], ub, hkls, method=method, splitPeaks=False)
    r = one(on, middle)
    assert r['splitTested'] and r['secondMaximum'], r['secondMaxima']
    second = r['secondMaxima']
    assert second['action'] == 'merged' and second['neighbour'] is None and second['near'] is None
    assert abs(second['separation'] - apart) < 0.6, second
    assert 0.8 < second['ratio'] <= 1.0 and second['dip'] < Integration.SPLIT_DIP
    assert 0.35 < second['share'] < 0.65 and abs(second['offset'][0]) > 0.0
    assert abs(r['intensity'] - 2.0 * part) < 0.03 * 2.0 * part, (r['intensity'], 2.0 * part, one(off, middle)['intensity'])
    assert r['chi2'] is None and r['dof'] is None and r['pValue'] is None and r['badFit'] is None
    # the shape the parts were summed with is that of the strong spots round it, never the moments of both parts; the
    # window draws it (a merged box result without it stopped the window when its row was selected)
    c = np.asarray(r['covariance'], dtype=float)
    assert r['shapeFrom'] == 'neighbours' and c.shape == (3, 3) and np.all(np.linalg.eigvalsh(c) > 0)
    offset = np.asarray(second['offset'], dtype=float)
    assert abs(np.sqrt(offset @ np.linalg.solve(c, offset)) - second['separation']) < 1e-6 * second['separation']
    assert 'secondMaximum' in Integration.flags(r)
    for other in strong:
        s = one(on, other)
        assert s['splitTested'] and not s['secondMaximum'] and s['secondMaxima'] is None, s['secondMaxima']
        assert s['intensity'] == one(off, other)['intensity']
    assert Integration.SPLIT_PEAKS is True
    assert all('secondMaxima' not in s and 'splitTested' not in s and 'secondMaximum' not in s for s in off)


def test_a_weaker_second_part_is_added_with_its_share_and_offset_from_the_part_at_the_prediction(tmp_path):
    """A second grain: the part at the prediction and a weaker one (a third of it) 4 widths later in A3. The number is
    both; the share is that of the part that is not at the prediction, the offset (A3, row, column) where it is from it."""
    df, ub, middle, first, _last, strong, part = parted(tmp_path, 4.0, second=1000.0)
    r = one(quiet(Integration.integrate, [df], ub, [first] + strong, method='box', splitPeaks=True, propagation=KNOWN),
            first)
    second = r['secondMaxima']
    assert second['action'] == 'merged', second
    assert abs(second['share'] - 0.25) < 0.08, second
    offset = np.array(second['offset'])
    assert offset[0] > 0 and abs(offset[1]) <= 1.0 and abs(offset[2]) <= 1.0, offset
    assert abs(r['intensity'] - part * 4.0 / 3.0) < 0.03 * part * 4.0 / 3.0, (r['intensity'], part * 4.0 / 3.0)


def test_a_second_maximum_with_a_reflection_predicted_near_is_flagged_and_not_added(tmp_path):
    """The satellites must not merge, and a neighbour whose place the UB gives wrong by more than
    SPLIT_MATCH widths would be added: with any reflection predicted within SPLIT_REACH, a second maximum that no
    prediction explains is flagged only (action 'near', that reflection named), and the number is the method's."""
    df, ub, middle, first, _last, strong, part = parted(tmp_path, 3.0)
    Q, _a3, _L = placed(df, PLACES[0][0] + 8, PLACES[0][1], after=0.07)
    nearby = np.linalg.solve(ub, Q)
    hkls = [first, nearby] + strong
    on = one(quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=True), first)
    off = one(quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=False), first)
    assert on['secondMaxima']['action'] == 'near' and on['secondMaximum'], on['secondMaxima']
    assert np.allclose(on['secondMaxima']['near'], nearby, atol=1e-6)
    assert on['intensity'] == off['intensity'] and on['sigma'] == off['sigma']


def test_a_lattice_spot_that_is_not_asked_seen_by_the_split_test_of_a_satellite_is_near_and_not_added(tmp_path):
    """The split test of a satellite G + k can find the spot of a lattice point G that is not asked as its second maximum. A
    reflection predicted within SPLIT_REACH of the maximum away from the centre makes it 'near' (flagged, the number the
    method's), asked or not; a maximum that no reflection is predicted near is still added, with the flag (no cut-off in
    separation).
    Forward model: a lattice point G that is not asked, a satellite G + k that is, set 18 rows and 2 degrees later in A3
    than G (u 8.7 in the shape of a spot here: rms 2.25 rows, 0.75 degrees, A3 against row -0.66); the satellite's spot 3
    rows towards G off its prediction, G's spot 2.5 rows (u 1.5) towards it off its own: the maxima u 5.7 apart, and their
    displacement 5.5 rows (2.4 widths) off that of the predictions, so G is not the 'neighbour'. The two are in frames
    2 degrees apart (two maxima in frames next to each other are never two)."""
    df, ub, _spots, _hkls, _e = tilted(tmp_path, 24.0, 13.0, weights=[0.0] * 4)
    k = float(df.Ki)
    middle = float(np.asarray(df.A3, float)[len(df.A3) // 2])

    def qAt(a3, row, column):
        n = points(df.twoThetaPosition, df.nu, row, column)
        return R3(a3) @ (k * n / np.linalg.norm(n) - [0.0, k, 0.0])
    lenders = [(20, 40), (100, 40), (88, 96), (30, 120)]
    G = None
    for hkl in Integration.visibleReflections([df], ub):
        p = Integration.predictReflection(df, ub, hkl)
        if p['row'] is None or not (25 <= p['row'] <= 103 and 40 <= p['column'] <= 220 and abs(p['a3'] - middle) < 8.0):
            continue
        if all(np.hypot(p['row'] - r, p['column'] - c) > 30 for r, c in lenders):
            G, at = np.asarray(hkl, dtype=float), p
            break
    assert G is not None
    a3, row, column = at['a3'], at['row'], at['column']
    s = -1.0 if row > 64 else 1.0                       # the satellite on the side of the panel with room
    vector = np.linalg.solve(ub, qAt(a3 + 2.0, row + s * 18.0, column)) - G
    satellite = G + vector
    spots = [(qAt(a3 + 2.0, row + s * 15.0, column), 3000.0), (qAt(a3, row + s * 2.5, column), 6000.0)]
    others = [placed(df, r, c) for r, c in lenders]
    df._counts = synthetic(df, [(q, S, covariance(q)) for q, S in spots] + [(q, 6000.0, covariance(q)) for q, _a, _l in others])
    hkls = [satellite] + [np.linalg.solve(ub, q) for q, _a, _l in others]
    for method in ('box', 'shape'):
        on = one(quiet(Integration.integrate, [df], ub, hkls, method=method, propagation=[tuple(vector)]), satellite)
        off = one(quiet(Integration.integrate, [df], ub, hkls, method=method, splitPeaks=False, propagation=[tuple(vector)]),
                  satellite)
        second = on['secondMaxima']
        assert second is not None and on['secondMaximum'], (method, second)
        assert second['action'] == 'near' and np.allclose(second['near'], G, atol=1e-6), (method, second)
        assert on['intensity'] == off['intensity'] and on['sigma'] == off['sigma'], (method, on['intensity'], off['intensity'])


def test_with_counting_noise_the_two_parts_added_scatter_as_their_error_says(tmp_path):
    df, ub, middle, _one, _two, strong, part = parted(tmp_path, 3.0)
    expected = df._counts.copy()
    rng = np.random.default_rng(12)
    found = []
    for _draw in range(20):
        df._counts = rng.poisson(expected / 20.0).astype(float)
        r = one(quiet(Integration.integrate, [df], ub, [middle] + strong, method='box', splitPeaks=True, propagation=KNOWN),
                middle)
        assert r['secondMaxima'] is not None and r['secondMaxima']['action'] == 'merged', r['secondMaxima']
        found.append(r)
    intensity = np.array([r['intensity'] for r in found]) * 20.0
    sigma = np.median([r['sigma'] for r in found]) * 20.0
    assert 0.6 < sigma / intensity.std(ddof=1) < 1.6, (sigma, intensity.std(ddof=1))
    assert abs(intensity.mean() - 2.0 * part) < 3.0 * sigma / np.sqrt(len(found)) + 0.02 * 2.0 * part


def test_two_maxima_where_two_reflections_are_predicted_stay_two_reflections(tmp_path):
    """The satellites of CsCuCl3 must not merge. A second maximum where another reflection is
    predicted (its displacement from the first that of the two predictions, within SPLIT_MATCH widths) is that reflection."""
    df, ub, _middle, first, second, strong, part = parted(tmp_path, 3.0)
    on = quiet(Integration.integrate, [df], ub, [first, second] + strong, method='shape', splitPeaks=True)
    off = quiet(Integration.integrate, [df], ub, [first, second] + strong, method='shape', splitPeaks=False)
    for hkl, other in ((first, second), (second, first)):
        r = one(on, hkl)
        assert not r['secondMaximum'], r['secondMaxima']
        assert r['secondMaxima']['action'] == 'neighbour' and np.allclose(r['secondMaxima']['neighbour'], other, atol=1e-6)
        assert r['intensity'] == one(off, hkl)['intensity']


@pytest.mark.parametrize('method, rowsApart', [('shape', 4), ('shape', 8), ('gaussian', 8)])
def test_two_spots_whose_regions_overlap_are_counted_once_between_them(tmp_path, method, rowsApart):
    """For a sample whose spots lie one above the other along l, each region holding the next: a
    pixel-step is counted for one reflection only, the one whose prediction it is nearest, in each region's own measure.
    Two equal spots 4 and 8 rows apart (u 2.5 and 5 in the covariance of one) gave each twice its intensity; the two
    together are now the two spots, and each says what share of its own region it gave away (trimmed). Not 'gaussian' at
    4 rows: the two make one maximum there, and a free Gaussian fitted to half of it gives 1.25 of each (2.0 before)."""
    places = [(40, 128), (40 + rowsApart, 128)] + PLACES[1:]
    df, ub, spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, weights=[6000.0] * 5, places=places)
    k = float(df.Ki)
    true = [6000.0 * L / k for _q, _a, L in spots[:2]]
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    pair = [one(results, h) for h in hkls[:2]]
    assert sum(r['intensity'] for r in pair) == pytest.approx(sum(true), rel=0.03)
    for r in pair:
        assert 0.0 < r['trimmed'] < 1.0
    for h in hkls[2:]:
        assert one(results, h)['trimmed'] == 0.0


@pytest.mark.parametrize('method', ['shape', 'gaussian'])
def test_a_neighbour_that_took_its_own_pixels_is_a_neighbour_in_the_background_and_is_not_skipped(tmp_path, method):
    """'neighbour' was on every shape row of a sample whose spots lie one above the other along l (the next l in every
    region), and skip flagged would have dropped them all. Two equal spots closer than their regions: each is its own
    S L / k, neither is 'neighbour' (each takes the shape of the far strong spots, so that neither region holds the other's
    intensity), and skip flagged keeps both."""
    places = [(40, 128), (48, 128)] + PLACES[1:]
    df, ub, spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, weights=[6000.0] * 5, places=places)
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    # the forward model: each of the two is its own S L / k, and neither is the other's neighbour
    for h, (_q, _a3, L) in zip(hkls[:2], spots[:2]):
        r = one(results, h)
        assert abs(r['intensity'] / (6000.0 * L / k) - 1.0) < 0.02, (method, r['intensity'] / (6000.0 * L / k))
        assert r['neighbour'] is None and 'neighbour' not in Integration.flags(r), (r['neighbour'], Integration.flags(r))
    for r in results:
        r.update(F2=r['intensity'], sigmaF2=r['sigma'])
    kept = Integration._measured(results, True)
    assert any(np.allclose(r['hkl'], hkls[0]) for r in kept) and any(np.allclose(r['hkl'], hkls[1]) for r in kept)


def leftInWindow(df, result, blob, otherA3=None):
    """Forward model: the share of `blob` (Q, weight, covariance) in the peak window of a result of the box family (its
    steps within the A3 half width of its line's origin, its rows and columns), from the counts it alone gives, per the
    counts of a flat background of 1. otherA3: where the other reflection is predicted, for the box, which gives away the
    steps of its window that lie in the other's window (of the same half widths) and nearer that one: for two reflections
    at one pixel the split is the A3 half-way between them."""
    alone = synthetic(df, [blob], flat=0.0) / synthetic(df, [], flat=1.0)
    a3 = np.asarray(df.A3, dtype=float)
    centre = result.get('lineOrigin', result['region']['centre'][0])
    half = result.get('window') or result['region']['halves'][0]
    rows, columns = result['region']['rows'], result['region']['columns']
    keep = np.abs(a3 - centre) <= half
    if otherA3 is not None:
        keep &= ~((np.abs(a3 - otherA3) <= half) & (np.abs(a3 - otherA3) < np.abs(a3 - centre)))
    return float(alone[keep][:, rows[0]:rows[1], columns[0]:columns[1]].sum() / alone.sum())


@pytest.mark.parametrize('apart', [2.0, 4.0])
def test_in_the_box_a_reflection_is_a_neighbour_by_what_of_the_other_lies_in_its_peak_window(tmp_path, apart):
    """In the box another reflection is 'neighbour' where what of its spot lies in the peak window, less the steps the box
    gives away to it, times its intensity, is more than this one's sigma (the mass rule,
    not where its centre is); else neighbourInBackground, which skip flagged keeps. Two parts at one pixel, `apart` widths
    apart in A3, both asked, the window not drawn in (narrow=False). What lies in the window: a forward model of the
    other part's counts alone."""
    df, ub, _middle, first, last, _strong, part = parted(tmp_path, apart)
    r = one(quiet(Integration.integrate, [df], ub, [first, last], method='box', narrow=False), first)
    other = [n for n in r['nearby'] if np.allclose(n['hkl'], last, atol=1e-4)][0]
    centre, halves = r['region']['centre'], r['region']['halves']
    inPeak = bool(abs(other['a3'] - centre[0]) <= halves[0])         # the result's own window says it
    q = ub @ np.asarray(last, dtype=float)
    left = leftInWindow(df, r, (q, 3000.0, covariance(q)), otherA3=other['a3']) * part
    assert abs(np.log(left / r['sigma'])) > np.log(1.3) and (left > r['sigma'] or not inPeak), (left / r['sigma'], inPeak)
    if left > r['sigma']:
        assert np.allclose(r['neighbour'], last, atol=1e-4) and r['neighbourInBackground'] is None
        assert 'neighbour' in Integration.flags(r)
    else:
        assert r['neighbour'] is None and np.allclose(r['neighbourInBackground'], last, atol=1e-4)
        assert 'neighbourInBackground' in Integration.flags(r) and 'neighbour' not in Integration.flags(r)


@pytest.mark.parametrize('apart', [2.0, 4.0])
def test_in_the_box_a_reflection_is_a_neighbour_by_what_of_the_other_lies_in_its_peak_window_with_the_widths_of_strong_spots(
        tmp_path, apart):
    """The same with the strong spots asked too: the file has a spot covariance from them (`_spotShares`), and the mass rule
    takes it, not the Gaussian of the window (both paths tested). The forward model is the same."""
    df, ub, _middle, first, last, strong, part = parted(tmp_path, apart)
    results = quiet(Integration.integrate, [df], ub, [first, last] + strong, method='box', narrow=False)
    r = one(results, first)
    other = [n for n in r['nearby'] if np.allclose(n['hkl'], last, atol=1e-4)][0]
    centre, halves = r['region']['centre'], r['region']['halves']
    inPeak = bool(abs(other['a3'] - centre[0]) <= halves[0])         # the result's own window says it
    q = ub @ np.asarray(last, dtype=float)
    left = leftInWindow(df, r, (q, 3000.0, covariance(q)), otherA3=other['a3']) * part
    assert abs(np.log(left / r['sigma'])) > np.log(1.3) and (left > r['sigma'] or not inPeak), (left / r['sigma'], inPeak)
    if left > r['sigma']:
        assert np.allclose(r['neighbour'], last, atol=1e-4) and r['neighbourInBackground'] is None
        assert 'neighbour' in Integration.flags(r)
    else:
        assert r['neighbour'] is None and np.allclose(r['neighbourInBackground'], last, atol=1e-4)
        assert 'neighbourInBackground' in Integration.flags(r) and 'neighbour' not in Integration.flags(r)


ROUND = (0.008, 0.008, 0.008, 0.0)          # 1/AA: round spots, which every method integrates whole when alone


@pytest.mark.parametrize('rowsApart', [16, 20])
def test_a_neighbour_whose_peak_is_in_the_shell_of_the_ellipsoid_is_left_out_of_its_background(tmp_path, rowsApart):
    """Leave out of the background the pixel-steps that lie in another reflection's peak
    region. Two equal round spots one above the other, each outside the other's ellipsoid (the radii) and inside its
    shell: the background was the other spot, and each came out at 0.56 (16 rows) and 0.76 (20 rows). Each is now its own
    S L / k (3 %). (shape and gaussian leave the other's region out already: it is taken, or beyond the shell.)"""
    places = [(30, 128), (30 + rowsApart, 128)] + PLACES[1:]
    df, ub, spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, weights=[6000.0] * 5, places=places, shape=ROUND)
    k = float(df.Ki)
    results = quiet(Integration.integrate, [df], ub, hkls, method='ellipsoid')
    for h, (_q, _a, L) in zip(hkls[:2], spots[:2]):
        r = one(results, h)
        assert abs(r['intensity'] / (6000.0 * L / k) - 1.0) < 0.03, (r['intensity'] / (6000.0 * L / k), r['background'])


@pytest.mark.parametrize('method', ['box', 'intArea', 'profile', 'adaptive'])
def test_in_the_box_a_neighbour_in_the_background_ends_is_left_out_of_them(tmp_path, method):
    """The same for the box family, the window not drawn in (narrow=False): two round spots at one pixel, 2.7 degrees
    apart along A3 (the window +-2.16 here, the ends out to 3.24), each centre beyond the other's peak window and within
    its background ends; both asked. Box gave -1.15 of S L / k, intArea and profile 0.76 (the other spot taken as
    background). The pixel-steps of the other's window are left out of the ends, and each is its own S L / k (3 %). The
    other is 'neighbour' where its tail in the peak window (a forward model of its counts alone) times its intensity is
    more than sigma, else neighbourInBackground (the mass rule); for the box, less the steps it
    gives away to the other."""
    df = zebraScan(tmp_path, 24.0, 13.0)
    pair = [placed(df, *PLACES[0], after=a) for a in (-1.35, 1.35)]
    df._counts = synthetic(df, [(q, 6000.0, covariance(q, ROUND)) for q, _a, _l in pair])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, q) for q, _a, _l in pair]
    results = quiet(Integration.integrate, [df], ub, hkls, method=method, narrow=False)
    for h, g, (_q, _a, L), (q, _b, M) in zip(hkls, hkls[::-1], pair, pair[::-1]):
        r = one(results, h)
        other = [n for n in r['nearby'] if np.allclose(n['hkl'], g, atol=1e-4)][0]
        left = leftInWindow(df, r, (q, 6000.0, covariance(q, ROUND)), otherA3=other['a3'] if method == 'box' else None) \
            * 6000.0 * M / float(df.Ki)
        assert abs(np.log(left / r['sigma'])) > np.log(1.3), left / r['sigma']
        assert (r['neighbour'] is not None) == (left > r['sigma']), (r['neighbour'], left / r['sigma'], r['a3HalfWidth'])
        assert r['neighbour'] is not None or r['neighbourInBackground'] is not None
        assert abs(r['intensity'] / (6000.0 * L / float(df.Ki)) - 1.0) < 0.03, \
            (r['intensity'] / (6000.0 * L / float(df.Ki)), r['background'])


def test_two_parts_summed_by_the_split_rule_take_the_region_set_by_hand_for_that_reflection(tmp_path):
    """The two parts the split rule merged were summed in the region of the global peakSigmas and
    shellSigmas, also where that reflection's region was set by hand. They are summed in its own (4 and 6 here): more
    pixel-steps, the same two parts (3 %); the other reflections are not changed."""
    df, ub, middle, _one, _two, strong, part = parted(tmp_path, 3.0)
    hkls = [middle] + strong
    plain = quiet(Integration.integrate, [df], ub, hkls, method='shape', propagation=KNOWN)
    wide = quiet(Integration.integrate, [df], ub, hkls, method='shape', propagation=KNOWN,
                 byHand={tuple(middle): {'peakSigmas': 4.0, 'shellSigmas': 6.0}})
    before, after = one(plain, middle), one(wide, middle)
    assert before['secondMaxima']['action'] == 'merged' and after['secondMaxima']['action'] == 'merged'
    assert after['count'] > 1.5 * before['count'], (after['count'], before['count'])
    assert abs(after['intensity'] - 2.0 * part) < 0.03 * 2.0 * part, (after['intensity'], 2.0 * part)
    for hkl in strong:
        assert one(wide, hkl)['intensity'] == one(plain, hkl)['intensity']


def test_a_satellite_of_the_propagation_vector_is_a_predicted_reflection_without_being_asked(tmp_path):
    """The satellites G +- k of every arm are predicted reflections when the propagation vector is given: a second maximum
    there is that satellite, and the window of the box is narrowed against it, as against an asked one."""
    df, ub, _middle, first, second, strong, part = parted(tmp_path, 3.0)
    k = second - np.round(second)
    r = one(quiet(Integration.integrate, [df], ub, [first] + strong, method='shape', splitPeaks=True, propagation=k), first)
    assert r['secondMaxima']['action'] == 'neighbour' and np.allclose(r['secondMaxima']['neighbour'], second, atol=1e-6)
    alone = one(quiet(Integration.integrate, [df], ub, [first] + strong, method='shape', splitPeaks=True, propagation=KNOWN),
                first)
    assert alone['secondMaxima']['action'] == 'merged' and alone['secondMaximum']
    box = one(quiet(Integration.integrate, [df], ub, [first], method='box', propagation=k), first)
    plain = one(quiet(Integration.integrate, [df], ub, [first], method='box'), first)
    assert box['narrowed'] and not plain['narrowed']


def test_a_satellite_asked_with_rounded_indices_is_not_its_own_neighbour(tmp_path):
    """On the DMC tutorial file 12105, the satellites asked with indices rounded to 4 decimals are 1e-4 1/AA from the
    G + k the propagation vector gives (as 0.333 typed for 1/3), and were their own neighbour ('near', and narrow
    against itself). Predicted reflections within SAME_Q (1e-3 1/AA) of each other are the same reflection."""
    df, ub, middle, first, last, strong, part = parted(tmp_path, 3.0)
    k = last - np.round(last)
    asked = tuple(np.round(last, 4))
    assert 1e-6 < np.linalg.norm(ub @ (np.array(asked) - last)) < 1e-3
    box = one(quiet(Integration.integrate, [df], ub, [asked], method='box', propagation=k), asked)
    assert not box['narrowed'] and box['neighbour'] is None, box['neighbour']
    r = one(quiet(Integration.integrate, [df], ub, [asked] + strong, method='box', splitPeaks=True, propagation=k), asked)
    assert r['secondMaxima']['near'] is None and r['secondMaxima']['neighbour'] is None, r['secondMaxima']


def test_a_reflection_not_integer_is_not_merged_where_no_propagation_vector_was_given(tmp_path):
    """On DMC data (the satellites asked without propagation: 5 + 1 merged, I up to
    2.8 times): a non-integer hkl with no propagation vector given is a satellite whose other arms are unknown, so a second
    maximum no prediction explains is flagged only (action 'notInteger'), never added. Given (here k = 0), it is added."""
    df, ub, middle, _one, _two, strong, part = parted(tmp_path, 3.0)
    assert np.abs(middle - np.round(middle)).max() > 1e-3
    hkls = [middle] + strong
    on = one(quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=True), middle)
    off = one(quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=False), middle)
    given = one(quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=True, propagation=KNOWN), middle)
    assert on['secondMaxima']['action'] == 'notInteger' and on['secondMaximum'], on['secondMaxima']
    assert on['intensity'] == off['intensity'] and on['sigma'] == off['sigma']
    assert given['secondMaxima']['action'] == 'merged'


@pytest.mark.parametrize('step', [0.4, 0.6])
def test_one_tilted_spot_on_steps_wider_than_it_is_not_two_maxima(tmp_path, step):
    """One tilted spot on steps wider than it must not count as two: a narrow spot whose
    pixel moves with A3 is seen in each frame at another row, and on steps wider than it is a local maximum in each. Two
    maxima count only in one frame, or with a frame between them where the counts dip; frames next to each other never.
    Forward model: six strongly tilted narrow spots (rho 0.95) on steps of 0.4 and 0.6 degrees; the number unchanged."""
    omega = 20.0 + step * np.arange(int(30 / step))
    places = PLACES + [(88, 96), (30, 120)]
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[6000.0] * len(places), places=places,
                                           n=len(omega), omega=omega, shape=(0.006, 0.012, 0.04, 0.95), after=0.1)
    on = quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=True, propagation=KNOWN)
    off = quiet(Integration.integrate, [df], ub, hkls, method='box', splitPeaks=False)
    assert all(r['splitTested'] for r in on)
    for r, o in zip(on, off):
        assert r['secondMaxima'] is None, (r['hkl'], r['secondMaxima'])
        assert r['intensity'] == o['intensity']


def test_the_integrate_tab_adds_a_second_maximum_when_split_peaks_is_ticked_with_the_propagation_vector_of_the_sample_tab(
        window, tmp_path):
    """The window gets a tick 'split peaks', ticked by default, and
    passes the propagation vector of the Sample tab into the integration, also where Compare methods integrates again.
    Forward model `parted`: two parts of one weight 3 widths apart where one reflection is predicted. With the vector typed
    as 0 0 0 (given, no satellites) the two are added, S L / k each; with none typed the hkl, not integer, is only flagged
    and its number is that of the tick off; unticked, no second maximum is looked for."""
    df, ub, middle, first, last, strong, part = parted(tmp_path, 3.0)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab, sample = window.integrateTab, window.sampleTab
    sample.monitorScale.setValue(1.0)        # the numbers of the tab are per monitor N; the forward model's are not
    assert tab.splitPeaksBox.isChecked()
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in [middle] + strong))
    tab.methodButtons['box'].setChecked(True)

    def integrated(vector, ticked):
        sample.propagation.setText(vector)
        tab.splitPeaksBox.setChecked(ticked)
        quiet(tab.integrate)
        assert window.complaints == [] and len(tab.results) == 1 + len(strong)
        return one(tab.results, middle)
    merged = integrated('0 0 0', True)
    assert merged['secondMaxima']['action'] == 'merged' and merged['secondMaximum']
    assert abs(merged['intensity'] - 2.0 * part) < 0.03 * 2.0 * part, (merged['intensity'], 2.0 * part)
    # Compare methods integrates again with the settings of the table: box is the same number, still merged
    index = [i for i, row in enumerate(tab.rows) if np.allclose(row['hkl'], middle)][0]
    tab.table.selectRow([r for r in range(tab.table.rowCount())
                         if tab.table.item(r, 0).data(window.gui.QtCore.Qt.UserRole) == index][0])
    quiet(tab.compareMethods)
    line = [text for text in tab.report.toPlainText().splitlines() if text.strip().startswith('box ')]
    assert len(line) == 1 and 'secondMaximum' in line[0], tab.report.toPlainText()
    flagged = integrated('', True)
    assert flagged['secondMaxima']['action'] == 'notInteger' and flagged['secondMaximum']
    off = integrated('0 0 0', False)
    assert 'secondMaxima' not in off and 'splitTested' not in off
    # unticked, the box is what of both parts lies in its window (forward model), whatever share of them that is
    held = part * sum(leftInWindow(df, off, (q, 3000.0, covariance(q)))
                      for q in (ub @ np.asarray(h, dtype=float) for h in (first, last)))
    assert flagged['intensity'] == off['intensity'], (flagged['intensity'], off['intensity'])
    assert abs(off['intensity'] - held) < 0.03 * held, (off['intensity'], held, 2.0 * part)



def test_all_methods_sits_with_the_methods_and_the_window_shows_every_method_against_the_chosen_one(window, tmp_path):
    """'All methods' sits with the integration methods, and how to compare the methods is made plain. The tick is in the
    row of the method buttons; Integrate with it
    ticked gives, for one file as for a series, every method, and the window turns to a tab 'compare methods' by itself:
    a table with I, sigma and I over the chosen method's I of every method, the same numbers as Integrate with that method
    alone, and a plot of the ratios. 'every method on selected' fills the same tab for the one reflection."""
    df, ub, _spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.integrateTab
    window.sampleTab.monitorScale.setValue(1.0)
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in hkls))
    window.resize(1600, 1000)
    window.show()
    try:
        page = tab                  # the tab in front, through every row of tabs, so that it is laid out
        while page.parentWidget() is not None:
            if isinstance(page.parentWidget(), window.gui.QtWidgets.QStackedWidget):
                page.parentWidget().setCurrentWidget(page)
            page = page.parentWidget()
        window.gui.QtWidgets.QApplication.processEvents()
        assert tab.isVisible() and tab.methodButtons['shape'].isVisible()
        place = lambda w: w.mapTo(tab, window.gui.QtCore.QPoint(0, 0)).y()
        assert abs(place(tab.allMethodsBox) - place(tab.methodButtons['shape'])) <= 6
    finally:
        window.hide()
    alone = {}
    tab.allMethodsBox.setChecked(False)
    for name in tab.methods:
        tab.methodButtons[name].setChecked(True)
        quiet(tab.integrate)
        assert window.complaints == [] and tab.reportTabs.currentWidget() is not tab.comparePage
        alone[name] = dict((tuple(np.round(r['hkl'], 4)), (r['intensity'], r['sigma'])) for r in tab.results)
    tab.methodButtons['shape'].setChecked(True)
    tab.allMethodsBox.setChecked(True)
    quiet(tab.integrate)
    assert window.complaints == [] and not tab.isSeries
    assert dict((tuple(np.round(r['hkl'], 4)), (r['intensity'], r['sigma'])) for r in tab.results) == alone['shape']
    assert tab.reportTabs.currentWidget() is tab.comparePage
    table = tab.compareTable
    heads = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert table.rowCount() == len(hkls)
    for r in range(table.rowCount()):
        key = tuple(np.round([float(v) for v in table.item(r, 0).text().split()], 4))
        chosen = alone['shape'][key][0]
        for name in tab.methods:
            value, sigma = alone[name][key]
            got = float(table.item(r, heads.index('%s I' % name)).text())
            assert abs(got - value) <= 1e-4 * abs(value), (name, key, got, value)
            assert abs(float(table.item(r, heads.index('%s sigma' % name)).text()) - sigma) <= 1e-3 * abs(sigma)
            ratio = float(table.item(r, heads.index('%s / shape' % name)).text())
            assert abs(ratio - value / chosen) <= 1e-3 * abs(value / chosen) + 1e-9, (name, key, ratio, value / chosen)
    lines = dict((l.get_label(), l) for l in tab.compareCanvas.figure.axes[0].lines)
    for name in tab.methods:
        assert len(lines[name].get_ydata()) == len(hkls)
    # the one reflection: the same tab, that reflection only
    tab.reportTabs.setCurrentWidget(tab.reportPage)
    index = 0
    tab.table.selectRow([r for r in range(tab.table.rowCount())
                         if tab.table.item(r, 0).data(window.gui.QtCore.Qt.UserRole) == index][0])
    quiet(tab.compareMethods)
    assert window.complaints == [] and tab.reportTabs.currentWidget() is tab.comparePage and table.rowCount() == 1
    key = tuple(np.round(tab.rows[index]['hkl'], 4))
    assert tuple(np.round([float(v) for v in table.item(0, 0).text().split()], 4)) == key
    assert abs(float(table.item(0, heads.index('box I')).text()) - alone['box'][key][0]) <= 1e-4 * abs(alone['box'][key][0])


#: spots drawn out along the height of the panel, as on a sample with stacking faults: rms vertical 0.3 1/AA
STREAKS = (TILTED[0], TILTED[1], 0.3, 0.0)


@pytest.mark.parametrize('shape, streaks', [(TILTED, False), (STREAKS, True)])
def test_a_large_gap_between_box_and_shape_is_named_and_round_spots_have_none(tmp_path, shape, streaks):
    """Most samples have no stacking faults, so the default method stays, and a large
    box/shape gap is named. methodGap: the median of box over shape on the reflections strong in shape, large below
    BOX_SHAPE_GAP. The box's window widens to the spot (`_widened`), so that it holds a streak: the streaks are named from
    the widening, as elongated spots, on the height (their rms vertical 0.3 1/AA); every reflection whose window widened
    by more than ELONGATED on an axis is named on that axis with that factor, and no other."""
    df, ub, _spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, shape=shape)
    byMethod = dict((m, quiet(Integration.integrate, [df], ub, hkls, method=m)) for m in ('box', 'shape', 'gaussian'))
    gap = Integration.methodGap(byMethod)
    ratios = [one(byMethod['box'], h)['intensity'] / one(byMethod['shape'], h)['intensity'] for h in hkls]
    assert gap['count'] == len(hkls) and gap['ratio'] == pytest.approx(np.median(ratios), rel=1e-9)
    assert gap['large'] == (gap['ratio'] < Integration.BOX_SHAPE_GAP)
    assert Integration.methodGap({'box': byMethod['box']}) is None
    named = Integration.elongatedSpots(byMethod['box'])
    for h in hkls:
        r = one(byMethod['box'], h)
        mine = sorted((axis, by) for hkl, axis, by in named if np.allclose(hkl, h, atol=1e-6))
        wide = sorted((axis, by) for axis, by in zip(('A3', 'angle', 'height'), r['widenedBy'])
                      if by > Integration.ELONGATED)
        assert mine == wide, (h, mine, r['widenedBy'])
        if streaks:
            # every streak is named; on the height where the panel leaves its window room (rms 15 to 19 rows here, four of
            # them reach past a panel of 128 rows from three of the four places)
            assert mine, (h, r['widenedBy'])
    if streaks:
        assert 'height' in [axis for _h, axis, _by in named], named
    assert [by for _h, _axis, by in named] == sorted([by for _h, _axis, by in named], reverse=True)
    assert Integration.elongatedMessage(byMethod['box']).startswith('%d ' % len(named)) or not named


def test_the_report_of_an_all_methods_run_names_a_large_box_shape_gap(window, tmp_path):
    """The line in the report of the window, after Integrate with all methods ticked, on streaked spots."""
    df, ub, _spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, shape=STREAKS)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.integrateTab
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in hkls))
    tab.methodButtons['shape'].setChecked(True)
    tab.allMethodsBox.setChecked(True)
    quiet(tab.integrate)
    assert window.complaints == []
    # the streaks are named from the widening of the box's windows: on the height, each with its factor
    lines = [line for line in tab.report.toPlainText().splitlines() if line.startswith('elongated spots')]
    assert len(lines) == 1 and 'stacking faults' in lines[0], tab.report.toPlainText()
    assert int(lines[0].split(':', 1)[1].split()[0]) >= len(hkls) and ' height x' in lines[0], lines[0]
    tab.allMethodsBox.setChecked(False)
    quiet(tab.integrate)
    assert not any(line.startswith('elongated spots') for line in tab.report.toPlainText().splitlines())


def test_the_report_says_refine_the_UB_where_the_strong_spots_sit_off_their_predictions(window, tmp_path):
    """The UB-offset warning in the report of the window: a file whose UB is turned 0.8 degrees
    about the A3 axis from the one its spots were made with (the file's UB, applied on the Sample tab) gets the line;
    with its own UB, none."""
    places = PLACES + [(88, 96), (30, 120)]
    df = zebraScan(tmp_path, 24.0, 13.0)
    spots = [placed(df, row, column) for row, column in places]
    df._counts = synthetic(df, [(q, 6000.0, covariance(q, ROUND)) for q, _a, _l in spots])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, q) for q, _a, _l in spots]
    stored = np.array(df.fileUB, dtype=float)
    tab = window.integrateTab
    for turn, said in ((0.0, False), (0.8, True)):
        df.fileUB = UB.rotationA3(turn) @ stored            # the UB the file carries, which the Sample tab applies
        load(window, df)
        window.sampleTab.fileUBButton.click()
        tab.fromTyped.setChecked(True)
        tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in hkls))
        quiet(tab.integrate)
        assert window.complaints == []
        lines = [line for line in tab.report.toPlainText().splitlines() if line.startswith('UB  ')]
        assert len(lines) == int(said) and all('refine the UB' in line for line in lines), tab.report.toPlainText()


METHODS = ['box', 'ellipsoid', 'profile', 'intArea', 'adaptive', 'shape', 'gaussian']


def offPrediction(folder):
    """A tilted spot in the middle of the panel and the hkl predicted 2 degrees of A3 and 32 columns away from it, out of the
    reach of the search; the true hkl, and the centre of the spot as the window gives it: (A3, angle in the plane in
    degrees, height in m)."""
    df, ub, spots, hkls, _expected = tilted(folder, 24.0, 13.0)
    Q, a3, _L = spots[0]
    away = np.linalg.solve(ub, placed(df, PLACES[0][0], PLACES[0][1] + 32, 0.07 + 2.0)[0])
    geo = Integration._geometry(df)
    centre = (a3, float(np.degrees(geo['angle'][PLACES[0][1]])), float(geo['height'][PLACES[0][0]]))
    return df, ub, hkls, away, centre


@pytest.mark.parametrize('method', METHODS)
def test_a_spot_off_its_prediction_given_its_centre_by_hand_gives_the_full_intensity_in_every_method(tmp_path, method):
    """Every method takes a centre set by hand
    (byHand). Forward model: the spot asked by an hkl predicted 2 degrees and 32 columns off gives, with its centre set by
    hand, what the same spot gives asked where it is (3 %); without, much less. The result says so.
    The box and adaptive take the A3 half-width from the radii at the Q asked (1.95 degrees here, against 2.16 where the
    spot is): the pop-up sets that one too."""
    df, ub, hkls, away, centre = offPrediction(tmp_path)
    reference = one(quiet(Integration.integrate, [df], ub, hkls, method=method), hkls[0])
    true = reference['intensity']
    asked = [away] + list(hkls[1:])
    missed = one(quiet(Integration.integrate, [df], ub, asked, method=method), away)
    setting = dict({'centre': centre}, **({'a3Half': reference['a3HalfWidth']} if method in ('box', 'adaptive') else {}))
    hand = quiet(Integration.integrate, [df], ub, asked, method=method, byHand={tuple(away): setting})
    found = one(hand, away)
    assert abs(missed['intensity'] - true) > 0.3 * true, (missed['intensity'], true)
    assert abs(found['intensity'] - true) < 0.03 * true, (found['intensity'], true)
    assert found['centreByHand'] and found['byHand'] == setting
    for hkl in hkls[1:]:
        assert not one(hand, hkl)['centreByHand'] and 'byHand' not in one(hand, hkl)


@pytest.mark.parametrize('method', ['shape', 'gaussian'])
def test_the_region_of_one_reflection_set_by_hand_in_sigma_is_larger_and_holds_the_same_intensity(tmp_path, method):
    """byHand peakSigmas and shellSigmas: the region of that one reflection is 4 and 6 standard deviations of its spot
    instead of 3 and 4.5; the Gaussian spot of the forward model gives the same intensity (3 %) from more pixel-steps, and
    the other reflections are not changed at all."""
    df, ub, _spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0)
    plain = quiet(Integration.integrate, [df], ub, hkls, method=method)
    wide = quiet(Integration.integrate, [df], ub, hkls, method=method,
                 byHand={tuple(hkls[0]): {'peakSigmas': 4.0, 'shellSigmas': 6.0}})
    before, after = one(plain, hkls[0]), one(wide, hkls[0])
    assert after['count'] > 1.5 * before['count'] and abs(after['intensity'] - before['intensity']) < 0.03 * before['intensity']
    for hkl in hkls[1:]:
        assert one(wide, hkl)['intensity'] == one(plain, hkl)['intensity']


@pytest.mark.parametrize('method', ['box', 'profile', 'intArea'])
def test_centres_and_a3_widths_as_before_give_what_by_hand_gives(tmp_path, method):
    """The old arguments keep working (old projects): centres= and a3Widths= give the numbers byHand gives, and byHand
    background sets the background ends of that one reflection as `background` does for all."""
    df, ub, hkls, away, centre = offPrediction(tmp_path)
    asked = [away] + list(hkls[1:])
    old = quiet(Integration.integrate, [df], ub, asked, method=method, centres={tuple(away): centre},
                a3Widths={tuple(hkls[1]): 0.6})
    new = quiet(Integration.integrate, [df], ub, asked, method=method,
                byHand={tuple(away): {'centre': centre}, tuple(hkls[1]): {'a3Half': 0.6}})
    for hkl in asked:
        assert one(old, hkl)['intensity'] == one(new, hkl)['intensity']
    assert one(new, hkls[1])['a3HalfWidth'] == 0.6
    allOf = quiet(Integration.integrate, [df], ub, asked, method=method, background=0.5)
    oneOf = quiet(Integration.integrate, [df], ub, asked, method=method, byHand={tuple(hkls[2]): {'background': 0.5}})
    assert one(oneOf, hkls[2])['intensity'] == one(allOf, hkls[2])['intensity']


def popUpWindow(window, tmp_path, method):
    """The window on the scan of `offPrediction`, integrated with `method`: the true number of the spot (asked by its own
    hkl), then the list with the hkl predicted away from it, which is what the table holds."""
    df, _ub, hkls, away, centre = offPrediction(tmp_path)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    window.sampleTab.monitorScale.setValue(1.0)
    tab = window.integrateTab
    tab.fromTyped.setChecked(True)
    tab.methodButtons[method].setChecked(True)

    def asking(listed):
        tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in listed))
        quiet(tab.integrate)
        assert window.complaints == []
    asking(hkls)
    true = one(tab.results, hkls[0])
    asking([away] + list(hkls[1:]))
    return tab, hkls, away, centre, true


def rowOf(tab, hkl):
    index = [i for i, row in enumerate(tab.rows) if np.allclose(row['hkl'], hkl)][0]
    return [r for r in range(tab.table.rowCount()) if tab.table.item(r, 0).data(0x0100) == index][0]


def clickIn(dialog, names, x, y):
    """A click in the axes of the pop-up that shows `names` (as _clickAxes), at x, y in its units."""
    from matplotlib.backend_bases import MouseEvent
    canvas = dialog.canvas.canvas
    canvas.draw()
    ax = [ax for ax, shown in dialog.clickAxes.items() if shown == names][0]
    px, py = ax.transData.transform((x, y))
    canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', canvas, px, py, button=1))


def test_the_pop_up_of_one_reflection_sets_its_centre_by_hand_and_the_shape_then_gives_its_full_intensity(window, tmp_path):
    """Setting the centre by hand seemed to do nothing, so a pop-up sets the values of one reflection by hand. The main
    row has no centre button and no A3 half-width any more:
    "this reflection..." beside the table opens the pop-up of the selected one, titled with hkl, file and method. Its boxes
    are empty, the automatic values greyed in them. Forward model: the spot asked by an hkl predicted away from it, with
    shape (ZEBRA's default), given its centre in the boxes: Preview shows the full intensity (3 %) and keeps nothing; Apply
    keeps it, integrates again and closes; the row says "by hand", the report counts it, the other rows are untouched."""
    import os
    from DMCpyZEBRA import Integration
    tab, hkls, away, centre, true = popUpWindow(window, tmp_path, 'shape')
    true = true['intensity']
    assert abs(one(tab.results, away)['intensity'] - true) > 0.3 * true
    for gone in ('centreButton', 'a3Half', 'a3SetButton', 'a3ClearButton'):
        assert not hasattr(tab, gone), gone
    tab.table.selectRow(rowOf(tab, away))
    row = tab._selected()
    tab.byHandButton.click()
    dialog = tab.byHandDialog
    assert dialog.isVisible() and dialog.key == Integration._key(row['hkl'])
    title = dialog.windowTitle()
    assert '(%s)' % ' '.join('%g' % round(v, 3) for v in row['hkl']) in title, title
    assert 'shape' in title and os.path.basename(str(row['behind'][0]['file'])) in title, title
    for name in ('a3', 'angle', 'height', 'peakSigmas', 'shellSigmas'):
        assert dialog.edits[name].isVisible() and dialog.edits[name].text() == '', name
        float(dialog.edits[name].placeholderText())
    assert abs(float(dialog.edits['a3'].placeholderText()) - row['behind'][0]['region']['centre'][0]) < 2e-3
    assert float(dialog.edits['peakSigmas'].placeholderText()) == tab.peakSigmas.value()
    dialog.edits['a3'].setText('%.4f' % centre[0])
    dialog.edits['angle'].setText('%.4f' % centre[1])
    dialog.edits['height'].setText('%.4f' % (1e3 * centre[2]))
    before = [(r['intensity'], r['sigma']) for r in tab.results]
    quiet(dialog.previewButton.click)
    assert window.complaints == [] and dialog.isVisible()
    assert [(r['intensity'], r['sigma']) for r in tab.results] == before and not tab.byHand
    assert abs(dialog.after['intensity'] - true) < 0.03 * true, (dialog.after['intensity'], true)
    text = dialog.numbers.text()
    assert 'before' in text and 'after' in text and '%.5g' % dialog.after['intensity'] in text, text
    quiet(dialog.applyButton.click)
    assert window.complaints == [] and not dialog.isVisible()
    assert list(tab.byHand) == [dialog.key] and list(tab.byHand[dialog.key]) == ['centre']
    assert np.allclose(tab.byHand[dialog.key]['centre'], centre, atol=1e-4)
    found = one(tab.results, away)
    assert abs(found['intensity'] - true) < 0.03 * true and found['byHand'] and found['centreByHand']
    assert np.allclose(tab._selected()['hkl'], away)
    assert 'by hand' in tab._flagText(tab._selected())
    assert 'set by hand           : 1' in tab.report.toPlainText(), tab.report.toPlainText()
    for hkl in hkls[1:]:
        assert 'byHand' not in one(tab.results, hkl) and 'by hand' not in tab._flagText(tab.rows[[i for i, r in enumerate(
            tab.rows) if np.allclose(r['hkl'], hkl)][0]])


@pytest.mark.parametrize('method, shown, hidden', [
    ('box', ('a3Half', 'background'), ('peakSigmas', 'shellSigmas')),
    ('intArea', ('a3Half', 'background'), ('peakSigmas', 'shellSigmas')),
    ('gaussian', ('peakSigmas', 'shellSigmas'), ('a3Half', 'background')),
    ('ellipsoid', (), ('a3Half', 'background', 'peakSigmas', 'shellSigmas'))])
def test_the_pop_up_offers_the_size_and_the_background_of_the_method_with_the_automatic_values_greyed(
        window, tmp_path, method, shown, hidden):
    """The size of the region and its background, as the method has them: the A3 half-width (this replaces the box of the
    main row) and the background ends for the box family, the peak and the shell in standard deviations for shape and the
    3D Gaussian, the centre alone for the ellipsoid. Empty boxes, the automatic value greyed in each."""
    from DMCpyZEBRA import Integration
    tab, _hkls, away, _centre, _true = popUpWindow(window, tmp_path, method)
    tab.table.selectRow(rowOf(tab, away))
    result = tab._selected()['behind'][0]
    quiet(tab.openByHand)
    dialog = tab.byHandDialog
    assert method in dialog.windowTitle()
    for name in ('a3', 'angle', 'height') + shown:
        assert dialog.edits[name].isVisible() and dialog.edits[name].text() == '', name
    for name in hidden:
        assert not dialog.edits[name].isVisible(), name
    if 'a3Half' in shown:
        assert abs(float(dialog.edits['a3Half'].placeholderText()) - result['a3HalfWidth']) < 2e-3
        assert float(dialog.edits['background'].placeholderText()) == Integration.BACKGROUND
    if 'peakSigmas' in shown:
        assert float(dialog.edits['peakSigmas'].placeholderText()) == tab.peakSigmas.value()
        assert float(dialog.edits['shellSigmas'].placeholderText()) == tab.shellSigmas.value()
    dialog.cancelButton.click()
    assert not dialog.isVisible() and not tab.byHand


def test_a_right_click_opens_the_pop_up_a_click_in_its_pictures_sets_the_centre_and_reset_forgets_what_was_set(
        window, tmp_path):
    """A right-click on a row opens the pop-up of that row directly (double-click stays the 3D viewer). A click in the
    detector picture of the pop-up puts the angle and the height in the boxes, a click in its rocking curve the A3; Cancel
    keeps nothing. The A3 half-width set there is what the box integrates over; the pop-up opens with what is set
    in the boxes; Reset this reflection forgets it and integrates again."""
    tab, hkls, away, _centre, _true = popUpWindow(window, tmp_path, 'box')
    window.resize(1600, 1000)
    window.show()
    try:
        page = tab
        while page.parentWidget() is not None:
            if isinstance(page.parentWidget(), window.gui.QtWidgets.QStackedWidget):
                page.parentWidget().setCurrentWidget(page)
            page = page.parentWidget()
        window.gui.QtWidgets.QApplication.processEvents()
        tab.table.selectRow(rowOf(tab, hkls[1]))
        target = rowOf(tab, away)
        place = tab.table.visualItemRect(tab.table.item(target, 0)).center()
        tab.table.customContextMenuRequested.emit(place)
        dialog = tab.byHandDialog
        assert dialog.isVisible() and np.allclose(tab._selected()['hkl'], away)
        result = tab._selected()['behind'][0]
        a0, g0, z0 = result['region']['centre']
        side = -1.0 if g0 < 0 else 1.0
        clickIn(dialog, ('twoTheta', 'height'), abs(np.degrees(g0)) + 0.2, 1e3 * z0 + 3.0)
        assert abs(float(dialog.edits['angle'].text()) - side * (abs(np.degrees(g0)) + 0.2)) < 1e-4
        assert abs(float(dialog.edits['height'].text()) - (1e3 * z0 + 3.0)) < 1e-3 and dialog.edits['a3'].text() == ''
        clickIn(dialog, ('a3', None), a0 + 0.3, np.mean(dialog.canvas.figure.axes[0].get_ylim()))
        assert abs(float(dialog.edits['a3'].text()) - (a0 + 0.3)) < 1e-4
        dialog.cancelButton.click()
        assert not dialog.isVisible() and not tab.byHand
    finally:
        window.hide()
    quiet(tab.openByHand)
    dialog = tab.byHandDialog
    assert dialog.edits['a3'].text() == '' and dialog.edits['a3Half'].text() == ''
    dialog.edits['a3Half'].setText('1.2')
    quiet(dialog.applyButton.click)
    key = dialog.key
    assert tab.byHand == {key: {'a3Half': 1.2}}
    found = one(tab.results, away)
    assert found['a3HalfWidth'] == 1.2 and found['byHand'] == {'a3Half': 1.2}
    quiet(tab.openByHand)
    dialog = tab.byHandDialog
    assert dialog.edits['a3Half'].text() == '1.2'
    quiet(dialog.resetButton.click)
    assert window.complaints == [] and not dialog.isVisible() and tab.byHand == {}
    found = one(tab.results, away)
    assert 'byHand' not in found and found['a3HalfWidth'] != 1.2


def test_what_is_set_by_hand_is_saved_with_the_settings_listed_in_the_export_kept_by_skip_flagged_and_cleared_in_settings(
        window, tmp_path):
    """What is set by hand is kept through new integrations, saved with the settings of the tab (hkl as text) and read
    back. The provenance of an export lists it; "by hand" alone does not drop a row with skip flagged ticked. "clear all
    set by hand" in Settings forgets everything and integrates again."""
    import json
    from DMCpyZEBRA import Integration
    tab, _hkls, away, centre, _true = popUpWindow(window, tmp_path, 'shape')
    tab.table.selectRow(rowOf(tab, away))
    quiet(tab.openByHand)
    dialog = tab.byHandDialog
    for name, value in zip(('a3', 'angle', 'height'), (centre[0], centre[1], 1e3 * centre[2])):
        dialog.edits[name].setText('%.4f' % value)
    dialog.edits['peakSigmas'].setText('3.5')
    quiet(dialog.applyButton.click)
    key = dialog.key
    quiet(tab.integrate)
    assert list(tab.byHand) == [key] and one(tab.results, away)['byHand']
    blob = json.loads(json.dumps(tab.settings()))
    entry = blob['byHand']['%g %g %g' % key]
    assert np.allclose(entry['centre'], centre, atol=1e-4) and entry['peakSigmas'] == 3.5
    kept = dict(tab.byHand)
    tab.byHand = {}
    tab.setSettings(blob)
    assert list(tab.byHand) == [key] and np.allclose(tab.byHand[key]['centre'], kept[key]['centre'])
    assert tab.byHand[key]['peakSigmas'] == 3.5
    tab.skipBox.setChecked(True)
    path = tmp_path / 'set.txt'
    quiet(tab.exportTo, str(path))
    text = path.read_text()
    assert '"byHand"' in text and '"%g %g %g"' % key in text
    measured = Integration._measured(tab.rows, True)
    assert any(np.allclose(r['hkl'], away) for r in measured)
    assert 'exported set.txt: %d of %d rows' % (len(measured), len(tab.rows)) in tab.report.toPlainText()
    assert tab.settingsDialog.isAncestorOf(tab.clearByHandButton)
    quiet(tab.clearByHandButton.click)
    assert tab.byHand == {} and not any(r.get('byHand') for r in tab.results)


def test_single_spots_with_counting_noise_have_no_second_maximum(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0)
    rng = np.random.default_rng(11)
    for _draw in range(3):
        df._counts = rng.poisson(expected / 20.0).astype(float)
        for r in quiet(Integration.integrate, [df], ub, hkls, method='shape', splitPeaks=True):
            assert r['splitTested'] and r['secondMaxima'] is None, r['secondMaxima']


@pytest.mark.parametrize('method', ['box', 'shape'])
def test_a_powder_line_through_every_frame_beside_a_spot_is_not_its_second_maximum(tmp_path, method):
    """In a DMC series a strong reflection read several times its value in one run. A powder line, the
    same in every frame, 7.5 widths of the spot to one side, where the background of the detector does not take it away,
    was a second maximum that no reflection explains, and was added. A second maximum is one only where its counts fall
    back along A3 on both sides; a line through every frame never does. Forward model: one tilted spot and a line
    constant in A3, Gaussian across columns, through all rows; no map (detectorBackground False)."""
    df, ub, _middle, first, _last, strong, part = parted(tmp_path, 0.0, second=0.0)
    hkls = [first] + strong
    plain = one(quiet(Integration.integrate, [df], ub, hkls, method='shape', propagation=KNOWN, detectorBackground=False),
                first)
    assert plain['splitTested'] and plain['secondMaxima'] is None
    width = float(np.sqrt(np.asarray(plain['covariance'], dtype=float)[2, 2]))
    at = float(plain['spotCentre'][2]) + 7.5 * width
    monitor = np.asarray(df.monitor, float).reshape(-1, 1, 1)
    height = 0.3 * float((np.asarray(df.counts, float) / monitor - 2.0).max())
    columns = np.arange(df.countShape[2], dtype=float)
    df._counts = np.asarray(df.counts, float) + monitor * height * np.exp(-0.5 * ((columns - at) / width) ** 2)
    r = one(quiet(Integration.integrate, [df], ub, hkls, method=method, propagation=KNOWN, detectorBackground=False), first)
    assert r['splitTested'] and not r['secondMaximum'] and r['secondMaxima'] is None, r['secondMaxima']
    off = one(quiet(Integration.integrate, [df], ub, hkls, method=method, splitPeaks=False, detectorBackground=False), first)
    assert r['intensity'] == off['intensity']


def test_the_split_rule_needs_the_shape_of_strong_spots_and_says_when_it_had_none(tmp_path):
    df, ub, middle, _one, _two, strong, part = parted(tmp_path, 3.0)
    df._counts = synthetic(df, [(ub @ middle, 3000.0, covariance(ub @ middle))])
    r = one(quiet(Integration.integrate, [df], ub, [middle], method='box', splitPeaks=True), middle)
    assert r['splitTested'] is False and not r['secondMaximum'] and r['secondMaxima'] is None


@pytest.mark.parametrize('method', ['box', 'shape'])
def test_a_frame_whose_A3_is_out_of_sequence_takes_the_A3_it_should_have(tmp_path, method):
    """In a test file the omega of a frame near its end was stored as the start of the scan. The loader masks a frame whose
    angle is off the even axis, but the integration took the step as the mean of all A3 differences and the weight of a frame
    from its neighbours' A3, so that one such frame made the step of that scan 0.97 degrees instead of 0.5, and the frames beside it
    weigh some 70 degrees. Now the masked frame takes the A3 the others say it should have, and integrate says so: the scan
    integrates as the same scan with the right A3 and that frame masked."""
    bad = 78                                            # in the middle of the spots, which sit near frame 75
    wrong = OMEGA.copy()
    wrong[bad] = OMEGA[0]                               # as there: stored as the start of the scan
    df, ub, spots, hkls, expected = quiet(tilted, tmp_path, 24.0, 13.0, n=len(wrong), omega=wrong)
    ref, _ub, _s, _h, _e = quiet(tilted, tmp_path, 24.0, 13.0, name='zebra2026n000002.hdf')
    assert df.frameMask[bad] and df.frameMask.sum() == 1 and not ref.frameMask.any()
    ref.mask = np.array(ref.mask)
    ref.mask[bad] = True
    ref._counts = np.array(ref.counts, dtype=float)
    ref._counts[bad] = np.asarray(df.counts, dtype=float)[bad]      # masked in both: the same counts
    geo, right = Integration._geometry(df), Integration._geometry(ref)
    assert abs(geo['step'] - 0.2) < 1e-5, geo['step']         # omega is stored as float32
    assert np.allclose(geo['a3'], right['a3']) and np.allclose(geo['weight'], right['weight'])
    with pytest.warns(UserWarning, match='frame %d .*out of sequence' % bad):
        got = Integration.integrate([df], ub, hkls, method=method)
    want = quiet(Integration.integrate, [ref], ub, hkls, method=method)
    for g, w in zip(got, want):                       # rtol: the A3 put in is exact, the reference's is float32
        assert np.isclose(g['intensity'], w['intensity'], rtol=1e-6) and np.isclose(g['sigma'], w['sigma'], rtol=1e-6), \
            (g['hkl'], g['intensity'], w['intensity'], g['sigma'], w['sigma'])


class WithoutFrameMask(object):
    """A DataFile as DMCpy's are: without frameMask, a frame masked only through every pixel of its mask."""

    def __init__(self, df):
        self.__dict__['_df'] = df

    def __getattr__(self, name):
        if name == 'frameMask':
            raise AttributeError(name)
        return getattr(self._df, name)


@pytest.mark.parametrize('hidden', [False, True])
def test_two_scans_joined_at_their_joint_keep_a_masked_frame_out_of_sequence_at_the_A3_it_should_have(tmp_path, hidden):
    """A reflection cut by the end of one scan and the start of the next is integrated over the two
    joined; the joined scan carries the frames masked in each, so that a frame there whose A3 is out of sequence takes the
    A3 it should have, as in one scan, and the result is that of the same two scans with the right A3 and that frame
    masked. A frame is masked where frameMask says so, or, in a DataFile without frameMask (DMCpy's), where every pixel of
    it is masked (`_maskedFrames`, the same lines as DMCpy's)."""
    whole, ub, spots, hkls, expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    blobs = [(Q, S, covariance(Q)) for (Q, _a3, _L), S in zip(spots, STRONG[:1])]
    angles = {'n': len(OMEGA), D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])}
    joint, bad = len(OMEGA) // 2, 3                     # the spot is at the joint; frame 3 of the second scan is off
    wrong = OMEGA[joint:].copy()
    wrong[bad] = OMEGA[0]
    scans = {}
    for name, first, second in (('right', OMEGA[:joint + 1], OMEGA[joint:]), ('wrong', OMEGA[:joint + 1], wrong)):
        folder = tmp_path / name
        folder.mkdir()
        a = made(folder, 'zebra2026n000002.hdf', **dict(angles, n=len(first), omega=first))
        b = made(folder, 'zebra2026n000003.hdf', **dict(angles, n=len(second), omega=second))
        a._counts = synthetic(a, blobs)
        # the counts are what the detector saw at the right angle; only the angle stored is wrong
        b._counts = scans['right'][1]._counts.copy() if name == 'wrong' else synthetic(b, blobs)
        scans[name] = (a, b)
    right, broken = scans['right'], scans['wrong']
    assert broken[1].frameMask[bad] and broken[1].frameMask.sum() == 1 and not right[1].frameMask.any()
    right[1].mask = np.array(right[1].mask)
    right[1].mask[bad] = True
    assert np.asarray(broken[1].mask)[bad].all()        # the loader masks every pixel of that frame as well
    if hidden:
        right, broken = [WithoutFrameMask(f) for f in right], [WithoutFrameMask(f) for f in broken]
        assert not hasattr(broken[1], 'frameMask')
        with pytest.warns(UserWarning, match='frame %d .*out of sequence' % bad):
            alone = Integration._geometry(broken[1])
        assert abs(alone['step'] - 0.2) < 1e-5 and np.allclose(alone['a3'], Integration._geometry(right[1])['a3'])
    for method in ('box', 'shape'):
        with pytest.warns(UserWarning, match='out of sequence'):
            got = [r for r in Integration.integrate(list(broken), ub, hkls, method=method) if r.get('stitched')]
        want = [r for r in quiet(Integration.integrate, list(right), ub, hkls, method=method) if r.get('stitched')]
        assert len(got) == len(want) == 1, (method, len(got), len(want))
        assert np.isclose(got[0]['intensity'], want[0]['intensity'], rtol=1e-6) and \
            np.isclose(got[0]['sigma'], want[0]['sigma'], rtol=1e-6), (method, got[0]['intensity'], want[0]['intensity'])


class PartOf(object):
    """Some of the frames of a DataFile, as a scan of its own (as DMC's test does it)."""

    def __init__(self, df, frames, name):
        self.__dict__.update(_df=df, _frames=frames, fileName=name)

    def __getattr__(self, name):
        if name in ('A3', 'counts', 'monitor', 'mask', 'frameMask'):
            return np.asarray(getattr(self._df, name))[self._frames]
        return getattr(self._df, name)


def test_a_reflection_at_the_joint_of_two_scans_is_integrated_as_in_the_scan_whole(tmp_path):
    """Two scans joined at the joint are one
    measurement, and their background of the detector is that of the frames of both, the frame they share counted once;
    before, the joined scan took it from its own frames round the joint (80 to each side), and it differed from that of the
    scan whole. The ZEBRA twin of DMC's test: the same frames as one scan of 400 and as two that share the frame at the
    joint; the map over the box is the same, and so are the box's intensity and error."""
    omega = 20.0 + 0.2 * np.arange(400)
    whole, ub, spots, hkls, expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1],
                                             n=len(omega), omega=omega)
    joint = int(np.argmin(np.abs(-omega - spots[0][1])))     # the spot is at the joint
    # two scans that share the frame at the joint, as consecutive scans do: the frames of the one, with its monitor
    parts = [PartOf(whole, slice(0, joint + 1), 'first'), PartOf(whole, slice(joint, len(omega)), 'second')]
    alone = quiet(Integration.integrate, [whole], ub, hkls, method='box', search=False)[0]
    results = quiet(Integration.integrate, parts, ub, hkls, method='box', search=False)
    stitched = [r for r in results if r.get('stitched')]
    assert len(stitched) == 1 and alone['detectorBackground'] > 0
    assert abs(stitched[0]['detectorBackground'] / alone['detectorBackground'] - 1.0) < 1e-12, \
        (stitched[0]['detectorBackground'], alone['detectorBackground'])
    assert abs(stitched[0]['intensity'] / alone['intensity'] - 1.0) < 1e-9
    assert abs(stitched[0]['sigma'] / alone['sigma'] - 1.0) < 1e-9


def test_without_a_background_the_box_is_the_sum_of_the_counts_and_no_map_is_taken_off(tmp_path):
    """(On DMC: 0.22748 against 0.21896.) background=0 means no background subtraction at
    all, so it takes no background of the detector off either, and the box is the weighted sum of its rocking curve of the
    counts (the ZEBRA twin of DMC's test of the rocking curve against the box)."""
    df, ub, spots, hkls, expected = quiet(tilted, tmp_path, 24.0, 13.0)
    for hkl in hkls:
        whole = quiet(Integration.integrate, [df], ub, [hkl], method='box', background=0, search=False)[0]
        a3, profile, sigma, window = quiet(Integration.rockingCurve, df, ub, hkl, background=0, details=True,
                                           region=whole['region'], trim=True)
        assert whole['detectorBackground'] == 0.0
        assert abs(float(window['weight'] @ profile) - whole['intensity']) < 1e-9 * abs(whole['intensity']), \
            (float(window['weight'] @ profile), whole['intensity'])


def covered(windows, shape):
    """The pixel-steps inside the windows the background of the detector leaves out."""
    inside = np.zeros(shape, dtype=bool)
    for s0, s1, r0, r1, c0, c1 in windows:
        inside[s0:s1, r0:r1, c0:c1] = True
    return inside


def test_a_centre_set_by_hand_is_kept_out_of_the_background_of_the_detector(tmp_path, monkeypatch):
    """The frames round every reflection are
    left out of the background of the detector, but round its prediction only, so that a spot whose centre is set by hand
    elsewhere was in its own background. A file whose A3 is shifted by twice the half-width of the window, integrated with
    the centre put as far by hand, gives what the unshifted file gives at the prediction (the ZEBRA twin of DMC's test)."""
    df, ub, spots, hkls, expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    folder = tmp_path / 'shifted'
    folder.mkdir()
    given, maps = [], []
    background = Integration._detectorBackground

    def spy(data, windows, *a, **k):
        given.append(list(windows))
        maps.append(background(data, windows, *a, **k))
        return maps[-1]
    monkeypatch.setattr(Integration, '_detectorBackground', spy)
    for method in ('box', 'intArea'):
        plain = quiet(Integration.integrate, [df], ub, hkls, method=method, search=False)[0]
        d = 2.0 * plain['a3HalfWidth']
        moved = made(folder, 'zebra2026n%06d.hdf' % (10 + len(method)), n=len(OMEGA), omega=OMEGA - d,
                     **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])})
        assert np.allclose(np.asarray(moved.A3, float), np.asarray(df.A3, float) + d, atol=1e-4)
        moved._counts = np.array(df._counts)                 # the same counts, labelled with A3 d further
        astray = quiet(Integration.integrate, [moved], ub, hkls, method=method, search=False)[0]
        del given[:], maps[:]
        hand = quiet(Integration.integrate, [moved], ub, hkls, method=method,
                     centres={tuple(hkls[0]): (plain['region']['centre'][0] + d, None, None)})[0]
        # on the windows themselves: every pixel-step of the region put there by hand is left out of the map the result
        # rests on, the last one made (its mean over the unmasked pixel-steps of the region, one spot alone here, is the
        # result's detectorBackground; the survey's map before it leaves out narrower windows)
        (s0, s1), (r0, r1), (c0, c1) = hand['region']['steps'], hand['region']['rows'], hand['region']['columns']
        assert covered(given[-1], np.shape(moved.counts))[s0:s1, r0:r1, c0:c1].all(), method
        good = ~Integration._scanData(moved, True)['mask'][s0:s1, r0:r1, c0:c1]

        def over(found):
            level = np.broadcast_to(np.asarray(found['fixed'], dtype=float), np.shape(moved.counts))
            return float(level[s0:s1, r0:r1, c0:c1][good].mean())
        assert np.isclose(hand['detectorBackground'], over(maps[-1]), rtol=1e-9, atol=0), \
            (method, hand['detectorBackground'], [over(m) for m in maps])
        assert all(over(m) == over(maps[-1]) or not np.isclose(hand['detectorBackground'], over(m), rtol=1e-9, atol=0)
                   for m in maps[:-1]), (method, hand['detectorBackground'], [over(m) for m in maps])
        assert abs(astray['intensity'] / plain['intensity'] - 1.0) > 0.05, method
        assert hand['centreByHand'] and not plain['centreByHand']
        assert np.isclose(hand['intensity'], plain['intensity'], rtol=1e-6), (method, hand['intensity'], plain['intensity'])
        # the error to 1e-3, as in DMC's twin: in the shifted file the map leaves out the window widened to the spot at the
        # prediction (now off the spot) and the one set by hand, so that over the region it rests on 39 frames against 80
        # and its variance is doubled; the box is unaffected (the map cancels in it), intArea's fit takes part of it
        # (1.6e-4 here); with the spot in its own background it was 2.9e-4
        assert np.isclose(hand['sigma'], plain['sigma'], rtol=1e-3), (method, hand['sigma'], plain['sigma'])


def test_the_background_and_the_rocking_curve_of_a_result_are_on_the_scale_of_the_counts(tmp_path):
    """With the background of the detector subtracted,
    the background of a result and its own rocking curve came out on the subtracted scale (a flat level as about 0), while
    everything that draws them draws them over the counts. They are on the scale of the counts again, the map they hold is
    in detectorBackground, and the intensity is that with the map. The ZEBRA twins of DMC's tests of the known background,
    the rocking curve against the box and the pictures against the curve, which the merge cannot run on DMC files."""
    flat = 2.0                                          # the level `synthetic` puts under the spots, per monitor
    df, ub, spots, hkls, expected = quiet(tilted, tmp_path, 24.0, 13.0)
    data = Integration._scanData(df, True)
    y = np.asarray(data['counts'], float) / (data['normalization'][None] * data['monitor'][:, None, None])
    y = np.where(data['mask'], 0.0, y)                  # the masked pixels (the edges of the lit part) are not in a curve
    level = flat / float(np.median(data['normalization']))
    for method in FEATURE_METHODS:
        results = quiet(Integration.integrate, [df], ub, hkls, method=method)
        # the same without the map: on a flat level the map takes nothing that matters, so what is shown is the same (the
        # background is above the flat level here: the box's ends and the shell hold the tails of these wide spots)
        plain = quiet(Integration.integrate, [df], ub, hkls, method=method, detectorBackground=False)
        for i, (r, p) in enumerate(zip(results, plain)):
            assert abs(r['detectorBackground'] - level) < 1e-3 * level, (method, r['detectorBackground'], level)
            assert p['detectorBackground'] == 0.0, method
            assert abs(r['background'] - p['background']) < 1e-4 * p['background'], (method, r['background'], p['background'])
            assert np.allclose(r['curve']['y'], p['curve']['y'], rtol=1e-4), method
            curve = r['curve']
            if curve.get('kind') != 'ellipsoid':
                (s0, s1), (r0, r1), (c0, c1) = r['region']['steps'], r['region']['rows'], r['region']['columns']
                # where another reflection of the lattice lies in a background end, its window is left out of the
                # curve; on every step where nothing was, the curve is the sum of the counts
                unmasked = (~data['mask'][s0:s1, r0:r1, c0:c1]).sum(axis=(1, 2))
                nothingOut = np.asarray(curve['used']) == unmasked
                # the forward model: a step can lose pixels only where another spot's window (of this one's half widths,
                # at its own A3, row and column; a step and a pixel to spare) reaches it in A3 and on the detector
                stepsA3 = np.asarray(df.A3, dtype=float)[s0:s1]
                step = float(np.median(np.abs(np.diff(np.asarray(df.A3, dtype=float)))))
                half = r['region']['halves'][0]
                reached = np.zeros(len(stepsA3), dtype=bool)
                for j, ((_q, a3j, _l), (row, column)) in enumerate(zip(spots, PLACES)):
                    if j != i and abs(row - 0.5 * (r0 + r1)) <= (r1 - r0) + 1 \
                            and abs(column - 0.5 * (c0 + c1)) <= (c1 - c0) + 1:
                        reached |= np.abs(stepsA3 - a3j) <= half + step
                # and the reflections of the lattice not asked, where the result places them (A3, angle, height)
                (gamma0, height0), (halfGamma, halfZ) = r['region']['centre'][1:], r['region']['halves'][1:]
                for other in r.get('nearby') or []:
                    if abs(other['gamma'] - gamma0) <= 2.1 * halfGamma and abs(other['height'] - height0) <= 2.1 * halfZ:
                        reached |= np.abs(stepsA3 - other['a3']) <= half + step
                assert nothingOut[~reached].all(), (method, i, np.flatnonzero(~nothingOut & ~reached))
                np.testing.assert_allclose(curve['y'][nothingOut], y[s0:s1, r0:r1, c0:c1].sum(axis=(1, 2))[nothingOut],
                                           rtol=1e-12)
            else:
                assert abs(curve['background'] - r['background']) < 1e-12 * level, method
    for hkl in hkls:
        # rockingCurve takes the window at the prediction: the box without the search of the peak (ZEBRA) takes it there
        # too; the window itself is each result's, widened to the spot, which rockingCurve takes from it (region=)
        box = quiet(Integration.integrate, [df], ub, [hkl], method='box', search=False)[0]
        off = quiet(Integration.integrate, [df], ub, [hkl], method='box', search=False, detectorBackground=False)[0]

        def lineOf(result):
            a3, profile, sigma, window = quiet(Integration.rockingCurve, df, ub, hkl, details=True,
                                               region=result['region'])
            x = a3 - window['a3']
            peak = np.abs(x) <= window['half']
            return np.polyfit(x[~peak], (profile / window['used'])[~peak], 1)[1]
        line = lineOf(off)
        assert abs(line - off['background']) < 1e-9 * abs(off['background']), (line, off['background'])
        # with the map, the box puts back one level of it; where another reflection's window is left out of an end, the
        # map over the pixels used there is that level only to within its own spread, and so is the intensity with it
        line = lineOf(box)
        assert abs(line - box['background']) < 1e-4 * abs(box['background']), (line, box['background'])
        assert abs(box['intensity'] - off['intensity']) < 1e-6 * abs(off['intensity']), (box['intensity'], off['intensity'])


def test_the_rocking_curve_leaves_out_the_window_of_a_lattice_reflection_in_a_background_end_as_the_box_does(tmp_path):
    """The box leaves the window of every other reflection of the lattice out of its background
    ends, and the rocking curve drawn of it left nothing out, so that what was drawn was not what was used. A strong
    reflection of the lattice, not asked for, lies beside one end of an asked one, beyond the detector window (so that
    nothing is narrowed) but with its own window over part of it: the curve is the sum of the pixels the box used on every
    step, and that end is on the level of the other, not on the neighbour's spot."""
    row, column = PLACES[0]
    alone, ubFile, spots, _hkls, _expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=[6000.0], places=[(row, column)])
    region = quiet(Integration.integrate, [alone], ubFile, _hkls, method='box', search=False)[0]['region']
    halfA3 = region['halves'][0]
    halfColumns = 0.5 * (region['columns'][1] - region['columns'][0])
    asked, a3Asked, _L = placed(alone, row, column)
    beside, a3Beside, _L = placed(alone, row, column + int(round(1.3 * halfColumns)), 0.07 + 1.3 * halfA3)
    # a lattice of which the neighbour is (1, 0, 0) and no other point is near: b* and c* longer than the sphere is wide
    across = np.cross(beside, [0.0, 0.0, 1.0])
    ub = np.column_stack([beside, 30.0 * across / np.linalg.norm(across),
                          30.0 * np.cross(beside, across) / np.linalg.norm(np.cross(beside, across))])
    assert 30.0 > 2.0 * float(alone.Ki)
    df = made(tmp_path, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
              **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])})
    df._counts = synthetic(df, [(asked, 6000.0, covariance(asked)), (beside, 30000.0, covariance(beside))])
    hkl = list(np.linalg.solve(ub, asked))
    box = quiet(Integration.integrate, [df], ub, [hkl], method='box', search=False)[0]
    assert not box['narrowed'] and box['region']['blocked'] == []
    # as the Integrate tab draws a box row: without what the box gave away to the neighbour
    a3, profile, sigma, window = quiet(Integration.rockingCurve, df, ub, hkl, details=True, trim=True,
                                       region=box['region'])
    data = Integration._scanData(df, True)
    (s0, s1), (r0, r1), (c0, c1) = box['region']['steps'], box['region']['rows'], box['region']['columns']
    unmasked = (~data['mask'][s0:s1, r0:r1, c0:c1]).sum(axis=(1, 2))
    x = np.asarray(box['curve']['a3']) - box['curve']['predicted']
    near = np.sign(a3Beside - a3Asked) * x > box['region']['halves'][0]
    far = -np.sign(a3Beside - a3Asked) * x > box['region']['halves'][0]
    assert near.any() and far.any()
    assert (np.asarray(box['curve']['used'])[near] < unmasked[near]).any()      # the neighbour's window was in that end
    np.testing.assert_allclose(a3, box['curve']['a3'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(window['used'], box['curve']['used'])
    np.testing.assert_allclose(profile, box['curve']['y'], rtol=1e-12)
    np.testing.assert_allclose(sigma, box['curve']['sigma'], rtol=1e-12)
    perPixel = profile / np.maximum(window['used'], 1)
    assert abs(perPixel[near].mean() - perPixel[far].mean()) < 0.2 * perPixel[far].mean(), (perPixel[near], perPixel[far])


WIDE = (0.027, 0.045, 0.05, 0.6)            # TILTED, 1.5 times wider


@pytest.mark.parametrize('method', ['shape', 'gaussian'])
def test_in_a_series_a_weak_reflection_takes_its_shape_from_the_file_where_it_is_strong(tmp_path, method):
    # the same reflection strong at the lowest temperature and weak at the other, and 1.5 times wider than its neighbours:
    # with reference 'lowest' it takes its own shape and place from there, and comes out whole
    files, weights = [], (6000.0, 0.3)
    for i, weight in enumerate(weights):
        df = made(tmp_path, 'zebra2026n00000%d.hdf' % (i + 1), n=len(OMEGA), omega=OMEGA,
                  **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])})
        spots = [placed(df, row, column) for row, column in PLACES]
        df._counts = synthetic(df, [(Q, S, covariance(Q, shape)) for (Q, _a3, _L), S, shape
                                    in zip(spots, (weight,) + tuple(STRONG[1:]), (WIDE, TILTED, TILTED, TILTED))])
        files.append(df)
    ub = np.asarray(files[0].sample.UB, float)
    hkls = [np.linalg.solve(ub, Q) for Q, _a3, _L in spots]
    truth = weights[1] * spots[0][2] / float(files[0].Ki)
    rows = quiet(Integration.series, files, ub, hkls, values=[0.1, 10.0], method=method, reference='lowest')
    low, high = [[r for r in rows if np.allclose(r['hkl'], hkls[0]) and r['fileIndex'] == i][0] for i in (0, 1)]
    assert low['shapeFrom'] == 'own' and high['intensity'] < 20.0 * high['sigma']
    assert high['shapeFrom'] == 'reference' and high['fromReference'] and high['referenceFile'] == files[0].fileName
    np.testing.assert_allclose(high['covariance'], low['covariance'], rtol=1e-9)
    assert abs(high['intensity'] - truth) < 0.01 * truth, high['intensity'] / truth


@pytest.mark.parametrize('other', ['step', 'wavelength'])
def test_a_file_without_strong_spots_takes_their_shape_only_from_files_of_its_own_wavelength_and_step(tmp_path, other):
    # a spot's widths in A3, row and column depend on the wavelength and are measured on the file's steps: a file of another
    # A3 step or wavelength is not a library for it. One of the same is (test_with_counting_noise_weak_spots_...)
    strong, ub, spots, hkls, _high = tilted(tmp_path, 24.0, 13.0)
    scan = dict(n=75, omega=20.0 + 0.4 * np.arange(75)) if other == 'step' else \
        {'entry1__ZEBRA__monochromator__wavelength': np.array([1.05 * float(strong.wavelength)])}
    weak = tilted(tmp_path, 24.0, 13.0, weights=[0.01] * 4, name='zebra2026n000002.hdf', **scan)[0]
    same = tilted(tmp_path, 24.0, 13.0, weights=[0.01] * 4, name='zebra2026n000003.hdf')[0]
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [strong, weak, same], ub, hkls, method=method)
        assert [r['shapeFrom'] for r in results if r['fileIndex'] == 0] == ['own'] * 4
        assert {r['shapeFrom'] for r in results if r['fileIndex'] == 1} == {'radii'}, other
        assert [r['shapeFrom'] for r in results if r['fileIndex'] == 2] == ['neighbours'] * 4
        # the file has no strong spot of its own: its shapes come from another file, and the results say so
        assert all(r['shapeOtherFile'] and 'shapeOtherFile' in Integration.flags(r) for r in results if r['fileIndex'] == 2)
        assert not any(r['shapeOtherFile'] for r in results if r['fileIndex'] != 2)


def test_a_weak_spot_takes_the_shape_of_the_strong_ones_round_it_on_the_panel(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=[0.0] + STRONG[1:])
    weakQ, a3, L = spots[0]
    df._counts = expected + synthetic(df, [(weakQ, 0.1, covariance(weakQ))], flat=0.0)
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], ub, hkls, method=method)
        assert [one(results, hkl)['shapeFrom'] for hkl in hkls] == ['neighbours', 'own', 'own', 'own']
        _centre, true = trueShape(df, synthetic(df, [(weakQ, 1.0, covariance(weakQ))]), a3, *PLACES[0])
        np.testing.assert_allclose(np.sqrt(np.diag(one(results, hkls[0])['covariance'])), np.sqrt(np.diag(true)), rtol=0.25)


def test_a_weak_spot_takes_an_offset_only_from_strong_spots_found_within_their_own_size_of_their_prediction(tmp_path):
    """In a coarse-step scan a strong spot the search found 11 rows and 8 columns from where a reflection
    was asked for, a spot that is not that reflection, lent that shift to the weak reflections round it, which were then
    integrated beside their own spots. A strong spot lends its shift only when it was found within its own size of its
    prediction (the ellipsoid u <= peakSigmas of its own covariance); where no spot does, the weak one is integrated where
    it is predicted and its result says that no offset was taken (noOffset). A shift that all the strong spots share, as a
    UB a little off gives, is still lent."""
    weak = 0.05
    for method in ('shape', 'gaussian'):
        folder = tmp_path / method
        folder.mkdir()
        df, ub, spots, hkls, expected = quiet(tilted, folder, 24.0, 13.0, weights=[weak, 0.0, STRONG[2], 0.0])
        truth = weak * spots[0][2] / float(df.Ki)
        row, column = PLACES[2]
        asked = np.linalg.solve(ub, placed(df, row - 11, column - 9)[0])     # the strong spot is not this reflection
        w, f = quiet(Integration.integrate, [df], ub, [hkls[0], asked], method=method)
        shift = np.asarray(f['spotCentre']) - [f['a3'], f['row'], f['column']]
        assert f['shapeFrom'] == 'own' and abs(shift[1] - 11.0) < 0.5 and abs(shift[2] - 9.0) < 0.5, (method, shift)
        assert w['shapeFrom'] == 'neighbours' and w['peakNotFound'], method
        assert w['noOffset'] and 'noOffset' in Integration.flags(w), method
        assert np.allclose(w['spotCentre'], [w['a3'], w['row'], w['column']], atol=1e-6), (method, w['spotCentre'])
        # as when the strong spot is asked for at its own reflection, whose shift is nothing ('gaussian' holds the shape of
        # a spot elsewhere on the panel, and gives about 0.9 of the truth either way; rtol: the background of the detector
        # leaves out the windows of the reflections asked for, which differ)
        same = quiet(Integration.integrate, [df], ub, [hkls[0], hkls[2]], method=method)[0]
        assert np.isclose(w['intensity'], same['intensity'], rtol=2e-3) and np.isclose(w['sigma'], same['sigma'], rtol=2e-3), \
            (method, w['intensity'], same['intensity'])
        assert abs(w['intensity'] / truth - 1.0) < 0.15, (method, w['intensity'] / truth)
        # strong spots at their own reflections, all a little off their predictions in A3, as by a UB turned about A3
        df, ub, spots, hkls, expected = quiet(tilted, folder, 24.0, 13.0, weights=[weak] + STRONG[1:], name='zebra2026n000002.hdf')
        turned = UB.rotationA3(0.08) @ ub
        results = quiet(Integration.integrate, [df], turned, hkls, method=method)
        w, others = results[0], results[1:]
        shifts = np.array([np.asarray(r['spotCentre']) - [r['a3'], r['row'], r['column']] for r in others])
        assert [r['shapeFrom'] for r in others] == ['own'] * 3 and np.abs(shifts[:, 0]).min() > 0.04, (method, shifts)
        assert w['shapeFrom'] == 'neighbours' and not w['noOffset'] and 'noOffset' not in Integration.flags(w), method
        taken = np.asarray(w['spotCentre']) - [w['a3'], w['row'], w['column']]
        assert shifts[:, 0].min() - 1e-6 <= taken[0] <= shifts[:, 0].max() + 1e-6, (method, taken, shifts)
        assert abs(w['intensity'] / truth - 1.0) < 0.15, (method, w['intensity'] / truth)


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


#: a spot narrow in A3 (a rocking curve about 0.37 degrees wide, in a window of +-2.16), as tall as TILTED
NARROW = (0.006, 0.008, 0.033, 0.6)


def test_a_window_wider_than_the_scan_gives_no_intensity_unless_a_fit_has_flat_steps_beside_the_peak(tmp_path):
    scale, rng = 1000.0, np.random.default_rng(3)

    def counted(omega, name, after=0.07):
        # counts with their noise, so that a fit has a chi2 that means something
        df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1], shape=NARROW,
                                               name=name, n=len(omega), omega=omega, after=after)
        df._counts = rng.poisson(expected / scale).astype(float)
        return df, ub, hkls, spots[0][1], STRONG[0] * spots[0][2] / float(df.Ki) / scale

    whole, ub, hkls, a3Spot, expected = counted(OMEGA, 'zebra2026n000001.hdf')
    fitted = quiet(Integration.integrate, [whole], ub, hkls, method='profile')[0]
    # it gives adaptive a width (chi2 within CHI2_LIMIT; badFit, p below BAD_FIT_P, is a flag only and does not decide that)
    assert fitted['chi2'] <= Integration.CHI2_LIMIT and fitted['width'] < 0.2 * fitted['a3HalfWidth']
    for method in ('box', 'profile', 'intArea', 'adaptive'):
        # the whole scan: background on both sides, and the number as before
        r = quiet(Integration.integrate, [whole], ub, hkls, method=method)[0]
        assert np.isfinite(r['intensity']) and not r.get('noBackground') and r.get('backgroundFrom') is None, method
        assert abs(r['intensity'] / expected - 1.0) < 0.01, (method, r['intensity'] / expected)
    # a short scan of the steps inside the window, with flat steps beside the peak; and one of the peak alone
    a3 = np.asarray(whole.A3, float)
    for number, kind in enumerate(('beside', 'alone')):
        part = np.abs(a3 - fitted['centre']) <= (0.8 * fitted['a3HalfWidth'] if kind == 'beside' else
                                                  Integration.SIDE_WIDTHS * fitted['width'] + 0.2)
        # the spot where it is in the whole scan
        short, _ub, own, _a3, there = counted(OMEGA[part], 'zebra2026n%06d.hdf' % (number + 2),
                                              after=a3Spot - a3[part][part.sum() // 2])
        assert np.allclose(own, hkls, atol=1e-6) and abs(there / expected - 1.0) < 1e-6        # the same reflection
        steps = np.asarray(short.A3, float)
        for method in ('box', 'profile', 'intArea', 'adaptive'):
            # adaptive with the whole scan next to it, which gives it the width of the rocking curve
            files = [whole, short] if method == 'adaptive' else [short]
            r = [r for r in quiet(Integration.integrate, files, ub, hkls, method=method) if r['fileIndex'] == len(files) - 1][0]
            assert bool(r.get('noBackground')) == (not np.isfinite(r['intensity'])), (method, r['intensity'])
            if kind == 'beside' and method != 'box':
                # profile and intArea: the line of the fit on the flat steps; adaptive: its own narrower window has ends
                assert not r.get('noBackground') and abs(r['intensity'] / expected - 1.0) < 0.01, (method, r['intensity'] / expected)
                assert r.get('backgroundFrom') == ('fit' if method in ('profile', 'intArea') else None), method
                assert 'noBackground' not in Integration.flags(r)
                if method in ('profile', 'intArea'):
                    assert min(r['backgroundSteps']) >= Integration.SIDE_STEPS, r['backgroundSteps']
                else:
                    assert r.get('backgroundSteps') is None and r['window'] < r['a3HalfWidth']
            else:
                # no background, so no number (not one with a background of 0)
                assert r['noBackground'] is True and 'noBackground' in Integration.flags(r), (method, r['intensity'])
                assert np.isnan(r['intensity']) and np.isnan(r['sigma']) and np.isnan(r['F2']), method
                assert Integration._measured([r], False) == [] and r.get('backgroundFrom') is None
                if method in ('profile', 'intArea'):
                    assert min(r['backgroundSteps']) < Integration.SIDE_STEPS, r['backgroundSteps']
            # the window is drawn as far as the scan goes
            for x, _y, _kind in Integration.regionImages(short, r)['outlines']['a3Height']:
                assert steps.min() - 0.1 - 1e-5 <= min(x) and max(x) <= steps.max() + 0.1 + 1e-5, (method, min(x), max(x))


def test_the_rocking_curve_says_which_rule_gave_the_background_when_the_window_is_wider_than_the_scan(window):
    from matplotlib.figure import Figure
    tab = window.integrateTab
    a3 = 20.0 + 0.1 * np.arange(10)
    y = 5.0 + 50.0 * np.exp(-0.5 * ((a3 - 20.45) / 0.15) ** 2)
    curve = {'a3': a3, 'y': y, 'sigma': np.sqrt(y), 'used': np.full(10, 100), 'predicted': 20.45, 'half': 1.0,
             'blocked': []}
    box = {'method': 'box', 'curve': curve, 'intensity': float('nan'), 'sigma': float('nan'), 'background': float('nan'),
           'noBackground': True, 'a3HalfWidth': 1.0, 'file': 'short', 'badFit': None}
    says = tab._drawAnatomy(Figure().add_subplot(), box, None, 'C0')
    assert 'no background: the window is wider than the scan, so no intensity' in says
    fit = dict(box, method='intArea', intensity=1.0, sigma=0.1, background=5.0, noBackground=False,
               backgroundFrom='fit', backgroundSteps=(4, 5), centre=20.45, width=0.15)
    says = tab._drawAnatomy(Figure().add_subplot(), fit, None, 'C0')
    assert 'background: the line of the fit, on 4 steps left and 5 right beyond 2 widths' in says
    assert not any(line.startswith('no background') for line in says.splitlines())
    refused = dict(box, method='profile', backgroundSteps=(1, 2))
    says = tab._drawAnatomy(Figure().add_subplot(), refused, None, 'C0')
    assert 'the fit has 1 steps left and\n2 right beyond 2 widths (3 needed on each side), so no intensity' in says


def faint(folder, name, rng, places=PLACES[:2], weights=(1.0, 1.0), shape=NARROW):
    """A scan with counts and their noise in which no reflection can be located (above a transition, say), or with
    weights=STRONG one in which they can; the same reflections in every scan made so."""
    df, ub, spots, hkls, expected = tilted(folder, 24.0, 13.0, weights=list(weights), places=places, shape=shape, name=name)
    df._counts = rng.poisson(expected / 1000.0).astype(float)
    return df, ub, spots, hkls


def test_adaptive_with_no_reflection_located_takes_the_full_box_and_says_in_which_files_with_and_without_a_reference(tmp_path):
    rng = np.random.default_rng(5)
    (one, ub, spots, hkls), (two, _ub, _spots, _hkls) = [faint(tmp_path, 'zebra2026n%06d.hdf' % n, rng) for n in (1, 2)]
    files = [one, two]
    fits = quiet(Integration.integrate, files, ub, hkls, method='profile')
    # nothing located: no fit within CHI2_LIMIT at more than ten sigma (badFit is a flag only since BAD_FIT_P)
    assert not any(r['chi2'] is not None and r['chi2'] <= Integration.CHI2_LIMIT and r['intensity'] > 10.0 * r['sigma']
                   for r in fits)
    box = quiet(Integration.integrate, files, ub, hkls, method='box')
    plain = quiet(Integration.integrate, files, ub, hkls, method='adaptive')
    # a window from elsewhere, 0.3 degrees off the prediction: not used, as there is no width here
    reference = dict((tuple(h), (a3 + 0.3, 0.1)) for h, (_Q, a3, _L) in zip(hkls, spots))
    given = quiet(Integration.integrate, files, ub, hkls, method='adaptive', reference=reference)
    assert len(box) == len(plain) == len(given) == 4
    for b, p, g in zip(box, plain, given):
        for r in (p, g):
            # the full box: the window of the radii, the box's number, and its line drawn from the box's centre
            assert r['noneLocated'] is True and r['window'] == r['a3HalfWidth'] and r['centre'] is None and r['width'] is None
            assert np.array_equal([r['intensity'], r['sigma']], [b['intensity'], b['sigma']], equal_nan=True)
            assert r['lineOrigin'] == b['lineOrigin'] and not r.get('fromReference')
        assert g['referenceNotUsed'] is True and not p.get('referenceNotUsed')
    said = Integration.fullBoxMessage(plain)
    assert 'zebra2026n000001.hdf' in said and 'zebra2026n000002.hdf' in said and 'no reflection located' in said
    assert 'full box' in said and 'reference' not in said
    assert 'not the window of the reference' in Integration.fullBoxMessage(given)
    # one scan in which they are located: the faint one takes their width, no full box and nothing to say
    strong, _ub, _spots, _hkls = faint(tmp_path, 'zebra2026n000003.hdf', rng, weights=STRONG[:2])
    both = quiet(Integration.integrate, [strong, one], ub, hkls, method='adaptive')
    assert not any(r['noneLocated'] for r in both) and Integration.fullBoxMessage(both) == ''
    assert all(r['width'] is not None for r in both if r['fileIndex'] == 1)
    for r in box + both:
        assert not r.get('noneLocated') and not r.get('referenceNotUsed')


def test_the_integrate_tab_says_in_which_files_adaptive_took_the_full_box_and_why(window, tmp_path):
    from matplotlib.figure import Figure
    df, ub, spots, hkls = faint(tmp_path, 'zebra2026n000001.hdf', np.random.default_rng(5), places=PLACES[:1], weights=(1.0,))
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.integrateTab
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('%.7f %.7f %.7f' % tuple(hkls[0]))
    tab.methodButtons['adaptive'].setChecked(True)
    said = []
    tab.statusMessage.connect(said.append)
    quiet(tab.integrate)
    assert window.complaints == [] and len(tab.results) == 1 and tab.results[0]['noneLocated'] is True
    words = Integration.fullBoxMessage(tab.results)
    assert 'zebra2026n000001.hdf' in words and 'full box              : ' + words in tab.report.toPlainText()
    assert said[-1] == '1 of 1 reflections integrated; ' + words
    says = tab._drawAnatomy(Figure().add_subplot(), tab.results[0], None, 'C0')
    assert 'full box: no reflection located in the files integrated together' in says
    assert 'reference' not in says
    says = tab._drawAnatomy(Figure().add_subplot(), dict(tab.results[0], referenceNotUsed=True), None, 'C0')
    assert 'the window of the reference is not used' in says
    # the same with box: nothing said
    tab.methodButtons['box'].setChecked(True)
    quiet(tab.integrate)
    assert 'full box' not in tab.report.toPlainText() and said[-1] == '1 of 1 reflections integrated'


def widened(c, step, peak=3.0):
    """The region of 'shape' and '3D Gaussian': the spot's own ellipsoid u <= peak, widened along A3 only until
    it reaches max(2.5 steps, 4.5 widths of the spot in A3) to each side; at every A3 centred where the tilt of the spot puts
    it and as wide on the panel as the spot is there. Its covariance, written out here from that rule."""
    c = np.asarray(c, dtype=float)
    reach = max(2.5 * step, 4.5 * np.sqrt(c[0, 0]))
    if not peak * np.sqrt(c[0, 0]) < reach:
        return c
    tilt, along = c[1:, 0] / c[0, 0], (reach / peak) ** 2
    region = np.empty((3, 3))
    region[0, 0], region[1:, 0], region[0, 1:] = along, tilt * along, tilt * along
    region[1:, 1:] = c[1:, 1:] + np.outer(tilt, tilt) * (along - c[0, 0])
    return region


def stepOf(df):
    """The step of a scan is the median of its A3 differences; omega is stored as float32."""
    return float(np.median(np.abs(np.diff(np.asarray(df.A3, float)))))


def test_the_region_of_the_shape_is_drawn_as_its_tilted_ellipse_three_widths_out_and_wider_along_A3(tmp_path):
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1])
    r = quiet(Integration.integrate, [df], ub, hkls, method='shape')[0]
    views = Integration.regionImages(df, r)
    assert views['exact'] is True
    c = np.asarray(r['covariance'])
    region = widened(c, stepOf(df))
    assert r['a3Widened'] and region[0, 0] > c[0, 0]
    peak = [(x, y) for x, y, kind in views['outlines']['a3Height'] if kind == 'peak'][0]
    x, y = np.asarray(peak[0]), np.asarray(peak[1])
    assert abs(0.5 * np.ptp(x) - 4.5 * np.sqrt(c[0, 0])) < 0.02 * np.ptp(x)
    assert abs(0.5 * np.ptp(y) - Integration.SHAPE_PEAK * np.sqrt(region[1, 1]) * SIZE[1]) < 0.02 * np.ptp(y)
    top = int(np.argmax(y))
    assert np.sign(x[top] - x.mean()) == np.sign(c[0, 1])          # tilted as the spot is
    shell = [(x, y) for x, y, kind in views['outlines']['a3Height'] if kind == 'background'][0]
    assert abs(np.ptp(shell[0]) / np.ptp(x) - Integration.SHAPE_SHELL / Integration.SHAPE_PEAK) < 0.02


COARSE = 20.0 + 0.7 * np.arange(40)        # A3 steps of 0.7 degrees: the spots of NARROW are about 0.37 degrees rms in A3 there


def test_a_spot_narrower_than_the_A3_step_has_a_region_of_two_and_a_half_steps_and_comes_out_whole(tmp_path):
    """On DMC, shape and 3D Gaussian took too narrow an A3 range. A spot narrower than the step has
    its tails on the steps beyond 3 widths: the region reaches 2.5 steps to each side, and what the sum of shape is divided
    by stays the share of the spot's own shape, so that a Gaussian spot comes out whole and no more."""
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1], shape=NARROW,
                                           n=len(COARSE), omega=COARSE)
    k, step = float(df.Ki), stepOf(df)
    (Q, a3, L), S = spots[0], STRONG[0]
    for method in ('shape', 'gaussian'):
        r = quiet(Integration.integrate, [df], ub, hkls, method=method)[0]
        assert r['shapeFrom'] == 'own' and Integration.SHAPE_PEAK * r['width'] < 2.0 * step, (method, r['width'])
        assert r['a3Widened'] and abs(r['curve']['half'] - 2.5 * step) < 1e-9, (method, r['curve']['half'])
        assert abs(r['intensity'] / (S * L / k) - 1.0) < 0.01, (method, r['intensity'] / (S * L / k))
        peak = [(x, y) for x, y, kind in Integration.regionImages(df, r)['outlines']['a3Height'] if kind == 'peak'][0]
        assert abs(0.5 * np.ptp(peak[0]) - 2.5 * step) < 0.02 * np.ptp(peak[0]), method
        # the ellipsoid of the spot alone, as before, on request
        alone = quiet(Integration.integrate, [df], ub, hkls, method=method, a3Steps=0, a3Sigmas=0)[0]
        assert not alone['a3Widened'] and alone['curve']['half'] < 2.0 * step, method


def test_the_region_reaches_four_and_a_half_widths_along_A3_and_takes_in_the_tails_of_a_spot(tmp_path):
    """Fine steps: the tails of real spots reach about 4.5 widths in A3 (the ZEBRA test files and two fine-step scans), and
    the region reaches that far; a Gaussian spot still comes out whole, and one with tails in A3 is less short than with the
    spot's ellipsoid alone. The defaults are shared with DMC."""
    import inspect
    defaults = inspect.signature(Integration.integrate).parameters
    assert (Integration.SHAPE_A3_STEPS, Integration.SHAPE_A3_SIGMAS) == (2.5, 4.5)
    assert (defaults['a3Steps'].default, defaults['a3Sigmas'].default) == (2.5, 4.5)
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0, weights=STRONG[:1], places=PLACES[:1], shape=NARROW)
    k, step = float(df.Ki), stepOf(df)
    (Q, a3, L), S = spots[0], STRONG[0]
    for method in ('shape', 'gaussian'):
        r = quiet(Integration.integrate, [df], ub, hkls, method=method)[0]
        alone = quiet(Integration.integrate, [df], ub, hkls, method=method, a3Steps=0, a3Sigmas=0)[0]
        assert r['a3Widened'] and not alone['a3Widened'], method
        assert abs(r['intensity'] / (S * L / k) - 1.0) < 0.005, (method, r['intensity'] / (S * L / k))
        if method == 'shape':
            width = np.sqrt(np.asarray(r['covariance'])[0, 0])
            assert 4.5 * width > 2.5 * step and abs(r['curve']['half'] - 4.5 * width) < 1e-9
            assert abs(alone['curve']['half'] - Integration.SHAPE_PEAK * width) < 1e-9
    # tails: 10 % of the spot 2.5 times wider across (untilted, so that both have their rows at the same A3): the wider region
    # holds more of them (on these spots 2.2 % short against 3.0 %)
    core, tails = NARROW[:3] + (0.0,), (NARROW[0], 2.5 * NARROW[1], NARROW[2], 0.0)
    df._counts = synthetic(df, [(Q, 0.9 * S, covariance(Q, core)), (Q, 0.1 * S, covariance(Q, tails))])
    short = [quiet(Integration.integrate, [df], ub, hkls, method='shape', **options)[0]['intensity'] / (S * L / k) - 1.0
             for options in ({'a3Steps': 0, 'a3Sigmas': 0}, {})]
    assert short[0] < short[1] - 0.005 and short[1] < 0.0, short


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
        # DMC's regions are centred on their peaks as well: the table says where each centre came from
        assert not hasattr(other, 'searchA3') and other.table.columnCount() == len(other.COLUMNS) + 1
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
    # 4 widths, and along A3 at least 4.5 (and 2.5 steps)
    width = np.sqrt(r['covariance'][0, 0])
    assert abs(r['curve']['half'] - max(4.0 * width, 4.5 * width, 2.5 * stepOf(df))) < 1e-9 and r['region']['shell'] == pytest.approx(1.5)
    from matplotlib.figure import Figure
    says = tab._drawAnatomy(Figure().add_subplot(), r, None, 'C0')
    assert 'widened along A3 to at least 2.5 steps and 4.5 widths of the spot' in says, says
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
    # chi moving: the crystal turns about a horizontal axis (a phi-scan at any chi is integrated, test/zebraBisecting.py)
    ds = DataSet.DataSet([made(tmp_path, **dict(BI, phi=40.0, chi=20.0 + 0.5 * np.arange(12)))])
    with pytest.raises(ValueError, match='bisecting.*chi moves'):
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


def test_the_rocking_curve_drawn_leaves_out_the_window_of_a_satellite_in_a_background_end_as_the_box_did(window, tmp_path):
    """The Integrate tab draws the rocking curve of a result with the propagation vector (and the
    centring) the result was integrated with, so that a satellite beside a background end is left out of what is drawn as it
    was of the box: what is drawn is what was used."""
    row, column = PLACES[0]
    alone, ub, _spots, hkls, _expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=[6000.0], places=[(row, column)])
    region = quiet(Integration.integrate, [alone], ub, hkls, method='box', search=False)[0]['region']
    halfA3, halfColumns = region['halves'][0], 0.5 * (region['columns'][1] - region['columns'][0])
    asked = placed(alone, row, column)[0]
    beside = placed(alone, row, column + int(round(1.3 * halfColumns)), 0.07 + 1.3 * halfA3)[0]
    near = np.linalg.solve(ub, beside)
    k = near - np.round(near)                   # the satellite round(near) + k is the spot beside the end
    assert np.round(near).any()
    df = made(tmp_path, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
              **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])})
    df._counts = synthetic(df, [(asked, 6000.0, covariance(asked)), (beside, 30000.0, covariance(beside))])
    load(window, df)
    window.sampleTab.fileUBButton.click()
    window.sampleTab.propagation.setText('%.9f %.9f %.9f' % tuple(k))
    tab = window.integrateTab
    tab.ubPositionsBox.setChecked(True)
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('%.9f %.9f %.9f' % tuple(np.linalg.solve(ub, asked)))
    tab.methodButtons['box'].setChecked(True)
    quiet(tab.integrate)
    assert window.complaints == [] and tab.table.rowCount() == 1
    tab.regionBox.setChecked(False)
    tab.table.selectRow(0)
    quiet(tab._replot)
    assert window.complaints == [] and len(tab.curves) == 1
    result, a3, profile, sigma, _window = tab.curves[0]
    used = np.asarray(result['curve']['used'])
    assert used.min() < used.max()                                  # the satellite's window was left out of one end
    np.testing.assert_allclose(a3, result['curve']['a3'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(profile, tab.scale * np.asarray(result['curve']['y']), rtol=1e-12)


#: a spot compact in all three directions: three of its rms in A3 are 0.36 of the A3 half of the window of the radii at
#: (24, 13) degrees (TILTED: 1.28, NARROW: 0.51; the forward model of the Ewald normal at the pixel)
COMPACT = (0.006, 0.008, 0.012, 0.6)


def test_the_rocking_curve_drawn_takes_the_window_the_box_drew_in_at_a_neighbour_and_not_the_blocked_side(window, tmp_path):
    """Where a neighbour within the window makes the box draw its window in and block the
    background end on its side, the rocking curve drawn takes the steps of that window, not those of the blocked side; with
    'narrow' unticked it takes the whole window, as the box does. A satellite at the same pixel, 1.2 window halves along A3.
    The spots are COMPACT: the box draws its window in no further than three rms of its own spot, which for a TILTED spot
    is more than the whole window, so that it would not be drawn in at all."""
    row, column = PLACES[0]
    alone, ub, _spots, hkls, _expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=[6000.0], places=[(row, column)],
                                               shape=COMPACT)
    halfA3 = quiet(Integration.integrate, [alone], ub, hkls, method='box', search=False)[0]['region']['halves'][0]
    asked = placed(alone, row, column)[0]
    beside = placed(alone, row, column, 0.07 + 1.2 * halfA3)[0]
    near = np.linalg.solve(ub, beside)
    k = near - np.round(near)
    assert np.round(near).any()
    df = made(tmp_path, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
              **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])})
    df._counts = synthetic(df, [(asked, 6000.0, covariance(asked, COMPACT)), (beside, 30000.0, covariance(beside, COMPACT))])
    load(window, df)
    window.sampleTab.fileUBButton.click()
    window.sampleTab.propagation.setText('%.9f %.9f %.9f' % tuple(k))
    tab = window.integrateTab
    tab.ubPositionsBox.setChecked(True)
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('%.9f %.9f %.9f' % tuple(np.linalg.solve(ub, asked)))
    tab.methodButtons['box'].setChecked(True)
    tab.regionBox.setChecked(False)
    lengths = []
    for narrow in (True, False):
        tab.narrowBox.setChecked(narrow)
        quiet(tab.integrate)
        assert window.complaints == [] and tab.table.rowCount() == 1
        tab.table.selectRow(0)
        quiet(tab._replot)
        assert window.complaints == [] and len(tab.curves) == 1
        result, a3, profile, sigma, drawn = tab.curves[0]
        assert result['narrowed'] is narrow and bool(result['curve']['blocked']) is narrow
        np.testing.assert_allclose(a3, result['curve']['a3'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(profile, tab.scale * np.asarray(result['curve']['y']), rtol=1e-12)
        assert abs(drawn['half'] - result['a3HalfWidth']) < 1e-12
        lengths.append(len(a3))
    assert lengths[0] < lengths[1]


@pytest.mark.parametrize('shape', [TILTED, COMPACT], ids=['TILTED', 'COMPACT'])
def test_the_rocking_curve_of_a_box_result_given_its_region_is_the_curve_the_box_summed(shape, tmp_path):
    """A reflection of the lattice at the same pixel 1.2 window halves along A3 makes the box draw its window in (no further
    than three rms of its own spot) and block the background end on that side. The rocking curve given the result's region
    takes its halves and blocked side: its steps, the pixels used on each, the counts, their sigma and the half are the
    box's own, for a spot wider than the window (TILTED, not drawn in) and a compact one (COMPACT, drawn in)."""
    row, column = PLACES[0]
    alone, ubFile, _spots, hkls, _expected = quiet(tilted, tmp_path, 24.0, 13.0, weights=[6000.0], places=[(row, column)],
                                                   shape=shape)
    halfA3 = quiet(Integration.integrate, [alone], ubFile, hkls, method='box', search=False)[0]['region']['halves'][0]
    asked, _a3, _L = placed(alone, row, column)
    beside, _a3, _L = placed(alone, row, column, 0.07 + 1.2 * halfA3)
    # a lattice of which the neighbour is (1, 0, 0) and no other point is near: b* and c* longer than the sphere is wide
    across = np.cross(beside, [0.0, 0.0, 1.0])
    ub = np.column_stack([beside, 30.0 * across / np.linalg.norm(across),
                          30.0 * np.cross(beside, across) / np.linalg.norm(np.cross(beside, across))])
    df = made(tmp_path, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
              **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0])})
    df._counts = synthetic(df, [(asked, 6000.0, covariance(asked, shape)), (beside, 30000.0, covariance(beside, shape))])
    hkl = list(np.linalg.solve(ub, asked))
    box = quiet(Integration.integrate, [df], ub, [hkl], method='box', search=False)[0]
    assert box['narrowed'] and box['region']['blocked'], (box['narrowed'], box['region']['blocked'])
    a3, profile, sigma, drawn = quiet(Integration.rockingCurve, df, ub, hkl, details=True, trim=True, region=box['region'])
    np.testing.assert_allclose(a3, box['curve']['a3'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(drawn['used'], box['curve']['used'])
    np.testing.assert_allclose(profile, box['curve']['y'], rtol=1e-12)
    np.testing.assert_allclose(sigma, box['curve']['sigma'], rtol=1e-12)
    assert abs(drawn['half'] - box['region']['halves'][0]) < 1e-12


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


def test_a_strong_spot_off_its_prediction_that_is_no_gaussian_keeps_its_own_centre_and_width_in_adaptive(tmp_path):
    """On DMC's tutorial pair adaptive gave the strongest spots 0.40 to 0.96 of box.
    The strong spots sit 0.5 to 1 degree of A3 from their prediction, and at their counts no Gaussian fits them (chi2 above
    CHI2_LIMIT), so they lent no width and took the others' width at the prediction: the window cut them. A spot whose
    own fit found it, significant, is integrated where it is and as wide as it is. Forward model, the search off as on DMC,
    round spots as narrow in A3 as DMC's (0.2 to 0.3 degrees in a box of +-2.8): four weak ones that lend a width, and one
    strong spot of a core and a base twice as wide, 0.8 degrees of A3 after its prediction; its number is both parts, S L / k.
    (ZEBRA's tilted spots are no Gaussians along A3 at any count, and the window of their width is the whole box.)"""
    df = zebraScan(tmp_path, 24.0, 13.0)
    spots = [placed(df, row, column) for row, column in PLACES]
    asked, _a3, _L = placed(df, 88, 96)
    there, a3, L = placed(df, 88, 96, after=0.07 + 0.8)
    round_, base = (0.008, 0.008, 0.008, 0.0), (0.016, 0.016, 0.016, 0.0)
    df._counts = synthetic(df, [(q, 200.0, covariance(q, round_)) for q, _a, _l in spots]
                           + [(there, 6000.0, covariance(there, round_)), (there, 4000.0, covariance(there, base))])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, q) for q, _a, _l in spots] + [np.linalg.solve(ub, asked)]
    off = dict(searchA3=0.0, searchPixels=0)
    expected = 10000.0 * L / float(df.Ki)
    profile = quiet(Integration.integrate, [df], ub, hkls, method='profile', **off)[-1]
    assert profile['chi2'] > Integration.CHI2_LIMIT and abs(profile['centre'] - a3) < 0.05, (profile['chi2'], profile['centre'])
    box = quiet(Integration.integrate, [df], ub, hkls, method='box', **off)[-1]
    adaptive = quiet(Integration.integrate, [df], ub, hkls, method='adaptive', **off)[-1]
    assert abs(box['intensity'] / expected - 1.0) < 0.02, box['intensity'] / expected
    assert abs(adaptive['intensity'] / expected - 1.0) < 0.02, (adaptive['intensity'] / expected, adaptive['window'])
    assert abs(adaptive['centre'] - a3) < 0.05 and adaptive['width'] == profile['width']


@pytest.mark.parametrize('method', ['box', 'intArea', 'adaptive', 'shape'])
def test_strong_spots_off_their_predictions_by_more_than_their_width_say_refine_the_UB(tmp_path, method):
    """On DMC's tutorial pair the strong spots sit 0.5 to 1 degree of A3 before their
    predictions, and narrowing against the twin of a satellite put the satellite's own peak into its background. A file
    whose strong spots sit, as their median, further from their predictions along A3 than their median width says so,
    with that offset, and asks for the UB to be refined; with a right UB it says nothing. No number changes for it.
    Forward model, the search off as on DMC: six strong round spots, integrated with the UB of the file and with that UB
    turned 0.8 degrees about the A3 axis."""
    places = PLACES + [(88, 96), (30, 120)]
    df = zebraScan(tmp_path, 24.0, 13.0)
    spots = [placed(df, row, column) for row, column in places]
    df._counts = synthetic(df, [(q, 6000.0, covariance(q, (0.008, 0.008, 0.008, 0.0))) for q, _a, _l in spots])
    ub = np.asarray(df.sample.UB, float)
    hkls = [np.linalg.solve(ub, q) for q, _a, _l in spots]
    turned = UB.rotationA3(0.8) @ ub
    moved = np.median([Integration.predictReflection(df, turned, h)['a3'] - Integration.predictReflection(df, ub, h)['a3']
                       for h in hkls])
    assert 0.6 < abs(moved) < 1.0, moved
    off = dict(method=method, searchA3=0.0, searchPixels=0)
    right = quiet(Integration.integrate, [df], ub, hkls, **off)
    wrong = quiet(Integration.integrate, [df], turned, hkls, **off)
    assert all(r['ubOffset'] is None for r in right) and Integration.ubOffsetMessage(right) == ''
    assert all(abs(r['ubOffset'] + moved) < 0.1 for r in wrong), [r['ubOffset'] for r in wrong]
    message = Integration.ubOffsetMessage(wrong)
    assert 'zebra2026n000001.hdf' in message and 'refine the UB' in message and '%.2f' % wrong[0]['ubOffset'] in message, message



def test_the_integration_exports_say_what_they_were_made_with(window, tmp_path):
    """On ZEBRA, the text table carried the status line only, and the .int title
    the full paths of the files and neither the counts per monitor N the numbers are multiplied by nor where the UB came
    from. The table now has the status first and then the provenance as '#' lines (numpy's reader skips them), with the N
    of the integration, not that of the box at the export; the .int title has the status, the method, N, the UB and the
    names of the files."""
    import json
    import os
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    window.sampleTab.monitorScale.setValue(1000.0)
    tab = window.integrateTab
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(hkl) for hkl in hkls))
    tab.methodButtons['box'].setChecked(True)
    quiet(tab.integrate)
    assert window.complaints == [] and tab.scale == 1000.0 and len(tab.rows) == len(hkls)
    window.sampleTab.monitorScale.setValue(5.0)          # changed after the integration: the numbers keep their N
    path = tmp_path / 'table.txt'
    quiet(tab.exportTo, str(path))
    lines = path.read_text(encoding='utf8').splitlines()
    column = lines.index('# h k l F2 sigma(F2) I sigma(I) A3 gamma nu trimmed flags')      # box can trim
    assert lines[0] == '# ' + flatPanel.integrationStatus(flatPanel.NOTE) and flatPanel.UNVERIFIED in lines[0]
    assert all(line.startswith('# ') for line in lines[:column])
    info = json.loads('\n'.join(line[2:] for line in lines[1:column]))
    assert info['intensityPerMonitor'] == 1000.0 and info['method'] == 'box', info
    assert info['files'] == [os.path.basename(df.fileName)] and info['wavelength'] == float(df.wavelength)
    assert info['UB'] == np.asarray(df.sample.UB, dtype=float).tolist()
    assert info['panelCalibration'] == dict(flatPanel.CALIBRATION) and info['radial'] == tab.radial.value()
    table = np.loadtxt(str(path), usecols=range(10), ndmin=2)
    f2 = [r['F2'] for r in tab.rows if np.isfinite(r['F2'])]
    assert len(table) >= 1 and all(min(abs(v - w) for w in f2) <= 1e-5 * abs(v) for v in table[:, 3]), table
    path = tmp_path / 'table.int'
    quiet(tab.exportTo, str(path))
    title = path.read_text(encoding='utf8').splitlines()[0]
    assert title.startswith('TITLE   %s; DMCpy box integration, counts per monitor of 1000, UB %s; files %s'
                            % (flatPanel.integrationStatus(flatPanel.NOTE), window.sampleTab.ubSource,
                               os.path.basename(df.fileName))), title
    assert os.path.basename(str(tmp_path)) not in title and window.complaints == []       # the name, not the path


def test_a_series_is_not_exported_into_one_int_file(window, tmp_path):
    """On ZEBRA, a series exported as .int wrote the intensities of every value
    into one FullProf file. It is refused, with a message that says what to do."""
    rows = [{'hkl': [1.0, 1.0, 0.0], 'method': 'shape', 'file': 'a', 'intensity': 3.5, 'sigma': 0.25, 'F2': 1.75,
             'sigmaF2': 0.125, 'a3': 12.5, 'gamma': 30.0, 'nu': -1.5, 'q': [1.0, 0.5, 0.0], 'x': 2.0}]
    tab = window.integrateTab
    tab.rows, tab.results, tab.isSeries = rows, rows, True
    path = tmp_path / 'series.int'
    quiet(tab.exportTo, str(path))
    assert not path.exists()
    assert len(window.complaints) == 1 and 'one value at a time' in window.complaints[0], window.complaints



def test_integrate_says_how_far_it_has_come_and_stops_when_told_keeping_the_rows_done(tmp_path):
    """On ZEBRA, integrate calls progress(n, N) before every reflection of
    every file and asks stop() there, so that the GUI can run it in a worker with a progress bar and Stop. Stopped after
    two of four, it gives the rows of those two, as a whole run gives them ('box': a row depends on no other result);
    'shape' finishes the rows it has begun (its second pass is fast). A series passes both on. stop() is asked as well
    while the background of the detector is built (the windows of every reflection), so that Stop holds there too: it is
    asked before every reflection and never again once it has said stop."""
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0)
    assert len(hkls) == 4
    heard = []
    whole = quiet(Integration.integrate, [df], ub, hkls, method='box', progress=lambda done, total: heard.append((done, total)))
    assert heard == [(1, 4), (2, 4), (3, 4), (4, 4)] and len(whole) == 4, heard
    heard, asked = [], []

    def stop():
        asked.append(len(heard))
        return len(heard) >= 2
    part = quiet(Integration.integrate, [df], ub, hkls, method='box', stop=stop,
                 progress=lambda done, total: heard.append((done, total)))
    assert heard == [(1, 4), (2, 4)] and sorted(set(asked)) == [0, 1, 2] and asked == sorted(asked) \
        and asked.count(2) == 1, (heard, asked[:4], asked[-4:])
    assert [r['hkl'] for r in part] == [r['hkl'] for r in whole[:2]]
    assert all(p['intensity'] == w['intensity'] and p['sigma'] == w['sigma'] for p, w in zip(part, whole[:2]))
    heard = []
    shape = quiet(Integration.integrate, [df], ub, hkls, method='shape', stop=lambda: len(heard) >= 3,
                  progress=lambda done, total: heard.append(done))
    assert len(shape) == 3 and all(np.isfinite(r['intensity']) for r in shape), [r['intensity'] for r in shape]
    assert quiet(Integration.series, [df], ub, hkls, parameter='file', method='box', stop=lambda: True) == []


def test_integrate_runs_in_a_worker_the_window_draws_and_stop_keeps_the_rows_done(window, tmp_path, monkeypatch):
    """On ZEBRA, Integrate held the window while it ran. It runs in a
    worker now, under a progress dialog with Stop, and on Stop the rows done are kept and shown. Here the box of every
    reflection is slowed to 0.1 s and 'box' is used (its rows depend on no other result); the four spots of the scan are
    asked for as every third of twenty, the others out of reach: a timer of the window fires during the run and presses
    Stop, and the rows kept are those of a whole run. (The background of the detector and the search for the peaks of
    the scan are made first; the timer presses Stop 0.15 s after the first box begins, so that rows are done.)"""
    import time
    df, ub, spots, hkls, expected = tilted(tmp_path, 24.0, 13.0)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab, gui = window.integrateTab, window.gui
    far = [np.asarray(hkls[0], float) + [5.0 + i, -7.0, 3.0] for i in range(16)]
    asked = [hkl for i, h in enumerate(hkls) for hkl in (far[2 * i], far[2 * i + 1], h)] + far[8:]
    assert len(asked) == 20
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(hkl) for hkl in asked))
    tab.methodButtons['box'].setChecked(True)
    quiet(tab.integrate)
    assert window.complaints == [] and not tab.summary[0].startswith('STOPPED')
    whole = dict((tuple(np.round(r['hkl'], 4)), r) for r in tab.results)
    assert len(whole) == 4, len(whole)
    original, fired, calls = Integration._box, [], []

    def slow(*args, **kwargs):
        calls.append(time.perf_counter())
        time.sleep(0.1)
        return original(*args, **kwargs)
    monkeypatch.setattr(Integration, '_box', slow)

    def press():
        fired.append(time.perf_counter())
        tab.stopIntegration()
    def watch():
        if calls and not fired and time.perf_counter() - calls[0] > 0.15:
            press()
    timer = gui.QtCore.QTimer()
    timer.timeout.connect(watch)
    timer.start(10)
    started = time.perf_counter()
    quiet(tab.integrate)
    ended = time.perf_counter()
    timer.stop()
    assert fired and fired[0] < ended, 'the window did not draw during the integration (%.1f s)' % (ended - started)
    assert window.complaints == [] and tab.summary[0].startswith('STOPPED'), tab.summary[:3]
    assert 0 < len(tab.results) < 4 and ended - started < 0.9 * 0.1 * len(asked), (len(tab.results), ended - started)
    assert any(line.startswith('not integrated        : ') for line in tab.summary), tab.summary
    for row in tab.results:
        assert row['intensity'] == whole[tuple(np.round(row['hkl'], 4))]['intensity'], row['hkl']


# ---------------------------------------------------------------------------------------------------------------------------
# Integrated at the peak: the UB is not always perfect, so the integration is centred on the peak, with an option in the
# settings to enforce the UB positions instead.
# Strong spots, weak ones and places with nothing, on the panel; the UB given is off by M (q given = M q true): turned about
# A3, or |Q| 1 % short with a small turn and tilt, as DMC's tutorial pair shows.

OFF_UB_PLACES = [(64, 128), (30, 60), (100, 200), (40, 190), (95, 75),      # strong
                 (64, 175), (25, 120), (100, 120),                          # weak
                 (50, 95), (80, 150), (20, 215)]                            # nothing there
OFF_UB_WEIGHTS = [1.0] * 5 + [0.0015] * 3 + [0.0] * 3
OFF_UB_LEVEL = 0.05                         # counts a pixel-step of background, as ZEBRA's
OFF_UB = {'perfect': np.eye(3), 'turn': UB.rotationA3(0.5), 'scale': 0.99 * UB.rotationA3(0.2) @ about('nu', 0.3)}
OFF_UB_METHODS = ['box', 'ellipsoid', 'profile', 'intArea', 'adaptive', 'shape', 'gaussian']


def offUB(folder, weights=OFF_UB_WEIGHTS, places=OFF_UB_PLACES, shape=TILTED):
    """The scan, its true UB, the hkls of the places, the expected counts of the spots of unit level, and the true
    intensity S L / k of each."""
    df, ub, spots, hkls, _expected = tilted(folder, 24.0, 13.0, weights=[1.0] * len(places), places=places)
    k = float(df.Ki)
    unit = synthetic(df, [(Q, S, covariance(Q, shape)) for (Q, _a3, _L), S in zip(spots, weights) if S > 0], flat=0.0)
    return df, ub, hkls, unit, [S * L / k for (_Q, _a3, L), S in zip(spots, weights)]


def test_with_the_UB_off_weak_and_absent_reflections_come_out_as_with_the_true_UB_in_every_method(tmp_path):
    """Weak (I/sigma about 2 to 4) and absent reflections, integrated where the UB refitted to the strong spots found puts
    them: in every method, with the UB turned or |Q| 1 % short, the rms pull of the weak and absent ones is within 1.2
    times that with the true UB, the mean pull within 1.2 times it and 0.25 (the error of a mean of 24 pulls is 0.2), and
    the weak ones are neither high nor low (0.85 to 1.15 of the truth). Forward model, Poisson counts."""
    df, ub, hkls, unit, truth = offUB(tmp_path)
    rng = np.random.default_rng(23)
    draws = [rng.poisson(unit + OFF_UB_LEVEL).astype(float) for _seed in range(4)]
    weak = [i for i, S in enumerate(OFF_UB_WEIGHTS) if 0 < S < 0.1]
    faint = [i for i, S in enumerate(OFF_UB_WEIGHTS) if S < 0.1]
    seen = {}
    for case, M in OFF_UB.items():
        for method in OFF_UB_METHODS:
            pulls, ratios = [], []
            for counts in draws:
                df._counts = counts
                results = quiet(Integration.integrate, [df], M @ ub, hkls, method=method)
                for i in faint:
                    r = one(results, hkls[i])
                    pulls.append((r['intensity'] - truth[i]) / r['sigma'])
                    if i in weak:
                        ratios.append(r['intensity'] / truth[i])
            seen[case, method] = (float(np.mean(pulls)), float(np.sqrt(np.mean(np.square(pulls)))), float(np.mean(ratios)))
    for case in ('turn', 'scale'):
        for method in OFF_UB_METHODS:
            bias, rms, ratio = seen[case, method]
            bias0, rms0, _ratio0 = seen['perfect', method]
            assert rms <= 1.2 * rms0, (case, method, seen[case, method], seen['perfect', method])
            assert abs(bias) <= 1.2 * abs(bias0) + 0.25, (case, method, seen[case, method], seen['perfect', method])
            assert 0.85 <= ratio <= 1.15, (case, method, seen[case, method])


@pytest.mark.parametrize('case', ['turn', 'scale'])
def test_strong_spots_off_their_predictions_come_out_in_every_method_as_with_the_true_UB(tmp_path, case):
    """Strong spots, no noise: with the UB off, every method gives within 1 % what it gives with the true UB."""
    df, ub, hkls, unit, _truth = offUB(tmp_path, weights=[1.0] * 5, places=OFF_UB_PLACES[:5])
    df._counts = unit + OFF_UB_LEVEL
    for method in OFF_UB_METHODS:
        true = quiet(Integration.integrate, [df], ub, hkls, method=method)
        off = quiet(Integration.integrate, [df], OFF_UB[case] @ ub, hkls, method=method)
        for a, b in zip(true, off):
            assert abs(b['intensity'] / a['intensity'] - 1.0) < 0.01, (case, method, a['hkl'], b['intensity'], a['intensity'])


def test_use_UB_positions_integrates_every_reflection_where_the_UB_puts_it_as_without_the_search(tmp_path):
    """ubPositions=True ('use UB positions' in Settings, off by default) puts every region where the UB predicts it: on ZEBRA
    exactly what search=False gave, and the results say nothing of where a centre came from."""
    df, ub, hkls, unit, _truth = offUB(tmp_path)
    df._counts = np.random.default_rng(5).poisson(unit + OFF_UB_LEVEL).astype(float)
    given = OFF_UB['turn'] @ ub
    for method in OFF_UB_METHODS:
        held = quiet(Integration.integrate, [df], given, hkls, method=method, ubPositions=True)
        unsearched = quiet(Integration.integrate, [df], given, hkls, method=method, search=False)
        for a, b in zip(held, unsearched):
            assert a['intensity'] == b['intensity'] and a['sigma'] == b['sigma'], (method, a['hkl'])
            assert 'centreFrom' not in a, (method, a['hkl'])


def test_every_result_says_where_its_centre_came_from_and_the_UB_warning_stays(tmp_path):
    """centreFrom: 'found' (a peak at the reflection), else 'refitted UB' (four strong spots found or more), 'file offset'
    (three: their median offset), 'prediction' (fewer); the warning to refine the UB is still given (A3 turned by a degree,
    more than the spots are wide in A3)."""
    given = UB.rotationA3(1.0)
    for strong, said in ((5, 'refitted UB'), (3, 'file offset'), (2, 'prediction')):
        folder = tmp_path / str(strong)
        folder.mkdir()
        weights = [1.0] * strong + [0.0] * (5 - strong) + [0.0] * 6
        df, ub, hkls, unit, _truth = offUB(folder, weights=weights)
        df._counts = unit + OFF_UB_LEVEL
        results = quiet(Integration.integrate, [df], given @ ub, hkls, method='box')
        froms = [one(results, hkl)['centreFrom'] for hkl in hkls]
        assert froms[:strong] == ['found'] * strong and set(froms[strong:]) == {said}, (strong, froms)
        if strong >= 3:
            assert all(r['ubOffset'] is not None for r in results), [r['ubOffset'] for r in results]
            assert 'refine the UB' in Integration.ubOffsetMessage(results)


@pytest.mark.parametrize('method', OFF_UB_METHODS)
def test_a_reflection_with_nothing_at_it_is_not_given_the_strong_spot_its_search_reaches(tmp_path, method):
    """The search round a reflection where nothing is reached a strong spot 12 columns away and integrated that spot as this
    reflection (DMC's forward model: an absent reflection came out at 768 sigma). A peak is taken only when it is nearer
    its own reflection than any other: the strong one is asked as well, so this one gets less than 1 % of it, what its
    region at the prediction holds (with the true UB here; the tail of the strong spot 4 columns beyond its edge) within
    its error. Round spots (ROUND), so that the two regions hardly reach each other."""
    places = [(64, 128), (64, 140)] + OFF_UB_PLACES[1:5]
    df, ub, hkls, unit, truth = offUB(tmp_path, weights=[1.0, 0.0, 1.0, 1.0, 1.0, 1.0], places=places, shape=ROUND)
    df._counts = np.random.default_rng(9).poisson(unit + OFF_UB_LEVEL).astype(float)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    strong, nothing = one(results, hkls[0]), one(results, hkls[1])
    assert abs(strong['intensity'] / truth[0] - 1.0) < 0.05, (strong['intensity'], truth[0])
    assert nothing['intensity'] < 0.01 * truth[0], (nothing['intensity'], truth[0])
    held = one(quiet(Integration.integrate, [df], ub, hkls, method=method, ubPositions=True), hkls[1])
    assert abs(nothing['intensity'] - held['intensity']) <= nothing['sigma'], (nothing['intensity'], held['intensity'],
                                                                               nothing['sigma'])
    assert nothing['centreFrom'] != 'found', nothing['centreFrom']


def test_a_strong_spot_in_the_region_of_an_empty_neighbour_is_left_to_its_own_reflection(tmp_path):
    """DMC's tutorial scan (12105): a satellite took the spot of its neighbour 0.17 in l away, 32 columns from its own: the
    spot lay in its region of the radii, and a peak there was taken as its own (that is for two spots so close that they
    have one maximum, about as near the one as the other). A peak nearer another reflection than half as near again as
    its own is not taken: here an empty reflection 6 columns from a strong spot, inside its region, is not given that spot
    and comes out as where the UB puts it (ubPositions), within its error."""
    places = [(64, 128), (64, 134)] + OFF_UB_PLACES[1:5]
    df, ub, hkls, unit, truth = offUB(tmp_path, weights=[1.0, 0.0, 1.0, 1.0, 1.0, 1.0], places=places, shape=ROUND)
    df._counts = np.random.default_rng(13).poisson(unit + OFF_UB_LEVEL).astype(float)
    results = quiet(Integration.integrate, [df], ub, hkls, method='box')
    strong, nothing = one(results, hkls[0]), one(results, hkls[1])
    assert strong['centreFrom'] == 'found' and nothing['centreFrom'] != 'found', (strong['centreFrom'], nothing['centreFrom'])
    held = one(quiet(Integration.integrate, [df], ub, hkls, method='box', ubPositions=True), hkls[1])
    assert abs(nothing['intensity'] - held['intensity']) <= nothing['sigma'], (nothing['intensity'], held['intensity'],
                                                                               nothing['sigma'], truth[0])


def test_a_peak_whose_centre_lies_beyond_the_search_window_is_not_taken(tmp_path):
    """DMC's tutorial scan (12105): at low |Q| the region of the radii is degrees wide in A3, and the centre of a weak peak
    looked for within LOCATE_A3 (0.5 degrees) of where the refitted UB put it drifted 1.5 degrees away, where the box then
    held less than nothing. That centre must lie within the window: a weak spot (I/sigma about 8, too weak to refit the
    UB) 1 degree from where its reflection is predicted is not taken, and is integrated where the UB refitted to the
    strong spots puts it; 0.3 degrees from it, it is taken."""
    df, ub, hkls, unit, _truth = offUB(tmp_path, weights=[1.0] * 5 + [0.0015], places=OFF_UB_PLACES[:6])
    df._counts = unit + OFF_UB_LEVEL
    for turn, taken in ((1.0, False), (0.3, True)):
        asked = hkls[:5] + [np.linalg.solve(ub, UB.rotationA3(turn) @ ub @ hkls[5])]
        r = one(quiet(Integration.integrate, [df], ub, asked, method='box'), asked[5])
        assert Integration.SEARCH_SIGNIFICANCE < r['searchSignificance'] < Integration.LOCATE_STRONG, r['searchSignificance']
        assert (r['centreFrom'] == 'found') is taken, (turn, r['centreFrom'], r['shift'])


def test_a_weak_peak_is_looked_for_as_far_beyond_the_window_as_the_strong_spots_lie_from_the_refitted_UB(tmp_path):
    """ZEBRA: the strong spots lay up to a width either side of where the UB refitted to them put them,
    the weak ones as far from where it put those, and the window round that held none of them. How far the strong spots
    lie from the refit says how far it may be off: a weak spot 0.9 degrees from its prediction, among strong spots
    0.9 degrees either way from theirs, is found, at its own peak; among strong spots where predicted, it is not (above)."""
    df, ub, hkls, unit, _truth = offUB(tmp_path, weights=[1.0] * 5 + [0.0015], places=OFF_UB_PLACES[:6])
    df._counts = unit + OFF_UB_LEVEL
    turns = [0.9, -0.9, 0.9, -0.9, 0.0, 0.9]
    asked = [np.linalg.solve(ub, UB.rotationA3(t) @ ub @ h) for t, h in zip(turns, hkls[:6])]
    results = quiet(Integration.integrate, [df], ub, asked, method='box')
    assert sum(one(results, h)['centreFrom'] == 'found' for h in asked[:5]) == 5
    r = one(results, asked[5])
    assert Integration.SEARCH_SIGNIFICANCE < r['searchSignificance'] < Integration.LOCATE_STRONG, r['searchSignificance']
    assert r['centreFrom'] == 'found', (r['centreFrom'], r['shift'])
    held = one(quiet(Integration.integrate, [df], ub, hkls[:6], method='box', ubPositions=True), hkls[5])
    assert abs(r['intensity'] - held['intensity']) < held['sigma'], (r['intensity'], held['intensity'], held['sigma'])


def test_use_UB_positions_is_a_tick_of_the_settings_off_by_default_saved_and_passed_to_the_integration(window, tmp_path):
    """The Settings pop-up has 'use UB positions', an option to enforce the UB, off by default: off, every row says where
    its centre came from; on, none does and the numbers are those of ubPositions=True;
    the settings file keeps it."""
    places = [(64, 128), (64, 140)] + OFF_UB_PLACES[1:5]
    df, ub, hkls, unit, _truth = offUB(tmp_path, weights=[1.0, 0.0, 1.0, 1.0, 1.0, 1.0], places=places, shape=ROUND)
    df._counts = unit + OFF_UB_LEVEL
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.integrateTab
    window.sampleTab.monitorScale.setValue(1.0)
    assert not tab.ubPositionsBox.isChecked()
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in hkls))
    tab.methodButtons['box'].setChecked(True)
    quiet(tab.integrate)
    assert window.complaints == [] and len(tab.results) == len(hkls)
    assert all('centreFrom' in r for r in tab.results), [r.get('centreFrom') for r in tab.results]
    tab.ubPositionsBox.setChecked(True)
    assert tab.settings()['ubPositions'] is True
    quiet(tab.integrate)
    held = quiet(Integration.integrate, [df], np.asarray(df.sample.UB, float), hkls, method='box', ubPositions=True)
    assert all('centreFrom' not in r for r in tab.results)
    for hkl in hkls:
        assert one(tab.results, hkl)['intensity'] == pytest.approx(one(held, hkl)['intensity'], rel=1e-9), hkl
    tab.setSettings({'ubPositions': False})
    assert not tab.ubPositionsBox.isChecked()


def test_trimmed_is_a_column_of_the_result_table_and_of_the_text_export_for_shape_and_gaussian(window, tmp_path):
    """The share of a reflection's spot given to a neighbour whose region overlaps
    (shape and gaussian, and the box, which gives pixel-steps away) is shown in the table and written in the
    text export; profile, which cannot trim, has none (the columns depend on the method)."""
    places = [(40, 128), (48, 128)] + PLACES[1:]
    df, ub, spots, hkls, _expected = tilted(tmp_path, 24.0, 13.0, weights=[6000.0] * 5, places=places)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.integrateTab
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('\n'.join('%.7f %.7f %.7f' % tuple(h) for h in hkls))
    for method in ('shape', 'box', 'profile'):
        tab.methodButtons[method].setChecked(True)
        quiet(tab.integrate)
        assert window.complaints == [] and len(tab.rows) == len(hkls)
        column = tab.columns.index('trimmed')
        shown = {}
        for r in range(tab.table.rowCount()):
            row = tab.rows[tab.table.item(r, 0).data(window.gui.QtCore.Qt.UserRole)]
            shown[tuple(np.round(row['hkl'], 4))] = (tab.table.item(r, column).text(), row.get('trimmed'))
        path = tmp_path / ('%s.txt' % method)
        quiet(tab.exportTo, str(path))
        lines = path.read_text(encoding='utf8').splitlines()
        heads = [line for line in lines if line.startswith('# h k l ')]
        if method == 'shape':
            assert any(value > 0.0 for _text, value in shown.values())
        if method == 'profile':
            # profile cannot trim: no value, and no column in the export
            assert all(text == '' for text, _value in shown.values()), shown
            assert heads == ['# h k l F2 sigma(F2) I sigma(I) A3 gamma nu flags'], heads
            continue
        assert all(text == '%.3f' % value for text, value in shown.values()), shown
        assert heads == ['# h k l F2 sigma(F2) I sigma(I) A3 gamma nu trimmed flags'], heads
        written = np.loadtxt(str(path), usecols=(0, 1, 2, 10), ndmin=2)
        for h, k, l, value in written:
            assert value == pytest.approx(shown[(round(h, 4), round(k, 4), round(l, 4))][1], abs=1e-5)


# --- shares above one, and the shell of a region in another's region

def benchmarkCell(folder, a3Steps, pixels, monitorScale):
    """The ZEBRA cells of the simulation benchmark with spots `a3Steps` A3 steps and `pixels` pixels rms: 30 reflections on
    5 rows and 6 columns of the lit part 18 pixels inside its edges, over 80 % of the scan in A3, weights 6000, 600, 60 and 0
    in turn, a flat 2 per monitor, the monitor 2.8e-6 of the made files' times `monitorScale`, the UB 3 times the identity.
    The scan, the UB, the hkls, the truths S L / k and the counts without noise."""
    standard = float(np.asarray(zebraScan(folder, 24.0, 13.0).monitor, float)[0])
    monitor = np.full(len(OMEGA), standard) * 2.8e-6 * monitorScale
    df = made(folder, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
              **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0]),
                 'entry1__control__Monitor': np.float32(monitor)})
    k, step = float(df.Ki), stepOf(df)
    mask = np.asarray(df.mask, bool)
    lit = ~mask.reshape((-1,) + mask.shape[-2:]).any(axis=0)
    rowsLit, columnsLit = np.flatnonzero(lit[:, lit.shape[1] // 2]), np.flatnonzero(lit[lit.shape[0] // 2])
    rows = np.linspace(rowsLit.min() + 18, rowsLit.max() - 18, 5)
    columns = np.linspace(columnsLit.min() + 18, columnsLit.max() - 18, 6)
    span = 0.5 * (len(OMEGA) - 1) * float(np.median(np.abs(np.diff(np.asarray(OMEGA, float)))))
    afters = np.linspace(-0.8 * span, 0.8 * span, 30)
    kinds = ['strong', 'medium', 'weak', 'absent'] * 6 + ['strong', 'medium', 'weak'] * 2
    weights = {'strong': 6000.0, 'medium': 600.0, 'weak': 60.0, 'absent': 0.0}
    asked = []
    for (row, column), after, kind in zip([(r, c) for r in rows for c in columns], afters, kinds):
        q, _a3, L = placed(df, row, column, float(after))
        shape = (k * pixels * SIZE[0] / DISTANCE, np.hypot(q[0], q[1]) * np.deg2rad(a3Steps * step),
                 k * pixels * SIZE[1] / DISTANCE, 0.0)
        asked.append((q, covariance(q, shape), weights[kind], L))
    model = synthetic(df, [(q, S, c) for q, c, S, _L in asked if S > 0], flat=0.0) + \
        np.full(df.countShape, 2.0) * np.asarray(monitor, float).reshape(-1, 1, 1)
    ub = 3.0 * np.eye(3)
    return df, ub, [list(np.linalg.solve(ub, q)) for q, _c, _S, _L in asked], \
        np.array([S * L / k for _q, _c, S, L in asked]), model


def test_spots_half_an_A3_step_wide_come_out_within_five_sigma_or_flagged_and_no_share_is_above_one(tmp_path):
    # spots of half an A3 step and one pixel rms at many places in A3 between the frames: a shape of a strong one that is a
    # sheet (its diagonal fine, its determinant near 0) made the share shape divides by 1e5, and a strong reflection came
    # out at 0.033 of 4119 with an error as small and no flag (this draw of the benchmark, reflection 24). Every result is
    # within five sigma of the truth, flagged badFit, or refused; and no share is above 1.05 without badFit
    df, ub, hkls, truth, model = benchmarkCell(tmp_path, 0.5, 1.0, 0.3)
    df._counts = np.random.default_rng(2).poisson(model).astype(float)
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], ub, hkls, method=method)
        for i, (hkl, S) in enumerate(zip(hkls, truth)):
            r = one(results, hkl)
            if r.get('badFit') or not np.isfinite(r['intensity']):
                continue
            assert abs(r['intensity'] - S) < 5.0 * r['sigma'], (method, i, r['intensity'], r['sigma'], S)
            assert r.get('completeness') is None or r['completeness'] <= 1.05, (method, i, r['completeness'])


def test_a_shape_whose_gaussian_the_pixel_steps_cannot_hold_is_flagged_badFit(tmp_path):
    # a covariance with the diagonal of a spot, thin (1e-3) across the plane of the grid through the centre in which the A3
    # step and the row change together: its Gaussian sits on the pixel-steps of that plane, and on them it sums to far more
    # than one. A sum divided by that, or a fit with that shape held, comes out near 0 with an error as small. Given as the
    # shape of a weak spot (referenceShapes), centred on a pixel-step, no search
    df = lowMonitor(tmp_path)
    Q, _a3, L = placed(df, 64, 128)
    df._counts = synthetic(df, [(Q, 300.0, compact(df, Q))])
    ub = np.asarray(df.sample.UB, float)
    hkl = np.linalg.solve(ub, Q)
    truth = 300.0 * L / float(df.Ki)
    seen = Integration.predictReflection(df, ub, hkl)
    a3 = np.asarray(Integration._geometry(df)['a3'], float)
    at = np.array([a3[int(np.argmin(np.abs(a3 - seen['a3'])))], round(seen['row']), round(seen['column'])])
    shift = at - np.array([seen['a3'], seen['row'], seen['column']])
    step = float(np.median(np.diff(a3)))
    normal = np.array([1.0, -step, 0.0]) / np.hypot(1.0, step)
    across = np.eye(3) - np.outer(normal, normal)
    sheet = across @ np.diag([(1.5 * step) ** 2, 4.0, 4.0]) @ across + 1e-6 * np.outer(normal, normal)
    assert np.all(np.sqrt(np.diag(sheet)) > [abs(step), 1.5, 1.5])
    for method in ('shape', 'gaussian'):
        r = quiet(Integration.integrate, [df], ub, [hkl], method=method, search=False,
                  referenceShapes={tuple(float(v) for v in hkl): (shift, sheet)})[0]
        assert r['shapeFrom'] == 'reference', (method, r['shapeFrom'])
        assert r['badFit'] or abs(r['intensity'] - truth) < 5.0 * r['sigma'], (method, r['intensity'], r['sigma'], truth)
        assert r['badFit'] or r.get('completeness') is None or r['completeness'] <= 1.05, (method, r['completeness'])
        assert 'badFit' in Integration.flags(r) or not r['badFit']


def test_an_absent_reflection_beside_a_strong_one_takes_none_of_it_into_its_background(tmp_path):
    # an absent reflection asked 6.3 spot rms from a strong one, radially: the shell of its region reaches into the region
    # of the strong spot, whose pixel-steps there are that spot, not background (in the benchmark it came out at -6.6
    # sigma in shape and -8.2 in gaussian). Four pairs, four draws; spots of 1.5 A3 steps and 2 pixels rms, the monitor
    # 1.4e-6 of the made files', half the benchmark's (I/sigma of the strong ones about 35; the absent ones then about -4.7
    # and -5.8 sigma). The strong spot's tail beyond its own region stays in the shell (computed: about a tenth of the
    # bias, -0.5 sigma here): the bound on the mean z is 1.2, about three of its errors above that
    df = zebraScan(tmp_path, 24.0, 13.0)
    monitor = np.asarray(df.monitor, float) * 1.4e-6
    df = made(tmp_path, 'zebra2026n000002.hdf', n=len(OMEGA), omega=OMEGA,
              **{D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([13.0]),
                 'entry1__control__Monitor': np.float32(monitor)})
    k, step = float(df.Ki), stepOf(df)
    blobs, asked, truth = [], [], []
    for row, column, after in ((40, 75, -8.0), (40, 180, -3.0), (88, 75, 3.0), (88, 180, 8.0)):
        q, _a3, L = placed(df, row, column, after)
        c = covariance(q, (k * 2.0 * SIZE[0] / DISTANCE, np.hypot(q[0], q[1]) * np.deg2rad(1.5 * step),
                           k * 2.0 * SIZE[1] / DISTANCE, 0.0))
        radial = np.array([q[0], q[1], 0.0]) / np.hypot(q[0], q[1])
        blobs.append((q, 6000.0, c))
        asked += [q, q - 6.3 * np.sqrt(radial @ c @ radial) * radial]
        truth += [6000.0 * L / k, 0.0]
    model = synthetic(df, blobs)
    ub = 3.0 * np.eye(3)
    hkls = [np.linalg.solve(ub, q) for q in asked]
    rng = np.random.default_rng(23)
    z = dict((method, []) for method in ('shape', 'gaussian'))
    for _draw in range(4):
        df._counts = rng.poisson(model).astype(float)
        for method in z:
            results = quiet(Integration.integrate, [df], ub, hkls, method=method)
            for i, hkl in enumerate(hkls):
                r = one(results, hkl)
                if truth[i] > 0:
                    assert r['shapeFrom'] == 'own' and abs(r['intensity'] - truth[i]) < max(5.0 * r['sigma'], 0.03 * truth[i]), \
                        (method, i, r['intensity'] / truth[i], r['sigma'] / truth[i])
                else:
                    z[method].append(r['intensity'] / r['sigma'])
    for method, values in z.items():
        values = np.array(values)
        assert len(values) == 16 and np.all(np.isfinite(values)), (method, values)
        assert abs(values.mean()) < 1.2 and np.sqrt(np.mean(values ** 2)) < 1.7, (method, values.round(1))


# --- the UB turned a degree about A3, spots narrow in A3: every spot several of its widths from its prediction

#: medium and weak reflections of `turnedScan`
TURNED_FAINT = list(range(5, 11))


def turnedScan(folder, seed):
    """A scan at the counts of a weak real one (lowMonitor) with narrow spots (`compact`: 1 A3 step and 1.5 pixels rms) at
    OFF_UB_PLACES, over 12 degrees of A3: five strong (6000), three medium (600) and three weak (60), on the flat
    background, Poisson counts; the true UB, the hkls and the truth S L / k of each."""
    df = lowMonitor(folder)
    weights = [6000.0] * 5 + [600.0] * 3 + [60.0] * 3
    afters = 0.07 + np.linspace(-6.0, 6.0, len(OFF_UB_PLACES))
    spots = [placed(df, row, column, after) for (row, column), after in zip(OFF_UB_PLACES, afters)]
    expected = synthetic(df, [(Q, S, compact(df, Q, pixels=1.5, a3Steps=1.0)) for (Q, _a3, _L), S in zip(spots, weights)])
    df._counts = np.random.default_rng(seed).poisson(expected).astype(float)
    ub = np.asarray(df.sample.UB, float)
    k = float(df.Ki)
    return df, ub, [np.linalg.solve(ub, Q) for Q, _a3, _L in spots], [S * L / k for (_Q, _a3, L), S in zip(spots, weights)]


def test_with_the_UB_turned_a_degree_shape_and_gaussian_integrate_medium_and_weak_spots_where_they_are(tmp_path):
    """The UB integrated with is the true one turned 1 degree about the A3 axis: every spot sits 5 of its widths along A3
    from its prediction. The search finds the strong and the medium ones; the weak ones it does not find were integrated
    at their prediction, since the strong spots' shift, beyond their own size, was not lent (about -0.1 of the truth at
    pulls of -6 to -20, with notes only). Every medium and weak result of shape and gaussian is within 5 sigma of the truth
    S L / k, or dropped by skip flagged, and most are kept. Forward model, Poisson counts (at their right place these
    spots give pulls within 3)."""
    df, ub, hkls, truth = turnedScan(tmp_path, 1)
    turned = UB.rotationA3(1.0) @ ub
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], turned, hkls, method=method)
        assert not any(r.get('heldOffset') for r in results), method
        kept = 0
        for i in TURNED_FAINT:
            r = one(results, hkls[i])
            pull = (r['intensity'] - truth[i]) / r['sigma']
            dropped = not Integration._measured([r], True)
            assert abs(pull) < 5.0 or dropped, (method, i, r['intensity'] / truth[i], pull, Integration.flags(r))
            kept += not dropped
        assert kept >= 4, (method, kept)


def test_with_the_UB_turned_a_degree_and_held_positions_shape_and_gaussian_flag_what_they_cannot_place(tmp_path):
    """As above with the positions held where the UB puts them (ubPositions): the medium and weak reflections took the
    shape of the strong spots and no shift (noOffset, a note) and came out at -0.15 of the truth, pulls to -40. Where the
    strong spots sit off their predictions (ubOffset), a result without a place of its own says so (heldOffset), and skip
    flagged drops it; every other medium and weak result is within 5 sigma of the truth. The strong spots, with their own
    shapes, are not flagged."""
    df, ub, hkls, truth = turnedScan(tmp_path, 2)
    turned = UB.rotationA3(1.0) @ ub
    for method in ('shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], turned, hkls, method=method, ubPositions=True)
        assert all(r['ubOffset'] is not None for r in results), (method, [r['ubOffset'] for r in results])
        assert not any(one(results, hkls[i]).get('heldOffset') for i in range(5)), method
        for i in TURNED_FAINT:
            r = one(results, hkls[i])
            pull = (r['intensity'] - truth[i]) / r['sigma']
            flagged = bool(r.get('heldOffset'))
            assert abs(pull) < 5.0 or flagged, (method, i, r['intensity'] / truth[i], pull, Integration.flags(r))
            if flagged:
                assert 'heldOffset' in Integration.flags(r) and Integration._measured([r], True) == [], (method, i)


def test_with_the_true_UB_and_held_positions_no_result_is_flagged_heldOffset(tmp_path):
    """The control: the true UB, positions held. No file offset, heldOffset is never set, and the medium and weak results
    of shape and gaussian are kept and within 5 sigma of the truth."""
    df, ub, hkls, truth = turnedScan(tmp_path, 3)
    for method in ('box', 'shape', 'gaussian'):
        results = quiet(Integration.integrate, [df], ub, hkls, method=method, ubPositions=True)
        assert all(r['ubOffset'] is None for r in results), (method, [r['ubOffset'] for r in results])
        assert not any(r.get('heldOffset') or 'heldOffset' in Integration.flags(r) for r in results), method
        if method == 'box':
            continue
        for i in TURNED_FAINT:
            r = one(results, hkls[i])
            pull = (r['intensity'] - truth[i]) / r['sigma']
            assert abs(pull) < 5.0 and Integration._measured([r], True), (method, i, pull, Integration.flags(r))


# --- close pairs in the window methods: each spot found at its own place, and the window not drawn in below the spot

#: the flags that drop a row or warn: a number far off has one of them
DROPPING = ('edgeA3', 'edgeDetector', 'masked', 'neighbour', 'incomplete', 'badFit', 'trimmed')
#: lone strong spots (row, column, A3 after the middle of the scan), far from the pair and from each other: they give the
#: file the shape of its spots and the search its strong spots
LONE = [(40, 60, -9.0), (90, 200, -5.0), (40, 200, 6.0), (90, 60, 10.0)]
WINDOW_METHODS = ['box', 'profile', 'intArea', 'adaptive']


def pairOf(folder, second, weights):
    """Counts without noise (the monitor of `lowMonitor`) of a spot of `compact` at row 64, column 128 in the middle of the
    scan, a second spot at the Q that second(df, Q, covariance) gives with its L, of the two `weights`, and strong spots
    at LONE. Returns the scan, the UB, the hkl of the two and of the lone ones, and S L / k of the two."""
    df = lowMonitor(folder)
    k = float(df.Ki)
    Q, _a3, L = placed(df, 64, 128, 0.0)
    c = compact(df, Q)
    Q2, L2 = second(df, Q, c)
    lone = [placed(df, row, column, after)[0] for row, column, after in LONE]
    df._counts = synthetic(df, [(Q, weights[0], c), (Q2, weights[1], compact(df, Q2))]
                           + [(q, 6000.0, compact(df, q)) for q in lone])
    ub = np.asarray(df.sample.UB, float)
    return df, ub, [np.linalg.solve(ub, q) for q in [Q, Q2] + lone], [weights[0] * L / k, weights[1] * L2 / k]


def alongA3(apart):
    """The second spot `apart` spot rms from the first along A3 (across Q in the plane): the same pixel and L."""
    def second(df, Q, c):
        axis = np.cross([0.0, 0.0, 1.0], Q)
        axis = axis / np.linalg.norm(axis)
        return Q + apart * np.sqrt(axis @ c @ axis) * axis, placed(df, 64, 128, 0.0)[2]
    return second


def rowsBelow(rows):
    """The second spot `rows` rows below the first, at the same A3."""
    def second(df, Q, c):
        Q2, _a3, L2 = placed(df, 64 + rows, 128, 0.0)
        return Q2, L2
    return second


def test_two_equal_spots_three_widths_apart_along_A3_are_each_found_at_their_own_spot(tmp_path):
    """Two equal spots 3 spot rms apart along A3 make one maximum between them, and the search took it for both: the
    centroid weighed everything within two widths of the region of the radii, which holds both spots. Each search now
    counts only the pixel-steps nearer its own prediction than any other's. Forward model: the UB is exact, so each spot
    is at its prediction, and the centre found is within half a spot rms of it along A3 (the midpoint is 1.5 rms off)."""
    df, ub, hkls, _truth = pairOf(tmp_path, alongA3(3.0), (6000.0, 6000.0))
    rms = 1.5 * abs(OMEGA[1] - OMEGA[0])            # the spot rms along A3 of `compact`, degrees
    results = quiet(Integration.integrate, [df], ub, hkls, method='box')
    for hkl in hkls[:2]:
        r = one(results, hkl)
        assert r['centreFrom'] == 'found' and abs(r['shift'][0]) < 0.5 * rms, (r['centreFrom'], r['shift'], rms)


@pytest.mark.parametrize('method', WINDOW_METHODS)
def test_two_equal_spots_three_widths_apart_along_A3_are_each_right_or_flagged_in_the_box_family(tmp_path, method):
    """The same pair: with both centres between the spots and the window drawn in to 0.45 of the distance, each spot lay
    in the background end of its own reflection, and box and adaptive gave about 0 with no flag. Each is now S L / k
    (3 sigma or 5 %) or carries a flag that drops or warns. Forward model: S L / k of each spot."""
    df, ub, hkls, truth = pairOf(tmp_path, alongA3(3.0), (6000.0, 6000.0))
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    for hkl, true in zip(hkls[:2], truth):
        r = one(results, hkl)
        right = abs(r['intensity'] - true) < max(3.0 * r['sigma'], 0.05 * true)
        assert right or set(Integration.flags(r)) & set(DROPPING), (
            method, r['intensity'] / true, r['sigma'] / true, Integration.flags(r))


@pytest.mark.parametrize('method', WINDOW_METHODS)
@pytest.mark.parametrize('ratio', [10.0, 50.0])
def test_a_strong_spot_with_a_weaker_one_four_rows_below_is_right_or_flagged_and_the_weaker_one_right_or_a_neighbour(
        tmp_path, ratio, method):
    """A strong spot (2 rows rms) with one of 1/10 or 1/50 of its weight 4 rows below: the window was drawn in to 2 rows
    (1 rms), the strong one came out at 0.67 and the weak one held its tail (1.9 and 7.4 times), neither flagged, since
    'neighbour' looked only at the reflections within twice the window drawn in. The window is now no narrower than the
    spot (peakSigmas of its own widths), and 'neighbour' looks at those within twice the window before it was drawn in.
    Forward model: S L / k of each; the strong one within 5 % or flagged, the weak one within 3 sigma or 'neighbour'."""
    df, ub, hkls, truth = pairOf(tmp_path, rowsBelow(4), (6000.0, 6000.0 / ratio))
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    main, partner = one(results, hkls[0]), one(results, hkls[1])
    assert abs(main['intensity'] / truth[0] - 1.0) < 0.05 or set(Integration.flags(main)) & set(DROPPING), (
        method, main['intensity'] / truth[0], Integration.flags(main))
    assert abs(partner['intensity'] - truth[1]) < 3.0 * partner['sigma'] or 'neighbour' in Integration.flags(partner), (
        method, partner['intensity'] / truth[1], partner['sigma'] / truth[1], Integration.flags(partner))


# --- broad spots: the windows of the box family widen to the spot (WIDEN_SIGMAS of the strong spots' own shape); wideSpot,
# the share of a spot in the region, where they cannot and in the ellipsoid, whose radii are fixed in Q

#: (row, column, A3 after the middle of the scan): spots of 5 steps and 7 pixels rms are 6 rms apart in A3 and 9.7 on the
#: panel, and their widened windows with the background ends (4 rms and half that again) are within the scan
WIDE_LAYOUT = [(64, 60, -6.0), (64, 128, 0.0), (64, 196, 6.0)]
FLAGGED = {'edgeA3', 'edgeDetector', 'masked', 'neighbour', 'incomplete', 'badFit', 'trimmed', 'heldOffset', 'wideSpot'}


def broadSpots(df, a3Steps, pixels, weight):
    """Spots of `compact` with these widths (rms in A3 steps and in pixels) at WIDE_LAYOUT, counts without noise; a lattice
    3 1/AA apart to integrate with, so that no other reflection is near; S L / k of each."""
    spots = [placed(df, row, column, after) for row, column, after in WIDE_LAYOUT]
    df._counts = synthetic(df, [(Q, weight, compact(df, Q, pixels, a3Steps)) for Q, _a3, _L in spots])
    ub = 3.0 * np.eye(3)
    return ub, [np.linalg.solve(ub, Q) for Q, _a3, _L in spots], [weight * L / float(df.Ki) for _Q, _a3, L in spots]


@pytest.mark.parametrize('method', WINDOW_METHODS)
@pytest.mark.parametrize('a3Steps, pixels', [(3.0, 4.0), (5.0, 7.0), (1.0, 4.0)])
def test_a_strong_spot_wider_than_the_radii_comes_out_whole_in_the_widened_window_of_the_box_family(
        tmp_path, method, a3Steps, pixels):
    """Three strong spots wider than the radii (1 / 4: broad on the panel only), far from each other and from the ends of
    the scan and the panel, on the counts of a weak scan (I/sigma about 30; with errors of 3e-5 a fit is rejected for
    any difference from a Gaussian): every window is widened, no result is flagged, and each is within 2 % of the
    truth."""
    df = lowMonitor(tmp_path)
    ub, hkls, truths = broadSpots(df, a3Steps, pixels, 3500.0)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    for hkl, truth in zip(hkls, truths):
        r = one(results, hkl)
        flagged = FLAGGED & set(Integration.flags(r))
        assert r.get('widened') and not flagged, (method, a3Steps, pixels, r.get('widened'), flagged, r.get('windowShare'))
        assert abs(r['intensity'] / truth - 1.0) <= 0.02, (method, a3Steps, pixels, r['intensity'] / truth,
                                                          r['region']['halves'], r.get('windowShare'))


@pytest.mark.parametrize('a3Steps, pixels', [(3.0, 4.0), (5.0, 7.0), (1.0, 4.0)])
def test_a_strong_spot_wider_than_the_region_of_the_ellipsoid_comes_out_whole_or_is_flagged_wideSpot(
        tmp_path, a3Steps, pixels):
    df = zebraScan(tmp_path, 24.0, 13.0)
    ub, hkls, truths = broadSpots(df, a3Steps, pixels, 6000.0)
    results = quiet(Integration.integrate, [df], ub, hkls, method='ellipsoid')
    checked = 0
    for hkl, truth in zip(hkls, truths):
        r = one(results, hkl)
        if not np.isfinite(r['intensity']):
            continue
        checked += 1
        assert not r.get('widened'), r.get('widened')
        assert abs(r['intensity'] / truth - 1.0) <= 0.02 or 'wideSpot' in Integration.flags(r), (
            a3Steps, pixels, r['intensity'] / truth, r.get('windowShare'))
    assert checked >= 2


@pytest.mark.parametrize('method', WINDOW_METHODS)
def test_a_spot_well_inside_the_radii_is_not_widened_and_comes_out_as_with_the_radii(tmp_path, monkeypatch, method):
    """The baseline: compact spots (1.5 steps, 1.5 pixels rms), four of whose rms are inside the radii on every axis
    (the premise, from the spot drawn through the geometry). No window is widened, the numbers are those of the windows
    of the radii (WIDEN_SIGMAS 0), and no flag is new."""
    df = zebraScan(tmp_path, 24.0, 13.0)
    ub, hkls, truths = broadSpots(df, 1.5, 1.5, 6000.0)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    monkeypatch.setattr(Integration, 'WIDEN_SIGMAS', 0.0)
    radii = quiet(Integration.integrate, [df], ub, hkls, method=method)
    geo, rng = Integration._geometry(df), np.random.default_rng(0)
    for hkl in hkls:
        q = ub @ hkl
        places = [Integration._place(p, geo) for p in rng.multivariate_normal(q, compact(df, q, 1.5, 1.5), 2000)]
        spread = np.std([(p['a3'], p['gamma'], geo['offset'] + geo['radius'] * np.tan(p['nu'])) for p in places],
                        axis=0)
        halves = np.asarray(one(radii, hkl)['region']['halves'], dtype=float)
        assert np.all(4.0 * spread < halves), ('premise: four rms of the spot inside the radii', method,
                                               4.0 * spread / halves)
    for hkl, truth in zip(hkls, truths):
        r, s = one(results, hkl), one(radii, hkl)
        assert r['widened'] is False and s['widened'] is False, method
        assert r['region']['halves'] == s['region']['halves'], (method, r['region']['halves'], s['region']['halves'])
        assert r['intensity'] == s['intensity'] and r['sigma'] == s['sigma'], (method, r['intensity'], s['intensity'])
        assert Integration.flags(r) == Integration.flags(s), (method, Integration.flags(r), Integration.flags(s))
        assert abs(r['intensity'] / truth - 1.0) <= 0.02, (method, r['intensity'] / truth)


@pytest.mark.parametrize('method', BOX_FAMILY)
def test_a_spot_well_inside_the_region_of_its_method_is_not_flagged_wideSpot_and_says_its_share(tmp_path, method):
    df = zebraScan(tmp_path, 24.0, 13.0)
    ub, hkls, _truths = broadSpots(df, 1.5, 2.0, 6000.0)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    assert len(results) == len(hkls)
    for r in results:
        assert r.get('windowShare') is not None and r['windowShare'] >= Integration.WIDE_SPOT_SHARE, (
            method, r.get('windowShare'))
        assert 'wideSpot' not in Integration.flags(r), method


def longTailed(df, weight, tail=0.25):
    """One spot in the middle of the panel and the scan: a core of 2 A3 steps and 3 pixels rms and a tail three times as
    wide holding `tail` of it (not a Gaussian: its moments are not its shape); counts without noise. ub, hkl, S L / k."""
    Q, _a3, L = placed(df, 64, 128, 0.0)
    df._counts = synthetic(df, [(Q, (1.0 - tail) * weight, compact(df, Q, 3.0, 2.0)),
                                (Q, tail * weight, compact(df, Q, 9.0, 6.0))])
    ub = 3.0 * np.eye(3)
    return ub, np.linalg.solve(ub, Q), weight * L / float(df.Ki)


@pytest.mark.parametrize('method', WINDOW_METHODS)
def test_a_long_tailed_spot_in_the_widened_window_is_never_above_its_truth(tmp_path, method):
    """Nothing is over-applied: the widened window of a spot with long tails holds no more than the spot (within 2 %), as
    no share of a Gaussian divides it."""
    df = zebraScan(tmp_path, 24.0, 13.0)
    ub, hkl, truth = longTailed(df, 6000.0)
    r = quiet(Integration.integrate, [df], ub, [hkl], method=method)[0]
    print('long-tailed spot', method, 'I/truth %.4f' % (r['intensity'] / truth), 'widened', r.get('widened'),
          'windowShare', r.get('windowShare'))
    assert np.isfinite(r['intensity']) and r['intensity'] / truth <= 1.02, (
        method, r['intensity'] / truth, r.get('widened'), r['region']['halves'], r.get('windowShare'))


@pytest.mark.parametrize('method', WINDOW_METHODS)
def test_the_map_of_the_detector_leaves_out_the_widened_window_of_a_broad_spot_and_is_the_flat_level_under_it(
        tmp_path, method):
    """Spots of 5 steps and 7 pixels rms, the map of the detector's background on: under each widened window the map is
    the flat level `synthetic` puts there (flat over the normalization of each pixel), within the counting error of a map
    made of every frame (the smallest it can have), not raised by the spot's own tails in the frames it rests on."""
    flat = 2.0
    df = zebraScan(tmp_path, 24.0, 13.0)
    ub, hkls, truths = broadSpots(df, 5.0, 7.0, 6000.0)
    data = Integration._scanData(df, True)
    normalization = np.asarray(data['normalization'], dtype=float)
    monitor = np.asarray(data['monitor'], dtype=float)
    masked = np.asarray(data['mask'], dtype=bool).reshape((-1,) + normalization.shape).any(axis=0)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    for hkl, truth in zip(hkls, truths):
        r = one(results, hkl)
        assert r['widened'], method
        (r0, r1), (c0, c1) = r['region']['rows'], r['region']['columns']
        lit = ~masked[r0:r1, c0:c1]
        level = flat / normalization[r0:r1, c0:c1][lit]
        exposure = normalization[r0:r1, c0:c1][lit] * monitor.sum()
        true, error = float(level.mean()), float(np.sqrt((level / exposure).sum()) / lit.sum())
        print('map under a widened window', method, 'level/flat - 1 = %.3g' % (r['detectorBackground'] / true - 1.0),
              'error/flat %.3g' % (error / true), 'I/truth %.4f' % (r['intensity'] / truth))
        assert abs(r['detectorBackground'] - true) <= error, (method, r['detectorBackground'] / true - 1.0, error / true)


@pytest.mark.parametrize('method', WINDOW_METHODS)
def test_the_map_round_a_narrow_spot_leaves_out_its_own_window_and_not_that_of_a_broad_spot_elsewhere(
        tmp_path, monkeypatch, method):
    """The map of the detector's background leaves out the widened window of a broad spot round that spot only: one broad
    spot (5 steps and 7 pixels rms) and three narrow strong ones far from it on the panel; at the pixel of each narrow spot
    the map rests on as many frames as when the broad spot is not in the file (all frames less that reflection's own
    window). Leaving out the file's widest window round every reflection took those frames out of the map everywhere."""
    df = zebraScan(tmp_path, 24.0, 13.0)
    broad, narrow = (20, 40, 0.0), [(64, 128, 0.0), (40, 200, 6.0), (108, 216, -6.0)]
    spots = [placed(df, row, column, after) for row, column, after in [broad] + narrow]
    shapes = [compact(df, spots[0][0], 7.0, 5.0)] + [compact(df, Q) for Q, _a3, _L in spots[1:]]
    ub = 3.0 * np.eye(3)
    hkls = [np.linalg.solve(ub, Q) for Q, _a3, _L in spots]
    maps = []
    background = Integration._detectorBackground

    def spy(*a, **k):
        made = background(*a, **k)
        maps.append(np.array(made['fixedFrames']))
        return made
    monkeypatch.setattr(Integration, '_detectorBackground', spy)

    def frames(which):
        df._counts = synthetic(df, [(spots[i][0], 6000.0, shapes[i]) for i in which])
        del maps[:]
        results = quiet(Integration.integrate, [df], ub, [hkls[i] for i in which], method=method)
        return maps[-1], results
    withBroad, results = frames([0, 1, 2, 3])
    assert one(results, hkls[0])['widened'], method
    without, _results = frames([1, 2, 3])
    for row, column, _after in narrow:
        assert withBroad[row, column] == without[row, column], (method, (row, column), withBroad[row, column],
                                                                without[row, column])
    # round the broad spot its own widened window is left out: fewer frames there than at a narrow one
    assert withBroad[broad[0], broad[1]] < withBroad[narrow[0][0], narrow[0][1]], method


@pytest.mark.parametrize('method', WINDOW_METHODS)
def test_a_broad_spot_whose_window_an_asked_reflection_draws_in_is_right_or_flagged(tmp_path, method):
    """A spot of 5 steps and 7 pixels rms with an absent reflection asked with it at the same pixel, 1.2 of its widened
    A3 half later: the window is drawn in at it and cannot hold the spot, and the result is within 2 % of the truth or
    flagged (wideSpot, or what it gave away, trimmed)."""
    df = zebraScan(tmp_path, 24.0, 13.0)
    ub, hkls, truths = broadSpots(df, 5.0, 7.0, 6000.0)
    alone = one(quiet(Integration.integrate, [df], ub, hkls, method='box'), hkls[1])
    assert alone['widened']
    beside = np.linalg.solve(ub, placed(df, 64, 128, 1.2 * alone['region']['halves'][0])[0])
    r = one(quiet(Integration.integrate, [df], ub, hkls + [beside], method=method), hkls[1])
    assert r['narrowed'], method
    flagged = {'wideSpot', 'trimmed', 'neighbour'} & set(Integration.flags(r))
    assert abs(r['intensity'] / truths[1] - 1.0) <= 0.02 or flagged, (
        method, r['intensity'] / truths[1], r.get('windowShare'), Integration.flags(r))


@pytest.mark.parametrize('method', ['box', 'ellipsoid'])
def test_without_a_strong_spot_in_the_file_the_share_in_the_region_is_not_known_and_not_flagged_wideSpot(
        tmp_path, method):
    df = lowMonitor(tmp_path)
    ub, hkls, _truths = broadSpots(df, 3.0, 4.0, 30.0)
    results = quiet(Integration.integrate, [df], ub, hkls, method=method)
    assert len(results) == len(hkls)
    for r in results:
        assert 'windowShare' in r and r['windowShare'] is None and 'wideSpot' not in Integration.flags(r), (
            method, r.get('windowShare'), r['intensity'], r['sigma'])
        assert not r.get('widened'), method
