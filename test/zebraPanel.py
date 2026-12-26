# SPDX-License-Identifier: GPL-3.0-or-later
"""The detector of ZEBRA as a flat panel that tilts with the arm (assumed, not measured), and what is refused
because it is for the upright cylinder of DMC. Made-up files."""
import os
import tempfile
import warnings

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import Calibration, DataFile, DataSet, Integration, UB
from DMCpyZEBRA.flatPanel import FlatPanel
from DMCpyZEBRA.gui import dmccore
from DMCpyZEBRA.zebraLoader import ZebraFileError
from zebrafile import onDisk

D = 'entry1__ZEBRA__area_detector2__'
PIXELS = [(0, 0), (0, 255), (127, 0), (127, 255), (64, 128), (40, 100), (12, 232)]


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **k)


#: mm: the made-up files say 538, and the panel is put at the file's distance less 20 mm
IN_USE = 518.0


def arm(gamma=24.0, nu=13.0, distance=538.0, size=(0.734, 1.4809), offset=(128.0, 64.0)):
    return {D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([nu]), D + 'distance': np.array([distance]),
            D + 'x_pixel_size': np.array([size[0]]), D + 'y_pixel_size': np.array([size[1]]),
            D + 'x_pixel_offset': np.array([offset[0]]), D + 'y_pixel_offset': np.array([offset[1]])}


def made(folder, name='zebra2026n000001.hdf', load=True, **arguments):
    path = onDisk(os.path.join(str(folder), name), **arguments)
    return quiet(DataFile.loadDataFile, path) if load else path


# --- my own derivation: the panel is put at the distance along the beam, raised about x, turned about z

def about(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    # raised by nu: y goes to z; turned by gamma: y goes to x
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == 'nu' else np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def pointOf(row, column, gamma, nu, distance, size, offset):
    flat = np.array([(column - offset[0]) * size[0], distance, (row - offset[1]) * size[1]])
    return about('gamma', gamma) @ about('nu', nu) @ flat


@pytest.mark.parametrize('gamma, nu', [(24.0, 13.0), (24.0, 0.0), (-30.0, -14.0), (0.0, 5.0), (57.0, 13.5), (110.0, -20.0)])
@pytest.mark.parametrize('distance, size, offset', [(538.0, (0.734, 1.4809), (128.0, 64.0)), (400.0, (0.8, 1.2), (120.5, 70.0))])
def test_every_pixel_is_where_its_point_of_the_panel_is(gamma, nu, distance, size, offset):
    panel = FlatPanel(gamma, nu, distance, size, offset)
    p = panel.positions()
    g, n = panel.angles()
    assert p.shape == (3, 128, 256) and g.shape == n.shape == (128, 256)
    for row, column in PIXELS:
        expected = pointOf(row, column, gamma, nu, distance, size, offset)
        np.testing.assert_allclose(p[:, row, column], expected, atol=1e-9)
        x, y, z = expected / np.linalg.norm(expected)
        assert abs((g[row, column] - np.degrees(np.arctan2(x, y)) + 180) % 360 - 180) < 1e-9
        assert abs(n[row, column] - np.degrees(np.arcsin(z))) < 1e-9


def test_by_hand_without_a_tilt():
    # 538 mm at gamma 90: the beam direction y is now x; 10 columns on is 7.34 mm further, towards -y
    p = FlatPanel(90.0, 0.0, 538.0, (0.734, 1.4809), (128.0, 64.0)).positions()
    np.testing.assert_allclose(p[:, 64, 128], [538, 0, 0], atol=1e-9)
    np.testing.assert_allclose(p[:, 64, 138], [538, -7.34, 0], atol=1e-9)
    np.testing.assert_allclose(p[:, 74, 128], [538, 0, 14.809], atol=1e-9)


def test_by_hand_at_thirty_degrees():
    # raised by 30 at gamma 0: the middle is at (0, 538 cos 30, 538 sin 30) and the rows lean back
    p = FlatPanel(0.0, 30.0, 538.0, (1.0, 1.0), (128.0, 64.0)).positions()
    c, s = np.sqrt(3) / 2, 0.5
    np.testing.assert_allclose(p[:, 64, 128], [0, 538 * c, 538 * s], atol=1e-9)
    np.testing.assert_allclose(p[:, 84, 128], [0, 538 * c - 20 * s, 538 * s + 20 * c], atol=1e-9)


@pytest.mark.parametrize('gamma, nu', [(24.0, 13.0), (-30.0, -14.0), (0.0, 0.0)])
def test_the_panel_is_flat_and_faces_the_sample(gamma, nu):
    p = FlatPanel(gamma, nu, 538.0, (0.734, 1.4809), (128.0, 64.0)).positions()
    middle = p[:, 64, 128]
    assert abs(np.linalg.norm(middle) - 538.0) < 1e-9
    # every point is as far along the direction to the middle as the middle is
    along = np.einsum('i,i...->...', middle / 538.0, p)
    np.testing.assert_allclose(along, 538.0, atol=1e-9)
    # and the pixels are where the sizes say
    np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=2), axis=0), 0.734, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=1), axis=0), 1.4809, atol=1e-9)


@pytest.mark.parametrize('gamma, nu', [(24.0, 13.0), (-30.0, -14.0), (24.0, 0.0)])
def test_the_pixel_of_a_direction_is_the_one_it_came_from(gamma, nu):
    panel = FlatPanel(gamma, nu, 538.0, (0.734, 1.4809), (128.0, 64.0))
    p = panel.positions()
    for row, column in PIXELS:
        np.testing.assert_allclose(panel.pixelOf(p[:, row, column] * 0.37), (row, column), atol=1e-9)
    half = 0.5 * (p[:, 10, 20] + p[:, 11, 20])
    np.testing.assert_allclose(panel.pixelOf(half), (10.5, 20), atol=1e-9)
    assert panel.pixelOf(-p[:, 64, 128]) is None            # behind the sample
    beside = p[:, 64, 255] + 2 * (p[:, 64, 255] - p[:, 64, 254])
    assert panel.pixelOf(beside) is None and panel.pixelOf(p[:, 0, 5] + (p[:, 0, 5] - p[:, 1, 5])) is None
    # seen from a sample that is not at the origin, the same ray ends in the same pixel
    start = np.array([0.3, -1.0, 4.0])
    np.testing.assert_allclose(panel.pixelOf(p[:, 40, 100] - start, start), (40, 100), atol=1e-9)
    # half a pixel beyond the last middle still is the last pixel
    assert panel.pixelOf(p[:, 64, 255] + 0.4 * (p[:, 64, 255] - p[:, 64, 254])) is not None


# --- what a data file has

@pytest.mark.parametrize('gamma, nu, distance, size, offset', [(24.0, 13.0, 538.0, (0.734, 1.4809), (128.0, 64.0)),
                                                               (-31.0, -14.0, 400.0, (0.8, 1.2), (120.5, 70.0))])
def test_the_data_file_has_the_panel_of_its_header_with_the_distance_less_20_mm(tmp_path, gamma, nu, distance, size, offset):
    df = made(tmp_path, **arm(gamma, nu, distance, size, offset))
    distance -= 20.0                    # the default for now; typed, the file's own is used as it is
    assert df.pixelPosition.shape == (3, 128, 256) and df.q_temp.shape == (3, 128, 256)
    for row, column in PIXELS:
        expected = pointOf(row, column, gamma, nu, distance, size, offset) / 1000.0
        np.testing.assert_allclose(df.pixelPosition[:, row, column], expected, atol=1e-7)
        direction = expected / np.linalg.norm(expected)
        np.testing.assert_allclose(df.q_temp[:, row, column], df.Ki * (direction - [0, 1, 0]), atol=1e-6)
        assert abs(df.nuPixel[row, column] - np.degrees(np.arcsin(direction[2]))) < 1e-5
        assert abs(df.alpha[row, column] - df.nuPixel[row, column]) < 1e-12
        assert abs(df.twoTheta[row, column] + np.degrees(np.arctan2(direction[0], direction[1]))) < 1e-5
        assert abs(df.verticalPosition[row] + expected[2]) < 1e-7
    assert np.ndim(df.radius) == 0 and abs(df.radius - distance / 1000.0) < 1e-9
    assert np.ndim(df.nu) == 0 and abs(df.nu - nu) < 1e-5 and abs(df.twoThetaPosition - gamma) < 1e-5


def test_angles_that_change_during_the_scan_are_refused(tmp_path):
    path = made(tmp_path, load=False, **dict(arm(), **{D + 'tilt_angle': np.linspace(5.0, 6.0, 8)}))
    with pytest.raises(ZebraFileError, match='tilt_angle changes during the scan'):
        quiet(DataFile.loadDataFile, path)


@pytest.mark.parametrize('name', ['x_pixel_size', 'y_pixel_size', 'x_pixel_offset', 'y_pixel_offset'])
def test_a_header_without_the_pixels_is_refused(tmp_path, name):
    path = made(tmp_path, load=False, drop=('entry1/ZEBRA/area_detector2/' + name,), **{k: v for k, v in arm().items() if not k.endswith(name)})
    with pytest.raises(ZebraFileError, match=name):
        quiet(DataFile.loadDataFile, path)


# --- what moves the panel afterwards

def test_a_zero_of_gamma_turns_the_panel(tmp_path):
    df = made(tmp_path, **arm(24.0, 13.0))
    df.mask[3, 10, 20] = True
    before, mask = df.pixelPosition.copy(), df.mask.copy()
    df.twoThetaOffset = 0.0
    np.testing.assert_allclose(df.pixelPosition, before, atol=1e-12)
    df.twoThetaOffset = 1.5
    for row, column in PIXELS:
        expected = pointOf(row, column, 25.5, 13.0, IN_USE, (0.734, 1.4809), (128.0, 64.0)) / 1000.0
        np.testing.assert_allclose(df.pixelPosition[:, row, column], expected, atol=1e-7)
        np.testing.assert_allclose(df.q_temp[:, row, column], df.Ki * (expected / np.linalg.norm(expected) - [0, 1, 0]), atol=1e-6)
    assert df.twoTheta.shape == (128, 256) and abs(df.twoTheta[64, 128] + 25.5) < 1e-6
    np.testing.assert_array_equal(df.mask, mask)
    np.testing.assert_allclose(df.q[0:1][:, 0, 64, 128], df.rotMat[:, :, 0] @ df.q_temp[:, 64, 128], atol=1e-9)


def test_another_position_of_the_arm_moves_the_panel(tmp_path):
    df = made(tmp_path, **arm(24.0, 13.0))
    df.twoThetaPosition = 40.0
    expected = pointOf(12, 232, 40.0, 13.0, IN_USE, (0.734, 1.4809), (128.0, 64.0)) / 1000.0
    np.testing.assert_allclose(df.pixelPosition[:, 12, 232], expected, atol=1e-7)
    assert df.twoTheta.shape == (128, 256)


def test_a_sample_height_is_seen_from_the_sample(tmp_path):
    df = made(tmp_path, **arm(24.0, 13.0))
    df.sampleOffsetZ = 0.004
    for row, column in PIXELS:
        seen = pointOf(row, column, 24.0, 13.0, IN_USE, (0.734, 1.4809), (128.0, 64.0)) / 1000.0 - [0, 0, 0.004]
        np.testing.assert_allclose(df.q_temp[:, row, column], df.Ki * (seen / np.linalg.norm(seen) - [0, 1, 0]), atol=1e-6)


# --- what would be another instrument's

@pytest.mark.parametrize('arguments, words', [({'twoTheta': np.zeros((128, 256))}, 'header'), ({'verticalPosition': np.zeros(128)}, 'header'),
                                              ({'beamFollowsSample': True}, 'monochromator'), ({'forcePowder': True}, 'powder'),
                                              ({'fileType': 'powder'}, 'powder')])
def test_arguments_for_DMC_are_refused(tmp_path, arguments, words):
    path = made(tmp_path, load=False, **arm())
    with pytest.raises(ValueError, match='ZEBRA.*' + words):
        quiet(DataFile.loadDataFile, path, **arguments)


def test_a_beam_that_follows_the_sample_is_refused_afterwards_too(tmp_path):
    df = made(tmp_path, **arm())
    df.beamFollowsSample = True
    with pytest.raises(ValueError, match='monochromator'):
        df.sampleOffsetZ = 0.002


def test_a_file_of_another_instrument_is_refused(tmp_path):
    import h5py
    path = os.path.join(str(tmp_path), 'dmc2022n012105.hdf')
    with h5py.File(path, 'w') as f:
        f['entry/DMC/detector/data'] = np.zeros((2, 128, 1152))
        f['entry/DMC'].attrs['NX_class'] = np.bytes_('NXinstrument')
    with pytest.raises(ValueError, match='not a ZEBRA file'):
        quiet(DataFile.loadDataFile, path)


HKL = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (2, -1, 1), (1, -2, 2), (3, 0, 1), (0, 2, 1), (-1, 0, 0)]
CELL = [7.0, 7.0, 4.0, 90.0, 90.0, 120.0]                  # made up


def peaks():
    ub = UB.bMatrix(CELL)
    return [{'q': ub @ np.array(h, float), 'hkl': list(h), 'a3': 10.0 * i, 'length': 1.0} for i, h in enumerate(HKL)]


REFUSED = {
    'correctQ': lambda: UB.correctQ([1, 0, 0], 0.0, 3.0, dz=0.001),
    'friedelOffset': lambda: UB.friedelOffset(peaks(), k=3.0),
    'cone': lambda: Calibration.coneAngle(20.0, 0.1),
}


@pytest.mark.parametrize('name', sorted(REFUSED))
def test_the_functions_of_an_upright_cylinder_are_refused(name):
    with pytest.raises(ValueError, match='flat panel'):
        REFUSED[name]()


def test_refine_on_the_flat_panel_refuses_a_height_in_its_result_and_its_zeros_need_the_geometry_of_the_panel():
    """Refine UB fits the gamma and nu zeros and the distance of the panel; a sample height,
    which moves the reflections as the nu zero does, stays refused, now in the result and not as an error."""
    for fit in (UB.refine(CELL, peaks(), 3.0, fitHeight=True), UB.refine(CELL, peaks(), 3.0, True)):
        assert fit['refused'] == UB.HEIGHT_ON_PANEL and fit['height'] is None
    with pytest.raises(ValueError, match='panels=UB.panelGeometries'):
        UB.refine(CELL, peaks(), 3.0, fitZero=True)


ON_A_FILE = {
    'detectorImage': lambda ds: Calibration.detectorImage(ds[0]),
    'findLines': lambda ds: Calibration.findLines(ds[0]),
    'calcualteHKLToA3A4Z': lambda ds: ds[0].calcualteHKLToA3A4Z(1, 0, 0),
    'calcualteHKLToA3A4Z without printing': lambda ds: ds[0].calcualteHKLToA3A4Z(1, 0, 0, Print=False),
    'boxIntegration': lambda ds: ds.boxIntegration({}),
    'apply height': lambda ds: UB.applyToDataSet(ds, {'ub': 2 * np.pi * np.eye(3), 'cell': CELL, 'height': 0.001}),
    'apply zero': lambda ds: UB.applyToDataSet(ds, {'ub': 2 * np.pi * np.eye(3), 'cell': CELL, 'zero': 0.2}),
}


@pytest.mark.parametrize('mode', ['nb', 'bi'])
@pytest.mark.parametrize('name', sorted(ON_A_FILE))
def test_the_functions_that_need_DMC_s_detector_are_refused_on_a_file(tmp_path, name, mode):
    angles = dict(omega=12.0, phi=10.0 + 0.5 * np.arange(8), chi=20.0) if mode == 'bi' else {}
    ds = DataSet.DataSet([made(tmp_path, mode=mode, **dict(arm(), **angles))])
    before = ds[0].sample.UB.copy(), ds[0].pixelPosition.copy()
    with pytest.raises(ValueError, match='flat panel'):
        quiet(ON_A_FILE[name], ds)
    np.testing.assert_array_equal(ds[0].sample.UB, before[0])
    np.testing.assert_array_equal(ds[0].pixelPosition, before[1])


INTEGRATION = {
    'predictReflection': lambda ds: Integration.predictReflection(ds[0], ds[0].sample.UB, [1, 0, 0]),
    'integrate': lambda ds: Integration.integrate(ds, ds[0].sample.UB, [[1, 0, 0]]),
    'integrate without solid angle': lambda ds: Integration.integrate(ds, ds[0].sample.UB, [[1, 0, 0]], solidAngle=False),
    'series': lambda ds: Integration.series(ds, ds[0].sample.UB, [[1, 0, 0]]),
    'rockingCurve': lambda ds: Integration.rockingCurve(ds[0], ds[0].sample.UB, [1, 0, 0]),
}


@pytest.mark.parametrize('name', sorted(INTEGRATION))
def test_the_integration_runs_on_a_normal_beam_file_and_refuses_a_bisecting_one(tmp_path, name):
    # the integration on the flat panel; a bisecting scan turns about another axis than A3
    quiet(INTEGRATION[name], DataSet.DataSet([made(tmp_path, **arm())]))
    # a chi-scan (a phi-scan at any chi is integrated, test/zebraBisecting.py)
    bisecting = dict(arm(), omega=12.0, phi=10.0, chi=20.0 + 0.5 * np.arange(8))
    with pytest.raises(ValueError, match='bisecting.*chi moves'):
        quiet(INTEGRATION[name], DataSet.DataSet([made(tmp_path, 'zebra2026n000002.hdf', mode='bi', **bisecting)]))


def test_the_orientation_is_still_refined():
    from scipy.spatial.transform import Rotation
    U = Rotation.from_rotvec(np.array([0.2, 1.0, -0.4])).as_matrix()
    some = [dict(p, q=U @ p['q']) for p in peaks()]
    np.testing.assert_allclose(UB.refine(CELL, some, 3.0)['ub'], U @ UB.bMatrix(CELL), atol=1e-5)
    wide = [c * 1.01 for c in CELL[:3]] + CELL[3:]
    np.testing.assert_allclose(UB.refine(wide, some, 3.0, fitCell=True)['cell'], CELL, rtol=1e-4)


def test_a_result_without_height_and_zero_is_put_on_the_files(tmp_path):
    ds = DataSet.DataSet([made(tmp_path, **arm())])
    new = 2 * np.pi * np.diag([0.1, 0.12, 0.2])
    quiet(UB.applyToDataSet, ds, {'ub': new, 'cell': [10.0, 1 / 0.12, 5.0, 90.0, 90.0, 90.0], 'height': None, 'zero': None})
    np.testing.assert_allclose(ds[0].sample.UB, new)


def spot(folder, mode):
    """A scan with one spot at row 40, column 100, frame 4."""
    data = np.zeros((9, 256, 128), np.uint32)
    data[3:6, 96:105, 36:45] = 500
    angles = dict(omega=12.0, phi=10.0 + 0.5 * np.arange(9), chi=20.0) if mode == 'bi' else dict(omega=10.0 + 0.5 * np.arange(9))
    return DataSet.DataSet([made(folder, n=9, mode=mode, **dict(arm(), **dict(angles, **{D + 'data': data})))])


@pytest.mark.parametrize('mode', ['nb', 'bi'])
def test_a_peak_is_found_in_both_modes_and_has_an_A3_only_in_normal_beam(tmp_path, mode):
    ds = spot(tmp_path, mode)
    found, _ = quiet(UB.findPeaks, ds, dqx=0.03, dqy=0.03, dqz=0.03)
    assert len(found) == 1
    q = ds[0].rotMat[:, :, 4] @ ds[0].q_temp[:, 40, 100]
    assert np.linalg.norm(found[0]['q'] - q) < 0.05
    assert found[0]['a3'] is None if mode == 'bi' else abs(found[0]['a3'] - ds[0].A3[4]) < 1.0


# --- the interactive viewer

def test_the_interactive_viewer_leaves_the_pixels_alone(tmp_path, monkeypatch):
    df = made(tmp_path, **arm(24.0, 13.0))
    before = df.pixelPosition.copy()
    shown = {}
    monkeypatch.setattr(DataFile.InteractiveViewer, 'InteractiveViewer', lambda data, twoTheta, pixelPosition, *a, **k: shown.update(
        twoTheta=np.array(twoTheta), pixel=np.array(pixelPosition), **k))
    df.InteractiveViewer()
    np.testing.assert_array_equal(df.pixelPosition, before)
    # the axes of the viewer are one row and one column: those through the middle of the panel
    np.testing.assert_allclose(shown['twoTheta'][0], df.twoTheta[64], atol=1e-9)
    np.testing.assert_allclose(shown['pixel'][2][:, 0], df.nuPixel[:, 128], atol=1e-9)
    assert 'nu' in shown['ylabel']


def test_the_interactive_viewer_opens(tmp_path):
    import matplotlib.pyplot as plt
    quiet(made(tmp_path, **arm(24.0, 13.0)).InteractiveViewer)
    plt.close('all')


# --- the planner: which reflections a scan can reach

class Crystal(object):
    """A sample with a UB, as the planner asks for it."""

    def __init__(self, UB):
        self.UB = np.asarray(UB, float)

    def calculateHKLToQxQyQz(self, H, K, L):
        return self.UB @ np.array([H, K, L], float)


def crystalWith(q, length=1.3):
    """(1 0 0) is at q, the other two axes are far longer than anything that is reached."""
    other = np.cross(q, [0.3, 0.2, 0.9])
    other *= 50.0 / np.linalg.norm(other)
    third = np.cross(q, other)
    third *= 50.0 / np.linalg.norm(third)
    return Crystal(np.array([q, other, third]).T)


@pytest.mark.parametrize('gamma, nu', [(24.0, 13.0), (40.0, 0.0), (-30.0, -14.0)])
@pytest.mark.parametrize('row, column, frame', [(64, 128, 0), (12, 24, 5), (115, 232, 7), (40, 200, 3)])
def test_a_reflection_is_reached_at_the_pixel_and_angle_where_it_is(tmp_path, gamma, nu, row, column, frame):
    df = made(tmp_path, **arm(gamma, nu))
    q = df.rotMat[:, :, frame] @ df.q_temp[:, row, column]
    found = dmccore.reachableOnPanel(df, crystalWith(q), (1, 0, 0), a3Branch=float(df.A3[frame]) - 90.0)
    here = [r for r in found if (r['H'], r['K'], r['L']) == (1, 0, 0) and abs(r['A3'] - df.A3[frame]) < 1e-3]
    assert len(here) == 1
    r = here[0]
    assert abs(r['row'] - row) < 1e-3 and abs(r['column'] - column) < 1e-3
    assert abs(r['A4'] - df.twoTheta[row, column]) < 1e-3 and abs(r['Z'] - df.pixelPosition[2, row, column]) < 1e-6
    assert abs(r['q'] - np.linalg.norm(q)) < 1e-9
    np.testing.assert_allclose([r['Qx'], r['Qy'], r['Qz']], q)


def test_a_sample_height_moves_the_pixel_a_reflection_is_reached_at(tmp_path):
    df = made(tmp_path, **arm(24.0, 13.0))
    df.sampleOffsetZ = 0.005
    q = df.rotMat[:, :, 2] @ df.q_temp[:, 40, 100]          # of that pixel as the raised sample sees it
    found = dmccore.reachableOnPanel(df, crystalWith(q), (1, 0, 0), a3Branch=float(df.A3[2]) - 90.0)
    here = [r for r in found if r['H'] == 1 and abs(r['A3'] - df.A3[2]) < 1e-3]
    assert len(here) == 1 and abs(here[0]['row'] - 40) < 1e-3 and abs(here[0]['column'] - 100) < 1e-3


def test_every_reached_reflection_is_on_the_panel_and_in_the_Bragg_condition(tmp_path):
    df = made(tmp_path, **arm(24.0, 13.0))
    crystal = Crystal(UB.bMatrix(CELL) * 1.0)
    found = dmccore.reachableOnPanel(df, crystal, (6, 6, 4), a3Branch=-180.0)
    assert len(found) > 10
    p = df.pixelPosition
    for r in found:
        a = np.radians(r['A3'])
        lab = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ [r['Qx'], r['Qy'], r['Qz']]
        kf = lab + [0, df.Ki, 0]
        assert abs(np.linalg.norm(kf) - df.Ki) < 1e-6
        assert -0.5 <= r['row'] <= 127.5 and -0.5 <= r['column'] <= 255.5 and -180.0 <= r['A3'] < 180.0
        row, column = int(np.clip(round(r['row']), 0, 127)), int(np.clip(round(r['column']), 0, 255))
        there = p[:, row, column]
        assert np.degrees(np.arccos(min(1.0, kf @ there / np.linalg.norm(kf) / np.linalg.norm(there)))) < 0.15


def test_none_is_missed(tmp_path):
    # turned through all angles in small steps, every reflection that crosses the panel is in the list, as often as it crosses
    df = made(tmp_path, **arm(18.0, 5.0))
    crystal = Crystal(UB.bMatrix(CELL))
    found = dmccore.reachableOnPanel(df, crystal, (3, 3, 2), a3Branch=0.0)
    panel = FlatPanel(18.0, 5.0, IN_USE, (0.734, 1.4809), (128.0, 64.0))
    angles = np.arange(0.0, 360.0, 0.02)
    c, s = np.cos(np.radians(angles)), np.sin(np.radians(angles))
    for H in range(-3, 4):
        for K in range(-3, 4):
            for L in range(-2, 3):
                q = crystal.calculateHKLToQxQyQz(H, K, L)
                kf = np.array([c * q[0] - s * q[1], s * q[0] + c * q[1] + df.Ki, np.full(len(c), q[2])])
                off = np.linalg.norm(kf, axis=0) - df.Ki
                crossing = np.flatnonzero(off * np.roll(off, -1) < 0)
                expected = sorted(angles[i] for i in crossing if panel.pixelOf(kf[:, i]) is not None)
                got = sorted(r['A3'] for r in found if (r['H'], r['K'], r['L']) == (H, K, L))
                if any(e < 0.1 or e > 359.9 for e in expected) or (H, K, L) == (0, 0, 0):
                    continue
                assert len(got) == len(expected), (H, K, L, got, expected)
                np.testing.assert_allclose(got, expected, atol=0.05)


def test_the_planner_refuses_bisecting_scans(tmp_path):
    df = made(tmp_path, mode='bi', **dict(arm(), omega=12.0, phi=10.0 + 0.5 * np.arange(8), chi=20.0))
    with pytest.raises(ValueError, match='bisecting'):
        dmccore.reachableOnPanel(df, Crystal(UB.bMatrix(CELL)), (1, 1, 1))


def test_the_range_of_Q_is_that_of_the_panel(tmp_path):
    df = made(tmp_path, **arm(24.0, 13.0))
    low, high = dmccore.panelQRange(df)
    q = np.linalg.norm(df.q_temp, axis=0)
    assert abs(low - q.min()) < 1e-9 and abs(high - q.max()) < 1e-9


# --- the window

@pytest.fixture
def window(monkeypatch):
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    complaints = []

    def report(parent, what):
        import traceback
        complaints.append('%s: %s' % (what, traceback.format_exc().strip().splitlines()[-1]))
    monkeypatch.setattr(dmc_gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(dmc_gui, 'noteBox', lambda parent, title, text: None)
    monkeypatch.setattr(dmc_gui, 'reportException', report)
    win = dmc_gui.MainWindow('')
    win.complaints = complaints
    win.app = app
    yield win
    win.filesTab.shutdown()
    win.close()


def test_a_UB_that_cannot_be_applied_leaves_the_files_as_they_were(tmp_path):
    """Found on DMC, here on ZEBRA: applyToDataSet set the panel, the cell and the UB of
    each file in turn and raised where it could not go on, so that a singular UB, or the panel of the first of two
    files, stayed on the data; a mirror UB was put on. It now checks the UB (nine finite numbers, determinant above 0),
    the cell (lengths above 0, angles that make a cell: 1 - cos^2 a - cos^2 b - cos^2 c + 2 cos a cos b cos c > 0), the
    projection vectors and the panel of every file first, and sets nothing when one of them fails."""
    ds = DataSet.DataSet([made(tmp_path, **arm()), made(tmp_path, 'zebra2026n000002.hdf', **arm(distance=400.0))])

    def state():
        return [(np.array(df.sample.UB, dtype=float), np.array(df.sample.unitCell, dtype=float), np.array(df.pixelPosition),
                 repr(df.panelGeometry), float(df.radius)) for df in ds]

    def same(one, other):
        return all(all(np.array_equal(a, b) for a, b in zip(x, y)) for x, y in zip(one, other))
    good = UB.bMatrix(CELL)
    assert UB.orientationProblem(good, CELL) is None
    assert 'determinant' in UB.orientationProblem(-good) and 'nine finite' in UB.orientationProblem(np.full((3, 3), np.inf))
    assert 'do not make a cell' in UB.orientationProblem(good, [5.0, 5.0, 5.0, 60.0, 60.0, 150.0])   # 1 - 1.25 - 0.43 < 0
    assert UB.orientationProblem(good, [5.0, 5.0, 5.0, 60.0, 60.0, 100.0]) is None                   # 1 - 0.53 - 0.087 > 0
    before = state()
    for result, p, words in (({'ub': np.zeros((3, 3)), 'cell': CELL}, None, 'determinant'),
                             ({'ub': -good, 'cell': CELL}, None, 'determinant'),
                             ({'ub': np.full((3, 3), np.nan), 'cell': CELL}, None, 'nine finite'),
                             ({'ub': good, 'cell': CELL[:5] + [200.0]}, None, 'cell'),
                             ({'ub': good, 'cell': CELL}, ([1, 0, 0], [2, 0, 0]), 'parallel'),
                             # the first file's panel can take 450 mm less, the second's (400 mm) cannot
                             ({'ub': good, 'cell': CELL, 'panel': True, 'distance': -0.45}, None, 'not above 0')):
        with pytest.raises(ValueError, match=words):
            quiet(UB.applyToDataSet, ds, result, *(p or ()))
        assert same(state(), before), words
    # a panel that both files can take is put on, with the UB, as before
    quiet(UB.applyToDataSet, ds, {'ub': good, 'cell': CELL, 'panel': True, 'zero': 0.1, 'nuZero': -0.2, 'distance': -0.01})
    assert all(np.allclose(df.sample.UB, good) for df in ds)
    assert [round(float(df.radius), 6) for df in ds] == [0.508, 0.37]
