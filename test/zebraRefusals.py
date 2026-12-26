# SPDX-License-Identifier: GPL-3.0-or-later
"""What is refused, left out or said for a ZEBRA scan. Made-up files."""
import ast
import contextlib
import io
import os
import tempfile
import warnings

import h5py
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import DataFile, DataSet, Integration, _tools, flatPanel
from DMCpyZEBRA.gui import dmccore
from DMCpyZEBRA.zebraLoader import ZebraFileError
from zebrafile import onDisk

D = 'entry1__ZEBRA__area_detector2__'
CELL = [7.0, 7.0, 4.0, 90.0, 90.0, 120.0]                  # made up
BI = dict(mode='bi', omega=12.0, chi=20.0, phi=40.0 + 0.5 * np.arange(12))
PIXEL = (64, 128)


def quiet(f, *a, **k):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        return f(*a, **k)


def bMatrix(cell):
    a, b, c = cell[:3]
    ca, cb, cg = np.cos(np.radians(cell[3:]))
    G = np.array([[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca], [a * c * cb, b * c * ca, c * c]])
    return np.linalg.cholesky(np.linalg.inv(G)).T


UB0 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]) @ bMatrix(CELL)
GOOD = {'entry1__sample__UB': UB0.ravel(), 'entry1__sample__cell': np.array(CELL)}
PLACEHOLDER = {'entry1__sample__UB': np.eye(3).ravel() / (2 * np.pi), 'entry1__sample__cell': np.array(CELL)}


def small(n, seed=0):
    return np.random.default_rng(seed).poisson(2.0, (n, 256, 128)).astype(np.uint32)


def path(folder, name='zebra2026n000001.hdf', **arguments):
    return onDisk(os.path.join(str(folder), name), **dict({'n': 12, D + 'tilt_angle': np.float64([0.0])}, **arguments))


def made(folder, name='zebra2026n000001.hdf', options=(), **arguments):
    return quiet(DataFile.loadDataFile, path(folder, name, **dict(GOOD, **arguments)), **dict(options))


def omegaWith(n, **wrong):
    omega = 10.0 + 0.5 * np.arange(n)
    for frame, value in wrong.items():
        omega[int(frame[1:])] = value
    return omega


def monitorWith(n, value=1000.0, **wrong):
    monitor = np.full(n, value)
    for frame, v in wrong.items():
        monitor[int(frame[1:])] = v
    return {'entry1__control__Monitor': np.float32(monitor)}


# --- 1. normal beam with another angle than omega

OTHER = {'phi moves': dict(omega=10.0, phi=10.0 + 0.5 * np.arange(12)), 'chi moves': dict(omega=10.0, chi=170.0 + 0.5 * np.arange(12)),
         'phi rests': dict(phi=30.0), 'chi rests': dict(chi=90.0), 'both rest': dict(phi=5.0, chi=0.0), 'a little': dict(phi=0.3)}


@pytest.mark.parametrize('name', sorted(OTHER))
def test_normal_beam_with_another_angle_is_refused_and_named(tmp_path, name):
    p = path(tmp_path, **dict(GOOD, **OTHER[name]))
    which = 'chi' if name.startswith('chi') else 'phi'
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*normal.beam.*' + which):
        quiet(DataFile.loadDataFile, p)
    with pytest.raises(ValueError, match=which):
        quiet(DataFile.loadDataFile, p, useBadFrames=True)
    entry = dmccore.zebraEntry(p)
    assert which in entry['error'] and 'normal' in entry['remark'] and entry['title'] == 'a title'


@pytest.mark.parametrize('name, values', [('phi', np.linspace(-3, 3, 13)), ('chi', 180 + np.linspace(-3, 3, 13))])
def test_an_angle_that_moves_about_its_parked_place_is_refused(tmp_path, name, values):
    # the middle value is the parked one
    with pytest.raises(ValueError, match='in which %s moves' % name):
        made(tmp_path, n=13, **dict({'omega': 10.0, 'phi': 0.0, 'chi': 180.0}, **{name: values}))


@pytest.mark.parametrize('arguments', [dict(phi=0.0, chi=180.0), dict(phi=0.0, chi=0.0), dict(phi=360.0, chi=-180.0), dict(phi=0.001, chi=180.0003),
                                       dict(phi=np.float32([0.0] * 12))])
def test_normal_beam_with_the_parked_angles_is_loaded(tmp_path, arguments):
    assert len(made(tmp_path, **arguments)) == 12


def test_one_wrong_value_of_a_resting_angle_leaves_out_its_frame_only(tmp_path):
    phi = np.zeros(12)
    phi[4] = 20.0
    df = made(tmp_path, phi=phi)
    assert np.flatnonzero(df.mask[:, PIXEL[0], PIXEL[1]]).tolist() == [4]


# --- 2. the mode, and other values that are stored without a list

@pytest.mark.parametrize('mode', ['bi', 'nb'])
def test_values_without_a_list_are_read_as_those_with_one(tmp_path, mode):
    angles = dict(BI) if mode == 'bi' else dict(mode='nb')
    with_list = made(tmp_path, 'zebra2026n000001.hdf', **angles)
    p = path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, **angles))
    with h5py.File(p, 'r+') as f:
        found = []
        f.visititems(lambda name, item: found.append(name) if isinstance(item, h5py.Dataset) and item.shape == (1,) else None)
        for name in found:
            value, units = f[name][()], f[name].attrs.get('units')
            del f[name]
            f[name] = value[0]
            if units is not None:
                f[name].attrs['units'] = units
    assert len(found) > 8
    without = quiet(DataFile.loadDataFile, p)
    assert without.instrGeometry == mode
    np.testing.assert_allclose(without.rotMat, with_list.rotMat)
    np.testing.assert_allclose(without.q_temp, with_list.q_temp)
    assert without.wavelength == with_list.wavelength and without.sample.name == with_list.sample.name == 'crystal'
    assert without.title == with_list.title == 'a title'


@pytest.mark.parametrize('mode', ['bi', 'nb'])
def test_the_mode_is_the_one_the_header_check_read(tmp_path, mode):
    # stored with blanks, as fixed-length texts are
    df = made(tmp_path, **dict(BI if mode == 'bi' else {}, mode=mode + '  '))
    assert df.instrGeometry == mode
    np.testing.assert_allclose(df.rotMat, made(tmp_path, 'zebra2026n000002.hdf', **dict(BI if mode == 'bi' else {}, mode=mode)).rotMat)


# --- 3. one scan from another

def pair(folder, other, **arguments):
    fg = made(folder, 'zebra2026n000001.hdf', **dict({D + 'data': small(12, 1)}, **arguments))
    bg = made(folder, 'zebra2026n000002.hdf', **dict(dict({D + 'data': small(12, 2)}, **arguments), **other))
    return fg, bg


DIFFERENT = {'omega': (dict(omega=10.2 + 0.5 * np.arange(12)), {}), 'gamma': ({D + 'polar_angle': np.float64([24.2])}, {}),
             'nu': ({D + 'tilt_angle': np.float64([0.2])}, {}), 'wavelength': ({'entry1__ZEBRA__monochromator__wavelength': np.array([1.2])}, {}),
             'distance': ({D + 'distance': np.array([561.0])}, {}), 'phi': (dict(phi=40.2 + 0.5 * np.arange(12)), BI),
             'chi': (dict(chi=20.2), BI), 'mode': (dict(mode='nb', omega=10.0 + 0.5 * np.arange(12), chi=180.0, phi=0.0), BI)}


@pytest.mark.parametrize('what', sorted(DIFFERENT))
def test_a_scan_taken_elsewhere_is_not_subtracted(tmp_path, what):
    other, both = DIFFERENT[what]
    fg, bg = pair(tmp_path, other, **both)
    with pytest.raises(ValueError, match='zebra2026n000002.hdf.*zebra2026n000001.hdf.*' + what + '.*0\\.'):
        DataSet.DataSet([fg]).directSubtractDS(DataSet.DataSet([bg]))
    np.testing.assert_array_equal(fg.counts, small(12, 1).swapaxes(1, 2))


@pytest.mark.parametrize('other', [dict(omega=10.01 + 0.5 * np.arange(12)), {D + 'polar_angle': np.float64([24.01])}, {D + 'tilt_angle': np.float64([0.01])}])
def test_a_scan_taken_at_the_same_place_within_the_encoders_is_subtracted(tmp_path, other):
    fg, bg = pair(tmp_path, other)
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    np.testing.assert_array_equal(fg.counts, small(12, 1).swapaxes(1, 2).astype(int) - small(12, 2).swapaxes(1, 2))


@pytest.mark.parametrize('wrong', ['angle', 'monitor'])
def test_a_frame_that_is_bad_in_the_background_is_left_out_of_the_difference(tmp_path, wrong):
    other = dict(omega=omegaWith(12, f5=10.0)) if wrong == 'angle' else monitorWith(12, f5=0.0)
    fg, bg = pair(tmp_path, other, **monitorWith(12))
    before = fg.mask.copy()
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    assert fg.mask[5].all() and not before[5, PIXEL[0], PIXEL[1]]
    np.testing.assert_array_equal(fg.mask[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]], before[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]])
    fg.generateMask(maskingFunction=None)
    assert fg.mask[5].all()
    # a later background without that fault does not keep it
    clean = made(tmp_path, 'zebra2026n000003.hdf', **dict({D + 'data': small(12, 3)}, **monitorWith(12)))
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([clean]))
    fg.generateMask(maskingFunction=None)
    np.testing.assert_array_equal(fg.mask, before)


@pytest.mark.parametrize('what', ['gamma', 'nu', 'wavelength', 'distance', 'mode'])
def test_the_mean_of_one_file_is_not_put_on_files_taken_elsewhere(tmp_path, what):
    other, both = DIFFERENT[what]
    first, second = pair(tmp_path, other, **both)
    with pytest.raises(ValueError, match=what):
        DataSet.DataSet([first, second]).subtractBkgRange(0, 3)
    np.testing.assert_array_equal(first.counts, small(12, 1).swapaxes(1, 2))
    np.testing.assert_array_equal(second.counts, small(12, 2).swapaxes(1, 2))


def test_the_mean_of_one_file_is_put_on_files_with_other_crystal_angles(tmp_path):
    first, second = pair(tmp_path, dict(omega=50.0 + 0.5 * np.arange(12)))
    quiet(DataSet.DataSet([first, second]).subtractBkgRange, 0, 3)
    assert (second.counts < 0).any()


@pytest.mark.parametrize('where', ['first file', 'second file'])
def test_a_first_step_whose_monitor_cannot_be_used_leaves_the_mean_background_whole(tmp_path, where):
    """Ported from DMC: the mean of a range was put on every step from the monitor of step 0, so a zero
    there made every step of that file NaN. The other steps are what was counted less the mean per monitor times their
    monitor, by hand: mean(counts of the usable steps of the range) / mean(their monitors)."""
    monitor = 900.0 + 20.0 * np.arange(12)
    spoilt = monitor.copy()
    spoilt[0] = 0.0
    first = made(tmp_path, 'zebra2026n000001.hdf', **{D + 'data': small(12, 1),
                                                      'entry1__control__Monitor': np.float32(spoilt if where == 'first file' else monitor)})
    second = made(tmp_path, 'zebra2026n000002.hdf', **{D + 'data': small(12, 2),
                                                       'entry1__control__Monitor': np.float32(spoilt)})
    quiet(DataSet.DataSet([first, second]).subtractBkgRange, 0, 4)
    raw1, raw2 = small(12, 1).swapaxes(1, 2).astype(float), small(12, 2).swapaxes(1, 2).astype(float)
    taken = [1, 2, 3] if where == 'first file' else [0, 1, 2, 3]
    mean = raw1[taken].mean(axis=0) / np.float32(monitor)[taken].astype(float).mean()
    for df, raw, m in ((first, raw1, spoilt if where == 'first file' else monitor), (second, raw2, spoilt)):
        good = np.flatnonzero(np.float32(m) > 0)
        counts = np.asarray(df.counts, dtype=float)
        assert np.isfinite(counts[good]).all(), (df.fileName, where)
        np.testing.assert_allclose(counts[good], raw[good] - mean[None] * np.float32(m)[good, None, None].astype(float), rtol=1e-5, atol=1e-6)
        assert df.mask[0].all() == (m[0] == 0.0)


# --- 4. what takes the pixels without the cuts

def hot(folder, **arguments):
    """Every pixel 1 count, frame 5 (wrong angle) and the edge 100000."""
    data = np.ones((12, 256, 128), np.uint32)
    data[5], data[:, :, :5], data[:, :10, :] = 100000, 100000, 100000
    return made(folder, omega=omegaWith(12, f5=10.0), **{D + 'data': data})


@pytest.mark.parametrize('name', ['peakSearch', 'autoAlignScatteringPlane', 'autoAlignToRef'])
def test_the_searches_take_only_what_can_be_used(tmp_path, name, monkeypatch):
    df = hot(tmp_path)
    seen = {}

    class Enough(Exception):
        pass

    def binData3D(dx, dy, dz, pos, data, *a, **k):
        seen.update(pos=np.array(pos).reshape(3, -1), data=np.array(data).ravel())
        raise Enough
    monkeypatch.setattr(_tools, 'binData3D', binData3D)
    ds = DataSet.DataSet([df])
    call = {'peakSearch': lambda: ds.peakSearch(), 'autoAlignScatteringPlane': lambda: ds.autoAlignScatteringPlane(scatteringNormal=[0, 0, 1]),
            'autoAlignToRef': lambda: ds.autoAlignToRef(scatteringNormal=[0, 0, 1])}[name]
    with pytest.raises(Enough):
        quiet(call)
    use = ~df.mask
    assert seen['data'].shape == (use.sum(),) and seen['pos'].shape == (3, use.sum())
    assert seen['data'].max() == 1.0
    np.testing.assert_allclose(seen['pos'], df.q[None].reshape(3, *df.countShape)[:, use], atol=1e-9)


def test_the_search_finds_the_spot_and_not_the_wrong_frame(tmp_path):
    data = np.zeros((12, 256, 128), np.uint32)
    data[7:9, 120:136, 58:70] = 900
    data[5] = 5000
    df = made(tmp_path, omega=omegaWith(12, f5=10.0), **{D + 'data': data})
    positions, *_ = quiet(DataSet.DataSet([df]).peakSearch, threshold=200)
    expected = 0.5 * (df.q[7:8][:, 0, 64, 128] + df.q[8:9][:, 0, 64, 128])
    assert len(positions) == 1 and np.linalg.norm(positions[0] - expected) < 0.08


# --- 5. the UB of the file

BAD = {'placeholder': (PLACEHOLDER, 'placeholder'), 'other cell': (dict(GOOD, **{'entry1__sample__cell': np.array([9.0, 9.0, 9.0, 90, 90, 90])}), 'does not belong'),
       'singular': (dict(GOOD, **{'entry1__sample__UB': np.ones(9)}), 'singular'), 'zero': (dict(GOOD, **{'entry1__sample__UB': np.zeros(9)}), 'singular'),
       'left-handed': (dict(GOOD, **{'entry1__sample__UB': (np.diag([1.0, 1.0, -1.0]) @ UB0).ravel()}), 'left-handed')}
IN_HKL = {'cut1D': lambda ds, rlu: ds.cut1D([0.1, 0, 0], [1.0, 0, 0], rlu=rlu),
          'plotCut1D': lambda ds, rlu: ds.plotCut1D(np.array([0.1, 0, 0]), np.array([1.0, 0, 0]), rlu=rlu),
          'cutQPlane': lambda ds, rlu: ds.cutQPlane([np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])], 0.2, dQx=0.05, dQy=0.05, rlu=rlu),
          'plotQPlane': lambda ds, rlu: ds.plotQPlane([np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])], 0.2, dQx=0.05, dQy=0.05, rlu=rlu),
          'binData3D': lambda ds, rlu: ds.binData3D(0.05, 0.05, 0.05, rlu=rlu),
          'Viewer3D': lambda ds, rlu: ds.Viewer3D(0.05, 0.05, 0.05, rlu=rlu)}


@pytest.mark.parametrize('bad', sorted(BAD))
def test_a_UB_that_cannot_be_used_does_not_become_that_of_the_sample(tmp_path, bad):
    df = quiet(DataFile.loadDataFile, path(tmp_path, **BAD[bad][0]))
    np.testing.assert_allclose(df.sample.UB, df.sample.B)
    assert BAD[bad][1] in df.sample.problem
    np.testing.assert_allclose(df.fileUB, 2 * np.pi * BAD[bad][0]['entry1__sample__UB'].reshape(3, 3), rtol=1e-6)


@pytest.mark.parametrize('bad', sorted(BAD))
@pytest.mark.parametrize('name', sorted(IN_HKL))
def test_nothing_is_cut_in_hkl_with_it_and_the_reason_is_said(tmp_path, name, bad):
    import matplotlib.pyplot as plt
    ds = DataSet.DataSet([quiet(DataFile.loadDataFile, path(tmp_path, **BAD[bad][0]))])
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*' + BAD[bad][1]):
        quiet(IN_HKL[name], ds, True)
    quiet(IN_HKL[name], ds, False)
    plt.close('all')


@pytest.mark.parametrize('name', sorted(IN_HKL))
def test_a_UB_that_is_put_on_the_sample_can_be_used(tmp_path, name):
    import matplotlib.pyplot as plt
    ds = DataSet.DataSet([quiet(DataFile.loadDataFile, path(tmp_path, **PLACEHOLDER))])
    ds[0].sample.unitCell = np.array(CELL)                  # the cell alone does not make it a UB
    assert 'placeholder' in ds[0].sample.problem
    ds[0].sample.UB = 2 * np.pi * UB0
    ds[0].sample.getProjectionVectorsFromUB()
    assert ds[0].sample.problem == ''
    quiet(IN_HKL[name], ds, True)
    plt.close('all')


def test_an_alignment_replaces_it(tmp_path):
    ds = DataSet.DataSet([quiet(DataFile.loadDataFile, path(tmp_path, **PLACEHOLDER))])
    B = ds[0].sample.B
    quiet(ds.alignToRefs, B @ [1.0, 0, 0], B @ [0, 0, 1.0], [1, 0, 0], [0, 0, 1])
    assert ds[0].sample.problem == ''
    quiet(ds.binData3D, 0.05, 0.05, 0.05, rlu=True)


@pytest.mark.parametrize('name', sorted(IN_HKL))
def test_files_with_different_UB_are_not_cut_together_in_hkl(tmp_path, name):
    import matplotlib.pyplot as plt
    turned = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]]) @ UB0
    ds = DataSet.DataSet([made(tmp_path, 'zebra2026n000001.hdf'), made(tmp_path, 'zebra2026n000002.hdf', **{'entry1__sample__UB': turned.ravel()})])
    with pytest.raises(ValueError, match='different UB.*zebra2026n000002.hdf.*zebra2026n000001.hdf'):
        quiet(IN_HKL[name], ds, True)
    quiet(IN_HKL[name], ds, False)
    plt.close('all')


@pytest.mark.parametrize('function', ['cutQPlane', 'plotQPlane'])
def test_a_plane_without_data_is_said_to_be_one(tmp_path, function):
    ds = DataSet.DataSet([made(tmp_path)])
    far = np.array([0, 0, 5.0])
    with pytest.raises(ValueError, match='no data in this plane'):
        quiet(getattr(ds, function), [far, far + [1.0, 0, 0], far + [0, 1.0, 0]], 0.1, dQx=0.05, dQy=0.05, rlu=False)


# --- 6. what is changed after loading

@pytest.mark.parametrize('name, value', [('nu', 3.0), ('radius', 0.6), ('pixelOffset', (120.0, 60.0)), ('pixelSize', (1e-3, 1e-3)), ('chi', 3.0), ('phiRaw', np.zeros(12))])
def test_what_changes_nothing_in_Q_cannot_be_set(tmp_path, name, value):
    df = made(tmp_path)
    before = np.array(getattr(df, name))
    with pytest.raises(AttributeError, match=name + '.*after loading'):
        setattr(df, name, value)
    np.testing.assert_array_equal(np.array(getattr(df, name)), before)


def test_a_copy_can_be_made_of_it(tmp_path):
    import copy
    df = made(tmp_path)
    for again in (copy.deepcopy(df), quiet(DataFile.loadDataFile, df)):
        assert again.nu == df.nu and again.radius == df.radius
        with pytest.raises(AttributeError):
            again.nu = 1.0


KERNELS = {k: v for k, v in IN_HKL.items() if k in ('cut1D', 'cutQPlane', 'binData3D')}


@pytest.mark.parametrize('name', sorted(KERNELS))
@pytest.mark.parametrize('value', [0.0, -1.0, np.nan, np.inf])
def test_a_monitor_that_cannot_be_divided_by_is_refused_before_the_cut(tmp_path, name, value):
    df = made(tmp_path, omega=omegaWith(12, f5=10.0), **monitorWith(12))
    ds = DataSet.DataSet([df])
    df.monitor[5] = value                                   # left out anyway
    quiet(KERNELS[name], ds, False)
    df.monitor[3] = value
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*monitor.*frame 3'):
        quiet(KERNELS[name], ds, False)


@pytest.mark.parametrize('name', sorted(KERNELS))
def test_a_normalization_that_cannot_be_used_is_refused_before_the_cut(tmp_path, name):
    df = made(tmp_path)
    ds = DataSet.DataSet([df])
    df.normalization = np.ones((128, 200))
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*normalization'):
        quiet(KERNELS[name], ds, False)
    for value in (0.0, np.nan, -1.0):
        df.normalization = np.ones((128, 256))
        df.normalization[0, 0] = value                      # on the edge, left out
        quiet(KERNELS[name], ds, False)
        df.normalization[PIXEL] = value
        with pytest.raises(ValueError, match='zebra2026n000001.hdf.*normalization'):
            quiet(KERNELS[name], ds, False)


def test_the_cell_that_is_given_at_loading_is_used(tmp_path):
    p = path(tmp_path, **GOOD)
    cell = [c * 1.01 for c in CELL[:3]] + CELL[3:]
    df = quiet(DataFile.loadDataFile, p, unitCell=np.array(cell))
    np.testing.assert_allclose(df.sample.unitCell, cell)
    np.testing.assert_allclose(df.sample.UB.T @ df.sample.UB, df.sample.B.T @ df.sample.B, rtol=1e-5, atol=1e-9)
    df = quiet(DataFile.loadDataFile, p, unitCell=np.array([9.0, 9.0, 9.0, 90.0, 90.0, 90.0]))
    np.testing.assert_allclose(df.sample.UB, df.sample.B)
    assert 'does not belong to the cell' in df.sample.problem
    np.testing.assert_allclose(df.fileCell, CELL)


@pytest.mark.parametrize('shape', [(3, 3), (9,)])
def test_the_UB_that_is_given_at_loading_is_used(tmp_path, shape):
    turned = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1.0]]) @ UB0
    df = quiet(DataFile.loadDataFile, path(tmp_path, **PLACEHOLDER), UB=turned.reshape(shape))
    np.testing.assert_allclose(df.sample.UB, 2 * np.pi * turned)
    assert df.sample.problem == ''
    along = df.sample.ROT @ df.sample.UB[:, 0]
    np.testing.assert_allclose(along / np.linalg.norm(along), [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(df.fileUB, np.eye(3), rtol=1e-6)


# --- 7. the picture of the detector

def test_one_bad_frame_does_not_blank_the_picture(tmp_path):
    import matplotlib.pyplot as plt
    data = np.zeros((12, 256, 128), np.uint32) + 3
    data[5] = 100000
    df = made(tmp_path, omega=omegaWith(12, f5=10.0), **dict({D + 'data': data}, **monitorWith(12)))
    ax = quiet(df.plotDetector)
    picture = np.ma.filled(np.ma.array(ax._pcolormesh.get_array(), dtype=float), np.nan).reshape(128, 256)
    lit = ~flatPanel.edgeMask()
    np.testing.assert_allclose(picture[lit], 11 * 3 / 1000.0)
    assert np.isnan(picture[~lit]).all()
    plt.close('all')


# --- 8. a cell or a UB that cannot be one

@pytest.mark.parametrize('cell', [[0.0, 7.0, 4.0, 90, 90, 120], [7.0, 7.0, 4.0, 90, 90, 200.0], [np.nan] * 6, [0.0] * 6])
def test_an_impossible_cell_does_not_stop_the_loading(tmp_path, cell):
    if np.isnan(cell).any():
        p = path(tmp_path, **GOOD)
        with h5py.File(p, 'r+') as f:
            f['entry1/sample/cell'][...] = np.array(cell)
        with pytest.raises(ZebraFileError, match='cell'):   # not numbers: the header is refused
            quiet(DataFile.loadDataFile, p)
        return
    df = quiet(DataFile.loadDataFile, path(tmp_path, **dict(GOOD, **{'entry1__sample__cell': np.array(cell)})))
    ds = DataSet.DataSet([df])
    assert 'cell' in df.sample.problem and 'cell' in df.remark
    quiet(ds.binData3D, 0.05, 0.05, 0.05, rlu=False)
    with pytest.raises(ValueError, match='cell'):
        quiet(ds.binData3D, 0.05, 0.05, 0.05, rlu=True)


# --- 9. the interactive viewer

def shown(df, monkeypatch):
    got = {}

    class Viewer(object):
        def __init__(self, data, twoTheta, pixelPosition, scanValues=None, **k):
            got.update(data=np.array(data), scanValues=np.array(scanValues), **k)
    with monkeypatch.context() as m:
        m.setattr(DataFile.InteractiveViewer, 'InteractiveViewer', Viewer)
        quiet(df.InteractiveViewer)
    return got


def numbered(n):
    """The counts of frame f are f + 1."""
    return {D + 'data': np.broadcast_to(np.arange(1, n + 1, dtype=np.uint32)[:, None, None], (n, 256, 128))}


@pytest.mark.parametrize('arguments, parameter, values', [
    (dict(omega=10.0 + 0.5 * np.arange(12)), 'A3', -(10.0 + 0.5 * np.arange(12))), (dict(omega=10.0 - 0.5 * np.arange(12)), 'A3', -(10.0 - 0.5 * np.arange(12))),
    (dict(omega=10.0 + 0.05 * np.arange(12)), 'A3', -(10.0 + 0.05 * np.arange(12))), (BI, 'phi', 40.0 + 0.5 * np.arange(12)),
    (dict(BI, phi=40.0 + 0.05 * np.arange(12)), 'phi', 40.0 + 0.05 * np.arange(12)), (dict(BI, phi=3.0, chi=20.0 - 0.05 * np.arange(12)), 'chi', 20.0 - 0.05 * np.arange(12))])
def test_every_frame_is_shown_with_its_own_angle(tmp_path, monkeypatch, arguments, parameter, values):
    df = made(tmp_path, **dict(arguments, **numbered(12)))
    got = shown(df, monkeypatch)
    assert got['scanParameter'] == parameter
    frames = got['data'][:, PIXEL[0], PIXEL[1]].astype(int) - 1
    assert sorted(frames.tolist()) == list(range(12))
    np.testing.assert_allclose(got['scanValues'], np.asarray(values)[frames], atol=1e-5)
    assert (np.diff(got['scanValues']) > 0).all()           # the viewer turns a falling list round, but not the counts


@pytest.mark.parametrize('frame', [0, 5, 11])
def test_wrong_frames_are_not_shown(tmp_path, monkeypatch, frame):
    omega = omegaWith(12)
    omega[frame] = 10.0 if frame else 12.0
    df = made(tmp_path, omega=omega, **numbered(12))
    got = shown(df, monkeypatch)
    frames = got['data'][:, PIXEL[0], PIXEL[1]].astype(int) - 1
    assert frame not in frames and len(frames) == 11
    np.testing.assert_allclose(got['scanValues'], -omega[frames], atol=1e-5)
    assert np.isnan(got['data'][:, 0, 0]).all() and np.isfinite(got['data'][:, PIXEL[0], PIXEL[1]]).all()


def test_a_scan_in_which_nothing_moves_is_shown_by_its_frames(tmp_path, monkeypatch):
    got = shown(made(tmp_path, omega=33.0, **numbered(12)), monkeypatch)
    np.testing.assert_allclose(got['scanValues'], np.arange(12))
    assert got['scanParameter'] == 'frame'


def test_the_viewer_itself_sums_what_there_is(tmp_path):
    import matplotlib.pyplot as plt
    df = made(tmp_path, omega=omegaWith(12, f4=10.0), **numbered(12))
    viewer = quiet(df.InteractiveViewer)
    assert np.isfinite(viewer.IThetaIntegrated).any() and np.isfinite(viewer.IAlphaIntegrated).any()
    lit = ~flatPanel.edgeMask()
    for step in range(11):
        assert abs(viewer.toScanValue(step) - viewer.scanValues[step]) < 1e-9
    values = np.sort(viewer.IAlphaIntegrated[:, 128])
    np.testing.assert_allclose(values, np.array([v for v in range(1, 13) if v != 5]) * lit[:, 128].sum())
    plt.close('all')


# --- 10. the script of the branch

def test_the_script_of_the_branch_is_in_step():
    name = os.path.join(os.path.dirname(DataFile.__file__), 'CommandLineScripts', 'ZEBRAS.py')
    text = open(name, encoding='utf8').read()
    tree = ast.parse(text)
    assert 'saveToFile=True' not in text and '-2*np.pi' not in text
    bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == 'ds']
    assert bare == []


# --- the window

@pytest.fixture
def window(monkeypatch):
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    complaints, asked, notes = [], [], []

    def report(parent, what):
        import traceback
        complaints.append('%s: %s' % (what, traceback.format_exc().strip().splitlines()[-1]))

    def confirm(parent, title, text):
        asked.append(text)
        return win.answer
    monkeypatch.setattr(dmc_gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(dmc_gui, 'noteBox', lambda parent, title, text: notes.append(text))
    monkeypatch.setattr(dmc_gui, 'reportException', report)
    monkeypatch.setattr(dmc_gui, 'confirmBox', confirm)
    win = dmc_gui.MainWindow('')
    win.complaints, win.asked, win.notes, win.answer, win.gui = complaints, asked, notes, True, dmc_gui

    def wait(done, seconds=60):
        timer = dmc_gui.QtCore.QElapsedTimer()
        timer.start()
        while not done():
            app.processEvents()
            assert timer.elapsed() < 1000 * seconds, 'nothing happened in time'
        app.processEvents()
    win.wait = wait
    yield win
    win.viewerTab.discard()
    win.interactiveTab.discard()
    win.filesTab.shutdown()
    win.close()


def load(win, *files):
    quiet(win._dataLoaded, DataSet.DataSet(list(files)))


def scanAndLoad(win, folder):
    tab = win.filesTab
    tab.folderEdit.setText(str(folder))
    tab.scan()
    win.wait(lambda: tab.thread is None)
    tab.table.selectAll()
    tab.loadSelected()
    win.wait(lambda: tab.loadThread is None)


# --- 4, 9. the tabs that show the detector

def picture(win):
    return np.ma.filled(np.ma.array(win.detectorTab._mesh.get_array(), dtype=float), np.nan).reshape(128, 256)


def test_the_detector_tab_leaves_out_what_cannot_be_used(window, tmp_path):
    lit = ~flatPanel.edgeMask()
    df = made(tmp_path, omega=omegaWith(12, f5=10.0), **numbered(12))
    load(window, df)
    tab = window.detectorTab
    tab.logBox.setChecked(False)
    tab.sumBox.setChecked(True)
    quiet(tab._replot)
    np.testing.assert_allclose(picture(window)[lit], sum(range(1, 13)) - 6)
    assert np.isnan(picture(window)[~lit]).all()
    tab.sumBox.setChecked(False)
    for frame in (0, 5, 8):
        tab.indexSpin.setValue(frame)
        quiet(tab._replot)
        if frame == 5:
            assert np.isnan(picture(window)).all() and 'left out' in tab.a3Label.text()
        else:
            np.testing.assert_allclose(picture(window)[lit], frame + 1)
            assert np.isnan(picture(window)[~lit]).all()


def test_a_frame_whose_monitor_is_zero_is_said_after_loading_and_left_out_of_the_detector_tab(window, tmp_path):
    """Ported from DMC: the loader's warning went to the console only. ZEBRA says it in the box after loading,
    and the summed picture is that of the other frames: the sum of 1..12 less 5."""
    lit = ~flatPanel.edgeMask()
    df = made(tmp_path, **dict(numbered(12), **monitorWith(12, f4=0.0)))
    load(window, df)
    assert window.complaints == [] and len(window.notes) == 1
    assert 'zebra2026n000001.hdf' in window.notes[0] and 'monitor' in window.notes[0].lower(), window.notes
    tab = window.detectorTab
    tab.logBox.setChecked(False)
    tab.sumBox.setChecked(True)
    quiet(tab._replot)
    np.testing.assert_allclose(picture(window)[lit], sum(range(1, 13)) - 5)
    assert '1 left out' in tab.a3Label.text()


def brightest(mesh):
    """The middle (x, y) of the brightest cell of a pcolormesh."""
    values = np.ma.filled(np.ma.array(mesh.get_array(), dtype=float), np.nan).ravel()
    corners = np.asarray(mesh.get_coordinates())
    row, column = np.unravel_index(np.nanargmax(values), (corners.shape[0] - 1, corners.shape[1] - 1))
    return corners[row:row + 2, column:column + 2].reshape(-1, 2).mean(axis=0)


def spotAbove(folder):
    """A file with a spot above the beam in every frame, and the row and column of the spot."""
    data = np.ones((12, 256, 128), dtype=np.uint32)
    data[:, 126:131, 106:111] = 500
    df = made(folder, **{D + 'data': data})
    image = np.asarray(df.intensitySliced(0), dtype=float).reshape(df.countShape[1:])
    row, column = np.unravel_index(np.argmax(image), image.shape)
    assert df.nuPixel[row, column] > 5.0 and df.pixelPosition[2, row, column] > 0.05
    return df, row, column


def test_a_spot_above_the_beam_is_in_the_upper_half_of_both_tabs_and_the_detector_tab_says_gamma(window, tmp_path):
    """The Detector tab drew minus the pixel height upward, the panel upside down against the
    Interactive tab, and called gamma 2theta, which it is not with the arm lifted (cos 2theta = cos gamma cos nu)."""
    df, row, column = spotAbove(tmp_path)
    load(window, df)
    tab = window.detectorTab
    for summed in (False, True):
        tab.sumBox.setChecked(summed)
        quiet(tab._replot)
        axes = tab._mesh.axes
        x, y = brightest(tab._mesh)
        low, high = axes.get_ylim()
        assert low < high and y > (low + high) / 2 and y > 0
        np.testing.assert_allclose([x, y], [-df.twoTheta[row, column], df.nuPixel[row, column]], atol=1.0)
        assert axes.get_xlabel() == 'gamma (deg)' and axes.get_ylabel() == 'nu (deg)'
    assert 'gamma' in tab.info.toPlainText() and 'twoTheta' not in tab.info.toPlainText()
    quiet(window.interactiveTab.rebuild)
    axes = window.interactiveTab.viewer.ax_singleStep
    x, y = brightest(axes._pcolormesh)
    low, high = axes.get_ylim()
    assert window.complaints == [] and low < high and y > (low + high) / 2 and y > 0


def test_the_detector_tab_of_dmc_stands_the_way_the_interactive_tab_does(window, tmp_path, monkeypatch):
    """DMC's Detector tab drew verticalPosition upward, minus the
    pixel height the Interactive tab draws, so the picture stood upside down. Upward is now the height of the pixel,
    summed and for one step."""
    df, row, column = spotAbove(tmp_path)
    load(window, df)
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    tab = window.detectorTab
    quiet(tab._describe)
    for summed in (False, True):
        tab.sumBox.setChecked(summed)
        quiet(tab._replot)
        axes = tab._mesh.axes
        x, y = brightest(tab._mesh)
        low, high = axes.get_ylim()
        assert abs(x - abs(df.twoTheta[row, column])) < 1.0 and abs(y - df.pixelPosition[2, row, column]) < 0.005
        assert y > 0 and low < high and y > (low + high) / 2
        assert axes.get_xlabel() == r'$2\theta$ (deg)' and axes.get_ylabel() == 'height (m)'
    text = tab.info.toPlainText()
    assert 'twoTheta' in text and 'height' in text and 'vertical' not in text
    assert window.complaints == []


@pytest.mark.parametrize('cylinder', [False, True])
def test_the_interactive_tab_calls_the_angle_along_the_zebra_panel_gamma(window, tmp_path, monkeypatch, cylinder):
    """The viewer's own x label is '2Theta [deg]'; along the flat panel it is gamma, which is
    not 2theta once the arm is lifted. DMC's label is left as it was."""
    load(window, made(tmp_path))
    monkeypatch.setattr(flatPanel, 'CYLINDER', cylinder)
    quiet(window.interactiveTab.rebuild)
    viewer = window.interactiveTab.viewer
    assert window.complaints == [] and viewer is not None
    want = '2Theta [deg]' if cylinder else 'gamma [deg], middle row'
    assert viewer.ax_singleStep.get_xlabel() == want and viewer.ax_alphaIntegrated.get_xlabel() == want
    assert viewer.ax_singleStep.get_ylabel() == 'nu [deg], middle column'


@pytest.mark.parametrize('arguments', [dict(omega=10.0 + 0.05 * np.arange(12)), dict(omega=omegaWith(12, f11=10.0))])
def test_the_interactive_tab_opens_for_short_scans_and_scans_with_a_wrong_end(window, tmp_path, arguments):
    load(window, made(tmp_path, **arguments))
    quiet(window.interactiveTab.rebuild)
    assert window.complaints == [] and window.interactiveTab.viewer is not None


# --- 8. the button of the UB of the file

@pytest.mark.parametrize('bad', sorted(BAD))
def test_the_button_says_how_to_get_a_UB(window, tmp_path, bad):
    load(window, quiet(DataFile.loadDataFile, path(tmp_path, **BAD[bad][0])))
    window.sampleTab.fileUBButton.click()
    text, = window.complaints
    assert BAD[bad][1] in text and 'Apply UB' in text and 'Collect peaks' in text and 'Index without a seed' in text and 'Load U' in text and 'Pick' in text
    assert ('no UB was stored' in text) == (bad in ('placeholder', 'zero'))
    assert not window.sampleTab.ubApplied


# --- 11. files that are refused

def test_one_refused_file_does_not_stop_the_others(window, tmp_path):
    path(tmp_path, 'zebra2026n000001.hdf', **GOOD)
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, drop=('entry1/sample/UB',)))
    path(tmp_path, 'zebra2026n000003.hdf', **GOOD)
    scanAndLoad(window, tmp_path)
    assert [d.fileName for d in window.ds] == ['zebra2026n000001.hdf', 'zebra2026n000003.hdf']
    assert len(window.complaints) == 1 and 'zebra2026n000002.hdf' in window.complaints[0] and 'UB' in window.complaints[0] and window.asked == []


@pytest.mark.parametrize('answer', [True, False])
def test_a_scan_that_cannot_be_judged_can_be_loaded_anyway(window, tmp_path, answer):
    path(tmp_path, 'zebra2026n000001.hdf', **GOOD)
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, n=3))
    path(tmp_path, 'zebra2026n000003.hdf', **dict(GOOD, omega=np.random.default_rng(2).uniform(0, 40, 12)))
    window.answer = answer
    scanAndLoad(window, tmp_path)
    assert len(window.asked) == 1 and 'zebra2026n000002.hdf' in window.asked[0] and 'zebra2026n000003.hdf' in window.asked[0]
    assert 'anyway' in window.asked[0] and window.complaints == []
    names = [d.fileName for d in window.ds]
    assert names == (['zebra2026n000001.hdf', 'zebra2026n000002.hdf', 'zebra2026n000003.hdf'] if answer else ['zebra2026n000001.hdf'])
    if answer:
        assert not window.ds[1].mask[:, PIXEL[0], PIXEL[1]].any()


def test_a_good_scan_keeps_its_wrong_frames_out_when_another_is_loaded_anyway(window, tmp_path):
    path(tmp_path, 'zebra2026n000001.hdf', **dict(GOOD, omega=omegaWith(12, f5=10.0)))
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, n=3))
    scanAndLoad(window, tmp_path)
    assert window.ds[0].mask[5].all() and len(window.ds) == 2


def test_nothing_is_loaded_if_everything_is_refused(window, tmp_path):
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, drop=('entry1/sample/UB',)))
    scanAndLoad(window, tmp_path)
    assert window.ds is None and len(window.complaints) == 1 and 'zebra2026n000002.hdf' in window.complaints[0]


def test_the_cell_of_the_sample_tab_is_not_forced_on_the_files(window, tmp_path):
    path(tmp_path, 'zebra2026n000001.hdf', **GOOD)
    window.sampleTab.setUnitCell([5.0, 5.0, 5.0, 90.0, 90.0, 90.0])
    scanAndLoad(window, tmp_path)
    np.testing.assert_allclose(window.ds[0].sample.unitCell, CELL)
    assert window.ds[0].sample.problem == ''


# --- 12, 13. the markers in the 3D viewer

def viewer(win, df):
    load(win, df)
    win.sampleTab.fileUBButton.click()
    tab = win.viewerTab
    for w in (tab.dqx, tab.dqy, tab.dqz):
        w.setValue(0.05)
    quiet(tab.rebuild)
    assert tab.viewer is not None and win.complaints == []
    return tab


def test_the_satellites_are_marked_where_the_scan_sees_them(window, tmp_path):
    tab = viewer(window, made(tmp_path, n=40, omega=-60.0 + 3.0 * np.arange(40)))
    window.sampleTab.propagation.setText('0 0 1/2')
    tab.satelliteBox.setChecked(True)
    marks = {text for _, text, kind in tab.overlayPeaks() if kind == 'satellite'}
    ub = window.ds[0].sample.UB
    expected = {' '.join('%.3g' % v for v in hkl) for hkl in Integration.visibleReflections(window.ds, ub, 'P', [[0, 0, 0.5]])
                if any(abs(v - round(v)) > 1e-6 for v in hkl)}
    assert window.complaints == [] and tab.satelliteBox.isChecked() and expected and marks == expected


def at(df, row, column, frame):
    """A crystal whose (1 0 0) is at a pixel of a frame, and whose other axes are far away."""
    q = df.rotMat[:, :, frame] @ df.q_temp[:, row, column]
    other = np.cross(q, [0.3, 0.2, 0.9])
    third = np.cross(q, other)
    UB = np.array([q, 50 * other / np.linalg.norm(other), 50 * third / np.linalg.norm(third)]).T

    class Crystal(object):
        def calculateHKLToQxQyQz(self, H, K, L):
            return UB @ np.array([H, K, L], float)
    return Crystal()


@pytest.mark.parametrize('row, column, frame, there', [(64, 128, 5, True), (12, 24, 5, True), (115, 232, 5, True), (5, 128, 5, False), (122, 128, 5, False),
                                                       (64, 10, 5, False), (64, 245, 5, False), (64, 128, 0, True), (64, 128, 11, True)])
def test_a_peak_is_predicted_where_the_panel_is_lit_and_the_scan_goes(tmp_path, row, column, frame, there):
    df = made(tmp_path)
    found = dmccore.predictedInScan(df, at(df, row, column, frame))
    assert ((1, 0, 0) in found) == there


@pytest.mark.parametrize('turned', [-1.0, -0.2, 0.0, 0.2, 1.0])
@pytest.mark.parametrize('end', [0, 11])
def test_a_peak_is_predicted_within_the_angles_of_the_scan(tmp_path, turned, end):
    # the crystal is turned by so much, and its peak is at that much larger an A3; the step is 0.5, half of it beyond the ends
    # still counts; A3 = -omega falls during the scan
    df = made(tmp_path)
    crystal = at(df, 64, 128, end)
    a = np.radians(turned)
    turn = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])

    class Turned(object):
        def calculateHKLToQxQyQz(self, H, K, L):
            return turn @ crystal.calculateHKLToQxQyQz(H, K, L)
    inside = turned < 0.25 if end == 0 else turned > -0.25
    assert ((1, 0, 0) in dmccore.predictedInScan(df, Turned())) == inside


def test_the_angles_of_the_scan_are_those_of_the_frames_that_can_be_used(tmp_path):
    # the last frame is stored with another angle, far away
    df = made(tmp_path, omega=omegaWith(12, f11=10.0))
    good = made(tmp_path, 'zebra2026n000002.hdf')
    assert (1, 0, 0) in dmccore.predictedInScan(good, at(good, 64, 128, 11))
    assert (1, 0, 0) not in dmccore.predictedInScan(df, at(good, 64, 128, 11))


def test_the_angle_of_a_wrong_frame_does_not_widen_the_scan(tmp_path):
    df = made(tmp_path, omega=omegaWith(12, f5=40.0))
    crystal = at(df, 64, 128, 0)
    a = np.radians(-20.0)                                   # its peak is at A3 = -30, between the scan and the wrong frame
    turn = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])

    class Turned(object):
        def calculateHKLToQxQyQz(self, H, K, L):
            return turn @ crystal.calculateHKLToQxQyQz(H, K, L)
    assert (1, 0, 0) in dmccore.predictedInScan(df, crystal)
    assert (1, 0, 0) not in dmccore.predictedInScan(df, Turned())


def test_a_turn_of_the_angle_does_not_matter(tmp_path):
    one, two = made(tmp_path), made(tmp_path, 'zebra2026n000002.hdf', omega=370.0 + 0.5 * np.arange(12))
    crystal = at(one, 64, 128, 5)
    assert (1, 0, 0) in dmccore.predictedInScan(one, crystal) and (1, 0, 0) in dmccore.predictedInScan(two, crystal)


def test_nothing_is_predicted_for_a_bisecting_scan(tmp_path):
    df = made(tmp_path, **BI)
    assert dmccore.predictedInScan(df, at(df, 64, 128, 5)) == {}


def test_a_number_too_large_is_refused_like_any_other_wrong_number(window):
    """Found on DMC, here on ZEBRA: "1e400 0 0" typed as a vector, a propagation vector or a
    reflection to integrate raised OverflowError out of the button (the parsers caught ValueError and ZeroDivisionError
    only: 1e400 is a Fraction but no float). It is refused with the message a mistyped number gets."""
    gui = window.gui
    for text in ('1e400 0 0', '0 -1e999 1/3'):
        with pytest.raises(ValueError, match='expected 3 numbers'):
            gui.parseVector(text)
    sample, tab = window.sampleTab, window.integrateTab
    sample.propagation.setText('1e400 0 0')
    assert sample.typedVectors() is None
    assert len(window.complaints) == 1 and 'three numbers' in window.complaints[-1], window.complaints
    sample.propagation.setText('')
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('1 1 0\n1e400 0 0')
    assert tab.reflections() is None
    assert len(window.complaints) == 2 and 'three numbers' in window.complaints[-1], window.complaints


def test_darker_makes_the_picture_darker_and_brighter_brighter(window, tmp_path):
    """Found on DMC, here on ZEBRA: "darker" pulled the top of the colour scale down, so that
    more of the picture reached the brightest colour, and "brighter" pushed it up: the picture went the other way, in
    the Detector and the Interactive tabs. "darker" raises the top of the scale now, "brighter" lowers it; the bottom
    stays."""
    gui = window.gui
    load(window, made(tmp_path, omega=omegaWith(12), **numbered(12)))
    det, tab = window.detectorTab, window.interactiveTab

    def button(widget, text):
        found = [b for b in widget.findChildren(gui.QtWidgets.QPushButton) if b.text() == text]
        assert len(found) == 1, (text, len(found))
        return found[0]
    for log in (False, True):
        det.logBox.setChecked(log)
        quiet(det._replot)
        for text, higher in (('darker', True), ('brighter', False)):
            lo, hi = det._mesh.get_clim()
            button(det, text).click()
            new = det._mesh.get_clim()
            assert abs(new[0] - lo) < 1e-3 and (new[1] > hi if higher else new[1] < hi), (text, log, (lo, hi), new)
    quiet(tab.rebuild)
    assert tab.viewer is not None
    panels = [axes for _name, axes, _setter in tab._targetPanels()]
    assert panels
    for text, higher in (('darker', True), ('brighter', False)):
        before = [tab._clim(axes) for axes in panels]
        button(tab, text).click()
        after = [tab._clim(axes) for axes in panels]
        for (lo, hi), (newLo, newHi) in zip(before, after):
            assert abs(newLo - lo) <= 1e-9 * max(abs(lo), 1) and (newHi > hi if higher else newHi < hi), (text, lo, hi, newHi)
    assert window.complaints == []
