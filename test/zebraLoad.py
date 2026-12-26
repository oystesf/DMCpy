# SPDX-License-Identifier: GPL-3.0-or-later
"""Loading a ZEBRA scan: frames, monitor, masks, counts, background, and what is said about them. Made-up files.
Numbers are compared with numpy, on the counts as they were written."""
import contextlib
import hashlib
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

from DMCpyZEBRA import DataFile, DataSet, _tools, flatPanel
from DMCpyZEBRA.gui import dmccore
from DMCpyZEBRA.zebraLoader import FrameWarning
from zebrafile import counts as patterned
from zebrafile import onDisk

D = 'entry1__ZEBRA__area_detector2__'
ROWS, COLUMNS = slice(12, 116), slice(24, 233)          # the pixels that are used


def quiet(f, *a, **k):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        return f(*a, **k)


def small(n, seed=0):
    return np.random.default_rng(seed).poisson(2.0, (n, 256, 128)).astype(np.uint32)


def path(folder, name='zebra2026n000001.hdf', **arguments):
    return onDisk(os.path.join(str(folder), name), **arguments)


def made(folder, name='zebra2026n000001.hdf', options=(), **arguments):
    return quiet(DataFile.loadDataFile, path(folder, name, **arguments), **dict(options))


def omegaWith(n, **wrong):
    omega = 10.0 + 0.5 * np.arange(n)
    for frame, value in wrong.items():
        omega[int(frame[1:])] = value
    return omega


def monitorWith(n, **wrong):
    monitor = np.full(n, 1000.0)
    for frame, value in wrong.items():
        monitor[int(frame[1:])] = value
    return {'entry1__control__Monitor': np.float32(monitor)}


BI = dict(mode='bi', omega=12.0, chi=20.0)


# --- one value per frame, whatever the file has

@pytest.mark.parametrize('arguments', [dict(), dict(BI, phi=10.0 + 0.5 * np.arange(8)), dict(BI, phi=3.0, chi=20.0 + 0.5 * np.arange(8)),
                                       dict(omega=33.0)])
def test_every_frame_has_its_angles_and_monitor(tmp_path, arguments):
    df = made(tmp_path, **arguments)
    for name in ('A3', 'phiRaw', 'chi', 'monitor'):
        assert np.shape(getattr(df, name)) == (8,), name
    assert df.rotMat.shape == (3, 3, 8) and df.mask.shape == df.countShape == (8, 128, 256) and len(df) == 8
    expected = np.broadcast_to(np.float32(arguments.get('omega', 10.0 + 0.5 * np.arange(8))), 8)
    np.testing.assert_allclose(df.A3, -expected)


def test_a_bisecting_scan_has_each_angle_in_its_place(tmp_path):
    df = made(tmp_path, mode='bi', omega=12.0, chi=20.0, phi=40.0 + 0.5 * np.arange(8))
    np.testing.assert_allclose(df.phiRaw, 40.0 + 0.5 * np.arange(8), rtol=1e-6)
    np.testing.assert_allclose(df.chi, 20.0)
    np.testing.assert_allclose(df.A3, -12.0)


@pytest.mark.parametrize('a, b, expected', [([3, 5], [4, 1], [-1, 4]), ([4000000000, 0], [1, 4000000000], [3999999999, -4000000000]),
                                            ([0], [2 ** 31 - 1], [-(2 ** 31 - 1)])])
def test_a_difference_of_counts_is_right_however_large_they_are(a, b, expected):
    got = DataFile.difference(np.array(a, np.uint32), np.array(b, np.uint32))
    assert got.dtype.kind == 'i' and got.tolist() == expected


def test_a_stopped_scan_is_loaded_with_the_frames_it_has(tmp_path):
    p = path(tmp_path, n=9, **{D + 'data': small(8)})
    with pytest.warns(FrameWarning, match='stopped'):
        df = DataFile.loadDataFile(p)
    assert len(df) == 8 and df.A3.shape == df.monitor.shape == (8,) and df.rotMat.shape == (3, 3, 8)
    np.testing.assert_allclose(df.A3, -(10.0 + 0.5 * np.arange(8)))
    np.testing.assert_array_equal(df.counts, small(8).swapaxes(1, 2))
    assert 'stopped' in df.remark and not df.mask[:, 64, 128].any()


@pytest.mark.parametrize('what', ['monitor', 'A3', 'mask', 'rotMat'])
@pytest.mark.parametrize('function', ['binData3D', 'cut1D', 'cutQPlane'])
def test_a_list_that_is_too_short_stops_before_the_compiled_code_reads_beyond_it(tmp_path, what, function):
    df = made(tmp_path)
    if what == 'monitor':
        df.monitor = df.monitor[:5]
    elif what == 'A3':
        df.A3 = df.A3[:5]
    elif what == 'mask':
        df.mask = df.mask[:5]
    else:
        df.rotMat = df.rotMat[:, :, :5]
    ds = DataSet.DataSet([df])
    o = np.zeros(3)
    call = {'binData3D': lambda: ds.binData3D(0.05, 0.05, 0.05, rlu=False), 'cut1D': lambda: ds.cut1D(o, o + [1.0, 0, 0], rlu=False),
            'cutQPlane': lambda: ds.cutQPlane([o, o + [1.0, 0, 0], o + [0, 1.0, 0]], 0.1, dQx=0.05, dQy=0.05, rlu=False)}[function]
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*(5|has)'):
        quiet(call)


# --- frames that are left out

def test_a_frame_with_a_wrong_angle_is_named_and_left_out(tmp_path):
    p = path(tmp_path, n=12, omega=omegaWith(12, f5=10.0))
    with pytest.warns(FrameWarning, match='frame 5: omega is stored as 10.000'):
        df = DataFile.loadDataFile(p)
    assert df.mask[5].all() and not df.mask[[f for f in range(12) if f != 5]][:, 64, 128].any()
    assert 'frame 5' in df.remark
    assert quiet(DataFile.loadDataFile, p, useBadFrames=True).mask[5, 64, 128] == False


@pytest.mark.parametrize('value', [0.0, -5.0, np.nan, np.inf])
def test_a_monitor_that_cannot_be_divided_by_leaves_only_its_frame_out(tmp_path, value):
    df = made(tmp_path, n=12, **monitorWith(12, f7=value))
    assert df.mask[7].all() and not df.mask[[f for f in range(12) if f != 7]][:, 64, 128].any()
    others = [f for f in range(12) if f != 7]
    np.testing.assert_allclose(df.monitor[others], 1000.0)          # not replaced by ones
    # and it is left out even if wrong frames are asked for
    assert made(tmp_path, n=12, options={'useBadFrames': True}, **monitorWith(12, f7=value)).mask[7].all()


def binned(df, size, frames, rows=ROWS, columns=COLUMNS, rlu=False):
    """What binData3D has to give for some frames, with numpy's histogram on the positions."""
    edges = None
    I, bins, E = quiet(DataSet.DataSet([df]).binData3D, size, size, size, rlu=rlu)
    edges = [bins[0][:, 0, 0], bins[1][0, :, 0], bins[2][0, 0, :]]
    total, monitor = 0, 0
    for f in frames:
        q = np.einsum('ij,jkl->ikl', df.rotMat[:, :, f], df.q_temp)[:, rows, columns].reshape(3, -1).T
        total = total + np.histogramdd(q, edges, weights=df.counts[f][rows, columns].ravel().astype(float))[0]
        monitor = monitor + np.histogramdd(q, edges, weights=np.full(len(q), float(df.monitor[f])))[0]
    return I, np.where(monitor > 0, total / np.where(monitor > 0, monitor, 1), np.nan)


def alike(I, expected):
    # a pixel on an edge may fall to either side
    both = np.isfinite(I) & np.isfinite(expected)
    assert (np.isfinite(I) != np.isfinite(expected)).mean() < 1e-3
    assert (~np.isclose(I[both], expected[both], rtol=1e-4, atol=1e-9)).mean() < 5e-3
    assert both.sum() > 1000


@pytest.mark.parametrize('wrong', ['angle', 'zero monitor', 'nan monitor', 'none'])
def test_the_volume_is_that_of_the_frames_that_can_be_used(tmp_path, wrong):
    arguments = {'angle': dict(omega=omegaWith(12, f5=10.0)), 'zero monitor': monitorWith(12, f5=0.0), 'nan monitor': monitorWith(12, f5=np.nan),
                 'none': {}}[wrong]
    df = made(tmp_path, n=12, **dict(arguments, **{D + 'data': small(12)}))
    frames = [f for f in range(12) if wrong == 'none' or f != 5]
    alike(*binned(df, 0.04, frames))


@pytest.mark.parametrize('arguments', [dict(n=4), dict(n=12, omega=np.random.default_rng(1).uniform(0, 30, 12))])
def test_a_scan_whose_frames_cannot_be_judged_is_refused_with_the_reason(tmp_path, arguments):
    p = path(tmp_path, **arguments)
    with pytest.raises(ValueError, match='no frame.*(few|judged).*useBadFrames'):
        quiet(DataFile.loadDataFile, p)
    df = quiet(DataFile.loadDataFile, p, useBadFrames=True)
    assert not df.mask[:, 64, 128].any()


def test_a_scan_without_any_monitor_is_refused(tmp_path):
    p = path(tmp_path, n=8, **{'entry1__control__Monitor': np.zeros(8, np.float32)})
    with pytest.raises(ValueError, match='no frame.*monitor'):
        quiet(DataFile.loadDataFile, p, useBadFrames=True)


# --- the edge of the panel

def test_the_edge_of_the_panel_is_left_out(tmp_path):
    inside = np.zeros((128, 256), bool)
    inside[ROWS, COLUMNS] = True
    df = made(tmp_path)
    for f in range(8):
        np.testing.assert_array_equal(df.mask[f], ~inside)
    assert not made(tmp_path, options={'edges': False}).mask.any()


@pytest.mark.parametrize('do', ['generateMask', 'generateMask all', 'data set', 'height', 'zero', 'arm', 'add', 'function'])
def test_what_is_left_out_stays_left_out(tmp_path, do):
    df = made(tmp_path, n=12, omega=omegaWith(12, f5=10.0))
    before = df.mask.copy()
    if do == 'generateMask':
        df.generateMask(maskingFunction=None)
    elif do == 'generateMask all':
        df.generateMask(maxAngle=1000.0)
    elif do == 'data set':
        DataSet.DataSet([df]).generateMask(maxAngle=1000.0)
    elif do == 'add':
        df.generateMask(maxAngle=1000.0, replace=False)
    elif do == 'height':
        df.sampleOffsetZ = 0.002
    elif do == 'zero':
        df.twoThetaOffset = 0.3
    elif do == 'arm':
        df.twoThetaPosition = 30.0
    else:
        df.generateMask(maskingFunction=lambda phi: np.abs(phi) > 20.0)
        assert (df.mask & ~before).any()
        assert (df.mask | before == df.mask).all()
        return
    np.testing.assert_array_equal(df.mask, before)


def test_a_height_at_loading_keeps_the_masks(tmp_path):
    df = made(tmp_path, n=12, omega=omegaWith(12, f5=10.0), options={'sampleOffsetZ': 0.002})
    assert df.mask[5].all() and df.mask[0, 0, 0] and not df.mask[0, 64, 128] and df.sampleOffsetZ == 0.002


# --- counts

def compressed(folder, name='zebra2026n000009.hdf', n=8):
    """As the real files: one chunk per frame, gzip."""
    p = path(folder, name, n=n)
    with h5py.File(p, 'r+') as f:
        del f['entry1/area_detector2/data'], f['entry1/ZEBRA/area_detector2/data']
        f.create_dataset('entry1/ZEBRA/area_detector2/data', data=patterned(n), chunks=(1, 256, 128), compression='gzip')
        f['entry1/area_detector2/data'] = h5py.SoftLink('/entry1/ZEBRA/area_detector2/data')
    return p


@pytest.mark.parametrize('kind', ['plain', 'compressed'])
def test_every_pixel_of_every_frame_is_where_it_belongs(tmp_path, kind):
    p = path(tmp_path) if kind == 'plain' else compressed(tmp_path)
    df = quiet(DataFile.loadDataFile, p)
    f, r, c = np.ogrid[:8, :128, :256]
    np.testing.assert_array_equal(df.counts, f * 100000 + c * 200 + r)


SLICES = [slice(None), slice(2, 5), slice(5, 2, -1), slice(0, 8, 3), 3, -1, [1, 4, 6], np.array([7, 0]), np.arange(8) % 2 == 0, slice(3, 3)]


@pytest.mark.parametrize('number', range(len(SLICES)))
def test_a_slice_is_the_same_as_the_slice_of_all(tmp_path, number):
    sl = SLICES[number]
    df = made(tmp_path)
    everything = patterned(8).swapaxes(1, 2)
    np.testing.assert_array_equal(df.countsSliced(sl), everything[sl])
    df.clearCache()
    np.testing.assert_array_equal(df.countsSliced(sl), everything[sl])
    np.testing.assert_allclose(df.intensitySliced(sl), everything[sl])
    np.testing.assert_allclose(df.intensity[sl], everything[sl])


@pytest.mark.parametrize('sl', [slice(None), slice(2, 5), slice(0, 8, 3)])
def test_a_slice_of_Q_is_the_same_as_the_slice_of_all(tmp_path, sl):
    df = made(tmp_path)
    everything = np.einsum('ijf,jkl->ifkl', df.rotMat, df.q_temp)
    np.testing.assert_allclose(df.q[sl], everything[:, sl], atol=1e-12)


def test_a_file_that_changed_after_it_was_loaded_is_not_read(tmp_path):
    df = made(tmp_path, n=8)
    path(tmp_path, n=8, **{D + 'data': small(8)})
    with pytest.raises(ValueError, match='changed since it was loaded'):
        df.counts


def test_counts_of_another_shape_than_the_header_said_are_refused(tmp_path, monkeypatch):
    df = made(tmp_path, n=8)
    monkeypatch.setattr(DataFile, 'readCounts', lambda *a, **k: np.zeros((8, 128, 256), np.uint32))
    with pytest.raises(ValueError, match='shape'):
        df.counts


def test_a_copy_of_a_data_file_is_the_same(tmp_path):
    df = made(tmp_path, n=12, omega=omegaWith(12, f5=10.0), **{D + 'data': small(12)})
    again = quiet(DataFile.loadDataFile, df)
    assert again.countShape == df.countShape and len(again) == 12
    np.testing.assert_array_equal(again.counts, df.counts)
    np.testing.assert_array_equal(again.mask, df.mask)
    np.testing.assert_allclose(again.q[0:2], df.q[0:2])
    np.testing.assert_allclose(again.pixelPosition, df.pixelPosition)


# --- background

def fingerprint(*files):
    return [hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files]


def two(folder, n=8, monitor=None):
    a = path(folder, 'zebra2026n000001.hdf', n=n, **{D + 'data': small(n, 1)})
    b = path(folder, 'zebra2026n000002.hdf', n=n, **dict({D + 'data': small(n, 2)}, **({} if monitor is None else
             {'entry1__control__Monitor': np.full(n, monitor, np.float32)})))
    return a, b, quiet(DataFile.loadDataFile, a), quiet(DataFile.loadDataFile, b)


def test_another_scan_is_subtracted_frame_by_frame_and_may_go_below_zero(tmp_path):
    a, b, fg, bg = two(tmp_path, monitor=1000.0)
    before = fingerprint(a, b)
    np.testing.assert_array_equal(fg.counts, small(8, 1).swapaxes(1, 2))        # read once before, and kept
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    scale = (np.asarray(fg.monitor, float) / np.asarray(bg.monitor, float))[:, None, None]     # step by step (DMC)
    expected = small(8, 1).swapaxes(1, 2).astype(int) - scale * small(8, 2).swapaxes(1, 2).astype(int)
    assert (expected < 0).any()
    np.testing.assert_allclose(fg.counts, expected, atol=1e-9)
    np.testing.assert_allclose(fg.countsSliced(slice(2, 5)), expected[2:5], atol=1e-9)
    np.testing.assert_allclose(fg.intensitySliced(3), expected[3])
    fg.clearCache()
    np.testing.assert_allclose(fg.counts, expected, atol=1e-9)
    assert fingerprint(a, b) == before
    # once more takes it off the file again, not off the difference
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    np.testing.assert_allclose(fg.counts, expected, atol=1e-9)


def test_the_volume_is_that_of_the_difference(tmp_path):
    a, b, fg, bg = two(tmp_path, monitor=1000.0)
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    I, expected = binned(fg, 0.04, range(8))
    alike(I, expected)
    assert np.nanmin(I) < 0


def test_a_background_of_other_frames_is_refused_and_nothing_is_changed(tmp_path):
    a, b, fg, _ = two(tmp_path)
    other = made(tmp_path, 'zebra2026n000003.hdf', n=9, **{D + 'data': small(9, 3)})
    with pytest.raises(ValueError, match='zebra2026n000003.hdf.*9.*zebra2026n000001.hdf.*8'):
        DataSet.DataSet([fg]).directSubtractDS(DataSet.DataSet([other]))
    np.testing.assert_array_equal(fg.counts, small(8, 1).swapaxes(1, 2))


def test_two_lists_of_other_length_are_refused(tmp_path):
    a, b, fg, bg = two(tmp_path)
    with pytest.raises(ValueError, match='2 data files but only 1 background'):
        DataSet.DataSet([fg, bg]).directSubtractDS(DataSet.DataSet([bg]))


def test_the_mean_of_some_frames_is_subtracted_by_their_monitor(tmp_path):
    n = 12
    monitor = 1000.0 + 10.0 * np.arange(n)
    df = made(tmp_path, n=n, omega=omegaWith(n, f3=10.0), **{D + 'data': small(n, 4), 'entry1__control__Monitor': np.float32(monitor)})
    raw = small(n, 4).swapaxes(1, 2).astype(float)
    ds = DataSet.DataSet([df])
    for _ in range(2):                                      # the second call replaces the first
        quiet(ds.subtractBkgRange, 2, 6)
        use = [2, 4, 5]                                     # frame 3 has a wrong angle
        expected = raw - raw[use].sum(axis=0)[np.newaxis] / monitor[use].sum() * monitor[:, np.newaxis, np.newaxis]
        np.testing.assert_allclose(df.counts, expected, atol=2e-4)
        np.testing.assert_allclose(df.countsSliced(slice(7, 9)), expected[7:9], atol=2e-4)


def test_a_range_without_a_usable_frame_is_refused(tmp_path):
    df = made(tmp_path, n=12, omega=omegaWith(12, f3=10.0))
    with pytest.raises(ValueError, match='no usable frame'):
        DataSet.DataSet([df]).subtractBkgRange(3, 4)


@pytest.mark.parametrize('arguments', [dict(saveToFile=True), dict(saveToFile=True, saveToNewFile='new.hdf')])
@pytest.mark.parametrize('function', ['directSubtractDS', 'subtractBkgRange'])
def test_a_background_is_never_written_into_the_files(tmp_path, function, arguments):
    a, b, fg, bg = two(tmp_path, monitor=1000.0)
    before, names = fingerprint(a, b), sorted(os.listdir(str(tmp_path)))
    ds = DataSet.DataSet([fg])
    with pytest.raises(ValueError, match='raw data'):
        ds.directSubtractDS(DataSet.DataSet([bg]), **arguments) if function == 'directSubtractDS' else ds.subtractBkgRange(0, 3, **arguments)
    assert fingerprint(a, b) == before and sorted(os.listdir(str(tmp_path))) == names
    np.testing.assert_array_equal(fg.counts, small(8, 1).swapaxes(1, 2))


# --- what would be DMC's

def test_saving_is_refused(tmp_path):
    df = made(tmp_path)
    target = os.path.join(str(tmp_path), 'saved.hdf')
    with pytest.raises(ValueError, match='ZEBRA'):
        df.save(target)
    assert not os.path.exists(target)


def test_merging_files_is_refused(tmp_path):
    a = path(tmp_path, 'zebra2026n000001.hdf')
    with pytest.raises(ValueError, match='ZEBRA'):
        _tools.merge([a, a], 'merged.hdf', directory=str(tmp_path))


def test_numpy_s_removed_names_are_not_used():
    top = os.path.dirname(DataFile.__file__)
    found = []
    for folder, _, names in os.walk(top):
        for name in names:
            if name.endswith('.py') and 'np.string_' in open(os.path.join(folder, name), encoding='utf8').read():
                found.append(name)
    assert found == []


def test_lists_of_numbers_are_of_zebra_files():
    files = _tools.fileListGenerator('1-2,7', 'data', 2026)
    assert [os.path.basename(f) for f in files] == ['zebra2026n000001.hdf', 'zebra2026n000002.hdf', 'zebra2026n000007.hdf']
    assert os.path.basename(_tools.fileListGenerator('3', 'data', 2026, instrument='dmc')[0]) == 'dmc2026n000003.hdf'
    assert _tools.numberStringGenerator(files) == (2026, '1,2,7')


def test_the_gui_keeps_its_things_apart_from_those_of_DMC(monkeypatch):
    monkeypatch.delenv('DMCGUI_CACHE')
    assert 'zebragui' in dmccore.cachePath('somewhere').replace('\\', '/').split('/')
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    assert 'ZEBRA' in dmc_gui.APP_NAME and dmc_gui.CONFIG_NAME.startswith('zebra')


# --- what is said

def test_loading_says_that_the_geometry_is_unverified_and_the_efficiency_not_corrected(tmp_path):
    p = path(tmp_path)
    with pytest.warns(flatPanel.UnverifiedGeometry, match='UNVERIFIED.*not corrected for.*efficiency'):
        df = DataFile.loadDataFile(p)
    assert 'UNVERIFIED' in df.status and 'efficiency' in df.status


@pytest.fixture
def window(monkeypatch):
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    complaints, notes = [], []
    monkeypatch.setattr(dmc_gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(dmc_gui, 'noteBox', lambda parent, title, text: notes.append(text))
    win = dmc_gui.MainWindow('')
    win.complaints, win.notes, win.app, win.gui = complaints, notes, app, dmc_gui
    yield win
    win.filesTab.shutdown()
    win.close()


def test_what_is_wrong_with_the_frames_pops_up_once(window, tmp_path):
    good = made(tmp_path, 'zebra2026n000001.hdf', n=12)
    wrong = made(tmp_path, 'zebra2026n000002.hdf', n=12, omega=omegaWith(12, f5=10.0))
    stopped = made(tmp_path, 'zebra2026n000003.hdf', n=9, **{D + 'data': small(8)})
    quiet(window._dataLoaded, DataSet.DataSet([good, wrong, stopped]))
    assert len(window.notes) == 1 and window.complaints == []
    text = window.notes[0]
    assert 'zebra2026n000002.hdf' in text and 'frame 5' in text and 'zebra2026n000003.hdf' in text and 'stopped' in text
    assert 'zebra2026n000001.hdf' not in text and str(tmp_path) not in text
    assert len(window.ds) == 3


def test_nothing_pops_up_for_a_scan_that_is_fine(window, tmp_path):
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path, n=12)]))
    assert window.notes == [] and window.complaints == []


def test_many_files_do_not_make_an_endless_box(window, tmp_path):
    files = [made(tmp_path, 'zebra2026n%06d.hdf' % i, n=12, omega=omegaWith(12, f5=10.0)) for i in range(1, 16)]
    quiet(window._dataLoaded, DataSet.DataSet(files))
    assert len(window.notes) == 1 and len(window.notes[0].splitlines()) < 16 and 'more' in window.notes[0]


def test_the_window_always_says_what_the_numbers_are(window, tmp_path):
    labels = [w.text() for w in window.statusBar().findChildren(window.gui.QtWidgets.QLabel)]
    assert any('UNVERIFIED' in t and 'efficiency' in t for t in labels)
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path, n=12, omega=omegaWith(12, f5=10.0))]))
    text = window.sampleTab.report.toPlainText()
    assert 'UNVERIFIED' in text and 'efficiency' in text and 'frame 5' in text


def test_a_figure_says_it_too(window, tmp_path):
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path)]))
    quiet(window.viewerTab.rebuild)
    window.cut1DTab.canvas.draw()
    for figure in (window.detectorTab.canvas.figure, window.cut1DTab.canvas.figure, window.viewerTab.viewer.figure):
        said = [t.get_text() for t in figure.texts if 'UNVERIFIED' in t.get_text() and 'efficiency' in t.get_text()]
        assert len(said) == 1
    window.viewerTab.discard()


def test_an_export_says_it_too(window, tmp_path):
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path)]))
    info = window.provenance()
    assert 'UNVERIFIED' in info['geometry'] and 'not corrected' in info['efficiency']
    info = window.provenance(remark='x')
    assert info['remark'] == 'x'
