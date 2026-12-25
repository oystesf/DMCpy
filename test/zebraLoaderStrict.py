"""Files and scans that must not be accepted as they are, and what is said about them.

Among them the cases a review of the loader found, and mistakes an earlier suite did not notice.
"""
import io
import os
import re
import warnings

import h5py
import numpy as np
import pytest

import DMCpyZEBRA.zebraLoader as loader
from DMCpyZEBRA.zebraLoader import FrameWarning, ZebraFileError, load
from zebrafile import changed, counts, zebraFile

D = 'entry1/ZEBRA/area_detector2/'
WAVELENGTH = 'entry1/ZEBRA/monochromator/wavelength'
SAMPLE = 'entry1/sample/'
MONITOR, TIME = 'entry1/control/Monitor', 'entry1/control/time'
ONE_VALUE = [WAVELENGTH, D + 'distance', D + 'polar_angle', D + 'tilt_angle', D + 'x_pixel_size', D + 'y_pixel_size',
             D + 'x_pixel_offset', D + 'y_pixel_offset', SAMPLE + 'h', SAMPLE + 'k', SAMPLE + 'l']
NUMBERS = ONE_VALUE + [D + 'x', D + 'y', SAMPLE + 'UB', SAMPLE + 'cell', MONITOR, TIME, SAMPLE + 'rotation_angle', SAMPLE + 'phi', SAMPLE + 'chi']


def quiet(source):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FrameWarning)
        return load(source)


def axis(n=20, start=10.0, step=0.5):
    return start + step * np.arange(n)


def with_(key, value, **arguments):
    return zebraFile(**dict(arguments, **{key.replace('/', '__'): value}))


def refused(key, source):
    with pytest.raises(ZebraFileError, match=re.escape(key)):
        quiet(source)


# --- A: values that are not what they must be

@pytest.mark.parametrize('key', [SAMPLE + 'UB', SAMPLE + 'cell', D + 'x', D + 'y', TIME])
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_values_that_are_not_numbers(key, bad):
    length = {'UB': 9, 'cell': 6, 'x': 256, 'y': 128, 'time': 8}[key.split('/')[-1]]
    v = 10.0 + np.arange(length)
    v[1] = bad
    refused(key, with_(key, v))


@pytest.mark.parametrize('key', ONE_VALUE)
@pytest.mark.parametrize('length', [2, 7, 9])
def test_a_list_of_equal_values_is_not_one_value(key, length):
    refused(key, with_(key, np.full(length, 5.0)))


@pytest.mark.parametrize('key', [WAVELENGTH, D + 'distance', D + 'polar_angle', D + 'tilt_angle', D + 'x_pixel_size',
                                 D + 'y_pixel_size'])
def test_a_value_per_frame_that_stays_the_same_is_right(key):
    quiet(with_(key, np.full(8, {'polar_angle': 24.0, 'tilt_angle': 13.0}.get(key.split('/')[-1], 5.0))))


TOLERANCE = {WAVELENGTH: 5e-4, D + 'distance': 0.02, D + 'polar_angle': 0.02, D + 'tilt_angle': 0.02,
             D + 'x_pixel_size': 1e-4, D + 'y_pixel_size': 1e-4}


@pytest.mark.parametrize('key', sorted(TOLERANCE))
@pytest.mark.parametrize('where', [0, 3, 7])
def test_a_change_of_one_frame_beyond_the_tolerance(key, where):
    v = np.full(8, 5.0)
    v[where] += 2.5 * TOLERANCE[key]
    refused(key, with_(key, v))


@pytest.mark.parametrize('key', sorted(TOLERANCE))
def test_a_slow_drift_beyond_the_tolerance(key):
    refused(key, with_(key, np.linspace(5.0, 5.0 + 3 * TOLERANCE[key], 8)))


@pytest.mark.parametrize('key', sorted(TOLERANCE))
def test_noise_within_the_tolerance_is_right(key):
    v = 5.0 + 0.2 * TOLERANCE[key] * np.array([0, 1, 0, -1, 1, 0, -1, 0.0])
    quiet(with_(key, v))


@pytest.mark.parametrize('key', [SAMPLE + 'h', SAMPLE + 'k', SAMPLE + 'l'])
def test_hkl_does_not_change_at_all(key):
    v = np.full(8, 1.0)
    v[5] += 1e-4
    refused(key, with_(key, v))


@pytest.mark.parametrize('length', [1, 8])
def test_a_stored_hkl_that_is_not_a_number_does_not_refuse_the_file(length):
    """61 real ZEBRA files store h, k and l as NaN (the hkl NICOS was asked to drive to; the scan
    had none), and the loader refused every one of them, although the package does not use that hkl. A file whose h, k
    and l are NaN, as one value or one per point, loads as the same file with numbers there, its hkl NaN."""
    plain = quiet(zebraFile())
    s = quiet(zebraFile(**dict(((SAMPLE + a).replace('/', '__'), np.full(length, np.nan)) for a in 'hkl')))
    assert np.isnan(s.hkl).all() and len(s.hkl) == 3
    np.testing.assert_array_equal(s.counts(), plain.counts())
    np.testing.assert_allclose(s.UB, plain.UB)
    np.testing.assert_allclose(s.omega, plain.omega)


@pytest.mark.parametrize('key', [SAMPLE + 'h', SAMPLE + 'k', SAMPLE + 'l'])
def test_a_stored_hkl_that_is_a_number_in_some_points_and_not_in_others_is_refused(key):
    v = np.full(8, 1.0)
    v[3] = np.nan
    refused(key, with_(key, v))


@pytest.mark.parametrize('value', [np.array([1.178 + 0.5j]), np.array([b'1.178']), np.array(['1.178'.encode()], dtype='S6')])
def test_text_and_complex_numbers_are_not_taken(value):
    refused(WAVELENGTH, with_(WAVELENGTH, value))


@pytest.mark.parametrize('key', NUMBERS)
def test_every_key_with_numbers_refuses_text(key):
    length = {'UB': 9, 'cell': 6, 'x': 256, 'y': 128, 'Monitor': 8, 'time': 8, 'rotation_angle': 8, 'phi': 8, 'chi': 8}.get(key.split('/')[-1], 1)
    refused(key, with_(key, np.array([b'1'] * length)))


@pytest.mark.parametrize('key', NUMBERS)
def test_every_key_with_numbers_refuses_compound_values(key):
    refused(key, with_(key, np.zeros(1, dtype=[('a', 'f4'), ('b', 'f4')])))


@pytest.mark.parametrize('values', [np.array(['a'] * 8, dtype='S1'), np.zeros((8, 256, 128), dtype=complex), np.zeros((8, 256, 128), dtype='f4')])
def test_counts_that_are_not_whole_numbers(values):
    refused(D + 'data', with_(D + 'data', values))


@pytest.mark.parametrize('key,shape', [(D + 'x', (16, 16)), (MONITOR, (2, 4)), (SAMPLE + 'rotation_angle', (4, 2)),
                                       (SAMPLE + 'UB', (3, 3)), (SAMPLE + 'cell', (2, 3)), (D + 'distance', (1, 1)),
                                       (TIME, (8, 1)), (D + 'data', (1, 8, 256, 128))])
def test_shapes_are_not_flattened(key, shape):
    refused(key, with_(key, np.ones(shape)))


@pytest.mark.parametrize('key,length', [(D + 'x', 255), (D + 'x', 128), (D + 'y', 129), (SAMPLE + 'UB', 8),
                                        (SAMPLE + 'UB', 10), (SAMPLE + 'cell', 5), (SAMPLE + 'cell', 7)])
def test_lengths_of_the_lists(key, length):
    refused(key, with_(key, np.linspace(1, 2, length)))


@pytest.mark.parametrize('key', [SAMPLE + 'phi', SAMPLE + 'chi', TIME, D + 'x', D + 'y', SAMPLE + 'h', SAMPLE + 'cell'])
def test_keys_that_are_missing(key):
    refused(key, zebraFile(drop=[key]))


def test_lists_that_are_empty():
    refused(D + 'distance', with_(D + 'distance', np.zeros(0)))
    refused(SAMPLE + 'UB', with_(SAMPLE + 'UB', np.zeros(0)))


@pytest.mark.parametrize('key', [WAVELENGTH, D + 'distance', D + 'x_pixel_size'])
@pytest.mark.parametrize('value', [0.0, -1.0, np.nan, np.inf])
def test_a_length_must_be_positive_in_every_frame(key, value):
    v = np.full(8, 5.0)
    v[6] = value
    refused(key, with_(key, v))


def test_nan_in_phi_or_chi():
    for key in ('phi', 'chi'):
        v = np.zeros(8)
        v[3] = np.nan
        refused(SAMPLE + key, with_(SAMPLE + key, v))


@pytest.mark.parametrize('mode', [['nb', 'bi'], ['nb', 'nb'], 'NB', 'nbx', 'n', 'bi nb'])
def test_the_mode_is_one_of_two_words(mode):
    refused('mode', with_('entry1/zebra_mode', np.array([m.encode() for m in ([mode] if isinstance(mode, str) else mode)])))


UNITS = [(D + 'distance', 'm'), (D + 'distance', 'cm'), (D + 'polar_angle', 'rad'), (D + 'tilt_angle', 'rad'),
         (WAVELENGTH, 'nm'), (D + 'x_pixel_size', 'm'), (SAMPLE + 'rotation_angle', 'rad'), (SAMPLE + 'phi', 'radian'),
         (SAMPLE + 'chi', 'rad'), (D + 'y_pixel_size', 'cm')]


@pytest.mark.parametrize('key,unit', UNITS)
@pytest.mark.parametrize('kind', [str, bytes, np.bytes_])
def test_a_unit_that_is_not_the_one_expected(key, unit, kind):
    refused(key, zebraFile(units={key: unit if kind is str else kind(unit.encode()) if kind is bytes else np.bytes_(unit)}))


@pytest.mark.parametrize('key,unit', [(D + 'distance', 'mm'), (D + 'polar_angle', 'degree'), (D + 'tilt_angle', 'deg'),
                                      (WAVELENGTH, 'A'), (WAVELENGTH, 'Angstrom'), (SAMPLE + 'rotation_angle', 'deg'),
                                      (D + 'x_pixel_size', 'mm'), (D + 'distance', np.bytes_('mm'))])
def test_the_units_of_the_files_are_taken(key, unit):
    quiet(zebraFile(units={key: unit}))


# --- B: everything that cannot be read says so, with the key and the file

@pytest.mark.parametrize('key', [WAVELENGTH, D + 'distance', D + 'data', D + 'x', MONITOR, SAMPLE + 'rotation_angle', SAMPLE + 'UB'])
@pytest.mark.parametrize('what', ['group', 'empty', 'dangling', 'looping'])
def test_what_cannot_be_read_names_the_key(key, what):
    def change(f):
        if key in f:
            del f[key]
        if what == 'group':
            f.create_group(key)
        elif what == 'empty':
            f[key] = h5py.Empty('f')
        elif what == 'dangling':
            f[key] = h5py.SoftLink('/entry1/nowhere')
        else:
            f[key] = h5py.SoftLink('/' + key)
    refused(key, changed(change))


@pytest.mark.parametrize('key', ['entry1/title', 'entry1/start_time', 'entry1/sample/name', 'entry1/sample/temperature', 'entry1/zebra_mode'])
@pytest.mark.parametrize('what', ['group', 'empty', 'no value'])
def test_texts_and_the_log_that_cannot_be_read_name_the_key(key, what):
    def change(f):
        del f[key]
        if what == 'group':
            f.create_group(key)
        elif what == 'empty':
            f[key] = h5py.Empty('f' if 'temperature' in key else 'S5')
        else:
            f.create_dataset(key, shape=(0,), dtype='f4' if 'temperature' in key else 'S5')
    if what == 'no value' and 'temperature' in key:
        quiet(changed(change))      # a log without entries is a log
    else:
        refused(key, changed(change))


def test_a_temperature_log_that_is_text():
    refused('temperature', with_('entry1/sample/temperature', np.array([b'a', b'b'])))


def test_the_file_is_named_when_it_cannot_be_read():
    source = zebraFile(drop=[SAMPLE + 'UB'])
    source.name = 'some/file.hdf'
    with pytest.raises(ZebraFileError, match='file.hdf'):
        load(source)


def test_a_missing_path_is_the_same_as_before():
    with pytest.raises(FileNotFoundError):
        load(os.path.join('a', 'missing', 'file.hdf'))


def test_damaged_counts_do_not_stop_the_file_from_being_read_but_name_the_file():
    at = {}

    def change(f):
        del f[D + 'data']
        d = f.create_dataset(D + 'data', shape=(8, 256, 128), dtype='u4', chunks=(1, 256, 128), fletcher32=True)
        d[...] = counts(8)
        f.flush()
        at['offset'] = d.id.get_chunk_info(3).byte_offset
    raw = bytearray(changed(change).getvalue())
    raw[at['offset'] + 100] ^= 0x5A
    broken = io.BytesIO(bytes(raw))
    broken.name = 'damaged.hdf'
    s = quiet(broken)
    np.testing.assert_array_equal(s.counts(slice(0, 3)), counts(8)[:3].transpose(0, 2, 1))
    with pytest.raises(ZebraFileError, match='damaged.hdf.*counts'):
        s.counts(3)


# --- C: sizes are looked at before anything is read

def monster(n, dtype='f4'):
    def change(f):
        for key in (MONITOR, SAMPLE + 'temperature'):
            del f[key]
        f.create_dataset(MONITOR, shape=(n,), dtype=dtype, chunks=(1024,))
        f.create_dataset(SAMPLE + 'temperature', shape=(n,), dtype=dtype, chunks=(1024,))
    return changed(change)


def test_a_list_that_claims_to_be_huge_is_refused_before_it_is_read(monkeypatch):
    real = h5py.Dataset.__getitem__
    sizes = []

    def spy(self, *args, **kwargs):
        sizes.append(self.size)
        return real(self, *args, **kwargs) if self.size < 10 ** 7 else np.zeros(1)
    monkeypatch.setattr(h5py.Dataset, '__getitem__', spy)
    source = monster(10 ** 9)
    refused(MONITOR, source)
    assert max(sizes) < 10 ** 7


def test_a_temperature_log_that_claims_to_be_huge_is_refused(monkeypatch):
    real = h5py.Dataset.__getitem__
    sizes = []

    def spy(self, *a, **k):
        sizes.append(self.size)
        return real(self, *a, **k) if self.size < 10 ** 7 else np.zeros(1)
    monkeypatch.setattr(h5py.Dataset, '__getitem__', spy)

    def change(f):
        del f[SAMPLE + 'temperature']
        f.create_dataset(SAMPLE + 'temperature', shape=(10 ** 8,), dtype='f4', chunks=(1024,))
    refused('temperature', changed(change))
    assert max(sizes) < 10 ** 7


def test_a_scan_of_more_frames_than_any_scan_has_is_refused():
    def change(f):
        del f[D + 'data']
        f.create_dataset(D + 'data', shape=(10 ** 8, 256, 128), dtype='u4', chunks=(1, 256, 128))
    refused(D + 'data', changed(change))


def test_a_list_of_the_frames_of_a_huge_scan_is_not_made():
    def change(f):
        del f[D + 'data']
        f.create_dataset(D + 'data', shape=(10 ** 6, 256, 128), dtype='u4', chunks=(1, 256, 128))
    refused('data', changed(change))


def test_counts_are_not_read_by_load(monkeypatch):
    real = h5py.Dataset.__getitem__
    read = []
    monkeypatch.setattr(h5py.Dataset, '__getitem__', lambda self, *a, **k: (read.append(self.name), real(self, *a, **k))[1])
    quiet(zebraFile())
    assert '/' + D + 'data' not in read


def test_the_file_is_opened_read_only_and_closed(monkeypatch):
    opened = []
    real = h5py.File
    source = zebraFile()

    def spy(*a, **k):
        f = real(*a, **k)
        opened.append((a[1:] + tuple(k.get('mode', ())), f))
        return f
    monkeypatch.setattr(loader.h5py, 'File', spy)
    s = quiet(source)
    s.counts(slice(0, 2))
    assert len(opened) == 2 and all(mode == ('r',) for mode, _ in opened)
    assert all(not f for _, f in opened)


# --- D: the frame check says what it cannot judge, and does not blame right frames

@pytest.mark.parametrize('n', [2, 3, 4])
def test_too_few_frames_are_not_judged_and_this_is_said(n):
    s = quiet(zebraFile(n=n, omega=axis(n)))
    assert s.axisUniform is None and s.badFrames == [] and not s.good.any()
    assert 'too few' in s.report() and '%d frames' % n in s.report()


@pytest.mark.parametrize('v', [[10.0, 10.0, 11.0, 11.5], [1.0, 1.0, 2.0], [1.0, 9.0, 2.0]])
def test_a_wrong_frame_of_a_short_scan_is_not_called_good(v):
    s = quiet(zebraFile(n=len(v), omega=v))
    assert not s.good.any() and 'too few' in s.report()


def test_five_frames_are_judged():
    s = quiet(zebraFile(n=5, omega=axis(5)))
    assert s.axisUniform is True and s.good.all()
    v = axis(6)
    v[3] += 2
    assert [b.index for b in quiet(zebraFile(n=6, omega=v)).badFrames] == [3]


@pytest.mark.parametrize('n', [1, 2, 3, 4])
@pytest.mark.parametrize('step', [0.0, 0.01, 1.0])
def test_scans_of_one_to_four_frames_are_never_called_good(n, step):
    s = quiet(zebraFile(n=n, omega=7.0 + step * np.arange(n)))
    assert not s.good.any() and 'too few' in s.report() and '%d frame' % n in s.report()


@pytest.mark.parametrize('n', [5, 6, 20, 57])
@pytest.mark.parametrize('step', [0.01, 0.004, -0.01, -0.02])
def test_a_slow_even_scan_moves_whatever_its_range(n, step):
    s = quiet(zebraFile(n=n, omega=12.0 + step * np.arange(n)))
    assert s.axis == 'omega' and s.axisUniform is True and s.badFrames == [] and s.good.all()


def test_a_slow_scan_with_a_wrong_frame_names_it():
    v = 12.0 + 0.01 * np.arange(12)
    v[7] += 0.2
    s = quiet(zebraFile(n=12, omega=v))
    assert [b.index for b in s.badFrames] == [7] and list(np.flatnonzero(~s.good)) == [7]


# --- values that cannot be a crystal are said, not swallowed

@pytest.mark.parametrize('UB', [np.zeros((3, 3)), np.outer([1, 2, 3], [0.1, 0.1, 0.1])])
def test_a_UB_that_cannot_be_inverted_is_said(UB):
    s = quiet(zebraFile(entry1__sample__UB=np.float32(UB).ravel()))
    assert 'UB' in s.report() and 'singular' in s.report()


@pytest.mark.parametrize('cell', [(0, 5, 5, 90, 90, 90), (5, -5, 5, 90, 90, 90), (5, 5, 5, 90, 90, 180), (5, 5, 5, 0, 90, 90),
                                  (5, 5, 5, 90, 90, 1), (5, 5, 5, 30, 30, 120)])
def test_a_cell_that_cannot_be_a_crystal_is_said(cell):
    s = quiet(zebraFile(entry1__sample__cell=np.array(cell, float)))
    assert 'cell' in s.report()


@pytest.mark.parametrize('extra', [1, 2])
@pytest.mark.parametrize('frame', [10, 30, 49, 55])
def test_a_jump_in_the_middle_is_not_blamed_on_the_frames_after_it(frame, extra):
    v = axis(57)
    v[frame:] += 0.5 * extra
    s = quiet(zebraFile(n=57, omega=v))
    assert s.axisUniform is False and s.badFrames == [] and not s.good.any()


@pytest.mark.parametrize('n,frame', [(40, 20), (57, 28), (100, 50), (401, 200)])
def test_a_jump_in_the_middle_of_the_scan_does_not_hide_in_the_step(n, frame):
    v = axis(n)
    v[frame:] += 0.5
    s = quiet(zebraFile(n=n, omega=v))
    assert s.axisUniform is False and s.badFrames == [] and not s.good.any()


def test_the_last_two_frames_with_the_start_angle_are_wrong_frames():
    v = axis()
    v[[18, 19]] = v[0]
    s = quiet(zebraFile(n=20, omega=v))
    assert s.axisUniform is True and [(b.index, b.startAngle) for b in s.badFrames] == [(18, True), (19, True)]


@pytest.mark.parametrize('sign', [1, -1])
def test_a_shift_of_the_last_frames_by_less_than_the_threshold_is_still_the_same_axis(sign):
    v = axis(57)
    v[40:] += 0.2 * sign * 0.5
    assert quiet(zebraFile(n=57, omega=v)).axisUniform is True


@pytest.mark.parametrize('wrong', [0.25, 0.4, 0.6, 0.8])
@pytest.mark.parametrize('seed', range(4))
def test_many_frames_with_the_start_angle_are_not_judged_and_not_called_good(wrong, seed):
    n = 40
    v = axis(n)
    r = np.random.default_rng(seed)
    bad = r.choice(np.arange(1, n), int(wrong * n), replace=False)
    v[bad] = v[0]
    s = quiet(zebraFile(n=n, omega=v))
    assert s.axisUniform is False and not s.good.any() and 'cannot be judged' in s.report()
    assert s.badFrames == []


def test_frames_that_all_have_the_start_angle_are_noticed_when_the_file_names_the_axis():
    s = quiet(zebraFile(n=20, omega=np.full(20, 10.0), scanLink='rotation_angle'))
    assert not s.good.any() and 'omega' in s.report() and 'cannot be judged' in s.report()


def test_a_scan_that_really_rests_is_all_good_when_no_axis_is_named():
    s = quiet(zebraFile(n=20, omega=np.full(20, 10.0)))
    assert s.axis is None and s.good.all() and s.report() == ''


@pytest.mark.parametrize('where', [0, 4, 19])
def test_one_wrong_value_on_an_axis_that_rests_is_named_and_not_refused(where):
    v = np.zeros(20)
    v[where] = 3.0
    s = quiet(zebraFile(n=20, omega=axis(20), phi=v))
    assert s.axis == 'omega' and [(b.index, b.axis, b.stored, b.expected) for b in s.badFrames] == [(where, 'phi', 3.0, 0.0)]
    assert list(np.flatnonzero(~s.good)) == [where]
    assert 'phi' in s.report()


@pytest.mark.parametrize('noise', [0.003, 0.015])
def test_noise_on_an_axis_that_rests_does_not_make_it_move(noise):
    v = 90 + noise * np.sin(np.arange(20))
    s = quiet(zebraFile(n=20, omega=axis(20), chi=v))
    assert s.axis == 'omega' and s.badFrames == []


def test_two_axes_that_both_move_are_refused():
    with pytest.raises(ZebraFileError, match='omega.*phi'):
        quiet(zebraFile(n=20, omega=axis(20), phi=axis(20)))


@pytest.mark.parametrize('moving', ['omega', 'phi', 'chi'])
@pytest.mark.parametrize('mode', ['nb', 'bi'])
def test_the_axis_is_the_angle_that_moves_in_both_modes(mode, moving):
    angles = {'omega': 12.0, 'phi': 30.0, 'chi': 90.0}
    angles[moving] = axis(20, 40.0)
    s = quiet(zebraFile(n=20, mode=mode, **angles))
    assert s.axis == moving and s.badFrames == [] and s.axisUniform is True


def test_a_scan_of_small_steps_moves():
    s = quiet(zebraFile(n=20, omega=axis(20, 10, 0.01)))
    assert s.axis == 'omega' and s.axisUniform is True


# --- stopped scans: the frames are there, one point more was started

def stopped(n=8, extra=1, shorter=(), **arguments):
    m = n + extra
    data = dict(omega=10 + 0.5 * np.arange(m), entry1__control__Monitor=np.float32(np.r_[1000 + np.arange(m - 1), 0.0]),
                entry1__control__time=np.float32(np.arange(m)))
    data.update(arguments)
    return zebraFile(n=n, entry1__ZEBRA__area_detector2__data=counts(n), **data)


def test_a_stopped_scan_is_loaded_with_a_warning_that_says_so():
    with pytest.warns(FrameWarning, match='stopped.*8 frames.*9 points'):
        s = load(stopped())
    assert s.stopped and s.frames == 8 and len(s.monitor) == len(s.time) == len(s.omega) == 8
    np.testing.assert_allclose(s.omega, 10 + 0.5 * np.arange(8))
    np.testing.assert_allclose(s.monitor, 1000 + np.arange(8))
    assert s.good.all() and s.badMonitor == [] and s.badFrames == []
    assert s.counts().shape == (8, 128, 256)


def test_a_stopped_bisecting_scan_with_a_moving_phi():
    with pytest.warns(FrameWarning, match='stopped'):
        s = load(stopped(mode='bi', omega=12.0, phi=0.5 * np.arange(9)))
    assert s.axis == 'phi' and len(s.phi) == 8 and s.stopped


def test_a_scan_that_was_not_stopped_is_not_called_stopped():
    s = quiet(zebraFile(n=8))
    assert s.stopped is False


@pytest.mark.parametrize('extra', [-1, 2, 5])
def test_a_list_that_differs_by_anything_else_than_one_point_is_refused(extra):
    refused('values for', stopped(extra=extra))


@pytest.mark.parametrize('key', [MONITOR, TIME, SAMPLE + 'rotation_angle'])
def test_one_list_alone_longer_by_one_is_refused(key):
    values = {MONITOR: np.float32(1000 + np.arange(9)), TIME: np.float32(np.arange(9)), SAMPLE + 'rotation_angle': 10 + 0.5 * np.arange(9)}
    refused(key, zebraFile(n=8, **{key.replace('/', '__'): values[key]}))


def test_a_stopped_scan_with_a_wrong_frame_names_both():
    v = 10 + 0.5 * np.arange(9)
    v[4] = v[0]
    with pytest.warns(FrameWarning) as record:
        s = load(stopped(omega=v))
    assert 'stopped' in s.report() and 'frame 4' in s.report()
    assert list(np.flatnonzero(~s.good)) == [4]


def test_the_file_can_be_stopped_after_one_frame():
    with pytest.warns(FrameWarning, match='stopped'):
        s = load(stopped(n=1, omega=[10.0, 10.5]))
    assert s.frames == 1 and s.stopped


def test_a_mask_of_a_stopped_scan_is_by_frame():
    s = quiet(stopped())
    assert s.counts(np.arange(8) % 2 == 0).shape[0] == 4


# --- the words

def test_the_start_is_named_only_when_the_value_is_the_start():
    v = axis()
    v[7] = v[0]
    assert '(the start of the scan)' in quiet(zebraFile(n=20, omega=v)).report()
    v = axis()
    v[7] += 2
    assert '(the start of the scan)' not in quiet(zebraFile(n=20, omega=v)).report()
    v = axis()
    v[0] = 15.0
    assert '(the start of the scan)' not in quiet(zebraFile(n=20, omega=v)).report()


def test_a_stored_angle_almost_the_start_is_the_start():
    v = axis()
    v[7] = v[0] + 0.001
    assert quiet(zebraFile(n=20, omega=v)).badFrames[0].startAngle
    v[7] = v[0] + 0.004
    assert not quiet(zebraFile(n=20, omega=v)).badFrames[0].startAngle


@pytest.mark.parametrize('fraction,wrong', [(0.45, False), (0.55, True), (-0.45, False), (-0.55, True)])
def test_the_limit_is_half_a_step(fraction, wrong):
    v = axis()
    v[9] += fraction * 0.5
    assert [b.index for b in quiet(zebraFile(n=20, omega=v)).badFrames] == ([9] if wrong else [])


@pytest.mark.parametrize('what', ['bad frame', 'bad monitor', 'uneven', 'too few'])
def test_every_finding_warns(what):
    m = np.float32(1000 + np.arange(20))
    v = axis()
    if what == 'bad frame':
        v[7] = v[0]
    elif what == 'bad monitor':
        m[3] = 0
    elif what == 'uneven':
        v[10:] += 0.5
    n = 3 if what == 'too few' else 20
    source = zebraFile(n=n, omega=v[:n]) if what != 'bad monitor' else zebraFile(n=20, omega=v, entry1__control__Monitor=m)
    with pytest.warns(FrameWarning):
        load(source)


# --- what is stored stays as it is, frame by frame

def test_all_values_come_out_as_stored():
    s = quiet(zebraFile(n=9, omega=axis(9, -43.123, 0.4983), phi=11.5, chi=90.25,
                        entry1__ZEBRA__area_detector2__polar_angle=np.float32([23.9968]),
                        entry1__ZEBRA__area_detector2__tilt_angle=np.float32([-13.3051])))
    assert s.gamma == pytest.approx(float(np.float32(23.9968)), abs=1e-12) and s.nu == pytest.approx(float(np.float32(-13.3051)), abs=1e-12)
    np.testing.assert_array_equal(s.x, np.float64(np.float32(-95 + 0.734 * np.arange(256))))
    np.testing.assert_array_equal(s.y, np.float64(np.float32(-95 + 1.4809 * np.arange(128))))
    assert s.pixelSize == (0.734, 1.4809) and s.pixelOffset == (128.0, 64.0)
    np.testing.assert_allclose(s.omega, np.float32(axis(9, -43.123, 0.4983)), atol=1e-6)
    np.testing.assert_allclose(s.chi, 90.25)
    np.testing.assert_allclose(s.phi, 11.5)
    assert s.frames == 9 and s.good.shape == (9,)


def test_a_bad_frame_does_not_change_the_other_values():
    v = axis()
    v[7] = v[0]
    m = np.float32(1000 + np.arange(20))
    m[12] = np.nan
    s = quiet(zebraFile(n=20, omega=v, entry1__control__Monitor=m))
    assert s.frames == 20 and len(s.monitor) == len(s.time) == len(s.omega) == 20
    np.testing.assert_array_equal(s.monitor, np.float64(m))
    np.testing.assert_array_equal(s.time, 10 + np.arange(20))
    assert np.isnan(s.monitor[12]) and s.badMonitor == [12]
    assert list(np.flatnonzero(~s.good)) == [7, 12]


def test_the_sign_of_nu_and_gamma_is_kept():
    s = quiet(zebraFile(entry1__ZEBRA__area_detector2__tilt_angle=np.array([-13.305]),
                        entry1__ZEBRA__area_detector2__polar_angle=np.array([-24.0])))
    assert (s.nu, s.gamma) == (-13.305, -24.0)


# --- E: counts

@pytest.mark.parametrize('frames', [5, np.int64(5), -3])
def test_one_frame_of_counts_keeps_the_frame_axis(frames):
    s = quiet(zebraFile(n=8))
    got = s.counts(frames)
    assert got.shape == (1, 128, 256)
    np.testing.assert_array_equal(got[0], counts(8)[5].T)


@pytest.mark.parametrize('frames', [[3, 1], [1, 3], [5, 5, 0], np.array([6, 2]), [-1, 0]])
def test_any_list_of_frames(frames):
    got = quiet(zebraFile(n=8)).counts(frames)
    np.testing.assert_array_equal(got, counts(8)[np.asarray(frames)].transpose(0, 2, 1))


def test_a_mask_and_steps_and_nothing():
    s = quiet(zebraFile(n=8))
    np.testing.assert_array_equal(s.counts(slice(None, None, 3)), counts(8)[::3].transpose(0, 2, 1))
    np.testing.assert_array_equal(s.counts(slice(6, 1, -2)), counts(8)[6:1:-2].transpose(0, 2, 1))
    np.testing.assert_array_equal(s.counts(np.arange(8) % 2 == 0), counts(8)[::2].transpose(0, 2, 1))
    assert s.counts([]).shape == (0, 128, 256)


@pytest.mark.parametrize('frames', [(slice(None), 0), (1, 2), 'x', 1.5, [1.5], None, np.ones((2, 2), int), {1}, [[1]]])
def test_what_is_not_a_selection_of_frames_is_refused_with_a_message(frames):
    with pytest.raises((TypeError, IndexError), match='frame'):
        quiet(zebraFile(n=8)).counts(frames)


@pytest.mark.parametrize('frames', [8, -9, [0, 8], np.ones(7, bool)])
def test_a_frame_that_does_not_exist(frames):
    with pytest.raises((IndexError, TypeError), match='8|frames'):
        quiet(zebraFile(n=8)).counts(frames)


def test_counts_are_whole_numbers():
    assert quiet(zebraFile(n=2)).counts().dtype == np.uint32


def test_a_file_replaced_by_one_with_as_many_frames_is_noticed():
    s = quiet(zebraFile(n=4))
    s.source.seek(0)
    s.source.truncate()
    s.source.write(zebraFile(n=4, entry1__title=np.array([b'a much longer title that makes the file larger' * 40])).getvalue())
    with pytest.raises(ZebraFileError, match='changed'):
        s.counts()


@pytest.mark.parametrize('change', ['size', 'mtime', 'ino'])
def test_the_identity_of_a_file_on_disk_is_its_size_time_and_number(monkeypatch, change):
    class Stat(object):
        def __init__(self, size, mtime, ino):
            self.st_size, self.st_mtime_ns, self.st_ino = size, mtime, ino
    scan = loader.ZebraScan.__new__(loader.ZebraScan)
    scan.source = 'a/path.hdf'
    monkeypatch.setattr(loader.os, 'stat', lambda path: Stat(10, 20, 30))
    before = scan._identity()
    new = dict(size=10, mtime=20, ino=30, **{})
    new[change] += 1
    monkeypatch.setattr(loader.os, 'stat', lambda path: Stat(new['size'], new['mtime'], new['ino']))
    assert scan._identity() != before


def test_a_file_replaced_after_loading_is_noticed():
    s = quiet(zebraFile(n=4))
    s.source.seek(0)
    s.source.write(zebraFile(n=6).getvalue())
    with pytest.raises(ZebraFileError, match='changed'):
        s.counts()


def test_one_frame_is_read_for_one_frame(monkeypatch):
    real = h5py.Dataset.__getitem__
    asked = []

    def spy(self, key, **kwargs):
        if self.name == '/' + D + 'data':
            asked.append(key)
        return real(self, key, **kwargs)
    s = quiet(zebraFile(n=8))
    monkeypatch.setattr(h5py.Dataset, '__getitem__', spy)
    s.counts(5)
    assert asked == [slice(5, 6)]
    del asked[:]
    s.counts([6, 1])
    assert asked == [[1, 6]]


def test_a_file_of_the_old_format_is_refused_because_its_counts_are_stored_another_way():
    # the branch DMCpyZEBRA reshapes the counts of files with this key instead of exchanging two axes
    def change(f):
        f['entry1/experiment_identifier'] = np.array([b'x'])
    refused('experiment_identifier', changed(change))
