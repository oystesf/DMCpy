# SPDX-License-Identifier: GPL-3.0-or-later
import io
import warnings

import numpy as np
import pytest

from DMCpyZEBRA.zebraLoader import FrameWarning, ZebraFileError, load
from zebrafile import counts, zebraFile

DETECTOR = 'entry1/ZEBRA/area_detector2/'


def quiet(source):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FrameWarning)
        return load(source)


def axis(n=20, start=10.0, step=0.5):
    return start + step * np.arange(n)


def replaced(key, value):
    return {key.replace('/', '__'): value}


# --- what is read

def test_detector_and_beam_values_are_those_of_the_file():
    s = load(zebraFile())
    assert (s.mode, s.frames) == ('nb', 8)
    np.testing.assert_allclose([s.wavelength, s.distance, s.gamma, s.nu], [1.178, 538, 24, 13])
    assert s.pixelSize == (0.734, 1.4809) and s.pixelOffset == (128, 64)
    np.testing.assert_allclose(s.x[[0, 255]], [-95, 92.17], atol=1e-4)
    np.testing.assert_allclose(s.y[[0, 127]], [-95, 93.0743], atol=1e-4)


def test_UB_keeps_its_rows_and_is_not_scaled():
    np.testing.assert_allclose(load(zebraFile()).UB, [[.01, .02, .03], [.04, .05, .06], [.07, .08, .10]], atol=1e-7)


def test_cell_and_hkl():
    s = load(zebraFile())
    np.testing.assert_allclose(s.cell, [7.0, 7.1, 4.0, 90, 91, 120])
    np.testing.assert_allclose(s.hkl, [1, -2, .5])


def test_monitor_and_time_per_frame():
    s = quiet(zebraFile(n=4))
    np.testing.assert_allclose(s.monitor, [1000, 1001, 1002, 1003])
    np.testing.assert_allclose(s.time, [10, 11, 12, 13])


def test_texts():
    s = load(zebraFile())
    assert (s.name, s.title, s.startTime) == ('crystal', 'a title', '2000-01-01 12:00:00')


def test_temperature_is_a_log_and_is_not_spread_over_the_frames():
    s = load(zebraFile(n=8))
    assert len(s.temperatureLog) == 19 and not hasattr(s, 'temperature')


def test_file_without_temperature():
    assert load(zebraFile(drop=['entry1/sample/temperature'])).temperatureLog is None


def test_bisecting():
    s = load(zebraFile(mode='bi', omega=12.0, phi=axis(8, 0.0)))
    assert s.mode == 'bi' and s.axis == 'phi'
    np.testing.assert_allclose(s.phi, axis(8, 0.0))


def test_fixed_angles_are_given_for_every_frame():
    s = load(zebraFile(n=6, chi=180.0, phi=33.0))
    np.testing.assert_allclose(s.chi, [180] * 6)
    np.testing.assert_allclose(s.phi, [33] * 6)
    assert s.axis == 'omega'


def test_frames_without_a_moving_angle():
    s = load(zebraFile(n=5, omega=-12.0))
    assert s.axis is None and len(s.omega) == 5 and s.badFrames == []


# --- counts

def test_counts_are_frame_row_column():
    c = quiet(zebraFile(n=3)).counts()
    assert c.shape == (3, 128, 256)
    assert c[2, 5, 200] == 2 * 100000 + 200 * 200 + 5
    np.testing.assert_array_equal(c, counts(3).transpose(0, 2, 1))


def test_a_slice_of_counts_not_starting_at_zero():
    s = load(zebraFile(n=8))
    part = s.counts(slice(5, 8))
    assert part.shape == (3, 128, 256)
    np.testing.assert_array_equal(part, counts(8).transpose(0, 2, 1)[5:8])


def test_one_frame_of_counts():
    np.testing.assert_array_equal(load(zebraFile(n=8)).counts(6), counts(8)[6:7].transpose(0, 2, 1))


# --- frames with a wrong angle

@pytest.mark.parametrize('where', [1, 7, 18, 19])
def test_a_frame_with_the_start_angle_is_found(where):
    v = axis()
    v[where] = v[0]
    s = quiet(zebraFile(n=20, omega=v))
    assert [(b.index, b.startAngle) for b in s.badFrames] == [(where, True)]
    assert s.badFrames[0].stored == pytest.approx(10.0, abs=1e-3)
    assert s.badFrames[0].expected == pytest.approx(10 + 0.5 * where, abs=1e-3)
    assert list(np.flatnonzero(~s.good)) == [where]


def test_the_first_frame_can_be_the_wrong_one():
    v = axis()
    v[0] = 15.0
    s = quiet(zebraFile(n=20, omega=v))
    assert [(b.index, b.startAngle) for b in s.badFrames] == [(0, False)]


def test_the_stored_angles_are_neither_sorted_nor_filled_in():
    v = axis()
    v[7] = v[0]
    np.testing.assert_allclose(quiet(zebraFile(n=20, omega=v)).omega, v, atol=1e-5)


def test_two_bad_frames_next_to_each_other():
    v = axis()
    v[[7, 8]] = v[0]
    assert [b.index for b in quiet(zebraFile(n=20, omega=v)).badFrames] == [7, 8]


def test_a_small_wrong_step_is_found():
    v = axis()
    v[9] += 0.3
    s = quiet(zebraFile(n=20, omega=v))
    assert [(b.index, b.startAngle) for b in s.badFrames] == [(9, False)]


def test_descending_scan():
    v = axis(step=-0.5)
    v[4] = v[0]
    assert [b.index for b in quiet(zebraFile(n=20, omega=v)).badFrames] == [4]


def test_short_scan():
    v = axis(7, -150.0, 0.4)
    v[2] = v[0]
    assert [b.index for b in quiet(zebraFile(n=7, omega=v)).badFrames] == [2]


def test_a_scan_too_short_to_check_says_so_and_blames_no_frame():
    s = quiet(zebraFile(n=3, omega=[1.0, 9.0, 2.0]))
    assert s.axisUniform is None and s.badFrames == []


@pytest.mark.parametrize('where', [1, 359, 360, 361, 500, 700])
def test_phi_scan_of_a_whole_turn(where):
    v = axis(701, 0.0, 0.5)
    v[where] = 0.0
    s = quiet(zebraFile(n=701, mode='bi', omega=12.0, phi=v))
    assert [b.index for b in s.badFrames] == [where]
    assert s.badFrames[0].expected == pytest.approx(0.5 * where, abs=1e-3)


def test_scan_through_180_degrees_is_not_bad():
    v = (axis(20, 177.0) + 180) % 360 - 180
    s = load(zebraFile(n=20, omega=v))
    assert s.axisUniform is True and s.badFrames == [] and s.good.all()


def test_a_wrong_frame_in_a_scan_through_180_degrees():
    v = (axis(20, 177.0) + 180) % 360 - 180
    v[12] = v[0]
    s = quiet(zebraFile(n=20, omega=v))
    assert [(b.index, b.startAngle) for b in s.badFrames] == [(12, True)]
    assert s.badFrames[0].expected == pytest.approx(177 + 6 - 360, abs=1e-3)


def test_encoder_noise_and_a_step_that_is_not_round_are_not_bad():
    v = axis(380, -43.0, 0.4983) + 0.002 * np.random.default_rng(1).standard_normal(380)
    s = load(zebraFile(n=380, omega=v))
    assert s.axisUniform is True and s.badFrames == []


def test_angles_rounded_to_a_coarse_encoder_do_not_drift_away_from_the_axis():
    s = load(zebraFile(n=701, omega=np.round(axis(701, -150.0, 0.3983), 2)))
    assert s.axisUniform is True and s.badFrames == []


def test_an_uneven_axis_is_reported_as_uneven_and_no_frame_is_blamed():
    v = np.concatenate([axis(10, 0.0, 0.1), axis(10, 5.0, 1.0)])
    s = quiet(zebraFile(n=20, omega=v))
    assert s.axisUniform is False and s.badFrames == [] and 'not evenly spaced' in s.report()


def test_bad_frames_are_warned_about_and_named():
    v = axis()
    v[7] = v[0]
    with pytest.warns(FrameWarning, match=r'frame 7: omega is stored as 10\.000.*expected 13\.500'):
        load(zebraFile(n=20, omega=v))


def test_a_good_file_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        s = load(zebraFile(n=20))
    assert s.report() == '' and s.axisUniform is True and s.good.all()


@pytest.mark.parametrize('value', [0.0, -5.0, np.nan, np.inf])
def test_a_monitor_that_cannot_be_divided_by_is_named(value):
    m = np.float32(1000 + np.arange(8))
    m[3] = value
    s = quiet(zebraFile(n=8, entry1__control__Monitor=m))
    assert s.badMonitor == [3] and list(np.flatnonzero(~s.good)) == [3] and 'frame 3' in s.report()


# --- files that are refused

@pytest.mark.parametrize('key', [DETECTOR + 'data', DETECTOR + 'distance', DETECTOR + 'polar_angle',
                                 DETECTOR + 'tilt_angle', 'entry1/zebra_mode',
                                 'entry1/ZEBRA/monochromator/wavelength', 'entry1/sample/UB',
                                 'entry1/sample/rotation_angle', 'entry1/control/Monitor'])
def test_a_missing_key_is_named(key):
    with pytest.raises(ZebraFileError, match=key):
        load(zebraFile(drop=[key]))


def test_something_that_is_not_an_hdf_file():
    with pytest.raises(ZebraFileError, match='HDF'):
        load(io.BytesIO(b'zebra, but not a file'))


def test_an_unknown_mode():
    with pytest.raises(ZebraFileError, match='xx'):
        load(zebraFile(mode='xx'))


@pytest.mark.parametrize('length', [7, 9])
@pytest.mark.parametrize('key', ['entry1/sample/rotation_angle', 'entry1/control/Monitor', 'entry1/control/time'])
def test_lists_longer_or_shorter_than_the_frames_are_refused(key, length):
    with pytest.raises(ZebraFileError, match='%s.*%d.*8' % (key, length)):
        load(zebraFile(n=8, **replaced(key, np.float32(1 + np.arange(length)))))


def test_two_moving_angles():
    with pytest.raises(ZebraFileError, match='omega.*phi'):
        load(zebraFile(n=8, omega=axis(8), phi=axis(8)))


def test_another_detector_shape():
    with pytest.raises(ZebraFileError, match='shape'):
        load(zebraFile(n=8, **replaced(DETECTOR + 'data', np.zeros((8, 128, 256), np.uint32))))


def test_no_frames():
    with pytest.raises(ZebraFileError, match='no frames'):
        load(zebraFile(n=0, omega=1.0))


@pytest.mark.parametrize('key', ['polar_angle', 'tilt_angle', 'distance'])
def test_a_detector_that_moves_during_the_scan(key):
    with pytest.raises(ZebraFileError, match=key):
        load(zebraFile(n=8, **replaced(DETECTOR + key, np.linspace(20, 30, 8))))


@pytest.mark.parametrize('key,value', [(DETECTOR + 'distance', 0.0), (DETECTOR + 'distance', np.nan),
                                       (DETECTOR + 'tilt_angle', np.nan), (DETECTOR + 'polar_angle', np.inf),
                                       ('entry1/ZEBRA/monochromator/wavelength', -1.0)])
def test_values_no_geometry_can_use(key, value):
    with pytest.raises(ZebraFileError, match=key):
        load(zebraFile(**replaced(key, np.array([value]))))


def test_a_scan_angle_that_is_not_a_number():
    v = axis(8)
    v[3] = np.nan
    with pytest.raises(ZebraFileError, match='rotation_angle'):
        load(zebraFile(n=8, omega=v))


