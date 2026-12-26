# SPDX-License-Identifier: GPL-3.0-or-later
"""Differences of scans with their errors, the frame numbers of the interactive viewer, cells and UB at loading, and what is
said. Numbers are compared with numpy, on the counts as they were written."""
import json
import os
import pickle
import warnings

import numpy as np
import pytest

from DMCpyZEBRA import DataFile, DataSet, UB, flatPanel, zebraUB
from DMCpyZEBRA.gui import dmccore
from zebraRefusals import (BI, CELL, D, GOOD, IN_HKL, PIXEL, PLACEHOLDER, UB0, at, load, made, monitorWith, numbered, omegaWith, pair, path, quiet,
                           scanAndLoad, small, viewer, window)

ALL = slice(None)


def raw(seed):
    return small(12, seed).swapaxes(1, 2).astype(float)


# --- 6. monitors, and the error of a difference

def test_monitors_that_scatter_scale_the_background_step_by_step(tmp_path):
    noise = 1000.0 + np.random.default_rng(5).normal(0, 30, 12)
    fg, bg = pair(tmp_path, {'entry1__control__Monitor': np.float32(noise)}, **monitorWith(12))
    DataSet.DataSet([fg]).directSubtractDS(DataSet.DataSet([bg]))
    r = (1000.0 / np.float32(noise).astype(float))[:, None, None]
    np.testing.assert_allclose(fg.counts, raw(1) - r * raw(2), atol=1e-9)
    np.testing.assert_allclose(fg.variance, raw(1) + r * r * raw(2), rtol=1e-9)


@pytest.mark.parametrize('monitor', [500.0, 2000.0, 1020.0, 9000.0, 150.0])
def test_a_background_counted_for_another_time_is_scaled_by_the_monitors(tmp_path, monitor):
    fg, bg = pair(tmp_path, monitorWith(12, monitor), **monitorWith(12))
    DataSet.DataSet([fg]).directSubtractDS(DataSet.DataSet([bg]))
    r = 1000.0 / monitor
    np.testing.assert_allclose(fg.counts, raw(1) - r * raw(2), atol=1e-5 * r)
    np.testing.assert_allclose(fg.countsSliced(slice(2, 4)), (raw(1) - r * raw(2))[2:4], atol=1e-5 * r)
    np.testing.assert_allclose(fg.variance, raw(1) + r * r * raw(2), rtol=1e-5)


def test_the_ratio_is_that_of_the_frames_that_can_be_used_in_both(tmp_path):
    fg, bg = pair(tmp_path, monitorWith(12, 2000.0, f3=0.0), **monitorWith(12))
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    use = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]
    np.testing.assert_allclose(fg.counts[use], (raw(1) - 0.5 * raw(2))[use], atol=1e-5)
    assert fg.mask[3].all()


def test_the_variance_without_a_background_is_that_of_the_counts(tmp_path):
    df = made(tmp_path, **{D + 'data': small(12, 1)})
    np.testing.assert_array_equal(df.variance, raw(1))


def test_the_variance_of_a_difference_has_both(tmp_path):
    fg, bg = pair(tmp_path, {}, **monitorWith(12))
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    np.testing.assert_allclose(fg.variance, raw(1) + raw(2), rtol=1e-6)
    fg.clearCache()
    np.testing.assert_allclose(fg.variance, raw(1) + raw(2), rtol=1e-6)


def test_another_background_changes_what_was_read_already(tmp_path):
    fg, bg = pair(tmp_path, {}, **monitorWith(12))
    third = made(tmp_path, 'zebra2026n000003.hdf', **dict({D + 'data': small(12, 3)}, **monitorWith(12)))
    ds = DataSet.DataSet([fg])
    np.testing.assert_array_equal(fg.counts, raw(1))
    for other, seed in ((bg, 2), (third, 3), (bg, 2)):
        quiet(ds.directSubtractDS, DataSet.DataSet([other]))
        np.testing.assert_array_equal(fg.counts, raw(1) - raw(seed))
        np.testing.assert_allclose(fg.variance, raw(1) + raw(seed), rtol=1e-6)


def test_a_background_that_was_subtracted_itself_is_taken_raw(tmp_path):
    fg, bg = pair(tmp_path, {}, **monitorWith(12))
    third = made(tmp_path, 'zebra2026n000003.hdf', **dict({D + 'data': small(12, 3)}, **monitorWith(12)))
    quiet(DataSet.DataSet([bg]).directSubtractDS, DataSet.DataSet([third]))
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    np.testing.assert_allclose(fg.counts, raw(1) - raw(2))
    np.testing.assert_allclose(fg.variance, raw(1) + raw(2), rtol=1e-6)


def test_the_variance_of_a_mean_background(tmp_path):
    monitor = 1000.0 + 10.0 * np.arange(12)
    df = made(tmp_path, **{D + 'data': small(12, 1), 'entry1__control__Monitor': np.float32(monitor)})
    quiet(DataSet.DataSet([df]).subtractBkgRange, 2, 6)
    part = monitor / monitor[2:6].sum()
    np.testing.assert_allclose(df.variance, raw(1) + raw(1)[2:6].sum(axis=0)[None] * part[:, None, None] ** 2, rtol=1e-5)


def volume(df):
    edges, total, variance, monitor = None, 0, 0, 0
    I, bins, E = quiet(DataSet.DataSet([df]).binData3D, 0.06, 0.06, 0.06, rlu=False)
    edges = [bins[0][:, 0, 0], bins[1][0, :, 0], bins[2][0, 0, :]]
    for f in range(len(df)):
        use = ~df.mask[f]
        if not use.any():
            continue
        q = np.einsum('ij,jk->ik', df.rotMat[:, :, f], df.q_temp[:, use]).T
        norm = df.normalization[use]
        total = total + np.histogramdd(q, edges, weights=df.counts[f][use] / norm)[0]
        variance = variance + np.histogramdd(q, edges, weights=df.variance[f][use] / norm ** 2)[0]
        monitor = monitor + np.histogramdd(q, edges, weights=np.full(len(q), float(df.monitor[f])))[0]
    ok = monitor > 0
    with np.errstate(all='ignore'):
        return I, E, np.where(ok, total / monitor, np.nan), np.where(ok, np.sqrt(variance) / monitor, np.nan)


def alike(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 500 and (~np.isclose(a[both], b[both], rtol=2e-4, atol=1e-9)).mean() < 5e-3


@pytest.mark.parametrize('norm', [False, True])
@pytest.mark.parametrize('numba', [True, False])
@pytest.mark.parametrize('monitor', [None, 1000.0, 500.0])
def test_the_error_of_the_volume_is_that_of_the_counts_and_of_the_background(tmp_path, monkeypatch, monitor, numba, norm):
    fg, bg = pair(tmp_path, monitorWith(12, monitor or 1000.0), **monitorWith(12))
    if not numba:
        monkeypatch.setattr(DataSet.DataSet, '_binData3DFused', lambda *a, **k: None)
    if norm:
        fg.normalization = 1.0 + 0.5 * np.random.default_rng(1).random((128, 256))
    if monitor:
        quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    I, E, expectedI, expectedE = volume(fg)
    alike(I, expectedI)
    alike(E, expectedE)


@pytest.mark.parametrize('monitor', [None, 1000.0, 500.0, 'scattering'])
def test_the_error_of_a_line_is_that_of_the_counts_and_of_the_background(tmp_path, monitor):
    scattering = {'entry1__control__Monitor': np.float32(1000.0 + np.random.default_rng(5).normal(0, 30, 12))}
    fg, bg = pair(tmp_path, scattering if monitor == 'scattering' else monitorWith(12, monitor or 1000.0), **monitorWith(12))
    if monitor:
        quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    middle = fg.rotMat[:, :, 5] @ fg.q_temp[:, 64, 128]
    P1, P2 = middle + [0, 0, -0.3], middle + [0, 0, 0.3]
    position, I, E = quiet(DataSet.DataSet([fg]).cut1D, P1, P2, rlu=False, stepSize=0.05, width=0.2, widthZ=0.2)
    q = np.einsum('ijf,jkl->ifkl', fg.rotMat, fg.q_temp).reshape(3, -1)
    d = q - P1[:, None]
    inside = (d[0] ** 2 + d[1] ** 2 < 0.1 ** 2) & ~fg.mask.ravel()
    edges = np.arange(-0.025, 0.6 + 0.0255, 0.05)
    pixels, _ = np.histogram(d[2][inside], edges)
    counts, _ = np.histogram(d[2][inside], edges, weights=fg.counts.ravel()[inside].astype(float))
    variance, _ = np.histogram(d[2][inside], edges, weights=fg.variance.ravel()[inside].astype(float))
    assert pixels.min() > 20
    np.testing.assert_allclose(I, counts / (pixels * 1000.0), rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(E, np.sqrt(variance) / (pixels * 1000.0), rtol=1e-3)


def test_a_difference_of_nothing_is_not_left_out(tmp_path):
    # a point whose difference is zero or below has an error like any other
    fg, bg = pair(tmp_path, {D + 'data': small(12, 1) + 1}, **monitorWith(12))
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bg]))
    middle = fg.rotMat[:, :, 5] @ fg.q_temp[:, 64, 128]
    _, I, E = quiet(DataSet.DataSet([fg]).cut1D, middle + [0, 0, -0.3], middle + [0, 0, 0.3], rlu=False, stepSize=0.05, width=0.2, widthZ=0.2)
    np.testing.assert_allclose(I, -1.0 / 1000.0, rtol=1e-4)
    assert np.isfinite(E).all() and (E > 0).all()


# --- 5. frames of an earlier background

def set_of(folder):
    fg = made(folder, 'zebra2026n000001.hdf', **dict({D + 'data': small(12, 1)}, **monitorWith(12)))
    bad5 = made(folder, 'zebra2026n000002.hdf', **dict({D + 'data': small(12, 2)}, omega=omegaWith(12, f5=10.0), **monitorWith(12)))
    bad7 = made(folder, 'zebra2026n000003.hdf', **dict({D + 'data': small(12, 3)}, omega=omegaWith(12, f7=10.0), **monitorWith(12)))
    return fg, bad5, bad7


def out(df):
    return np.flatnonzero(df.mask[:, PIXEL[0], PIXEL[1]]).tolist()


def test_the_frames_of_an_earlier_background_come_back(tmp_path):
    fg, bad5, bad7 = set_of(tmp_path)
    before = fg.mask.copy()
    ds = DataSet.DataSet([fg])
    quiet(ds.directSubtractDS, DataSet.DataSet([bad5]))
    assert out(fg) == [5]
    quiet(ds.directSubtractDS, DataSet.DataSet([bad7]))
    assert out(fg) == [7]
    np.testing.assert_array_equal(fg.mask[5], before[5])
    quiet(ds.subtractBkgRange, 0, 3)
    np.testing.assert_array_equal(fg.mask, before)
    assert not fg.frameMask.any()


def test_the_frames_the_file_itself_has_wrong_stay_out(tmp_path):
    fg = made(tmp_path, 'zebra2026n000001.hdf', **dict({D + 'data': small(12, 1)}, omega=omegaWith(12, f2=10.0), **monitorWith(12)))
    _, bad5, bad7 = set_of(tmp_path / 'x') if (tmp_path / 'x').mkdir() is None else None
    ds = DataSet.DataSet([fg])
    for bg, expected in ((bad5, [2, 5]), (bad7, [2, 7]), (None, [2])):
        quiet(ds.directSubtractDS, DataSet.DataSet([bg])) if bg is not None else quiet(ds.subtractBkgRange, 0, 2)
        assert out(fg) == expected


@pytest.mark.parametrize('when', ['before', 'between', 'between, added', 'own mask'])
def test_the_mask_of_the_user_is_kept(tmp_path, when):
    fg, bad5, bad7 = set_of(tmp_path)
    ds = DataSet.DataSet([fg])
    cut = lambda phi: np.abs(phi) > 3.0
    if when == 'before':
        fg.generateMask(maskingFunction=cut)
    quiet(ds.directSubtractDS, DataSet.DataSet([bad5]))
    if when == 'between':
        fg.generateMask(maskingFunction=cut)
    elif when == 'between, added':
        fg.generateMask(maskingFunction=cut, replace=False)
    elif when == 'own mask':
        mine = fg.mask.copy()
        mine[5] = True
        mine[:, 60:70, 120:130] = True
        fg.mask = mine
        quiet(ds.directSubtractDS, DataSet.DataSet([bad7]))
        assert fg.mask[:, 60:70, 120:130][[0, 1, 2, 3, 4, 6, 8]].all() and fg.mask[7].all()
        return
    quiet(ds.directSubtractDS, DataSet.DataSet([bad7]))
    fresh = made(tmp_path, 'zebra2026n000009.hdf', **monitorWith(12))
    fresh.generateMask(maskingFunction=cut)
    fresh.mask[7] = True
    np.testing.assert_array_equal(fg.mask, fresh.mask)


def test_a_mask_made_in_between_keeps_the_bad_frame_of_the_background_out(tmp_path):
    fg, bad5, _ = set_of(tmp_path)
    quiet(DataSet.DataSet([fg]).directSubtractDS, DataSet.DataSet([bad5]))
    fg.generateMask(maskingFunction=None)
    assert out(fg) == [5] and fg.mask[5].all()


# --- 1. the frame number in the interactive viewer

def test_the_label_gives_the_frame_of_the_file(tmp_path):
    import matplotlib.pyplot as plt
    df = made(tmp_path, omega=omegaWith(12, f4=10.0), **numbered(12))
    shown = quiet(df.InteractiveViewer)
    # A3 falls with the frame: the first step is the last frame, and frame 4 is left out
    for step, frame in enumerate([11, 10, 9, 8, 7, 6, 5, 3, 2, 1, 0]):
        assert shown.data[step][PIXEL[1], PIXEL[0]] == frame + 1
        text = shown.indexSlider._format(step)
        assert 'frame %d)' % frame in text and 'step %d,' % step in text
    # the panel summed over 2theta has the scan step along x and nu up (turned 90 degrees, cc240e3)
    assert 'frame 7' in shown.format_coord_alphaSum(0.0, 4.0) and 'frame 7' in shown.format_coord_twoThetaSum(4.0, 0.0)
    plt.close('all')


def test_a_viewer_without_frames_is_labelled_as_before(tmp_path):
    import matplotlib.pyplot as plt
    from DMCpyZEBRA.InteractiveViewer import InteractiveViewer
    two = np.repeat(np.linspace(-10, -20, 6)[None], 4, axis=0)
    place = np.zeros((3, 4, 6))
    place[2] = np.linspace(-1, 1, 4)[:, None]
    shown = quiet(InteractiveViewer, np.random.default_rng(1).random((5, 4, 6)), two, place, np.arange(5) * 0.5, scanParameter='A3')
    assert '(step 3)' in shown.indexSlider._format(3) and 'frame' not in shown.indexSlider._format(3)
    plt.close('all')


# --- 2. what is said after "load anyway"

def test_what_was_loaded_anyway_is_not_said_to_be_left_out(window, tmp_path):
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, omega=np.random.default_rng(2).uniform(0, 40, 12)))
    scanAndLoad(window, tmp_path)
    text, = window.notes
    assert 'zebra2026n000002.hdf' in text and 'all frames with a monitor are used, also the ones listed' in text and 'left out' not in text


def test_both_sentences_stand_there_when_both_are_loaded(window, tmp_path):
    path(tmp_path, 'zebra2026n000001.hdf', **dict(GOOD, omega=omegaWith(12, f5=10.0)))
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, omega=np.random.default_rng(2).uniform(0, 40, 12)))
    scanAndLoad(window, tmp_path)
    text, = window.notes
    anyway, others = text.index('all frames with a monitor are used'), text.index('are left out')
    assert 'zebra2026n000002.hdf' in text[text.rindex('\n', 0, anyway):anyway] and 'other' in text[text.rindex('\n', 0, others):others]


# --- 3, 4. a cell and a UB at loading

OTHER = [CELL[0] * 1.01, CELL[1] * 1.01, CELL[2] * 0.99, 90.0, 90.0, 120.0]


def test_a_cell_near_that_of_the_file_changes_the_UB_as_it_does_after_loading(tmp_path):
    p = path(tmp_path, **GOOD)
    df = quiet(DataFile.loadDataFile, p, unitCell=np.array(OTHER))
    after = quiet(DataFile.loadDataFile, p)
    quiet(setattr, after.sample, 'unitCell', np.array(OTHER))
    np.testing.assert_allclose(df.sample.UB, after.sample.UB, rtol=1e-6)
    np.testing.assert_allclose(df.sample.UB, 2 * np.pi * UB0 @ np.linalg.inv(UB.bMatrix(CELL)) @ UB.bMatrix(OTHER), rtol=1e-6)
    # the lengths are those of the given cell, the orientation that of the file
    np.testing.assert_allclose(df.sample.UB.T @ df.sample.UB, UB.bMatrix(OTHER).T @ UB.bMatrix(OTHER), rtol=1e-5, atol=1e-9)
    assert df.sample.problem == ''
    np.testing.assert_allclose(df.fileUB, 2 * np.pi * UB0, rtol=1e-6)
    np.testing.assert_allclose(df.fileCell, CELL)


def test_a_cell_far_from_that_of_the_file_is_not_one_of_its_UB(tmp_path):
    df = quiet(DataFile.loadDataFile, path(tmp_path, **GOOD), unitCell=np.array([9.0, 9.0, 9.0, 90.0, 90.0, 90.0]))
    assert 'does not belong to the cell' in df.sample.problem


def test_a_UB_given_with_its_cell_is_taken_as_it_is(tmp_path):
    other = UB0 @ np.linalg.inv(UB.bMatrix(CELL)) @ UB.bMatrix(OTHER)
    df = quiet(DataFile.loadDataFile, path(tmp_path, **PLACEHOLDER), unitCell=np.array(OTHER), UB=other)
    np.testing.assert_allclose(df.sample.UB, 2 * np.pi * other, rtol=1e-6)


def test_a_UB_with_two_pi_is_refused_at_loading(tmp_path):
    p = path(tmp_path, **GOOD)
    with pytest.raises(ValueError, match='UB=.*without 2 pi'):
        quiet(DataFile.loadDataFile, p, UB=2 * np.pi * UB0)
    assert 'without 2 pi' in DataFile.loadDataFile.__doc__
    # one that fits neither way is not called that
    assert 'does not belong' in quiet(DataFile.loadDataFile, p, UB=1.5 * UB0).sample.problem


# --- 7. a UB that is loaded

def stored(sample):
    name = {}
    for key in ('offsetA3', 'RotationToScatteringPlane', 'foundPeakPositions', 'peakUsedForAlignment', 'projectionB'):
        if not hasattr(sample, key):
            setattr(sample, key, np.zeros(3))
    return sample


def save(folder, sample):
    name = os.path.join(str(folder), 'sample.bin')
    with open(name, 'wb') as f:
        pickle.dump(stored(sample), f)
    return name


def test_a_stored_sample_without_a_UB_of_its_own_does_not_make_one(tmp_path):
    bad = made(tmp_path, 'zebra2026n000001.hdf', **PLACEHOLDER)
    name = save(tmp_path, bad.sample)
    other = made(tmp_path, 'zebra2026n000002.hdf', **PLACEHOLDER)
    quiet(DataSet.DataSet([other]).loadSample, name)
    assert 'placeholder' in other.sample.problem


def test_a_stored_sample_with_a_UB_makes_one(tmp_path):
    good = made(tmp_path, 'zebra2026n000001.hdf')
    name = save(tmp_path, good.sample)
    other = made(tmp_path, 'zebra2026n000002.hdf', **PLACEHOLDER)
    quiet(DataSet.DataSet([other]).loadSample, name)
    assert other.sample.problem == ''
    np.testing.assert_allclose(other.sample.UB, 2 * np.pi * UB0, rtol=1e-6)


def test_an_old_stored_sample_is_judged_by_its_numbers(tmp_path):
    good = made(tmp_path, 'zebra2026n000001.hdf')
    for UBmatrix, words in ((2 * np.pi * UB0, ''), (np.zeros((3, 3)), 'zero'), (1.5 * 2 * np.pi * UB0, 'does not belong')):
        sample = stored(good.sample)
        sample.UB = UBmatrix
        del sample.__dict__['problem']
        name = save(tmp_path, sample)
        other = made(tmp_path, 'zebra2026n000002.hdf', **PLACEHOLDER)
        quiet(DataSet.DataSet([other]).loadSample, name)
        assert words in other.sample.problem and (other.sample.problem == '') == (words == '')


@pytest.mark.parametrize('UBmatrix, fine', [(2 * np.pi * UB0, True), (np.zeros((3, 3)), False), (3.0 * UB0, False), (np.ones((3, 3)), False)])
def test_a_UB_file_of_the_window_is_judged_too(window, tmp_path, UBmatrix, fine):
    name = os.path.join(str(tmp_path), 'ub.json')
    with open(name, 'w') as f:
        json.dump({'UB': np.asarray(UBmatrix).tolist(), 'unitCell': CELL}, f)
    df = made(tmp_path, **PLACEHOLDER)
    load(window, df)
    quiet(window.loadUB, name)
    assert window.sampleTab.ubApplied == fine and (df.sample.problem == '') == fine
    assert (len(window.complaints) == 0) == fine


def test_a_cubic_crystal_mounted_straight_may_have_a_UB_like_a_placeholder(window, tmp_path):
    cubic = [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]
    assert zebraUB.problem(np.eye(3) / 5.0, cubic) != '' and zebraUB.problem(np.eye(3) / 5.0, cubic, placeholder=False) == ''
    name = os.path.join(str(tmp_path), 'ub.json')
    with open(name, 'w') as f:
        json.dump({'UB': (2 * np.pi * np.eye(3) / 5.0).tolist(), 'unitCell': cubic}, f)
    df = made(tmp_path, **dict(PLACEHOLDER, **{'entry1__sample__cell': np.array(cubic)}))
    load(window, df)
    quiet(window.loadUB, name)
    assert window.sampleTab.ubApplied and window.complaints == []


# --- the panel calibration a UB file was saved with

CALIBRATED = {'distanceChange': -31.5, 'gamma0': 0.25}


def angles(df):
    return np.array(df.twoTheta), np.array(df.nuPixel), float(df.radius)


def savedUnder(window, tmp_path, monkeypatch, calibration):
    """A UB file saved by a window whose files were loaded with this panel calibration, and the angles of their pixels."""
    monkeypatch.setattr(flatPanel, 'CALIBRATION', dict(calibration))
    df = made(tmp_path)
    load(window, df)
    window.sampleTab.ubApplied = True                   # the file's UB, as after Apply UB
    name = os.path.join(str(tmp_path), 'ub.json')
    quiet(window.saveUB, name)
    return name, angles(df)


def loadedLater(window, tmp_path, name, calibration, answer=True):
    """The same file loaded again with another calibration in use, then the UB file; the file as loaded before the UB."""
    flatPanel.CALIBRATION.clear()
    flatPanel.CALIBRATION.update(calibration)
    df = made(tmp_path)
    load(window, df)
    before = angles(df)
    window.asked.clear()
    window.answer = answer
    quiet(window.loadUB, name)
    return df, before


@pytest.mark.parametrize('answer', [True, False])
def test_Load_UB_offers_the_panel_calibration_its_file_was_saved_with(window, tmp_path, monkeypatch, answer):
    """Found by a crash test: a UB loaded in a session with another panel calibration was put on that panel without a
    word, and the found peaks were indexed 1.5 times worse."""
    name, saved = savedUnder(window, tmp_path, monkeypatch, CALIBRATED)
    df, before = loadedLater(window, tmp_path, name, {}, answer)
    asked, = window.asked
    assert 'calibration' in asked and 'distance change -31.5 mm, gamma zero +0.25 deg' in asked
    assert 'distance change -20 mm (the default)' in asked and 'before the UB' in asked
    assert window.sampleTab.ubApplied and window.complaints == []
    after = angles(df)
    if answer:
        assert flatPanel.CALIBRATION == CALIBRATED and 'gamma zero +0.25 deg (calibration, provisional)' in window.calibrationNote
        np.testing.assert_allclose(after[0], saved[0], atol=1e-9)
        np.testing.assert_allclose(after[1], saved[1], atol=1e-9)
        assert after[2] == pytest.approx(saved[2]) and not np.allclose(before[0], saved[0], atol=1e-3)
    else:
        assert flatPanel.CALIBRATION == {}
        np.testing.assert_allclose(after[0], before[0], atol=1e-12)
        assert after[2] == before[2]


@pytest.mark.parametrize('later', [CALIBRATED, {'distanceChange': -31.5 + 1e-9, 'gamma0': 0.25, 'nu0': 0.0}])
def test_Load_UB_asks_nothing_when_the_calibration_in_use_is_that_of_its_file(window, tmp_path, monkeypatch, later):
    name, saved = savedUnder(window, tmp_path, monkeypatch, CALIBRATED)
    df, before = loadedLater(window, tmp_path, name, later)
    assert window.asked == [] and window.complaints == [] and window.sampleTab.ubApplied and flatPanel.CALIBRATION == later
    np.testing.assert_allclose(angles(df)[0], saved[0], atol=1e-6)


def test_Load_UB_says_when_the_calibration_of_its_file_cannot_be_used_and_keeps_the_one_in_use(window, tmp_path, monkeypatch):
    name, saved = savedUnder(window, tmp_path, monkeypatch, {})
    with open(name) as f:
        blob = json.load(f)
    blob['panelCalibration'] = {'distance': 500.0}                  # settings of before the change of the distance
    with open(name, 'w') as f:
        json.dump(blob, f)
    df, before = loadedLater(window, tmp_path, name, CALIBRATED)
    asked, = window.asked
    assert 'cannot be put on these files' in asked and 'absolute distance' in asked and 'Apply it?' in asked
    assert flatPanel.CALIBRATION == CALIBRATED and window.sampleTab.ubApplied and window.complaints == []
    np.testing.assert_allclose(angles(df)[0], before[0], atol=1e-12)


def test_Load_UB_of_DMC_takes_no_panel_calibration(window, tmp_path, monkeypatch):
    name, saved = savedUnder(window, tmp_path, monkeypatch, CALIBRATED)
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)
    df, before = loadedLater(window, tmp_path, name, {})
    assert window.asked == [] and flatPanel.CALIBRATION == {}
    np.testing.assert_allclose(angles(df)[0], before[0], atol=1e-12)


def test_Refine_UB_says_why_it_refuses_reflections_along_one_line_without_the_crash_box(window, tmp_path, monkeypatch):
    """Found by a crash test: "UB refinement failed. ValueError: ...", with the traceback."""
    from DMCpyZEBRA.gui import dmc_gui
    crashes = []
    monkeypatch.setattr(dmc_gui, 'reportException', lambda parent, what: crashes.append(what))
    load(window, made(tmp_path))
    ub = np.asarray(window.ds[0].sample.UB, float)
    tab = window.ubTab
    tab.peaks = [{'state': 'found', 'satellite': False, 'hkl': h, 'q': list(ub @ np.asarray(h, float))} for h in ([1, 0, 0], [2, 0, 0])]
    tab._fillPeakTable()
    quiet(tab.refineUB)
    assert crashes == [] and len(window.complaints) == 1 and 'all along one line' in window.complaints[0]
    assert tab.refined is None


# --- 8, 9. the mode after loading, and chi of the files

def test_the_mode_cannot_be_changed_after_loading(tmp_path):
    df = made(tmp_path)
    with pytest.raises(AttributeError, match='instrGeometry.*after loading'):
        df.instrGeometry = 'bi'
    assert df.instrGeometry == 'nb'


def parked(folder, *chis):
    return [made(folder, 'zebra2026n%06d.hdf' % i, chi=chi) for i, chi in enumerate(chis, start=1)]


@pytest.mark.parametrize('name', sorted(IN_HKL))
def test_files_with_chi_parked_at_0_and_at_180_are_not_cut_together_in_hkl(tmp_path, name):
    import matplotlib.pyplot as plt
    files = parked(tmp_path, 180.0, 0.0)
    with pytest.warns(UserWarning, match='zebra2026n000002.hdf.*chi.*zebra2026n000001.hdf'):
        ds = DataSet.DataSet(files)
    with pytest.raises(ValueError, match='chi.*zebra2026n000001.hdf'):
        quiet(IN_HKL[name], ds, True)
    quiet(IN_HKL[name], ds, False)
    plt.close('all')


@pytest.mark.parametrize('chis', [(180.0, 180.0), (0.0, 0.0), (180.0, -180.0), (180.0, 180.05)])
def test_files_with_chi_parked_at_one_place_are(tmp_path, chis):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ds = DataSet.DataSet(parked(tmp_path, *chis))
    quiet(ds.binData3D, 0.06, 0.06, 0.06, rlu=True)


def test_bisecting_scans_may_have_any_chi(tmp_path):
    files = [made(tmp_path, 'zebra2026n%06d.hdf' % i, **dict(BI, chi=chi)) for i, chi in ((1, 180.0), (2, 0.0))]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ds = DataSet.DataSet(files)
    quiet(ds.binData3D, 0.06, 0.06, 0.06, rlu=True)


def test_the_window_says_it_in_one_line(window, tmp_path):
    load(window, *parked(tmp_path, 180.0, 180.0, 0.0))
    text, = window.notes
    lines = [line for line in text.splitlines() if 'chi' in line]
    assert len(lines) == 1 and 'zebra2026n000003.hdf' in lines[0] and 'left out' not in text


def test_Load_UB_that_cannot_be_applied_leaves_the_height_zero_and_calibration_of_the_files(window, tmp_path, monkeypatch):
    """Found on DMC, here on ZEBRA: Load UB set the height and zero of its file, and the panel
    calibration the UB was saved with, before the UB was applied; when applying failed they stayed on the data. A height
    that is no number is refused before anything is set; when applying fails all the same, the files get back their
    height, zero and calibration (the failure is made up here)."""
    name, saved = savedUnder(window, tmp_path, monkeypatch, CALIBRATED)
    with open(name) as f:
        blob = json.load(f)
    for key, value, words in (('sampleHeight_m', float('nan'), 'finite'), ('sampleHeight_m', 0.002, 'Loading the UB')):
        blob[key] = value
        blob['twoThetaZero_deg'] = 0.1
        with open(name, 'w') as f:
            json.dump(blob, f)
        if words == 'Loading the UB':
            def broken(*args, **kwargs):
                raise RuntimeError('applying fails (made up for this test)')
            monkeypatch.setattr(UB, 'applyToDataSet', broken)
        window.complaints.clear()
        df, before = loadedLater(window, tmp_path, name, {}, answer=True)
        assert len(window.complaints) == 1 and words in window.complaints[0], window.complaints
        assert flatPanel.CALIBRATION == {} and flatPanel.calibrationOf(df) == {}
        np.testing.assert_allclose(angles(df)[0], before[0], atol=1e-12)
        assert angles(df)[2] == before[2] and float(df.sampleOffsetZ) == 0.0 and float(df.twoThetaOffset) == 0.0
