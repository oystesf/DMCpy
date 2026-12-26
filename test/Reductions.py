# SPDX-License-Identifier: MPL-2.0
"""Reductions of made-up scans and subtraction of a background. The files are written here with known counts and monitors; no data needed."""
import pytest as _pytest
_pytest.skip("DMC's files: this package reads ZEBRA files only", allow_module_level=True)

import contextlib
import io
import os
import warnings
import numpy as np
import h5py
import pytest
import matplotlib
matplotlib.use('Agg')
import DMCpyZEBRA
from DMCpyZEBRA import DataFile, DataSet, Integration, UB

CELL = np.array([7.0, 7.0, 18.0, 90.0, 90.0, 120.0])
STEPS = 8
EQUAL = np.full(STEPS, 1.0e5, np.float32)
UNEQUAL = 1.0e5 * (1 + 0.05 * np.arange(STEPS)).astype(np.float32)
TABLE = 1.0 + 0.2 * np.random.default_rng(7).standard_normal((128, 1152)).clip(-2, 2)
TEXT = {'entry/start_time': b'2019-11-28 13:48:32', 'entry/title': b'made here', 'entry/sample/name': b'nothing',
        'entry/monitor/mode': b'monitor', 'entry/proposal_id': b'0', 'entry/user/name': b'nobody', 'entry/user/email': b'none'}
NUMBER = ['curvature', 'curvature_vertical', 'goniometer_lower', 'goniometer_upper', 'rotation_angle', 'takeoff_angle',
          'translation_lower', 'translation_upper', 'wavelength_raw']
PLANE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
EDGES = np.arange(-5.0, 5.0, 0.05)
LINE = dict(P1=np.array([0.124, -2.741, -0.002]), P2=np.array([0.151, -3.341, -0.003]), rlu=False, width=0.4, widthZ=0.4, stepSize=0.02)


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def write(path, counts, monitor):
    with h5py.File(path, 'w') as f:
        for key, value in TEXT.items():
            f[key] = np.array([value])
        for key in NUMBER:
            f['entry/DMC/monochromator/' + key] = np.array([1.0], np.float32)
        f['entry/DMC/monochromator/wavelength'] = np.array([2.45], np.float32)
        f['entry/DMC/detector/detector_position'] = np.array([-4.0], np.float32)
        f['entry/DMC'].attrs['NX_class'] = np.bytes_('NXinstrument')
        f['entry/DMC/detector/summed_counts'] = counts.sum(axis=(1, 2))
        f['entry/monitor/preset'] = np.zeros(len(counts), np.float32)
        f['entry/monitor/time'] = np.full(len(counts), 28.5, np.float32)
        f['entry/monitor/monitor1'] = np.full(len(counts), 5.0e5, np.float32)
        f['entry/monitor/monitor2'] = np.asarray(monitor, np.float32)
        f['entry/sample/rotation_angle'] = np.linspace(50.0, 53.5, len(counts)) if len(counts) > 1 else np.array([10.0])
        f.create_group('entry/data')
        f['entry/DMC/detector/data'] = counts if len(counts) > 1 else counts[0]


@pytest.fixture
def load(tmp_path, monkeypatch):
    """load(monitor, ...): a data set with one scan for every list of monitors (one monitor: a powder file); .counted holds the counts in the files."""
    monkeypatch.setitem(DMCpyZEBRA.calibrationDict, 2019, {'limits': np.array([0]), 'names': ['made'], 'made': TABLE.copy()})

    def make(*monitors, seed=0, mean=4.0):
        counted = [np.random.default_rng([seed, i]).poisson(mean, (len(monitors[i]), 128, 1152)).astype(np.int32) for i in range(len(monitors))]
        files = []
        for counts, monitor in zip(counted, monitors):
            path = os.path.join(str(tmp_path), 'dmc2019n%06d.hdf' % len(os.listdir(str(tmp_path))))
            write(path, counts, monitor)
            files.append(quiet(DataFile.loadDataFile, path, unitCell=CELL))
        ds = DataSet.DataSet(files)
        ds.counted = counted
        return ds
    return make


def reductions(ds):
    ub = UB.rotationFromVector([0.1, -0.2, 0.3]) @ UB.bMatrix(list(CELL))
    return {'cut1D': lambda: ds.cut1D(**LINE),
            'cutQPlane': lambda: ds.cutQPlane(points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES),
            'binData3D': lambda: ds.binData3D(0.2, 0.2, 0.2, rlu=False),
            'integrate': lambda: Integration.integrate(ds, ub, [(1, -2, 0), (1, -2, 1), (1, -3, 0), (1, -3, 1)])}


# ------------------------------------------------ A3 or the monitor does not fit the counts
@pytest.mark.parametrize('reduction', ['cut1D', 'cutQPlane', 'binData3D', 'integrate'])
@pytest.mark.parametrize('kind', ['A3', 'monitor'])
def test_a_list_shorter_than_the_counts_is_refused(load, kind, reduction):
    ds = load(EQUAL)
    wrong = np.array(getattr(ds[0], kind))[:-1]
    setattr(ds[0], kind, wrong)
    with pytest.raises(ValueError, match='%s.*%d steps.*%s has %d value' % (ds[0].fileName, STEPS, kind, len(wrong))):
        quiet(reductions(ds)[reduction])


@pytest.mark.parametrize('kind', ['A3', 'monitor'])
def test_a_list_longer_than_the_counts_is_cut_to_the_steps_with_one_warning(load, kind):
    ds = load(UNEQUAL)
    wanted = quiet(ds.cut1D, **LINE)
    values = np.array(getattr(ds[0], kind))
    setattr(ds[0], kind, np.append(values, 2 * values[-1]))     # an aborted scan: one value more than steps
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = ds.cut1D(**LINE)
        again = ds.cut1D(**LINE)
    said = [str(w.message) for w in caught if 'are used' in str(w.message)]
    assert said == ['%s: %s has %d values for %d steps; the first %d are used.' % (ds[0].fileName, kind, STEPS + 1, STEPS, STEPS)]
    assert all(np.array_equal(a, b, equal_nan=True) and np.array_equal(a, c, equal_nan=True) for a, b, c in zip(wanted, got, again))
    assert np.array_equal(getattr(ds[0], kind), values)


@pytest.mark.parametrize('how', ['subtractBkgRange', 'directSubtractDS'])
def test_an_aborted_scan_is_subtracted_as_if_its_monitor_fitted(load, how):
    def cut(longer):
        ds, background = load(UNEQUAL), load(UNEQUAL[::-1].copy(), seed=1)
        if longer:
            ds[0].monitor = np.append(ds[0].monitor, ds[0].monitor[-1])     # an aborted scan: a monitor value more than counts
        quiet(ds.subtractBkgRange, 0, 2) if how == 'subtractBkgRange' else quiet(ds.directSubtractDS, background)
        return quiet(ds.cut1D, **LINE)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(cut(False), cut(True)))


def test_plotDetector_refuses_a_monitor_that_does_not_fit(load):
    ds = load(EQUAL)
    ds[0].monitor = EQUAL[:1]
    with pytest.raises(ValueError, match='monitor has 1 value'):
        quiet(ds[0].plotDetector)


# ------------------------------------------------ subtraction of a background
def test_fewer_background_files_than_data_files_are_refused(load):
    ds, background = load(EQUAL, EQUAL), load(EQUAL, seed=1)
    with pytest.raises(ValueError, match='2 data files but only 1 background'):
        quiet(ds.directSubtractDS, background)
    assert not any(df.hasBackground for df in ds)


@pytest.mark.parametrize('which', ['range', 'direct'])
def test_the_raw_file_is_not_written_to(load, which):
    ds, background = load(EQUAL), load(EQUAL, seed=1)
    path = os.path.join(ds[0].folder, ds[0].fileName)
    call = (lambda **kw: quiet(ds.subtractBkgRange, 1, 4, **kw)) if which == 'range' else (lambda **kw: quiet(ds.directSubtractDS, background, **kw))
    with open(path, 'rb') as f:
        before = f.read()
    with pytest.raises(ValueError, match='saveToNewFile'):
        call(saveToFile=True)
    raw = os.path.join(ds[0].folder, 'raw_0.hdf')
    os.rename(path, raw)
    path, ds[0].fileName = raw, 'raw_0.hdf'
    with pytest.raises(ValueError, match='raw_0.hdf'):
        call(saveToFile=True, saveToNewFile='raw.hdf')
    call(saveToFile=True, saveToNewFile='new.hdf')
    with open(path, 'rb') as f:
        assert f.read() == before
    assert ds[0].fileName == 'new_0.hdf' and os.path.exists(os.path.join(ds[0].folder, 'new_0.hdf'))


@pytest.mark.parametrize('second', ['range', 'direct'])
@pytest.mark.parametrize('first', ['range', 'direct', 'range in a file'])
def test_a_second_subtraction_replaces_the_first(load, first, second):
    ds, once, background = load(EQUAL), load(EQUAL), load(EQUAL, seed=1)
    subtract = {'range': lambda x: quiet(x.subtractBkgRange, 4, 7), 'direct': lambda x: quiet(x.directSubtractDS, background),
                'range in a file': lambda x: quiet(x.subtractBkgRange, 4, 7, saveToFile=True, saveToNewFile='first.hdf')}
    if first == 'range' and second == 'range':
        quiet(ds.subtractBkgRange, 0, 3)
    else:
        subtract[first](ds)
    assert not np.array_equal(ds[0].counts, ds.counted[0])
    subtract[second](ds)
    subtract[second](once)
    assert np.array_equal(ds[0].counts, once[0].counts)


def test_a_background_that_was_subtracted_itself_is_taken_raw(load):
    ds, background, other = load(EQUAL), load(EQUAL, seed=1), load(EQUAL, seed=2)
    quiet(background.directSubtractDS, other)
    quiet(ds.directSubtractDS, background)
    assert np.array_equal(ds[0].counts, ds.counted[0] - background.counted[0])


@pytest.mark.parametrize('start,end', [(3, 3), (5, 2), (STEPS, STEPS + 4)])
def test_an_empty_range_is_refused(load, start, end):
    ds = load(EQUAL)
    with pytest.raises(ValueError, match='%d to %d holds no step' % (start, end)):
        quiet(ds.subtractBkgRange, start, end)
    assert not ds[0].hasBackground and np.array_equal(ds[0].counts, ds.counted[0])


def again(df):
    return quiet(DataFile.loadDataFile, os.path.join(df.folder, df.fileName), unitCell=CELL)


@pytest.mark.parametrize('save', [False, True])
def test_a_range_is_scaled_with_the_monitor_of_every_step(load, save):
    ds = load(UNEQUAL, 0.7 * EQUAL)
    quiet(ds.subtractBkgRange, 2, 5, **(dict(saveToFile=True, saveToNewFile='new.hdf') if save else {}))
    rate = ds.counted[0][2:5].sum(axis=0) / float(UNEQUAL[2:5].sum())       # per unit monitor, from the first file for all
    for df, counts in zip(ds, ds.counted):
        wanted = counts - rate * df.monitor.reshape(-1, 1, 1)
        assert np.allclose(df.counts, wanted, rtol=1e-6, atol=1e-6)
        assert np.allclose(df.background, rate * df.monitor.reshape(-1, 1, 1), rtol=1e-6)
        if save:
            assert np.allclose(again(df).counts, wanted, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('save', [False, True])
def test_another_data_set_is_scaled_with_the_monitors(load, save):
    ds, background = load(UNEQUAL), load(0.7 * EQUAL, seed=1)
    quiet(ds.directSubtractDS, background, **(dict(saveToFile=True, saveToNewFile='new.hdf') if save else {}))
    wanted = ds.counted[0] - background.counted[0] * (UNEQUAL / (0.7 * EQUAL)).reshape(-1, 1, 1)
    assert np.allclose(ds[0].counts, wanted, rtol=1e-6, atol=1e-6)
    if save:
        assert np.allclose(again(ds[0]).counts, wanted, rtol=1e-6, atol=1e-6)


def test_equal_monitors_give_what_they_gave(load):
    ds, background = load(EQUAL), load(EQUAL, seed=1)
    quiet(ds.directSubtractDS, background)
    assert np.array_equal(ds[0].counts, ds.counted[0] - background.counted[0])
    quiet(ds.subtractBkgRange, 2, 5)
    frame = ds.counted[0][2:5].mean(axis=0) / EQUAL[2:5].mean(axis=0) * EQUAL[0]
    assert np.array_equal(ds[0].counts, ds.counted[0] - frame)


def variance(ds, background, which):
    """What was counted, and the scaled variance of what was subtracted, with a loop over the steps."""
    out = []
    for i, (df, counts) in enumerate(zip(ds, ds.counted)):
        m = np.asarray(df.monitor, float)
        if which == 'range':
            added = [m[s] ** 2 * ds.counted[0][2:5].sum(axis=0) / float(UNEQUAL[2:5].sum()) ** 2 for s in range(STEPS)]
        else:
            added = [(m[s] / float(background[i].monitor[s])) ** 2 * background.counted[i][s] for s in range(STEPS)]
        out.append(counts + np.array(added))
    return out


@pytest.mark.parametrize('kernel', ['numba', 'numpy'])
@pytest.mark.parametrize('which', ['range', 'direct', 'direct in a file'])
def test_the_errors_after_a_subtraction_are_those_of_what_was_counted(load, monkeypatch, which, kernel):
    if kernel == 'numpy':
        monkeypatch.setattr(DMCpyZEBRA._numba, 'HAS_NUMBA', False)
    ds, background, counted = load(UNEQUAL, EQUAL), load(0.7 * EQUAL, EQUAL, seed=1), load(UNEQUAL, EQUAL)
    if which == 'range':
        quiet(ds.subtractBkgRange, 2, 5)
    else:
        quiet(ds.directSubtractDS, background, **({} if which == 'direct' else dict(saveToFile=True, saveToNewFile='new.hdf')))
    # the same scans with the variance as their counts: the errors of these are the square roots of what is summed
    for df, v in zip(counted, variance(ds, background, which)):
        df._counts = v
    calls = {'cut1D': lambda x: x.cut1D(**LINE), 'binData3D': lambda x: x.binData3D(0.2, 0.2, 0.2, rlu=False)}
    for name, call in calls.items():
        got, wanted = quiet(call, ds)[2], quiet(call, counted)[2]
        assert np.isfinite(wanted).sum() > 20 and np.allclose(got, wanted, rtol=1e-5, equal_nan=True), name
    ax = [quiet(x.plotQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES)[0] for x in (ds, counted)]
    assert np.allclose(ax[0].variance, ax[1].intensity, rtol=1e-5)


def test_the_errors_of_a_powder_pattern_after_a_subtraction_are_those_of_what_was_counted(load):
    ds, background, counted = load(EQUAL[:1]), load(0.5 * EQUAL[:1], seed=1), load(EQUAL[:1])
    quiet(ds.directSubtractDS, background)
    counted[0]._counts = ds.counted[0] + 4.0 * background.counted[0]        # twice the monitor: four times the variance
    got, wanted = quiet(ds.sumDetector), quiet(counted.sumDetector)
    assert len(wanted[2]) > 100 and np.allclose(got[2], wanted[2], rtol=1e-6)
    assert not np.allclose(got[1], wanted[1], rtol=1e-3)


def test_the_errors_of_a_saved_subtraction_that_is_loaded_as_powder(load):
    ds, background = load(UNEQUAL), load(0.7 * EQUAL, seed=1)
    quiet(ds.directSubtractDS, background, saveToFile=True, saveToNewFile='new.hdf')
    path = os.path.join(ds[0].folder, ds[0].fileName)
    got, wanted = [DataSet.DataSet([quiet(DataFile.loadDataFile, path, unitCell=CELL, forcePowder=True)]) for _ in range(2)]
    wanted[0]._counts = variance(ds, background, 'direct')[0].sum(axis=0)
    wanted[0].hasBackground = False                      # the variance in the place of the counts, with the errors of counts
    assert np.allclose(quiet(got.sumDetector)[2], quiet(wanted.sumDetector)[2], rtol=1e-6)
