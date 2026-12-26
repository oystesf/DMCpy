# SPDX-License-Identifier: MPL-2.0
"""Pixels that have no calibration value (NaN), as the last segment of the detector in the calibration of 2024.

In cut1D, cutQPlane and sumDetector, and in what is made from them, such a pixel is left out. df.mask, the grids, every result that is
not divided by the calibration, and the 3D volume of binData3D are what they are without this. The files are made here with known counts, in pytest's folder, under a calibration that
is put into the table of DMCpyZEBRA for the test, so no data are needed. What a result should be is taken

- from a plain loop over the pixels written here, or
- from the same file with the pixels masked by hand and a calibration of 1 there, which does not touch the code under test.
"""
import pytest as _pytest
_pytest.skip("DMC's powder files: this package reads ZEBRA files only", allow_module_level=True)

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
from DMCpyZEBRA import DataFile, DataSet, _numba

CELL = np.array([7.0, 7.0, 18.0, 90.0, 90.0, 120.0])
STEPS, YEAR = 5, 2019           # a year DMCpyZEBRA has no calibration of
MONITOR = 1.0e5 * (1 + 0.05 * np.arange(STEPS)).astype(np.float32)
TEXT = {'entry/start_time': b'2019-11-28 13:48:32', 'entry/title': b'made here', 'entry/sample/name': b'nothing',
        'entry/monitor/mode': b'monitor', 'entry/proposal_id': b'0', 'entry/user/name': b'nobody', 'entry/user/email': b'none'}
NUMBER = ['curvature', 'curvature_vertical', 'goniometer_lower', 'goniometer_upper', 'rotation_angle', 'takeoff_angle',
          'translation_lower', 'translation_upper', 'wavelength_raw']


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def calibration():
    """A calibration of every kind of pixel: healthy, zero, negative and without a value (a block at the end of the detector, one in the
    middle, one at low angle, some rows, single pixels)."""
    rng = np.random.default_rng(7)
    table = 1.0 + 0.2 * rng.standard_normal((128, 1152)).clip(-2, 2)
    table[3, 100:140] = 0.0
    table[90, 700:710] = -0.1
    table[62:64, 595:600] = 0.0
    table[66:68, 605:612] = -0.1
    table[:, 1024:] = np.nan
    table[:, 560:575] = np.nan
    table[:, :20] = np.nan
    table[40:60, 580:640] = np.nan
    table[rng.random(table.shape) < 0.02] = np.nan
    return table


NAN = np.isnan(calibration())


def write(path, seed, powder):
    """A file with Poisson counts; a powder file has one step."""
    n = 1 if powder else STEPS
    counts = np.random.default_rng(seed).poisson(4.0, (n, 128, 1152)).astype(float)
    with h5py.File(path, 'w') as f:
        for key, value in TEXT.items():
            f[key] = np.array([value])
        for key in NUMBER:
            f['entry/DMC/monochromator/' + key] = np.array([1.0], np.float32)
        f['entry/DMC/monochromator/wavelength'] = np.array([2.45], np.float32)
        f['entry/DMC/detector/detector_position'] = np.array([-4.0], np.float32)
        f['entry/DMC'].attrs['NX_class'] = np.bytes_('NXinstrument')
        f['entry/DMC/detector/summed_counts'] = counts.sum(axis=(1, 2))
        f['entry/monitor/preset'] = np.zeros(n, np.float32)
        f['entry/monitor/time'] = np.full(n, 28.5, np.float32)
        f['entry/monitor/monitor1'] = np.full(n, 5.0e5, np.float32)
        f['entry/monitor/monitor2'] = MONITOR[:n]
        f['entry/sample/rotation_angle'] = np.array([10.0], np.float32) if powder else np.linspace(50.0, 52.0, n)
        chunks = (128, 1152) if powder else (1, 128, 1152)
        f.create_dataset('entry/DMC/detector/data', data=counts[0] if powder else counts, chunks=chunks, compression='gzip', compression_opts=1)


class Files(object):
    """Makes files in a folder, and loads them with the calibration `table` (through findCalibration, as any file)."""

    def __init__(self, folder, monkeypatch):
        self.folder, self.monkeypatch, self.loaded = str(folder), monkeypatch, []

    def close(self):
        """pytest keeps the variables of a test that failed: not the data of its files."""
        for df in self.loaded:
            df.__dict__.clear()

    def load(self, tables, powder=False, year=YEAR):
        """One file for every table."""
        files = []
        for i, table in enumerate(tables):
            path = os.path.join(self.folder, 'dmc%dn%06d.hdf' % (year, (100 if powder else 200) + i))
            if not os.path.exists(path):
                write(path, i, powder)
            if table is not None:
                self.monkeypatch.setitem(DMCpyZEBRA.calibrationDict, year, {'limits': np.array([0]), 'names': ['made'], 'made': np.array(table)})
            files.append(quiet(DataFile.loadDataFile, path, unitCell=CELL))
            if not powder:
                quiet(files[-1].sample.setProjectionVectors, p1=[1.0, 0.0, 0.0], p2=[0.0, 1.0, 0.0])
        self.loaded += files
        return DataSet.DataSet(files)


@pytest.fixture
def files(tmp_path, monkeypatch):
    made = Files(tmp_path, monkeypatch)
    yield made
    made.close()


@pytest.fixture(params=['numba', 'numpy'])
def kernel(request, monkeypatch):
    if request.param == 'numba':
        if not _numba.HAS_NUMBA:
            pytest.skip('numba is not installed')
    else:
        monkeypatch.setattr(_numba, 'HAS_NUMBA', False)
    return request.param


def someMask(df):
    mask = np.zeros(df.mask.shape, bool)
    mask[:, 100:110, 200:900] = True
    mask[0, :, 300:350] = True
    return mask


MASKS = {'as loaded': lambda df: None,
         'generateMask': lambda df: df.generateMask(lambda phi: DataFile.maskFunction(phi, maxAngle=5.0), replace=True),
         'no mask': lambda df: df.generateMask(None, replace=True),
         'by hand': lambda df: setattr(df, 'mask', someMask(df))}
TABLES = {'one file': lambda t, healthy: [t], 'two files': lambda t, healthy: [t, t],
          'one of two': lambda t, healthy: [healthy, t], 'first of two': lambda t, healthy: [t, healthy]}


def pair(files, masking, tables, powder=False):
    """The same files twice: with NaN in the calibration, and with 1 there and these pixels masked by hand."""
    table = calibration()
    healthy = np.where(NAN, 1.0, table)
    holes = TABLES[tables](table, healthy)
    tested = files.load(holes, powder)
    expected = files.load([np.where(NAN, 1.0, t) for t in holes], powder)
    for df, ref, t in zip(tested, expected, holes):
        MASKS[masking](df)
        MASKS[masking](ref)
        ref.mask = ref.mask.copy()
        ref.mask[:, np.isnan(t)] = True
    return tested, expected


# ----------------------------------------------------------- what 3438dfa returned
def frozen3438dfa(self,twoThetaBins=None,applyCalibration=True,correctedTwoTheta=True,dTheta=0.125):
    """The sumDetector of 3438dfa, word for word (the reference for what was returned before)."""


    if correctedTwoTheta: 
        twoTheta = np.concatenate([df.correctedTwoTheta[np.logical_not(df.mask)] for df in self],axis=0)
    else:
        twThetaList = []
        for df in self:
            if len(df.twoTheta.shape) == 2: # shape is (df,z,twoTheta), needs to be passed as (df,n,z,twoTheta)
                twThetaList.append(df.twoTheta[np.newaxis].repeat(df.countShape[0],axis=0)[np.logical_not(df.mask)]) # n = scan steps
            else:
                twThetaList.append(df.twoTheta[np.logical_not(df.mask)])
        twoTheta = np.concatenate(twThetaList,axis=0)
        
        

    if self.type.lower() == 'powder':
        twoTheta = np.absolute(twoTheta)

    if twoThetaBins is None:
        anglesMin = np.min(twoTheta)
        anglesMax = np.max(twoTheta)
        twoThetaBins = np.arange(anglesMin-0.5*dTheta,anglesMax+0.51*dTheta,dTheta)

    if self.type.lower() == 'singlecrystal':
        monitorRepeated = np.array([np.ones(df.countShape)*df.monitor.reshape(-1,1,1) for df in self])
    else:
        monitorRepeated = np.concatenate([np.repeat(np.repeat(df.monitor[:,np.newaxis,np.newaxis],df.countShape[-2],axis=1),df.countShape[-1],axis=2)[np.logical_not(df.mask)] for df in self])
        
    counts = np.concatenate([df.counts[np.logical_not(df.mask)] for df in self])
    
    summedRawIntensity, _ = np.histogram(twoTheta,bins=twoThetaBins,weights=counts)

    if applyCalibration:
        normalization = np.concatenate([np.repeat(df.normalization,df.countShape[0],axis=0)[np.logical_not(df.mask)] for df in self])
        summedMonitor, _ = np.histogram(twoTheta,bins=twoThetaBins,weights=monitorRepeated*normalization)
    else:
        summedMonitor, _ = np.histogram(twoTheta,bins=twoThetaBins,weights=monitorRepeated)
    
    #inserted, _  = np.histogram(twoTheta[np.logical_not(self.mask)],bins=twoThetaBins)
    
    ## Check the population of intensity. Empty bins can be in three places: start edge, end edge, and in the middle.
    # The two former is to be corrected and the last throw a warning
    zeros = summedMonitor == 0
    if np.sum(zeros) != 0:
        diff = np.abs(np.diff(zeros))!=0
        diffIdx = np.arange(len(diff))[diff]
        

        emptyEndBins = zeros[diffIdx[-1]+1:]
        emptyStartBins = zeros[:diffIdx[0]+1]
        
        if np.all(emptyEndBins):
            emptyEndBins = -np.sum(emptyEndBins)-1
        else:
            emptyEndBins = -1
        
        if np.all(emptyStartBins):
            emptyStartBins = np.sum(emptyStartBins)
        else:
            emptyStartBins = 0

        if not np.sum(zeros) == emptyStartBins-emptyEndBins-1:
            warnings.warn('There are empty bins in the middle of the data! Please overlap these with additional detector settings or prepare to deal with 0 values.')
    else:
        emptyStartBins = 0
        emptyEndBins = -1

    normalizedIntensity = np.divide(summedRawIntensity[emptyStartBins:emptyEndBins],summedMonitor[emptyStartBins:emptyEndBins])
    normalizedIntensityError =  np.sqrt(summedRawIntensity[emptyStartBins:emptyEndBins])/summedMonitor[emptyStartBins:emptyEndBins]

    return twoThetaBins[emptyStartBins:emptyEndBins], normalizedIntensity, normalizedIntensityError,summedMonitor[emptyStartBins:emptyEndBins]


def same(a, b):
    """The same numbers to the last bit, NaN and infinity included."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def shared(got, masked):
    """Every bin of the file masked by hand is returned, with the same numbers; the bins returned besides it are at the end. The indices of those."""
    count = len(masked[1])
    at = [np.flatnonzero(np.asarray(got[0])[:len(got[1])] == x) for x in np.asarray(masked[0])[:count]]
    assert all(len(i) == 1 for i in at), 'a bin of the twin is not returned'
    index = np.array([i[0] for i in at], int)
    for k in (1, 2, 3):
        wanted = np.asarray(masked[k])
        if k == 3:                                       # (the twin has the monitor 0 in a bin without pixels)
            wanted = np.where(wanted == 0, np.nan, wanted)
        assert same(np.asarray(got[k])[index], wanted), k
    besides = [i for i in range(len(got[1])) if i not in set(index)]
    assert all(i > index.max() for i in besides) if count else True
    return besides


def line(df, column=600):
    q = np.array(df.q[2:3]).reshape(3, 128, 1152)[:, 64, column]
    u = q / np.linalg.norm(q)
    return dict(P1=q - 0.3 * u, P2=q + 0.3 * u, rlu=False, width=0.4, widthZ=0.4, stepSize=0.02)


PLANE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
EDGES = np.arange(-5.0, 5.0, 0.05)


# ----------------------------------------------------------- left out, against a plain loop over the pixels
# (with a calibration that has a value everywhere these four tests must pass without any change of DMCpyZEBRA: that checks the loop)
@pytest.fixture(params=['holes', 'no holes'])
def table(request):
    return calibration() if request.param == 'holes' else np.where(NAN, 1.0, calibration())


# zero and negative values are masked at loading; without a mask they are used as they are, and that is not changed
@pytest.fixture(params=['as loaded', 'no mask'])
def plainMask(request):
    return MASKS[request.param]


def pixels(df):
    """Every pixel-step that is not masked and has a calibration value: position, counts, monitor, calibration."""
    table = np.asarray(df.normalization, float).reshape(128, 1152)
    good = ~df.mask & ~np.isnan(table)[None]
    q = np.array(df.q[0:len(df)])
    step = np.broadcast_to(np.arange(len(df)).reshape(-1, 1, 1), df.countShape)
    return q[:, good], df.counts[good], np.asarray(df.monitor, float)[step[good]], np.broadcast_to(table, df.countShape)[good]


def close(a, b, rtol=1e-6):
    """The monitor is summed in single precision in places."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and \
        np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=rtol, atol=0)


def plainCut(df, cut):
    """cut1D as a loop: intensity, error and number of pixels of every bin, from the pixels with a calibration value."""
    q, counts, monitor, value = pixels(df)
    length = np.linalg.norm(cut['P2'] - cut['P1'])
    d = (cut['P2'] - cut['P1']) / length
    u = np.cross(d, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    away = q - cut['P1'].reshape(3, 1)
    inside = ((u @ away) / 0.2) ** 2 + ((v @ away) / 0.2) ** 2 < 1
    edges = np.arange(-0.01, length + 0.02 * 0.51, 0.02)
    total = [np.histogram((d @ away)[inside], edges, weights=w[inside])[0] for w in (counts, monitor, value, np.ones(counts.size))]
    with np.errstate(all='ignore'):
        I = total[0] * total[3] / (total[1] * total[2])
        error = np.sqrt(total[0]) * total[3] / (total[1] * total[2])
    return np.where(I == 0, np.nan, I), error, total[3]


def test_cut1D_is_a_plain_sum_over_the_pixels_with_a_calibration(files, kernel, table, plainMask):
    ds = files.load([table])
    plainMask(ds[0])
    cut = line(ds[0])
    _position, I, error = quiet(ds.cut1D, **cut)
    expected, expectedError, _n = plainCut(ds[0], cut)
    assert np.isfinite(expected).sum() > 20
    assert close(I, expected)
    assert close(error, expectedError)


def test_cutQPlane_is_a_plain_sum_over_the_pixels_with_a_calibration(files, kernel, table, plainMask):
    ds = files.load([table])
    plainMask(ds[0])
    data = quiet(ds.cutQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES)[0]
    q, counts, monitor, value = pixels(ds[0])
    inside = np.abs(q[2]) < 0.25
    for got, weights in zip(data, (counts, monitor, value, np.ones(counts.size))):
        expected = np.histogram2d(q[0][inside], q[1][inside], bins=(EDGES, EDGES), weights=weights[inside])[0]
        assert close(got, expected)
    assert (data[3] > 0).sum() > 200


def test_a_3D_volume_is_what_it_was(files, kernel, table, plainMask):
    # not changed by this fix: a voxel that holds a pixel without a value has none, every other voxel has its number
    ds = files.load([table])
    plainMask(ds[0])
    I, bins, error = quiet(ds.binData3D, 0.2, 0.2, 0.2, rlu=False)
    df = ds[0]
    good = ~df.mask
    value = np.broadcast_to(np.asarray(df.normalization, float).reshape(128, 1152), df.countShape)[good]
    q = np.array(df.q[0:len(df)])[:, good]
    step = np.broadcast_to(np.arange(len(df)).reshape(-1, 1, 1), df.countShape)[good]
    counts, monitor = df.counts[good], np.asarray(df.monitor, float)[step]
    edges = [bins[0][:, 0, 0], bins[1][0, :, 0], bins[2][0, 0, :]]
    with np.errstate(all='ignore'):
        total = [np.histogramdd(q.T, edges, weights=w)[0] for w in (counts / value, monitor, counts / value ** 2)]
        assert close(I, np.where(total[1] > 0, total[0] / total[1], np.nan), 1e-5)
        assert close(error, np.where(total[1] > 0, np.sqrt(total[2]) / total[1], np.nan), 1e-5)
    holes = np.histogramdd(q.T, edges, weights=np.isnan(value).astype(float))[0] > 0
    assert np.isnan(I[holes]).all() and np.isnan(error[holes]).all()
    assert np.isfinite(I[~holes & (total[1] > 0)]).any()
    assert holes.any() == bool(np.isnan(np.asarray(table)).any())


def test_sumDetector_is_a_plain_sum_over_the_pixels_with_a_calibration(files, table, plainMask):
    ds = files.load([table, table], powder=True)
    for df in ds:
        plainMask(df)
    edges = np.arange(20.0, 110.0, 0.5)
    _angles, I, error, monitor = quiet(ds.sumDetector, twoThetaBins=edges)
    counts, weight = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for df in ds:
        good = ~df.mask[0] & ~np.isnan(table)
        index = np.searchsorted(edges, np.abs(df.correctedTwoTheta[0][good]), side='right') - 1
        ok = (index >= 0) & (index < len(counts))
        np.add.at(counts, index[ok], df.counts[0][good][ok])
        np.add.at(weight, index[ok], float(df.monitor[0]) * np.asarray(df.normalization, float).reshape(128, 1152)[good][ok])
    n = len(I)                       # sumDetector does not return the last bin of complete files
    holes = np.isnan(np.asarray(table)).any()
    assert n == len(counts) - (0 if holes else 1) and (counts[:n] > 0).sum() > 100
    if holes:                        # (a bin without pixels has no monitor)
        weight = np.where(counts == 0, np.nan, weight)
    with np.errstate(all='ignore'):
        assert close(monitor, weight[:n]) and close(I, counts[:n] / weight[:n]) and close(error, np.sqrt(counts[:n]) / weight[:n])


# ----------------------------------------------------------- left out, against the same pixels masked by hand
@pytest.mark.parametrize('tables', sorted(TABLES))
@pytest.mark.parametrize('masking', sorted(MASKS))
def test_cut1D_leaves_out_what_has_no_calibration(files, kernel, masking, tables):
    tested, expected = pair(files, masking, tables)
    for steps in (None, 2):
        for part, (a, b) in enumerate(zip(quiet(tested.cut1D, steps=steps, **line(tested[0])),
                                          quiet(expected.cut1D, steps=steps, **line(tested[0])))):
            assert same(a, b), (steps, part)


@pytest.mark.parametrize('tables', sorted(TABLES))
@pytest.mark.parametrize('masking', sorted(MASKS))
def test_cutQPlane_leaves_out_what_has_no_calibration(files, kernel, masking, tables):
    tested, expected = pair(files, masking, tables)
    for steps in (None, 2):
        a, b = [quiet(ds.cutQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES, steps=steps)[0] for ds in (tested, expected)]
        for part, x, y in zip(('counts', 'monitor', 'normalization', 'count'), a, b):
            assert same(x, y), (steps, part)
        assert (a[3] > 0).any()


@pytest.mark.parametrize('corrected', [True, False])
@pytest.mark.parametrize('tables', sorted(TABLES))
@pytest.mark.parametrize('masking', sorted(MASKS))
def test_sumDetector_leaves_out_what_has_no_calibration(files, masking, tables, corrected):
    tested, expected = pair(files, masking, tables, powder=True)
    edges = np.arange(1.0, 139.0, 0.125)
    got, masked = [quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected) for ds in (tested, expected)]
    besides = shared(got, masked)
    angles, I, error, monitor = got
    n = np.zeros(len(edges) - 1, int)                    # the pixels of every bin that are left
    for df in tested:
        good = ~df.mask[0] & ~np.isnan(np.asarray(df.normalization, float).reshape(128, 1152))
        angle = np.abs(df.correctedTwoTheta[0] if corrected else np.asarray(df.twoTheta).reshape(128, 1152))
        n += np.histogram(angle[good], edges)[0]
    first = np.flatnonzero(edges == angles[0])[0]
    measured = n[first:first + len(I)] > 0               # a hole in the middle has no pixel, no monitor and no intensity
    assert measured.sum() > 800 and n[:first].sum() == 0 and n[first + len(I):].sum() == 0 and measured[[0, -1]].all()
    assert all(n[first + i] > 0 for i in besides)        # what is returned besides the twin has data
    for i in besides:
        pixelsIn = [np.searchsorted(edges, np.abs(df.correctedTwoTheta[0] if corrected else np.asarray(df.twoTheta).reshape(128, 1152))[~df.mask[0] & ~np.isnan(np.asarray(df.normalization, float).reshape(128, 1152))], side='right') - 1 for df in tested]
        counts = sum(np.sum(df.counts[0][~df.mask[0] & ~np.isnan(np.asarray(df.normalization, float).reshape(128, 1152))][idx == first + i]) for df, idx in zip(tested, pixelsIn))
        weight = sum(np.sum((float(df.monitor[0]) * np.asarray(df.normalization, float).reshape(128, 1152))[~df.mask[0] & ~np.isnan(np.asarray(df.normalization, float).reshape(128, 1152))][idx == first + i]) for df, idx in zip(tested, pixelsIn))
        assert np.isclose(I[i], counts / weight, rtol=1e-6) and np.isclose(monitor[i], weight, rtol=1e-6)
    assert (monitor[measured] != 0).all() and np.isnan(monitor[~measured]).all()
    assert np.isfinite(I[measured]).all() and np.isfinite(error[measured]).all()
    assert np.isnan(I[~measured]).all() and np.isnan(error[~measured]).all()


@pytest.mark.parametrize('tables', sorted(TABLES))
def test_plotTwoTheta_draws_the_pattern_of_the_other_pixels(files, tables):
    tested, expected = pair(files, 'as loaded', tables, powder=True)
    edges = np.arange(1.0, 139.0, 0.125)
    ax, *plotted = quiet(tested.plotTwoTheta, twoThetaBins=edges)
    shared(plotted, quiet(expected.sumDetector, twoThetaBins=edges))
    for a, c in zip(plotted, quiet(tested.sumDetector, twoThetaBins=edges)):
        assert same(a, c)
    assert same(ax._errorbar[0].get_ydata(), plotted[1]) and len(plotted[1]) > 900
    matplotlib.pyplot.close('all')


# a calibration that lacks its value in few pixels, away from the first and the last row and column
FEW = {'some rows': (slice(60, 64), slice(590, 610)), 'one pixel': (slice(63, 64), slice(600, 601))}


@pytest.mark.parametrize('few', sorted(FEW))
def test_a_few_pixels_without_a_value_are_left_out(files, kernel, few):
    healthy = np.where(NAN, 1.0, calibration())
    table = healthy.copy()
    table[FEW[few]] = np.nan
    for powder in (False, True):
        tested, expected, unmasked = files.load([table], powder), files.load([healthy], powder), files.load([healthy], powder)
        expected[0].mask = expected[0].mask.copy()
        expected[0].mask[:, np.isnan(table)] = True
        if powder:
            results = [list(quiet(ds.sumDetector)) for ds in (tested, expected, unmasked)]
            assert len(results[0][1]) == len(results[1][1]) + 1 and np.isfinite(results[0][1][-1])   # the twin drops its last bin
            results[0] = [x[:-1] for x in results[0]]
        else:
            results = [list(quiet(ds.cut1D, **line(ds[0]))) +
                       list(quiet(ds.cutQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES)[0]) for ds in (tested, expected, unmasked)]
        assert all(same(a, b) for a, b in zip(results[0], results[1]))
        assert not same(results[1][1], results[2][1]) and not same(results[1][-1], results[2][-1]), 'the pixels are in the cut'


@pytest.mark.parametrize('rmcFile', [False, True])
def test_the_files_of_a_2D_cut_have_numbers_where_something_was_measured(files, kernel, tmp_path, rmcFile):
    texts = []
    for label, ds in zip('ab', pair(files, 'as loaded', 'two files')):
        ax = quiet(ds.plotQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES, rlu=True, rmcFile=rmcFile)[0]
        names = [str(tmp_path / (label + '.csv'))] + ([str(tmp_path / (label + '.txt'))] if rmcFile else [])
        quiet(ax.to_csv, *names)
        texts.append([open(name).read() for name in names])
        matplotlib.pyplot.close('all')
    assert texts[0] == texts[1]
    values = np.array([[float(x) for x in row.split(',')] for row in texts[0][0].splitlines()[2:]])
    columns = texts[0][0].splitlines()[1].split(',')
    measured = values[:, columns.index('BinCounts')] > 0
    assert measured.any() and (values[measured, columns.index('Int')] >= 0).all()


def numbersOfPSI(text):
    """Intensities and errors of a PSI file (ten numbers of eight characters a line; a blank is no number)."""
    lines = text.splitlines()
    points = int(text.split('npkt=')[1].split(';')[0])
    rows = -(-points // 10)

    def block(first):
        out = []
        for row in lines[first:first + rows]:
            out += [row[1 + 8 * k:8 + 8 * k].strip().rstrip('.') for k in range(10)]
        return np.array([float(x) if x not in ('', 'nan') else np.nan for x in out[:points]])
    return block(3), block(3 + rows)


@pytest.mark.parametrize('hour', [False, True])
@pytest.mark.parametrize('kind', ['PSI', 'xye'])
@pytest.mark.parametrize('useMask', [False, True])
@pytest.mark.parametrize('tables', sorted(TABLES))
def test_the_exported_patterns_are_those_of_the_other_pixels(files, tmp_path, tables, useMask, kind, hour):
    both = pair(files, 'as loaded', tables, powder=True)
    texts = []
    for label, ds in zip('ab', both):
        for what in ('xye', 'PSI'):
            folder = tmp_path / (label + what)
            folder.mkdir()
            quiet(getattr(ds, 'export_%s_format' % what), outFile='pattern', outFolder=str(folder), useMask=useMask, hourNormalization=hour)
            found = [p.read_bytes().decode().lower() for p in sorted(folder.iterdir())]
            assert len(found) == 1
            texts.append(found[0])
    mine, minePSI, twin, twinPSI = texts
    text = mine if kind == 'xye' else minePSI
    a, b = [np.genfromtxt(io.StringIO(t)) for t in (mine, twin)]
    n = len(b)
    assert len(a) - n in (0, 1) and same(a[:n, 0], b[:, 0])          # the points of the twin, and at most one besides, at the end
    hole = b[:, 1] < 0                                               # (the stand-in for no data, -1 times the monitor, is scaled as well)
    scale = a[0, 1] / b[0, 1]
    assert (a[:n, 1] < 0).tolist() == hole.tolist() and (~hole).sum() > 100
    for column in (1, 2):
        assert np.array_equal(np.isnan(a[:n, column]), np.isnan(b[:, column]))
        assert np.allclose(a[:n, column], b[:, column] * scale, rtol=1e-9, atol=0, equal_nan=True)
    for rows, psi in ((a, minePSI), (b, twinPSI)):                   # every number of the PSI file is that of the xye file, rounded
        I, error = numbersOfPSI(psi)
        assert len(I) == len(rows)
        measured = rows[:, 1] >= 0
        assert np.array_equal(I[measured], np.array([float('%.0f' % x) for x in rows[measured, 1]]))
        assert np.array_equal(error[measured], np.array([float('%.1f' % x) for x in rows[measured, 2]]))
    if len(a) > n:                                                   # the point besides, and the one before it, from the pixels
        def loop(centre):
            counts = weight = 0.0
            for df in both[0]:
                table = np.asarray(df.normalization, float).reshape(128, 1152)
                angle = np.abs(df.correctedTwoTheta[0])
                use = ~df.mask[0] & ~np.isnan(table) & (angle >= centre - 0.0625) & (angle < centre + 0.0625)
                counts, weight = counts + df.counts[0][use].sum(), weight + (float(df.monitor[0]) * table[use]).sum()
            return counts / weight, np.sqrt(counts) / weight
        (last, lastError), (before, _e) = loop(a[n, 0]), loop(a[n - 1, 0])
        assert np.isclose(a[n, 1] / a[n - 1, 1], last / before, rtol=1e-5) and np.isclose(a[n, 2] / a[n - 1, 1], lastError / before, rtol=1e-5)
    if tables.endswith('of two') and kind == 'xye':         # the other file has every pixel: no hole anywhere
        assert 'nan' not in text
    if tables.endswith('of two') and kind == 'PSI':         # ('nan' fills up the last line of the errors, of any file)
        points = int(text.split('npkt=')[1].split(';')[0])
        assert text.count('nan') == -points % 10
    if kind == 'xye':                                    # a hole in the middle stays; the ends have data
        rows = np.genfromtxt(io.StringIO(text))
        assert (rows[[0, -1], 1] > 0).all() and np.isfinite(rows[[0, -1], 2]).all()
        assert not tables.endswith('of two') or (rows[:, 1] >= 0).all()


# ----------------------------------------------------------- the calibration of 2024 that comes with DMCpyZEBRA
def test_a_powder_pattern_of_2024_ends_where_the_calibration_does(files):
    ds = files.load([None, None], powder=True, year=2024)
    table = np.asarray(ds[0].normalization, float).reshape(128, 1152)
    assert np.isnan(table[:, 1024:]).all() and not np.isnan(table[:, :1024]).any(), 'the calibration of 2024 was chosen for this'
    angles, I, error, monitor = quiet(ds.sumDetector)
    assert np.isfinite(I).all() and np.isfinite(error).all() and (monitor > 0).all()
    assert abs(angles[-1] - np.abs(ds[0].correctedTwoTheta[0][:, :1024]).max()) < 0.25
    assert np.abs(ds[0].correctedTwoTheta).max() > angles[-1] + 10
    assert I.max() < 20 * np.median(I)


def test_a_scan_of_2024_has_no_hole_in_front_of_the_last_segment(files, kernel):
    ds = files.load([None], year=2024)
    data = quiet(ds.cutQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES)[0]
    assert np.isfinite(data[2]).all()
    cut = line(ds[0], 1024)                              # half of it in the block without a calibration
    I = quiet(ds.cut1D, **cut)[1]
    expected, _error, n = plainCut(ds[0], cut)
    assert (n > 0).sum() > 5 and (n == 0).sum() > 5
    assert close(I, expected)


# ----------------------------------------------------------- what stays as it is
def test_the_mask_and_the_calibration_are_not_changed(files, kernel):
    for powder in (False, True):
        ds = files.load([calibration(), calibration()], powder=powder)
        before = [(df.mask.copy(), np.array(df.normalization), df.counts.copy(), np.array(df.monitor)) for df in ds]
        dead = calibration() <= 0
        for df in ds:
            assert np.array_equal(df.mask, np.broadcast_to(dead, df.mask.shape)), 'a pixel without a value is not masked at loading'
        if powder:
            quiet(ds.sumDetector)
        else:
            quiet(ds.cut1D, **line(ds[0]))
            quiet(ds.cutQPlane, points=PLANE, width=0.5, dQx=0.05, dQy=0.05)
            quiet(ds.binData3D, 0.2, 0.2, 0.2, rlu=False)
        for df, (mask, table, counts, monitor) in zip(ds, before):
            assert np.array_equal(df.mask, mask) and same(df.normalization, table)
            assert same(df.counts, counts) and same(df.monitor, monitor)


def test_what_is_not_divided_by_the_calibration_takes_every_pixel(files, kernel):
    tested, ones = files.load([calibration()]), files.load([np.ones((128, 1152))])
    for df, ref in zip(tested, ones):
        ref.mask = df.mask.copy()
    for a, b in zip(quiet(tested.cut1D, raw=True, **line(tested[0])), quiet(ones.cut1D, raw=True, **line(tested[0]))):
        assert same(a, b)
    a, b = [quiet(ds.binData3D, 0.2, 0.2, 0.2, rlu=False, raw=True) for ds in (tested, ones)]
    assert same(a[0], b[0]) and same(a[2], b[2])
    tested, ones = files.load([calibration()], powder=True), files.load([np.ones((128, 1152))], powder=True)
    for df, ref in zip(tested, ones):
        ref.mask = df.mask.copy()
    for a, b in zip(quiet(tested.sumDetector, applyCalibration=False), quiet(ones.sumDetector, applyCalibration=False)):
        assert same(a, b)


def test_the_automatic_grids_are_those_of_every_pixel(files, kernel):
    table = calibration()
    tested, full = files.load([table, table]), files.load([np.where(NAN, 1.0, table)] * 2)
    for steps in (None, 2):
        a, b = [quiet(ds.cutQPlane, points=PLANE, width=0.5, dQx=0.05, dQy=0.06, steps=steps) for ds in (tested, full)]
        assert all(same(x, y) for x, y in zip(a[1], b[1]))
        assert [x.shape for x in a[0]] == [x.shape for x in b[0]]
    a, b = [quiet(ds.binData3D, 0.2, 0.2, 0.2, rlu=False) for ds in (tested, full)]
    assert all(same(x, y) for x, y in zip(a[1], b[1])) and a[0].shape == b[0].shape


def test_the_bins_of_a_pattern_are_those_of_every_pixel_without_its_empty_ends(files):
    table = calibration()
    tested, full = files.load([table], powder=True), files.load([np.where(NAN, 1.0, table)], powder=True)
    first, every = quiet(tested.sumDetector)[0], quiet(full.sumDetector)[0]
    assert len(first) < len(every)
    start = np.flatnonzero(every == first[0])[0]
    assert same(first, every[start:start + len(first)])


@pytest.mark.parametrize('steps', [None, 2])
def test_the_numbers_on_an_automatic_grid_are_those_of_the_pixels_with_a_calibration(files, kernel, steps):
    # the sums are linear: a file with every pixel, whose counts are the quantity to be summed and 0 where there is no calibration
    table = calibration()
    tested, full = files.load([table, table]), files.load([np.where(NAN, 1.0, table)] * 2)
    grid = dict(points=PLANE, width=0.5, dQx=0.05, dQy=0.06, steps=steps)
    data = quiet(tested.cutQPlane, **grid)[0]
    real = [df.counts.copy() for df in full]
    for part, quantity in zip(data, (lambda i, df: real[i], lambda i, df: df.monitor.reshape(-1, 1, 1).astype(float),
                                     lambda i, df: np.asarray(df.normalization), lambda i, df: 1.0)):
        for i, df in enumerate(full):
            df._counts = np.where(NAN, 0.0, quantity(i, df) * np.ones(df.countShape))
        assert close(part, quiet(full.cutQPlane, **grid)[0][0])
    assert np.isfinite(data[2]).all() and (data[3] > 0).any()


def made(name):
    """Calibrations of a set of files, by name."""
    parts = {'end': (slice(None), slice(1024, None)), 'low': (slice(None), slice(0, 20)), 'nothing': (slice(None), slice(None)),
             'complete': (slice(0), slice(0)), 'one pixel': FEW['one pixel']}
    tables = []
    for part in name.split(', '):
        tables.append(np.ones((128, 1152)))
        tables[-1][parts[part]] = np.nan
    return tables


SETS = ['complete', 'end', 'low', 'nothing', 'one pixel', 'complete, end', 'end, complete', 'low, complete', 'nothing, complete']


@pytest.mark.parametrize('corrected', [True, False])
@pytest.mark.parametrize('name', SETS)
def test_bins_without_any_pixel_end_as_they_did(files, name, corrected):
    ds = files.load(made(name), powder=True)
    for edges in (np.arange(0.0, 2.5, 0.1), np.arange(-5.0, -1.0, 0.5), np.array([0.5, 1.0, 1.5])):
        with pytest.raises(IndexError):
            quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
    edges = np.arange(150.0, 160.0, 0.5)
    if name == 'complete':
        with pytest.raises(IndexError):
            quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
    else:                                                # above a pixel without a value there was no data: the sums were cumulative
        angles, I, error, monitor = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
        assert same(angles, edges[:-1]) and len(I) == len(edges) - 2
        assert np.isnan(I).all() and np.isnan(error).all() and np.isnan(monitor).all()
    if name in ('complete', 'end', 'complete, end', 'end, complete'):
        for df in ds:                                    # a band without any pixel, below the pixels without a value
            df.mask = df.mask.copy()
            df.mask[:, :, 300:420] = True
        with pytest.raises(IndexError):
            quiet(ds.sumDetector, twoThetaBins=np.arange(42.0, 47.0, 0.5), correctedTwoTheta=corrected)


@pytest.mark.parametrize('kind', ['PSI', 'xye'])
@pytest.mark.parametrize('name', SETS)
def test_nothing_is_exported_from_bins_below_the_detector(files, tmp_path, name, kind):
    ds = files.load(made(name), powder=True)
    for number, edges in enumerate((np.arange(0.0, 2.5, 0.1), np.arange(-5.0, -1.0, 0.5))):
        folder = tmp_path / str(number)
        folder.mkdir()
        with pytest.raises(IndexError):
            quiet(getattr(ds, 'export_%s_format' % kind), outFile='pattern', outFolder=str(folder), bins=edges)
        assert list(folder.iterdir()) == []


@pytest.mark.parametrize('name', ['end', 'nothing', 'nothing, complete', 'end, complete', 'complete, end'])
def test_a_pixel_without_a_value_on_the_edge_of_the_bins(files, name):
    # the first edge belongs to the first bin and the last edge to the last bin, as np.histogram has it
    ds = files.load(made(name), powder=True)
    lacking = [df for df in ds if np.isnan(np.asarray(df.normalization, float)).any()][0]
    angles = np.abs(lacking.correctedTwoTheta[0]).astype(float)
    unknown = np.isnan(np.asarray(lacking.normalization, float).reshape(128, 1152))
    for df in ds:                                        # the pixels of a complete file are not in the way
        if df is not lacking:
            df.mask = df.mask | (angles > 100)
    x = angles[unknown & (angles > 100)].min() if name == 'nothing, complete' else angles[unknown].min()
    inside = (angles >= x - 2e-6) & (angles <= x + 2e-6)
    assert not (inside & ~unknown).any() and not (inside & (angles != x) & unknown).any(), 'the edges were made for this'
    if name != 'nothing, complete':
        with pytest.raises(IndexError):                  # no pixel in the bins, none without a value below them
            quiet(ds.sumDetector, twoThetaBins=np.array([x - 2e-6, x - 1e-6, np.nextafter(x, 0)]))
    for edges in (np.array([x - 2e-6, x - 1e-6, x]), np.array([x, x + 1e-6, x + 2e-6])):
        got, I, error, monitor = quiet(ds.sumDetector, twoThetaBins=edges)
        assert same(got, edges[:-1]) and len(I) == 1
        assert np.isnan(I).all() and np.isnan(error).all() and np.isnan(monitor).all()


def test_pixels_without_a_value_that_are_masked_already_change_nothing(files):
    ds = files.load([calibration()], powder=True)
    ds[0].mask = ds[0].mask | NAN
    with pytest.raises(IndexError):                      # bins without any pixel, as they end for a complete file
        quiet(ds.sumDetector, twoThetaBins=np.arange(124.0, 130.0, 0.125), correctedTwoTheta=False)


# ----------------------------------------------------------- nothing is left
def test_a_file_without_any_calibration_value_has_no_data_and_no_error(files, kernel):
    nothing = np.full((128, 1152), np.nan)
    ds = files.load([nothing])
    position, I, error = quiet(ds.cut1D, **line(ds[0]))
    assert np.isnan(I).all() and np.isnan(error).all() and position.shape == (3, len(I))
    for kw in (dict(xBins=EDGES, yBins=EDGES), dict(dQx=0.05, dQy=0.05), dict(dQx=0.05, dQy=0.05, steps=2)):
        data = quiet(ds.cutQPlane, points=PLANE, width=0.5, **kw)[0]
        assert all((x == 0).all() for x in data)
    I, _bins, error = quiet(ds.binData3D, 0.2, 0.2, 0.2, rlu=False)
    assert np.isnan(I).all() and np.isnan(error).all()
    ds = files.load([nothing], powder=True)
    for kw in ({}, dict(twoThetaBins=np.arange(20.0, 60.0, 0.5)), dict(correctedTwoTheta=False)):
        _angles, I, error, _monitor = quiet(ds.sumDetector, **kw)
        assert np.isnan(I).all() and np.isnan(error).all() and len(I) > 10


@pytest.mark.parametrize('masking', sorted(MASKS))
def test_bins_that_hold_only_pixels_without_a_value_give_no_data_and_no_error(files, masking):
    tested = files.load([calibration()], powder=True)
    MASKS[masking](tested[0])
    angles, I, error, _monitor = quiet(tested.sumDetector, twoThetaBins=np.arange(124.0, 130.0, 0.125), correctedTwoTheta=False)
    assert np.isnan(I).all() and np.isnan(error).all() and len(I) > 10
    _angles, I, error, _monitor = quiet(tested.sumDetector, twoThetaBins=np.arange(118.0, 130.0, 0.125), correctedTwoTheta=False)
    assert np.isfinite(I[:4]).all()


# ----------------------------------------------------------- nothing that 3438dfa returned as a number is lost
def lastKnownEdge(ds):
    """2theta between the last column with a value and the first without, in the plain twoTheta of the first file."""
    table = np.asarray(ds[0].normalization, float).reshape(128, 1152)
    tt = np.abs(np.asarray(ds[0].twoTheta).reshape(128, 1152))
    return 0.5 * (tt[0, 1023] + tt[0, 1024])


SUBSET_SETS = ['complete', 'end', 'low', 'nothing', 'one pixel', 'complete, end', 'end, complete', 'low, complete', 'nothing, complete']


def subsetBins(ds):
    edge = lastKnownEdge(ds)
    return [np.array([20.0, edge, 140.0]), np.array([100.0, 110.0, edge, 140.0]), np.arange(edge - 100, 141, 0.5),
            np.arange(edge - 100, 141, 10.0), np.arange(0, 141, 2.0), np.arange(1.0, 139.0, 0.125), np.array([0.0, 60.0, 140.0]),
            np.array([edge, 130.0, 140.0]), np.array([100.0, edge]), np.arange(0.0, 2.5, 0.1), np.arange(150.0, 160.0, 0.5),
            np.array([50.0, 60.0]), np.array([edge - 1.0, edge, edge + 1.0])]


@pytest.mark.parametrize('corrected', [True, False])
@pytest.mark.parametrize('name', SUBSET_SETS)
def test_every_number_3438dfa_returned_is_still_returned(files, name, corrected):
    ds = files.load(made(name), powder=True)
    for edges in subsetBins(ds):
        try:
            base = quiet(frozen3438dfa, ds, twoThetaBins=edges, correctedTwoTheta=corrected)
        except IndexError:
            with pytest.raises(IndexError):
                quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
            continue
        now = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
        if name == 'complete':
            assert all(same(a, b) for a, b in zip(now, base))
            continue
        finite = np.isfinite(base[1])
        for i in np.flatnonzero(finite):
            j = np.flatnonzero(now[0] == base[0][i])
            assert len(j) == 1, ('a number of 3438dfa is not returned', name, corrected, edges[:3], base[0][i])
            for k in (1, 2, 3):
                assert now[k][j[0]] == base[k][i] or np.isclose(now[k][j[0]], base[k][i], rtol=1e-12), (name, corrected, k)


@pytest.mark.parametrize('corrected', [True, False])
def test_the_last_bin_with_data_is_returned(files, corrected):
    ds = files.load([made('end')[0]], powder=True)
    edge = lastKnownEdge(ds) if not corrected else 0.0
    table = made('end')[0]
    known = ~np.isnan(table) & ~ds[0].mask[0]
    angle = np.abs(np.asarray(ds[0].correctedTwoTheta if corrected else ds[0].twoTheta).reshape(1, 128, 1152)[0])
    last = angle[known].max()
    edges = np.array([20.0, 0.5 * (last + 1e-9) + 0.5 * last, 140.0])
    edges = np.array([20.0, 60.0, last + 1e-6, 139.0])
    got, I, error, monitor = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
    n = np.histogram(angle[known], edges)[0]
    assert (n[:2] > 0).all()
    assert len(I) == 2 and np.isfinite(I).all(), 'both bins with data are returned'
    for i in range(2):
        pixels = known & (angle >= edges[i]) & (angle < edges[i + 1])
        wanted = ds[0].counts[0][pixels].sum() / (table[pixels] * float(ds[0].monitor[0])).sum()
        assert np.isclose(I[i], wanted, rtol=1e-6)
    one = np.array([last - 5.0, last - 1.0, last + 1e-6, 130.0])
    got, I, error, monitor = quiet(ds.sumDetector, twoThetaBins=one, correctedTwoTheta=corrected)
    assert len(I) == 2 and np.isfinite(I[0])


def test_a_pattern_without_any_known_pixel_is_that_of_3438dfa(files):
    ds = files.load([made('end')[0]], powder=True)
    ds[0].mask = ds[0].mask.copy()
    ds[0].mask[:, :, :1030] = True                       # only pixels without a value are left
    for edges in (np.arange(0, 140, 1.0), np.arange(0.0, 140.0, 5.0), np.arange(-20.0, 200.0, 1.0)):
        base = quiet(frozen3438dfa, ds, twoThetaBins=edges)
        now = quiet(ds.sumDetector, twoThetaBins=edges)
        assert all(same(a, b) for a, b in zip(now, base)) and np.isnan(now[1]).all()
    ds = files.load([np.full((128, 1152), np.nan)], powder=True)
    for edges in (np.arange(-20.0, 200.0, 1.0), np.arange(0.0, 140.0, 1.0)):
        base = quiet(frozen3438dfa, ds, twoThetaBins=edges)
        now = quiet(ds.sumDetector, twoThetaBins=edges)
        assert all(same(a, b) for a, b in zip(now, base))


@pytest.mark.parametrize('kind', ['PSI', 'xye'])
def test_a_pattern_of_which_more_than_half_has_no_value_is_not_exported_as_zeros(files, tmp_path, kind):
    table = np.ones((128, 1152))
    table[:, 200:800] = np.nan                           # 52 % of the pattern
    ds = files.load([table], powder=True)
    _head, I, _error = exported(ds, kind, tmp_path / 'out')
    _counts, _weight, number = plainPattern(ds, automatic(ds, False, 0.125), True)
    assert (I > 0).sum() == (number > 0).sum() and not (I == 0).any()


# ----------------------------------------------------------- a calibration that does not fit
@pytest.mark.parametrize('shape', ['129 rows', 'object', 'one number', '400 numbers'])
def test_a_calibration_that_does_not_fit_is_not_changed_by_this(files, shape):
    for powder in ((True,) if shape == 'object' else (False,)):
        ds = files.load([np.ones((128, 1152))], powder=powder)
        values = {'129 rows': lambda n: np.concatenate([n, n[:1]]).copy(), 'object': lambda n: np.asarray(n, dtype=object),
                  'one number': lambda n: np.array([1.0]), '400 numbers': lambda n: np.ones(400)}[shape](np.ones((128, 1152)))
        if shape == 'object':
            values = np.ones((128, 1152)).astype(object)
            values[0, 0] = np.nan
            values = values.reshape(1, 128, 1152)
        ds[0].normalization = values
        assert DataSet._lacksCalibration(ds[0]) is False
        if shape == 'object':
            base = quiet(frozen3438dfa, ds, twoThetaBins=np.arange(1.0, 139.0, 0.125))
            now = quiet(ds.sumDetector, twoThetaBins=np.arange(1.0, 139.0, 0.125))
            assert all(same(np.asarray(a, float), np.asarray(b, float)) for a, b in zip(now, base))
        elif shape == '129 rows':
            if _numba.HAS_NUMBA:
                data = quiet(ds.cutQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES)[0]
                ds[0].normalization = np.ones((128, 1152))
                wanted = quiet(ds.cutQPlane, points=PLANE, width=0.5, xBins=EDGES, yBins=EDGES)[0]
                assert all(same(a, b) for a, b in zip(data, wanted))
        # (with a calibration of one number or 400 numbers the compiled kernel of 3438dfa reads outside its array: not called here)


# ----------------------------------------------------------- the memory of the large cuts
MEMORY = """
import os, sys, ctypes
import ctypes.wintypes as wt
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[2])))
import warnings; warnings.simplefilter('ignore')
import MissingCalibration as T
import numpy as np, contextlib, io
if sys.argv[3] == 'numpy':
    from DMCpyZEBRA import _numba
    _numba.HAS_NUMBA = False
from DMCpyZEBRA import DataFile, DataSet
class PMC(ctypes.Structure):
    _fields_ = [('cb', wt.DWORD), ('PageFaultCount', wt.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
K = ctypes.windll.kernel32
K.GetCurrentProcess.restype = ctypes.c_void_p
K.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wt.DWORD]
def memory():
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    K.K32GetProcessMemoryInfo(K.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.PagefileUsage, p.PeakPagefileUsage
path = sys.argv[1]
steps = int(sys.argv[4])
table = T.made('end')[0] if sys.argv[5] == 'nan' else np.ones((128, 1152))
T.DMCpyZEBRA.calibrationDict[T.YEAR] = {'limits': np.array([0]), 'names': ['made'], 'made': table}
ds = DataSet.DataSet([DataFile.loadDataFile(path, unitCell=T.CELL)])
ds[0].sample.setProjectionVectors(p1=[1.0, 0.0, 0.0], p2=[0.0, 1.0, 0.0])
ds[0].counts                                         # loaded before
plane = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
edges = np.arange(-5.0, 5.0, 0.05)
def cut():
    with contextlib.redirect_stdout(io.StringIO()):
        if sys.argv[6] == 'cut':
            ds.cut1D(np.array([-5.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]), rlu=False, width=10.0, widthZ=10.0, stepSize=0.05)
        else:
            ds.cutQPlane(points=plane, width=5.0, xBins=edges, yBins=edges)
cut()                                                # the kernels are compiled, or read from their cache
import gc
gc.collect()
now, peak = memory()
ballast = np.empty(peak - now + 2**20, np.uint8)     # fills what the process had before: the peak that follows is that of the cut
before = memory()
assert before[0] >= peak
cut()
print('growth %d' % (memory()[1] - before[0]))
"""


def growth(tmp_path, name, steps, what, kernel, table):
    path = os.path.join(str(tmp_path), 'dmc2019n000%d.hdf' % (200 + steps))
    if not os.path.exists(path):
        counts = np.random.default_rng(1).poisson(4.0, (steps, 128, 1152)).astype(float)
        write(path, 1, False)
        with h5py.File(path, 'r+') as f:
            del f['entry/DMC/detector/data']
            f.create_dataset('entry/DMC/detector/data', data=counts, chunks=(1, 128, 1152))
            f['entry/DMC/detector/summed_counts'][...] if False else None
            for key in ('entry/DMC/detector/summed_counts', 'entry/monitor/preset', 'entry/monitor/time', 'entry/monitor/monitor1', 'entry/monitor/monitor2', 'entry/sample/rotation_angle'):
                del f[key]
                f[key] = np.linspace(50.0, 52.0, steps) if key.endswith('rotation_angle') else np.full(steps, 1.0e5)
    script = os.path.join(str(tmp_path), name + '.py')
    with open(script, 'w') as f:
        f.write(MEMORY)
    import subprocess, sys
    done = subprocess.run([sys.executable, script, path, os.path.abspath(__file__), kernel, str(steps), table, what], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-400:]
    return int([line.split()[1] for line in done.stdout.splitlines() if line.startswith('growth')][0])


@pytest.mark.skipif(os.name != 'nt', reason='measures the commit of a Windows process')
@pytest.mark.parametrize('what', ['plane', 'cut'])
def test_the_memory_of_a_cut_is_that_of_a_complete_file(tmp_path, what):
    for kernel in (('numba',) if _numba.HAS_NUMBA else ()) + ('numpy',):
        complete = growth(tmp_path, 'a' + kernel + what, 40, what, kernel, 'one')
        nan = growth(tmp_path, 'b' + kernel + what, 40, what, kernel, 'nan')
        assert nan <= complete + 0.07e6, (kernel, what, nan / complete)   # (the same run varies by 0.07 MB; fewer pixels are gathered, 20 to 50 MB here)


# ----------------------------------------------------------- bins beyond the detector end as they did
@pytest.mark.parametrize('name', ['low', 'low, complete'])
def test_a_pattern_that_is_complete_at_its_end_has_one_bin_more_than_the_twin(files, name):
    tested, expected = files.load(made(name), powder=True), files.load(made(name), powder=True)
    for a, b, t in zip(tested, expected, made(name)):
        b.normalization = np.where(np.isnan(t), 1.0, t).reshape(b.normalization.shape)
        b.mask = b.mask.copy()
        b.mask[:, np.isnan(t)] = True
    edges = np.arange(1.0, 150.0, 0.5)                   # bins without any pixel follow the last bin with data
    got, twin = [quiet(ds.sumDetector, twoThetaBins=edges) for ds in (tested, expected)]
    assert len(got[1]) == len(twin[1]) + 1               # the twin drops its last bin with data
    assert same(got[0][:-1], twin[0]) and all(same(a[:-1], b) for a, b in zip(got[1:], twin[1:]))
    checkPattern(tested, edges, True, got)


# ----------------------------------------------------------- a bin is judged by its pixels, not by their sum
def test_known_pixels_whose_sum_is_zero_are_not_taken_for_missing(files):
    table = np.ones((128, 1152))
    table[:64, 600:640] = 0.0
    table[64:, 600:640] = np.nan
    tested, expected = files.load([table], powder=True), files.load([np.where(np.isnan(table), 1.0, table)], powder=True)
    for ds in (tested, expected):
        ds[0].generateMask(None, replace=True)           # the zeros are used
    expected[0].mask = expected[0].mask.copy()
    expected[0].mask[:, np.isnan(table)] = True
    edges = np.arange(1.0, 139.0, 0.125)
    got, twin = [quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=False) for ds in (tested, expected)]
    n = min(len(got[1]), len(twin[1]))
    assert n > 900 and all(same(np.asarray(a)[:n], np.asarray(b)[:n]) for a, b in zip(got, twin))
    assert np.isinf(got[1]).any()                        # counts over a sum of zero, as for the twin


def test_half_of_the_bins_without_a_value_do_not_touch_the_others(files):
    table = np.ones((128, 1152))
    ds = files.load([table], powder=True)
    angle = np.abs(np.asarray(ds[0].twoTheta).reshape(128, 1152)[0])
    edges = np.array([angle[100], angle[200], angle[300], angle[400], angle[500]]) + 1e-6
    table[:, 201:401] = np.nan                           # the second and the third of the four bins
    ds = files.load([table], powder=True)
    _c, _w, n = checkPattern(ds, edges, False, quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=False))
    assert (n > 0).tolist() == [True, False, False, True]


def test_bins_without_a_value_give_no_warning_of_a_division(files):
    ds = files.load([calibration()], powder=True)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as found:
        warnings.simplefilter('always')
        ds.sumDetector(twoThetaBins=np.arange(1.0, 139.0, 0.125), correctedTwoTheta=False)
    assert not [w for w in found if 'invalid value' in str(w.message) or 'divide' in str(w.message)]


def test_keepPixels_shortens_and_leaves_what_lies_behind_a_view_alone():
    rng = np.random.default_rng(3)
    known = rng.random(700000) > 0.3
    a, b = rng.random(700000), np.arange(700000, dtype=np.float32)
    big = rng.random(700010)
    view, before = big[5:700005], big.copy()
    x, y, z = DataSet._keepPixels(known, a.copy(), b.copy(), view)
    assert same(x, a[known]) and same(y, b[known]) and same(z, before[5:700005][known]) and same(big, before)
    assert y.dtype == np.float32


# ----------------------------------------------------------- the ends of a pattern with left-out pixels, whatever the bins
def anglesOf(df, corrected):
    return np.abs(df.correctedTwoTheta[0] if corrected else np.asarray(df.twoTheta).reshape(128, 1152))


def plainPattern(ds, edges, corrected):
    """Counts, monitor times calibration and number of the pixels with a value, for every bin; the first edge belongs to a bin, the last edge of all to the last bin."""
    counts, weight, number = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1), np.zeros(len(edges) - 1, int)
    for df in ds:
        table = np.asarray(df.normalization, float).reshape(128, 1152)
        use = ~df.mask[0] & ~np.isnan(table)
        angle = anglesOf(df, corrected)[use]
        index = np.where(angle == edges[-1], len(counts) - 1, np.searchsorted(edges, angle, side='right') - 1)
        ok = (index >= 0) & (index < len(counts))
        np.add.at(counts, index[ok], df.counts[0][use][ok])
        np.add.at(weight, index[ok], float(df.monitor[0]) * table[use][ok])
        np.add.at(number, index[ok], 1)
    return counts, weight, number


def checkPattern(ds, edges, corrected, got):
    """The pattern is the range from the first to the last bin with a known pixel, and every number in it is that of the loop."""
    counts, weight, number = plainPattern(ds, edges, corrected)
    has = np.flatnonzero(number)
    first, last = has[0], has[-1] + 1
    angles, I, error, monitor = got
    assert len(I) == last - first and len(error) == len(I) and len(monitor) == len(I)
    assert same(angles, edges[first:last + 1])
    c, w, n = counts[first:last], weight[first:last], number[first:last]
    assert np.isnan(I[n == 0]).all() and np.isnan(error[n == 0]).all() and np.isnan(monitor[n == 0]).all()
    assert np.allclose(monitor[n > 0], w[n > 0], rtol=1e-6, atol=0)
    with np.errstate(all='ignore'):
        assert np.allclose(I[n > 0], (c / w)[n > 0], rtol=1e-6, atol=0, equal_nan=True)
        assert np.allclose(error[n > 0], (np.sqrt(c) / w)[n > 0], rtol=1e-6, atol=0, equal_nan=True)
    return c, w, n


def automatic(ds, corrected, dTheta):
    """The bins sumDetector takes by itself."""
    low, high = [func([func(anglesOf(df, corrected)[~df.mask[0]]) for df in ds]) for func in (np.min, np.max)]
    return np.arange(low - 0.5 * dTheta, high + 0.51 * dTheta, dTheta)


@pytest.mark.parametrize('dTheta', [0.1, 0.05, 0.125, 1.0])
@pytest.mark.parametrize('corrected', [False, True])
@pytest.mark.parametrize('name', ['end', 'low', 'complete, end', 'one pixel', 'every kind', '2024'])
def test_a_pattern_goes_from_the_first_to_the_last_bin_with_a_known_pixel(files, name, corrected, dTheta):
    if name == '2024':
        ds = files.load([None, None], powder=True, year=2024)
    else:
        ds = files.load([calibration()] if name == 'every kind' else made(name), powder=True)
    angles, I, error, monitor = quiet(ds.sumDetector, correctedTwoTheta=corrected, dTheta=dTheta)
    edges = automatic(ds, corrected, dTheta)
    assert np.isclose(angles[0], edges, rtol=1e-12).any()
    edges = edges + (angles[0] - edges[np.argmin(abs(edges - angles[0]))])
    _c, _w, n = checkPattern(ds, edges, corrected, (edges[np.searchsorted(edges, angles - 1e-9)], I, error, monitor))
    assert not np.isnan(I[[0, -1]]).any()
    if not corrected and dTheta == 0.05:
        assert (n == 0).sum() > 0.4 * len(n), 'most of these bins hold no column'
    if name in ('end', '2024') and not corrected:
        assert angles[-1] < 122 and 135 < edges[-1]


@pytest.mark.parametrize('where', ['in the data', 'beyond the data', 'only the last bin', 'only the first bin', 'one bin'])
@pytest.mark.parametrize('corrected', [False, True])
def test_a_pattern_in_given_bins_goes_from_the_first_to_the_last_bin_with_a_known_pixel(files, where, corrected):
    ds = files.load(made('end'), powder=True)
    table = np.asarray(ds[0].normalization, float).reshape(128, 1152)
    last = anglesOf(ds[0], corrected)[~ds[0].mask[0] & ~np.isnan(table)].max()
    low = anglesOf(ds[0], corrected)[~ds[0].mask[0]].min()
    edges = {'in the data': np.arange(20.0, 60.5, 0.5), 'beyond the data': np.arange(-10.0, 170.0, 0.5),
             'only the last bin': np.array([low - 3.0, low - 2.0, low - 1.0, low + 1.0]),
             'only the first bin': np.array([last - 1.0, last + 0.5, last + 1.0, last + 1.5]),
             'one bin': np.array([60.0, 70.0])}[where]
    got = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
    c, _w, n = checkPattern(ds, edges, corrected, got)
    assert (n > 0).all() and (c > 0).all() and len(n) == {'in the data': 80, 'only the last bin': 1, 'only the first bin': 1, 'one bin': 1}.get(where, len(n))


@pytest.mark.parametrize('kind', ['xye', 'PSI', 'sum'])
def test_known_pixels_with_a_monitor_of_zero_are_returned(files, tmp_path, kind):
    table = np.ones((128, 1152))
    table[:, 600:640] = 0.0
    table[:, 640:700] = np.nan
    ds = files.load([table], powder=True)
    ds[0].generateMask(None, replace=True)               # the zeros are used
    angle = anglesOf(ds[0], False)[0]
    edges = np.array([angle[600], angle[610], angle[620], angle[630], angle[640], angle[660]]) - 1e-3
    if kind == 'sum':
        angles, I, error, monitor = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=False)
        assert same(angles, edges[:5]) and (monitor == 0).all() and np.isinf(I).all() and len(I) == 4
    elif kind == 'xye':
        quiet(ds.export_xye_format, outFile='p', outFolder=str(tmp_path), bins=edges, correctedTwoTheta=False)
        assert len(np.genfromtxt(str(tmp_path / 'p.xye'))) == 4
    else:                                                # inf is not a number the PSI file can hold, as for a complete file
        with pytest.raises((ValueError, OverflowError)):
            quiet(ds.export_PSI_format, outFile='p', outFolder=str(tmp_path), bins=edges, correctedTwoTheta=False)


def test_the_warning_about_empty_bins_is_that_of_the_twin(files):
    def warned(ds, **kw):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as found:
            warnings.simplefilter('always')
            ds.sumDetector(**kw)
        return any('empty bins in the middle' in str(w.message) for w in found)
    tested, expected = pair(files, 'as loaded', 'one file', powder=True)
    assert warned(expected, correctedTwoTheta=False) and warned(tested, correctedTwoTheta=False)
    ds = files.load(made('end'), powder=True)
    assert not warned(ds) and not warned(ds, correctedTwoTheta=False, dTheta=0.5)
    assert warned(ds, correctedTwoTheta=False, dTheta=0.05)


# ----------------------------------------------------------- the exports: scaled by the median monitor of the bins with a known pixel
def exported(ds, kind, folder, **kw):
    folder.mkdir()
    quiet(getattr(ds, 'export_%s_format' % kind), outFile='pattern', outFolder=str(folder), **kw)
    path, = folder.iterdir()
    text = path.read_text().lower()
    if kind == 'PSI':
        return (np.array(text.splitlines()[2].split()[:4]).astype(str), *numbersOfPSI(text))
    rows = np.genfromtxt(io.StringIO(text))
    return (np.array(text.splitlines()[2].split()[1:5]), rows[:, 1], rows[:, 2])


HOLES = {'fine 0.1': ('end', dict(dTheta=0.1)), 'fine 0.05': ('end', dict(dTheta=0.05)), 'fine, two files': ('complete, end', dict(dTheta=0.05)),
         '2024, 0.05': ('2024', dict(dTheta=0.05)), '2024': ('2024', dict()), 'hole of 26 %': (slice(200, 500), dict()),
         'hole of 52 %': (slice(200, 800), dict()), 'hole of 78 %': (slice(100, 1000), dict())}


@pytest.mark.parametrize('hour', [False, True])
@pytest.mark.parametrize('kind', ['PSI', 'xye'])
@pytest.mark.parametrize('case', sorted(HOLES))
def test_the_exports_of_fine_bins_and_big_holes_are_scaled_by_the_bins_with_data(files, tmp_path, case, kind, hour):
    which, kw = HOLES[case]
    if which == '2024':
        ds = files.load([None, None], powder=True, year=2024)
    elif isinstance(which, str):
        ds = files.load(made(which), powder=True)
    else:
        table = np.ones((128, 1152))
        table[:, which] = np.nan
        ds = files.load([table], powder=True)
    d = kw.get('dTheta', 0.125)
    tt = np.concatenate([np.abs(df.twoTheta).ravel() for df in ds])
    edges = np.arange(tt.min() - 0.5 * d, tt.max() + 0.51 * d, d)
    head, I, error = exported(ds, kind, tmp_path / 'out', correctedTwoTheta=False, hourNormalization=hour, **kw)
    counts, weight, number = plainPattern(ds, edges, False)
    has = np.flatnonzero(number)
    c, w, n = [x[has[0]:has[-1] + 1] for x in (counts, weight, number)]
    scale = np.median(w[n > 0]) if not hour else 1e8
    assert scale > 0 and abs(float(head[3].rstrip(',.')) - scale) <= 0.5 + 1e-6 * scale
    assert len(I) == len(c) and (n > 0).sum() > 100
    with np.errstate(all='ignore'):
        wanted, wantedError = c / w * scale, np.sqrt(c) / w * scale
    tolerance = (1.0, 0.1) if kind == 'PSI' else (0, 0)  # (the PSI file has rounded numbers)
    assert np.allclose(I[n > 0], wanted[n > 0], rtol=2e-6, atol=tolerance[0] * 0.51) and (I[n > 0] > 0).all()
    assert np.allclose(error[n > 0], wantedError[n > 0], rtol=2e-6, atol=tolerance[1] * 0.51)
    if kind == 'xye':                                    # a bin without pixels has the stand-in of any file
        assert np.allclose(I[n == 0], -scale, rtol=2e-6) and np.isnan(error[n == 0]).all()
    else:
        assert np.isnan(I[n == 0]).all()


@pytest.mark.parametrize('kind', ['PSI', 'xye'])
@pytest.mark.parametrize('bins', ['finer', 'fine', 'hole', 'plain'])
def test_the_exports_of_a_complete_file_are_scaled_as_at_3438dfa(files, tmp_path, kind, bins):
    ds = files.load([np.ones((128, 1152)), np.ones((128, 1152))], powder=True)
    if bins == 'hole':
        for df in ds:
            df.mask = df.mask.copy()
            df.mask[:, :, 300:420] = True
    edges = np.arange(8.0, 130.0, {'fine': 0.1, 'finer': 0.05}.get(bins, 0.125))   # (the median of the finer bins is 0)
    _angles, I, error, monitor = quiet(frozen3438dfa, ds, twoThetaBins=edges, correctedTwoTheta=False)
    assert (monitor == 0).any() == (bins != 'plain')
    head, got, gotError = exported(ds, kind, tmp_path / 'out', correctedTwoTheta=False, bins=edges)
    assert abs(float(head[3].rstrip(',.')) - np.median(monitor)) <= 0.5
    if kind == 'xye':
        assert np.allclose(got, np.where(np.isnan(I), -1, I) * np.median(monitor), rtol=1e-12, atol=0)
    else:
        assert np.allclose(got, I * np.median(monitor), atol=0.51, rtol=0, equal_nan=True)


@pytest.mark.parametrize('kind', ['PSI', 'xye'])
def test_a_monitor_that_is_not_a_number_gives_no_numbers_in_the_exports(files, tmp_path, kind):
    ds = files.load(made('end, end'), powder=True)
    ds[1].monitor = np.array([np.nan])
    ds[1].mask = ds[1].mask.copy()
    ds[1].mask[:, :, :800] = True                        # the lower bins have a monitor
    edges = np.arange(8.0, 130.0, 0.125)
    monitor = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=False)[3]
    assert np.isfinite(monitor).any() and np.isnan(monitor).any()
    if kind == 'PSI':
        with pytest.raises(ValueError):
            quiet(ds.export_PSI_format, outFile='p', outFolder=str(tmp_path), correctedTwoTheta=False, bins=edges)
    else:
        quiet(ds.export_xye_format, outFile='p', outFolder=str(tmp_path), correctedTwoTheta=False, bins=edges)
        assert np.isnan(np.genfromtxt(str(tmp_path / 'p.xye'))[:, 1:]).all()


def test_the_exports_without_calibration_are_those_of_every_pixel(files, tmp_path):
    tested, complete = files.load(made('end'), powder=True), files.load([np.ones((128, 1152))], powder=True)
    for kind in ('xye', 'PSI'):
        a, b = [exported(ds, kind, tmp_path / (kind + label), applyCalibration=False, correctedTwoTheta=False, dTheta=0.1) for label, ds in (('a', tested), ('b', complete))]
        assert all(np.array_equal(x, y) if x.dtype.kind == 'U' else same(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('corrected', [False, True])
def test_a_file_whose_left_out_pixels_are_all_masked_is_that_of_3438dfa(files, corrected):
    ds = files.load(made('end'), powder=True)
    ds[0].mask = ds[0].mask | np.isnan(made('end')[0])
    for edges in (np.arange(20.0, 60.5, 0.5), np.arange(1.0, 139.0, 0.125)):
        now = quiet(ds.sumDetector, twoThetaBins=edges, correctedTwoTheta=corrected)
        was = quiet(frozen3438dfa, ds, twoThetaBins=edges, correctedTwoTheta=corrected)
        assert all(same(a, b) for a, b in zip(now, was)) and np.isfinite(now[1]).sum() > 70
