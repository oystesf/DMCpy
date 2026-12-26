# SPDX-License-Identifier: MPL-2.0
"""The height of the scattering centre from the bend of powder lines.

Needs a powder file of the tutorial data (dmc2022n001285.hdf), looked for
in data/, in the folder named by DMCPY_TEST_DATA and next to the repository;
skipped without it. The file is used twice: as measured, and as a detector to
put made-up lines on, whose centre and row spacing are then known.
"""
import os
import numpy as np
import pytest

from DMCpyZEBRA import flatPanel


@pytest.fixture(autouse=True)
def detectorOfDMC(monkeypatch):
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)


HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def skip(reason):
    try:
        import pytest
    except ImportError:
        return 'skipped'
    pytest.skip(reason)


def powder():
    if 'df' not in _cache:
        _cache['df'] = None
        for folder in ('data', os.environ.get('DMCPY_TEST_DATA', ''), os.path.join(HERE, '..', 'data'),
                       os.path.join(HERE, '..', '..', 'DMCpy_tutorial_data')):
            path = os.path.join(folder, 'dmc2022n001285.hdf') if folder else ''
            if path and os.path.exists(path):
                import contextlib
                import io
                from DMCpyZEBRA import DataFile
                with contextlib.redirect_stdout(io.StringIO()):
                    _cache['df'] = DataFile.loadDataFile(path)
                _cache['counts'] = np.array(_cache['df'].counts, dtype=float)
                break
    return _cache['df']


def madeUp(df, height, scale, lines=(24.0, 46.0, 62.0, 76.0), width=0.35, seed=0):
    """Counts of a powder with lines at the given 2theta, scattered from
    `height` above the middle of a detector whose rows are `scale` times
    further out than the file says."""
    from DMCpyZEBRA import Calibration
    _counts, normalization, _good, gamma, z, radius = Calibration.detectorImage(df)
    image = np.full(normalization.shape, 40.0)
    for twoTheta in lines:
        centre = Calibration.coneAngle(twoTheta, z, height, scale, radius)
        image += 4000.0 * np.exp(-0.5 * ((gamma[None, :] - centre[:, None]) / width) ** 2)
    image = np.random.default_rng(seed).poisson(image * normalization / np.median(normalization[normalization > 0]))
    return image.astype(float).reshape(df.countShape)


def test_a_made_up_powder_gives_back_its_centre_and_its_rows():
    df = powder()
    if df is None:
        return skip('no powder file of the tutorial data')
    from DMCpyZEBRA import Calibration
    try:
        for height, scale in ((-0.003, 1.0), (0.0045, 1.03), (0.0, 0.98)):
            df._counts = madeUp(df, height, scale)
            fit = Calibration.verticalCentre(df)
            assert fit['ok'] and len(fit['twoTheta']) == 4, fit['message']
            assert abs(fit['height'] - height) < max(4.0 * fit['heightSigma'], 1e-4), (height, fit['height'], fit['heightSigma'])
            assert abs(fit['scale'] - scale) < max(4.0 * fit['scaleSigma'], 2e-3), (scale, fit['scale'], fit['scaleSigma'])
            assert fit['heightSigma'] < 5e-4 and 0.5 < fit['chi2'] < 2.0, (fit['heightSigma'], fit['chi2'])
            assert np.allclose(sorted(fit['twoTheta']), [24.0, 46.0, 62.0, 76.0], atol=0.02)
            # held at 1 where it is 1, the height is the same with a smaller error
            if scale == 1.0:
                held = Calibration.verticalCentre(df, fitScale=False)
                assert abs(held['height'] - height) < 4.0 * held['heightSigma'] and held['heightSigma'] <= fit['heightSigma']
        # nothing to fit: no lines
        df._counts = np.random.default_rng(1).poisson(np.full(df.countShape, 30.0)).astype(float)
        assert not Calibration.verticalCentre(df)['ok']
    finally:
        df._counts = _cache['counts'].copy()


def test_the_measured_powder():
    # The tutorial powder files, July 2022: the centre of the cones 4.5 mm above the middle of the
    # detector, and the rows where the 1.6 mm strips put them
    df = powder()
    if df is None:
        return skip('no powder file of the tutorial data')
    from DMCpyZEBRA import Calibration, DataSet
    lines, _pattern = Calibration.findLines(df)
    assert len(lines) >= 5 and abs(lines[0] - 23.7) < 0.3, lines
    fit = Calibration.verticalCentre(df)
    assert fit['ok'] and fit['count'] > 60, fit['message']
    assert 0.0035 < fit['height'] < 0.0055 and fit['heightSigma'] < 5e-4, fit['message']
    assert abs(fit['scale'] - 1.0) < 0.015, fit['message']                       # 1.016 with the rows of DMCpy 1.0
    assert 'NOT 1' not in fit['message']
    results, mean = Calibration.verticalCentres(DataSet.DataSet([df]))
    assert mean['count'] == 1 and abs(mean['height'] - fit['height']) < 1e-12
