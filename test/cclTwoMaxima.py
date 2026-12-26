# SPDX-License-Identifier: GPL-3.0-or-later
"""A skewed peak with two maxima (cclFit): one reflection with the summed area, but only when no other reflection that
the UB of the file predicts lies in the scan; two reflections are never merged into one.

Against: Poisson counts of two Gaussians drawn at known places in omega scans of made-up files, and reflections put
where the detector sees them at a chosen omega with cclPlane.hklFromAngles (angles to hkl, the geometry the hkl of
real scans were checked with)."""
import re

import numpy as np
import pytest

from cclPlane import bMatrix, bisecting, normalBeam, rz
from cclRead import HEADER, write
from cclTab import window  # noqa: F401  (the fixture)
from cclWidth import quiet
from DMCpyZEBRA import cclFit, cclPlane, cclRead

KIND = 'skewed peak'
CELL = (5.1, 6.3, 7.7, 90.0, 90.0, 90.0)
UB = rz(23.0) @ bMatrix(CELL)                # l = 0 lies flat: nu = 0 for h k 0
WAVELENGTH = 1.178
OWN = (2.0, 1.0, 0.0)
STEP, POINTS = 0.04, 41
FIRST, SECOND = -0.15, 0.25                  # the two maxima, in omega from the middle of the scan
AREAS, SIGMA, LEVEL = (600.0, 400.0), 0.08, 15.0
R2P = np.sqrt(2 * np.pi)


def counts(seed, areas=AREAS):
    x = STEP * (np.arange(POINTS) - (POINTS - 1) / 2.0)
    mean = LEVEL + sum(a * np.exp(-0.5 * ((x - c) / SIGMA) ** 2) / (SIGMA * R2P) for a, c in zip(areas, (FIRST, SECOND)))
    return np.random.default_rng(seed).poisson(mean)


def angles(mode, hkl):
    return bisecting(UB, WAVELENGTH, hkl) if mode == 'bi' else normalBeam(UB, WAVELENGTH, hkl)


def cclFile(folder, mode='nb', others=(), ub=UB, seed=3, areas=AREAS):
    """A file of an omega scan of OWN with two maxima (monitor MONITOR: counts are counts per monitor), and short
    scans of the hkl in others."""
    text = re.sub(r'(?m)^UB\s*=.*$', 'UB = (%s)' % ', '.join(repr(float(v)) for v in np.ravel(ub)),
                  HEADER.format(mode=mode))
    for name, value in zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), CELL):
        text = re.sub(r'(?m)^%s\s*=.*$' % name, '%s = %r' % (name, value), text)
    for number, (hkl, c) in enumerate([(OWN, counts(seed, areas))] + [(h, np.full(5, 10)) for h in others]):
        text += '%4d %8.4f %8.4f %8.4f' % ((number,) + tuple(hkl)) + ''.join(' %9.4f' % a for a in angles(mode, hkl)) + \
            '       0    0.00\n %d  %.4f    %d   1.500     0.000000 2000-01-01 12:%02d:00 om  %.4f\n' % (
                len(c), STEP, cclRead.MONITOR, number, STEP) + \
            '\n'.join(''.join('%8d' % v for v in c[i:i + 10]) for i in range(0, len(c), 10)) + '\n'
    return cclRead.readCcl(write(folder, text))


def seenAt(scan, dOmega, dDetector=0.0):
    """The hkl that is in the detector when omega is dOmega from the middle of the scan and the detector dDetector
    from its own angle (gamma, or 2theta)."""
    a, f = scan.angles, scan.source
    if scan.mode == 'nb':
        return cclPlane.hklFromAngles(f.UB, f.wavelength, a['gamma'] + dDetector, a['omega'] + dOmega, a['nu'])
    return cclPlane.hklFromAngles(f.UB, f.wavelength, a['twoTheta'] + dDetector, a['omega'] + dOmega, 0.0, a['chi'],
                                  a['phi'])


def fitted(scan, **neighbours):
    return quiet(cclFit.fitScan, scan, peaks=(KIND,), neighbours=neighbours or None)


def nearLattice(scan, window):
    """Lattice points (other than OWN) seen in the scan within window degrees: worked out here, point by point."""
    found = []
    a = scan.angles
    for h in np.ndindex(9, 9, 9):
        hkl = np.array(h) - 4.0 + np.round(OWN)
        if np.allclose(hkl, OWN) or not np.any(hkl):
            continue
        g, om, nu = normalBeam(UB, WAVELENGTH, hkl)
        d = (om - a['omega'] + 180.0) % 360.0 - 180.0
        if abs(g - a['gamma']) <= window and abs(nu - a['nu']) <= window and abs(d) <= STEP * (POINTS - 1) / 2:
            found.append(hkl)
    return found


def test_two_maxima_and_no_other_reflection_in_the_scan_is_one_reflection_of_the_summed_area(tmp_path):
    scan = cclFile(tmp_path).scans[0]
    assert np.allclose(seenAt(scan, 0.0), OWN, atol=1e-3)            # the file is what it should be
    assert nearLattice(scan, 2.0) == []
    fit = fitted(scan)
    assert fit.skewed['used'], fit.skewed['why']
    assert fit.skewed['maxima'] == 2 and fit.skewed['neighbours'] == []
    area, error = fit.values['amplitude'], fit.errors['amplitude']
    assert abs(area - sum(AREAS)) < 3 * error
    assert 'two maxima' in cclFit.skewedText(fit.skewed)


@pytest.mark.parametrize('mode', ['nb', 'bi'])
def test_a_satellite_at_the_second_maximum_is_not_merged(tmp_path, mode):
    scan = cclFile(tmp_path, mode).scans[0]
    satellite = seenAt(scan, SECOND)
    k = satellite - np.array(OWN)
    assert 0.001 < np.max(np.abs(k)) < 0.5
    fit = fitted(scan, kVectors=[k])
    assert not fit.skewed['used'] and fit.peaks == ('Gaussian',)
    assert fit.skewed['maxima'] == 2
    assert any(np.allclose(h, satellite, atol=1e-6) for h in fit.skewed['neighbours'])
    assert 'two maxima' in fit.skewed['why'] and 'not merged' in fit.skewed['why']
    assert 'two maxima' in cclFit.skewedText(fit.skewed)


def test_the_k_vector_of_the_file_own_satellites_is_used_when_none_is_given(tmp_path):
    first = cclFile(tmp_path).scans[0]
    k = seenAt(first, SECOND) - np.array(OWN)
    scan = cclFile(tmp_path, others=[np.array([1.0, 0.0, 0.0]) + k]).scans[0]
    fit = fitted(scan)
    assert not fit.skewed['used'] and fit.skewed['maxima'] == 2
    assert any(np.allclose(np.abs(v), np.abs(k), atol=1e-4) for v in fit.skewed['kVectors'])
    # with a k-vector given, that one is used instead
    fit = fitted(scan, kVectors=[(0.0, 0.0, 0.5)])
    assert fit.skewed['used'], fit.skewed['why']


def test_the_window_is_the_detector_angle_a_reflection_may_be_off(tmp_path):
    scan = cclFile(tmp_path).scans[0]
    satellite = seenAt(scan, SECOND, 1.5)                             # 1.5 degrees off in gamma, nu 0
    g, om, nu = normalBeam(UB, WAVELENGTH, satellite)
    assert abs(g - scan.angles['gamma'] - 1.5) < 1e-6 and abs(nu) < 1e-6
    k = satellite - np.array(OWN)
    assert cclFit.NEIGHBOUR_WINDOW == 1.0
    assert fitted(scan, kVectors=[k]).skewed['used']                  # the default window, 1 degree: not seen
    assert fitted(scan, kVectors=[k], window=1.0).skewed['used']
    fit = fitted(scan, kVectors=[k], window=2.0)
    assert not fit.skewed['used'] and any(np.allclose(h, satellite, atol=1e-6) for h in fit.skewed['neighbours'])


def test_a_reflection_outside_the_omega_of_the_scan_is_not_in_it(tmp_path):
    scan = cclFile(tmp_path).scans[0]
    k = seenAt(scan, STEP * (POINTS - 1) / 2 + 0.2) - np.array(OWN)  # 0.2 degrees beyond the last point
    assert fitted(scan, kVectors=[k]).skewed['used']


def test_two_maxima_without_a_ub_are_not_kept(tmp_path):
    f = cclFile(tmp_path)
    f.UB = None
    fit = fitted(f.scans[0])
    assert not fit.skewed['used'] and fit.skewed['maxima'] == 2 and 'no UB' in fit.skewed['why']


def test_one_maximum_is_kept_without_the_check(tmp_path):
    f = cclFile(tmp_path)
    scan = f.scans[0]
    x = STEP * (np.arange(POINTS) - (POINTS - 1) / 2.0)
    mean = LEVEL + 700.0 * np.exp(-0.5 * (x / 0.07) ** 2) / (0.07 * R2P) + 300.0 * np.exp(-0.5 * ((x - 0.1) / 0.2) ** 2) / (
        0.2 * R2P)
    scan.counts = np.random.default_rng(5).poisson(mean).astype(float)
    f.UB = None
    fit = fitted(scan)
    assert fit.skewed['used'], fit.skewed['why']
    assert fit.skewed['maxima'] == 1


# --- the Settings pop-up and the tab

def test_the_window_and_the_k_vectors_are_set_in_the_settings_pop_up(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    assert pointModel.DEFAULTS['neighbours'] == {'window': 1.0, 'kVectors': ''}
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    assert dialog.windowSpin.value() == 1.0 and dialog.kEdit.text() == ''
    dialog.windowSpin.setValue(2.5)
    dialog.kEdit.setText(' 0 0 1/3; 0.1, 0, 0 ')
    dialog.accept()
    assert dialog.result() == 1
    assert dialog.values()['neighbours'] == {'window': 2.5, 'kVectors': '0 0 1/3; 0.1, 0, 0'}
    n = pointModel.neighbours(dialog.values())
    assert n['window'] == 2.5 and np.allclose(n['kVectors'], [[0, 0, 1 / 3.0], [0.1, 0, 0]])
    assert pointModel.neighbours(pointModel.DEFAULTS) == {'window': 1.0, 'kVectors': None}
    for bad in ('0 0', '0 0 x', '1/0 0 0', '0 0 1; 1 2'):
        dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
        dialog.kEdit.setText(bad)
        dialog.accept()
        assert dialog.result() == 0 and 'k-vector' in window.complaints[-1]


def test_the_window_and_the_k_vectors_are_kept_and_broken_ones_fall_back(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    tab.setOptions(peaks=[KIND], neighbours={'window': 0.5, 'kVectors': '0 0 0.085'})
    assert 'two maxima: window 0.5 deg, k 0 0 0.085' in tab.summaryLabel.text()
    blob = window.configDict()
    tab.setOptions(**dict(pointModel.DEFAULTS, peaks=['Gaussian']))
    assert 'two maxima' not in tab.summaryLabel.text()
    window.applyConfig(blob)
    assert tab.opts['neighbours'] == {'window': 0.5, 'kVectors': '0 0 0.085'}
    for broken in ({'window': -1, 'kVectors': 'abc'}, {'window': 'x', 'kVectors': 3}, 'x', None):
        tab.applySettings({'neighbours': broken})
        assert tab.opts['neighbours'] == {'window': 1.0, 'kVectors': ''}


def test_the_tab_fits_with_the_k_vectors_of_its_settings(window, tmp_path):
    tab = window.pointTab
    scan = cclFile(tmp_path).scans[0]
    k = seenAt(scan, SECOND) - np.array(OWN)
    tab.openFiles([scan.source.path])
    tab.setOptions(peaks=[KIND], neighbours={'window': 1.0, 'kVectors': ' '.join('%.10f' % v for v in k)})
    tab.fitTicked()
    fit = tab.fits[0]
    assert not fit.skewed['used'] and 'not merged' in fit.skewed['why']
    tab.setOptions(neighbours={'window': 1.0, 'kVectors': ''})
    tab.fitTicked()
    assert tab.fits[0].skewed['used'] and tab.fits[0].skewed['maxima'] == 2


# --- the second maximum: added to the reflection, and said

@pytest.mark.parametrize('areas', [(600.0, 400.0), (400.0, 600.0), (900.0, 100.0)])
def test_a_kept_second_maximum_is_added_and_said_with_its_share_and_offset(tmp_path, areas):
    scan = cclFile(tmp_path, areas=areas).scans[0]
    fit = fitted(scan)
    assert fit.skewed['used'], fit.skewed['why']
    area, error = fit.values['amplitude'], fit.errors['amplitude']
    assert abs(area - sum(areas)) < 3 * error                          # added: the summed area
    second = fit.skewed['second']
    small = min(areas) / sum(areas)
    offset = (SECOND - FIRST) if areas[1] < areas[0] else (FIRST - SECOND)   # the weaker part from the stronger one
    assert abs(second['share'] - small) < 0.05 and abs(second['offset'] - offset) < 0.03
    text = cclFit.skewedText(fit.skewed)
    assert 'second maximum' in text and ('%.1f %%' % (100 * second['share'])) in text and ('%+.3f deg' % second['offset']) in text


def test_one_maximum_or_a_refused_pair_has_no_second_maximum(tmp_path):
    f = cclFile(tmp_path)
    satellite = seenAt(f.scans[0], SECOND)
    refused = fitted(f.scans[0], kVectors=[satellite - np.array(OWN)])
    assert not refused.skewed['used'] and not refused.skewed.get('second')
    scan = f.scans[0]
    x = STEP * (np.arange(POINTS) - (POINTS - 1) / 2.0)
    scan.counts = np.random.default_rng(5).poisson(LEVEL + 700.0 * np.exp(-0.5 * (x / 0.07) ** 2) / (0.07 * R2P) + 300.0 *
                                                   np.exp(-0.5 * ((x - 0.1) / 0.2) ** 2) / (0.2 * R2P)).astype(float)
    one = fitted(scan)
    assert one.skewed['used'] and one.skewed['maxima'] == 1 and not one.skewed.get('second')
    assert 'second maximum' not in cclFit.skewedText(one.skewed)


def test_the_second_maximum_is_in_the_fit_column_and_the_export_note(window, tmp_path):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    tab = window.pointTab
    scan = cclFile(tmp_path).scans[0]
    tab.openFiles([scan.source.path])
    tab.setOptions(peaks=[KIND])
    tab.fitTicked()
    fit = tab.fits[0]
    assert fit.skewed['used'] and fit.skewed['second']
    column = [c for c in range(tab.table.columnCount()) if tab.table.horizontalHeaderItem(c).text() == 'fit'][0]
    assert 'second maximum' in tab.table.item(0, column).text()
    words = pointModel.fitDescription(fit)
    assert 'second maximum' in words and ('%+.3f deg' % fit.skewed['second']['offset']) in words
    assert 'second maximum' in tab.exportNote()
