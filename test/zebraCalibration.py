# SPDX-License-Identifier: GPL-3.0-or-later
"""(ZEBRA) The calibration of the panel set by hand, the UB from another file, and the cell of the UB."""
import hashlib
import os

import h5py
import numpy as np
import pytest

from DMCpyZEBRA import flatPanel
from DMCpyZEBRA.gui import dmc_gui
from zebraRefusals import CELL, D, GOOD, PLACEHOLDER, UB0, load, made, path, quiet, window  # noqa: F401


@pytest.fixture(autouse=True)
def noCalibration(monkeypatch):
    monkeypatch.setattr(flatPanel, 'CALIBRATION', {})
    monkeypatch.setattr(flatPanel, 'NOTE', '')


def arm(folder, gamma, nu, distance=560.99, name='zebra2026n000001.hdf', **options):
    header = {D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([nu]), D + 'distance': np.array([distance])}
    return made(folder, name, options=options, **header)


def test_the_distance_is_the_files_changed_by_20_mm_less_file_by_file_and_a_typed_change_is_used(tmp_path):
    # the default: the file's distance less 20 mm; one absolute number cannot be right for files with different distances,
    # so a change is typed, not a distance
    plain, empty = arm(tmp_path, 24.0, 5.0, 538.0), arm(tmp_path, 24.0, 5.0, 538.0, panelCalibration={})
    for df in (plain, empty):
        assert (df.radius, df.twoThetaPosition, df.nu, tuple(df.pixelOffset)) == (0.518, 24.0, 5.0, (128.0, 64.0))
        assert df.panelGeometry['distance'] == (518.0, 538.0, 'default')
        assert all(source == 'file' for key, (_used, _file, source) in df.panelGeometry.items() if key != 'distance')
        assert df.status == flatPanel.status('distance = file - 20 mm (provisional): 518 mm from 538 mm')
    np.testing.assert_array_equal(plain.Q, empty.Q)
    other = arm(tmp_path, 24.0, 5.0, 561.0, 'zebra2026n000003.hdf')
    assert other.radius == 0.541 and flatPanel.note([plain.panelGeometry, other.panelGeometry]) == \
        'distance = file - 20 mm (provisional): 518 mm from 538 mm, 541 mm from 561 mm'
    set_ = arm(tmp_path, 24.0, 5.0, 538.0, panelCalibration={'distanceChange': -15})
    assert set_.radius == 0.523 and set_.panelGeometry['distance'] == (523.0, 538.0, 'calibration')
    assert 'distance = file - 15 mm (calibration, provisional): 523 mm from 538 mm' in set_.status
    other = arm(tmp_path, 24.0, 5.0, 561.0, 'zebra2026n000002.hdf', panelCalibration={'distanceChange': -15})
    assert other.radius == 0.546 and flatPanel.note([set_.panelGeometry, other.panelGeometry]) == \
        'distance = file - 15 mm (calibration, provisional): 523 mm from 538 mm, 546 mm from 561 mm'
    assert 'file + 5 mm' in arm(tmp_path, 24.0, 5.0, 538.0, 'zebra2026n000004.hdf', panelCalibration={'distanceChange': 5}).status


def test_an_absolute_distance_is_refused_with_words(tmp_path):
    with pytest.raises(ValueError, match='distanceChange'):
        arm(tmp_path, 24.0, 5.0, 538.0, panelCalibration={'distance': 519.0})


def test_the_detector_calibration_pop_up_asks_for_a_change_of_the_distance_20_mm_less_when_empty(window):
    dialog = window.filesTab.calibrationDialog()
    assert 'distance' not in dialog.edits and '-20' in dialog.edits['distanceChange'].placeholderText()
    assert '-20' not in dialog.edits['gamma0'].placeholderText()


def test_the_detector_calibration_pop_up_sets_reloads_says_and_is_remembered(window, tmp_path):
    load(window, arm(tmp_path, 24.0, 5.0, 538.0))
    dialog = window.filesTab.calibrationDialog()
    dialog.edits['distanceChange'].setText('-15')
    dialog.applyButton.click()
    window.wait(lambda: window.filesTab.loadThread is None and window.ds[0].radius == 0.523)
    assert flatPanel.CALIBRATION == {'distanceChange': -15.0} and window.configDict()['panelCalibration'] == {'distanceChange': -15.0}
    assert 'distance = file - 15 mm (calibration, provisional): 523 mm from 538 mm' in window.statusLabel.text()
    assert window.filesTab.calibrationDialog().edits['distanceChange'].text() == '-15'
    window.applyConfig(dict(window.configDict(), panelCalibration={}))
    assert flatPanel.CALIBRATION == {} and window.complaints == []


def test_an_old_typed_distance_in_the_saved_settings_is_not_used_and_said(window, tmp_path):
    # the settings of the earlier test copies hold "distance": 519.0, which a scan (561 mm) must not get
    window.applyConfig(dict(window.configDict(), panelCalibration={'distance': 519.0, 'gamma0': 0.25}))
    assert flatPanel.CALIBRATION == {'gamma0': 0.25} and window.complaints == []
    said = window.statusLabel.text() + ' ' + window.statusBar().currentMessage()
    assert '519' in said and 'file - 20 mm' in said
    load(window, arm(tmp_path, 24.0, 5.0, 560.99))
    assert abs(window.ds[0].radius - 0.54099) < 1e-12 and 'gamma zero +0.25 deg' in window.statusLabel.text()


def test_the_UB_of_another_file_is_read_and_applied_and_both_files_stay_as_they_are(window, tmp_path):
    turn = np.array([[np.cos(0.5), -np.sin(0.5), 0], [np.sin(0.5), np.cos(0.5), 0], [0, 0, 1.0]])
    other = path(tmp_path, 'zebra2026n000009.hdf', **{'entry1__sample__UB': (turn @ UB0).ravel(), 'entry1__sample__cell': np.array(CELL)})
    before = hashlib.sha1(open(other, 'rb').read()).hexdigest()
    load(window, made(tmp_path, **PLACEHOLDER))
    assert not window.sampleTab.ubApplied
    assert window.sampleTab.ubFromOtherFile(other)
    np.testing.assert_allclose(window.ds[0].sample.UB, 2 * np.pi * turn @ UB0, atol=1e-9)
    assert window.sampleTab.ubSource == 'from file zebra2026n000009.hdf (read only, not verified)'
    np.testing.assert_allclose(window.sampleTab.unitCell(), CELL, atol=1e-3)
    assert hashlib.sha1(open(other, 'rb').read()).hexdigest() == before and np.allclose(window.ds[0].fileUB, 2 * np.pi * PLACEHOLDER['entry1__sample__UB'].reshape(3, 3))


@pytest.mark.parametrize('kind', ['placeholder', 'no UB', 'not ZEBRA'])
def test_a_file_without_a_UB_that_can_be_used_is_refused_with_words(window, tmp_path, kind):
    load(window, made(tmp_path, **PLACEHOLDER))
    if kind == 'not ZEBRA':
        other = str(tmp_path / 'other.hdf')
        with h5py.File(other, 'w') as f:
            f['entry1/sample/UB'] = UB0.ravel()
    else:
        other = path(tmp_path, 'zebra2026n000009.hdf', **(PLACEHOLDER if kind == 'placeholder' else {'entry1__sample__UB': np.zeros(9)}))
    assert not window.sampleTab.ubFromOtherFile(other) and not window.sampleTab.ubApplied
    assert len(window.complaints) == 1 and {'placeholder': 'placeholder', 'no UB': 'singular', 'not ZEBRA': 'not a ZEBRA file'}[kind] in window.complaints[0]


def test_a_stored_cell_one_percent_off_its_UB_gives_the_cell_of_the_UB_and_says_so(window, tmp_path):
    stored = [CELL[0] * 1.01] + CELL[1:]
    load(window, made(tmp_path, **{'entry1__sample__UB': UB0.ravel(), 'entry1__sample__cell': np.array(stored)}))
    assert window.sampleTab.ubApplied
    np.testing.assert_allclose(window.sampleTab.unitCell(), CELL, atol=1e-3)
    np.testing.assert_allclose(np.ravel(window.ds[0].sample.unitCell)[:6], CELL, atol=1e-3)
    assert 'cell of the UB used, 7 7 4 90 90 120; zebra2026n000001.hdf stores 7.07 7 4 90 90 120' in window.statusLabel.text()
