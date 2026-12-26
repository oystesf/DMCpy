# SPDX-License-Identifier: GPL-3.0-or-later
"""Width by direction: a Settings option, off by default. The user gives
a direction of the reciprocal lattice (a stacking direction, 0 0 1 for c*); the strong peaks of the data fit
sigma^2 = s_perp^2 sin^2 psi + s_par^2 cos^2 psi, psi the angle of Q = UB hkl to UB times that direction, and the
width model of each scan is that. Off, the width model is today's. Checked against angles and widths by hand, and
against peaks made with widths by that formula (forward model)."""
import numpy as np
import pytest

from DMCpyZEBRA import cclFit, pointWidth

from cclTab import window  # noqa: F401  (window: the fixture)
from cclWidth import W, gaussian, made, quiet

UB = np.diag([0.1, 0.1, 0.2])                 # a = b = 10, c = 5 (the test header)
PERP, PAR = 0.3, 0.12


def test_the_angle_of_q_to_the_direction():
    assert pointWidth.angleToDirection(UB, [0, 0, 2], [0, 0, 1]) == pytest.approx(0.0, abs=1e-12)
    assert pointWidth.angleToDirection(UB, [1, 0, 0], [0, 0, 1]) == pytest.approx(np.pi / 2)
    assert pointWidth.angleToDirection(UB, [1, 0, 1], [0, 0, 1]) == pytest.approx(np.arctan2(0.1, 0.2))
    assert pointWidth.angleToDirection(UB, [0, 0, -3], [0, 0, 1]) == pytest.approx(0.0, abs=1e-12)    # a line
    assert np.isnan(pointWidth.angleToDirection(UB, [0, 0, 0], [0, 0, 1]))


def test_the_width_by_direction_is_the_formula():
    p = dict(sPerp=PERP, sPar=PAR)
    for psi in (0.0, 0.4, np.pi / 2):
        assert pointWidth.sigmaByDirection(psi, p) == pytest.approx(
            np.sqrt(PERP ** 2 * np.sin(psi) ** 2 + PAR ** 2 * np.cos(psi) ** 2))


def test_the_refit_by_direction_recovers_s_perp_and_s_par_and_keeps_what_it_cannot_fit():
    rng = np.random.default_rng(31)
    psi = rng.uniform(0, np.pi / 2, 60)
    width = np.sqrt(PERP ** 2 * np.sin(psi) ** 2 + PAR ** 2 * np.cos(psi) ** 2) * np.exp(0.03 * rng.standard_normal(60))
    width[:2] *= 3.0                                         # two outliers, left out by the clip
    start = dict(W, direction=[0, 0, 1])
    new, why = pointWidth.refitDirection(psi, width, start)
    assert why == '' and new['peaksDir'] == 58
    assert abs(new['sPerp'] / PERP - 1) < 0.03 and abs(new['sPar'] / PAR - 1) < 0.03 and new['rmsDir'] < 0.04
    assert new['sourceDir'].startswith('refitted') and new['a'] == W['a'] and new['b'] == W['b']
    kept, why = pointWidth.refitDirection(psi[:10], width[:10], start)
    assert kept == start and 'fewer than' in why
    across = psi[psi > np.radians(50)]
    kept, why = pointWidth.refitDirection(across, np.full(len(across), PERP), start)
    assert kept == start and 'along' in why


def test_the_model_width_of_a_scan_is_by_direction_only_when_set():
    scan = made(20.0 + gaussian(0.05 * np.arange(-20, 21), 600.0, 0.0, 0.2), -1.0, 0.05, nu=10.0)
    scan.hkl = np.array([1.0, 0.0, 1.0])
    scan.source.UB = UB
    today = cclFit.modelWidth(scan, W)
    assert today == pytest.approx(float(pointWidth.sigma(10.0, 30.0, W)))
    assert cclFit.modelWidth(scan, dict(W, direction=[0, 0, 1])) == today          # not fitted yet: as today
    by = dict(W, direction=[0, 0, 1], sPerp=PERP, sPar=PAR)
    assert cclFit.modelWidth(scan, by) == pytest.approx(pointWidth.sigmaByDirection(np.arctan2(0.1, 0.2), by))
    scan.source.UB = None
    assert cclFit.modelWidth(scan, by) == today                                     # no UB: as today


def directionFile(folder):
    """A normal-beam file of the test header (UB above) with 30 strong omega scans of 41 points (0.05 apart) at nu 0,
    gamma 30, of hkl at angles 0-90 degrees to c*, each a peak of width sqrt(PERP^2 sin^2 psi + PAR^2 cos^2 psi)."""
    from cclRead import HEADER, write
    hkls = [(h, k, l) for h in range(0, 4) for k in range(0, 3) for l in range(0, 4) if (h, k, l) != (0, 0, 0)][:30]
    x = 0.05 * (np.arange(41) - 20)
    blocks = []
    for i, hkl in enumerate(hkls):
        psi = pointWidth.angleToDirection(UB, hkl, [0, 0, 1])
        s = np.sqrt(PERP ** 2 * np.sin(psi) ** 2 + PAR ** 2 * np.cos(psi) ** 2)
        counts = 20.0 + gaussian(x, 3000.0, 0.0, s)
        lines = '\n'.join(''.join('%12.5f' % c for c in counts[j:j + 10]) for j in range(0, 41, 10))
        blocks.append('%4d %7.3f %7.3f %7.3f %7.2f %7.2f %7.2f       0    0.00\n 41  0.0500      1000   1.500     0.000000 '
                      '2001-02-03 04:05:06 om  0.0500\n%s' % (i, hkl[0], hkl[1], hkl[2], 30.0, 10.0 * i, 0.0, lines))
    return write(folder, HEADER.format(mode='nb') + '\n'.join(blocks) + '\n', 'zebra2026n000021.ccl')


def test_the_settings_offer_it_off_and_the_tab_fits_it_to_the_strong_peaks(window, tmp_path):
    from cclTab import dmc_gui
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    gui = dmc_gui()
    tab = window.pointTab
    assert 'direction' not in pointModel.DEFAULTS['width']
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    try:
        boxes = {b.text(): b for b in dialog.findChildren(gui.QtWidgets.QCheckBox)}
        assert 'width by direction' in boxes and not boxes['width by direction'].isChecked()
        assert dialog.directionEdit.text() == '0 0 1' and 'direction' not in dialog.widthValues()
        boxes['width by direction'].setChecked(True)
        assert dialog.widthValues()['direction'] == [0.0, 0.0, 1.0]
        dialog.directionEdit.setText('0 0 x')
        assert dialog.widthValues() is None                                   # not a direction: said on OK
    finally:
        dialog.close()
    tab.openFiles([directionFile(tmp_path)])
    tab.setOptions(width=dict(tab.opts['width'], direction=[0.0, 0.0, 1.0]))
    tab.fitTicked()
    width = tab.opts['width']
    assert abs(width['sPerp'] / PERP - 1) < 0.05 and abs(width['sPar'] / PAR - 1) < 0.05, width
    assert 'by direction' in pointModel.widthSummary(width) and tab.fits[0].widthModel['byDirection'] is not None
    tab.table.selectRow(5)
    assert 'by direction' in tab.reportText.toPlainText()
    blob = window.configDict()
    tab.setOptions(width=dict(pointModel.DEFAULTS['width']))
    window.applyConfig(blob)
    assert tab.opts['width']['direction'] == [0.0, 0.0, 1.0] and tab.opts['width']['sPerp'] == width['sPerp']
