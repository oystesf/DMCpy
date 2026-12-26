# SPDX-License-Identifier: GPL-3.0-or-later
"""Our own reflection list: reflections inside limits with their angles in normal beam and bisecting, the snake
sort, and the .hkl/.mhkl files NICOS reads; and the Reflection list page of the Point detector tab; on made-up crystals."""
import os
import re
import tempfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import cclList  # noqa: E402

from cclRead import write  # noqa: E402


# --- the sort

def test_the_sort_keeps_every_reflection_and_goes_up_and_down_in_turn():
    """Values on the edges of the steps, which pyzebra drops (a grid of nu -4, -1, 2, 5 and omega -100..100 in steps of
    3 and 4: it gives 15 of 20)."""
    nu, om = np.meshgrid([-4.0, -1.0, 2.0, 5.0], [-100.0, -50.0, 0.0, 50.0, 100.0], indexing='ij')
    values = {'gamma': np.full(20, 30.0), 'nu': nu.ravel(), 'omega': om.ravel()}
    order = cclList.snakeOrder(values, ['gamma', 'nu', 'omega'], [50, 3, 4])
    assert sorted(order) == list(range(20))
    assert list(values['nu'][order]) == [-4.0] * 5 + [-1.0] * 5 + [2.0] * 5 + [5.0] * 5
    assert list(values['omega'][order][:10]) == [-100.0, -50.0, 0.0, 50.0, 100.0, 100.0, 50.0, 0.0, -50.0, -100.0]


# --- bisecting

def test_bisecting_angles_give_back_their_hkl():
    from DMCpyZEBRA import cclPlane
    ub = np.array([[0.11, 0.02, -0.01], [-0.03, 0.12, 0.02], [0.01, -0.02, 0.21]])
    hkl = np.array([[1, 2, 3], [-2, 1, 0], [0.5, 0, -1.5]], dtype=float)
    a = cclList.bisecting(ub, 1.178, hkl)
    assert np.allclose(cclPlane.hklFromAngles(ub, 1.178, a[:, 0], a[:, 1], 0.0, a[:, 2], a[:, 3]), hkl, atol=1e-10)
    assert np.allclose(a[:, 1], a[:, 0] / 2)
    n = cclList.normalBeam(ub, 1.178, hkl)
    assert np.allclose(cclPlane.hklFromAngles(ub, 1.178, n[:, 0], n[:, 1], n[:, 2]), hkl, atol=1e-10)


# --- the list

def test_centring_satellites_and_limits():
    ub = np.diag([0.2, 0.2, 0.2])
    count = lambda centring: len(cclList.latticePoints(ub, [(-2, 2)] * 3, 1.0, centring))  # noqa: E731
    assert [count(c) for c in ('P', 'I', 'F', 'C', 'R')] == [124, 62, 34, 64, 40]
    made = cclList.make(ub, 1.178, 'nb', {'gamma': (0, 180), 'omega': (-360, 360), 'nu': (-90, 90)},
                        [(-1, 1), (-1, 1), (-1, 1)], (0.0, 1.0), 'P', [(0.5, 0.0, 0.0), (0.0, 0.0, 0.0)])
    whole = np.all(made.hkl == np.round(made.hkl), axis=1)
    assert whole.sum() == 24 and set(made.k[whole]) == {-1} and set(made.k[~whole]) == {0}, '0 0 1 and 0 0 -1 are vertical: out of reach'
    assert sorted({h[0] for h in made.hkl[~whole]}) == [-0.5, 0.5], 'G +- k inside the hkl limits'
    assert np.all(np.abs(made.hkl[~whole][:, 0]) == 0.5) and len(made.hkl[~whole]) == 18
    few = cclList.make(ub, 1.178, 'nb', {'gamma': (0, 30), 'omega': (-360, 360), 'nu': (-90, 90)}, None, (0.0, 1.0))
    wide = cclList.make(ub, 1.178, 'nb', {'gamma': (0, 180), 'omega': (-360, 360), 'nu': (-90, 90)}, None, (0.0, 1.0))
    assert np.all(few.angles['gamma'] <= 30) and np.all(few.s <= 1.0) and 0 < len(few) < len(wide)


def test_a_turning_angle_is_moved_into_its_limits():
    inside, moved = cclList.inLimits({'omega': np.array([170.0, -170.0, 0.0]), 'gamma': np.array([10.0, 10.0, 200.0])},
                                     {'omega': (-200.0, 100.0), 'gamma': (0.0, 120.0)})
    assert list(inside) == [True, True, False] and list(moved['omega']) == [-190.0, -170.0, 0.0]


def test_the_files_are_as_nicos_reads_them(tmp_path):
    ub = np.diag([0.2, 0.2, 0.25])
    made = cclList.make(ub, 1.178, 'nb', None, [(-1, 1), (-1, 1), (0, 1)], (0.0, 0.5), 'P', [(0.0, 0.0, 0.5)])
    whole = np.where(made.k < 0)[0]
    path = cclList.write(str(tmp_path / 'a.hkl'), made.take(whole))
    raw = open(path, 'rb').read()
    assert b'\r' not in raw and raw.endswith(b'\n')
    first = raw.decode().splitlines()[0]
    assert len(first) == 54 and re.match(r'^[ -]{1,3}\d[ -]{1,3}\d[ -]{1,3}\d     1\.00000( {1,9}-?\d+\.\d{3}){3}$', first)
    hkl, f2, given = cclList.read(path)
    assert np.allclose(hkl, made.hkl[whole]) and np.all(f2 == 1.0) and np.allclose(given[:, 1], made.angles['omega'][whole],
                                                                                   atol=5e-4)
    path = cclList.write(str(tmp_path / 'a.mhkl'), made.take(np.where(made.k >= 0)[0]))
    assert len(open(path).read().splitlines()[0]) == 69
    bi = cclList.make(ub, 1.178, 'bi', None, None, (0.0, 0.3))
    assert len(cclList.lines(bi)[0]) == 12 + 12 + 40
    with pytest.raises(ValueError, match='b.hkl line 2 has 2 numbers'):
        cclList.read(write(tmp_path, ' 1 0 0\n 1 0\n', 'b.hkl'))


# --- the page

def dmc_gui():
    return pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')


@pytest.fixture
def window(monkeypatch):
    gui = dmc_gui()
    app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])  # noqa: F841
    complaints = []
    monkeypatch.setattr(gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(gui, 'noteBox', lambda parent, title, text: None)
    win = gui.MainWindow('')
    win.complaints = complaints
    yield win
    win.close()


#: a made-up crystal: its UB is U B of the cell, U = Rz(23) Ry(17) Rz(-41)
CFL = """TITLE made up
SPGR  P 6/m
CELL  6.50 6.50   3.90    90.0000  90.0000 120.0000
WAVE  2.305  !Wavelength
UBMAT     !Busing-Levy UB-matrix
     0.1635590     0.1252609     0.0690076
    -0.0571847     0.1160008     0.0292920
    -0.0391987    -0.0491090     0.2452063
HLIM    -12 12 -12 12 -5 3
SRANG   0.0  0.7
kvect        0.5  0.0  0.0
"""


def test_the_page_makes_sorts_draws_saves_and_opens_a_list(window, tmp_path):
    gui = dmc_gui()
    page = window.pointTab.listPage
    assert window.pointTab.pages.tabText(4) == 'Reflection list' and page.findChildren(gui.QtWidgets.QComboBox) == []
    assert any('No space-group extinctions beyond the centring, and no structure factors' in w.text()
               for w in page.findChildren(gui.QtWidgets.QLabel))
    page.fromFile(write(tmp_path, CFL, 'made.cfl'))
    assert page.infoLabel.text().startswith('From made.cfl: cell, ub, wavelength, hklLimits, sRange, centring, kVectors')
    assert page.wavelengthSpin.value() == 2.305 and page.hklBox.isChecked() and page.kEdit.toPlainText() == '0.5 0 0'
    page.makeList()
    assert page.infoLabel.text() == '124 reflections inside the limits: 63 lattice points, 61 satellites.'
    assert page.table.rowCount() == 124 and page.table.horizontalHeaderItem(5).text() == 'gamma'
    ax = page.canvas.figure.axes[0]
    assert ax.get_xlabel() == 'gamma (deg)' and ax.get_ylabel() == 'nu (deg)'
    gamma = page.reflections.angles['gamma']
    assert np.all(np.diff(np.floor((gamma - np.floor(gamma.min())) / 5.0)) >= 0), 'gamma in steps of 5 first'
    page.sortTable.selectRow(2)
    page._move(-2)
    assert [page.sortTable.item(r, 0).text() for r in range(3)] == ['omega', 'gamma', 'nu']
    page.sortList()
    assert page.canvas.figure.axes[0].get_xlabel() == 'omega (deg)'
    paths = page.saveTo(str(tmp_path / 'list.hkl'))
    assert [os.path.basename(p) for p in paths] == ['list.hkl', 'list.mhkl', 'list_list.txt']
    assert len(open(paths[0]).read().splitlines()) == 63 and len(open(paths[1]).read().splitlines()) == 61
    assert 'sorted: omega step 5, gamma step 5, nu step 5 (snake order)' in open(paths[2]).read()
    page.openList(paths[1])
    assert page.infoLabel.text().startswith('list.mhkl: 61 reflections. Largest difference of the angles here from the '
                                            'file: 0.000') and page.table.rowCount() == 61
    page.modeRadios['bi'].setChecked(True)
    assert sorted(page.limitSpins) == ['2theta', 'chi', 'omega', 'phi'] and page.sortTable.rowCount() == 4
    page.makeList()
    assert page.reflections.mode == 'bi' and page.table.horizontalHeaderItem(5).text() == '2theta'
    blob = window.pointTab.settings()
    assert blob['list']['mode'] == 'bi' and blob['list']['wavelength'] == 2.305
    page.applySettings({})
    assert page.modeRadios['nb'].isChecked() and page.wavelengthSpin.value() == 1.178
    window.pointTab.applySettings(blob)
    assert page.modeRadios['bi'].isChecked() and page.kEdit.toPlainText() == '0.5 0 0'
    page.ubEdits[0].setText('1 2')
    page.makeList()
    assert page.infoLabel.text() == 'No list: the UB is three rows of three numbers.'


# --- what an impatient user found

def test_the_sort_keeps_rows_that_cannot_be_reached_at_the_end():
    values = {'gamma': np.array([10.0, np.nan, 30.0, 12.0]), 'nu': np.zeros(4), 'omega': np.array([0.0, 0.0, np.nan, 1.0])}
    order = cclList.snakeOrder(values, ['gamma', 'nu', 'omega'], [5, 5, 5])
    assert list(order) == [0, 3, 1, 2], 'the reachable ones sorted, then the others in the order of the list'


def test_a_tiny_step_sorts_quickly_and_a_step_below_the_least_is_refused():
    import time
    rng = np.random.default_rng(1)
    values = {'gamma': rng.uniform(5, 110, 200), 'nu': rng.uniform(-20, 20, 200), 'omega': rng.uniform(-180, 120, 200)}
    start = time.time()
    order = cclList.snakeOrder(values, ['gamma', 'nu', 'omega'], [0.001, 0.001, 5])
    assert sorted(order) == list(range(200)) and time.time() - start < 5.0
    assert list(cclList.snakeOrder(values, ['gamma', 'nu', 'omega'], [5, 3, 5])) == \
        list(cclList.snakeOrder(values, ['gamma', 'nu', 'omega'], [5.0, 3.0, 1.0])), 'the last step is not used'
    for step in (0.0, -5.0, 1e-300, float('nan')):
        with pytest.raises(ValueError, match='step'):
            cclList.snakeOrder(values, ['gamma', 'nu', 'omega'], [step, 5, 5])


def test_the_f2_of_a_list_is_kept_when_it_is_written_again(tmp_path):
    ub = np.diag([0.2, 0.2, 0.25])
    made = cclList.make(ub, 1.178, 'nb', None, [(-1, 1), (-1, 1), (0, 1)], (0.0, 0.5), 'P')
    made.f2 = np.arange(len(made), dtype=float) + 0.5
    path = cclList.write(str(tmp_path / 'a.hkl'), made)
    hkl, f2, given = cclList.read(path)
    assert np.allclose(f2, made.f2)
    again = cclList.ReflectionList(hkl, -np.ones(len(hkl), dtype=int), made.s, made.angles, 'nb', given, f2=f2)
    assert np.allclose(again.take([2, 0]).f2, f2[[2, 0]])
    assert [float(l[12:24]) for l in cclList.lines(again.take([1]))] == [f2[1]]


def test_a_cfl_without_a_wavelength_or_with_a_short_cell_is_refused(tmp_path):
    with pytest.raises(ValueError, match='WAVE'):
        cclList.readCfl(write(tmp_path, 'CELL 5 5 5 90 90 90\nWAVE 0\n', 'a.cfl'))
    with pytest.raises(ValueError, match='CELL'):
        cclList.readCfl(write(tmp_path, 'CELL 5 5\nWAVE 1.178\n', 'b.cfl'))


def test_sin_theta_over_lambda_ends_at_one_over_lambda_and_a_list_too_large_is_refused():
    ub = np.diag([0.2, 0.2, 0.2])
    made = cclList.make(ub, 2.0, 'nb', {'gamma': (0, 180), 'omega': (-360, 360), 'nu': (-90, 90)}, None, (0.0, 5.0))
    assert len(made) and made.s.max() <= 0.5 + 1e-12
    with pytest.raises(ValueError, match='lattice points'):
        cclList.make(np.diag([0.02, 0.02, 0.02]), 0.1, 'nb', None, None, (0.0, 5.0))


def test_the_page_keeps_f2_and_does_not_save_over_the_list_it_opened(window, tmp_path):
    page = window.pointTab.listPage
    page.makeList()
    paths = page.saveTo(str(tmp_path / 'first.hkl'))
    text = open(paths[0]).read().splitlines()
    text = [line[:12] + '%12.5f' % (10.0 + i) + line[24:] for i, line in enumerate(text)]
    with open(paths[0], 'w', newline='\n') as fh:
        fh.write('\n'.join(text) + '\n')
    page.openList(paths[0])
    page.sortList()
    saved = page.saveTo(str(tmp_path / 'second.hkl'))
    assert sorted(float(l[12:24]) for l in open(saved[0]).read().splitlines()) == [10.0 + i for i in range(len(text))]
    before = open(paths[0]).read()
    assert page.saveTo(paths[0]) == [] and 'opened from' in window.complaints[-1] and open(paths[0]).read() == before


def test_a_sort_step_that_is_not_a_number_is_said_and_the_mode_still_switches(window):
    page = window.pointTab.listPage
    page.sortTable.item(0, 1).setText('abc')
    page.modeRadios['bi'].setChecked(True)
    assert page.mode() == 'bi' and 'not a number above' in page.infoLabel.text()
    page.modeRadios['nb'].setChecked(True)
    page.sortTable.item(1, 1).setText('0')
    page.makeList()
    assert 'not a number above' in page.infoLabel.text()


def test_limits_the_wrong_way_round_are_said(window):
    page = window.pointTab.listPage
    page.hklBox.setChecked(True)
    page.hklSpins[0].setValue(3)
    page.hklSpins[1].setValue(-3)
    page.makeList()
    assert page.infoLabel.text().startswith('No list:') and 'h from 3 to -3' in page.infoLabel.text()
    page.hklBox.setChecked(False)
    page.sSpins[0].setValue(0.5)
    page.sSpins[1].setValue(0.1)
    page.makeList()
    assert page.infoLabel.text().startswith('No list:') and 'sin(theta)/lambda' in page.infoLabel.text()


def test_a_small_ub_that_is_not_singular_is_taken(window):
    page = window.pointTab.listPage
    for row, edit in enumerate(page.ubEdits):
        edit.setText(' '.join('1e-5' if i == row else '0' for i in range(3)))
    page.makeList()
    assert 'singular' not in page.infoLabel.text()
    page.ubEdits[2].setText('0 1e-5 0')
    page.makeList()
    assert 'singular' in page.infoLabel.text()


def test_the_note_gives_the_sort_of_the_list_saved(window, tmp_path):
    page = window.pointTab.listPage
    page.makeList()
    page.modeRadios['bi'].setChecked(True)                          # the list is still of normal beam
    paths = page.saveTo(str(tmp_path / 'list.hkl'))
    note = open(paths[-1]).read()
    assert 'sorted: gamma step' in note and '2theta' not in note.split('sorted:')[1]
