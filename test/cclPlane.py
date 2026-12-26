# SPDX-License-Identifier: GPL-3.0-or-later
"""The hkl plane: the hkl of the points of a scan from its angles and the UB of its file, the plane (a layer of the
lattice) and where points are drawn in it, the reflection lists, and the hkl plane page of the Point detector tab.

Against: angles of made-up reflections worked out here (Busing and Levy), on made-up files."""
import os
import re
import tempfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import cclPlane, cclRead  # noqa: E402

from cclRead import HEADER, write  # noqa: E402

MONOCLINIC = (6.2, 7.4, 9.1, 90.0, 103.5, 90.0)


def rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def bMatrix(cell):
    """Columns a*, b*, c* (without 2 pi), from the metric of the cell: B^T B = G*."""
    a, b, c, al, be, ga = cell
    ca, cb, cg = np.cos(np.radians([al, be, ga]))
    G = np.array([[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca], [a * c * cb, b * c * ca, c * c]])
    return np.linalg.cholesky(np.linalg.inv(G)).T


def ubOf(cell):
    return rz(23.0) @ ry(17.0) @ rz(-41.0) @ bMatrix(cell)


def bisecting(ub, wavelength, hkl, other=True):
    """2theta, omega, chi, phi of a reflection at the bisecting position (omega = theta), in the setting ZEBRA has
    (chi 180 - chi, phi + 180) or Busing and Levy's."""
    v = ub @ np.asarray(hkl, float)
    theta = np.degrees(np.arcsin(np.linalg.norm(v) * wavelength / 2))
    chi, phi = np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))), np.degrees(np.arctan2(v[1], v[0]))
    return (2 * theta, theta, 180.0 - chi, phi + 180.0) if other else (2 * theta, theta, chi, phi)


def normalBeam(ub, wavelength, hkl):
    """gamma, omega, nu of a reflection in normal beam."""
    v = ub @ np.asarray(hkl, float)
    nu = np.arcsin(wavelength * v[2])
    gamma = np.arccos((2 - (wavelength * np.linalg.norm(v)) ** 2) / (2 * np.cos(nu)))
    q = np.array([np.sin(gamma) * np.cos(nu), np.cos(gamma) * np.cos(nu) - 1.0])
    return np.degrees(gamma), np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(q[1], q[0])), np.degrees(nu)


def cclText(mode, ub, cell, reflections, wavelength=1.178):
    """A .ccl file of omega scans (21 points, 0.1 degrees) of the reflections, the peak 0.2 degrees above the centre and
    growing with the scan number."""
    text = re.sub(r'(?m)^UB\s*=.*$', 'UB = (%s)' % ', '.join(repr(float(v)) for v in ub.ravel()), HEADER.format(mode=mode))
    for name, value in zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), cell):
        text = re.sub(r'(?m)^%s\s*=.*$' % name, '%s = %r' % (name, value), text)
    text = re.sub(r'(?m)^wavelength\s*=.*$', 'wavelength = %r' % wavelength, text)
    x = 0.1 * (np.arange(21) - 10)
    for number, hkl in enumerate(reflections):
        angles = bisecting(ub, wavelength, hkl) if mode == 'bi' else normalBeam(ub, wavelength, hkl)
        counts = np.round(10.0 + (40.0 + 30.0 * number) * np.exp(-0.5 * ((x - 0.2) / 0.12) ** 2)).astype(int)
        text += '%4d %8.4f %8.4f %8.4f' % ((number,) + tuple(hkl)) + ''.join(' %9.4f' % a for a in angles) + \
            '       0    0.00\n 21  0.1000      1000   1.500     0.000000 2000-01-01 12:%02d:00 om  0.1000\n' % number + \
            '\n'.join(''.join('%8d' % c for c in counts[i:i + 10]) for i in range(0, 21, 10)) + '\n'
    return text


# --- angles to hkl

def test_the_angles_of_made_up_reflections_give_back_their_hkl():
    ub = ubOf(MONOCLINIC)
    for hkl in ([1, 2, 3], [2, -1, 1], [0, 3, -2], [0.5, 0, 1.5], [-2, 1, 0]):
        for other in (True, False):
            tt, om, chi, phi = bisecting(ub, 1.178, hkl, other)
            assert np.allclose(cclPlane.hklFromAngles(ub, 1.178, tt, om, 0.0, chi, phi), hkl, atol=1e-12, rtol=0)
        g, om, nu = normalBeam(ub, 1.178, hkl)
        assert np.allclose(cclPlane.hklFromAngles(ub, 1.178, g, om, nu), hkl, atol=1e-12, rtol=0)
    angles = np.array([bisecting(ub, 1.178, h) for h in ([1, 2, 3], [2, -1, 1])])
    assert cclPlane.hklFromAngles(ub, 1.178, angles[:, 0], angles[:, 1], 0.0, angles[:, 2], angles[:, 3]).shape == (2, 3)


def test_points_move_with_their_motor_and_o2t_moves_the_detector_twice(tmp_path):
    ub = ubOf(MONOCLINIC)
    f = cclRead.readCcl(write(tmp_path, cclText('nb', ub, MONOCLINIC, [(1, 0, 1), (2, 0, 0)])))
    first, second = f.scans
    a = cclPlane.pointAngles(first)
    assert np.allclose(a['omega'], first.angles['omega'] + 0.1 * (np.arange(21) - 10), atol=1e-12)
    assert np.all(a['gamma'] == first.angles['gamma']) and np.all(a['chi'] == 0) and np.all(a['phi'] == 0)
    hkl = cclPlane.scanHkl(first)
    assert hkl.shape == (21, 3) and np.allclose(hkl[10], [1, 0, 1], atol=1e-4)
    assert cclPlane.mostCounts(first) == 12 and cclPlane.problem(first) == ''
    second.motor = 'o2t'
    a = cclPlane.pointAngles(second)
    assert np.allclose(a['gamma'] - second.angles['gamma'], 2 * (a['omega'] - second.angles['omega']))
    f.UB = None
    assert cclPlane.problem(first) == 'the file has no UB'


# --- the plane

def test_a_point_is_drawn_along_x_and_y_at_their_true_angle_each_in_its_own_units():
    ub = ubOf(MONOCLINIC)
    plane = cclPlane.Plane(ub, '0 1 0', 0.0, 0.1, '1 0 0', '0 0 1')
    assert abs(plane.angle - (180.0 - 103.5)) < 1e-9
    c, s = np.cos(np.radians(76.5)), np.sin(np.radians(76.5))
    assert np.allclose(plane.coordinates([[1, 0, 1], [2, 0, 0], [0, 0, -3]]), [[1 + c, s], [2, 0], [-3 * c, -3 * s]])
    assert np.allclose(plane.coordinates([1, 0.3, 1]), plane.coordinates([1, 0, 1])), 'b* is the normal: no part in the plane'
    assert np.allclose(plane.hklAt(1 + c, s), [1, 0, 1]) and np.allclose(plane.hklAt(0.5, 0.25), plane.hklAt(0.5, 0.25))
    layer = cclPlane.Plane(ub, '0 1 0', 1.0, 0.1, '1 0 0', '0 0 1')
    assert np.allclose(layer.hklAt(*layer.coordinates([2, 1, -1])), [2, 1, -1])
    assert list(layer.inside([[1, 1, 1], [1, 1.09, 0], [1, 0.85, 0], [1, 0, 1]])) == [True, True, False, False]


def test_the_plane_is_a_layer_of_the_lattice():
    """0 0 1 of a monoclinic crystal: the layer h k 0 (u h + v k + w l = 0), where pyzebra's plane perpendicular to c*
    holds no lattice point but 0 k 0."""
    plane = cclPlane.Plane(ubOf(MONOCLINIC), '0 0 1', 0.0, 0.01, '1 0 0')
    assert list(plane.inside([[1, 1, 0], [3, -2, 0], [1, 0, 1], [0, 1, 0]])) == [True, True, False, True]
    assert list(plane.y) == [0, 1, 0]
    with pytest.raises(cclPlane.PlaneError, match='X = 1 0 1 is not in the plane'):
        cclPlane.Plane(ubOf(MONOCLINIC), '0 0 1', 0.0, 0.1, '1 0 1')
    with pytest.raises(cclPlane.PlaneError, match='parallel'):
        cclPlane.Plane(ubOf(MONOCLINIC), '0 0 1', 0.0, 0.1, '1 0 0', '-2 0 0')
    with pytest.raises(cclPlane.PlaneError, match='three numbers'):
        cclPlane.Plane(ubOf(MONOCLINIC), '0 0', 0.0, 0.1, '1 0 0')


def test_y_is_chosen_as_the_shortest_lattice_vector_nearest_to_90_degrees():
    hexagonal = ubOf((6.5, 6.5, 3.9, 90.0, 90.0, 120.0))
    assert list(cclPlane.Plane(hexagonal, '0 0 1', 0, 0.1, '1 0 0').y) == [0, 1, 0]
    assert abs(cclPlane.Plane(hexagonal, '0 0 1', 0, 0.1, '1 0 0').angle - 60.0) < 1e-9
    assert list(cclPlane.Plane(ubOf(MONOCLINIC), '0 1 0', 0, 0.1, '1 0 0').y) == [0, 0, 1]
    assert list(cclPlane.Plane(hexagonal, '1 -1 0', 0, 0.1, '1 1 0').y) == [0, 0, 1]


def test_the_grid_goes_through_the_lattice_points_of_the_layer():
    triclinic = ubOf((5.0, 6.0, 7.0, 80.0, 95.0, 105.0))
    plane = cclPlane.Plane(triclinic, '0 0 1', 1.0, 0.1, '1 0 0', '0 1 0')
    lines = plane.gridLines((-3, 3), (-3, 3))
    assert lines and all(len(seg) == 2 for seg in lines)
    a0, b0 = plane.origin()
    for hkl in ([0, 0, 1], [2, -1, 1], [-1, 2, 1]):
        a, b = plane.coefficients(hkl)
        assert abs((a - a0) - round(a - a0)) < 1e-9 and abs((b - b0) - round(b - b0)) < 1e-9
    assert plane.gridLines((-1e4, 1e4), (-1, 1), most=50) != [] and len(plane.gridLines((-1e4, 1e4), (-1e4, 1e4), most=50)) == 0


def test_k_vectors_and_reflection_lists(tmp_path):
    ks = [(0, 0, 0), (0.5, 0, 0), (0, 0, 0.5)]
    assert [cclPlane.kIndex(h, ks) for h in ([1, 0, 1], [1.5, 0, 1], [-0.5, 2, 0], [2, 0, 0.5], [0.25, 0, 0])] == \
        [0, 1, 1, 2, None]
    assert cclPlane.kIndex([1.505, 0, 1], ks, 0.01) == 1 and cclPlane.kIndex([1.52, 0, 1], ks, 0.01) is None
    path = write(tmp_path, '!-----\n!   h   k   l   F2  Gamma  Omega  Nu\n!-----\n  -1   0   0   35.4  21.500  -40.250  -1.250\n'
                           '  -1.0000   1.0000   0.5000     1.00000    22.125    31.375   -15.875\n\n', 'a.mhkl')
    assert np.allclose(cclPlane.readList(path), [[-1, 0, 0], [-1, 1, 0.5]])
    with pytest.raises(ValueError, match='b.hkl line 2'):
        cclPlane.readList(write(tmp_path, '! h k l\n 1 0\n', 'b.hkl'))


def test_area_and_ellipse(tmp_path):
    ub = ubOf(MONOCLINIC)
    scan = cclRead.readCcl(write(tmp_path, cclText('bi', ub, MONOCLINIC, [(1, 0, 1)]))).scans[0]
    x = 0.1 * (np.arange(21) - 10)
    expected = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    counts = np.round(10.0 + 40.0 * np.exp(-0.5 * ((x - 0.2) / 0.12) ** 2))
    assert abs(cclPlane.area(scan) - 100.0 * expected(counts - 10.0, x)) < 1e-6
    plane = cclPlane.Plane(ub, '0 1 0', 0, 0.1, '1 0 0', '0 0 1')
    centre = plane.coordinates(cclPlane.scanHkl(scan)[12])
    small = cclPlane.resolutionEllipse(scan, 12, plane, 0.3, 1.0, 1.0)
    large = cclPlane.resolutionEllipse(scan, 12, plane, 0.3, 1.0, 10.0)
    assert small.shape == (48, 2) and np.allclose(small[:-1].mean(axis=0), centre, atol=1e-9)
    assert np.allclose(large - centre, 10.0 * (small - centre), atol=1e-12)


# --- the page

def dmc_gui():
    return pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')


@pytest.fixture
def window(monkeypatch):
    gui = dmc_gui()
    app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
    complaints = []
    monkeypatch.setattr(gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(gui, 'noteBox', lambda parent, title, text: None)
    win = gui.MainWindow('')
    win.complaints = complaints
    yield win
    win.close()


def madeUpFolder(folder):
    ub = ubOf(MONOCLINIC)
    write(folder, cclText('bi', ub, MONOCLINIC, [(1, 0, 1), (2, 0, 0), (0.5, 0, 1), (1, 1, 1)]), 'zebra2026n000001.ccl')
    write(folder, cclText('nb', ub, MONOCLINIC, [(2, 0, -1), (1.5, 0, 0), (1, 1, 0)]), 'zebra2026n000002.ccl')
    write(folder, '! h k l\n 1 0 0 1\n 0 0 1 1\n 1 0 1 1\n 0 1 0 1\n', 'nuclear.hkl')
    write(folder, 'not a ccl file\n', 'zebra2026n000003.ccl')


def test_the_page_draws_ticked_files_in_the_plane(window, tmp_path):
    gui = dmc_gui()
    page = window.pointTab.planePage
    assert window.pointTab.pages.tabText(3) == 'hkl plane' and page.findChildren(gui.QtWidgets.QComboBox) == []
    madeUpFolder(tmp_path)
    window.filesTab.folderEdit.setText(str(tmp_path))
    window.pointTab.listFolder()
    assert [page.fileList.item(i).text() for i in range(page.fileList.count())] == [
        'zebra2026n000001.ccl', 'zebra2026n000002.ccl', 'zebra2026n000003.ccl'] and page.listList.count() == 1
    assert page.drawn == [] and page.infoLabel.text().startswith('Tick files')
    page.setOptions(normal='0 1 0', x='1 0 0', y='0 0 1', kVectors='0 0 0\n0.5 0 0')
    page.tick(['zebra2026n000001.ccl', 'zebra2026n000002.ccl', 'zebra2026n000003.ccl'], ['nuclear.hkl'])
    assert sorted((f.mode, s.hklText()) for f, s, _, _ in page.drawn) == [
        ('bi', '0.50 0.00 1.00'), ('bi', '1 0 1'), ('bi', '2 0 0'), ('nb', '1.50 0.00 0.00'), ('nb', '2 0 -1')]
    info = page.infoLabel.text()
    assert info.startswith('5 of 7 scans in the plane u h + v k + w l = 0 +- 0.1 ([u v w] = 0 1 0); 3 reflections of 1 '
                           'lists.') and 'zebra2026n000003.ccl: not read' in info
    ax = page.canvas.figure.axes[0]
    colours = {tuple(np.round(c.get_facecolor()[0][:3], 3)) for c in ax.collections if c.get_picker()}
    assert len(colours) == 2, 'two k-vectors'
    assert ax.format_coord(1.0, 0.0).endswith('h k l  1.000 0.000 0.000')
    assert page.describe(0).startswith('zebra2026n000001.ccl scan 0: h k l 1 0 1 in the file')
    page.setOptions(offset=1.0)
    assert sorted(s.hklText() for _, s, _, _ in page.drawn) == ['1 1 0', '1 1 1']
    lines = len(ax.lines)
    page.setOptions(offset=0.0, ellipses=True)
    assert len(page.canvas.figure.axes[0].lines) > lines
    page.setOptions(x='0 1 0')
    assert page.drawn == [] and 'The plane cannot be drawn: X = 0 1 0 is not in the plane' in page.infoLabel.text()
    page.setOptions(x='1 0 0', kVectors='0 0')
    assert 'k-vector line 1 is not three numbers' in page.infoLabel.text() and len(page.drawn) == 5
    blob = window.pointTab.settings()
    assert blob['plane']['normal'] == '0 1 0' and blob['plane']['ellipses'] is True
    page.applySettings({})
    assert page.normalEdit.text() == '0 0 1' and page.lineRadio.isChecked()
    window.pointTab.applySettings(blob)
    assert page.normalEdit.text() == '0 1 0' and page.ellipseRadio.isChecked()
    page._tickFiles(False)
    assert page.drawn == []


def drawnPlane(window, folder):
    page = window.pointTab.planePage
    madeUpFolder(folder)
    window.filesTab.folderEdit.setText(str(folder))
    window.pointTab.listFolder()
    page.setOptions(normal='0 1 0', x='1 0 0', y='0 0 1', kVectors='0 0 0\n0.5 0 0')
    page.tick(['zebra2026n000001.ccl', 'zebra2026n000002.ccl'])
    return page


def test_the_arrows_are_drawn_over_the_markers_in_a_colour_of_their_own(window, tmp_path):
    from matplotlib.colors import same_color
    from DMCpyZEBRA.gui import pointPlane
    page = drawnPlane(window, tmp_path)
    ax = page.canvas.figure.axes[0]
    markers = [c for c in ax.collections if c.get_picker()]
    assert len(markers) == len(page._arrows) == len(page.drawn) == 5
    for marker, (shaft, head) in zip(markers, page._arrows):
        assert shaft.zorder > marker.zorder and head.zorder > marker.zorder
        assert same_color(shaft.get_color(), pointPlane.ARROW) and same_color(head.arrow_patch.get_facecolor(),
                                                                             pointPlane.ARROW)
        assert not same_color(marker.get_facecolor()[0], pointPlane.ARROW)
    page.setOptions(ellipses=True)
    ax = page.canvas.figure.axes[0]
    under = min(c.zorder for c in ax.collections if c.get_picker())
    ellipses = [line for line in ax.lines if same_color(line.get_color(), pointPlane.ARROW)]
    assert page._arrows == [] and len(ellipses) > 5 and all(e.zorder < under for e in ellipses), 'under the markers'


def test_arrows_and_markers_are_told_apart_by_colour_blind_readers():
    """OKLab Delta E x 100 between the arrows and every colour a marker can have: at least 8 for protanopes and
    deuteranopes (Machado, Oliveira and Fernandes 2009, severity 1) and 15 for normal vision."""
    from matplotlib.colors import to_rgb
    from DMCpyZEBRA.gui import pointPlane
    machado = {'protan': [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                          [-0.003882, -0.048116, 1.051998]],
               'deutan': [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                          [-0.011820, 0.042940, 0.968881]],
               'normal': np.eye(3)}

    def oklab(colour, kind):
        c = np.array(to_rgb(colour))
        linear = np.clip(np.array(machado[kind]) @ np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4), 0, 1)
        lms = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                                [0.0883024619, 0.2817188376, 0.6299787005]]) @ linear)
        return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                         [0.0259040371, 0.7827717662, -0.8086757660]]) @ lms
    for marker in ['C%d' % i for i in range(10)] + [pointPlane.OTHER]:
        for kind, least in (('protan', 8.0), ('deutan', 8.0), ('normal', 15.0)):
            assert 100 * np.linalg.norm(oklab(pointPlane.ARROW, kind) - oklab(marker, kind)) >= least, (marker, kind)


def test_arrows_and_markers_are_scaled_without_drawing_the_page_again(window, tmp_path):
    gui = dmc_gui()
    page = drawnPlane(window, tmp_path)
    assert page.findChildren(gui.QtWidgets.QComboBox) == [] and page.arrowSpin.value() == 1.0 == page.markerSpin.value()
    ax, markers = page.canvas.figure.axes[0], list(page._markers)
    sizes = np.array([m.get_sizes()[0] for m in markers])
    shafts = [shaft.get_xydata().copy() for shaft, _ in page._arrows]
    page.markerSpin.setValue(2.0)
    page.arrowSpin.setValue(5.0)
    assert page.canvas.figure.axes[0] is ax and all(a is b for a, b in zip(page._markers, markers))
    assert np.allclose([m.get_sizes()[0] for m in markers], 4.0 * sizes), 'twice as wide'

    def scaled():
        for (_, _, _, i), (shaft, head), before in zip(page.drawn, page._arrows, shafts):
            assert np.allclose(shaft.get_xydata(), before[i] + 5.0 * (before - before[i])), 'about the most counts'
            assert np.allclose(head.xy, shaft.get_xydata()[-1]) and np.allclose(head.xyann, shaft.get_xydata()[-2])
    scaled()
    blob = window.pointTab.settings()
    assert (blob['plane']['arrowScale'], blob['plane']['markerScale']) == (5.0, 2.0)
    page.applySettings({'arrowScale': 'long', 'markerScale': -1.0})
    assert (page.arrowSpin.value(), page.markerSpin.value()) == (1.0, 1.0)
    window.pointTab.applySettings(blob)
    assert (page.arrowSpin.value(), page.markerSpin.value()) == (5.0, 2.0)
    scaled()
    assert np.allclose([m.get_sizes()[0] for m in page._markers], 4.0 * sizes)


def test_ticking_files_by_hand_draws_once_after_the_last_tick(window, tmp_path):
    """Each tick of a file is a click; the plane is drawn once, 250 ms after the last of them, not at every tick
    (37 s for 30 ticks of real files)."""
    Qt = dmc_gui().QtCore.Qt
    QtCore = dmc_gui().QtCore
    page = window.pointTab.planePage
    madeUpFolder(tmp_path)
    window.filesTab.folderEdit.setText(str(tmp_path))
    window.pointTab.listFolder()
    page.setOptions(normal='0 1 0', x='1 0 0', y='0 0 1')
    page.tick([])
    for i in (0, 1):
        page.fileList.item(i).setCheckState(Qt.Checked)
    page.listList.item(0).setCheckState(Qt.Checked)
    assert page.drawn == [] and page._redraw.isActive(), 'not drawn at each tick'
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(600, loop.quit)
    loop.exec_()
    assert len(page.drawn) == 5 and not page._redraw.isActive()


def test_the_reflection_lists_are_in_a_splitter_with_the_files_and_larger(window, tmp_path):
    """The box of the reflection lists can be dragged larger, and is larger to start with."""
    QtWidgets, Qt = dmc_gui().QtWidgets, dmc_gui().QtCore.Qt
    page = window.pointTab.planePage
    split = page.listSplit
    assert isinstance(split, QtWidgets.QSplitter) and split.orientation() == Qt.Vertical
    assert split.isAncestorOf(page.fileList) and split.isAncestorOf(page.listList)
    assert split.indexOf(split.widget(1)) == 1 and split.widget(1).isAncestorOf(page.listList)
    assert page.listList.maximumHeight() >= 16777215 and not split.childrenCollapsible()
    assert split.sizes()[1] >= 150, 'larger than the 90 pixels it had'
    window.resize(1400, 900)
    window.pointTab.pages.setCurrentWidget(page)
    window.show()
    try:
        QtWidgets.QApplication.processEvents()
        total = sum(split.sizes())
        split.setSizes([total // 4, total - total // 4])               # as a drag of the handle does
        QtWidgets.QApplication.processEvents()
        assert page.listList.height() > total // 2
    finally:
        window.hide()
