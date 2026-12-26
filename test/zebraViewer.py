# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D viewer on ZEBRA scans, and the button that takes the UB of the file. Made-up files and volumes."""
import os
import tempfile
import warnings

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import DataFile, DataSet, zebraUB
from DMCpyZEBRA.Viewer3D import Viewer3D
from DMCpyZEBRA.gui import dmccore
from zebrafile import onDisk

D = 'entry1__ZEBRA__area_detector2__'


def quiet(f, *a, **k):
    import contextlib
    import io
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        return f(*a, **k)


# --- the viewer itself

def volume(shape, seed=1):
    edges = [np.linspace(0, 0.1 * n, n + 1) for n in shape]
    bins = np.meshgrid(*edges, indexing='ij')
    data = np.random.default_rng(seed).random(shape) + 0.1
    data[0, 1, :] = np.nan
    return data, bins


def shown(viewer):
    """(x index, y index) image of what is drawn, masked where nothing is."""
    array = np.ma.array(viewer.im.get_array())
    nx, ny = viewer.masked_array.shape[:2]
    return np.ma.reshape(array, (ny, nx)).T


@pytest.fixture
def raising(monkeypatch):
    """matplotlib prints what goes wrong in a callback and goes on; here it fails the test."""
    import matplotlib.cbook as cbook
    monkeypatch.setattr(cbook, '_get_running_interactive_framework', lambda: None)


@pytest.mark.parametrize('shape', [(5, 8, 4), (8, 5, 4), (6, 6, 6), (3, 9, 7)])
@pytest.mark.parametrize('axis, order', [(2, (0, 1, 2)), (1, (0, 2, 1)), (0, (1, 2, 0))])
def test_every_slice_is_drawn_as_it_is_in_the_volume(shape, axis, order, raising):
    import matplotlib.pyplot as plt
    data, bins = volume(shape)
    viewer = Viewer3D(data, bins, axis=2)
    if axis != 2:
        viewer.changeAxis(axis)
    expected = data.transpose(order)
    for plane in list(range(expected.shape[2])) + [1, 0]:
        viewer.setPlane(plane)
        picture, wanted = shown(viewer), expected[:, :, plane]
        np.testing.assert_array_equal(np.ma.getmaskarray(picture), np.isnan(wanted))
        np.testing.assert_allclose(picture.filled(-1), np.where(np.isnan(wanted), -1, wanted))
    plt.close('all')


def test_the_first_picture_is_not_empty(raising):
    import matplotlib.pyplot as plt
    data, bins = volume((5, 8, 4))
    viewer = Viewer3D(data, bins, axis=2)
    assert not np.ma.getmaskarray(shown(viewer)).all()
    plt.close('all')


# --- a scan with a spot that belongs to a known reflection

def crystal(gamma=24.0, nu=5.0, frame=10, row=40, column=100, n=21, wavelength=1.178):
    """(header of a file, hkl of its spot, Q of the spot): the UB puts (1 0 0) at a pixel of a frame, and the counts are there."""
    g, v = np.radians([gamma, nu])
    place = np.array([(column - 128) * 0.734, 0, (row - 64) * 1.4809])
    middle = np.array([0, 561.0 * np.cos(v), 561.0 * np.sin(v)])
    up = np.array([0, -np.sin(v), np.cos(v)])
    flat = middle + np.array([place[0], 0, 0]) + up * place[2]
    lab = np.array([flat[0] * np.cos(g) + flat[1] * np.sin(g), flat[1] * np.cos(g) - flat[0] * np.sin(g), flat[2]])
    k = 2 * np.pi / wavelength
    q = k * (lab / np.linalg.norm(lab) - [0, 1, 0])
    omega = -40.0 + 0.25 * np.arange(n)
    a = np.radians(-omega[frame])
    Q = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ q
    first = Q / np.linalg.norm(Q)
    second = np.cross([0, 0, 1], first)
    second /= np.linalg.norm(second)
    third = np.cross(first, second)
    lengths = [np.linalg.norm(Q) / (2 * np.pi), 1 / 6.1, 1 / 4.4]
    UB = np.array([first * lengths[0], second * lengths[1], third * lengths[2]]).T
    cell = [1 / lengths[0], 6.1, 4.4, 90.0, 90.0, 90.0]
    data = np.zeros((n, 256, 128), np.uint32)
    f, c, r = np.ogrid[:n, :256, :128]
    data += np.round(4000 * np.exp(-0.5 * (((f - frame) / 1.5) ** 2 + ((c - column) / 3.0) ** 2 + ((r - row) / 2.0) ** 2))).astype(np.uint32)
    header = {D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([nu]), D + 'distance': np.array([561.0]), D + 'data': data,
              'entry1__sample__UB': UB.ravel(), 'entry1__sample__cell': np.array(cell),
              'entry1__ZEBRA__monochromator__wavelength': np.array([wavelength])}
    return dict(header, n=n, omega=omega), (1, 0, 0), Q


def made(folder, name='zebra2026n000001.hdf', **arguments):
    return quiet(DataFile.loadDataFile, onDisk(os.path.join(str(folder), name), **arguments))


@pytest.fixture
def window(monkeypatch):
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    complaints, asked = [], []

    def report(parent, what):
        import traceback
        complaints.append('%s: %s' % (what, traceback.format_exc().strip().splitlines()[-1]))

    def confirm(parent, title, text):
        asked.append(text)
        return win.answer
    monkeypatch.setattr(dmc_gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(dmc_gui, 'noteBox', lambda parent, title, text: None)
    monkeypatch.setattr(dmc_gui, 'reportException', report)
    monkeypatch.setattr(dmc_gui, 'confirmBox', confirm)
    win = dmc_gui.MainWindow('')
    win.complaints, win.asked, win.answer, win.app = complaints, asked, True, app
    yield win
    win.viewerTab.discard()
    win.filesTab.shutdown()
    win.close()


def load(win, *files):
    quiet(win._dataLoaded, DataSet.DataSet(list(files)))


def build(win, rlu=False, size=0.02):
    tab = win.viewerTab
    tab.spaceCombo.setCurrentIndex(0 if rlu else 1)
    for w in (tab.dqx, tab.dqy, tab.dqz):
        w.setValue(size)
    quiet(tab.rebuild)
    return tab.viewer


# --- the viewer tab

@pytest.mark.parametrize('nu', [0.0, 5.0, 13.0, -14.0])
@pytest.mark.parametrize('wavelength', [0.79, 1.178, 2.305])
def test_the_viewer_opens_on_a_slice_with_data(window, tmp_path, nu, wavelength, raising):
    header, _, Q = crystal(nu=nu, wavelength=wavelength)
    load(window, made(tmp_path, **header))
    viewer = build(window)
    assert window.complaints == [] and viewer is not None
    picture = shown(viewer)
    assert (picture.filled(0) > 0).any()
    np.testing.assert_allclose(picture.filled(-1), viewer.masked_array[:, :, int(viewer.value)].filled(-1))


def test_the_viewer_opens_on_the_horizontal_plane_if_there_are_data_in_it(window, tmp_path, raising):
    # the spot is far from the plane; there are only a few counts in it
    header, _, Q = crystal(nu=0.0, row=20)
    few = (np.random.default_rng(3).random(header[D + 'data'].shape) < 0.02).astype(np.uint32)
    load(window, made(tmp_path, **dict(header, **{D + 'data': header[D + 'data'] + few})))
    viewer = build(window)
    assert abs(Q[2]) > 0.3 and abs(viewer.calculateValue()) < 0.02


@pytest.mark.parametrize('rlu', [False, True])
def test_the_spot_and_its_marker_are_at_the_same_place(window, tmp_path, rlu, raising):
    header, hkl, Q = crystal()
    df = made(tmp_path, **header)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    assert window.complaints == [] and window.sampleTab.ubApplied
    viewer = build(window, rlu)
    assert window.complaints == [] and viewer is not None
    window.viewerTab.predictedBox.setChecked(True)
    at = {text: position for position, text, kind in window.viewerTab.overlayPeaks() if kind == 'predicted'}
    position = at['%d %d %d' % hkl]
    centres = [0.5 * (e[1:] + e[:-1]) for e in (viewer.bins[0][:, 0, 0], viewer.bins[1][0, :, 0], viewer.bins[2][0, 0, :])]
    w = np.nan_to_num(viewer.Data)
    w = np.where(w > 0.2 * w.max(), w, 0)
    grid = np.meshgrid(*centres, indexing='ij')
    middle = np.array([(w * g).sum() / w.sum() for g in grid])
    assert np.linalg.norm(middle - position) < 0.02
    # on the slice of the spot it is drawn, and what is drawn there is bright
    plane = int(np.argmin(np.abs(centres[2] - position[2])))
    viewer.setPlane(plane)
    window.viewerTab._drawOverlays()
    marks = [a for a in window.viewerTab._overlay if hasattr(a, 'get_xdata')]
    assert any(abs(float(m.get_xdata()[0]) - position[0]) < 1e-6 and abs(float(m.get_ydata()[0]) - position[1]) < 1e-6 for m in marks)
    ix, iy = [int(np.argmin(np.abs(c - p))) for c, p in zip(centres[:2], position)]
    assert shown(viewer)[ix, iy] > 0.2 * np.nanmax(viewer.Data)


def test_the_predicted_peaks_start_unticked_with_a_UB_and_label_them_ticked(window, tmp_path):
    # the function is off by default
    header, _, _ = crystal()
    load(window, made(tmp_path, **header))
    window.sampleTab.fileUBButton.click()
    tab = window.viewerTab
    build(window, rlu=True)
    assert window.sampleTab.ubApplied and window.complaints == []
    assert not tab.predictedBox.isChecked() and tab.labelPeaksBox.isChecked()
    assert [kind for _, _, kind in tab.overlayPeaks() if kind == 'predicted'] == []


def test_the_predicted_markers_are_the_reflections_the_scans_reach_on_the_lit_panel(window, tmp_path):
    # DMC's viewer: of the reflections the planner's functions reach with the first file, those that a scan reaches
    # on the lit flat panel within its A3 range (Integration._onPanel), with a step and three pixels to spare
    from DMCpyZEBRA import Integration
    header, _, _ = crystal(gamma=24.0)
    one = made(tmp_path, 'zebra2026n000001.hdf', **header)
    two = made(tmp_path, 'zebra2026n000002.hdf', **dict(header, **{D + 'polar_angle': np.float64([60.0])}))
    load(window, one, two)
    window.sampleTab.fileUBButton.click()
    window.viewerTab.spaceCombo.setCurrentIndex(1)
    window.viewerTab.predictedBox.setChecked(True)
    names = {text for _, text, kind in window.viewerTab.overlayPeaks() if kind == 'predicted'}
    qMin, qMax = dmccore.qRange(one.twoTheta, one.Ki)
    reachable = {'%d %d %d' % (r['H'], r['K'], r['L'])
                 for r in dmccore.reachableReflections(one.sample, one.Ki, qMin, qMax, hklMax=dmccore.hklBounds(one.sample, qMax))}
    ub = np.asarray(window.ds[0].sample.UB, dtype=float)
    measured = {'%d %d %d' % tuple(int(round(v)) for v in hkl) for hkl in Integration.visibleReflections(window.ds, ub)} & reachable
    assert measured and measured <= names < reachable and window.complaints == []


def test_a_lifted_arm_loaded_after_a_level_one_shows_its_l_1_reflection_in_its_slice_and_none_outside_its_coverage(window, tmp_path):
    # the predicted reflections in 3D from every loaded scan, not the list the planner makes for the arm of the first
    # file: a level scan first, then the arm at nu 13, which measures l = 1, 18 degrees up, above the middle of the panel
    header, _, Q = crystal(nu=13.0, row=100, column=100)
    # c* up and a*, b* level, as the crystal is mounted: the spot of crystal() is (1 0 1)
    a, c = np.array([Q[0], Q[1], 0.0]), np.array([0.0, 0.0, Q[2]])
    b = np.cross([0, 0, 1.0], a) / np.linalg.norm(a) * 2 * np.pi / 6.1
    crystal_ = {'entry1__sample__UB': (np.array([a, b, c]).T / (2 * np.pi)).ravel(),
                'entry1__sample__cell': np.array([2 * np.pi / np.linalg.norm(a), 6.1, 2 * np.pi / Q[2], 90.0, 90.0, 90.0])}
    level = made(tmp_path, 'zebra2026n000001.hdf', **dict(header, **crystal_, **{D + 'tilt_angle': np.float64([0.0])}))
    lifted = made(tmp_path, 'zebra2026n000002.hdf', **dict(header, **crystal_))
    load(window, level, lifted)
    assert window.sampleTab.ubApplied
    window.viewerTab.labelPeaksBox.setChecked(True)
    window.viewerTab.predictedBox.setChecked(True)
    viewer = build(window, rlu=True)
    at = {text: position for position, text, kind in window.viewerTab.overlayPeaks() if kind == 'predicted'}
    assert '1 0 1' in at and '1 0 -1' not in at and window.complaints == []
    centres = 0.5 * (viewer.bins[2][0, 0, 1:] + viewer.bins[2][0, 0, :-1])
    viewer.setPlane(int(np.argmin(np.abs(centres - at['1 0 1'][2]))))
    window.viewerTab._drawOverlays()
    assert '1 0 1' in [a.get_text() for a in window.viewerTab._overlay if hasattr(a, 'get_text')]


def test_the_automatic_top_of_the_single_step_of_a_ZEBRA_scan_is_not_its_single_counts(window, tmp_path):
    # DMC's Interactive tab: the top comes from the non-zero counts of every frame, by the median rule where single
    # counts are most of them; the frame shown has zeros and single counts only
    rng = np.random.default_rng(3)
    counts = (rng.random((12, 256, 128)) < 0.03).astype(np.uint32)
    counts[5:7, 126:130, 62:66] = rng.integers(3, 10, (2, 4, 4))
    load(window, made(tmp_path, n=12, omega=10.0 + 0.5 * np.arange(12), **{D + 'data': counts}))
    tab = window.interactiveTab
    quiet(tab.rebuild)
    tab.viewer.indexSlider.set_val(0)
    shown = np.asarray(tab.viewer.data[0], dtype=float)
    one = np.nanmin(np.where(shown > 0, shown, np.nan))
    low, top = tab._limitsFor(tab.viewer.ax_singleStep)
    assert tab.scaleCombo.currentText() == '1 - 99 %' and np.nanmax(shown) == one
    assert low == 0 and 2 * one <= top <= np.nanmax(tab.viewer.data), (low, top, one)


# --- the UB of the file


def test_without_data_the_button_says_so(window):
    window.sampleTab.fileUBButton.click()
    assert len(window.complaints) == 1 and 'Load some files first' in window.complaints[0]


def test_files_with_different_UB_are_refused_and_named(window, tmp_path):
    header, _, _ = crystal()
    other = dict(header, **{'entry1__sample__UB': np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ header['entry1__sample__UB'].reshape(3, 3)})
    other['entry1__sample__UB'] = other['entry1__sample__UB'].ravel()
    load(window, made(tmp_path, 'zebra2026n000001.hdf', **header), made(tmp_path, 'zebra2026n000002.hdf', **other))
    window.sampleTab.fileUBButton.click()
    assert len(window.complaints) == 1 and 'different UB' in window.complaints[0] and 'zebra2026n000002.hdf' in window.complaints[0]
    assert not window.sampleTab.ubApplied


def test_a_UB_that_is_not_of_the_cell_is_refused(window, tmp_path):
    header, _, _ = crystal()
    load(window, made(tmp_path, **dict(header, **{'entry1__sample__cell': np.array([9.0, 9.0, 9.0, 90.0, 90.0, 90.0])})))
    window.sampleTab.fileUBButton.click()
    assert len(window.complaints) == 1 and 'does not belong to the cell' in window.complaints[0] and not window.sampleTab.ubApplied


@pytest.mark.parametrize('answer', [True, False])
def test_another_UB_is_replaced_only_when_that_is_wanted(window, tmp_path, answer):
    header, _, _ = crystal()
    df = made(tmp_path, **header)
    load(window, df)
    window.sampleTab.ubApplied, window.sampleTab.ubSource = True, 'refined from 12 reflections'
    other = 2 * np.pi * np.diag([0.1, 0.2, 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        df.sample.unitCell = np.array([10.0, 5.0, 1 / 0.3, 90.0, 90.0, 90.0])
    df.sample.UB = other.copy()
    df.sample.getProjectionVectorsFromUB()
    window.sampleTab.setUnitCell([10.0, 5.0, 1 / 0.3, 90.0, 90.0, 90.0])
    window.answer = answer
    window.sampleTab.fileUBButton.click()
    assert len(window.asked) == 1 and 'refined from 12 reflections' in window.asked[0]
    wanted = 2 * np.pi * header['entry1__sample__UB'].reshape(3, 3) if answer else other
    np.testing.assert_allclose(df.sample.UB, wanted, rtol=1e-6)
    if answer:
        np.testing.assert_allclose(np.ravel(df.sample.unitCell), header['entry1__sample__cell'], rtol=1e-6)
        np.testing.assert_allclose(window.sampleTab.unitCell(), header['entry1__sample__cell'], atol=1e-4)
        assert 'the UB of the file' in window.sampleTab.ubSource
        # the picture is turned so that a* of that UB is along x
        along = df.sample.ROT @ wanted[:, 0]
        np.testing.assert_allclose(along / np.linalg.norm(along), [1, 0, 0], atol=1e-9)


def test_the_UB_of_the_file_is_kept_whatever_is_done_to_the_one_in_use(tmp_path):
    header, _, _ = crystal()
    df = made(tmp_path, **header)
    df.sample.UB *= 3.0
    np.testing.assert_allclose(df.fileUB, 2 * np.pi * header['entry1__sample__UB'].reshape(3, 3), rtol=1e-6)


def test_the_typed_plot_axes_are_used(window, tmp_path):
    header, _, _ = crystal()
    df = made(tmp_path, **header)
    load(window, df)
    window.sampleTab.p1Edit.setText('1 0 0')
    window.sampleTab.p2Edit.setText('0 0 1')
    window.sampleTab.fileUBButton.click()
    assert window.complaints == []
    along = np.abs(df.sample.projectionVectors.T)
    np.testing.assert_allclose(along[0] / np.linalg.norm(along[0]), [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(along[1] / np.linalg.norm(along[1]), [0, 0, 1], atol=1e-9)


def test_without_plot_axes_they_are_the_axes_of_the_cell(window, tmp_path):
    header, _, _ = crystal()
    df = made(tmp_path, **header)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    np.testing.assert_allclose(df.sample.projectionVectors, np.eye(3), atol=1e-9)


def test_wrong_plot_axes_are_said_and_the_UB_is_not_applied(window, tmp_path):
    header, _, _ = crystal()
    window.sampleTab.p1Edit.setText('1 0')
    load(window, made(tmp_path, **header))
    window.sampleTab.fileUBButton.click()
    assert len(window.complaints) == 1 and not window.sampleTab.ubApplied


def test_the_other_tabs_are_told(window, tmp_path):
    header, _, _ = crystal()
    load(window, made(tmp_path, **header))
    said = []
    window.sampleTab.ubChanged.connect(lambda: said.append(1))
    window.sampleTab.fileUBButton.click()
    assert said == [1]


# --- what is wrong with a UB

UB0 = np.array([[0.15, 0.0, 0.0], [0.0, 0.16, 0.0], [0.0, 0.0, 0.24]])
CELL0 = [1 / 0.15, 1 / 0.16, 1 / 0.24, 90.0, 90.0, 90.0]


@pytest.mark.parametrize('UB, cell, words', [
    (UB0, CELL0, ''), (0 * UB0, CELL0, 'zero or singular'), (np.ones((3, 3)), CELL0, 'zero or singular'),
    (np.eye(3) / (2 * np.pi), CELL0, 'placeholder'), (np.eye(3), CELL0, 'placeholder'),
    (UB0, [c * 1.2 for c in CELL0[:3]] + CELL0[3:], 'does not belong to the cell'),
    (UB0, [c * 1.03 for c in CELL0[:3]] + CELL0[3:], ''),
    (UB0, CELL0[:3] + [90.0, 90.0, 95.0], 'does not belong to the cell'),
    (UB0, [0.0] * 6, 'impossible'), (UB0 * np.nan, CELL0, 'zero or singular')])
def test_what_is_wrong_with_a_UB_is_said(UB, cell, words):
    said = zebraUB.problem(UB, cell)
    assert (said == '') if not words else (words in said)


def test_a_turned_UB_of_the_cell_is_fine():
    from scipy.spatial.transform import Rotation
    assert zebraUB.problem(Rotation.from_rotvec([0.3, 1.0, -2.0]).as_matrix() @ UB0, CELL0) == ''


def test_a_mirrored_UB_of_the_cell_is_refused_and_the_turned_one_is_not():
    """UB^T UB, and with it the comparison with the cell, is the same for the mirror image."""
    from scipy.spatial.transform import Rotation
    turned = Rotation.from_rotvec([0.3, 1.0, -2.0]).as_matrix() @ UB0
    assert zebraUB.problem(turned, CELL0) == '' and np.linalg.det(turned) > 0
    for mirrored in (np.diag([1.0, 1.0, -1.0]) @ turned, -turned, turned @ np.diag([1.0, -1.0, 1.0])):
        np.testing.assert_allclose(mirrored.T @ mirrored, turned.T @ turned, atol=1e-12)
        assert zebraUB.problem(mirrored, CELL0) == 'the UB is left-handed (det < 0)'
        assert zebraUB.problem(mirrored, CELL0, placeholder=False) == 'the UB is left-handed (det < 0)'
    assert 'does not belong to the cell' in zebraUB.problem(-turned, [c * 1.2 for c in CELL0[:3]] + CELL0[3:])


def test_add_to_ub_peaks_refuses_fractional_indices(window, tmp_path):
    """Ported from DMC, on ZEBRA: "Add to UB peaks" rounded typed indices to integers, so "1/3 1/3 0"
    went into the table as (0 0 0) and into Refine UB as a lattice reflection. It is refused, with a message."""
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path)]))
    viewer, ub = window.viewerTab, window.ubTab
    count = len(ub.peaks)
    viewer.qEdit.setText('0.5 0.5 0.0')
    viewer.alignHKLEdit.setText('1/3 1/3 0')
    viewer.addToPeaks()
    assert len(ub.peaks) == count, ub.peaks[count:]
    assert len(window.complaints) == 1 and 'whole numbers' in window.complaints[0], window.complaints
    viewer.alignHKLEdit.setText('1 1 0')                  # whole indices go in as before
    viewer.addToPeaks()
    assert len(ub.peaks) == count + 1 and ub.peaks[-1]['hkl'] == [1, 1, 0] and len(window.complaints) == 1


def test_the_distance_along_a_cut_has_its_unit(window):
    """Ported from DMC, on ZEBRA: the distance axis of a 1D cut had no unit, and in r.l.u. it is
    the length of the index difference, not 1/AA."""
    tab = window.cut1DTab
    pos = np.array([[0.0, 0.3, 0.6], [0.0, 0.4, 0.8], [0.0, 0.0, 0.0]])
    tab.xAxis.blockSignals(True)
    tab.xAxis.setCurrentIndex(3)
    tab.result = (pos, np.ones(3), np.ones(3))
    for names, unit in ((tab.AXES_Q, '(1/AA)'), (tab.AXES_HKL, '(rlu, length in H K L)')):
        tab.resultNames = names
        x, name = tab._xData()
        assert name == 'distance along cut ' + unit and np.allclose(x, [0.0, 0.5, 1.0]), name


def test_cutQPlane_refuses_three_points_on_one_line(tmp_path):
    """Found on DMC, here on ZEBRA: three points on one line gave the cut of an arbitrary plane
    through them, and two equal points an AttributeError about the distance of the plane. Both are refused, saying why."""
    ds = DataSet.DataSet([made(tmp_path)])
    for points in ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                   [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]]):
        with pytest.raises(AttributeError, match='one line'):
            quiet(ds.cutQPlane, points=np.array(points), width=0.2, dQx=0.03, dQy=0.03, steps=60, rlu=False)


def test_a_2d_cut_through_three_points_on_one_line_is_refused(window, tmp_path, monkeypatch):
    """Found on DMC, here on ZEBRA: P1 0 0 0, P2 1 0 0, P3 2 0 0 gave the map of an arbitrary
    plane without a word, and two equal points a raw AttributeError in the crash box. Both are refused with a message,
    before anything is cut (the cut is replaced here by one that only counts)."""
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path)]))
    tab, cuts = window.cut2DTab, []

    def counted(self, *args, **kwargs):
        cuts.append(kwargs.get('points'))
        raise RuntimeError('no cut in this test')
    monkeypatch.setattr(DataSet.DataSet, 'cutQPlane', counted)
    tab.rluBox.setChecked(False)
    tab.seriesBox.setChecked(False)
    for p1, p2, p3 in (('0 0 0', '1 0 0', '2 0 0'), ('0.5 0.5 0', '0.5 0.5 0', '0 1 0'), ('0 0 0', '1 1 0', '0 0 0')):
        before = len(window.complaints)
        tab.p1Edit.setText(p1)
        tab.p2Edit.setText(p2)
        tab.p3Edit.setText(p3)
        quiet(tab.cut)
        assert cuts == [], (p1, p2, p3, cuts)
        assert len(window.complaints) == before + 1 and 'one line' in window.complaints[-1], window.complaints[before:]
    tab.p3Edit.setText('0 1 0')                         # three points that give a plane are cut, as before
    quiet(tab.cut)
    assert len(cuts) == 1 and window.complaints[-1].startswith('2D cut'), window.complaints[-1:]


def test_a_cut_that_fails_or_is_not_made_keeps_the_settings_of_what_is_shown(window, tmp_path, monkeypatch):
    """Found on DMC, here on ZEBRA: a failed 2D or 1D cut kept the old map but took the new
    settings, so Export wrote the old data with the provenance of the failed cut; the same when no cut was made (whole
    series ticked, no series made). Result, settings and rlu change together, or not at all. The cut that fails is made
    up."""
    quiet(window._dataLoaded, DataSet.DataSet([made(tmp_path)]))
    two, one = window.cut2DTab, window.cut1DTab

    def broken(self, *args, **kwargs):
        raise RuntimeError('a cut that fails (made up for this test)')
    monkeypatch.setattr(DataSet.DataSet, 'cutQPlane', broken)
    monkeypatch.setattr(DataSet.DataSet, 'cut1D', broken)
    window.series = None
    one.fromTo.setChecked(True)
    for edit, text in ((two.p1Edit, '0 0 0'), (two.p2Edit, '1 0 0'), (two.p3Edit, '0 1 0'),
                       (one.p1Edit, '0 0 0'), (one.p2Edit, '1 0 0')):
        edit.setText(text)
    for tab, what in ((two, '2D cut'), (one, '1D cut')):
        tab.rluBox.setChecked(False)
        shown = ('the map shown', {'made': 'the cut shown'}, 'rlu of the cut shown', None)
        tab.result, tab.settings, tab.resultRlu, tab.seriesResult = shown
        for series, why in ((False, what), (True, None)):
            tab.seriesBox.setChecked(series)
            count = len(window.complaints)
            quiet(tab.cut)
            assert len(window.complaints) == count + 1, window.complaints[count:]
            if why:
                assert window.complaints[-1].startswith(why), window.complaints[-1]
            else:
                assert 'series' in window.complaints[-1], window.complaints[-1]
            kept = (tab.result, tab.settings, tab.resultRlu, tab.seriesResult)
            assert all(a is b for a, b in zip(kept, shown)), (what, series, kept)
        tab.seriesBox.setChecked(False)


def test_a_subtraction_with_no_pair_keeps_the_series(window, tmp_path):
    """Found on DMC, here on ZEBRA: two scans with other A3 steps (12 from 10 deg by 0.5, 10
    from 20 deg by 0.4) as a series along the file number, the second as the reference: no file has a file of the
    reference to be subtracted. The series was replaced by an empty one, and the whole-series cuts then raised. The
    series is kept, and the message says that nothing was subtracted and names the file left out."""
    from DMCpyZEBRA.gui import dmc_gui as gui
    one = made(tmp_path, 'zebra2026n000001.hdf', n=12, omega=10.0 + 0.5 * np.arange(12))
    two = made(tmp_path, 'zebra2026n000002.hdf', n=10, omega=20.0 + 0.4 * np.arange(10))
    quiet(window._dataLoaded, DataSet.DataSet([one, two]))
    assert gui.seriesPairs(window.ds, [0], [1]) == ([], [(0, 'no file of the reference with the same A3 steps')])
    dialog = window.filesTab.seriesDialog()
    dialog.alongN.setChecked(True)
    dialog.accept()
    series = window.series
    assert series is not None and series.get('sets') is None and len(series['groups']) == 2, series
    count = len(window.complaints)
    quiet(window.filesTab.subtractDialog().accept)
    assert window.series is series and window.series.get('sets') is None, window.series
    assert len(window.complaints) == count + 1 and 'Nothing was subtracted' in window.complaints[-1], window.complaints[count:]
    assert 'zebra2026n000001.hdf' in window.complaints[-1]
    assert [len(sub) for _name, _value, sub in gui.seriesSets(window, window)] == [1, 1]
