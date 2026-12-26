# SPDX-License-Identifier: GPL-3.0-or-later
"""What DMC's UB tab, Sample tab and planner get from beneath for a ZEBRA scan: against brute force and the window."""
import copy

import numpy as np
import pytest

from DMCpyZEBRA import DataSet, Integration, UB
from DMCpyZEBRA.gui import dmccore
from zebraPlan import ARMS, beam, lit, solutions
from zebraRefusals import BI, D, PLACEHOLDER, UB0, load, made, quiet, small, window

OMEGA = -60.0 + 3.0 * np.arange(40)                       # A3 from 60 down to -57, steps of 3 degrees


@pytest.fixture(autouse=True)
def nothingInUse():
    dmccore.usePanel(None)
    yield
    dmccore.usePanel(None)


def wide(folder, gamma=24.0, nu=0.0, name='zebra2026n000001.hdf', **other):
    return made(folder, name, **dict({'n': 40, 'omega': OMEGA, D + 'polar_angle': np.float64([gamma]),
                                      D + 'tilt_angle': np.float64([nu])}, **other))


def seen(df, Q, margin):
    """Whether the scan has Q on the lit panel, so many pixels (and 0.3 margin degrees) inside the edges: by brute force."""
    k, a3 = float(df.Ki), np.sort(np.asarray(df.A3, dtype=float))
    low, high = a3[0] - 1.5 - 0.3 * margin, a3[-1] + 1.5 + 0.3 * margin
    return any(lit(beam(Q, a, k), df.twoThetaPosition, df.nu, margin) and low < (a - low) % 360 + low < high
               for a in solutions(Q, k))


def compare(df, found, places):
    """found against brute force, leaving out what lies within a pixel or 0.3 degree of an edge."""
    safe = {hkl for hkl, Q in places.items() if seen(df, Q, 1.0)}
    possible = {hkl for hkl, Q in places.items() if seen(df, Q, -1.0)}
    assert len(safe) > 3
    assert safe <= set(found) and set(found) & set(places) <= possible


@pytest.mark.parametrize('gamma, nu', ARMS)
def test_predict_gives_the_reflections_the_lit_panel_sees_within_the_scan(tmp_path, gamma, nu):
    df = wide(tmp_path, gamma, nu)
    found = [tuple(int(v) for v in hkl) for hkl in Integration.visibleReflections([df], df.sample.UB)]
    places = {(h, k, l): 2 * np.pi * UB0 @ np.array([h, k, l], float)
              for h in range(-4, 5) for k in range(-4, 5) for l in range(-3, 4) if (h, k, l) != (0, 0, 0)}
    compare(df, found, places)


def test_predict_gives_the_satellites_the_lit_panel_sees(tmp_path):
    df = wide(tmp_path, 24.0, 10.0)
    vector = np.array([0.2, 0.0, 0.0])
    found = [tuple(round(float(v), 6) for v in hkl) for hkl in Integration.visibleReflections([df], df.sample.UB, propagation=vector)]
    places = {}
    for hkl in ((h, k, l) for h in range(-4, 5) for k in range(-4, 5) for l in range(-3, 4)):
        for sign in (1, -1):
            satellite = tuple(round(float(v), 6) for v in np.array(hkl, float) + sign * vector)
            places[satellite] = 2 * np.pi * UB0 @ np.array(satellite)
    compare(df, [hkl for hkl in found if hkl[0] != round(hkl[0])], places)


def test_predict_refuses_a_bisecting_scan_with_words(tmp_path):
    df = made(tmp_path, **dict(BI, phi=40.0, chi=20.0 + 0.5 * np.arange(12)))      # chi moving; a phi-scan at any chi is predicted
    with pytest.raises(ValueError, match='zebra2026n000001.hdf.*bisecting.*chi moves'):
        Integration.visibleReflections([df], df.sample.UB)


@pytest.mark.parametrize('gamma, nu', ARMS)
def test_the_A3_of_a_predicted_row_is_that_of_the_frame_that_sees_it(tmp_path, gamma, nu):
    df = made(tmp_path, **{D + 'polar_angle': np.float64([gamma]), D + 'tilt_angle': np.float64([nu])})
    for row, column in ((20, 30), (64, 128), (110, 225)):
        Q = df.rotMat[:, :, 4] @ df.q_temp[:, row, column]
        a3 = UB.braggA3(Q, float(df.Ki), side=UB.detectorSide(df))
        assert abs((a3 - df.A3[4] + 180) % 360 - 180) < 1e-4


def test_the_window_predicts_what_the_scan_sees(window, tmp_path):
    df = wide(tmp_path, 24.0, 10.0)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    assert quiet(window.ubTab.predictReflections) and window.complaints == []
    rows = {tuple(p['hkl']) for p in window.ubTab.peaks if p.get('state') == 'predicted'}
    assert rows and rows == {tuple(hkl) for hkl in Integration.visibleReflections([df], df.sample.UB)}


def test_the_vectors_loading_puts_on_the_samples_are_not_projection_vectors(window, tmp_path):
    load(window, made(tmp_path, **PLACEHOLDER))
    tab = window.sampleTab
    assert tab.projectionInUse() is None
    tab.p1Edit.setText('1 0 0')
    tab.p2Edit.setText('0 0 1')
    tab.setProjection()
    np.testing.assert_allclose(tab.projectionInUse(), [[1, 0, 0], [0, 0, 1]])


def test_the_UB_of_the_file_sets_projection_vectors(window, tmp_path):
    load(window, made(tmp_path))
    window.sampleTab.fileUBButton.click()
    assert window.complaints == [] and window.sampleTab.projectionInUse() is not None


def test_the_planner_without_a_file_says_that_the_arm_comes_from_one(window):
    tab = window.plannerTab
    tab.orientCombo.setCurrentIndex(1)
    tab.wavelengthEdit.setText('1.178')
    tab.compute()
    assert len(window.complaints) == 1 and 'arm of the detector' in window.complaints[0]


def test_the_planner_shades_what_the_loaded_scan_swept(window, tmp_path):
    load(window, wide(tmp_path))
    window.sampleTab.fileUBButton.click()
    tab = window.plannerTab
    tab.compute()
    assert window.complaints == []
    filled = [p for ax in tab.canvas.figure.axes for p in ax.patches if p.get_label() == 'measured (loaded files)']
    assert filled and len(filled[0].get_xy()) > 10


@pytest.mark.parametrize('nu', [0.0, 13.0])
def test_the_planner_draws_every_reflection_of_the_layer_in_the_shell_and_fills_what_the_lit_panel_reached(window, tmp_path, nu):
    # all the peaks around are predicted; at nu 13 the arm does not reach the plane
    df = wide(tmp_path, 24.0, nu)
    load(window, df)
    window.sampleTab.fileUBButton.click()
    tab = window.plannerTab
    said = []
    tab.statusMessage.connect(said.append)
    tab.compute()
    assert window.complaints == [] and window.sampleTab.ubApplied
    reached = sum(r['reached'] for r in tab.reflections)
    words = '%d reflections in the layer, %d reached by the panel' % (len(tab.reflections), reached)
    assert said[-1] == words and 'reflections   : ' + words in tab.report.toPlainText()
    k = float(df.Ki)
    qMin, qMax = dmccore.qRange(df.twoTheta, k)
    layer = {(h, k_, 0): 2 * np.pi * UB0 @ np.array([h, k_, 0.0]) for h in range(-9, 10) for k_ in range(-9, 10) if (h, k_) != (0, 0)}
    layer = {hkl: Q for hkl, Q in layer.items() if qMin <= np.linalg.norm(Q) <= qMax}
    drawn = dmccore.inPlane(tab.reflections, tab.planeTol.value())
    assert len(layer) > 10 and {(r['H'], r['K'], r['L']) for r in drawn} == set(layer)
    filled = {(r['H'], r['K'], r['L']) for r, on in zip(drawn, tab._covered(drawn, tab.measuredSegments())) if on}
    safe = {hkl for hkl, Q in layer.items() if seen(df, Q, 1.0)}
    possible = {hkl for hkl, Q in layer.items() if seen(df, Q, -1.0)}
    assert safe <= filled <= possible and bool(safe) == (nu == 0.0)
    labels = [line.get_label() for ax in tab.canvas.figure.axes for line in ax.get_lines()]
    assert 'not covered (%d)' % (len(layer) - len(filled)) in labels and (not filled or 'measured (%d)' % len(filled) in labels)


# --- the UB of the file on loading

def test_loading_applies_the_UB_the_files_agree_on(window, tmp_path):
    load(window, made(tmp_path), made(tmp_path, 'zebra2026n000002.hdf'))
    tab = window.sampleTab
    assert tab.ubApplied and window.complaints == [] and window.asked == []
    assert 'applied on loading' in tab.ubSource and 'the UB of the file is applied' in window.status.currentMessage()
    np.testing.assert_allclose(window.ds[0].sample.UB, 2 * np.pi * UB0, atol=1e-9)


def test_loading_a_placeholder_UB_applies_none_without_a_word(window, tmp_path):
    load(window, made(tmp_path, **PLACEHOLDER))
    assert not window.sampleTab.ubApplied and window.complaints == [] and window.asked == []


def test_loading_files_with_different_UB_applies_none_without_a_word(window, tmp_path):
    turned = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]) @ UB0
    load(window, made(tmp_path), made(tmp_path, 'zebra2026n000002.hdf', **{'entry1__sample__UB': turned.ravel()}))
    assert not window.sampleTab.ubApplied and window.complaints == [] and window.asked == []


# --- DMC's lattice lines and Integrate settings, on a ZEBRA window

def test_the_lattice_check_draws_dashed_lattice_lines_for_a_ZEBRA_scan(window, tmp_path):
    load(window, wide(tmp_path, 24.0, 10.0))
    assert quiet(window.ubTab.predictReflections) and window.complaints == []
    ax = quiet(window.ubTab.plotReflections)
    grid = [line for line in ax.lines if line.get_linestyle() == '--' and len(line.get_xdata()) == 2 and line.get_color() == '0.72']
    assert window.complaints == [] and len(grid) > 4
    assert [t.get_text() for t in ax.get_legend().get_texts()].count('lattice') == 1


def test_the_region_of_the_integrate_tab_is_set_in_a_settings_pop_up(window):
    tab = window.integrateTab
    assert all(tab.settingsDialog.isAncestorOf(w) for w in (tab.radial, tab.transverse, tab.vertical, tab.shell, tab.solidAngleBox))
    tab.settingsButton.click()
    assert tab.settingsDialog.isVisible()
    tab.settingsDialog.hide()


# --- DMC's series and the 1D cut by centre, on a ZEBRA window

def twoTemperatures(folder):
    """Two scans with the same A3 steps and other counts, at 10 K and at 1.5 K."""
    return [wide(folder, 24.0, 10.0, 'zebra2026n%06d.hdf' % k, **{'entry1__sample__temperature': np.full(51, t), D + 'data': small(40, k)})
            for k, t in ((1, 10.0), (2, 1.5))]


def byCentre(window, points=51):
    """The 1D tab on 'centre, step, points', centred on a predicted reflection; the centre and the step."""
    assert quiet(window.ubTab.predictReflections)
    centre = np.array([p['hkl'] for p in window.ubTab.peaks if p.get('state') == 'predicted'][0], float)
    step = 0.004 * centre
    one = window.cut1DTab
    one.byCentre.setChecked(True)
    one.centreEdit.setText('%g %g %g' % tuple(centre))
    one.stepEdit.setText('%g %g %g' % tuple(step))
    one.points.setValue(points)
    return centre, step


def test_a_ZEBRA_cut_by_centre_step_and_points_has_that_many_bins_centred_on_the_centre(window, tmp_path):
    load(window, wide(tmp_path, 24.0, 10.0))
    centre, step = byCentre(window)
    quiet(window.cut1DTab.cut)
    wanted = centre[:, None] + np.outer(step, np.arange(51) - 25)
    assert window.complaints == [] and np.allclose(window.cut1DTab.result[0], wanted, atol=1e-9)
    assert np.isclose(window.cut1DTab.settings['stepSize'], np.linalg.norm(window.ds[0].sample.calculateHKLToQxQyQz(*step)))


def test_a_curve_of_a_ZEBRA_series_is_the_cut_of_that_value_alone(window, tmp_path):
    load(window, *twoTemperatures(tmp_path))
    window.filesTab.seriesDialog().useButton.click()
    assert [g for _v, g in window.series['groups']] == [[1], [0]]
    one = window.cut1DTab
    byCentre(window)
    one.seriesBox.setChecked(True)
    quiet(one.cut)
    s = one.settings
    for (_v, files), (name, _value, (pos, I, err)) in zip(window.series['groups'], one.seriesResult):
        alone = quiet(DataSet.DataSet([window.ds[i] for i in files]).cut1D, np.array(s['P1']), np.array(s['P2']), rlu=True,
                      stepSize=s['stepSize'], width=s['width'], widthZ=s['widthZ'], optimize=False)
        assert np.array_equal(alone[1] * float(s.get('intensityPerMonitor', 1.0)), I, equal_nan=True) and np.isfinite(I).sum() > 5, name
    assert window.complaints == []


def test_the_ZEBRA_series_minus_the_reference_is_directSubtractDS_of_the_pair_and_the_loaded_files_keep_their_counts(window, tmp_path):
    files = twoTemperatures(tmp_path)
    before = [np.array(df.counts) for df in files]
    load(window, *files)
    window.filesTab.seriesDialog().useButton.click()
    window.filesTab.subtractDialog().subtractButton.click()      # the series minus the reference, the highest value
    (name, _value, difference), = window.series['sets']
    assert name == '1.50 K - 10.00 K' and window.complaints == []
    pair = DataSet.DataSet([copy.copy(files[1])])
    quiet(pair.directSubtractDS, DataSet.DataSet([files[0]]))
    np.testing.assert_array_equal(difference[0].counts, pair[0].counts)
    assert not files[0].hasBackground and not files[1].hasBackground
    for df, counts in zip(files, before):
        np.testing.assert_array_equal(df.counts, counts)


def test_integrate_on_ZEBRA_asks_about_a_UB_that_misses_the_peaks_as_on_DMC(window, tmp_path, monkeypatch):
    from DMCpyZEBRA.gui import dmc_gui
    load(window, wide(tmp_path, 24.0, 10.0))
    ub = np.asarray(window.ds[0].sample.UB, float)
    window.ubTab.peaks = [{'state': 'found', 'satellite': False, 'hkl': h, 'q': list(ub @ np.asarray(h, float) + [0.03, 0.0, 0.0])}
                          for h in ([1, 1, 0], [1, 1, 1], [0, 0, 2])]       # a UB that misses them by 0.03 1/AA
    asked = []
    monkeypatch.setattr(dmc_gui, 'choiceBox', lambda *args: asked.append(args) or False)       # Cancel
    tab = window.integrateTab
    tab.fromTyped.setChecked(True)
    tab.typedEdit.setPlainText('1 1 0')
    quiet(tab.integrate)
    assert len(asked) == 1 and 'misses the checked reflections by 0.030' in asked[0][2] and window.complaints == [] and not tab.results


def test_the_2D_series_of_ZEBRA_scans_is_on_lattice_axes_with_one_extent_when_rlu_is_on(window, tmp_path):
    load(window, *twoTemperatures(tmp_path))
    window.filesTab.seriesDialog().useButton.click()
    two = window.cut2DTab
    two.rluBox.setChecked(True)
    two.seriesBox.setChecked(True)
    quiet(two.cut)
    panels = [ax for ax in two.canvas.figure.axes if ax.get_visible() and ax.collections and ax.get_label() != '<colorbar>']
    assert window.complaints == [] and len(panels) == 2 and all(hasattr(ax, 'sample') for ax in panels)
    assert panels[0].get_xlim() == panels[1].get_xlim() and panels[0].get_ylim() == panels[1].get_ylim()


def typedRange(two, values=(-0.5, 1.5, -0.25, 0.75)):
    two.autoRange.setChecked(False)
    for box, value in zip((two.xmin, two.xmax, two.ymin, two.ymax), values):
        box.setValue(value)


def readOnAxes(ax):
    """What the bottom and the left axis read at the edges of the view: x at the bottom left and right, y at the bottom
    and the top; on lattice axes by the axes' own grid finder (which writes the tick labels), on plain axes the limits."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    if not hasattr(ax, 'sample'):
        return np.array([x0, x1, y0, y1])
    h, k = ax.get_grid_helper().grid_finder.inv_transform_xy([x0, x1, x0], [y0, y0, y1])
    return np.array([h[0], h[1], k[0], k[2]])


def maps(two):
    return [ax for ax in two.canvas.figure.axes if ax.get_visible() and ax.collections and ax.get_label() != '<colorbar>']


def test_the_range_of_a_ZEBRA_2D_cut_is_read_on_the_bottom_and_left_axes_and_set_without_cutting_again(window, tmp_path):
    load(window, wide(tmp_path, 24.0, 10.0))
    two = window.cut2DTab
    for rlu in (True, False):
        two.rluBox.setChecked(rlu)
        two.autoRange.setChecked(True)
        quiet(two.cut)
        result = two.result
        ax, = maps(two)
        auto = np.array([ax.get_xlim(), ax.get_ylim()])
        typedRange(two)
        ax, = maps(two)
        assert two.result is result and hasattr(ax, 'sample') == rlu, rlu
        assert np.allclose(readOnAxes(ax), (-0.5, 1.5, -0.25, 0.75)), (rlu, readOnAxes(ax))
        two.autoRange.setChecked(True)
        ax, = maps(two)
        assert np.allclose([ax.get_xlim(), ax.get_ylim()], auto), rlu
    assert window.complaints == []


def test_one_range_is_read_on_the_bottom_and_left_axes_of_every_panel_of_a_ZEBRA_2D_series_in_rlu(window, tmp_path):
    load(window, *twoTemperatures(tmp_path))
    window.filesTab.seriesDialog().useButton.click()
    two = window.cut2DTab
    two.rluBox.setChecked(True)
    two.seriesBox.setChecked(True)
    typedRange(two)
    quiet(two.cut)
    panels = maps(two)
    assert window.complaints == [] and len(panels) == 2 and all(hasattr(ax, 'sample') for ax in panels)
    for ax in panels:
        assert np.allclose(readOnAxes(ax), (-0.5, 1.5, -0.25, 0.75)), readOnAxes(ax)


def test_x_min_equal_to_x_max_leaves_x_of_a_ZEBRA_2D_cut_automatic_and_says_so(window, tmp_path):
    load(window, wide(tmp_path, 24.0, 10.0))
    two = window.cut2DTab
    said = []
    two.statusMessage.connect(said.append)
    two.rluBox.setChecked(True)
    quiet(two.cut)
    auto = maps(two)[0].get_xlim()
    typedRange(two, (-1.0, -1.0, -1.0, 1.0))         # x max typed down to x min
    ax, = maps(two)
    assert np.allclose(ax.get_xlim(), auto) and np.allclose(readOnAxes(ax)[2:], (-1, 1)), (ax.get_xlim(), readOnAxes(ax))
    assert said and 'x min' in said[-1] and 'y min' not in said[-1], said[-1:]
    assert window.complaints == []


def test_with_a_tall_narrow_range_the_colour_bar_of_a_ZEBRA_2D_cut_is_next_to_the_frame_at_its_height_centred_above_the_status_line(window, tmp_path):
    from matplotlib.transforms import Bbox
    load(window, wide(tmp_path, 24.0, 10.0))
    two = window.cut2DTab
    two.rluBox.setChecked(True)
    quiet(two.cut)
    values = (-0.6, -0.4, -0.9, 0.5)                  # 0.2 wide, 1.4 high
    typedRange(two, values)
    fig = two.canvas.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax, = maps(two)
    bar, = [a for a in fig.axes if a.get_label() == '<colorbar>']
    frame, cb = ax.get_window_extent(), bar.get_window_extent()
    W, H = fig.bbox.width, fig.bbox.height
    assert 0 <= cb.x0 - frame.x1 < 0.05 * W, (frame, cb)
    assert abs(cb.y0 - frame.y0) < 2 and abs(cb.y1 - frame.y1) < 2, (frame, cb)
    drawn = Bbox.union([ax.get_tightbbox(renderer), bar.get_tightbbox(renderer)])
    status, = [text.get_window_extent(renderer) for text in fig.texts if text.get_gid() == 'status']
    assert drawn.y0 >= status.y1, (drawn, status)       # the x label above the UNVERIFIED line, not through it
    assert abs(drawn.x0 - (W - drawn.x1)) < 0.02 * W and abs((drawn.y0 - status.y1) - (H - drawn.y1)) < 0.02 * H, (drawn, status, W, H)
    assert np.allclose(readOnAxes(ax), values), readOnAxes(ax)
    assert window.complaints == []


# --- DMC's "same A3 range for all" on ZEBRA scans

def peakScan(folder, n, name):
    """An omega scan from 10 degrees in steps of 0.5 with one peak at omega 20 on the middle of the panel."""
    omega = 10.0 + 0.5 * np.arange(n)
    column, row = np.arange(256)[None, :, None], np.arange(128)[None, None, :]
    peak = np.exp(-0.5 * ((omega - 20.0) / 1.0) ** 2)[:, None, None] * np.exp(-0.5 * (((column - 128) / 4.0) ** 2 + ((row - 64) / 3.0) ** 2))
    return made(folder, name, n=n, omega=omega, **{D + 'data': (2 + np.round(400 * peak)).astype(np.uint32),
                                                   D + 'polar_angle': np.float64([24.0]), D + 'tilt_angle': np.float64([0.0])})


def test_with_the_same_A3_range_two_ZEBRA_scans_of_one_peak_with_51_and_81_steps_give_the_same_panel(window, tmp_path):
    short, long_ = peakScan(tmp_path, 51, 'zebra2026n000001.hdf'), peakScan(tmp_path, 81, 'zebra2026n000002.hdf')
    load(window, short, long_)
    dialog = window.filesTab.seriesDialog()
    dialog.alongN.setChecked(True)
    dialog.useButton.click()
    two = window.cut2DTab
    two.rluBox.setChecked(True)
    two.seriesBox.setChecked(True)
    panels = {}
    for same in (True, False):
        two.sameA3.setChecked(same)
        quiet(two.cut)
        panels[same] = [np.ma.filled(np.ma.asarray(ax.collections[0].get_array(), dtype=float), np.nan) for ax in maps(two)]
        window_ = two.settings['commonA3']
        assert window_ == ([float(np.min(short.A3)), float(np.max(short.A3))] if same else None), (same, window_)
    assert window.complaints == [] and len(panels[True]) == 2 and np.nanmax(panels[True][0]) > 10 * np.nanmedian(panels[True][0])
    np.testing.assert_array_equal(panels[True][0], panels[True][1])
    assert np.nanmax(panels[True][0]) == np.nanmax(panels[True][1])
    assert not np.array_equal(panels[False][0], panels[False][1], equal_nan=True)     # whole, the longer scan covers more
    assert len(short) == 51 and len(long_) == 81                                        # the loaded files keep their steps


def test_a3Steps_cuts_a_bisecting_ZEBRA_scan_with_its_chi_and_phi(tmp_path):
    from DMCpyZEBRA.gui import dmc_gui
    df = made(tmp_path, **dict(BI, **{D + 'tilt_angle': np.float64([13.0])}))
    steps = np.arange(2, 9)
    new = dmc_gui.a3Steps(df, steps)
    assert len(new) == 7 and len(df) == 12 and np.array_equal(new.counts, df.counts[steps]) and np.array_equal(new.mask, df.mask[steps])
    assert np.array_equal(new.monitor, np.asarray(df.monitor)[steps]) and np.array_equal(new.A3, np.asarray(df.A3)[steps])
    assert all(np.allclose(new.q[i], df.q[s]) for i, s in enumerate(steps))


def test_the_planner_from_the_files_refuses_a_search_too_large_whatever_the_wavelength(window, tmp_path, monkeypatch):
    """Found on DMC, here on ZEBRA: with the orientation from the loaded files and a mistyped
    wavelength the planner searched any number of indices with the window held; the mode with a typed cell stops at
    MAX_INDICES and asks whether the wavelength is mistyped. A typed wavelength does now in both modes; with the file's
    wavelength too (the guard in both modes, whatever the wavelength).
    The search itself is replaced by one that only counts."""
    gui = window.gui
    load(window, wide(tmp_path))
    window.sampleTab.fileUBButton.click()
    tab, df, searched = window.plannerTab, window.ds[0], []

    def counted(*args, **kwargs):
        searched.append(kwargs.get('hklMax'))
        return []
    monkeypatch.setattr(dmccore, 'reachableReflections', counted)
    tab.orientCombo.setCurrentIndex(0)
    tab.wavelengthEdit.setText('0.01')
    hklMax = dmccore.hklBounds(df.sample, dmccore.qRange(df.twoTheta, 2 * np.pi / 0.01)[1])
    assert np.prod([2 * b + 1 for b in hklMax]) > gui.MAX_INDICES, hklMax
    tab.compute()
    assert searched == [], searched
    assert len(window.complaints) == 1 and 'mistyped' in window.complaints[0], window.complaints
    tab.wavelengthEdit.setText('')                      # the file's wavelength: limited as well
    monkeypatch.setattr(dmccore, 'hklBounds', lambda sample, qMax: (100, 100, 100))
    assert 201 ** 3 > gui.MAX_INDICES
    tab.compute()
    assert searched == [], searched
    assert len(window.complaints) == 2 and 'mistyped' in window.complaints[1], window.complaints
    monkeypatch.setattr(dmccore, 'hklBounds', lambda sample, qMax: (40, 40, 40))     # 81^3 < MAX_INDICES: searched
    assert 81 ** 3 <= gui.MAX_INDICES
    tab.compute()
    assert searched == [(40, 40, 40)] and len(window.complaints) == 2, (searched, window.complaints)


# --------------------------------------------------------------------------- #
#  Dragging the A3 range on the plot of the Planner tab. The truth is the A3 each reflection of the planner's own list is reached at.
# --------------------------------------------------------------------------- #

def mouse(tab, kind, x, y, button=1):
    from matplotlib.backend_bases import MouseEvent
    canvas = tab.canvas.canvas
    canvas.draw()           # as on the screen: the map's equal aspect is applied when it is drawn (draw_idle waits)
    ax = tab.canvas.figure.axes[0]
    px, py = ax.transData.transform((x, y))
    canvas.callbacks.process(kind, MouseEvent(kind, canvas, px, py, button=button))


def drag(tab, start, stop, steps=6):
    mouse(tab, 'button_press_event', *start)
    for t in np.linspace(0.0, 1.0, steps)[1:]:
        mouse(tab, 'motion_notify_event', start[0] + t * (stop[0] - start[0]), start[1] + t * (stop[1] - start[1]))
    mouse(tab, 'button_release_event', *stop)


def apart(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def planned(window, tmp_path, view):
    load(window, wide(tmp_path))
    window.sampleTab.fileUBButton.click()
    tab = window.plannerTab
    tab.viewCombo.setCurrentIndex(view)
    tab.compute()
    assert window.complaints == [] and len(tab.reflections) > 4
    return tab


def test_an_end_of_the_A3_range_and_the_whole_range_are_dragged_in_the_A3_view(window, tmp_path):
    tab = planned(window, tmp_path, 1)
    regions = len(window.regions)
    tab.a3Start.setValue(tab.branch + 100.0)
    tab.a3Stop.setValue(tab.branch + 160.0)
    y = float(np.mean([r['q'] for r in tab.reflections]))
    drag(tab, (tab.branch + 100.5, y), (tab.branch + 80.5, y))           # the start, 20 degrees down
    assert abs(tab.a3Start.value() - (tab.branch + 80.0)) < 0.06 and abs(tab.a3Stop.value() - (tab.branch + 160.0)) < 1e-9
    drag(tab, (tab.branch + 159.5, y), (tab.branch + 189.5, y))          # the stop, 30 up
    assert abs(tab.a3Start.value() - (tab.branch + 80.0)) < 0.06 and abs(tab.a3Stop.value() - (tab.branch + 190.0)) < 0.06
    drag(tab, (tab.branch + 130.0, y), (tab.branch + 115.0, y))          # inside: the whole range, its width kept
    assert abs(tab.a3Start.value() - (tab.branch + 65.0)) < 0.11 and abs(tab.a3Stop.value() - (tab.branch + 175.0)) < 0.11
    drag(tab, (tab.branch + 250.0, y), (tab.branch + 300.0, y))          # outside the range: nothing
    assert abs(tab.a3Start.value() - (tab.branch + 65.0)) < 0.11 and abs(tab.a3Stop.value() - (tab.branch + 175.0)) < 0.11
    assert len(window.regions) == regions and not tab.dragButton.isChecked() and window.complaints == []
    measured = [r for r in tab.reflections if tab.a3Start.value() <= r['A3'] <= tab.a3Stop.value()]
    assert ('%d)' % len(measured)) in ' '.join(t.get_text() for t in tab.canvas.figure.axes[0].get_legend().get_texts())


def test_an_end_of_the_A3_range_dragged_on_the_map_goes_to_the_A3_of_the_reflection_it_is_dropped_on(window, tmp_path):
    tab = planned(window, tmp_path, 0)
    regions = len(window.regions)
    inPlane = [r for r in tab.reflections if abs(r.get('Qz', 0.0)) <= tab.planeTol.value()]
    one, two = sorted(inPlane, key=lambda r: r['A3'])[:2]
    assert 1.0 < apart(one['A3'], two['A3']) < 170.0
    tab.a3Start.setValue(one['A3'] - 90.0)
    tab.a3Stop.setValue(one['A3'])
    start = tab.a3Start.value()
    drag(tab, (one['Qx'], one['Qy']), (two['Qx'], two['Qy']))
    assert apart(tab.a3Stop.value(), two['A3']) < 0.06 and tab.a3Start.value() == start
    assert len(window.regions) == regions and window.complaints == []


def test_a_drag_with_pan_or_zoom_on_moves_no_range_and_the_armed_drag_still_sends_a_region(window, tmp_path):
    tab = planned(window, tmp_path, 1)
    tab.a3Start.setValue(tab.branch + 100.0)
    tab.a3Stop.setValue(tab.branch + 160.0)
    y = float(np.mean([r['q'] for r in tab.reflections]))
    tab.canvas.toolbar.pan()
    drag(tab, (tab.branch + 130.0, y), (tab.branch + 100.0, y))
    tab.canvas.toolbar.pan()
    assert (tab.a3Start.value(), tab.a3Stop.value()) == (tab.branch + 100.0, tab.branch + 160.0)
    tab.viewCombo.setCurrentIndex(0)
    inPlane = [r for r in tab.reflections if abs(r.get('Qz', 0.0)) <= tab.planeTol.value()]
    one, two = sorted(inPlane, key=lambda r: r['A3'])[:2]
    regions = len(window.regions)
    tab.dragButton.setChecked(True)
    drag(tab, (one['Qx'], one['Qy']), (two['Qx'], two['Qy']))
    assert len(window.regions) == regions + 1 and not tab.dragButton.isChecked()


def test_the_planners_left_panel_is_wider_and_its_report_starts_lower_by_default(window):
    tab = window.plannerTab
    window.resize(1600, 1000)
    window.show()
    try:
        window.gui.QtWidgets.QApplication.processEvents()
        side, plot = tab.planSplit.sizes()
        controls, report = tab.sideSplit.sizes()
        assert side / float(side + plot) > 0.42 and controls / float(controls + report) > 0.72, (side, plot, controls, report)
    finally:
        window.hide()
