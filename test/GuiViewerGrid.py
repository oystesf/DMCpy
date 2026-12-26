# SPDX-License-Identifier: GPL-3.0-or-later
"""Two figures of the GUI: the panel of the interactive viewer summed over 2theta has the scan along x and nu up (turned 90
degrees from the scan up and nu along x), and the grid of the reciprocal lattice on a 2D cut is at whole h, k, l, step 1, or
step 2 where the lines of step 1 would be closer than a few pixels on the screen. Made-up numbers only; the 2D cut test needs
PyQt5 or PySide2."""
import os
import tempfile
import types

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent

from DMCpyZEBRA import RLUAxes, Sample
from DMCpyZEBRA.InteractiveViewer import InteractiveViewer

STEPS, Z, TTH = 7, 5, 6


@pytest.fixture
def viewer():
    data = np.arange(STEPS * Z * TTH, dtype=float).reshape(STEPS, Z, TTH)
    data[2] *= 3.0
    twoTheta = np.repeat(np.linspace(10.0, 20.0, TTH)[np.newaxis], Z, axis=0)
    pixel = np.zeros((3, Z, TTH))
    pixel[2] = np.linspace(-4.0, 4.0, Z)[:, np.newaxis]
    v = InteractiveViewer(data, twoTheta, pixel, 30.0 + 0.5 * np.arange(STEPS), scanParameter='A3', scanValueUnit='deg',
                          ylabel='nu [deg]', colorbar=True, outputFunction=lambda text: None)
    v.fig.canvas.draw()
    yield v
    plt.close(v.fig)


def click(v, ax, x, y):
    px, py = ax.transData.transform((x, y))
    event = MouseEvent('button_press_event', v.fig.canvas, px, py, button=1)
    v.fig.canvas.callbacks.process('button_press_event', event)


def test_the_panel_summed_over_2theta_has_the_scan_along_x_and_nu_up(viewer):
    ax = viewer.ax_thetaIntegrated
    assert ax.get_xlabel() == 'Scan Step' and ax.get_ylabel() == 'nu [deg]'
    np.testing.assert_allclose(ax.get_xlim(), (-0.5, STEPS - 0.5))
    np.testing.assert_allclose(sorted(ax.get_ylim()), (-5.0, 5.0))
    shown = np.asarray(ax._pcolormesh.get_array()).reshape(Z, STEPS)
    np.testing.assert_allclose(shown, viewer.IThetaIntegrated.T)          # nu up, one column per step
    assert viewer.secax_theta.get_xlabel() == 'A3 [deg]' and viewer.secax_theta.get_ylabel() == ''
    assert abs(viewer.secax_theta._functions[0](3.0) - 31.5) < 1e-9       # A3 along the top, at its step
    assert not ax.get_shared_y_axes().joined(ax, viewer.ax_alphaIntegrated)


def test_the_panel_summed_over_z_is_as_before(viewer):
    ax = viewer.ax_alphaIntegrated
    assert ax.get_xlabel() == '2Theta [deg]' and ax.get_ylabel() == 'Scan Step'
    np.testing.assert_allclose(ax.get_ylim(), (-0.5, STEPS - 0.5))
    np.testing.assert_allclose(np.asarray(ax._pcolormesh.get_array()).reshape(STEPS, TTH), viewer.IAlphaIntegrated)
    assert viewer.secax_alpha.get_ylabel() == 'A3 [deg]'


def test_a_click_on_the_turned_panel_shows_the_step_under_it(viewer):
    click(viewer, viewer.ax_thetaIntegrated, 4.2, -3.0)
    assert viewer.index == 4
    click(viewer, viewer.ax_alphaIntegrated, 15.0, 2.1)
    assert viewer.index == 2


def test_the_readout_of_the_turned_panel_gives_nu_and_a3(viewer):
    text = viewer.ax_thetaIntegrated.format_coord(3.0, 1.25)
    assert 'nu = 1.250' in text and 'A3=31.500' in text and 'scanStep=3' in text


def test_the_colour_limits_of_the_turned_panel_are_set(viewer):
    viewer.set_clim_thetaIntegrated(1.0, 2.0)
    assert viewer.ax_thetaIntegrated._pcolormesh.get_clim() == (1.0, 2.0)


# --- the grid of the reciprocal lattice on a 2D cut

CUBIC = dict(a=5.0, b=5.0, c=5.0, alpha=90, beta=90, gamma=90)
HEXAGONAL = dict(a=7.218, b=7.218, c=18.183, alpha=90, beta=90, gamma=120)


@pytest.fixture(scope='module')
def gui():
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    return dmc_gui, app


class FakeSet(list):
    """What the 2D cut tab takes from the loaded data: the sample of the first file, and the lattice axes."""
    def createRLUAxes(self, **kwargs):
        return RLUAxes.createRLUAxes(self, **kwargs)


def madeUpCut(cell, spanH, spanK):
    """A cut of the plane (h k 0), centred on 0, `spanH` by `spanK` r.l.u. across, in 1/AA as cutQPlane gives it."""
    sample = Sample.Sample(projectionVector1=np.array([1.0, 0, 0]), projectionVector2=np.array([0, 1.0, 0]), **cell)
    a, b = [np.dot(sample.B, v)[:2] for v in ([1, 0, 0], [0, 1, 0])]
    corners = np.array([u * a + w * b for u in (-spanH / 2, spanH / 2) for w in (-spanK / 2, spanK / 2)])
    (x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
    Qx, Qy = np.meshgrid(np.linspace(x0, x1, 41), np.linspace(y0, y1, 31), indexing='ij')
    ones = np.ones((40, 30))
    return sample, ((ones, ones, ones, ones), (Qx, Qy), np.eye(3), 0.0)


def cutTab(gui, cell, cuts):
    dmc_gui, _app = gui
    sample, _ = madeUpCut(cell, 1, 1)
    tab = dmc_gui.Cut2DTab(types.SimpleNamespace(ds=FakeSet([types.SimpleNamespace(sample=sample)])))
    tab.statusMessage.connect(lambda text: tab.messages.append(text))
    tab.messages = []
    tab.settings = {'points': [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}
    tab.resultRlu = True
    if len(cuts) == 1:
        tab.result, tab.seriesResult = cuts[0], None
    else:
        tab.result = None
        tab.seriesResult = [('T = %d K' % k, float(k), out) for k, out in enumerate(cuts)]
        tab.seriesFiles = [['made up'] for _ in cuts]
    tab._plot()
    redraw(tab)
    return tab


def redraw(tab):
    """Twice: the lattice axes of DMCpy choose their step after a draw, for the next one."""
    tab.canvas.figure.canvas.draw()
    tab.canvas.figure.canvas.draw()


def drawn(ax):
    """The h and the k of the grid lines drawn on lattice axes, from the lines themselves."""
    helper = ax._grid_helper
    values = []
    for which in ('lon', 'lat'):
        found = set()
        for line in helper._grid_info[which]['lines']:
            for xs, ys in line:
                hk = np.array(ax.sample.inv_tr(np.asarray(xs), np.asarray(ys)))
                v = hk[0 if which == 'lon' else 1]
                assert np.ptp(v) < 1e-6, 'a grid line that is not of one h or k'
                found.add(round(float(np.mean(v)), 6))
        values.append(np.array(sorted(found)))
    return values


def steps(values):
    return sorted(set(np.round(np.diff(values), 6)))


@pytest.mark.parametrize('cell', [CUBIC, HEXAGONAL], ids=['cubic', 'hexagonal'])
@pytest.mark.parametrize('spanH, spanK', [(1.4, 8.0), (2.0, 2.0), (8.0, 8.0), (20.0, 12.0)])
def test_the_lattice_grid_of_a_2d_cut_is_at_whole_hkl_one_apart(gui, cell, spanH, spanK):
    tab = cutTab(gui, cell, [madeUpCut(cell, spanH, spanK)[1]])
    ax = tab.canvas.figure.axes[0]
    for values in drawn(ax):
        assert len(values) >= 2 and steps(values) == [1.0], values
        np.testing.assert_allclose(values, np.round(values), atol=1e-6)


def test_a_very_wide_2d_cut_has_the_lattice_grid_two_apart(gui):
    tab = cutTab(gui, CUBIC, [madeUpCut(CUBIC, 400.0, 400.0)[1]])
    for values in drawn(tab.canvas.figure.axes[0]):
        assert steps(values) == [2.0], values
        np.testing.assert_allclose(values % 2, 0.0, atol=1e-6)


def test_a_zoom_into_a_2d_cut_keeps_the_lattice_grid_whole(gui):
    tab = cutTab(gui, HEXAGONAL, [madeUpCut(HEXAGONAL, 20.0, 20.0)[1]])
    ax = tab.canvas.figure.axes[0]
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 + 0.45 * (x1 - x0), x0 + 0.55 * (x1 - x0))
    ax.set_ylim(y0 + 0.45 * (y1 - y0), y0 + 0.55 * (y1 - y0))
    redraw(tab)
    for values in drawn(ax):
        assert len(values) >= 2 and steps(values) == [1.0], values


def test_every_panel_of_a_series_of_2d_cuts_has_the_lattice_grid_at_whole_hkl(gui):
    cut = madeUpCut(CUBIC, 3.0, 3.0)[1]
    tab = cutTab(gui, CUBIC, [cut, cut, cut, cut])
    panels = [ax for ax in tab.canvas.figure.axes if hasattr(ax, 'sample')]
    assert len(panels) == 4
    for ax in panels:
        for values in drawn(ax):
            assert len(values) >= 2 and steps(values) == [1.0], values
