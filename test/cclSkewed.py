# SPDX-License-Identifier: GPL-3.0-or-later
"""The skewed peak of the point detector (cclFit, peak kind 'skewed peak'): two Gaussians of one area, centre and width
each, tied as one peak, fitted only where the Gaussian finds a strong peak; below that, the Gaussian. Tested against
hand sums, a forward model of another skewed shape (a Gaussian with an exponential tail, scipy's exponnorm) and Poisson
counts."""
import numpy as np
import pytest
from scipy.stats import exponnorm

from cclTab import window  # noqa: F401  (the fixture)
from cclWidth import W, made, quiet
from DMCpyZEBRA import cclFit, cclRead

R2P = np.sqrt(2 * np.pi)
KIND = 'skewed peak'


def tailed(x, area, mu, sigma, tau):
    """Counts per point of a Gaussian (mu, sigma) with an exponential tail tau (to high x when positive, low when
    negative), of this area: scipy's exponnorm."""
    if tau >= 0:
        return area * exponnorm.pdf(x, K=tau / sigma, loc=mu, scale=sigma)
    return area * exponnorm.pdf(-x, K=-tau / sigma, loc=-mu, scale=sigma)


def scanOf(counts, step):
    return made(counts, -step * (len(counts) - 1) / 2.0, step, monitor=float(cclRead.MONITOR))


def test_the_skewed_peak_by_hand():
    v = {'amplitude': 600.0, 'centre': 0.1, 'sigma': 0.12, 'share': 0.3, 'shift': 0.2, 'sigmaB': 0.25}
    x = np.linspace(-3, 3, 600001)
    first = 0.1 - 0.3 * 0.2                  # the centres of the two parts, about the centroid
    second = 0.1 + 0.7 * 0.2
    hand = 600.0 * (0.7 * np.exp(-0.5 * ((x - first) / 0.12) ** 2) / (0.12 * R2P) +
                    0.3 * np.exp(-0.5 * ((x - second) / 0.25) ** 2) / (0.25 * R2P))
    shape = cclFit.peakShape(KIND, x, v)
    assert np.max(np.abs(shape - hand)) < 1e-9 * hand.max()
    dx = x[1] - x[0]
    assert abs(np.sum(shape) * dx - 600.0) < 1e-6
    assert abs(np.sum(shape * x) * dx / 600.0 - 0.1) < 1e-9          # its centre is the centroid
    assert cclFit.parameterNames((KIND,)) == ['slope', 'intercept', 'amplitude', 'centre', 'sigma', 'share', 'shift',
                                              'sigmaB']


def test_the_parameters_of_a_skewed_peak_for_the_export():
    fit = cclFit.ScanFit()
    fit.peaks, fit.settings = (KIND,), cclFit.defaults((KIND,))
    fit.values = {'slope': 0.0, 'intercept': 5.0, 'amplitude': 300.0, 'centre': 0.0, 'sigma': 0.1, 'share': 0.5,
                  'shift': 0.0, 'sigmaB': 0.1}
    fit.errors = {n: 0.0 for n in fit.values}
    fit.varied, fit.covariance, fit.monitor = [], np.zeros((0, 0)), float(cclRead.MONITOR)
    rows = {n: v for n, v, e in fit.exportParameters()}
    assert set(rows) >= {'f1_amplitude', 'f1_center', 'f1_sigma', 'f1_share', 'f1_shift', 'f1_sigmaB', 'f1_fwhm',
                         'f1_height'}
    assert abs(rows['f1_fwhm'] - 2.3548200 * 0.1) < 1e-4                  # both parts alike: one Gaussian
    assert abs(rows['f1_height'] - 300.0 / (0.1 * R2P)) < 1e-6 * rows['f1_height']


def test_a_strong_skewed_peak_the_gaussian_rejects_is_measured_by_the_skewed_peak():
    rng = np.random.default_rng(7)
    step, sigma, tau, area, level = 0.04, 0.12, 0.09, 600.0, 15.0
    x = step * (np.arange(41) - 20)
    for _ in range(3):
        counts = rng.poisson(level + tailed(x, area, -0.05, sigma, tau)).astype(float)
        scan = scanOf(counts, step)
        gaussian = quiet(cclFit.fitScan, scan, width=W)
        assert gaussian.success and gaussian.badFit           # the made-up scan is one the Gaussian cannot fit
        fit = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
        assert fit.success and fit.peaks == (KIND,) and fit.skewed['used'] and not fit.warnings
        assert not fit.badFit
        A, eA = cclFit.intensity(scan, fit, 'Function', False)
        assert abs(A - area) < 3 * eA
        mean = -0.05 + tau                                     # the centroid of the tailed peak
        assert abs(fit.values['centre'] - mean) < 3 * fit.errors['centre'] + 1e-3


@pytest.mark.parametrize('tau', [0.09, -0.09])
def test_the_skewed_peak_is_unbiased_on_many_scans_of_either_tail(tau):
    rng = np.random.default_rng(11 if tau > 0 else 12)
    step, sigma, area, level = 0.04, 0.12, 600.0, 15.0
    x = step * (np.arange(41) - 20)
    pulls, bad = [], 0
    for _ in range(40):
        counts = rng.poisson(level + tailed(x, area, 0.0, sigma, tau)).astype(float)
        scan = scanOf(counts, step)
        fit = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
        assert fit.success
        A, eA = cclFit.intensity(scan, fit, 'Function', False)
        pulls.append((A - area) / eA)
        bad += fit.badFit
    pulls = np.array(pulls)
    assert abs(np.mean(pulls)) < 3 / np.sqrt(len(pulls)) + 0.25 and 0.6 < np.std(pulls) < 1.5
    assert bad <= 2                                            # at p < 0.001, 0.04 of 40 expected


def test_a_weak_peak_asked_for_a_skewed_peak_is_the_gaussian_fit():
    rng = np.random.default_rng(3)
    step = 0.04
    x = step * (np.arange(41) - 20)
    counts = rng.poisson(15.0 + 6.0 * np.exp(-0.5 * (x / 0.15) ** 2)).astype(float)
    scan = scanOf(counts, step)
    gaussian = quiet(cclFit.fitScan, scan, width=W)
    fit = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
    assert fit.peaks == ('Gaussian',) and not fit.skewed['used']
    assert fit.skewed['peakTest'] <= cclFit.STRONG_PEAK
    assert fit.values == gaussian.values and fit.widthModel == gaussian.widthModel


def test_a_scan_of_noise_asked_for_a_skewed_peak_is_the_gaussian_fit():
    rng = np.random.default_rng(4)
    scan = scanOf(rng.poisson(20.0, 41).astype(float), 0.04)
    gaussian = quiet(cclFit.fitScan, scan, width=W)
    fit = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
    assert fit.peaks == ('Gaussian',) and not fit.skewed['used'] and fit.values == gaussian.values


def test_a_strong_gaussian_peak_is_measured_alike_by_both():
    rng = np.random.default_rng(5)
    step, area = 0.04, 600.0
    x = step * (np.arange(41) - 20)
    for _ in range(5):
        counts = rng.poisson(15.0 + area * np.exp(-0.5 * (x / 0.12) ** 2) / (0.12 * R2P)).astype(float)
        scan = scanOf(counts, step)
        gaussian = quiet(cclFit.fitScan, scan, width=W)
        fit = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
        A, eA = cclFit.intensity(scan, fit, 'Function', False)
        G, eG = cclFit.intensity(scan, gaussian, 'Function', False)
        assert abs(A - area) < 3 * eA and abs(A - G) < eG


def test_a_strong_gaussian_peak_is_seldom_taken_for_a_skewed_one():
    # the pair has three parameters more than the Gaussian; on a true Gaussian its deviance gain is noise, and a pair
    # kept on noise moves the Function by more than its own error
    rng = np.random.default_rng(13)
    step, sigma, area, level = 0.04, 0.12, 600.0, 15.0
    x = step * (np.arange(41) - 20)
    kept = 0
    for _ in range(150):
        counts = rng.poisson(level + area * np.exp(-0.5 * (x / sigma) ** 2) / (sigma * R2P)).astype(float)
        fit = quiet(cclFit.fitScan, scanOf(counts, step), peaks=(KIND,), width=W)
        kept += bool(fit.skewed['used'])
    assert kept <= 4                                          # at a gain of chi2 with 3 degrees at p 0.001: 0.15


def test_the_report_says_which_peak_was_fitted():
    rng = np.random.default_rng(7)
    step = 0.04
    x = step * (np.arange(41) - 20)
    strong = scanOf(rng.poisson(15.0 + tailed(x, 600.0, -0.05, 0.12, 0.09)).astype(float), step)
    weak = scanOf(rng.poisson(15.0 + 6.0 * np.exp(-0.5 * (x / 0.15) ** 2)).astype(float), step)
    assert 'skewed peak' in quiet(cclFit.fitScan, strong, peaks=(KIND,), width=W).report()
    said = quiet(cclFit.fitScan, weak, peaks=(KIND,), width=W).report()
    assert 'skewed peak asked' in said and 'Gaussian' in said


def keptErrorRatios(step, sigma, tau, area, level, jitter=0.0, slope=0.0, pedestal=0.0, pedestalWidth=1.0, seed=9,
                    scans=30):
    """The Function error of each kept skewed peak over that of its Gaussian, on Poisson scans of 21 points of a tailed
    peak (its points moved by a random jitter in the angle, the background sloped when asked, on a broad Gaussian
    pedestal of this area and width when asked)."""
    rng = np.random.default_rng(seed)
    x = step * (np.arange(21) - 10)
    ratios = []
    for _ in range(scans):
        moved = x + rng.normal(0.0, jitter, len(x))
        foot = pedestal * np.exp(-0.5 * (x / pedestalWidth) ** 2) / (pedestalWidth * R2P)
        scan = scanOf(rng.poisson(level - slope * x + foot + tailed(moved, area, 0.0, sigma, tau)).astype(float), step)
        fit = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
        if fit.skewed['used']:
            ratios.append(cclFit.intensity(scan, fit, 'Function', False)[1] /
                          cclFit.intensity(scan, fit.skewed['gaussian'], 'Function', False)[1])
    return np.array(ratios)


@pytest.mark.parametrize('case, least', [(dict(step=0.1, sigma=0.1, tau=0.03, area=3000.0, level=50.0), 5),
                                         (dict(step=0.08, sigma=0.1, tau=0.05, area=20000.0, level=300.0, jitter=0.01), 10),
                                         (dict(step=0.1, sigma=0.15, tau=0.08, area=20000.0, level=300.0, slope=300.0), 10),
                                         (dict(step=0.1, sigma=0.2, tau=0.08, area=5000.0, level=300.0, pedestal=800.0,
                                               pedestalWidth=0.6), 3)])
def test_a_skewed_peak_kept_is_measured_about_as_well_as_its_gaussian(case, least):
    # a part narrower than the steps (a spike on one point) or as wide as the scan (a second background) leaves the
    # Function of the pair undetermined: its error thousands of times the Gaussian's; a part held at either limit is
    # one the counts did not fix, and the Gaussian is kept (on a pedestal as wide as the scan, most of the time)
    ratios = keptErrorRatios(**case)
    assert len(ratios) >= least
    assert ratios.max() < 3.0


def test_a_skewed_peak_still_lends_its_gaussian_width_to_the_refit_of_the_width_model():
    rng = np.random.default_rng(7)
    step = 0.04
    x = step * (np.arange(41) - 20)
    scan = scanOf(rng.poisson(15.0 + tailed(x, 600.0, -0.05, 0.12, 0.09)).astype(float), step)
    fit = quiet(cclFit.fitScan, scan, peaks=(KIND,))
    gaussian = quiet(cclFit.fitScan, scan)
    assert fit.skewed['used']
    assert cclFit.strongWidths([scan], [fit])[2].tolist() == cclFit.strongWidths([scan], [gaussian])[2].tolist() == [
        gaussian.values['sigma']]


def test_the_note_says_where_a_skewed_peak_asked_became_a_gaussian(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    rng = np.random.default_rng(7)
    step = 0.04
    x = step * (np.arange(41) - 20)
    strong = scanOf(rng.poisson(15.0 + tailed(x, 600.0, -0.05, 0.12, 0.09)).astype(float), step)
    weak = scanOf(rng.poisson(15.0 + 6.0 * np.exp(-0.5 * (x / 0.15) ** 2)).astype(float), step)
    said = pointModel.fitDescription(quiet(cclFit.fitScan, weak, peaks=(KIND,), width=W))
    assert 'skewed peak asked, fitted as a Gaussian' in said
    said = pointModel.fitDescription(quiet(cclFit.fitScan, strong, peaks=(KIND,), width=W))
    assert '+ skewed peak' in said and 'asked' not in said


def test_the_model_editor_offers_the_skewed_peak(window):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    editor = pointModel.ModelEditor(['Gaussian'], cclFit.defaults())
    editor.peakList.setCurrentRow(0)
    editor.removePeak()                                       # one peak is always left: still the Gaussian
    editor.addButtons[KIND].click()
    editor.peakList.setCurrentRow(0)
    editor.removePeak()
    names = [editor.table.item(r, 0).text() for r in range(editor.table.rowCount())]
    assert editor.peaks == [KIND] and names == cclFit.parameterNames((KIND,))


# --- the background under a skewed peak: flat by default, sloped as a choice in Settings

SLOPED = {'slope': dict(value=None, vary=True, min=None, max=None), 'intercept': dict(value=None, vary=True, min=None,
                                                                                    max=None)}


def test_the_background_of_a_skewed_peak_is_flat_by_default_and_sloped_when_chosen():
    rng = np.random.default_rng(21)
    step, slope = 0.04, 60.0                 # counts per degree, over a scan of 1.6 degrees
    x = step * (np.arange(41) - 20)
    scan = scanOf(rng.poisson(80.0 + slope * x + tailed(x, 3000.0, 0.0, 0.1, 0.08)).astype(float), step)
    flat = quiet(cclFit.fitScan, scan, peaks=(KIND,), width=W)
    assert flat.values['slope'] == 0.0 and 'slope' not in flat.varied
    assert flat.skewed['used'] or 'slope' not in flat.skewed.get('gaussian', flat).varied
    sloped = quiet(cclFit.fitScan, scan, settings=SLOPED, peaks=(KIND,), width=W)
    assert sloped.skewed['used'], sloped.skewed['why']
    assert 'slope' in sloped.varied and 'slope' in sloped.skewed['gaussian'].varied
    assert abs(sloped.values['slope'] - slope) < 3 * sloped.errors['slope']
    # the default asked in so many words is the default
    again = quiet(cclFit.fitScan, scan, settings=cclFit.defaults((KIND,)), peaks=(KIND,), width=W)
    assert again.values == flat.values and again.errors == flat.errors


def test_the_sloped_background_of_the_settings_pop_up_reaches_the_skewed_peak(window, tmp_path):
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    from cclTab import peakFile
    tab = window.pointTab
    tab.openFiles([peakFile(tmp_path)])
    tab.setOptions(peaks=[KIND], settings=cclFit.defaults((KIND,)))
    assert tab.summaryLabel.text().startswith('flat background + skewed peak')
    tab.fitTicked()
    assert 'slope' not in tab.fits[0].varied and tab.fits[0].values['slope'] == 0.0
    dialog = pointModel.SettingsDialog(tab, dict(tab.opts, peaks=tab.peaks, settings=tab.modelSettings))
    dialog.model.slopedRadio.click()
    dialog.accept()
    assert dialog.result() == 1
    tab.setOptions(**dialog.values())
    assert tab.summaryLabel.text().startswith('sloped background + skewed peak')
    tab.fitTicked()
    assert 'slope' in tab.fits[0].varied
