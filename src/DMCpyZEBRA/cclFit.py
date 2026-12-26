# SPDX-License-Identifier: GPL-3.0-or-later
"""A fit of a point-detector scan, and its integrated intensity.

The model is a linear background and one or more peaks, each of area A and centre c,

    y(x) = slope x + intercept + sum of the peaks
    Gaussian      A / (sigma sqrt(2 pi)) exp(-(x - c)^2 / (2 sigma^2))
    Voigt         A Re[w(z)] / (sigma sqrt(2 pi)), z = (x - c + i gamma) / (sigma sqrt 2); gamma equal to sigma unless
                  it is let vary
    pseudo-Voigt  (1 - fraction) A / (s sqrt(2 pi)) exp(-(x - c)^2 / (2 s^2)) + fraction A sigma / (pi ((x - c)^2 +
                  sigma^2)), s = sigma / sqrt(2 ln 2): both parts of full width 2 sigma; fraction 0.5, between 0 and 1
    skewed peak   A [(1 - share) G(x - c + share shift, sigma) + share G(x - c - (1 - share) shift, sigmaB)], G a
                  Gaussian of area 1: two Gaussians of one area, c their centroid; share between 0 and 1. Fitted
                  only where the Gaussian (with the width model when given) finds a peak that gains more than
                  STRONG_PEAK in deviance, and kept where it gains more than SKEW_GAIN over that Gaussian with its
                  share inside 0 and 1; else the fit is that Gaussian (fit.skewed says which and why). One with two
                  maxima is kept only when no other reflection lies in the scan (NEIGHBOUR_WINDOW); its area is
                  then that of both (a second grain is added), and fit.skewed['second'] says the
                  weaker part's share of it and its offset in x from the stronger one

the models of lmfit as its documentation gives them (the defaults checked against lmfit 1.3.4 run as a program). The
background may instead be taken from the end points (settings['intercept']['ends'] = n): flat and not fitted, fixed at
the mean of the counts per monitor of the n points at each end of the scan, with the peaks fitted on it; for strong
peaks that no peak model fits within the counting statistics, where a fitted background follows the misfit of the
peak. Its 'Area' is then the plain sum of the counts minus that level, each point times the width it stands for (the
step): the alternating Simpson weights 4/3 and 2/3 give the same area of a smooth peak but the counting noise 11 %
more variance. No peak parameter enters that Area, so it is given when the peak fit fails or is not to be trusted
(withoutPeakFit): a weak or absent reflection keeps its Area, which may be negative. It is
fitted by weighted least squares (weights 1/error) to the counts per monitor inside the fit range. The errors of the
parameters are the counting errors: from the covariance of the fit with the Poisson errors that weigh the points, not
scaled by sqrt(chi2 / (N - p)); with the 'as pyzebra' weights they are scaled so, as pyzebra (lmfit) does. A fit that
the counts reject, chi2 above what the counting errors allow with p below BAD_FIT_P for N - p degrees of freedom, is
flagged badFit; its errors are not scaled up. The parameters of the first peak are amplitude, centre, sigma (and
gamma or fraction); those of the second amplitude_2, centre_2, ..., and so on.

The error of each point that weighs it in the fit is one of (WEIGHTS, WEIGHT unless another is asked for)
    'Poisson'     the square root of the counts the fitted curve expects at that point (at least 1 count), not of the
                  counts it happened to get. The fit is made again with these errors until they no longer change
                  (iteratively reweighted least squares). Where the curve expects 1 count or more this is the most
                  likely fit of Poisson counts (maximum likelihood); a point where it expects less weighs as 1 count.
                  The weights do not follow the counts, so the fit has no bias;
    'as pyzebra'  the square root of the counts of the point (1 where nothing was counted), as pyzebra 0.7.12 weighs
                  them. The points that happened to count low then weigh more, so on a few counts a point the
                  background ends about 1 count a point too low, and the Area of a weak peak too high by that over the
                  scan.

The intensity is one of
    'Function'  the sum of the areas A of the fitted peaks, with its error;
    'Area'      Simpson's sum of the counts over the whole scan minus the trapezoid sum of the fitted background
                (both in the order of the scanned values, also for a scan that runs down).
The scanned motor is omega in a .ccl file and may be another in a .dat file; x is its value.

The width model (DMCpyZEBRA.pointWidth, given to fitScan as `width`) holds the sigma of one Gaussian in an omega scan
near the sigma that peaks have at the nu and gamma of the scan (the model sigma s):
    - sigma is kept between s / WIDTH_BOX and WIDTH_BOX s, with no pull inside: no spike between two points, and no
      peak so broad that it takes the background in;
    - peak test: a scan whose peak lowers the Poisson deviance by no more than PEAK_CUT below that of the background
      alone has no peak; its intensity is that of a Gaussian of sigma s at the middle of the fit range, of either sign
      (a weak or absent reflection gives about 0, with its error, and may be negative);
    - a peak whose sigma ends at a limit of the model is fitted free when the free fit lowers the deviance by more than
      WIDTH_TENSION and has no warning: a peak clearly broader or narrower than the model keeps its own width.
Fitted otherwise as above. Only for one Gaussian whose amplitude, centre and sigma vary, in a scan of omega.
The errors have two forms (AREA_ERRORS), chosen in AREA_ERROR:
    'counted'     of 'Area' from the errors of the counts to first order: each count enters the Simpson sum and,
                  through the fit, the background; of 'Function' from the covariance of the areas of the peaks;
    'as pyzebra'  of 'Area' the square root of the area, of 'Function' the sum of the errors of the areas, as
                  pyzebra 0.7.12 gives them (the two forms are the same for 'Function' with one peak).
With the Lorentz correction, intensity and error are divided by the Lorentz factor of Integration.lorentzFactor:
1 / (|sin gamma| cos nu) in normal beam, 1 / |sin 2theta| in bisecting.

Written for DMCpyZEBRA from these formulas. Its numbers are compared with pyzebra, run as a separate program.
"""
import numpy as np
from scipy.integrate import simpson, trapezoid
from scipy.optimize import brentq, curve_fit, minimize_scalar
from scipy.stats import chi2 as _chi2Distribution
from scipy.special import ndtr, voigt_profile, wofz

from DMCpyZEBRA import cclList, cclPlane, cclRead, pointWidth
from DMCpyZEBRA.Integration import lorentzFactor

#: the forms of the errors, and the one used unless another is asked for
AREA_ERRORS = ('counted', 'as pyzebra')
AREA_ERROR = 'counted'
#: the weights of the fit, and the one used unless another is asked for
WEIGHTS = ('Poisson', 'as pyzebra')
WEIGHT = 'Poisson'
#: 'Poisson': the most fits with new weights, and how little the weights may change in the last
REWEIGHTS = 50
#: the share of the fitted area that the peaks put into the level from the end points, above which the Area is warned of
#: (6 %: on real scans a loss above it was confirmed by Area above a fitted background, below it not)
END_SHARE = 0.06
SETTLED = 1e-6
#: a fit whose chi2 is this unlikely or less for its degrees of freedom (the p-value) is flagged badFit
BAD_FIT_P = 1e-3
#: the intensities
METHODS = ('Function', 'Area')
#: the kinds of peak and the parameters each has after its area and centre
PEAKS = {'Gaussian': ('sigma',), 'Voigt': ('sigma', 'gamma'), 'pseudo-Voigt': ('sigma', 'fraction'),
         'skewed peak': ('sigma', 'share', 'shift', 'sigmaB'), 'narrow + broad': ('sigma', 'broad', 'centreB', 'ratio')}
#: the skewed peak: kept where it gains more deviance than this over the Gaussian: chi2 of its 3 more parameters at
#: p 0.001, as BAD_FIT_P (on Gaussian peaks drawn again from the strong scans of a real set the gain follows that chi2)
SKEW_GAIN = 16.0
SKEWED = 'skewed peak'
#: a narrow peak on a broad hump: two Gaussians at their own centres, the broad one `ratio` times
#: as wide (at least BROAD_RATIO); the intensity is the narrow one, the broad part is given beside it. The pair is kept
#: (and, for one Gaussian, flagged 'broad component') where it gains more than BROAD_GAIN in deviance over one free
#: Gaussian (chi2 of its 3 more parameters at p 0.001, as SKEW_GAIN), each part is above BROAD_SIGNIFICANCE of its
#: error, and the broad part is not wider than the fit range over BROAD_SPAN and is centred inside it
NARROW_BROAD = 'narrow + broad'
BROAD_RATIO = 3.0
BROAD_GAIN = 16.0
BROAD_SIGNIFICANCE = 3.0
BROAD_SPAN = 2.0
#: a broad part within this share of the least width (BROAD_RATIO) is the peak's own shape, not a broad component
BROAD_AT_LEAST = 0.02
#: the starts of the pair (of the 4 of _broadPair) that the flag tries (the pop-up and the peak kind try all)
BROAD_FLAG_STARTS = (0, 1, 2, 3)
#: the quick test before the pair is fitted for the flag (_broadHint): the templates must gain more than this in chi2
#: (the lowest gain of the pairs kept on real data was about twice the hint)
BROAD_HINT = BROAD_GAIN / 4.0
#: a pair asked for that one Gaussian on a sloped background fits as well as, in words
SLOPED_TEXT = 'a sloped background fits as well'
#: the flag of one Gaussian with a broad component under it, in words
BROAD_TEXT = ('broad component: a narrow peak and a broad one under it fit clearly better than one peak; this fit has '
              'the hump in its background (the peak kind "narrow + broad" gives the narrow part and the broad part)')
#: a skewed peak with two maxima is one reflection (its summed area) only when no other reflection lies in its scan
#: that is, no reflection that the UB of the file predicts (every lattice point, centring P, and its
#: satellites +-k) other than the scan's own has its omega inside the fit range and its detector angles (gamma or
#: 2theta, and nu) within this many degrees of those of the scan there. Without a UB to check it is not kept either.
NEIGHBOUR_WINDOW = 1.0
#: hkl closer than this to a whole hkl are whole (the k-vectors of a file are its other hkl less the nearest whole hkl)
WHOLE = 1e-3
#: the parameters of the background and of one Gaussian, in the order of the model
NAMES = ('slope', 'intercept', 'amplitude', 'centre', 'sigma')
#: start value (None: from the scan), varied or fixed, bounds (None: none; a centre stays inside the fit range and a
#: sigma between 0 and its width), and 'tie': the parameter a fixed one equals. These are pyzebra's settings for a new
#: fit: a flat background of at least 0, a Gaussian of area at least 0.
DEFAULTS = {'slope': dict(value=0.0, vary=False, min=None, max=None),
            'intercept': dict(value=None, vary=True, min=0.0, max=None),
            'amplitude': dict(value=None, vary=True, min=0.0, max=None),
            'centre': dict(value=None, vary=True, min=None, max=None),
            'sigma': dict(value=None, vary=True, min=None, max=None)}
#: a free background and peak: slope, intercept, amplitude, centre and sigma all fitted, none bounded
FREE = {'slope': dict(value=None, vary=True, min=None, max=None),
        'intercept': dict(value=None, vary=True, min=None, max=None),
        'amplitude': dict(value=None, vary=True, min=None, max=None),
        'centre': dict(value=None, vary=True, min=None, max=None),
        'sigma': dict(value=None, vary=True, min=None, max=None)}
ROOT_2PI = np.sqrt(2.0 * np.pi)
#: the most evaluations of the model a fit from one start may take; a start that needs more is given up
MAX_EVALUATIONS = 1000
#: the width model (see above): sigma between s / WIDTH_BOX and WIDTH_BOX s; the deviance a peak must gain over the
#: background alone (PEAK_CUT), and a free fit over one at a limit of the model (WIDTH_TENSION, 2 sigma for one
#: parameter; at the upper limit, for a peak that gains more than STRONG_PEAK, any gain: a broad peak). PEAK_CUT gives
#: 0.5 % of scans of Poisson noise a peak, on the step and span of ZEBRA's omega scans. A scan shorter than SHORT_SCAN
#: times the sigma of its peak (the fit's, or a free fit's when wider) is flagged 'shortScan': its peak and background
#: cannot be told apart. endRise (the smaller of the two inward slopes of the outer END_POINTS of the points, in its
#: standard errors) is kept with each fit; above END_RISE it would flag 'shortScan' too, but END_RISE is inf: on real
#: strong scans it flagged 16.7 %, so it is off;
#: a sigma held at the upper limit is flagged 'widthAtLimit'. A fit range shorter than NO_ROOM_FOR_BROAD model
#: sigma is flagged 'noRoomForBroad': a peak up to 3 times the model's width cannot be measured there without loss
#: (BROAD_BIAS, from the same injected peaks: median bias in ideal sigma of such scans, Function / Area). The values come from 2752 scans of
#: Poisson noise and 12384 injected peaks.
WIDTH_BOX = 1.5
PEAK_CUT = 13.2
WIDTH_TENSION = 4.0
STRONG_PEAK = 36.0
WIDTH_TENSION_STRONG = 0.0
SHORT_SCAN = 4.0
END_RISE = np.inf
#: a peak whose centre is closer to an end of its fit range than NEAR_END of its sigma (as for 'shortScan') is flagged
#: 'nearEnd': part of it may lie outside the range
NEAR_END = 2.0
#: a held scan with less than MIN_COVER of its model Gaussian (fitted centre, held sigma) inside what Area sums gets
#: no tail-corrected Area, and NOT_COVERED_TEXT: a peak that is not measured cannot be
#: integrated
MIN_COVER = 0.6
NOT_COVERED_TEXT = 'peak not covered by the scan'
END_POINTS = 0.2
NO_ROOM_FOR_BROAD = 13.0
BROAD_BIAS = {1.3: {10: (-0.2, -0.3), 20: (-0.1, -0.1), 50: (-0.0, -0.3)},
              2.0: {10: (-3.0, -3.0), 20: (-0.1, -0.4), 50: (-0.1, -0.9)},
              3.0: {10: (-7.9, -7.7), 20: (-6.4, -6.6), 50: (-2.0, -5.4)}}
#: the scanned motors the width model is for
WIDTH_MOTORS = ('om',)


def suffix(i):
    """The ending of the names of peak i (0 for the first): '', '_2', '_3', ..."""
    return '' if i == 0 else '_%d' % (i + 1)


def parameterNames(peaks=('Gaussian',)):
    """The names of the parameters of a background and these peaks, in order."""
    names = ['slope', 'intercept']
    for i, kind in enumerate(peaks):
        names += [n + suffix(i) for n in ('amplitude', 'centre') + PEAKS[kind]]
    return names


def defaults(peaks=('Gaussian',)):
    """The settings of a new fit of these peaks: pyzebra's (from lmfit's) for each kind."""
    settings = {'slope': dict(DEFAULTS['slope']), 'intercept': dict(DEFAULTS['intercept'])}
    for i, kind in enumerate(peaks):
        s = suffix(i)
        settings['amplitude' + s] = dict(value=None, vary=True,
                                         min=0.0 if kind in ('Gaussian', SKEWED, NARROW_BROAD) else None, max=None)
        settings['centre' + s] = dict(value=None, vary=True, min=None, max=None)
        settings['sigma' + s] = dict(value=None, vary=True, min=None, max=None)
        if kind == 'Voigt':
            settings['gamma' + s] = dict(value=None, vary=False, min=None, max=None, tie='sigma' + s)
        if kind == 'pseudo-Voigt':
            settings['fraction' + s] = dict(value=0.5, vary=True, min=0.0, max=1.0)
        if kind == SKEWED:
            settings['share' + s] = dict(value=None, vary=True, min=0.0, max=1.0)
            settings['shift' + s] = dict(value=None, vary=True, min=None, max=None)
            settings['sigmaB' + s] = dict(value=None, vary=True, min=None, max=None)
        if kind == NARROW_BROAD:
            settings['broad' + s] = dict(value=None, vary=True, min=0.0, max=None)
            settings['centreB' + s] = dict(value=None, vary=True, min=None, max=None)
            settings['ratio' + s] = dict(value=None, vary=True, min=BROAD_RATIO, max=None)
    return settings


def model(x, slope, intercept, amplitude, centre, sigma):
    """Background plus one Gaussian at x."""
    return slope * x + intercept + amplitude / (sigma * ROOT_2PI) * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def peakShape(kind, x, v, s=''):
    """Peak `kind` with the values v (names ending in s) at x."""
    d = np.asarray(x, dtype=float) - v['centre' + s]
    a, sigma = v['amplitude' + s], v['sigma' + s]
    if kind == 'Gaussian':
        return a / (sigma * ROOT_2PI) * np.exp(-0.5 * (d / sigma) ** 2)
    if kind == 'Voigt':
        return a * voigt_profile(d, sigma, v['gamma' + s])
    if kind == SKEWED:
        share, shift, wide = v['share' + s], v['shift' + s], v['sigmaB' + s]
        first, second = d + share * shift, d - (1.0 - share) * shift
        return a * ((1.0 - share) * np.exp(-0.5 * (first / sigma) ** 2) / (sigma * ROOT_2PI) +
                    share * np.exp(-0.5 * (second / wide) ** 2) / (wide * ROOT_2PI))
    if kind == NARROW_BROAD:
        return a / (sigma * ROOT_2PI) * np.exp(-0.5 * (d / sigma) ** 2) + broadShape(x, v, s)
    narrow, f = sigma / np.sqrt(2.0 * np.log(2.0)), v['fraction' + s]
    return (1.0 - f) * a / (narrow * ROOT_2PI) * np.exp(-0.5 * (d / narrow) ** 2) + f * a * sigma / (np.pi * (d * d + sigma * sigma))


def broadShape(x, v, s=''):
    """The broad part of a narrow + broad peak (names ending in s) at x."""
    wide = v['ratio' + s] * v['sigma' + s]
    return v['broad' + s] / (wide * ROOT_2PI) * np.exp(-0.5 * ((np.asarray(x, dtype=float) - v['centreB' + s]) / wide) ** 2)


def broadPart(v, peaks, x):
    """The broad parts of the narrow + broad peaks among `peaks` at x (0 when there are none)."""
    x = np.asarray(x, dtype=float)
    return sum((broadShape(x, v, suffix(i)) for i, kind in enumerate(peaks) if kind == NARROW_BROAD), np.zeros_like(x))


def _skewedWidth(v, s=''):
    """(FWHM, height) of a skewed peak: its highest point (searched near the highest point of a fine grid) and the
    outermost points at half of it on either side."""
    wide = max(abs(v['sigma' + s]), abs(v['sigmaB' + s]), 1e-15)
    c = v['centre' + s]
    reach = 8.0 * wide + abs(v['shift' + s])
    x = np.linspace(c - reach, c + reach, 4001)
    shape = lambda t: float(peakShape(SKEWED, np.array([t]), v, s)[0])
    y = peakShape(SKEWED, x, v, s)
    top = int(np.argmax(y))
    lo, hi = x[max(top - 1, 0)], x[min(top + 1, len(x) - 1)]
    best = minimize_scalar(lambda t: -shape(t), bounds=(lo, hi), method='bounded', options={'xatol': 1e-12 * reach})
    peakAt, height = float(best.x), -float(best.fun)
    if not height > 0:
        return 0.0, height
    half = lambda t: shape(t) - height / 2.0
    below = np.nonzero(y < height / 2.0)[0]
    left, right = below[below < top], below[below > top]
    if not len(left) or not len(right):
        return np.nan, height
    # the outermost crossings: from each end inwards to the first point at half height
    a = brentq(half, x[left[0]], x[np.nonzero(y[:top + 1] >= height / 2.0)[0][0]])
    b = brentq(half, x[top + np.nonzero(y[top:] >= height / 2.0)[0][-1]], x[right[-1]])
    return b - a, height


def evaluate(v, peaks, x):
    """Background plus peaks at x."""
    x = np.asarray(x, dtype=float)
    y = v['slope'] * x + v['intercept']
    for i, kind in enumerate(peaks):
        y = y + peakShape(kind, x, v, suffix(i))
    return y


def _tied(values, settings):
    """The values with every fixed parameter that is tied to another set equal to it."""
    v = dict(values)
    for name, s in settings.items():
        if not s['vary'] and s.get('tie'):
            v[name] = v[s['tie']]
    return v


def _derivatives(v, varied, x):
    """d model / d parameter at x for a background and one Gaussian, one column per name in varied."""
    x = np.asarray(x, dtype=float)
    gauss = np.exp(-0.5 * ((x - v['centre']) / v['sigma']) ** 2) / (v['sigma'] * ROOT_2PI)
    columns = {'slope': x, 'intercept': np.ones_like(x), 'amplitude': gauss,
               'centre': v['amplitude'] * gauss * (x - v['centre']) / v['sigma'] ** 2,
               'sigma': v['amplitude'] * gauss * ((x - v['centre']) ** 2 / v['sigma'] ** 3 - 1.0 / v['sigma'])}
    return np.column_stack([columns[n] for n in varied])


def _pairDerivatives(v, varied, x):
    """d model / d parameter at x for a background and one narrow + broad peak (the broad sigma is ratio x sigma)."""
    x = np.asarray(x, dtype=float)
    d, e, wide = x - v['centre'], x - v['centreB'], v['ratio'] * v['sigma']
    narrow = np.exp(-0.5 * (d / v['sigma']) ** 2) / (v['sigma'] * ROOT_2PI)
    broad = np.exp(-0.5 * (e / wide) ** 2) / (wide * ROOT_2PI)
    byWide = v['broad'] * broad * (e ** 2 / wide ** 3 - 1.0 / wide)
    columns = {'slope': x, 'intercept': np.ones_like(x), 'amplitude': narrow,
               'centre': v['amplitude'] * narrow * d / v['sigma'] ** 2,
               'sigma': v['amplitude'] * narrow * (d ** 2 / v['sigma'] ** 3 - 1.0 / v['sigma']) + byWide * v['ratio'],
               'broad': broad, 'centreB': v['broad'] * broad * e / wide ** 2, 'ratio': byWide * v['sigma']}
    return np.column_stack([columns[n] for n in varied])


def _numericalDerivatives(v, varied, x, peaks, settings):
    """d model / d parameter at x by central differences, ties followed."""
    columns = []
    for name in varied:
        h = 1e-6 * max(abs(v[name]), 1e-3)
        up, down = dict(v), dict(v)
        up[name] += h
        down[name] -= h
        columns.append((evaluate(_tied(up, settings), peaks, x) - evaluate(_tied(down, settings), peaks, x)) / (2 * h))
    return np.column_stack(columns)


class ScanFit(object):
    """The fit of one scan: peaks (their kinds), settings, values and errors ({name: number}; the error of a fixed
    parameter is 0), varied (names), the fit range used, points in it, chi2, reducedChi2, covariance of the varied
    parameters, monitor (the counts were per this monitor), weights (WEIGHTS: how the points were weighed; chi2 is with
    those weights), pValue (of chi2 for points - varied degrees of freedom) and badFit (pValue below BAD_FIT_P),
    success and message, and warnings: why the fit is not to be trusted (a peak as wide as the fit range, of no
    width, or centred at its edge), [] when nothing is wrong."""

    peaks = ('Gaussian',)
    warnings = ()
    weights = WEIGHT
    deviance = None                 # the Poisson deviance of the fitted curve (counts as counted)
    widthModel = None               # what the width model did (fitScan with width), None without it
    ends = None                     # the background from this many points at each end of the scan (None: fitted)
    level = None                    # that background: the mean of the end points, per monitor
    levelError = None               # its error, from the errors of the end points
    endShare = None                 # the share of the fitted area that the peaks put into that level (see _endShare)
    areaWarnings = ()               # the warnings that are about Area itself, not only about the peak fit
    requested = (None, None)        # the fit range asked for (None: the end of the scan)
    pValue = None                   # how likely a chi2 this high or higher is for the degrees of freedom
    badFit = False                  # pValue below BAD_FIT_P: the counts reject the model
    skewed = None                   # a skewed peak asked for: dict(used, peakTest, gain, why); None when not asked
    broad = None                    # narrow + broad asked for: dict(used, gain, why, sigmaB[, gaussian]); see _broadPair
    broadUnder = None               # one Gaussian with a broad component under it: dict(gain, sigmaB, pair); else None
    heldSpread = None               # a sigma held at the model: dict(delta, fits at sigma x (1 -+ delta)); see widthError

    def background(self, x):
        return self.values['slope'] * np.asarray(x) + self.values['intercept']

    def component(self, i, x):
        """Peak i alone at x."""
        return peakShape(self.peaks[i], x, self.values, suffix(i))

    def peak(self, x):
        """The sum of the peaks at x."""
        return sum(self.component(i, x) for i in range(len(self.peaks)))

    def total(self, x):
        return evaluate(self.values, self.peaks, x)

    def exportParameters(self, monitor=None):
        """[(name, value, error)] of every parameter as lmfit names them (background f0_slope, f0_intercept; peak i
        f<i>_amplitude, f<i>_center, f<i>_sigma, f<i>_gamma or f<i>_fraction, and the derived f<i>_fwhm and
        f<i>_height), the errors from the covariance (0 for a fixed parameter); per `monitor` (the fit's when None):
        slope, intercept, amplitude and height are counts, the others are not."""
        k = 1.0 if monitor is None else float(monitor) / self.monitor
        return [(n, v * k, e * k) if n.endswith(('_slope', '_intercept', '_amplitude', '_height')) else (n, v, e)
                for n, v, e in self._parameters()]

    def _parameters(self):
        """exportParameters per the fit's monitor."""
        def derived(v, i):
            s, kind = suffix(i), self.peaks[i]
            a, sigma = v['amplitude' + s], max(v['sigma' + s], 1e-15)
            if kind == 'Gaussian':
                return 2.3548200 * sigma, 0.3989423 * a / sigma
            if kind == 'Voigt':
                g = v['gamma' + s]
                return (1.0692 * g + np.sqrt(0.8664 * g * g + 5.545083 * sigma * sigma),
                        a / (sigma * ROOT_2PI) * wofz(1j * g / (sigma * np.sqrt(2.0))).real)
            if kind == SKEWED:
                return _skewedWidth(v, s)
            if kind == NARROW_BROAD:                 # of the narrow part
                return 2.3548200 * sigma, 0.3989423 * a / sigma
            f = v['fraction' + s]
            return 2.0 * sigma,(1 - f) * a / (sigma * np.sqrt(np.pi / np.log(2.0))) + f * a / (np.pi * sigma)

        def error(quantity):
            if not np.all(np.isfinite(self.covariance)) or not self.varied:
                return 0.0
            p = np.array([self.values[n] for n in self.varied])
            g = np.zeros(len(p))
            for k in range(len(p)):
                h = 1e-6 * max(abs(p[k]), 1e-3)
                up, down = p.copy(), p.copy()
                up[k] += h
                down[k] -= h
                at = lambda q: quantity(_tied(dict(self.values, **dict(zip(self.varied, q))), self.settings))
                g[k] = (at(up) - at(down)) / (2 * h)
            return float(np.sqrt(max(g @ self.covariance @ g, 0.0)))

        rows = []
        for name in ('slope', 'intercept'):
            rows.append(('f0_' + name, self.values[name], self.errors[name]))
        for i, kind in enumerate(self.peaks):
            s, prefix = suffix(i), 'f%d_' % (i + 1)
            for name in ('amplitude', 'centre', 'sigma') + PEAKS[kind][1:]:
                if name + s in self.varied or not self.settings[name + s].get('tie'):
                    e = self.errors[name + s]
                else:
                    e = error(lambda v, n=name + s: v[n])
                rows.append((prefix + ('center' if name == 'centre' else name), self.values[name + s], e))
            for j, name in enumerate(('fwhm', 'height')):
                rows.append((prefix + name, derived(self.values, i)[j], error(lambda v, i=i, j=j: derived(v, i)[j])))
        return rows

    def jacobian(self, x):
        """d model / d parameter at x, one column per varied parameter."""
        if tuple(self.peaks) == ('Gaussian',):
            return _derivatives(self.values, self.varied, x)
        return _numericalDerivatives(self.values, self.varied, x, self.peaks, self.settings)

    def report(self):
        """The fit in a few lines."""
        if not self.success:
            if self.ends:
                return 'no fit: %s\nbackground %14.6g (the mean of %d points at each end): Area does not need the fit' % (
                    self.message, self.level, self.ends)
            return 'no fit: %s' % self.message
        lines = ['linear background + %s, %d points, %s %.4g to %.4g, per monitor %g' % (
                     ' + '.join(self.peaks), self.points, self.quantity, self.fitFrom, self.fitTo, self.monitor),
                 'chi2 %.4g, reduced chi2 %.4g, p %.3g (weights %s)' % (self.chi2, self.reducedChi2, self.pValue,
                                                                     self.weights)]
        for name in parameterNames(self.peaks):
            if name in self.varied:
                lines.append('%-12s %14.6g +- %.3g' % (name, self.values[name], self.errors[name]))
            elif name == 'intercept' and self.ends:
                lines.append('%-12s %14.6g +- %.3g (the mean of %d points at each end)' % (
                    name, self.values[name], self.levelError, self.ends))
            elif self.settings[name].get('tie'):
                lines.append('%-12s %14.6g (= %s)' % (name, self.values[name], self.settings[name]['tie']))
            else:
                lines.append('%-12s %14.6g (fixed)' % (name, self.values[name]))
        if self.skewed:
            lines.append(skewedText(self.skewed))
        if self.broad:
            lines.append(broadAskedText(self))
        if self.broadUnder:
            lines.append('%s (it gains %.3g in deviance; broad sigma %.4g)' % (BROAD_TEXT, self.broadUnder['gain'],
                                                                              self.broadUnder['sigmaB']))
        if self.badFit:
            lines.append(badFitText(self))
        if self.widthModel:
            lines.append(widthText(self.widthModel))
        elif nearEnd(self):
            lines.append(FLAG_TEXT['nearEnd'])
        lines += ['NOT TO BE TRUSTED: %s' % w for w in self.warnings]
        return '\n'.join(lines)


def _ordered(scan, monitor):
    """x, counts, errors and what one count is, per monitor, in the order of x: a scan may run down."""
    order = np.argsort(scan.x, kind='stable')
    counts, errors = scan.normalised(monitor)
    return scan.x[order], counts[order], errors[order], scan.countScale(monitor)[order]


def _bounds(settings, name, x):
    lo, hi = settings[name]['min'], settings[name]['max']
    lo = -np.inf if lo is None else lo
    hi = np.inf if hi is None else hi
    if name.startswith('centre'):
        lo, hi = max(lo, x.min()), min(hi, x.max())
    if name.startswith('sigma'):
        lo, hi = max(lo, 1e-6 * (x.max() - x.min())), min(hi, x.max() - x.min())
    if name.startswith('gamma'):
        lo = max(lo, 0.0)
    return lo, hi


def _guesses(x, y, peaks=('Gaussian',)):
    """Start values from the scan. A background through the ends and the peak at the highest point above it, with
    the width at half height; the same with a narrow peak of one step; and a broad one of a sixth of the scan on a
    straight line through all points. The fit starts from each, and keeps the lowest chi2: a scan with a weak peak
    has more than one minimum. More peaks start at the next highest points, two widths away from those taken."""
    ends = max(1, len(x) // 7)
    left, right = np.mean(y[:ends]), np.mean(y[-ends:])
    slope = (right - left) / (np.mean(x[-ends:]) - np.mean(x[:ends])) if len(x) > 2 * ends else 0.0
    intercept = left - slope * np.mean(x[:ends])
    above = y - (slope * x + intercept)
    top = int(np.argmax(above))
    height = above[top]
    step = np.median(np.abs(np.diff(x))) if len(x) > 1 else 1.0
    width = step * max(np.count_nonzero(above > height / 2.0), 1)
    sigma = max(width / 2.3548, step / 2.0)
    first = {'slope': slope, 'intercept': intercept, 'amplitude': height * sigma * ROOT_2PI, 'centre': x[top],
             'sigma': sigma}
    narrow = dict(first, amplitude=height * step * ROOT_2PI, sigma=step)
    line = np.polyfit(x, y, 1) if len(x) > 1 else (0.0, float(y[0]))
    broadSigma = (x.max() - x.min()) / 6.0 or step
    broadAbove = y - np.polyval(line, x)
    broad = {'slope': line[0], 'intercept': line[1], 'centre': x[int(np.argmax(y))], 'sigma': broadSigma,
             'amplitude': max(broadAbove.max(), 0.0) * broadSigma * ROOT_2PI}
    starts = [first, narrow, broad]
    if len(peaks) > 1:
        # more peaks: at the next highest points, and (a second set of starts) all at the first peak, each wider
        apart, together = [dict(s) for s in starts], [dict(s) for s in starts]
        free = np.ones(len(x), dtype=bool)
        free[np.abs(x - x[top]) < 2 * width] = False
        for i in range(1, len(peaks)):
            s = suffix(i)
            j = int(np.argmax(np.where(free, above, -np.inf))) if free.any() else top
            free[np.abs(x - x[j]) < 2 * width] = False
            for start in apart:
                start.update({'amplitude' + s: max(above[j], 0.0) * sigma * ROOT_2PI, 'centre' + s: x[j], 'sigma' + s: sigma})
            for start in together:
                start.update({'amplitude' + s: start['amplitude'] / 2.0, 'centre' + s: start['centre'],
                              'sigma' + s: start['sigma'] * 2.0 ** i})
        starts = apart + together
    for start in starts:
        for i, kind in enumerate(peaks):
            s = suffix(i)
            if kind == 'Voigt':
                start['gamma' + s] = start['sigma' + s]
            if kind == 'pseudo-Voigt':
                start['sigma' + s] *= 1.1774          # the half width at half height: a Gaussian's sigma sqrt(2 ln 2)
                start['fraction' + s] = 0.5
            if kind == SKEWED:
                start.update({'share' + s: 0.3, 'shift' + s: start['sigma' + s], 'sigmaB' + s: 1.2 * start['sigma' + s]})
            if kind == NARROW_BROAD:
                start.update({'broad' + s: start['amplitude' + s], 'centreB' + s: start['centre' + s], 'ratio' + s: 4.0})
    return starts


def _skewedStarts(gaussian):
    """Starts of a skewed peak from a fitted Gaussian: a second part to either side, wider, and one narrower close by."""
    v = gaussian.values
    s = v['sigma']
    return [dict(v, share=share, shift=shift * s, sigmaB=wide * s, sigma=narrow * s)
            for share, shift, wide, narrow in ((0.3, 0.8, 1.2, 0.9), (0.3, -0.8, 1.2, 0.9), (0.5, 0.3, 0.8, 0.8),
                                               (0.2, 1.5, 1.5, 1.0), (0.2, -1.5, 1.5, 1.0))]


def fitErrors(weights, model, errors, perCount):
    """The errors that weigh the points in the fit (see WEIGHTS): as pyzebra those of the counts; 'Poisson' those of
    the counts of the model, at least 1 count. perCount: what one count is at each point, per the monitor of the counts
    (PointScan.countScale), from the monitors."""
    if weights == 'as pyzebra':
        return errors
    return np.sqrt(perCount * np.maximum(model, perCount))


def _deviance(model, counts, perCount):
    """How unlikely counts n are when m are expected, in counts as counted: the Poisson deviance 2 sum(m - n + n ln(n /
    m)), m at least 1e-12 (a curve below 0 is as unlikely as one at 0). Of the fits from the starts, the 'Poisson' fit
    keeps the one where it is least."""
    m, n = np.maximum(model / perCount, 1e-12), counts / perCount
    log = n * np.log(np.where(n > 0, n, 1.0) / m)
    return float(2.0 * np.sum(m - n + np.where(n > 0, log, 0.0)))


def modelWidth(scan, width):
    """The sigma of the width model (pointWidth parameters `width`) at the angles of a scan, or None: no model given or
    used, a scan of another motor than omega, or no finite width there (gamma 0)."""
    if not width or not width.get('use', True) or scan.motor not in WIDTH_MOTORS:
        return None
    psi = directionAngle(scan, width)
    if psi is not None:
        s = pointWidth.sigmaByDirection(np.radians(psi), width)
        return s if np.isfinite(s) and s > 0 else None
    angles = scan.angles
    with np.errstate(all='ignore'):
        if scan.mode == 'nb':
            s = pointWidth.sigma(angles.get('nu', np.nan), angles.get('gamma', np.nan), width, 'nb')
        else:
            s = pointWidth.sigma(0.0, angles.get('twoTheta', np.nan), width, 'bi')
    s = float(s)
    return s if np.isfinite(s) and s > 0 else None


def directionAngle(scan, width):
    """psi (degrees) of the width by direction of a scan (pointWidth.angleToDirection), or None: no direction set, its
    sPerp and sPar not fitted yet, no UB of the file, or Q 0."""
    if not width or not width.get('direction') or 'sPerp' not in width or 'sPar' not in width:
        return None
    UB = getattr(scan.source, 'UB', None)
    if UB is None:
        return None
    psi = pointWidth.angleToDirection(UB, scan.hkl, width['direction'])
    return float(np.degrees(psi)) if np.isfinite(psi) else None


def fitScan(scan, monitor=cclRead.MONITOR, fitFrom=None, fitTo=None, settings=None, peaks=('Gaussian',), weights=None,
            width=None, neighbours=None, broadTest=False):
    """The ScanFit of a scan, as _fitScan says (every argument there). Peaks (NARROW_BROAD,) fit a narrow peak on a
    broad hump (_fitNarrowBroad); with broadTest, one Gaussian with a peak is also tested for a broad component under
    it (broadUnder, _markBroad: a pair fit where the quick test passes, so asked for by the window only)."""
    peaks = tuple(peaks)
    if peaks == (NARROW_BROAD,):
        return _fitNarrowBroad(scan, monitor, fitFrom, fitTo, settings, weights, width)
    fit = _fitScan(scan, monitor, fitFrom, fitTo, settings, peaks, weights, width, neighbours)
    if broadTest and peaks == ('Gaussian',):
        _markBroad(scan, monitor, fitFrom, fitTo, fit, weights)
    return fit


def _fitScan(scan, monitor=cclRead.MONITOR, fitFrom=None, fitTo=None, settings=None, peaks=('Gaussian',), weights=None,
             width=None, neighbours=None):
    """The ScanFit of a scan: its counts per `monitor` where the scanned motor is between fitFrom and fitTo (None:
    the end of the scan), a background and these peaks, with settings {name: dict(value, vary, min, max[, tie])} (the
    defaults of the peaks when None; a name left out takes its default), weighted as `weights` says (WEIGHTS; WEIGHT
    when None). With `width` (pointWidth parameters) the width model holds the sigma of the peak (see above); the fit
    then has `widthModel`: dict(sigma (the model's), low, high (the limits), choice ('model', 'free' or 'no peak'),
    peakTest (the deviance the peak gains), tension (what a free fit gains, None when not made), flags (a tuple of
    'shortScan', 'widthAtLimit', 'noRoomForBroad' and 'nearEnd'), spanSigmas (the fit range in the sigma the flag takes),
    modelSpan (the fit range in model sigma), endRise (see endRise)). Without, widthModel is None. `neighbours`
    (dict(window, kVectors); None: NEIGHBOUR_WINDOW and the k-vectors of the file) is for a skewed peak with two maxima
    (see neighboursIn)."""
    peaks = tuple(peaks)
    if peaks == (SKEWED,):
        return _fitSkewed(scan, monitor, fitFrom, fitTo, settings, weights, width, neighbours)
    plain = lambda: _fitOnce(scan, monitor, fitFrom, fitTo, settings, peaks, weights)
    s = modelWidth(scan, width)
    if s is None or peaks != ('Gaussian',):
        return plain()
    psi = directionAngle(scan, width)
    full = dict(defaults(peaks), **{n: v for n, v in (settings or {}).items() if n in parameterNames(peaks)})
    if not all(full[n]['vary'] for n in ('amplitude', 'sigma')):
        return plain()                       # a peak set by hand: the model does not change it (a centre held keeps it)
    low = max(s / WIDTH_BOX, -np.inf if full['sigma']['min'] is None else full['sigma']['min'])
    high = min(s * WIDTH_BOX, np.inf if full['sigma']['max'] is None else full['sigma']['max'])
    if not low < high:
        return plain()
    x = np.sort(scan.x)
    x = x[(x >= (-np.inf if fitFrom is None else fitFrom)) & (x <= (np.inf if fitTo is None else fitTo))]
    # a fit range shorter than SHORT_SCAN model sigma cannot tell a broad peak from its background: sigma is held at
    # the model value, with no box, and freed only for a peak clearly narrower than the model (below the lower limit;
    # on such scans a box let the width wander up to its limit: 15-50 % too much intensity on weak peaks of the model
    # width, on a forward model)
    held = len(x) > 0 and x.max() - x.min() < SHORT_SCAN * s
    if len(x) > 0 and not held:
        high = min(high, (x.max() - x.min()) / SHORT_SCAN)   # nor wider than the range holds (4 to 6 model sigma)
    boxed = _fitOnce(scan, monitor, fitFrom, fitTo, dict(full, sigma=dict(full['sigma'], value=s, vary=False) if held else
                                                         dict(full['sigma'], min=low, max=high, model=True)),
                     peaks, weights)
    if len(x) == 0 or (not boxed.success and boxed.points <= len(getattr(boxed, 'varied', ()))):
        return plain()                       # too few points for a peak: no intensity from the model either
    middle = 0.5 * (x.min() + x.max()) if full['centre']['vary'] else full['centre']['value']
    fixed = dict(full, centre=dict(full['centre'], value=middle, vary=False), sigma=dict(full['sigma'], value=s, vary=False))
    signed = lambda: _fitOnce(scan, monitor, fitFrom, fitTo, dict(fixed, amplitude=dict(
        full['amplitude'], value=None, vary=True, min=None, max=None)), peaks, weights)
    none = _fitOnce(scan, monitor, fitFrom, fitTo, dict(fixed, amplitude=dict(full['amplitude'], value=0.0, vary=False)),
                    peaks, weights)
    tension = None
    if not boxed.success:
        # no fit within the limits (at no height the centre and width of a peak follow nothing, and the fit may not
        # end): the peak of the model at the middle tells whether there is one; if there is, the fit without the model
        fit = signed()
        if not fit.success:
            return plain()
        background = none.deviance if none.success else _backgroundDeviance(scan, monitor, fit)
        gain = background - fit.deviance
        if gain > PEAK_CUT:
            return plain()
        fit.widthModel = dict(sigma=s, byDirection=psi, low=low, high=high, choice='no peak', peakTest=float(gain), tension=None,
                              held=held, freeSigma=None, **_widthFlags(scan, monitor, fit, s, None, False, s, False))
        return fit
    background = none.deviance if none.success else _backgroundDeviance(scan, monitor, boxed)
    gain = background - boxed.deviance
    free, atHigh = None, False
    if gain <= PEAK_CUT:
        fit, choice = signed(), 'no peak'
        if not fit.success:
            fit, choice = boxed, 'model'
        free = plain()
        if not (free.success and background - free.deviance > PEAK_CUT):
            free = None                      # a free fit counts for the flag only when it finds a peak itself
    else:
        fit, choice = boxed, 'model'
        span = boxed.fitTo - boxed.fitFrom
        sigma = boxed.values['sigma']
        atHigh = not held and sigma >= min(high, span) * 0.999
        if held or sigma <= low * 1.001 or atHigh:
            free = plain()
            if free.success:
                tension = boxed.deviance - free.deviance
                cut = WIDTH_TENSION_STRONG if atHigh and gain > STRONG_PEAK else WIDTH_TENSION
                narrower = not held or free.values['sigma'] < low     # held: only a peak clearly narrower goes free
                if not free.warnings and tension > cut and narrower and free.values['sigma'] * SHORT_SCAN <= span:
                    fit, choice = free, 'free'
    fit.widthModel = dict(sigma=s, byDirection=psi, low=low, high=high, choice=choice, peakTest=float(gain), tension=tension, held=held,
                          freeSigma=float(free.values['sigma']) if free is not None and free.success else None,
                          **_widthFlags(scan, monitor, fit, s if choice == 'no peak' else fit.values['sigma'], free,
                                        atHigh and choice == 'model', s, choice != 'no peak'))
    if held and fit.success and 'sigma' not in fit.varied:
        # the width of a held peak is the model's, known to its scatter delta: the fit again at sigma x (1 -+ delta)
        delta = pointWidth.scatter(width, 'nb' if scan.mode == 'nb' else 'bi')
        fit.heldSpread = dict(delta=delta, fits=[_fitOnce(scan, monitor, fitFrom, fitTo, dict(fit.settings, sigma=dict(
            fit.settings['sigma'], value=s * f, vary=False, min=None, max=None)), fit.peaks, fit.weights)
            for f in (1.0 - delta, 1.0 + delta)])
    return fit


def _fitSkewed(scan, monitor, fitFrom, fitTo, settings, weights, width, neighbours=None):
    """fitScan of a skewed peak: the Gaussian first (with the width model when given); where its peak gains more
    than STRONG_PEAK in deviance over the background alone, the skewed peak from starts about that Gaussian (each part's
    sigma between half a step and the fit range over SHORT_SCAN, inside any limits set), kept when
    it gains more than SKEW_GAIN over it, both of its parts are left (share inside 0 and 1), nothing makes it not to
    be trusted, and, when it has two maxima, no other reflection lies in the scan (neighboursIn). The fit returned has
    `skewed`: dict(used, peakTest, gain (of the skewed peak over the Gaussian, None when not fitted), why (when not
    used), gaussian (that Gaussian fit, when used: its width is the peak's for the refit of the width model), maxima
    (of the skewed peak, None when not fitted or not to be kept anyway), and for two maxima neighbours (the hkl of the
    other reflections in the scan), kVectors and window (those looked with), and when kept second (secondMaximum))."""
    settings = settings or {}
    gaussianNames = parameterNames(('Gaussian',))
    gaussian = _fitScan(scan, monitor, fitFrom, fitTo, {n: v for n, v in settings.items() if n in gaussianNames},
                        ('Gaussian',), weights, width)
    info = dict(used=False, peakTest=None, gain=None, why='', maxima=None)
    gaussian.skewed = info
    if not gaussian.success:
        info['why'] = 'the Gaussian fit failed'
        return gaussian
    if gaussian.widthModel:
        test = gaussian.widthModel['peakTest']
    else:
        full = dict(defaults(), **{n: v for n, v in settings.items() if n in gaussianNames})
        none = _fitOnce(scan, monitor, fitFrom, fitTo, dict(full, amplitude=dict(full['amplitude'], value=0.0,
                                                                                    vary=False)), ('Gaussian',), weights)
        background = none.deviance if none.success else _backgroundDeviance(scan, monitor, gaussian)
        test = background - gaussian.deviance
    info['peakTest'] = float(test)
    if not test > STRONG_PEAK:
        info['why'] = 'its peak gains %.3g in deviance over the background, not more than %g' % (test, STRONG_PEAK)
        return gaussian
    full = dict(defaults((SKEWED,)), **{n: v for n, v in settings.items() if n in parameterNames((SKEWED,))})
    x = _ordered(scan, monitor)[0]
    x = x[(x >= (-np.inf if fitFrom is None else fitFrom)) & (x <= (np.inf if fitTo is None else fitTo))]
    # each part is sampled (not narrower than half a step: a spike on one point) and told apart from the background
    # (not wider than the fit range over SHORT_SCAN): else the Function of the pair is not fixed by the counts
    narrow, wide = 0.5 * float(np.median(np.diff(x))), float(x.max() - x.min()) / SHORT_SCAN
    for name in ('sigma', 'sigmaB'):
        lo, hi = full[name].get('min'), full[name].get('max')
        full[name] = dict(full[name], min=narrow if lo is None else max(lo, narrow),
                          max=wide if hi is None else min(hi, wide))
    pair = _fitOnce(scan, monitor, fitFrom, fitTo, full, (SKEWED,), weights, starts=_skewedStarts(gaussian))
    if not pair.success:
        info['why'] = 'the skewed peak could not be fitted (%s)' % pair.message
        return gaussian
    info['gain'] = float(gaussian.deviance - pair.deviance)
    share = pair.values['share']
    if pair.warnings:
        info['why'] = 'the skewed peak is not to be trusted (%s)' % '; '.join(pair.warnings)
    elif not 1e-3 < share < 1.0 - 1e-3:
        info['why'] = 'one of its two parts vanished (share %.3g)' % share
    elif not np.all(np.isfinite(pair.covariance)):
        info['why'] = 'the errors of the skewed peak cannot be had (its parameters are not all fixed by the counts)'
    elif not info['gain'] > SKEW_GAIN:
        info['why'] = 'it gains %.3g in deviance over the Gaussian, not more than %g' % (info['gain'], SKEW_GAIN)
    else:
        info['maxima'] = maxima(pair.values)
        if info['maxima'] > 1:
            found, kVectors, window, why = neighboursIn(scan, fitFrom, fitTo, **(neighbours or {}))
            info.update(neighbours=found, kVectors=kVectors, window=window)
            if why:
                info['why'] = 'it has two maxima, and %s to rule out another reflection in the scan' % why
            elif found:
                info['why'] = 'it has two maxima, and %s lie%s in the scan too: two reflections are not merged' % (
                    ', '.join(hklWords(h) for h in found), 's' if len(found) == 1 else '')
        if not info['why']:
            if info['maxima'] > 1:
                info['second'] = secondMaximum(pair.values)
            info['used'], info['gaussian'] = True, gaussian
            pair.skewed, pair.widthModel = info, gaussian.widthModel
            return pair
    return gaussian


def _markBroad(scan, monitor, fitFrom, fitTo, fit, weights):
    """Test a fit of one Gaussian with a peak for a broad component under it (_broadPair); set fit.broadUnder when
    the pair is kept."""
    if not fit.success or fit.warnings:
        return
    if fit.widthModel and fit.widthModel['choice'] == 'no peak':
        return
    if not fit.widthModel and not fit.values['amplitude'] > BROAD_SIGNIFICANCE * fit.errors.get('amplitude', np.inf):
        return
    if not _broadHint(scan, monitor, fit) > BROAD_HINT:
        return
    pair, info = _broadPair(scan, monitor, fitFrom, fitTo, fit, weights, flag=True)
    if info['used']:
        fit.broadUnder = dict(gain=info['gain'], sigmaB=info['sigmaB'], pair=pair)


def _broadHint(scan, monitor, fit):
    """The quick test of _markBroad: chi2 of the fitted Gaussian's shape (linear in its area and the free background,
    the fixed one taken off) less the lowest chi2 of a narrow and a broad template: the narrow one 0.1-1 of the
    Gaussian's sigma (half a step at least) at its centre or at the highest point, the broad one 3-12 times wider (not
    wider than the range over BROAD_SPAN) at the Gaussian's centre or 0.6 of its own sigma beside it; the variance of
    each point that of the fitted curve."""
    x, counts, errors, scale = _ordered(scan, monitor)
    inside = (x >= fit.fitFrom) & (x <= fit.fitTo)
    x, y, scale = x[inside], counts[inside], scale[inside]
    v = fit.values
    w = 1.0 / np.sqrt(np.maximum(evaluate(v, fit.peaks, x) * scale, scale ** 2))
    columns, fixed = [], np.zeros_like(x)
    for name, basis in (('slope', x), ('intercept', np.ones_like(x))):
        if name in fit.varied:
            columns.append(basis)
        else:
            fixed = fixed + v[name] * basis
    r = (y - fixed) * w
    shape = lambda sigma, centre: np.exp(-0.5 * ((x - centre) / sigma) ** 2) / (sigma * ROOT_2PI)

    def chi2(design):
        a = np.column_stack(design) * w[:, None]
        return float(np.sum((r - a @ np.linalg.lstsq(a, r, rcond=None)[0]) ** 2))
    s, c = v['sigma'], v['centre']
    span, step = float(x.max() - x.min()), float(np.median(np.diff(x)))
    top = float(x[np.argmax(y - fixed)])
    best = np.inf
    for narrow in sorted({max(f * s, 0.5 * step) for f in (0.1, 0.2, 0.35, 0.5, 0.7, 1.0)}):
        for k in (3, 5, 8, 12):
            if k * narrow > span / BROAD_SPAN:
                continue
            for at in sorted({c, top}):
                for m in (-0.6, 0.0, 0.6):
                    best = min(best, chi2(columns + [shape(narrow, at), shape(k * narrow, c + m * k * narrow)]))
    return chi2(columns + [shape(s, c)]) - best if np.isfinite(best) else 0.0


def _fitNarrowBroad(scan, monitor, fitFrom, fitTo, settings, weights, width):
    """fitScan of a narrow peak on a broad hump: the Gaussian first (with the width model when given), then the pair
    from starts about it (_broadPair); the pair where it is kept, else the Gaussian. Either has `broad`: dict(used,
    gain, why, sigmaB, and gaussian when used)."""
    settings = settings or {}
    gaussianNames = parameterNames(('Gaussian',))
    gaussian = _fitScan(scan, monitor, fitFrom, fitTo, {n: v for n, v in settings.items() if n in gaussianNames},
                        ('Gaussian',), weights, width)
    info = dict(used=False, gain=None, why='', sigmaB=None)
    if not gaussian.success:
        info['why'] = 'the Gaussian fit failed'
    elif gaussian.widthModel and gaussian.widthModel['choice'] == 'no peak':
        info['why'] = 'there is no peak'
    else:
        pair, info = _broadPair(scan, monitor, fitFrom, fitTo, gaussian, weights, settings)
        if info['used']:
            pair.broad = dict(info, gaussian=gaussian)
            return pair
    gaussian.broad = info
    return gaussian


def _broadPair(scan, monitor, fitFrom, fitTo, gaussian, weights, settings=None, flag=False):
    """(pair, info): a narrow + broad peak fitted from starts about a fitted Gaussian (its background as that fit's;
    the narrow sigma between half a step and the fit range over SHORT_SCAN), and whether it is kept: dict(used, gain
    (over the best of the Gaussian, one free Gaussian and one pseudo-Voigt), why (when not kept), sigmaB (of the broad
    part), and sloped (the gain over one Gaussian on a sloped background, when not above BROAD_GAIN: the flag is then
    not raised; a pair asked for is kept and says so)). Kept when both parts are clearly there, the broad one wider
    than BROAD_RATIO x (1 + BROAD_AT_LEAST) the narrow one and not wider than the range over BROAD_SPAN, and the gain
    is above BROAD_GAIN. For the flag (flag): only the starts BROAD_FLAG_STARTS, and the free Gaussian fitted only when the gain over the Gaussian passes."""
    info = dict(used=False, gain=None, why='', sigmaB=None)
    x = _ordered(scan, monitor)[0]
    x = x[(x >= (-np.inf if fitFrom is None else fitFrom)) & (x <= (np.inf if fitTo is None else fitTo))]
    if len(x) < 8:
        info['why'] = 'too few points for two peaks'
        return None, info
    span, step = float(x.max() - x.min()), float(np.median(np.diff(x)))
    names = parameterNames((NARROW_BROAD,))
    full = dict(defaults((NARROW_BROAD,)), **{n: v for n, v in (settings or {}).items() if n in names})
    for name in ('slope', 'intercept'):
        full[name] = dict(gaussian.settings[name])
    lo, hi = full['sigma'].get('min'), full['sigma'].get('max')
    full['sigma'] = dict(full['sigma'], min=0.5 * step if lo is None else max(lo, 0.5 * step),
                         max=span / SHORT_SCAN if hi is None else min(hi, span / SHORT_SCAN))
    v = gaussian.values
    area, sigma = max(v['amplitude'], 1e-12), min(max(v['sigma'], 0.5 * step), 0.99 * span / SHORT_SCAN)
    starts = [dict(v, amplitude=share * area, sigma=narrow, broad=(1.0 - share) * area, centreB=v['centre'],
                   ratio=ratio)
              for narrow, ratio, share in ((sigma, 4.0, 0.5), (sigma, 8.0, 0.5), (max(sigma / 3.0, 0.5 * step), 4.0, 0.3),
                                           (max(sigma / 4.0, 0.5 * step), 4.0, 0.2))]
    if flag:
        starts = [starts[i] for i in BROAD_FLAG_STARTS]
    pair = _fitOnce(scan, monitor, fitFrom, fitTo, full, (NARROW_BROAD,), weights, starts=starts)
    if not pair.success:
        info['why'] = 'the pair could not be fitted (%s)' % pair.message
        return pair, info
    base = gaussian.deviance
    if gaussian.widthModel and not (flag and not base - pair.deviance > BROAD_GAIN):
        free = _fitOnce(scan, monitor, fitFrom, fitTo, dict(gaussian.settings, sigma=dict(defaults()['sigma'])),
                        ('Gaussian',), weights)
        if free.success:
            base = min(base, free.deviance)
    p, e = pair.values, pair.errors
    info['gain'] = float(base - pair.deviance)
    info['sigmaB'] = float(p['ratio'] * p['sigma'])
    if p['ratio'] <= BROAD_RATIO * (1.0 + BROAD_AT_LEAST):
        info['why'] = ('its broad part is at the least width (%g times the narrow one): the peak\'s own shape (a '
                       'shoulder or tails), not a broad component' % BROAD_RATIO)
    elif pair.warnings:
        info['why'] = 'the pair is not to be trusted (%s)' % '; '.join(pair.warnings)
    elif not np.all(np.isfinite(pair.covariance)):
        info['why'] = 'the errors of the pair cannot be had (its parameters are not all fixed by the counts)'
    elif not (p['amplitude'] > BROAD_SIGNIFICANCE * e['amplitude'] and p['broad'] > BROAD_SIGNIFICANCE * e['broad']):
        info['why'] = 'one of its two parts is not clearly there (narrow %.3g +- %.3g, broad %.3g +- %.3g)' % (
            p['amplitude'], e['amplitude'], p['broad'], e['broad'])
    elif info['sigmaB'] > span / BROAD_SPAN:
        info['why'] = ('its broad part (sigma %.3g) is wider than the fit range over %g: it cannot be told from the '
                       'background' % (info['sigmaB'], BROAD_SPAN))
    elif min(p['centreB'] - x.min(), x.max() - p['centreB']) <= 1e-3 * span:
        info['why'] = 'its broad part is centred at an end of the fit range'
    elif not info['gain'] > BROAD_GAIN:
        info['why'] = 'it gains %.3g in deviance over one Gaussian, not more than %g' % (info['gain'], BROAD_GAIN)
    else:
        voigt = _fitOnce(scan, monitor, fitFrom, fitTo, dict(defaults(('pseudo-Voigt',)), slope=dict(
            gaussian.settings['slope']), intercept=dict(gaussian.settings['intercept'])), ('pseudo-Voigt',), weights,
            starts=[dict(v, sigma=v['sigma'] * np.sqrt(2.0 * np.log(2.0)), fraction=f) for f in (0.2, 0.6)])
        if voigt.success and voigt.deviance < base:
            info['gain'] = float(voigt.deviance - pair.deviance)
        if not info['gain'] > BROAD_GAIN:
            info['why'] = ('one pseudo-Voigt fits about as well (the pair gains %.3g over it, not more than %g): the '
                           'tails of the peak, not a broad component' % (info['gain'], BROAD_GAIN))
        else:
            info['used'] = True
            sloped = _fitOnce(scan, monitor, fitFrom, fitTo, dict(defaults(), slope=dict(DEFAULTS['slope'], value=None,
                              vary=True), intercept=dict(DEFAULTS['intercept'], min=None)), ('Gaussian',), weights)
            over = float(sloped.deviance - pair.deviance) if sloped.success else np.inf
            if not over > BROAD_GAIN:
                info['sloped'] = over
                if flag:
                    info['used'] = False
                    info['why'] = ('one Gaussian on a sloped background fits about as well (the pair gains %.3g over '
                                   'it, not more than %g): a background that is not flat, not a broad component'
                                   % (over, BROAD_GAIN))
    return pair, info


def broadAskedText(fit):
    """What became of narrow + broad asked for, in a line."""
    b = fit.broad
    if not b['used']:
        return 'narrow + broad asked, fitted as one Gaussian: %s' % b['why']
    v, e = fit.values, fit.errors
    return ('narrow + broad: the intensity is the narrow part; the broad part has area %.6g +- %.3g (per monitor %g), '
            'sigma %.4g, centre %.4g; the pair gains %.3g in deviance over one Gaussian'
            % (v['broad'], e['broad'], fit.monitor, b['sigmaB'], v['centreB'], b['gain']) +
            ('; %s (the pair gains %.3g over it)' % (SLOPED_TEXT, b['sloped']) if 'sloped' in b else ''))


def secondMaximum(v, s=''):
    """dict(share, offset) of the weaker part of a skewed peak (the second part when both are alike): its share of the
    area, and its centre less that of the stronger part (in x: degrees of omega)."""
    share, shift = float(v['share' + s]), float(v['shift' + s])
    if share <= 0.5:
        return dict(share=share, offset=shift)
    return dict(share=1.0 - share, offset=-shift)


def secondMaximumText(second):
    return ('second maximum (second grain or twin?): %.1f %% of the area, %+.3f deg in omega from the first, added to '
            'it' % (100.0 * second['share'], second['offset']))


def maxima(v, s=''):
    """The number of maxima of a skewed peak of the values v: of its shape on a fine grid."""
    wide = max(abs(v['sigma' + s]), abs(v['sigmaB' + s]), 1e-15)
    reach = 8.0 * wide + abs(v['shift' + s])
    x = np.linspace(v['centre' + s] - reach, v['centre' + s] + reach, 20001)
    y = peakShape(SKEWED, x, v, s)
    return int(np.sum((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])))


def hklWords(hkl):
    return '(%s)' % ' '.join(('%d' % v) if abs(v - round(v)) < WHOLE else ('%.3f' % v) for v in hkl)


def fileKVectors(source):
    """The k-vectors of a file: its hkl that are not whole, less the nearest whole hkl (k and -k once)."""
    found = []
    for scan in getattr(source, 'scans', ()):
        hkl = np.asarray(scan.hkl, dtype=float)
        if not np.all(np.isfinite(hkl)):
            continue
        k = hkl - np.round(hkl)
        if np.max(np.abs(k)) < WHOLE or any(np.allclose(k, f, atol=WHOLE) or np.allclose(k, -f, atol=WHOLE)
                                             for f in found):
            continue
        found.append(k)
    return found


def neighboursIn(scan, fitFrom=None, fitTo=None, window=None, kVectors=None):
    """(found, kVectors, window, why): the hkl of the reflections other than the scan's own that lie in an omega scan
    (NEIGHBOUR_WINDOW, with window in degrees instead when given): every lattice point (centring P) near it and its
    satellites +-k of kVectors (None or none: those of the file, fileKVectors). why: what is missing to look ('' when
    nothing is). A reflection is in the scan when the detector sees it at an omega inside the fit range, the detector
    (gamma, or 2theta) within window of where the scan has it at that omega (o2t moves it) and nu within window of the
    scan's. Its angles are those of normal beam (cclList.normalBeam) of the UB turned by chi and phi of the scan."""
    window = NEIGHBOUR_WINDOW if window is None else float(window)
    source = scan.source
    kVectors = [np.asarray(k, dtype=float) for k in (kVectors or ())] or fileKVectors(source)
    kVectors = [k for k in kVectors if np.any(k)]
    ubProblem = getattr(source, 'ubProblem', None)
    why = ubProblem() if ubProblem else 'the file has no UB'
    if not why:
        why = cclPlane.problem(scan)
    own = np.asarray(scan.hkl, dtype=float)
    if not why and not np.all(np.isfinite(own)):
        why = 'the hkl of the scan is not known'
    if not why and scan.motor not in cclRead.OMEGA_MOTORS:
        why = 'it is not a scan of omega'
    if why:
        return [], kVectors, window, why
    a = cclPlane.pointAngles(scan)
    keep = (scan.x >= (-np.inf if fitFrom is None else fitFrom)) & (scan.x <= (np.inf if fitTo is None else fitTo))
    order = np.argsort(a['omega'][keep])
    omega, detector, nu = (a[n][keep][order] for n in ('omega', 'gamma', 'nu'))
    chi, phi = float(np.median(a['chi'])), float(np.median(a['phi']))
    c, s = np.cos(np.radians(chi)), np.sin(np.radians(chi))
    turnChi = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    turnPhi = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    ub = turnChi @ turnPhi @ np.asarray(source.UB, dtype=float)     # Rz(omega) Q = Ry(chi) Rz(-phi) UB h
    wavelength = float(source.wavelength)
    # the lattice points as far as the scan reaches: its turn in omega and the window, at the length of its Q
    reach = (np.linalg.norm(ub @ own) + 2.0 / wavelength) * np.radians(omega.max() - omega.min() + 2.0 * window)
    lengths = np.linalg.norm(np.linalg.inv(np.asarray(source.UB, dtype=float)), axis=1)   # |a|, |b|, |c| (AA)
    spans = [np.arange(-n, n + 1) for n in (np.ceil(reach * lengths).astype(int) + 1)]
    grid = np.stack(np.meshgrid(*spans, indexing='ij'), -1).reshape(-1, 3) + np.round(own)
    hkl = np.vstack([grid] + [grid + sign * k for k in kVectors for sign in (1.0, -1.0)])
    hkl = hkl[np.max(np.abs(hkl - own), axis=1) > WHOLE]
    hkl = hkl[np.any(np.abs(hkl) > WHOLE, axis=1)]
    g, om, n = cclList.normalBeam(ub, wavelength, hkl).T
    middle = 0.5 * (omega.min() + omega.max())
    om = om + 360.0 * np.round((middle - om) / 360.0)
    with np.errstate(invalid='ignore'):
        inside = np.isfinite(g) & (om >= omega.min()) & (om <= omega.max())
    there = np.flatnonzero(inside)
    seen = (np.abs(g[there] - np.interp(om[there], omega, detector)) <= window) & \
        (np.abs(n[there] - np.interp(om[there], omega, nu)) <= window)
    found = hkl[there[seen]]
    if len(found):
        _, first = np.unique(np.round(found, 6), axis=0, return_index=True)
        found = found[np.sort(first)]
    return [h for h in found], kVectors, window, ''


def skewedText(info):
    """In words: what a skewed peak asked for became."""
    if info['used']:
        text = ('skewed peak: it gains %.3g in deviance over the Gaussian (more than %g); the peak test %.3g (more than '
                '%g)' % (info['gain'], SKEW_GAIN, info['peakTest'], STRONG_PEAK))
        if (info.get('maxima') or 0) > 1:
            text += ('; two maxima, one reflection of their summed area: no other reflection in the scan (within %g '
                     'degrees; %s)' % (info['window'], kText(info['kVectors'])))
        if info.get('second'):
            text += '; ' + secondMaximumText(info['second'])
        return text
    return 'skewed peak asked, fitted as a Gaussian: %s' % info['why']


def kText(kVectors):
    if not kVectors:
        return 'lattice points only, no k-vector'
    return 'k ' + ', '.join(' '.join('%.4g' % v for v in k) for k in kVectors)


def _widthFlags(scan, monitor, fit, sigma, free, atHigh, s, peak=True):
    """dict(flags, spanSigmas, modelSpan, endRise) of a fit with the width model (s its sigma): 'shortScan' when its
    fit range is shorter than SHORT_SCAN times sigma (or a free fit's, without warnings, when wider) or endRise is above
    END_RISE (inf: never); 'widthAtLimit' when its sigma is held at the upper limit;
    'noRoomForBroad' when the fit range is shorter than NO_ROOM_FOR_BROAD times s; 'nearEnd' when there is a peak
    (`peak`) and its centre is closer to an end of the fit range than NEAR_END times sigma (the one 'shortScan' takes),
    and the scan is not short (a fit range shorter than SHORT_SCAN = 2 NEAR_END sigma has every centre that near an
    end)."""
    if free is not None and free.success and not free.warnings:
        sigma = max(sigma, free.values['sigma'])
    spanSigmas = (fit.fitTo - fit.fitFrom) / sigma
    rise = endRise(scan, monitor, fit.fitFrom, fit.fitTo)
    modelSpan = (fit.fitTo - fit.fitFrom) / s
    near = peak and min(fit.values['centre'] - fit.fitFrom, fit.fitTo - fit.values['centre']) < NEAR_END * sigma
    short = spanSigmas < SHORT_SCAN or rise > END_RISE
    flags = (('shortScan',) if short else ()) + \
        (('widthAtLimit',) if atHigh else ()) + (('noRoomForBroad',) if modelSpan < NO_ROOM_FOR_BROAD else ()) + \
        (('nearEnd',) if near and not short else ())
    return dict(flags=flags, spanSigmas=float(spanSigmas), modelSpan=float(modelSpan), endRise=float(rise),
                span=float(fit.fitTo - fit.fitFrom))


def nearEnd(fit):
    """Whether the peak of a fit sits near an end of its fit range: with the width model, its flag 'nearEnd'; without,
    the same rule on the peak's own sigma (one Gaussian fitted: the centre closer than NEAR_END sigma to an end of a
    fit range of at least SHORT_SCAN sigma)."""
    if fit is None or not fit.success:
        return False
    if fit.widthModel:
        return 'nearEnd' in fit.widthModel.get('flags', ())
    if tuple(fit.peaks) != ('Gaussian',) or not fit.values.get('sigma', 0) > 0:
        return False
    sigma, centre = fit.values['sigma'], fit.values['centre']
    return bool(fit.fitTo - fit.fitFrom >= SHORT_SCAN * sigma and
                min(centre - fit.fitFrom, fit.fitTo - centre) < NEAR_END * sigma)


def endRise(scan, monitor=cclRead.MONITOR, fitFrom=None, fitTo=None):
    """How clearly the counts rise inwards at both ends of a scan, with no fit of a peak: the slope of a straight line
    through the outer END_POINTS of the points at each end (at least 3; Poisson weights, a count of at least 1), towards
    the middle, in its standard errors; the smaller of the two. A flat or sloping background gives about 0 or less at
    one end; a peak broader than the scan, more at both. Not a number for fewer than 8 points."""
    x, counts, _, perCount = _ordered(scan, monitor)
    inside = (x >= (-np.inf if fitFrom is None else fitFrom)) & (x <= (np.inf if fitTo is None else fitTo))
    x, counts, perCount = x[inside], counts[inside], perCount[inside]
    if len(x) < 8:
        return np.nan
    m = max(3, int(np.ceil(END_POINTS * len(x))))
    z = []
    for part, inwards in ((slice(0, m), 1.0), (slice(len(x) - m, None), -1.0)):
        xx, cc, pc = x[part], counts[part], perCount[part]
        w = 1.0 / (pc * pc * np.maximum(cc / pc, 1.0))
        xm = np.sum(w * xx) / np.sum(w)
        sxx = np.sum(w * (xx - xm) ** 2)
        if not sxx > 0:
            return np.nan
        slope = np.sum(w * (xx - xm) * (cc - np.sum(w * cc) / np.sum(w))) / sxx
        z.append(inwards * slope * np.sqrt(sxx))
    return float(min(z))


def badFitText(fit):
    """Why a fit is flagged badFit, in a line."""
    return ('bad fit: chi2 %.4g for %d degrees of freedom (reduced %.3g), p %.2g below %g: the model does not fit '
            'the counts within their counting errors; the errors given are the counting errors, not scaled up' % (
                fit.chi2, fit.points - len(fit.varied), fit.reducedChi2, fit.pValue, BAD_FIT_P))


def widthText(w):
    """What the width model did, in a line."""
    by = (' (by direction, psi %.1f deg)' % w['byDirection']) if w.get('byDirection') is not None else ''
    head = ('width model: sigma %.4g%s; ' % (w['sigma'], by) if w.get('held') else
            'width model: sigma %.4g%s, kept between %.4g and %.4g; ' % (w['sigma'], by, w['low'], w['high']))
    tail = ''.join('; ' + FLAG_TEXT[f] for f in w.get('flags', ()))
    return _widthChoiceText(w, head) + tail


#: the flags of the width model, in words
FLAG_TEXT = {'shortScan': 'short scan: the fit range is shorter than %g peak sigma, so the peak and the background '
                          'cannot be told apart' % SHORT_SCAN,
             'widthAtLimit': 'sigma held at the upper limit of the width model: a broader peak loses intensity',
             'noRoomForBroad': 'the fit range is shorter than %g model sigma: a peak up to 3 times the model width '
                               'cannot be measured there without loss' % NO_ROOM_FOR_BROAD,
             'nearEnd': 'near an end: the peak centre is closer than %g peak sigma to an end of the fit range, so '
                        'part of the peak may lie outside it' % NEAR_END}


def broadText():
    """In words: what a scan shorter than NO_ROOM_FOR_BROAD model sigma cannot measure, with BROAD_BIAS."""
    rows = '; '.join('%gx: %s' % (f, ', '.join('%d sigma %+.1f / %+.1f' % (t, *b) for t, b in sorted(v.items())))
                     for f, v in sorted(BROAD_BIAS.items()))
    return ('a scan shorter than %g model sigma cannot measure a peak up to 3 times the width of the formula without '
            'loss (a scan of 4 fitted sigma is the limit for a peak of the width fitted); median bias of such scans in '
            'ideal sigma (Function / Area), by width and strength of the peak, from peaks injected into omega scans of '
            "ZEBRA: %s. Many of ZEBRA's usual omega scans are of that kind: scans of at least %g model sigma would "
            'make broad peaks measurable. The errors are the counting errors, no longer scaled by sqrt(chi2 / (N - p)) '
            '(the weights as pyzebra keep that scaling). From the same tests: on scans of noise alone, Function comes '
            'out above 3 of its own errors in 0.29 %% of scans (below -3 in 0.11 %%; Area 0.15 %% each), against '
            '0.13 %% for a normal error; of weak peaks (5 ideal sigma) in scans not flagged short, Area misses by more '
            'than 5 ideal sigma in 1.6-1.7 %% of scans (Function 0.5-1.1 %%) against a target of 1.5 %%, because on '
            'these short scans the background, fitted from few points, spreads Area to 1.6-1.7 ideal sigma (robust; '
            'its own error says 1.4-1.6), with misses of both signs. Strong peaks are often flagged bad fit: on '
            'ZEBRA omega scans 35 %% of peaks above 10 sigma and all above 100 sigma, with the fitted width as the '
            'formula gives (median 1.01 of it); the Gaussian misses their counts across the peak, the flanks lying '
            'below it, by more than the counting errors (reduced chi2 median 4), so their errors are too small by about the square '
            'root of the reduced chi2, and the flag says so' % (NO_ROOM_FOR_BROAD, rows, NO_ROOM_FOR_BROAD))


def _widthChoiceText(w, head):
    if w['choice'] == 'no peak':
        return head + ('no peak (the peak gains %.3g in deviance, not more than %g): a Gaussian of the model sigma at the '
                       'middle of the fit range, of either sign' % (w['peakTest'], PEAK_CUT))
    if w['choice'] == 'free':
        return head + 'the peak is fitted free: it gains %.3g in deviance over one at the limit' % w['tension']
    if w.get('held') and w['choice'] != 'no peak':
        return head + ('the fit range is shorter than %g model sigma: sigma held at the model value (no box; free only '
                       'when clearly narrower); the peak gains %.3g in deviance over the background alone'
                       % (SHORT_SCAN, w['peakTest']))
    if w['tension'] is not None and w.get('freeSigma') is not None and w['freeSigma'] * SHORT_SCAN > w.get('span', np.inf):
        return head + ('sigma at the limit; free it would be %.4g, wider than the fit range holds (%g of it), so the '
                       'peak would take the background in' % (w['freeSigma'], SHORT_SCAN))
    if w['tension'] is not None:
        return head + 'sigma at the limit; free it would gain %.3g in deviance, too little (or warned)' % w['tension']
    return head + 'the peak gains %.3g in deviance over the background alone' % w['peakTest']


def strongWidths(scans, fits, monitor=cclRead.MONITOR, mode='nb'):
    """(nu, gamma, sigma) of the strong peaks among fitted scans, for pointWidth.refit: normal-beam omega scans of 10 or
    more points whose fit has no warning and an Area above 10 of its counted error, and whose sigma is the peak's own
    (no width model, fitted free, or inside the limits of the model) and measured: a fit range of at least SHORT_SCAN
    of it (a width the range cannot hold is not measured, as for the short-scan rule of fitScan). mode 'bi': the
    bisecting omega scans instead, for pointWidth.refitBisecting, with nu 0 and gamma their two-theta (as the model
    has them)."""
    nu, gamma, sigma = [], [], []
    for scan, fit in _strongPeaks(scans, fits, monitor, mode):
        nu.append(scan.angles['nu'] if mode == 'nb' else 0.0)
        gamma.append(scan.angles['gamma'] if mode == 'nb' else scan.angles.get('twoTheta', np.nan))
        sigma.append(fit.values['sigma'])
    return np.array(nu), np.array(gamma), np.array(sigma)


def strongDirections(scans, fits, monitor, direction):
    """(psi in radians, sigma) of the strong peaks among fitted scans, normal beam and bisecting (as strongWidths takes
    them), for pointWidth.refitDirection: psi the angle of Q to the direction, for scans of a file with a UB."""
    psi, sigma = [], []
    for mode in ('nb', 'bi'):
        for scan, fit in _strongPeaks(scans, fits, monitor, mode):
            UB = getattr(scan.source, 'UB', None)
            angle = np.nan if UB is None else pointWidth.angleToDirection(UB, scan.hkl, direction)
            if np.isfinite(angle):
                psi.append(angle)
                sigma.append(fit.values['sigma'])
    return np.array(psi), np.array(sigma)


def _strongPeaks(scans, fits, monitor, mode):
    """(scan, fit) of the strong peaks of strongWidths, of mode 'nb' or 'bi'."""
    for scan, fit in zip(scans, fits):
        if fit is not None and fit.skewed and fit.skewed['used']:
            fit = fit.skewed['gaussian']         # a skewed peak: the width of the Gaussian it was fitted about
        if fit is None or not fit.success or fit.warnings or tuple(fit.peaks) != ('Gaussian',):
            continue
        if scan.mode != mode or scan.motor not in WIDTH_MOTORS or scan.points < 10 or 'sigma' not in fit.varied:
            continue
        w = fit.widthModel
        if w and (w['choice'] == 'no peak' or (w['choice'] == 'model' and not
                                                w['low'] * 1.001 < fit.values['sigma'] < w['high'] * 0.999)):
            continue
        if fit.fitTo - fit.fitFrom < SHORT_SCAN * fit.values['sigma']:
            continue
        area, error = intensity(scan, fit, 'Area', False, 'counted', monitor)
        if np.isfinite(area) and np.isfinite(error) and area > 10 * error:
            yield scan, fit


def _backgroundDeviance(scan, monitor, fit):
    """The Poisson deviance of the background of a fit alone, over its fit range (when nothing of it is fitted)."""
    x, counts, _, scale = _ordered(scan, monitor)
    inside = (x >= fit.fitFrom) & (x <= fit.fitTo)
    return _deviance(fit.background(x[inside]), counts[inside], scale[inside])


def _fitOnce(scan, monitor, fitFrom, fitTo, settings, peaks, weights, starts=None):
    """fitScan without the width model; from these starts (dicts of every parameter) instead of _guesses when given."""
    weights = WEIGHT if weights is None else weights
    if weights not in WEIGHTS:
        raise ValueError('the weights are %s, not %r' % (' or '.join(WEIGHTS), weights))
    peaks = tuple(peaks)
    names = parameterNames(peaks)
    settings = dict(defaults(peaks), **{n: s for n, s in (settings or {}).items() if n in names})
    x, counts, errors, scale = _ordered(scan, monitor)
    inside = (x >= (-np.inf if fitFrom is None else fitFrom)) & (x <= (np.inf if fitTo is None else fitTo))
    fit = ScanFit()
    fit.peaks, fit.settings, fit.requested, fit.weights = peaks, settings, (fitFrom, fitTo), weights
    fit.monitor, fit.points, fit.success = float(monitor), int(np.count_nonzero(inside)), False
    fit.quantity = scan.quantity()[0]
    fit.fitFrom = x[inside].min() if fit.points else fitFrom
    fit.fitTo = x[inside].max() if fit.points else fitTo
    ends = settings['intercept'].get('ends')
    if ends:
        # the background from the end points: the mean of the counts of `ends` points at each end of the scan, fixed
        if len(x) < 2 * ends + 1:
            fit.message = '%d points: too few for %d at each end and a peak between them' % (len(x), ends)
            return fit
        fit.ends = int(ends)
        fit.level = float(np.mean(np.r_[counts[:ends], counts[-ends:]]))
        fit.levelError = float(np.sqrt(np.sum(np.r_[errors[:ends], errors[-ends:]] ** 2)) / (2 * ends))
        settings = dict(settings, slope=dict(settings['slope'], value=0.0, vary=False),
                        intercept=dict(settings['intercept'], value=fit.level, vary=False))
    varied = [n for n in names if settings[n]['vary']]
    fit.varied = varied
    if not varied:
        fit.message = 'nothing to fit: every parameter is fixed (tick "vary" for one or more in Settings)'
        return fit
    if fit.points <= len(varied):
        fit.message = '%d points in the fit range for %d parameters' % (fit.points, len(varied))
        return fit
    whole = x
    x, y, e, scale = x[inside], counts[inside], errors[inside], scale[inside]
    if x.max() <= x.min():
        fit.message = 'the scanned motor did not move (every point at %g): nothing to fit' % x[0]
        return fit
    bounds = {name: _bounds(settings, name, x) for name in names}
    best, failure = None, ''
    guesses = _guesses(x, y, peaks) if starts is None else [dict(g) for g in starts]
    if starts is None and settings['slope']['value'] is not None and settings['intercept']['value'] is None:
        # the slope is set (0 by default), so a start through the guessed line at x = 0 is far off at omega 91: the
        # fit also starts with the background at the level of that line in the middle of the scan (first, so that it
        # wins a tie), and keeps the lowest of all
        middle, level = 0.5 * (x.min() + x.max()), float(settings['slope']['value'])
        guesses = [dict(g, intercept=g['intercept'] + (g['slope'] - level) * middle) for g in guesses] + guesses
    for guess in guesses:
        start = {}
        for name in names:
            value = settings[name]['value']
            start[name] = guess[name] if value is None else float(value)
            if name in varied:
                lo, hi = bounds[name]
                span = hi - lo if np.isfinite(hi - lo) else 1.0
                start[name] = min(max(start[name], lo + 1e-6 * span), hi - 1e-6 * span)

        def f(x, *p):
            return evaluate(_tied(dict(start, **dict(zip(varied, p))), settings), peaks, x)

        options = {}
        if peaks == ('Gaussian',):
            def jacobian(x, *p):
                return _derivatives(dict(start, **dict(zip(varied, p))), varied, x)
            options['jac'] = jacobian
        elif peaks == (NARROW_BROAD,):
            def jacobian(x, *p):
                return _pairDerivatives(dict(start, **dict(zip(varied, p))), varied, x)
            options['jac'] = jacobian

        def leastSquares(p0, sigma):
            return curve_fit(f, x, y, p0=p0, sigma=sigma, absolute_sigma=weights != 'as pyzebra',
                             bounds=([bounds[n][0] for n in varied], [bounds[n][1] for n in varied]),
                             maxfev=MAX_EVALUATIONS, **options)

        sigma, settled = e, True
        try:
            p, cov = leastSquares([start[n] for n in varied], sigma)
            if weights == 'Poisson':
                # the fit again with the errors of the counts of the curve fitted, until they no longer change; when
                # they swing to and fro (a change not half the one before), half of the step is taken
                settled, before = False, np.inf
                for _ in range(REWEIGHTS):
                    new = fitErrors(weights, f(x, *p), e, scale)
                    change = float(np.max(np.abs(new - sigma) / sigma))
                    if change <= SETTLED:
                        settled = True
                        break
                    if change > before / 2.0:
                        new = np.sqrt((sigma * sigma + new * new) / 2.0)
                    sigma, before = new, change
                    p, cov = leastSquares(p, sigma)
        except (RuntimeError, ValueError, TypeError, np.linalg.LinAlgError) as error:
            failure = str(error)
            continue
        values = _tied(dict(start, **dict(zip(varied, p))), settings)
        model = evaluate(values, peaks, x)
        chi2 = float(np.sum(((y - model) / sigma) ** 2))
        least = chi2 if weights == 'as pyzebra' else _deviance(model, y, scale)
        if best is None or least < best[0]:
            best = (least, chi2, values, cov, settled, sigma)
    if best is None:
        fit.message = failure
        return fit
    _, fit.chi2, fit.values, cov, settled, sigma = best
    fit.deviance = _deviance(evaluate(fit.values, peaks, x), y, scale)
    if fit.ends and np.all(np.isfinite(cov)):
        # the level is the mean of the end points, fixed in the fit: its error moves the fitted parameters by
        # dp/dL = -(J^T W J)^-1 J^T W 1 (the model rises by 1 with it), which the covariance of the fit does not hold
        fit.varied = varied
        J = fit.jacobian(x) / sigma[:, None]
        dp = -np.linalg.pinv(J.T @ J) @ J.T @ (1.0 / sigma)
        cov = cov + fit.levelError ** 2 * np.outer(dp, dp)
    sd = np.sqrt(np.diag(cov)) if np.all(np.isfinite(cov)) else np.full(len(varied), np.nan)
    fit.errors = dict({n: 0.0 for n in names}, **dict(zip(varied, sd)))
    if fit.ends:
        fit.errors['intercept'] = fit.levelError
    fit.covariance = cov
    fit.reducedChi2 = fit.chi2 / (fit.points - len(varied))
    fit.pValue = float(_chi2Distribution.sf(fit.chi2, fit.points - len(varied)))
    fit.badFit = bool(fit.pValue < BAD_FIT_P)
    fit.success, fit.message = True, ''
    fit.warnings = _degenerate(fit, x, bounds)
    if not settled:
        fit.warnings.append('the Poisson weights still changed after %d fits: the fit may not be the most likely one'
                            % REWEIGHTS)
    if fit.ends and not fit.warnings:      # a peak fit not to be trusted (no peak: at the edge) says nothing of this
        fit.endShare = _endShare(fit, whole)
        if fit.endShare > END_SHARE:
            fit.areaWarnings = ['the peak reaches into the end points: their mean takes about %.0f %% or more of its '
                                'area off Area (widen the scan, or take fewer points at each end)' % (100 * fit.endShare)]
            fit.warnings += fit.areaWarnings
    return fit


def _endShare(fit, x):
    """How much of the fitted area the level from the end points takes off Area: the fitted peaks raise the mean of the
    end points by their mean there, which Area subtracts over the whole scan (the sum of its widths); as a share of the
    sum of the areas of the peaks (0 when that is not positive). The fit sees the raised level, and so a smaller peak:
    for a Gaussian deep in the end points this is about 0.7 of the share the true peak takes."""
    total = sum(fit.values['amplitude' + suffix(i)] for i in range(len(fit.peaks)))
    if not total > 0:
        return 0.0
    raised = float(np.mean(fit.peak(np.r_[x[:fit.ends], x[-fit.ends:]])))
    return float(np.sum(sumWeights(x)) * raised / total)


def _degenerate(fit, x, bounds):
    """What makes a fit not to be trusted: a peak whose width ended at the width of the fit range (it cannot be told
    from the background, which then has no level), or at its least (a spike), or narrower than half the median step
    (a spike between the points: it touches one point at most, whose counts then fix neither its area nor the error
    of it), or whose centre ended at the edge of the fit range (the peak is not inside the scan)."""
    width, said = x.max() - x.min(), []
    step = float(np.median(np.abs(np.diff(x)))) if len(x) > 1 else 0.0
    for i in range(len(fit.peaks)):
        s = suffix(i)
        sigma, centre = 'sigma' + s, 'centre' + s
        peak = 'the peak' if len(fit.peaks) == 1 else 'peak %d' % (i + 1)
        widths = [(sigma, peak)]
        if fit.peaks[i] == SKEWED:           # each of its two parts
            widths = [(sigma, 'the first part of %s' % peak), ('sigmaB' + s, 'the second part of %s' % peak)]
        for name, part in widths:
            lo, hi = bounds[name]
            if fit.settings[name].get('model'):
                lo, hi = 1e-6 * width, width     # the limits of the width model are not a spike nor the fit range
            # a part of a skewed peak is at the upper limit also when within its error of it: the counts do not tell it
            # from a second background
            near = fit.errors.get(name, 0.0) if fit.peaks[i] == SKEWED and np.isfinite(fit.errors.get(name, 0.0)) else 0.0
            if name in fit.varied and fit.values[name] >= hi - max(1e-3 * width, near):
                said.append('%s is as wide as the fit range allows: it cannot be told from the background' % part)
            if name in fit.varied and fit.values[name] <= lo * 1.001:
                said.append('%s is a spike of no width' % part)
            elif name in fit.varied and fit.values[name] < 0.5 * step:
                said.append('%s is narrower than half a step: a spike between the points' % part)
        if centre in fit.varied and min(fit.values[centre] - bounds[centre][0],
                                        bounds[centre][1] - fit.values[centre]) <= 1e-3 * width:
            said.append('the centre of %s is at the edge of the fit range: it is not inside the scan' % peak)
        if centre not in fit.varied and not x.min() <= fit.values[centre] <= x.max():
            said.append('the centre of %s is fixed outside the fit range: it is not inside the scan' % peak)
    return said


def lorentz(scan):
    """The Lorentz factor of a scan: 1 / (|sin gamma| cos nu) in normal beam, 1 / |sin 2theta| in bisecting; inf where
    gamma (2theta) is 0."""
    with np.errstate(divide='ignore', invalid='ignore'):
        if scan.mode == 'nb':
            return lorentzFactor(scan.angles['gamma'], scan.angles['nu'])
        return lorentzFactor(scan.angles['twoTheta'], 0.0)


def _countedError(scan, fit, monitor, weights):
    """The error of 'Area' from the errors of the counts, to first order: the area is the Simpson sum of the counts
    minus the background, which is fitted to the same counts, so each count enters both."""
    x, counts, errors, scale = _ordered(scan, fit.monitor)
    k = monitor / fit.monitor
    derivative = weights.copy()
    if fit.ends:
        # the background is the mean of the end points: each of them enters it, 1 / (2 ends) of the level over the scan
        derivative[:fit.ends] -= np.sum(weights) / (2.0 * fit.ends)
        derivative[-fit.ends:] -= np.sum(weights) / (2.0 * fit.ends)
    inside = (x >= fit.fitFrom) & (x <= fit.fitTo)
    gradient = {'slope': (x[-1] ** 2 - x[0] ** 2) / 2.0, 'intercept': x[-1] - x[0]}
    g = np.array([gradient.get(n, 0.0) for n in fit.varied])
    if NARROW_BROAD in fit.peaks:
        # the broad part is taken off with the background: its integral follows the parameters of the pair too
        g = g + _gradient(fit, lambda v: np.sum(sumWeights(x) * broadPart(v, fit.peaks, x)) if fit.ends else
                          trapezoid(broadPart(v, fit.peaks, x), x=x))
    if np.any(g):
        weighed = fitErrors(fit.weights, fit.total(x[inside]), errors[inside], scale[inside])
        J = fit.jacobian(x[inside]) / weighed[:, None]
        # how the fitted parameters follow each count: (J^T J)^-1 J^T / the error that weighed it in the fit; the
        # pseudo-inverse, so that a peak of no height, whose centre and width follow nothing, does not stop it
        follow = np.linalg.pinv(J.T @ J) @ J.T / weighed
        derivative[inside] -= g @ follow
    return float(k * np.sqrt(np.sum((derivative * errors) ** 2)))


def _gradient(fit, quantity):
    """d quantity(values) / d each varied parameter of a fit, by central differences (ties followed)."""
    g = np.zeros(len(fit.varied))
    for i, name in enumerate(fit.varied):
        h = 1e-6 * max(abs(fit.values[name]), 1e-3)
        up, down = dict(fit.values), dict(fit.values)
        up[name] += h
        down[name] -= h
        g[i] = (quantity(_tied(up, fit.settings)) - quantity(_tied(down, fit.settings))) / (2 * h)
    return g


def broadIntensity(scan, fit, method='Area', lorentzCorrection=True, monitor=None):
    """(I, sigma) of the broad part of a narrow + broad fit that was kept, beside its intensity: its area for
    'Function', its integral over the scan (as Area takes it off) for 'Area'; per `monitor`, Lorentz as intensity.
    (0, 0) when there is none."""
    if not (fit.success and fit.broad and fit.broad.get('used')):
        return 0.0, 0.0
    monitor = fit.monitor if monitor is None else float(monitor)
    k = monitor / fit.monitor
    if method == 'Function':
        quantity = lambda v: sum(v['broad' + suffix(i)] for i, kind in enumerate(fit.peaks) if kind == NARROW_BROAD)
    else:
        x = _ordered(scan, monitor)[0]
        quantity = (lambda v: np.sum(sumWeights(x) * broadPart(v, fit.peaks, x))) if fit.ends else \
            (lambda v: trapezoid(broadPart(v, fit.peaks, x), x=x))
    g = _gradient(fit, quantity)
    value = k * float(quantity(fit.values))
    error = k * float(np.sqrt(max(g @ fit.covariance @ g, 0.0))) if np.all(np.isfinite(fit.covariance)) else np.nan
    if lorentzCorrection:
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = lorentz(scan)
        if not np.isfinite(factor) or factor <= 0:
            return np.nan, np.nan
        value, error = value / factor, error / factor
    return float(value), float(error)


def _functionError(fit, areaError):
    """The error of the sum of the areas of the peaks."""
    amplitudes = ['amplitude' + suffix(i) for i in range(len(fit.peaks))]
    if areaError == 'as pyzebra' or len(amplitudes) == 1:
        return sum(fit.errors[a] for a in amplitudes)
    g = np.array([1.0 if n in amplitudes else 0.0 for n in fit.varied])
    return float(np.sqrt(g @ fit.covariance @ g)) if np.all(np.isfinite(fit.covariance)) else np.nan


def trusted(fit, method):
    """Whether the intensity of a fit is to be trusted: Area above the end points (withoutPeakFit) unless a warning is
    about Area itself (a peak that reaches into the end points); else a fit that succeeded without warnings."""
    if withoutPeakFit(fit, method):
        return not fit.areaWarnings
    return bool(fit.success and not fit.warnings)


def withoutPeakFit(fit, method):
    """Whether the intensity needs nothing of the peak fit: Area above the background from the end points, the sum of
    the counts minus their mean, which no peak parameter enters; it is given when the peak fit failed or is not to be
    trusted (a weak or absent peak)."""
    return method == 'Area' and bool(fit.ends)


def intensity(scan, fit, method='Area', lorentzCorrection=True, areaError=None, monitor=None, rawArea=False):
    """(I, sigma) of a fitted scan per `monitor` (the fit's when None). method 'Function' or 'Area'; areaError
    'counted' or 'as pyzebra' (AREA_ERROR when None). Not a number when the fit failed, unless withoutPeakFit. With
    counted errors, sigma is the counting error and the width part (widthError) in quadrature, and the Area of a scan
    whose width is held is tail-corrected (tailCorrected) unless rawArea; not a number where the scan covers less than
    MIN_COVER of that peak (covered)."""
    value, counting, width = intensityParts(scan, fit, method, lorentzCorrection, areaError, monitor, rawArea)
    return value, (float(np.hypot(counting, width)) if width else counting)


def intensityParts(scan, fit, method='Area', lorentzCorrection=True, areaError=None, monitor=None, rawArea=False):
    """(I, counting sigma, width sigma) of a fitted scan, as intensity: the width part is widthError with counted
    errors, 0 otherwise (and 0 where the width was not held)."""
    tail = tailCorrected(fit, method, areaError, rawArea)
    value, counting = _intensity(scan, fit, method, lorentzCorrection, areaError, monitor, tail)
    width = 0.0
    if (AREA_ERROR if areaError is None else areaError) == 'counted' and np.isfinite(value):
        width = widthError(scan, fit, method, lorentzCorrection, monitor, tail)
    return value, counting, width


def tailCorrected(fit, method='Area', areaError=None, rawArea=False):
    """Whether the Area of this fit is divided by tailShare: a Gaussian held at the model width
    (fit.heldSpread), Area with counted errors, and not rawArea. Such an Area counts only the part of the peak inside
    the scan; Function is the whole Gaussian already, and 'as pyzebra' stays pyzebra's."""
    return (method == 'Area' and not rawArea and (AREA_ERROR if areaError is None else areaError) == 'counted' and
            bool(fit.success and getattr(fit, 'heldSpread', None) and tuple(fit.peaks) == ('Gaussian',)))


def tailShare(scan, fit):
    """The share of the fitted Gaussian (its centre and sigma) inside what Area sums: the scan from its first to its
    last point, half a step further at each end when the background is the mean of the end points (as that sum
    takes the points)."""
    x = np.sort(np.asarray(scan.x, dtype=float))
    lo, hi = x[0], x[-1]
    if fit.ends and len(x) > 1:
        lo, hi = lo - (x[1] - x[0]) / 2.0, hi + (x[-1] - x[-2]) / 2.0
    c, s = fit.values['centre'], fit.values['sigma']
    return float(ndtr((hi - c) / s) - ndtr((lo - c) / s))


def covered(scan, fit):
    """Whether at least MIN_COVER of the model Gaussian lies inside what Area sums (tailShare); a tail-corrected
    Area of a scan that is not covered is not a number."""
    return tailShare(scan, fit) >= MIN_COVER


def widthError(scan, fit, method='Area', lorentzCorrection=True, monitor=None, tail=False):
    """The error of I from the width of a peak held at the model (fit.heldSpread): half the difference of I from the
    fits at the model sigma x (1 - delta) and x (1 + delta), delta the scatter of the widths about the model
    (pointWidth.scatter); |I - I(other)| when one of the two failed; 0 when the width was not held. With tail, each I
    tail-corrected with its own fit's share, whatever that share (the cover is decided on the scan's own fit)."""
    spread = getattr(fit, 'heldSpread', None)
    if not spread:
        return 0.0
    values = [_intensity(scan, f, method, lorentzCorrection, 'as pyzebra', monitor, tail, cover=False)[0]
              for f in spread['fits'] if f.success]
    values = [v for v in values if np.isfinite(v)]
    if len(values) == 2:
        return float(abs(values[1] - values[0]) / 2.0)
    if len(values) == 1:
        return float(abs(values[0] - _intensity(scan, fit, method, lorentzCorrection, 'as pyzebra', monitor, tail,
                                                cover=False)[0]))
    return 0.0


def _intensity(scan, fit, method='Area', lorentzCorrection=True, areaError=None, monitor=None, tail=False, cover=True):
    """(I, counting sigma): intensity without the width part; with tail, an Area divided by tailShare, not a number
    under MIN_COVER when cover (the refits of widthError: cover False)."""
    if method not in METHODS:
        raise ValueError('the intensity is %s, not %r' % (' or '.join(METHODS), method))
    areaError = AREA_ERROR if areaError is None else areaError
    if areaError not in AREA_ERRORS:
        raise ValueError('the error is %s, not %r' % (' or '.join(AREA_ERRORS), areaError))
    if not fit.success and not withoutPeakFit(fit, method):
        return np.nan, np.nan
    monitor = fit.monitor if monitor is None else float(monitor)
    k = monitor / fit.monitor
    if method == 'Function':
        value = k * sum(fit.values['amplitude' + suffix(i)] for i in range(len(fit.peaks)))
        error = k * _functionError(fit, areaError)
    else:
        x, counts, errors, _ = _ordered(scan, monitor)
        broad = broadPart(fit.values, fit.peaks, x) if fit.success else np.zeros(len(x))
        if fit.ends:
            weights = sumWeights(x)
            value = float(np.sum(weights * (counts - k * fit.level - k * broad)))
        else:
            weights = simpsonWeights(x)
            value = simpson(counts, x=x) - trapezoid(k * (fit.background(x) + broad), x=x)
        if areaError == 'as pyzebra':
            error = np.sqrt(abs(value))
        else:
            error = _countedError(scan, fit, monitor, weights)
        if tail:
            share = tailShare(scan, fit)
            if not share >= (MIN_COVER if cover else 0.0) or not share > 0:
                return np.nan, np.nan          # the peak is not covered by the scan (MIN_COVER)
            value, error = value / share, error / share
    if lorentzCorrection:
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = lorentz(scan)
        if not np.isfinite(factor) or factor <= 0:
            return np.nan, np.nan              # gamma (2theta) 0: no Lorentz factor, so no corrected intensity
        value, error = value / factor, error / factor
    return float(value), float(error)


def sumWeights(x):
    """The width each point stands for in a plain sum over x: half the distance to each neighbour, the distance to its
    one neighbour at an end (the step, for even steps)."""
    if len(x) < 2:
        return np.ones(len(x))
    d = np.diff(x)
    return np.concatenate([[d[0]], (d[:-1] + d[1:]) / 2.0, [d[-1]]])


def simpsonWeights(x, block=256):
    """The weights w of the Simpson sum over x: simpson(y, x=x) = w . y. Found row by row of the identity, a block of
    rows at a time, so that a long scan does not need an n x n matrix."""
    n = len(x)
    weights = np.empty(n)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        unit = np.zeros((len(rows), n))
        unit[np.arange(len(rows)), rows] = 1.0
        weights[rows] = simpson(unit, x=x, axis=-1)
    return weights
