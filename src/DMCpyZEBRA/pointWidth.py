# SPDX-License-Identifier: GPL-3.0-or-later
"""The width of a ZEBRA point-detector peak along omega: one model for the point-detector and the 2D integration.

    normal beam   sigma(nu, gamma) = sqrt(a^2 + (b sin|nu| / sin gamma)^2)      degrees of omega
    bisecting     sigma = a_bi   (aBi; a until it is refitted to bisecting peaks)  b is not used

sigma is the Gaussian sigma (FWHM = 2.3548 sigma). a is the width at nu = 0; the b term grows with the tilt of the
detector out of the plane (nu) and is largest at low gamma. Fitted to the strong normal-beam peaks of the ZEBRA test
sets (Area above 10 of its error, a fit without warnings, omega scans of 10 or more points): a = 0.1831, b = 0.9346, scatter 0.068 in ln sigma
(rms), at most 0.24. Other forms were worse: tan nu / sin gamma the same, sin nu / sin 2theta 0.087, sin nu / tan theta
0.080, linear in the Lorentz factor 0.342.

The parameters are a dict: a, b (degrees), use (False: no width model), and what they came from (source, peaks, rms).
They are kept in a JSON file (load, save). refit() fits a and b again to the strong peaks of the data loaded; with too
few of them, or none at tilted nu that fix b, it keeps the parameters it was given and says why. refitBisecting() fits
aBi, the one width of bisecting scans, to the strong bisecting peaks alone (peaksBi, rmsBi, sourceBi with it).

Width by direction (off unless `direction` is given, three numbers of the reciprocal lattice: 0 0 1 for c*): with psi
the angle of Q = UB hkl to UB direction (0 to 90 degrees, the direction taken as a line),

    sigma^2 = sPerp^2 sin^2 psi + sPar^2 cos^2 psi

with sPerp and sPar fitted to the strong peaks of the data (refitDirection; rmsDir, peaksDir, sourceDir with it). Until
they are fitted, and for a scan without a UB, the model above is used.
"""
import json

import numpy as np
from scipy.optimize import least_squares

#: the parameters used when nothing else is given
DEFAULT = {'a': 0.1831, 'b': 0.9346, 'use': True, 'rms': 0.068, 'peaks': 431,
           'source': 'default: the strong normal-beam peaks of the ZEBRA test sets, ZEBRA point detector'}
#: the fewest strong peaks refit() fits a and b to, and the fewest of them whose b term is larger than a
MIN_PEAKS = 20
MIN_TILTED = 5
#: refit(): peaks further than this many rms from the model (in ln sigma) are left out, again until none change
CLIP = 3.0
#: scatter(): the relative scatter of peak widths about the model when it was not refitted to the data (7 %)
SCATTER = 0.07
#: refitDirection(): the fewest strong peaks along the direction (psi below 45 degrees) and across it (above)
MIN_ALONG = 5


def angleToDirection(UB, hkl, direction):
    """psi (radians, 0 to pi/2): the angle of Q = UB hkl to the line of UB direction; NaN for Q or the direction 0."""
    q = np.asarray(UB, dtype=float) @ np.asarray(hkl, dtype=float)
    d = np.asarray(UB, dtype=float) @ np.asarray(direction, dtype=float)
    norm = np.linalg.norm(q) * np.linalg.norm(d)
    if not (np.isfinite(norm) and norm > 0):
        return np.nan
    return float(np.arccos(np.clip(abs(q @ d) / norm, 0.0, 1.0)))


def sigmaByDirection(psi, params):
    """sqrt(sPerp^2 sin^2 psi + sPar^2 cos^2 psi), degrees of omega (psi in radians)."""
    return float(np.sqrt((params['sPerp'] * np.sin(psi)) ** 2 + (params['sPar'] * np.cos(psi)) ** 2))


def refitDirection(psi, width, params=None, source='refitted'):
    """sPerp and sPar fitted to the widths (sigma, degrees) of strong peaks at the angles psi (radians) of their Q to
    the direction: least squares in ln sigma, peaks further than CLIP rms left out until none change. Returns (params,
    reason): new parameters, or the ones given (DEFAULT when None) with the reason they were kept."""
    start = dict(DEFAULT if params is None else params)
    psi, width = (np.asarray(v, dtype=float).ravel() for v in (psi, width))
    good = np.isfinite(psi) & np.isfinite(width) & (width > 0)
    psi, width = psi[good], width[good]
    if len(width) < MIN_PEAKS:
        return start, ('%d strong peaks, fewer than %d: the width by direction is not fitted' % (len(width), MIN_PEAKS))
    along = int(np.count_nonzero(psi < np.pi / 4))
    if along < MIN_ALONG or len(psi) - along < MIN_ALONG:
        return start, ('%d strong peaks along the direction (psi below 45 degrees) and %d across it, fewer than %d of '
                       'either: s_par and s_perp are not both fixed by the data, so the width by direction is not '
                       'fitted' % (along, len(psi) - along, MIN_ALONG))
    s2, c2 = np.sin(psi) ** 2, np.cos(psi) ** 2
    use = np.ones(len(width), dtype=bool)
    p = np.array([float(np.median(width[psi >= np.pi / 4])), float(np.median(width[psi < np.pi / 4]))])
    for _ in range(20):
        fit = least_squares(lambda q: 0.5 * np.log(q[0] ** 2 * s2[use] + q[1] ** 2 * c2[use]) - np.log(width[use]), p,
                            bounds=([1e-4, 1e-4], [10.0, 10.0]))
        p = fit.x
        residual = 0.5 * np.log(p[0] ** 2 * s2 + p[1] ** 2 * c2) - np.log(width)
        rms = float(np.sqrt(np.mean(residual[use] ** 2)))
        new = np.abs(residual) <= CLIP * rms
        if np.array_equal(new, use) or new.sum() < MIN_PEAKS:
            break
        use = new
    out = dict(start, sPerp=float(p[0]), sPar=float(p[1]), rmsDir=rms, peaksDir=int(use.sum()),
               sourceDir='%s: %d strong peaks (%d left out beyond %g rms)' % (source, use.sum(), len(use) - use.sum(),
                                                                               CLIP))
    return out, ''


def sigma(nu, gamma, params=None, mode='nb'):
    """The model sigma (degrees of omega) at nu and gamma (degrees); mode 'nb' (normal beam) or 'bi' (bisecting, a
    only). NaN when the model is not used (params['use'] False) or gamma is 0 in normal beam."""
    p = DEFAULT if params is None else params
    nu, gamma = np.asarray(nu, dtype=float), np.asarray(gamma, dtype=float)
    if not p.get('use', True):
        return np.full(np.broadcast(nu, gamma).shape, np.nan)[()]
    if mode != 'nb':
        return np.full(np.broadcast(nu, gamma).shape, float(p.get('aBi', p['a'])))[()]
    with np.errstate(divide='ignore', invalid='ignore'):
        tilt = np.sin(np.radians(np.abs(nu))) / np.abs(np.sin(np.radians(gamma)))
        s = np.sqrt(p['a'] ** 2 + (p['b'] * tilt) ** 2)
    return np.where(np.isfinite(s), s, np.nan)[()]


def scatter(params=None, mode='nb'):
    """The relative scatter of the widths of peaks about the model (mode 'nb' or 'bi'): the rms in ln sigma of the
    refit to the file (rms, or rmsBi for the bisecting width) when the model was refitted there, else SCATTER."""
    p = params or {}
    if mode == 'nb':
        rms, source = p.get('rms'), p.get('source')
    elif 'aBi' in p:
        rms, source = p.get('rmsBi'), p.get('sourceBi')
    else:
        return SCATTER
    if isinstance(rms, (int, float)) and not isinstance(rms, bool) and rms > 0 and str(source).startswith('refitted'):
        return float(rms)
    return SCATTER


def refit(nu, gamma, width, params=None, source='refitted'):
    """a and b fitted to the widths (sigma, degrees) of strong normal-beam peaks at nu and gamma: least squares in ln
    sigma, peaks further than CLIP rms left out until none change. Returns (params, reason): new parameters, or the
    ones given (DEFAULT when None) with the reason they were kept."""
    start = dict(DEFAULT if params is None else params)
    nu, gamma, width = (np.asarray(v, dtype=float).ravel() for v in (nu, gamma, width))
    good = np.isfinite(nu) & np.isfinite(gamma) & np.isfinite(width) & (width > 0) & (np.abs(np.sin(np.radians(gamma))) > 1e-6)
    nu, gamma, width = nu[good], gamma[good], width[good]
    if len(width) < MIN_PEAKS:
        return start, '%d strong peaks, fewer than %d: the width model is kept as it was' % (len(width), MIN_PEAKS)
    tilt = np.sin(np.radians(np.abs(nu))) / np.abs(np.sin(np.radians(gamma)))
    a0, b0 = float(start.get('a', DEFAULT['a'])), float(start.get('b', DEFAULT['b']))
    tilted = int(np.count_nonzero(b0 * tilt > a0))
    if tilted < MIN_TILTED:
        return start, ('%d strong peaks where the nu term is larger than a, fewer than %d: b is not fixed by the data, '
                       'so the width model is kept as it was' % (tilted, MIN_TILTED))
    use = np.ones(len(width), dtype=bool)
    p = np.array([a0, b0])
    for _ in range(20):
        fit = least_squares(lambda q: 0.5 * np.log(q[0] ** 2 + (q[1] * tilt[use]) ** 2) - np.log(width[use]), p,
                            bounds=([1e-4, 0.0], [10.0, 50.0]))
        p = fit.x
        residual = 0.5 * np.log(p[0] ** 2 + (p[1] * tilt) ** 2) - np.log(width)
        rms = float(np.sqrt(np.mean(residual[use] ** 2)))
        new = np.abs(residual) <= CLIP * rms
        if np.array_equal(new, use) or new.sum() < MIN_PEAKS:
            break
        use = new
    out = dict(start, a=float(p[0]), b=float(p[1]), rms=rms, peaks=int(use.sum()), use=start.get('use', True),
               source='%s: %d strong peaks (%d left out beyond %g rms)' % (source, use.sum(), len(use) - use.sum(), CLIP))
    return out, ''


def refitBisecting(width, params=None, source='refitted'):
    """aBi, the width of bisecting peaks, fitted to the widths (sigma, degrees) of strong bisecting peaks: the mean of
    ln sigma, peaks further than CLIP rms left out until none change; a and b are not touched. Returns (params,
    reason): new parameters, or the ones given (DEFAULT when None) with the reason they were kept."""
    start = dict(DEFAULT if params is None else params)
    width = np.asarray(width, dtype=float).ravel()
    width = width[np.isfinite(width) & (width > 0)]
    if len(width) < MIN_PEAKS:
        return start, ('%d strong bisecting peaks, fewer than %d: the bisecting width is kept as it was'
                       % (len(width), MIN_PEAKS))
    ln = np.log(width)
    use = np.ones(len(ln), dtype=bool)
    for _ in range(20):
        centre = float(np.mean(ln[use]))
        rms = float(np.sqrt(np.mean((ln[use] - centre) ** 2)))
        new = np.abs(ln - centre) <= CLIP * rms
        if np.array_equal(new, use) or new.sum() < MIN_PEAKS:
            break
        use = new
    out = dict(start, aBi=float(np.exp(centre)), rmsBi=rms, peaksBi=int(use.sum()),
               sourceBi='%s: %d strong bisecting peaks (%d left out beyond %g rms)'
                        % (source, use.sum(), len(use) - use.sum(), CLIP))
    return out, ''


#: the keys of the parameters kept in a JSON file and in the settings
KEYS = ('a', 'b', 'use', 'rms', 'peaks', 'source', 'aBi', 'rmsBi', 'peaksBi', 'sourceBi', 'direction', 'sPerp', 'sPar',
        'rmsDir', 'peaksDir', 'sourceDir')


def load(path):
    """The parameters in a JSON file written by save(); DEFAULT for what it does not hold."""
    with open(path, encoding='utf-8') as handle:
        stored = json.load(handle)
    return dict(DEFAULT, **{k: stored[k] for k in stored if k in KEYS})


def save(params, path):
    """Write the parameters to a JSON file."""
    keep = {k: params[k] for k in KEYS if k in params}
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(keep, handle, indent=1)
        handle.write('\n')
