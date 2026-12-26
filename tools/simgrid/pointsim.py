# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulated point-detector scans with a known truth: the generator of the point-detector benchmark (tools/simgrid).

Every scan is an omega scan in normal beam (gamma GAMMA, nu one of NUS), its true width that of the width model
WIDTH at its nu (times the cell's factor), its counts Poisson draws of background + peak at the
points the reader puts them at (cclRead: the centre omega plus step x (i - (n - 1)/2)). 'area' is the number of counts
in the main peak, whole; the counts of a point are area x density x step. The truth of a scan is the integral of its
main peak's counts over omega, whole (never cut to the scan): area x step, per cclRead.MONITOR, without the Lorentz
factor (counts x degrees, the units of cclFit.intensity(..., lorentzCorrection=False), which integrates counts over
omega). Files are real NICOS .ccl (and .dat) files with made-up names, and a
JSON beside them holds the truth of every scan. Nothing here reads a data file or imports a test.

    python pointsim.py OUTFOLDER [CELL ...]     writes the files of the cells (all when none named)
"""
import json
import os
import sys
import zlib

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

MONITOR = 100000.0                     # cclRead.MONITOR: the monitor the intensities are per
GAMMA = 30.0                           # the detector angle of every scan (normal beam, nu 0)
WIDTH = {'a': 0.15, 'b': 0.8, 'use': True}   # the true width model: sigma 0.15 at nu 0
SIGMA = WIDTH['a']                     # the sigma at nu 0
NUS = (0.0, 5.0, 10.0, 15.0, 20.0)     # the nu of the scans in turn: the refit of the width model needs a spread
LEVEL = 20.0                           # background counts per point at the baseline monitor
BASE_MONITOR = 1000.0                  # the monitor of a scan at statistics x1
PER_SIGMA = 3.0                        # points per sigma at the baseline
HALF = 7.0                             # the baseline scan: +- HALF sigma (14 sigma: clean by cclFit.NO_ROOM_FOR_BROAD 13)
CLASSES = (('strong', 50.0, 40), ('medium', 10.0, 40), ('weak', 3.0, 40), ('absent', 0.0, 30))
#: the cells with 160 medium and 160 weak scans: where a low bias at low counts is asked about
BIG_CELLS = ('baseline', 'statistics_x0.1', 'statistics_x0.3', 'statistics_x3', 'statistics_x10')
BIG = {'medium': 160, 'weak': 160}


def counts(name):
    """(class, I/sigma_ideal, number of scans) of a cell: CLASSES, with BIG in BIG_CELLS."""
    return tuple((c, r, BIG.get(c, n) if name in BIG_CELLS else n) for c, r, n in CLASSES)


def modelSigma(model, nu):
    """The sigma of a width model (a, b) at nu and GAMMA: sqrt(a^2 + (b sin|nu| / sin gamma)^2) (pointWidth.sigma)."""
    tilt = np.sin(np.radians(abs(nu))) / abs(np.sin(np.radians(GAMMA)))
    return float(np.sqrt(model['a'] ** 2 + (model['b'] * tilt) ** 2))


# ----------------------------------------------------------------------------------------------------- peak shapes
def gaussian(x, area, centre, sigma):
    return area / (sigma * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def lorentzian(x, area, centre, hwhm):
    return area / np.pi * hwhm / ((x - centre) ** 2 + hwhm ** 2)


def pseudoVoigt(x, area, centre, sigma, eta):
    """(1 - eta) Gaussian + eta Lorentzian of the same FWHM (that of the Gaussian of `sigma`), of area `area` in all."""
    hwhm = sigma * np.sqrt(2.0 * np.log(2.0))
    return (1.0 - eta) * gaussian(x, area, centre, sigma) + eta * lorentzian(x, area, centre, hwhm)


def splitGaussian(x, area, centre, sigmaLeft, sigmaRight):
    """A skewed peak: half Gaussians of sigmaLeft below the centre and sigmaRight above, continuous at it, area `area`."""
    height = area / (np.sqrt(np.pi / 2.0) * (sigmaLeft + sigmaRight))
    s = np.where(x < centre, sigmaLeft, sigmaRight)
    return height * np.exp(-0.5 * ((x - centre) / s) ** 2)


def peak(x, spec):
    """The main peak of a scan spec at x (counts per point: the density times the step)."""
    shape, area, c, s = spec['shape'], spec['area'], spec['centre'], spec['sigma']
    if area == 0.0:
        return np.zeros_like(x)
    if shape == 'gaussian':
        y = gaussian(x, area, c, s)
    elif shape == 'pseudoVoigt':
        y = pseudoVoigt(x, area, c, s, spec['eta'])
    elif shape == 'skewed':
        y = splitGaussian(x, area, c, s * (1.0 - spec['skew']), s * (1.0 + spec['skew']))
    else:
        raise ValueError('no peak shape %r' % shape)
    return y * spec['step']


def others(x, spec):
    """What is not the main peak and not the background: a second peak (a neighbour or a second grain) and a broad
    component under the main one, counts per point."""
    y = np.zeros_like(x)
    for extra in spec.get('extra', ()):
        y = y + gaussian(x, extra['area'], extra['centre'], extra['sigma']) * spec['step']
    return y


def background(x, spec):
    level = spec['level']
    y = np.full_like(x, level)
    if spec.get('slope'):
        y = y + spec['slope'] * level * (x - spec['omega']) / (spec['step'] * (spec['points'] - 1) / 2.0)   # +- at the ends
    if spec.get('hump'):
        h = spec['hump']
        y = y + h['height'] * level * np.exp(-0.5 * ((x - spec['centre']) / (h['width'] * spec['sigma'])) ** 2)
    return y


def points(spec):
    """The omega of each point, as cclRead puts them: the centre omega + step x (i - (n - 1)/2)."""
    n = spec['points']
    return spec['omega'] + spec['step'] * (np.arange(n) - (n - 1) / 2.0)


def expected(spec):
    x = points(spec)
    return background(x, spec) + peak(x, spec) + others(x, spec)


def truth(spec):
    """The intensity the methods should give: the main peak's counts integrated over omega, whole (area x step), per
    MONITOR (no Lorentz factor)."""
    return spec['area'] * spec['step'] * MONITOR / spec['monitor']


def shareInside(spec):
    """The share of the main peak (Gaussian or not) between the first and the last point: for the hand sums."""
    x = points(spec)
    lo, hi, c, s = x[0], x[-1], spec['centre'], spec['sigma']
    if spec['shape'] == 'gaussian':
        return float(ndtr((hi - c) / s) - ndtr((lo - c) / s))
    grid = np.linspace(lo, hi, 20001)
    dense = dict(spec, step=1.0)
    return float(np.trapezoid(peak(grid, dense), grid) / spec['area'])


# ------------------------------------------------------------------------------------------------- the strengths
def idealSigma(area, spec):
    """The error of the area of the main peak with its shape, centre and background known (Poisson): 1 / sqrt of the
    Fisher information sum g^2 / mu, g the counts of a peak of area 1 at each point."""
    x = points(spec)
    g = peak(x, dict(spec, area=1.0))
    mu = background(x, spec) + area * g + others(x, spec)
    return 1.0 / np.sqrt(np.sum(g * g / mu))


def areaFor(ratio, spec):
    """The area whose I / idealSigma is `ratio` in this spec (0 for 0)."""
    if ratio == 0.0:
        return 0.0
    return brentq(lambda a: a / idealSigma(a, spec) - ratio, 1e-6, 1e9, xtol=1e-9, rtol=1e-12)


def baseline(**changes):
    """The spec of a baseline scan: one Gaussian at the model width (the model is right), flat LEVEL, centred, +- HALF
    sigma at PER_SIGMA points per sigma, monitor BASE_MONITOR; `changes` replace any of it."""
    s = dict(shape='gaussian', nu=0.0, sigma=SIGMA, sigmaModel=SIGMA, given=dict(WIDTH), half=HALF,
             perSigma=PER_SIGMA, offset=0.0, level=LEVEL, monitor=BASE_MONITOR, statistics=1.0, omega=0.0, slope=0.0,
             hump=None, extra=[], area=0.0)
    s.update(changes)
    return s


def laid(spec):
    """Fill in step (sigma / perSigma), points (+- half of the true sigma) and centre (offset in model sigma from the
    middle)."""
    spec = dict(spec)
    spec['step'] = spec['sigma'] / spec['perSigma']
    spec['points'] = 2 * int(round(spec['half'] * spec['perSigma'])) + 1
    spec['centre'] = spec['omega'] + spec['offset'] * spec['sigmaModel']
    return spec


BASE_AREAS = None


def baseAreas():
    """The area of each strength class at each nu: I / idealSigma as CLASSES says on the baseline scan at that nu (its
    true width there), at the baseline monitor."""
    global BASE_AREAS
    if BASE_AREAS is None:
        BASE_AREAS = {}
        for nu in NUS:
            s = modelSigma(WIDTH, nu)
            spec = laid(baseline(nu=nu, sigma=s, sigmaModel=s))
            BASE_AREAS[nu] = {name: areaFor(ratio, spec) for name, ratio, _n in CLASSES}
    return BASE_AREAS


# ----------------------------------------------------------------------------------------------------------- cells
def _cell(axis, label, **changes):
    return dict(axis=axis, level=label, changes=changes)


def cells():
    """The grid: name -> dict(axis, level, changes of the baseline), with peak shape as an axis."""
    out = {'baseline': _cell('baseline', 'baseline')}
    for factor in (0.5, 0.8, 1.0, 1.3, 2.0, 3.0):          # width x step x model (jointly); the range +- HALF true sigma
        for per in (1.0, 2.0, 3.0, 5.0):
            for model in (True, False):
                out['width_%g_per%g_%s' % (factor, per, 'model' if model else 'free')] = _cell(
                    'width', (factor, per, model), factor=factor, perSigma=per, model=model)
    for m in (0.1, 0.3, 3.0, 10.0):                         # statistics, alone
        out['statistics_x%g' % m] = _cell('statistics', m, statistics=m)
    out['background_slope'] = _cell('background', 'slope', slope=0.5)
    out['background_hump'] = _cell('background', 'hump', hump={'width': 5.0, 'height': 0.5})
    out['background_level_x0.2'] = _cell('background', 'level x0.2', level=0.2 * LEVEL)
    out['background_level_x5'] = _cell('background', 'level x5', level=5.0 * LEVEL)
    for off in (0.0, 1.0, 2.0, 3.0):        # edge x short (jointly): coverage from about 0.4 to 1; off 0 half 4: the
        # scan of +- 4 sigma, short only by noRoomForBroad
        for half in (1.4, 2.0, 3.0, 4.0):
            if off == 0.0 and half == HALF:
                continue                                    # the baseline
            out['short_off%g_half%g' % (off, half)] = _cell('short', (off, half), offset=off, half=half)
    for d in (2.0, 3.0, 4.0, 6.0):                          # neighbours (jointly): distance x ratio
        for r in (0.3, 1.0):
            out['neighbours_%gsigma_r%g' % (d, r)] = _cell('neighbours', (d, r), neighbour=(d, r))
    for d in (0.5, 1.0, 1.5):                               # a second grain (jointly), and a broad part under it
        for r in (0.2, 0.5):
            out['grain_%gsigma_r%g' % (d, r)] = _cell('grain', (d, r), neighbour=(d, r))
    out['grain_broad_x3_0.2'] = _cell('grain', 'broad x3 0.2', broad=(3.0, 0.2))
    for ratio in (0.7, 1.4):                # a wrong width model given, a and b x ratio (jointly with the half-range)
        for half in (1.4, 2.0, HALF):
            out['model_%g_half%g' % (ratio, half)] = _cell('model', (ratio, half), ratio=ratio, half=half)
    out['shape_pv0.3'] = _cell('shape', 'pseudo-Voigt 0.3', shape='pseudoVoigt', eta=0.3)
    out['shape_pv0.6'] = _cell('shape', 'pseudo-Voigt 0.6', shape='pseudoVoigt', eta=0.6)
    out['shape_skewed'] = _cell('shape', 'skewed 0.3', shape='skewed', skew=0.3)
    return out


#: the cells whose scans are written as .dat files as well (the reader's round trip)
DAT_CELLS = ('baseline', 'statistics_x0.1') + tuple('short_off%g_half%g' % (o, h) for o in (0.0, 1.0, 2.0, 3.0)
                                                   for h in (1.4, 2.0, 3.0, 4.0) if not (o == 0.0 and h == HALF))


def specs(name, cell):
    """The scan specs of a cell, strong, medium, weak and absent (CLASSES), each with its class, index, nu (NUS in turn)
    and seed. The true sigma is WIDTH's at the scan's nu times the cell's factor; the model given to the fit is WIDTH
    times the cell's ratio (None where the cell fits without a model). The areas are those of the baseline at that nu
    (baseAreas) times the statistics, so I/sigma moves with the axes."""
    areas, c, out = baseAreas(), dict(cell['changes']), []
    stats = c.pop('statistics', 1.0)
    model = c.pop('model', True)
    neighbour = c.pop('neighbour', None)
    broad = c.pop('broad', None)
    factor = c.pop('factor', 1.0)
    ratio = c.pop('ratio', 1.0)
    given = dict(WIDTH, a=WIDTH['a'] * ratio, b=WIDTH['b'] * ratio) if model else None
    for cls, _ratio, n in counts(name):
        for i in range(n):
            nu = NUS[i % len(NUS)]
            base = baseline(**c)
            base.update(nu=nu, sigma=factor * modelSigma(WIDTH, nu), statistics=stats, monitor=BASE_MONITOR * stats,
                        level=base['level'] * stats, given=given)
            base['sigmaModel'] = modelSigma(given, nu) if given else base['sigma']
            spec = laid(base)
            spec.update(cls=cls, index=i, cell=name, area=areas[nu][cls] * stats)
            spec['seed'] = zlib.crc32(('%s/%s/%d' % (name, cls, i)).encode()) & 0x7fffffff
            extra = []
            main = areas[nu]['strong'] * stats if cls == 'absent' else spec['area']   # an absent one's neighbour: strong
            if neighbour is not None:
                d, r = neighbour
                extra.append(dict(kind='neighbour' if cell['axis'] == 'neighbours' else 'grain',
                                  area=r * main, centre=spec['centre'] + d * spec['sigma'], sigma=spec['sigma']))
            if broad is not None:
                k, share = broad
                extra.append(dict(kind='broad', area=share * main, centre=spec['centre'], sigma=k * spec['sigma']))
            spec['extra'] = extra
            spec['truth'] = truth(spec)
            spec['idealSigma'] = idealSigma(spec['area'], spec) * spec['step'] * MONITOR / spec['monitor']   # as truth
            out.append(spec)
    return out


def draw(spec):
    """The counts of a scan: Poisson draws of `expected`, from its own seed."""
    return np.random.default_rng(spec['seed']).poisson(expected(spec)).astype(int)


# ------------------------------------------------------------------------------------------------------- the files
HEADER = """{first}
instrument             = ZEBRA
zebramode              = nb
#sample
UB                     = (0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2)
a                      = 10.0
b                      = 10.0
c                      = 5.0
alpha                  = 90.0
beta                   = 90.0
gamma                  = 90.0
temperature            = 1.5
magnetic_field         = UNKNOWN
{extra}#monochromator
wavelength             = 1.178

#data
"""


def cclText(scans):
    """A .ccl file of the scans (spec, counts): scan i is (i+1, 0, 0) at gamma GAMMA and its nu."""
    out = [HEADER.format(first='CCL', extra='')]
    for i, (spec, counts) in enumerate(scans):
        out.append('%4d %7.3f %7.3f %7.3f %9.4f %12.6f %8.4f %7d %7.2f\n'
                   % (i, i + 1, 0.0, 0.0, GAMMA, spec['omega'], spec['nu'], 0, 0.0))
        out.append('%3d %12.8f %9.1f %7.3f %12.6f 2000-01-01 12:00:00 om %12.8f\n'
                   % (spec['points'], spec['step'], spec['monitor'], 1.5, 0.0, spec['step']))
        for j in range(0, len(counts), 10):
            out.append(''.join('%8d' % c for c in counts[j:j + 10]) + '\n')
    return ''.join(out)


def datText(spec, counts, number):
    """A NICOS .dat file of one scan along om, counted to its monitor."""
    x = points(spec)
    out = [HEADER.format(first='##SICS ASCII DAT at ZEBRA', extra='omega = %.6f\nnu = %.4f\ngamma_angle = %.4f\n'
                         % (spec['omega'], spec['nu'], GAMMA)),
           'Scanning Variables: om, Steps: %.8f\n' % spec['step'],
           '%d Points, Mode: Monitor, Preset %.6f\n' % (spec['points'], spec['monitor']),
           'NP  om       Counts     Monitor1   Proton     Time\n']
    for i, (xi, c) in enumerate(zip(x, counts)):
        out.append('%d %.8f %d %.3f %.3f %.3f\n' % (i, xi, c, spec['monitor'], 150000.0, 1.0))
    out.append('END-OF-DATA\n')
    return ''.join(out)


def fileName(cellIndex, part='', ext='.ccl'):
    """A made-up NICOS name: zebra2026n9CCCCC (CCCCC the number of the cell), with `part` for the .dat files."""
    return 'zebra2026n9%05d%s%s' % (cellIndex, part, ext)


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(w) for w in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def write(folder, name, cell, cellIndex):
    """Write the files of one cell into folder/name: one .ccl of all its scans, the .dat files where DAT_CELLS says,
    and truth.json (the specs: the truth of every scan, its seed, its file and place in it). Returns the truth."""
    where = os.path.join(folder, name)
    os.makedirs(where, exist_ok=True)
    scans = [(spec, draw(spec)) for spec in specs(name, cell)]
    ccl = fileName(cellIndex)
    with open(os.path.join(where, ccl), 'w', newline='\n') as fh:
        fh.write(cclText(scans))
    rows = []
    for i, (spec, drawn) in enumerate(scans):
        row = dict(spec, ccl=ccl, scan=i, counts=[int(c) for c in drawn])
        if name in DAT_CELLS:
            row['dat'] = fileName(cellIndex, '_%03d' % i, '.dat')
            with open(os.path.join(where, row['dat']), 'w', newline='\n') as fh:
                fh.write(datText(spec, drawn, i))
        rows.append(row)
    out = dict(cell=name, axis=cell['axis'], level=_plain(cell['level']), width=WIDTH, monitor=MONITOR,
               classes=[list(c) for c in counts(name)], scans=_plain(rows))
    with open(os.path.join(where, 'truth.json'), 'w', newline='\n') as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv):
    folder, names = argv[0], argv[1:]
    grid = cells()
    for k, (name, cell) in enumerate(grid.items()):
        if not names or name in names:
            write(folder, name, cell, k)
            print(name)


if __name__ == '__main__':
    main(sys.argv[1:])
