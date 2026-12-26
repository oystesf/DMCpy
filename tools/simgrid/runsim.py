# SPDX-License-Identifier: GPL-3.0-or-later
"""The point-detector benchmark: write the files of each cell (pointsim), read them with cclRead, fit every scan, and
keep per scan, fit row and method I and sigma (lorentzCorrection False, per MONITOR), the flags and the truth. One
results JSON per cell; a cell already done is skipped (resume).

    python runsim.py OUTFOLDER [--dat] CELL [CELL ...]      (all cells: 'all')

Two fit rows:
- 'Fit all': as the point-detector tab's Fit all does it: every scan with cclFit.fitScan (broadTest, the tab's peak
  settings and neighbours, the width model given), then the tab's own refit of the width model to the strong peaks
  (PointTab._refitWidth), and, when that changed the model, every scan fitted again with it. What the user gets.
- 'fixed': the same fits with the width model given held as it is (no refit): the controlled row, for the model axis.
Each is made with Poisson weights and again with pyzebra's. The five methods: Area tail-corrected (the default), Area
raw (the setting 'raw in-range Area'), Function, and Area and Function with 'as pyzebra' (errors and weights)."""
import json
import os
import sys
import time
import types
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pointsim as ps  # noqa: E402

from DMCpyZEBRA import cclFit, cclRead, pointWidth  # noqa: E402
from DMCpyZEBRA.gui import pointModel  # noqa: E402
from DMCpyZEBRA.gui.pointTab import PointTab  # noqa: E402

METHODS = (('Area', 'counted', False, 'Poisson'), ('Area raw', 'counted', True, 'Poisson'),
           ('Function', 'counted', False, 'Poisson'), ('Area as pyzebra', 'as pyzebra', False, 'as pyzebra'),
           ('Function as pyzebra', 'as pyzebra', False, 'as pyzebra'))
ROWS = ('Fit all', 'fixed')


def flags(fit, method):
    """Every flag of a fit, as the tab has them (metrics.py sorts them into 'flagged' and 'noted'): failed, each of
    fit.warnings (areaWarnings among them), badFit, the width model's flags (nearEnd also without the width model, as
    the fit column has it), a broad component under the peak."""
    out = []
    if not fit.success:
        out.append('failed')
    out.extend(fit.warnings or ())
    if fit.badFit:
        out.append('badFit')
    out.extend((fit.widthModel or {}).get('flags', ()))
    if not fit.widthModel and fit.success and cclFit.nearEnd(fit):
        out.append('nearEnd')
    if fit.broadUnder:
        out.append('broad component')
    return sorted(set(str(f) for f in out))


def fitEvery(scans, width, weights):
    """Every scan fitted as the tab's fitOne does (no scan by hand)."""
    opts = dict(pointModel.DEFAULTS, weights=weights, width=width)
    peaks = ['Gaussian']
    settings = cclFit.defaults(peaks)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return [cclFit.fitScan(scan, opts['monitor'], None, None, settings, peaks, weights, width,
                               pointModel.neighbours(opts), broadTest=True) for scan in scans]


def fitAll(scans, width, weights):
    """Fit all as the tab: the fits, the tab's refit of the width model, and the fits again when it changed. Returns
    (fits, the width model at the end, the tab's words on the refit, and what the refit found: the strong peaks it took,
    its a and b and why it kept the model, whether the tab took them or not (it takes a change of more than 2 %))."""
    fits = fitEvery(scans, width, weights)
    nu, gamma, sigma = cclFit.strongWidths(scans, fits, cclRead.MONITOR)
    found, why = pointWidth.refit(nu, gamma, sigma, width, 'refitted')
    found = dict(strong=int(len(sigma)), a=float(found['a']), b=float(found['b']), why=why)
    tab = types.SimpleNamespace(opts=dict(pointModel.DEFAULTS, weights=weights, width=width),
                                fits=dict(enumerate(fits)), scans=scans,
                                statusMessage=types.SimpleNamespace(emit=lambda *a: None))
    words = PointTab._refitWidth(tab)
    if words:
        width = tab.opts['width']
        fits = fitEvery(scans, width, weights)
    return fits, width, words, found


def runCell(folder, name, cell, index, dat=False):
    """The results of one cell: the files written, every scan fitted in both rows, every method."""
    where = os.path.join(folder, name)
    done = os.path.join(where, 'results.json')
    if os.path.exists(done):
        return None
    start = time.time()
    truth = ps.write(folder, name, cell, index)
    rows = truth['scans']
    scans = cclRead.readPointFile(os.path.join(where, ps.fileName(index))).scans
    if dat and 'dat' in rows[0]:
        scans = [cclRead.readPointFile(os.path.join(where, row['dat'])).scans[0] for row in rows]
    given = rows[0]['given']
    width = dict(given, auto=True) if given else dict(ps.WIDTH, use=False, auto=True)
    fits, refits, timing = {}, {}, {}
    for weights in ('Poisson', 'as pyzebra'):
        t = time.time()
        fits[('fixed', weights)] = fitEvery(scans, width, weights)
        timing['fixed ' + weights] = time.time() - t
        t = time.time()
        fits[('Fit all', weights)], model, words, found = fitAll(scans, width, weights)
        timing['Fit all ' + weights] = time.time() - t
        refits[weights] = dict(width={k: model[k] for k in ('a', 'b', 'use') if k in model}, words=words, found=found)
    out = []
    for i, (row, scan) in enumerate(zip(rows, scans)):
        r = dict(cls=row['cls'], index=row['index'], nu=row['nu'], seed=row['seed'], truth=row['truth'],
                 idealSigma=row['idealSigma'], file=row['dat'] if dat and 'dat' in row else row['ccl'], rows={})
        for fitRow in ROWS:
            r['rows'][fitRow] = {}
            for label, error, raw, weights in METHODS:
                method = 'Function' if label.startswith('Function') else 'Area'
                fit = fits[(fitRow, weights)][i]
                value, sigma = cclFit.intensity(scan, fit, method, False, error, cclRead.MONITOR, rawArea=raw)
                r['rows'][fitRow][label] = dict(I=float(value), sigma=float(sigma), flags=flags(fit, method),
                                                refused=not np.isfinite(value),
                                                tail=bool(cclFit.tailCorrected(fit, method, error, raw)),
                                                fitSigma=float(fit.values.get('sigma', np.nan)))
        out.append(r)
    result = dict(cell=name, axis=cell['axis'], level=truth['level'], given=given, refit=refits, seconds=timing,
                  total=time.time() - start, dat=dat, rows=list(ROWS), methods=[m[0] for m in METHODS], scans=out)
    with open(done + '.part', 'w', newline='\n') as fh:
        json.dump(result, fh, indent=1)
    os.replace(done + '.part', done)
    return result


def main(argv):
    folder, dat = argv[0], '--dat' in argv
    names = [a for a in argv[1:] if not a.startswith('--')]
    grid = ps.cells()
    if names == ['all']:
        names = list(grid)
    for name in names:
        t = time.time()
        r = runCell(folder, name, grid[name], list(grid).index(name), dat)
        print('%s: %s %.1f s' % (name, 'skipped (done)' if r is None else '%d scans' % len(r['scans']),
                                  time.time() - t), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
