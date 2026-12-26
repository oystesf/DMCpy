# SPDX-License-Identifier: GPL-3.0-or-later
"""The metrics of the benchmark per cell, fit row and method, defined alike for the point detector and
the 2D side: ratio_median, its standard error and ratio_spread (half of the 84th minus the 16th percentile) of
I/Itrue per strength class; pull = (I - Itrue)/sigma over results neither flagged nor refused (pull_mean, pull_rms),
pull_rms_all with the flagged ones; for absent ones z = I/sigma (z_mean, z_rms, the false-peak share z > 3); flagged,
noted, refused; silent: not flagged, not refused and |pull| > 4, or for strong peaks (Itrue/sigma_ideal > 20)
|I/Itrue - 1| > 0.10.

'flagged' and 'noted': 'flagged' is what the user sees as a warning in the point-detector
tab, or what unticks or drops a result; 'noted' is text only (the export note). The flags of a fit (runsim.flags),
with the code that puts them where they are (DMCpyZEBRA):
  flagged:
  - 'failed': fit.success False: fit column 'failed' (gui/pointModel.py:250); unticked by Fit all
    (gui/pointTab.py:614).
  - each of fit.warnings, fit.areaWarnings among them (cclFit.py:1404): fit column 'check' (gui/pointModel.py:235);
    unticked by Fit all unless Area is trusted without the peak fit (gui/pointTab.py:612, 617).
  - 'badFit': cclFit.py:1393; fit column ', bad fit' (gui/pointModel.py:248).
  - 'shortScan', 'widthAtLimit', 'nearEnd': in the fit column through FLAG_CELL (gui/pointModel.py:224, 237-240).
  - 'broad component' (fit.broadUnder): fit column ', broad component' (gui/pointModel.py:244).
  noted:
  - 'noRoomForBroad': set by cclFit.py:1105; not in FLAG_CELL (gui/pointModel.py:224), not in fit.warnings; only
    words in the export note (gui/pointModel.py:202, 258; cclExport.py:229).
'refused' is a result with no number (a failed fit, or an Area not covered: cclFit.MIN_COVER).

    python metrics.py RESULTS.json [...]        prints a markdown table per cell and the flags that fired
"""
import json
import sys
from collections import Counter

import numpy as np

CLASSES = ('strong', 'medium', 'weak')
NOTED = ('noRoomForBroad',)          # text only: see the header


def flaggedOf(m):
    return [f for f in m['flags'] if f not in NOTED]


def _spread(v):
    return float(0.5 * (np.percentile(v, 84) - np.percentile(v, 16))) if len(v) else np.nan


def metrics(scans, row, method):
    """The metrics of one fit row and method over the scans of a cell (results.json 'scans')."""
    out, pulls, pullsAll, z, silent = {}, [], [], [], []
    flagged = noted = refused = 0
    for cls in CLASSES:
        r = [s['rows'][row][method]['I'] / s['truth'] for s in scans if s['cls'] == cls
             and not s['rows'][row][method]['refused']]
        out['ratio_median_' + cls] = float(np.median(r)) if r else np.nan
        out['ratio_spread_' + cls] = _spread(r)
        # the standard error of the median: sqrt(pi/2) x the robust sigma (IQR / 1.349) / sqrt(n); acceptance is in it
        out['ratio_median_se_' + cls] = float(1.2533 * (np.subtract(*np.percentile(r, [75, 25])) / 1.349)
                                              / np.sqrt(len(r))) if len(r) > 1 else np.nan
        out['n_' + cls] = len(r)
    for s in scans:
        m = s['rows'][row][method]
        flagged += bool(flaggedOf(m))
        noted += any(f in NOTED for f in m['flags'])
        refused += m['refused']
        if m['refused']:
            continue
        if s['cls'] == 'absent':
            z.append(m['I'] / m['sigma'])
            p = z[-1]
        else:
            p = (m['I'] - s['truth']) / m['sigma']
        pullsAll.append(p)
        if not flaggedOf(m):
            pulls.append(p)
            strong = s['truth'] > 20 * s['idealSigma']
            if abs(p) > 4 or (strong and abs(m['I'] / s['truth'] - 1) > 0.10):
                silent.append((s['cls'], s['index'], s['seed'], m['I'] / s['truth'] if s['truth'] else None, p))
    n = len(scans)
    out.update(pull_mean=float(np.mean(pulls)) if pulls else np.nan,
               pull_rms=float(np.sqrt(np.mean(np.square(pulls)))) if pulls else np.nan,
               pull_rms_all=float(np.sqrt(np.mean(np.square(pullsAll)))) if pullsAll else np.nan,
               z_mean=float(np.mean(z)) if z else np.nan, z_rms=float(np.sqrt(np.mean(np.square(z)))) if z else np.nan,
               false_peaks=float(np.mean(np.array(z) > 3)) if z else np.nan,
               flagged=flagged / n, noted=noted / n, refused=refused / n, silent=len(silent) / n, silentList=silent, n=n)
    return out


def flagTable(scans, row, method):
    """Which flag fired on which scans: flag -> list of (class, index, nu)."""
    out = {}
    for s in scans:
        for f in s['rows'][row][method]['flags']:
            out.setdefault(f, []).append((s['cls'], s['index'], s['nu']))
    return out


def main(paths):
    for path in paths:
        res = json.load(open(path))
        print('## %s (%s)  dat=%s  seconds %s  refit %s\n' % (res['cell'], res['axis'], res['dat'],
                                                              {k: round(v, 1) for k, v in res['seconds'].items()},
                                                              res['refit']))
        cols = ['ratio_median_strong', 'ratio_median_se_strong', 'ratio_spread_strong', 'ratio_median_medium',
                'ratio_median_se_medium', 'ratio_spread_medium', 'ratio_median_weak', 'ratio_median_se_weak',
                'ratio_spread_weak', 'pull_mean', 'pull_rms', 'pull_rms_all', 'z_mean', 'z_rms',
                'false_peaks', 'flagged', 'noted', 'refused', 'silent']
        print('| row | method | ' + ' | '.join(cols) + ' |')
        print('|---|---|' + '---|' * len(cols))
        for row in res['rows']:
            for method in res['methods']:
                m = metrics(res['scans'], row, method)
                print('| %s | %s | ' % (row, method) + ' | '.join('%.3f' % m[c] for c in cols) + ' |')
        print()
        for row in res['rows']:
            for method in res['methods']:
                m = metrics(res['scans'], row, method)
                ft = flagTable(res['scans'], row, method)
                if ft or m['silentList']:
                    print('- %s / %s: flags %s; silent %s' % (
                        row, method, {f: dict(Counter(c for c, _i, _nu in v)) for f, v in ft.items()},
                        m['silentList']))
        print()


if __name__ == '__main__':
    main(sys.argv[1:])
