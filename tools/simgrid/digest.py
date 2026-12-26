# SPDX-License-Identifier: GPL-3.0-or-later
"""A short digest of the done grid cells for the progress reports: per cell, row and method the median ratio per class as
(median - 1) in its standard errors, pull_mean, pull_rms, flagged, noted, refused, silent; and the refit per cell.

    python digest.py GRID_FOLDER [ROW]        markdown to stdout
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402


def main(folder, onlyRow=None):
    paths = sorted(glob.glob(os.path.join(folder, '*', 'results.json')))
    print('%d cells done\n' % len(paths))
    print('| cell | row | method | strong (m-1)/se | medium (m-1)/se | weak (m-1)/se | pull_mean | pull_rms | '
          'flagged | noted | refused | silent |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    refits = []
    for path in paths:
        res = json.load(open(path))
        refits.append((res['cell'], res['refit']))
        for row in res['rows']:
            if onlyRow and row != onlyRow:
                continue
            for method in res['methods']:
                m = M.metrics(res['scans'], row, method)
                cls = []
                for c in M.CLASSES:
                    med, se = m['ratio_median_' + c], m['ratio_median_se_' + c]
                    cls.append('%.3f (%+.1f)' % (med, (med - 1) / se if se > 0 else float('nan')))
                print('| %s | %s | %s | %s | %.2f | %.2f | %.3f | %.3f | %.3f | %d |' % (
                    res['cell'], row, method, ' | '.join(cls), m['pull_mean'], m['pull_rms'], m['flagged'],
                    m['noted'], m['refused'], round(m['silent'] * len(res['scans']))))
    print('\nrefit per cell:')
    for cell, refit in refits:
        print('- %s: %s' % (cell, refit))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
