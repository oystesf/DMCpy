# SPDX-License-Identifier: GPL-3.0-or-later
"""The report of the point-detector benchmark: one self-contained HTML file (styles inline, figures as base64 PNG; the
PNGs kept beside it), laid out as: header, one table per fit row and method (cells as rows,
the metrics of metrics.py with pass marks), figures (ratio_median per axis, pull histograms, flagged and silent per
axis), the silent failures and the run log.

    python report.py GRIDFOLDER OUT.html [--title TEXT]

Acceptance (the median in standard errors):
- ratio_median per class: |median - 1| in its standard errors: pass up to 2, amber up to 3, fail above; the absolute
  deviation is shown beside it (strong and medium against 3 %, weak against 15 %);
- 0.8 < pull_rms < 1.25 and |pull_mean| < 0.3; silent < 1 %; false-peak share z > 3 at most 1.5 %;
- flagged at most 5 % on clean cells; on hard cells (short with coverage under 0.8 is not known here: every short,
  neighbours, grain and model cell) at least 80 % of the results more than 20 % off are flagged;
- against the same row and method on the baseline cell: pull_rms and |pull_mean| at most 1.2 times the baseline's.
"""
import base64
import glob
import html
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402

HARD = ('short', 'neighbours', 'grain', 'model')
CLASSES = M.CLASSES
COLOURS = {'Area': '#1f5fa8', 'Area raw': '#7aa6d6', 'Function': '#c0392b', 'Area as pyzebra': '#2e8b57',
           'Function as pyzebra': '#b8860b'}


def load(folder):
    out = []
    for path in sorted(glob.glob(os.path.join(folder, '*', 'results.json'))):
        out.append(json.load(open(path)))
    return out


def offFlagged(scans, row, method):
    """Of the results more than 20 % off the truth (not absent, not refused), the share flagged."""
    off = [s for s in scans if s['cls'] != 'absent' and not s['rows'][row][method]['refused']
           and abs(s['rows'][row][method]['I'] / s['truth'] - 1) > 0.2]
    if not off:
        return np.nan, 0
    return float(np.mean([bool(M.flaggedOf(s['rows'][row][method])) for s in off])), len(off)


def marks(m, base, axis, offShare):
    """{metric: 'pass' | 'amber' | 'fail'} of one cell, row and method (base: the baseline's metrics)."""
    out = {}
    for cls in CLASSES:
        med, se = m['ratio_median_' + cls], m['ratio_median_se_' + cls]
        k = abs(med - 1) / se if se and np.isfinite(se) and se > 0 else np.inf
        out['ratio_median_' + cls] = 'pass' if k <= 2 else 'amber' if k <= 3 else 'fail'
    out['pull_rms'] = 'pass' if 0.8 < m['pull_rms'] < 1.25 else 'fail'
    out['pull_mean'] = 'pass' if abs(m['pull_mean']) < 0.3 else 'fail'
    out['silent'] = 'pass' if m['silent'] < 0.01 else 'fail'
    out['false_peaks'] = 'pass' if not m['false_peaks'] > 0.015 else 'fail'
    if axis in HARD:
        out['flagged'] = 'pass' if not offShare < 0.8 else 'fail'
    else:
        out['flagged'] = 'pass' if m['flagged'] <= 0.05 else 'fail'
    if base is not None:
        out['vs baseline'] = 'pass' if (m['pull_rms'] <= 1.2 * base['pull_rms'] and
                                        abs(m['pull_mean']) <= 1.2 * max(abs(base['pull_mean']), 1e-9)) else 'fail'
    return out


def png(fig, folder, name):
    path = os.path.join(folder, name + '.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return '<img alt="%s" style="max-width:100%%" src="data:image/png;base64,%s">' % (
        html.escape(name), base64.b64encode(buf.getvalue()).decode())


def style(ax):
    ax.tick_params(direction='in', top=True, right=True)


def axisFigure(cells, axis, methods, folder):
    """ratio_median +- its standard error per class against the cells of one axis (Fit all row), one line per method;
    the baseline as the first point."""
    group = [c for c in cells if c['cell'] == 'baseline'] + [c for c in cells if c['axis'] == axis]
    names = [c['cell'] for c in group]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, cls in zip(axes, CLASSES):
        for k, method in enumerate(methods):
            ms = [M.metrics(c['scans'], 'Fit all', method) for c in group]
            x = np.arange(len(group)) + (k - 2) * 0.06
            ax.errorbar(x, [m['ratio_median_' + cls] for m in ms], yerr=[m['ratio_median_se_' + cls] for m in ms],
                        fmt='o-', ms=3, lw=1, color=COLOURS[method], label=method)
        ax.axhline(1.0, color='0.5', lw=0.8)
        ax.set_xticks(np.arange(len(group)))
        ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_ylabel('median I / I_true (%s)' % cls)
        style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.subplots_adjust(wspace=0.35)
    return png(fig, folder, 'ratio_%s' % axis)


def pullFigure(cells, methods, folder):
    fig, axes = plt.subplots(1, len(methods), figsize=(3 * len(methods), 2.8))
    grid = np.linspace(-6, 6, 241)
    for ax, method in zip(axes, methods):
        pulls = []
        for c in cells:
            for s in c['scans']:
                m = s['rows']['Fit all'][method]
                if m['refused'] or M.flaggedOf(m) or not m['sigma'] > 0:
                    continue
                pulls.append((m['I'] - s['truth']) / m['sigma'])
        pulls = np.clip(pulls, -6, 6)
        ax.hist(pulls, bins=48, range=(-6, 6), density=True, color=COLOURS[method], alpha=0.7, label=method)
        ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color='k', lw=1, label='N(0,1)')
        ax.set_xlabel('pull')
        ax.legend(fontsize=7, frameon=False)
        style(ax)
    axes[0].set_ylabel('density')
    return png(fig, folder, 'pulls')


def shareFigure(cells, methods, folder):
    axes_ = sorted({c['axis'] for c in cells})
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    for ax, what in zip(axes, ('flagged', 'silent')):
        w = 0.8 / len(methods)
        for k, method in enumerate(methods):
            v = [np.mean([M.metrics(c['scans'], 'Fit all', method)[what] for c in cells if c['axis'] == a])
                 for a in axes_]
            ax.bar(np.arange(len(axes_)) + k * w, v, w, color=COLOURS[method], label=method)
        ax.set_xticks(np.arange(len(axes_)) + 0.4 - w / 2)
        ax.set_xticklabels(axes_, rotation=45, fontsize=8)
        ax.set_ylabel('mean share %s (Fit all)' % what)
        style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    return png(fig, folder, 'shares')


CSS = ('body{font-family:Segoe UI,Arial,sans-serif;margin:24px;max-width:1400px}table{border-collapse:collapse;'
       'font-size:11px;margin:8px 0 24px}td,th{border:1px solid #ccc;padding:2px 5px;text-align:right}'
       'th{background:#f2f2f2}td.l{text-align:left}.pass{background:#e3f4e3}.amber{background:#fdf1d6}'
       '.fail{background:#f8dcdc}h2{margin-top:32px}code{font-size:11px}')
COLUMNS = [('ratio_median_strong', 'strong'), ('ratio_median_medium', 'medium'), ('ratio_median_weak', 'weak'),
           ('pull_mean', 'pull mean'), ('pull_rms', 'pull rms'), ('pull_rms_all', 'pull rms all'),
           ('z_rms', 'z rms'), ('false_peaks', 'z>3'), ('flagged', 'flagged'), ('noted', 'noted'),
           ('refused', 'refused'), ('silent', 'silent')]


def table(cells, row, method, baseline):
    base = M.metrics(baseline['scans'], row, method) if baseline else None
    out = ['<table><tr><th>cell</th><th>axis</th><th>n</th>' + ''.join('<th>%s</th>' % h for _k, h in COLUMNS) +
           '<th>off &gt;20 %% flagged</th><th>vs baseline</th></tr>']
    for c in cells:
        m = M.metrics(c['scans'], row, method)
        share, nOff = offFlagged(c['scans'], row, method)
        mk = marks(m, base, c['axis'], share)
        tds = []
        for key, _h in COLUMNS:
            cls = mk.get(key, '')
            if key.startswith('ratio_median_'):
                k = key.split('_')[-1]
                text = '%.3f &plusmn; %.3f' % (m[key], m['ratio_median_se_' + k])
            else:
                text = '%.3f' % m[key]
            tds.append('<td class="%s">%s</td>' % (cls, text))
        tds.append('<td>%s</td>' % ('%.2f of %d' % (share, nOff) if nOff else '-'))
        tds.append('<td class="%s">%s</td>' % (mk.get('vs baseline', ''), mk.get('vs baseline', '-')))
        out.append('<tr><td class="l">%s</td><td class="l">%s</td><td>%d</td>%s</tr>' % (
            html.escape(c['cell']), html.escape(c['axis']), m['n'], ''.join(tds)))
    out.append('</table>')
    return '\n'.join(out)


def main(argv):
    folder, outPath = argv[0], argv[1]
    title = argv[argv.index('--title') + 1] if '--title' in argv else 'Point detector: simulated scans'
    cells = load(folder)
    order = {n: i for i, n in enumerate(__import__('pointsim').cells())}
    cells.sort(key=lambda c: order.get(c['cell'], 1e9))
    baseline = next((c for c in cells if c['cell'] == 'baseline'), None)
    methods = cells[0]['methods']
    figs = os.path.dirname(os.path.abspath(outPath))
    parts = ['<!DOCTYPE html><html><head><meta charset="utf-8"><title>%s</title><style>%s</style></head><body>' % (
        html.escape(title), CSS), '<h1>%s</h1>' % html.escape(title)]
    parts.append('<p>ZEBRA point detector (simulated omega scans in normal beam, .ccl and .dat files read with '
                 'cclRead), DMCpyZEBRA (the tree named below), fitted as the point-detector tab does. Truth: the '
                 'whole main peak, counts integrated over omega per standard monitor, no Lorentz factor. Rows: '
                 '"Fit all" (the tab\'s fits, its refit of the width model, and the fits again when it changed) '
                 'and "fixed" (the width model given, held). Metrics and acceptance (metrics.py and report.py), per '
                 'class of peak (strong, medium, weak, absent): the median of I/Itrue in its standard errors, '
                 'the pulls, and the shares flagged, refused and silent, as for the 2D benchmark. %d cells, '
                 '%d scans.</p>' % (
                     len(cells), sum(len(c['scans']) for c in cells)))
    parts.append('<h2>Figures</h2>')
    for axis in sorted({c['axis'] for c in cells} - {'baseline'}):
        parts.append('<h3>%s</h3>%s' % (html.escape(axis), axisFigure(cells, axis, methods, figs)))
    parts.append('<h3>pulls</h3><p>Fit all, unflagged and not refused, all cells pooled; values beyond +-6 are put at +-6.</p>' + pullFigure(cells, methods, figs))
    parts.append('<h3>flagged and silent</h3>' + shareFigure(cells, methods, figs))
    for row in cells[0]['rows']:
        for method in methods:
            parts.append('<h2>%s / %s</h2>' % (html.escape(row), html.escape(method)))
            parts.append(table(cells, row, method, baseline))
    parts.append('<h2>Refit of the width model (Fit all)</h2><table><tr><th>cell</th><th>weights</th><th>strong</th>'
                 '<th>a</th><th>b</th><th>taken</th><th>why kept</th></tr>')
    for c in cells:
        for weights, r in c['refit'].items():
            f = r.get('found', {})
            parts.append('<tr><td class="l">%s</td><td class="l">%s</td><td>%s</td><td>%.4f</td><td>%.4f</td>'
                         '<td>%s</td><td class="l">%s</td></tr>' % (
                             html.escape(c['cell']), weights, f.get('strong', ''), f.get('a', np.nan),
                             f.get('b', np.nan), 'yes' if r['words'] else 'no', html.escape(f.get('why', ''))))
    parts.append('</table><h2>Silent failures</h2><table><tr><th>cell</th><th>row</th><th>method</th><th>class</th>'
                 '<th>index</th><th>seed</th><th>I/Itrue</th><th>pull</th></tr>')
    for c in cells:
        for row in c['rows']:
            for method in methods:
                for cls, i, seed, ratio, p in M.metrics(c['scans'], row, method)['silentList']:
                    parts.append('<tr><td class="l">%s</td><td class="l">%s</td><td class="l">%s</td><td>%s</td>'
                                 '<td>%d</td><td>%d</td><td>%s</td><td>%.2f</td></tr>' % (
                                     html.escape(c['cell']), row, method, cls, i, seed,
                                     '%.3f' % ratio if ratio is not None else '-', p))
    parts.append('</table><h2>Run log</h2><table><tr><th>cell</th><th>dat</th><th>seconds per pass</th>'
                 '<th>total s</th></tr>')
    for c in cells:
        parts.append('<tr><td class="l">%s</td><td>%s</td><td class="l">%s</td><td>%.0f</td></tr>' % (
            html.escape(c['cell']), c['dat'], ', '.join('%s %.0f' % kv for kv in c['seconds'].items()), c['total']))
    parts.append('</table></body></html>')
    with open(outPath, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(parts))
    print(outPath, len(cells), 'cells')


if __name__ == '__main__':
    main(sys.argv[1:])
