# SPDX-License-Identifier: GPL-3.0-or-later
"""Integrated intensities of point-detector scans, written for FullProf and Jana.

One line per scan, in the order of the scans; scans whose hkl are whole numbers in one file, the others in a second:

    FullProf  .comm / .incomm   scan  h k l  I  sigma  angles
    Jana      .col / .incol     scan  h k l  I  sigma  angles  T  monitor

    scan     6 wide; a scan numbered 0 in the file is 1 (as in PSI's files)
    h k l    4 wide each when whole numbers, else 8 wide with 2, 3 or 4 decimals (the precision)
    I sigma  10 wide each, 2 decimals
    angles   8 wide each, 6 significant digits: gamma omega nu and the number after them in the scan line (normal
             beam), or 2theta omega chi phi (bisecting; Jana takes theta, half of 2theta); the scanned angle at the
             middle of its range
    T        8 wide, as Python writes the number; monitor 8 wide, a whole number without decimals

These are the columns of the files PSI's ZEBRA software writes; DMCpyZEBRA's own are compared with them byte for byte.
The files hold nothing else, so the intensity method, the form of the error, Lorentz and the monitor are written in a
note beside them (NOTE_SUFFIX).
"""
import datetime
import os

import numpy as np

from DMCpyZEBRA.cclRead import MOTOR_ANGLES, OMEGA_MOTORS

#: the files of each target: whole-number hkl, the others
TARGETS = {'FullProf': ('.comm', '.incomm'), 'Jana': ('.col', '.incol')}
PRECISIONS = (2, 3, 4)
#: the note written beside the export
NOTE_SUFFIX = '_export.txt'


def wavelengthText(wavelength):
    """'1.178 AA', or 'wavelength not in the file' (None)."""
    return 'wavelength not in the file' if wavelength is None else '%.3f AA' % wavelength


def fileWavelength(f):
    """The wavelength of a file (AA), or None when it is not known."""
    return float(f.wavelength) if f.wavelength is not None and np.isfinite(f.wavelength) else None


def fileText(f):
    """A file in the note: its name and wavelength."""
    return '%s (%s)' % (f.name, wavelengthText(fileWavelength(f)))


def alongOmega(scan):
    """Whether a scan moves omega (om or o2t): only then is its intensity the integral over omega, divided by the Lorentz
    factor of an omega scan, that FullProf and Jana take; a .dat scan along h, phi or the temperature is not."""
    return scan.motor in OMEGA_MOTORS


def notAlongOmega(scans):
    """Why these scans are not written: '2 ticked scans along h and phi, not omega'."""
    return '%d ticked scan%s along %s, not omega' % (len(scans), '' if len(scans) == 1 else 's',
                                                     ' and '.join(sorted({s.motor for s in scans})))


def _angles(scan, target):
    """The angle columns of a scan."""
    names = ('gamma', 'omega', 'nu') if scan.mode == 'nb' else ('twoTheta', 'omega', 'chi', 'phi')
    moved = MOTOR_ANGLES.get(scan.motor)
    values = []
    for name in names:
        value = (scan.x.min() + scan.x.max()) / 2.0 if name == moved else scan.angles[name]
        if name == 'twoTheta' and target == 'Jana':
            value /= 2.0
        values.append(value)
    if scan.mode == 'nb':
        values.append(scan.extra[0] if scan.extra else 0.0)
    return values


def _monitor(monitor):
    monitor = float(monitor)
    return int(monitor) if monitor.is_integer() else monitor


def line(scan, intensity, error, target, precision=2, monitor=100000):
    """The line of one scan."""
    number = 1 if scan.number == 0 else scan.number
    if scan.integral:
        hkl = '%4d%4d%4d' % tuple(int(v) for v in np.round(scan.hkl))
    else:
        hkl = ('%8.*f' * 3) % (precision, scan.hkl[0], precision, scan.hkl[1], precision, scan.hkl[2])
    text = '%6d' % number + hkl + '%10.2f%10.2f' % (intensity, error) + ''.join('%8g' % v for v in _angles(scan, target))
    if target == 'Jana':
        text += format(scan.temperature, '8') + format(_monitor(monitor), '8')
    return text + '\n'


def contents(scans, intensities, target, precision=2, monitor=100000):
    """{extension: text} of the export of these scans with their (I, sigma); an extension without scans is left out."""
    if target not in TARGETS:
        raise ValueError('the export is for %s, not %r' % (' or '.join(TARGETS), target))
    if precision not in PRECISIONS:
        raise ValueError('the precision of hkl is %s decimals, not %r' % (', '.join(map(str, PRECISIONS)), precision))
    whole, other = TARGETS[target]
    texts = {whole: '', other: ''}
    for scan, (intensity, error) in zip(scans, intensities):
        texts[whole if scan.integral else other] += line(scan, intensity, error, target, precision, monitor)
    return {ext: text for ext, text in texts.items() if text}


def difference(first, second):
    """(I, sigma) of first - second: the intensities subtracted, the errors added in quadrature."""
    return first[0] - second[0], float(np.sqrt(first[1] ** 2 + second[1] ** 2))


def compareContents(pairs, target, precision=2, monitor=100000):
    """{extension: text} of the export of a difference: pairs of (scan, (I, sigma), (I, sigma) of the scan subtracted);
    each line has the hkl, angles, T of the scan the other is subtracted from."""
    return contents([scan for scan, _, _ in pairs], [difference(a, b) for _, a, b in pairs], target, precision, monitor)


def rangeText(fitFrom, fitTo):
    """'the whole scan', or 'fitted from A to B' ('the start', 'the end' where not set)."""
    if fitFrom is None and fitTo is None:
        return 'the whole scan'
    return 'fitted from %s to %s' % ('the start' if fitFrom is None else '%g' % fitFrom,
                                     'the end' if fitTo is None else '%g' % fitTo)


#: the weights of a fit (cclFit.WEIGHTS) in words
WEIGHTS_TEXT = {'Poisson': 'Poisson weights (from the fitted curve)',
                'as pyzebra': 'weights as pyzebra (from the counts; the errors of the fit scaled by sqrt(reduced chi2), '
                              'as pyzebra does)'}


def fitText(background, peaks, fitRange, weights=None):
    """A fit in words: 'linear background (flat, at least 0) + Gaussian, the whole scan, Poisson weights (...)'; the
    weights left out when None."""
    text = 'linear background (%s) + %s, %s' % (background, ' + '.join(peaks), fitRange)
    return text if weights is None else '%s, %s' % (text, WEIGHTS_TEXT[weights])


def fitLine(descriptions):
    """The note's line on the fits of what is written (one fitText each): the one fit, or each with its number of scans
    when they are not all fitted the same way."""
    counts = {}
    for d in descriptions:
        counts[d] = counts.get(d, 0) + 1
    if len(counts) <= 1:
        return 'fit: %s' % (descriptions[0] if descriptions else 'none')
    return 'fit, not the same for every scan: ' + '; '.join('%d scan%s: %s' % (n, '' if n == 1 else 's', d)
                                                           for d, n in counts.items())


def leftOver(base, written, target):
    """Files of the target beside base that this export did not write (left from an earlier export of that name)."""
    return [base + ext for ext in TARGETS[target] if base + ext not in written and os.path.exists(base + ext)]


def areaText(ends=None):
    """What Area is: above a fitted background (ends None), or above the mean of `ends` points at each end."""
    if ends:
        return ('the plain sum of the counts over the scan (each count times its step) minus the mean of the %d points '
                'at each end' % ends)
    return 'Simpson sum of the counts over the scan minus the fitted background'


def _byScan(texts):
    """One text, or each with its number of scans when they differ."""
    counts = {}
    for t in texts:
        counts[t] = counts.get(t, 0) + 1
    if len(counts) == 1:
        return next(iter(counts))
    return 'not the same for every scan: ' + '; '.join('%d scan%s: %s' % (n, '' if n == 1 else 's', t)
                                                       for t, n in counts.items())


def _areaLines(ends, areaError):
    """The intensity and the error of Area, from the ends of the background of each scan written (None: fitted)."""
    ends = list(ends) or [None]
    intensity = 'Area, ' + _byScan([areaText(e) for e in ends])
    if areaError != 'counted':
        return intensity, 'as pyzebra, the square root of the area'
    kinds = {bool(e) for e in ends}
    background = 'the fitted background' if kinds == {False} else 'the mean of the end points (an end point is in ' \
        'both)' if kinds == {True} else 'the background (fitted, or the mean of the end points)'
    return intensity, 'counted, from the errors of the counts through the sum and %s' % background


def note(scans, target, precision, monitor, method, areaError, lorentzCorrection, background, fitRange, files, version='',
         peaks=('Gaussian',), compare='', fits=None, ends=(), leftOut=(), widths=None):
    """What the export is: the text of the note beside it; compare: what was subtracted from what, for a difference;
    fits: the fitText of each scan written (then background, fitRange and peaks are not used); ends: the points at each
    end of the background of each scan written (None, or none given: a fitted background); leftOut: what was not
    written, and why, a line each; widths: the widthModel of each scan written (cclFit.fitScan; None for a scan
    without), for the span of each in model sigma and its flags."""
    whole = sum(1 for s in scans if s.integral)
    written = [ext for ext, n in zip(TARGETS[target], (whole, len(scans) - whole)) if n] if target in TARGETS else []
    if method == 'Area':
        intensity, error = _areaLines(ends, areaError)
    else:
        intensity = 'Function, the sum of the areas of the fitted peaks'
        error = ('counted, from the covariance of the fitted areas: with Poisson weights the counting errors, not '
                 'scaled by the reduced chi2 (a fit the counts reject is flagged bad fit instead)'
                 if areaError == 'counted' else
                 'as pyzebra, the sum of the errors of the fitted areas')
    lines = ['Exported by DMCpyZEBRA %s (Point detector tab), %s' % (version, datetime.datetime.now().strftime('%Y-%m-%d %H:%M')),
             'files: %s' % ', '.join(files),
             'target: %s (%s), hkl with %d decimals where they are not whole numbers' % (
                 target, ', '.join(TARGETS[target]), precision),
             'scans: %d (%d with whole-number hkl, %d others)' % (len(scans), whole, len(scans) - whole),
             'intensity: %s' % intensity,
             'error: %s' % error,
             'Lorentz correction: %s' % ('yes, divided by 1 / (|sin gamma| cos nu), or 1 / |sin 2theta| in bisecting'
                                         if lorentzCorrection else 'no'),
             'per monitor: %g' % monitor,
             fitLine(fits) if fits is not None else 'fit: %s' % fitText(background, peaks, fitRange),
             'written: %s%s' % (', '.join(written) or 'nothing', ''.join('; no scans for %s' % ext for ext in TARGETS.get(
                 target, ()) if ext not in written))]
    lines += ['left out: %s' % text for text in leftOut]
    if compare:
        lines.append('difference: %s; the intensities subtracted, the errors added in quadrature; hkl, angles and T of '
                     'the first named' % compare)
    if widths is not None and any(w for w in widths):
        from DMCpyZEBRA import cclFit
        lines.append('width model: %s' % cclFit.broadText())
        lines.append('span of each scan in model sigma (and its flags), in the order written:')
        for scan, w in zip(scans, widths):
            if w:
                lines.append('  %s #%d: %.1f%s' % (getattr(scan.source, 'name', ''), scan.number, w['modelSpan'],
                                                   ''.join('; ' + cclFit.FLAG_TEXT[f] for f in w.get('flags', ()))))
    return '\n'.join(lines) + '\n'


def write(base, texts, noteText):
    """Write base + each extension and the note, with the line ends of the system (CR LF on Windows, as pyzebra's
    files there); return the paths written."""
    paths = []
    for ext, text in texts.items():
        paths.append(base + ext)
        with open(paths[-1], 'w') as fh:
            fh.write(text)
    paths.append(base + NOTE_SUFFIX)
    with open(paths[-1], 'w') as fh:
        fh.write(noteText)
    return paths


def paramStudyContents(entries, monitor=None):
    """The text of a parameter study: entries of (parameter, ScanFit, file name), in order. A header of 'param', every
    fit parameter (lmfit's names, ScanFit.exportParameters, per `monitor`: each fit's own when None) and 'std_' it, and
    'file'; one line per scan: the parameter (12 wide), each value and error (20 wide), 2 decimals, left-aligned, and the
    name of its file. A scan without a fit is left out. The columns of pyzebra 0.7.12's export, compared byte for
    byte."""
    lines = []
    for parameter, fit, name in entries:
        if fit is None or not fit.success:
            continue
        values = fit.exportParameters(monitor)
        if not lines:
            lines.append('%-12s' % 'param' + ''.join('%-20s%-20s' % (n, 'std_' + n) for n, _, _ in values) + 'file\n')
        lines.append('%-12.2f' % parameter + ''.join('%-20.2f%-20.2f' % (v, e) for _, v, e in values) + name + '\n')
    return ''.join(lines)
