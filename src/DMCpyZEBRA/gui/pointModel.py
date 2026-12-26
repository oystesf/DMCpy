# SPDX-License-Identifier: GPL-3.0-or-later
"""The settings of the Point detector tab that are seldom changed, in a pop-up: counts per monitor, fit range, the form of
the errors, the weights of the fit, Lorentz, hkl decimals of the export ("General"), the model of the fit: the peaks
and the table of the parameters of the background and the peaks ("Peaks and background"), and the width model of the
peaks (DMCpyZEBRA.pointWidth, "Peak width"); the window and k-vectors with which a skewed peak of two maxima is
checked for other reflections in its scan ("General"). Buttons, radio buttons and
boxes; no drop-down menus. The fit itself is DMCpyZEBRA.cclFit's."""
import copy
import math
import os
import textwrap
import warnings
from fractions import Fraction

from DMCpyZEBRA import cclExport, cclFit, cclRead, pointWidth
from DMCpyZEBRA.gui import dmc_gui as G

QtCore, QtWidgets = G.QtCore, G.QtWidgets

#: the two backgrounds that have a name: pyzebra's for a new fit, and a straight line free in slope and level
FLAT = {'slope': dict(value=0.0, vary=False, min=None, max=None), 'intercept': dict(value=None, vary=True, min=0.0, max=None)}
SLOPED = {'slope': dict(value=None, vary=True, min=None, max=None),
          'intercept': dict(value=None, vary=True, min=None, max=None)}
ENDS_TIP = ('The background is not fitted: it is the mean of the counts (per monitor) of this many points at each end\n'
            'of the scan, and the peaks are fitted on it; Area is the counts summed over the scan minus that level.\n'
            'For strong peaks that no peak model fits within the counting statistics (reduced chi2 far above 1),\n'
            'where a fitted background follows the misfit of the peak. The end points must be background only.')
COLUMNS = ('parameter', 'value', 'vary', 'min', 'max')
#: the size of the Settings pop-up the first time: room for the rows of two peaks; it can be dragged larger, and the tab
#: keeps the size it was left at
DIALOG_SIZE = (760, 700)
#: the settings of a new tab
DEFAULTS = {'monitor': cclRead.MONITOR, 'fitFrom': '', 'fitTo': '', 'areaError': cclFit.AREA_ERROR, 'lorentz': True,
            'rawArea': False, 'precision': 2, 'weights': cclFit.WEIGHT, 'width': dict(pointWidth.DEFAULT, auto=True),
            'neighbours': {'window': cclFit.NEIGHBOUR_WINDOW, 'kVectors': ''}}
#: what the check of a skewed peak with two maxima does, for its tooltips
NEIGHBOUR_TIP = ('A skewed peak with two maxima is one reflection, of their summed area, only when no other reflection\n'
                 'lies in its scan; else it is fitted as a Gaussian. Looked for with the UB of the file: every lattice\n'
                 'point (no centring left out) and its satellites +-k, other than the scan\'s own reflection. One is in the\n'
                 'scan when its omega is inside the fit range and its detector angles (gamma or 2theta, and nu) are within\n'
                 'the window of the scan\'s. Without a UB the two maxima are not kept either. Two maxima kept are\n'
                 'flagged "second maximum" in the fit column and the export note, with the weaker part\'s share of the\n'
                 'area and its offset in omega (a second grain or twin is added to the reflection).')
#: what the width model does, for its tooltip
WIDTH_TIP = ('The sigma of one Gaussian in an omega scan is held between 1/%g and %g times the sigma peaks have at\n'
             'the nu and gamma of the scan, sqrt(a^2 + (b sin|nu| / sin gamma)^2) (a only in bisecting), with no pull\n'
             'inside: no spike between two points, no peak so broad that it takes in the background. A scan whose peak\n'
             'gains no more than %g in deviance over the background alone has no peak: its intensity is that of a\n'
             'Gaussian of the model width at the middle of the fit range, of either sign (about 0, may be negative).\n'
             'A peak clearly broader or narrower than the model (a free fit gains more than %g) keeps its own width.\n'
             'Flags (fit column, export note, fit report): short scan (shorter than %g sigma of the peak) and width\n'
             'at limit; in the export note only, no room for a broad peak:\n%s.'
             % (cclFit.WIDTH_BOX, cclFit.WIDTH_BOX, cclFit.PEAK_CUT, cclFit.WIDTH_TENSION, cclFit.SHORT_SCAN,
                textwrap.fill(cclFit.broadText(), 110)))


def widthSummary(width):
    """The width model in a few words, for the line under the buttons."""
    if not width.get('use', True):
        return 'no width model'
    by = ''
    if width.get('direction'):
        by = ', by direction %s: %s' % (' '.join('%g' % v for v in width['direction']),
                                        's_perp %.4g, s_par %.4g' % (width['sPerp'], width['sPar'])
                                        if 'sPerp' in width and 'sPar' in width else 'not fitted yet')
    return 'width model a %.4g, b %.4g%s%s%s' % (width['a'], width['b'], (', bisecting %.4g' % width['aBi'])
                                                 if 'aBi' in width else '', by,
                                                 ' (refitted)' if width.get('auto') else '')


def directionOf(text):
    """The direction typed: three numbers h k l of the reciprocal lattice, not all 0 (fractions as 1/3 too), as a list;
    None when what is typed is no direction."""
    words = str(text).replace(',', ' ').split()
    try:
        vector = [float(Fraction(word)) for word in words]
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if len(vector) != 3 or not all(math.isfinite(v) for v in vector) or not any(vector):
        return None
    return vector


def kVectorsOf(text):
    """The k-vectors typed: a list of three numbers each (fractions as 1/3 too; several separated by ';'), [] for none;
    None when what is typed is no vector."""
    vectors = []
    for piece in str(text).split(';'):
        words = piece.replace(',', ' ').split()
        if not words:
            continue
        try:
            vector = [float(Fraction(word)) for word in words]
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        if len(vector) != 3 or not all(math.isfinite(v) for v in vector):
            return None
        vectors.append(vector)
    return vectors


def asNeighbours(value, default):
    """Saved settings of the check of two maxima: a window above 0 (degrees) and k-vectors as typed; what is missing or
    wrong takes the default."""
    value = value if isinstance(value, dict) else {}
    text = value.get('kVectors')
    return {'window': asNumber(value.get('window'), default['window'], positive=True),
            'kVectors': text.strip() if isinstance(text, str) and kVectorsOf(text) is not None else default['kVectors']}


def neighbours(opts):
    """What cclFit.fitScan takes as neighbours from the options of a tab: the window, and the k-vectors typed (None:
    none typed, those of the file)."""
    n = opts.get('neighbours') or DEFAULTS['neighbours']
    return {'window': n['window'], 'kVectors': kVectorsOf(n['kVectors']) or None}


def neighbourSummary(n):
    """The check of two maxima in a few words, for the line under the buttons."""
    k = kVectorsOf(n['kVectors'])
    return 'two maxima: window %g deg, %s' % (n['window'], ('k ' + n['kVectors']) if k else 'k of the file')


def asWidth(value, default):
    """Saved width model settings: a, b above 0, use and auto yes or no; what is missing or wrong takes the default."""
    value = value if isinstance(value, dict) else {}
    width = dict(default)
    width['a'] = asNumber(value.get('a'), default['a'], positive=True)
    width['b'] = asNumber(value.get('b'), default['b'])
    width['b'] = width['b'] if width['b'] >= 0 else default['b']
    width['use'] = asBool(value.get('use'), default['use'])
    width['auto'] = asBool(value.get('auto'), default.get('auto', True))
    width.pop('aBi', None)
    aBi = asNumber(value.get('aBi'), float('nan'), positive=True)
    if math.isfinite(aBi):
        width['aBi'] = aBi
    for key in ('source', 'peaks', 'rms', 'sourceBi', 'peaksBi', 'rmsBi'):
        if key in value and isinstance(value[key], (str, int, float)) and not isinstance(value[key], bool):
            width[key] = value[key]
    for key in ('direction', 'sPerp', 'sPar', 'rmsDir', 'peaksDir', 'sourceDir'):
        width.pop(key, None)
    direction = value.get('direction')
    if isinstance(direction, (list, tuple)) and directionOf(' '.join(str(v) for v in direction)) is not None:
        width['direction'] = directionOf(' '.join(str(v) for v in direction))
        sPerp, sPar = (asNumber(value.get(k), float('nan'), positive=True) for k in ('sPerp', 'sPar'))
        if math.isfinite(sPerp) and math.isfinite(sPar):
            width.update(sPerp=sPerp, sPar=sPar)
            for key in ('rmsDir', 'peaksDir', 'sourceDir'):
                if key in value and isinstance(value[key], (str, int, float)) and not isinstance(value[key], bool):
                    width[key] = value[key]
    return width
#: the tooltips of the weights of the fit
WEIGHT_TIPS = {
    'Poisson': 'Each point weighs by the error of the counts the fitted curve expects there (the square root, at least\n'
               '1 count), not of the counts it happened to get; the fit is made again with these errors until they no\n'
               'longer change. For counted neutrons this is the most likely fit (maximum likelihood) where the curve\n'
               'expects 1 count or more, and it has no bias: the weights do not follow the counts.',
    'as pyzebra': 'Each point weighs by the error of its own counts (the square root, 1 where nothing was counted), as\n'
                  'pyzebra 0.7.12 fits. The points that happened to count low then weigh more: on a few counts a point\n'
                  'the background ends about 1 count a point too low, and the Area of a weak peak is too high by that\n'
                  'over the scan. For comparison with pyzebra.'}


def endsBackground(n):
    """The background from n points at each end of the scan (cclFit.fitScan): flat, at their mean, not fitted."""
    return {'slope': dict(FLAT['slope']), 'intercept': dict(value=None, vary=False, min=None, max=None, ends=int(n))}


def backgroundText(settings):
    """'flat, at least 0', 'sloped', 'from N points at each end', or 'as set in the table'."""
    background = {n: settings[n] for n in ('slope', 'intercept')}
    if background['intercept'].get('ends'):
        return 'from %d points at each end' % background['intercept']['ends']
    if background == FLAT:
        return 'flat, at least 0'
    if background == SLOPED:
        return 'sloped'
    return 'as set in the table'


def summary(peaks, settings):
    text = backgroundText(settings)
    short = {'flat, at least 0': 'flat', 'sloped': 'sloped', 'as set in the table': 'own'}.get(text) or \
        'end-point (%d points at each end)' % settings['intercept']['ends']
    return '%s background + %s' % (short, ' + '.join(peaks))


def areaTip(settings):
    """The tooltip of Area for the background of the model: above the fitted background, or the end points."""
    ends = settings['intercept'].get('ends')
    return 'Area: %s.%s' % (cclExport.areaText(ends), '\nNo peak parameter enters it: a weak or absent peak keeps its '
                                                      'Area, which may be negative.' if ends else '')


#: what the width model did with a fit, in the words of the export note
WIDTH_WORDS = {'model': 'peak width held by the width model',
               'free': 'peak width fitted free (far from the width model)',
               'no peak': 'no peak: a Gaussian of the model width at the middle of the scan, of either sign',
               'shortScan': 'short scan (shorter than %g peak sigma: peak and background not told apart)'
                            % cclFit.SHORT_SCAN,
               'widthAtLimit': 'peak width at the upper limit of the width model (a broader peak loses intensity)',
               'noRoomForBroad': 'no room for a broad peak (scan shorter than %g model sigma)' % cclFit.NO_ROOM_FOR_BROAD,
               'nearEnd': 'peak near an end of the fit range (centre within %g peak sigma of it: part of the peak may '
                          'lie outside)' % cclFit.NEAR_END}
#: an Area tail-corrected, in the words of the export note
TAIL_WORDS = ('tail-corrected: the Area of this scan, whose width is held at the model, is divided by the share of the '
              'model Gaussian (fitted centre, held sigma) inside the scan')
#: a held scan that covers too little of its peak for a tail-corrected Area (cclFit.MIN_COVER)
NOT_COVERED_WORDS = ('%s: less than %g %% of the model Gaussian (fitted centre, held sigma) lies inside the scan, so '
                     'it has no Area (the raw in-range Area is in the Settings)' % (cclFit.NOT_COVERED_TEXT,
                                                                                    100 * cclFit.MIN_COVER))
#: a narrow peak on a broad hump, in the words of the export note
BROAD_WORDS = ('broad component under the peak (a narrow + broad pair fits clearly better; this one peak has the hump '
               'in its background)')
BROAD_USED_WORDS = 'narrow + broad: the intensity is the narrow part, the broad part is given beside it'
BROAD_KEPT_WORDS = 'narrow + broad asked, fitted as one Gaussian (no clear broad part: see the fit report)'
#: a sigma held at the model, in the words of the export note (with the scatter delta in %)
HELD_ERROR_WORDS = ('with counted errors, the error includes the width part (I at the model sigma x (1 +- %g %%), half '
                    'the spread, in quadrature)')
#: on the pages that fit with the settings of all scans: what is set by hand for one scan is not used there
HAND_NOTE = ('Scans set by hand on Integrate (This scan...) use their own values there only; here they are '
             'fitted with the settings of all scans.')
#: the flags of the width model, in the fit column
FLAG_CELL = {'shortScan': 'short scan', 'widthAtLimit': 'width at limit', 'nearEnd': 'near end'}
#: a fit the counts reject (cclFit badFit), in the words of the export note
SKEWED_WORDS = ('skewed peak asked, fitted as a Gaussian (a peak not strong enough, one the skewed peak does not fit '
                'clearly better, or two maxima with another reflection in the scan or no UB to look)')
BAD_FIT_WORDS = 'bad fit (chi2 above the counting errors, p < %g; errors not scaled up)' % cclFit.BAD_FIT_P


def fitCell(fit, byHand=False):
    """The fit column of a fitted scan: yes, check, no peak or failed, then its flags (and "by hand" when it was set by
    hand)."""
    if fit.success:
        cell = 'check' if fit.warnings else ('no peak' if fit.widthModel and fit.widthModel['choice'] == 'no peak'
                                             else 'yes')
        if fit.widthModel and fit.widthModel.get('flags'):
            cell = ', '.join([cell] + [FLAG_CELL[f] for f in fit.widthModel['flags'] if f in FLAG_CELL])
        elif not fit.widthModel and cclFit.nearEnd(fit):
            cell += ', ' + FLAG_CELL['nearEnd']                # where the centre sits: without the width model too
        if fit.skewed and fit.skewed.get('used') and fit.skewed.get('second'):
            cell += ', second maximum'
        if fit.broadUnder:
            cell += ', broad component'
        if fit.broad and fit.broad.get('used') and 'sloped' in fit.broad:
            cell += ', ' + cclFit.SLOPED_TEXT
        if fit.badFit:
            cell += ', bad fit'
    else:
        cell = 'failed'
    return cell + (', by hand' if byHand else '')


def fitDescription(fit):
    """A fit in the words of the export note: its background, peaks, the fit range asked for and its weights, and what
    the width model did."""
    text = cclExport.fitText(backgroundText(fit.settings), fit.peaks, cclExport.rangeText(*fit.requested), fit.weights)
    words = [WIDTH_WORDS[w] for w in (fit.widthModel['choice'],) + fit.widthModel.get('flags', ())] \
        if fit.widthModel else ([WIDTH_WORDS['nearEnd']] if cclFit.nearEnd(fit) else [])
    if fit.heldSpread:
        words.append(HELD_ERROR_WORDS % round(100 * fit.heldSpread['delta'], 2))
    asked = [SKEWED_WORDS] if fit.skewed and not fit.skewed['used'] else []
    if fit.skewed and fit.skewed.get('used') and fit.skewed.get('second'):
        asked = [cclFit.secondMaximumText(fit.skewed['second'])]
    if fit.broad:
        asked.append(BROAD_USED_WORDS if fit.broad['used'] else BROAD_KEPT_WORDS)
    if fit.broadUnder:
        words.append(BROAD_WORDS)
    return ', '.join([text] + asked + words + ([BAD_FIT_WORDS] if fit.success and fit.badFit else []))


def fitEach(parent, rows, fitOne, what='scan'):
    """Call fitOne(row) for each row, with a pop-up that says how far it is (what k of N) and has Cancel. The window is
    drawn between scans and the pop-up is window-modal, so that nothing in the window can change the scans under the
    fit; before the pop-up shows (half a second: a few scans need none), clicks wait. Returns the rows fitted, in order:
    all of them, or those before Cancel."""
    progress = QtWidgets.QProgressDialog('Fitting %d %ss...' % (len(rows), what), 'Cancel', 0, len(rows), parent)
    progress.setWindowTitle(G.APP_NAME)
    progress.setWindowModality(QtCore.Qt.WindowModal)
    progress.setMinimumDuration(500)
    done = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for i, row in enumerate(rows):
                progress.setValue(i)                       # once shown, this draws the window and sees Cancel
                if progress.wasCanceled():
                    break
                progress.setLabelText('Fitting %s %d of %d...' % (what, i + 1, len(rows)))
                QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents if progress.isVisible() else
                                                     QtCore.QEventLoop.ExcludeUserInputEvents)
                fitOne(row)
                done.append(row)
            if len(done) == len(rows):
                progress.setValue(len(rows))
    finally:
        progress.close()
        progress.deleteLater()
    return done


def cancelled(done, rows, what='scan'):
    """', cancelled after k of N scans' when Cancel stopped the fits, else ''."""
    return ', cancelled after %d of %d %ss (the fits done are kept)' % (len(done), len(rows), what) \
        if len(done) < len(rows) else ''


def writeExport(parent, base, texts, note, target, status):
    """Write an export (cclExport.write) and say what was written; a file of the target that an earlier export of the
    same name left there is named, and a file that cannot be written is said. The paths written, or []."""
    try:
        paths = cclExport.write(base, texts, note)
    except (IOError, OSError) as error:
        G.errorBox(parent, G.APP_NAME, 'Could not write the export %s:\n\n%s' % (base, error))
        return []
    status.emit('Point detector: written %s' % ', '.join(os.path.basename(p) for p in paths))
    old = cclExport.leftOver(base, paths, target)
    if old:
        G.noteBox(parent, G.APP_NAME, '%s in that folder %s from an earlier export: this export has no scans for %s, so '
                  '%s not written again. The note beside it, %s, says which files belong to it.' % (
                      ' and '.join(os.path.basename(p) for p in old), 'is' if len(old) == 1 else 'are',
                      'it' if len(old) == 1 else 'them', 'it was' if len(old) == 1 else 'they were',
                      os.path.basename(base + cclExport.NOTE_SUFFIX)))
    return paths


def withPeaks(peaks, settings, old=None):
    """The settings for these peaks: those of `settings` for the names that are there (peak i of `old` moved to the
    place `old` gives it), the defaults for the others."""
    result = cclFit.defaults(peaks)
    for name in ('slope', 'intercept'):
        result[name] = dict(settings[name])
    for i, j in (old or {}).items():
        for name in ('amplitude', 'centre', 'sigma', 'gamma', 'fraction'):
            source, target = name + cclFit.suffix(j), name + cclFit.suffix(i)
            if source in settings and target in result:
                result[target] = copy.deepcopy(settings[source])
                if result[target].get('tie'):
                    result[target]['tie'] = 'sigma' + cclFit.suffix(i)
    return result


def limit(text):
    """A fit limit typed in a box: a number, or None when empty; ValueError when it is neither."""
    text = text.strip()
    return float(text) if text else None


def fitRange(parent, opts):
    """(from, to) of the fit range of the options (None: the end of the scan), or None when one is not a number, which
    is said."""
    try:
        return limit(opts['fitFrom']), limit(opts['fitTo'])
    except (AttributeError, ValueError):
        G.errorBox(parent, G.APP_NAME, 'Not fitted: the fit range %r to %r is not two numbers (or empty for the ends of '
                   'the scan). Set it in Settings.' % (opts['fitFrom'], opts['fitTo']))
        return None


def asBool(value, default):
    """A saved yes or no: True/False, 1/0, or the words true/false, yes/no, on/off; else the default."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ('true', 'yes', 'on', '1'):
            return True
        if word in ('false', 'no', 'off', '0'):
            return False
    return default


def asNumber(value, default, positive=False):
    """A saved number: finite (and above 0 when positive); else the default."""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) and (number > 0 or not positive) else default


def asLimit(value, default):
    """A saved fit limit: '' or the text of a number; else the default."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return '%r' % float(value)
    if isinstance(value, str):
        try:
            limit(value)
            return value.strip()
        except ValueError:
            pass
    return default


def savedSize(value):
    """A saved size of the Settings pop-up: (width, height), whole numbers from 300 to 10000; else None."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 300 <= v <= 10000
            for v in value):
        return int(value[0]), int(value[1])
    return None


def savedParameter(saved, default):
    """One parameter of the model as saved (value, vary, min, max, tie); a key that is missing or of the wrong kind
    keeps its default, and a min not below the max gives both their defaults."""
    out = dict(default)
    for key in ('value', 'min', 'max'):
        if key in saved:
            out[key] = None if saved[key] is None else asNumber(saved[key], default.get(key))
    if 'vary' in saved:
        out['vary'] = asBool(saved['vary'], default['vary'])
    if 'tie' in saved and (saved['tie'] is None or isinstance(saved['tie'], str)):
        out['tie'] = saved['tie']
    ends = saved.get('ends')
    out.pop('ends', None)
    if isinstance(ends, (int, float)) and not isinstance(ends, bool) and ends == int(ends) and 1 <= ends <= 50:
        out['ends'] = int(ends)
    if out['min'] is not None and out['max'] is not None and out['min'] >= out['max']:
        out['min'], out['max'] = default['min'], default['max']
    return out


class ModelEditor(QtWidgets.QWidget):
    """The peaks and the parameter table; model() gives (peaks, settings) once read() has said yes."""

    def __init__(self, peaks, settings):
        super(ModelEditor, self).__init__()
        self.peaks, self.settings = list(peaks), copy.deepcopy(settings)
        outer = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.peakList = QtWidgets.QListWidget()
        self.peakList.setToolTip('The peaks of the model, in the order of their parameters (the second ends in _2, ...).')
        row.addWidget(self.peakList, 1)
        buttons = QtWidgets.QVBoxLayout()
        self.addButtons = {}
        for kind, tip in (('Gaussian', 'A Gaussian.'),
                          ('Voigt', 'A Voigt: gamma, the Lorentzian half width, equals sigma unless it is let vary.'),
                          ('pseudo-Voigt', 'A pseudo-Voigt: both parts of full width 2 sigma; fraction is the Lorentzian part.'),
                          (cclFit.SKEWED, 'A skewed peak, alone: two Gaussians of one area, centre (their centroid) and\n'
                                          'width each; share is the area of the second (of width sigmaB, shift from\n'
                                          'the first). Fitted only to strong peaks, and kept only where it fits clearly\n'
                                          'better than a Gaussian; else the Gaussian (the fit report says why).'),
                          (cclFit.NARROW_BROAD, 'A narrow peak on a broad hump, alone: two Gaussians at their own centres,\n'
                                                'the broad one ratio (at least %g) times as wide. The intensity is the narrow\n'
                                                'part; the broad part is given beside it (report, note of the export).\n'
                                                'Kept only where it fits clearly better than one Gaussian; else the\n'
                                                'Gaussian (the fit report says why).' % cclFit.BROAD_RATIO)):
            button = QtWidgets.QPushButton('Add %s' % kind)
            button.setToolTip(tip)
            button.clicked.connect(lambda checked=False, kind=kind: self.addPeak(kind))
            self.addButtons[kind] = button
            buttons.addWidget(button)
        remove = QtWidgets.QPushButton('Remove peak')
        remove.setToolTip('Remove the peak selected in the list (one is always left).')
        remove.clicked.connect(self.removePeak)
        buttons.addWidget(remove)
        row.addLayout(buttons)
        presets = QtWidgets.QVBoxLayout()
        presets.addWidget(QtWidgets.QLabel('background'))
        self.flatRadio = QtWidgets.QRadioButton('flat, at least 0')
        self.flatRadio.setToolTip('Slope fixed at 0, level at least 0: pyzebra\'s for a new fit.')
        self.slopedRadio = QtWidgets.QRadioButton('sloped')
        self.slopedRadio.setToolTip('Slope and level free.')
        self.flatRadio.clicked.connect(lambda: self._background(FLAT))
        self.slopedRadio.clicked.connect(lambda: self._background(SLOPED))
        self.endsRadio = QtWidgets.QRadioButton('from the end points')
        self.endsRadio.setToolTip(ENDS_TIP)
        self.endsSpin = G.spin(3, 1, 50, 1, None, 60)
        self.endsSpin.setToolTip('The points at each end of the scan whose mean is the background, when "from the end\n'
                                 'points" is chosen.')
        self.endsRadio.clicked.connect(lambda: self._background(endsBackground(self.endsSpin.value())))
        self.endsSpin.valueChanged.connect(self._ends)
        holder = QtWidgets.QHBoxLayout()
        holder.addWidget(QtWidgets.QLabel('points at each end'))
        holder.addWidget(self.endsSpin)
        holder.addStretch(1)
        reset = QtWidgets.QPushButton('Defaults')
        reset.setToolTip('Every parameter as for a new fit of these peaks.')
        reset.clicked.connect(self.reset)
        for widget in (self.flatRadio, self.slopedRadio, self.endsRadio):
            presets.addWidget(widget)
        presets.addLayout(holder)
        presets.addWidget(reset)
        presets.addStretch(1)
        row.addLayout(presets)
        outer.addLayout(row, 1)
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('value: where the fit starts, or the value of a fixed parameter; empty: from the scan.\n'
                              'min, max: bounds; empty: none (a centre stays inside the fit range, a sigma between\n'
                              '0 and its width). A fixed gamma of a Voigt equals its sigma when its value is empty.')
        outer.addWidget(self.table, 3)
        self._fill()

    def _fill(self):
        self.peakList.clear()
        self.peakList.addItems(['%d: %s' % (i + 1, kind) for i, kind in enumerate(self.peaks)])
        names = cclFit.parameterNames(self.peaks)
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            s = self.settings[name]
            item = QtWidgets.QTableWidgetItem(name)
            item.setFlags(QtCore.Qt.ItemIsEnabled)
            self.table.setItem(row, 0, item)
            for column, key in ((1, 'value'), (3, 'min'), (4, 'max')):
                self.table.setItem(row, column, QtWidgets.QTableWidgetItem('' if s[key] is None else '%.6g' % s[key]))
            vary = QtWidgets.QTableWidgetItem('')
            vary.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            vary.setCheckState(QtCore.Qt.Checked if s['vary'] else QtCore.Qt.Unchecked)
            self.table.setItem(row, 2, vary)
            if s.get('tie'):
                self.table.item(row, 1).setToolTip('fixed and empty: equal to %s' % s['tie'])
            if s.get('ends'):
                self.table.item(row, 1).setToolTip('fixed: the mean of %d points at each end of the scan' % s['ends'])
        self.table.resizeColumnsToContents()
        text = backgroundText(self.settings)
        ends = self.settings['intercept'].get('ends')
        for radio, checked in ((self.flatRadio, text == 'flat, at least 0'), (self.slopedRadio, text == 'sloped'),
                               (self.endsRadio, bool(ends))):
            radio.setAutoExclusive(False)
            radio.setChecked(checked)
            radio.setAutoExclusive(True)
        if ends:
            self.endsSpin.blockSignals(True)
            self.endsSpin.setValue(ends)
            self.endsSpin.blockSignals(False)

    def read(self):
        """The table into self.settings; False (and said) when a number cannot be read."""
        for row, name in enumerate(cclFit.parameterNames(self.peaks)):
            s = self.settings[name]
            for column, key in ((1, 'value'), (3, 'min'), (4, 'max')):
                text = self.table.item(row, column).text().strip()
                try:
                    s[key] = float(text) if text else None
                except ValueError:
                    G.errorBox(self, G.APP_NAME, '%s of %s is not a number: %r' % (key, name, text))
                    return False
            if s['min'] is not None and s['max'] is not None and s['min'] >= s['max']:
                G.errorBox(self, G.APP_NAME, 'The min of %s (%g) is not below its max (%g): it may run between them, '
                           'the lower first.' % (name, s['min'], s['max']))
                return False
            s['vary'] = self.table.item(row, 2).checkState() == QtCore.Qt.Checked
        return True

    def addPeak(self, kind):
        if not self.read():
            return
        peaks = self.peaks + [kind]
        self.settings = withPeaks(peaks, self.settings, {i: i for i in range(len(self.peaks))})
        self.peaks = peaks
        self._fill()

    def removePeak(self):
        row = self.peakList.currentRow()
        if len(self.peaks) < 2:
            G.errorBox(self, G.APP_NAME, 'A fit has one peak at least: add another peak before removing this one.')
            return
        if row < 0:
            G.errorBox(self, G.APP_NAME, 'Select the peak to remove in the list of peaks.')
            return
        if not self.read():
            return
        keep = [i for i in range(len(self.peaks)) if i != row]
        peaks = [self.peaks[i] for i in keep]
        self.settings = withPeaks(peaks, self.settings, {new: old for new, old in enumerate(keep)})
        self.peaks = peaks
        self._fill()

    def _background(self, preset):
        if self.read():
            self.settings.update(copy.deepcopy(preset))
            self._fill()

    def _ends(self, value):
        """The points at each end, when the background is from the end points."""
        if self.settings['intercept'].get('ends') and self.read():
            self.settings['intercept']['ends'] = int(value)
            self._fill()

    def reset(self):
        self.settings = cclFit.defaults(self.peaks)
        self._fill()

    def model(self):
        return list(self.peaks), copy.deepcopy(self.settings)


class SettingsDialog(QtWidgets.QDialog):
    """The settings of the tab: values() after OK gives a dict like DEFAULTS, with 'peaks' and 'settings' (the model).
    It opens at `size` (width, height; DIALOG_SIZE when None) and can be dragged larger by its edges or its size grip;
    the table and the list of peaks grow with it."""

    def __init__(self, parent, values, size=None):
        super(SettingsDialog, self).__init__(parent)
        self.setWindowTitle('Settings of the point detector')
        self.setSizeGripEnabled(True)
        outer = QtWidgets.QVBoxLayout(self)
        self.pages = QtWidgets.QTabWidget()
        outer.addWidget(self.pages)

        general = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(general)
        self.monitorSpin = G.spin(values['monitor'], 1.0, 1e10, 1000.0, 0, 120)
        self.monitorSpin.setToolTip('The counts, their errors and the intensities are given per this monitor:\n'
                                    'counts x (this monitor / the monitor of the scan).')
        form.addRow('counts per monitor', self.monitorSpin)
        self.fromEdit, self.toEdit = QtWidgets.QLineEdit(values['fitFrom']), QtWidgets.QLineEdit(values['fitTo'])
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        for edit, end in ((self.fromEdit, 'start'), (self.toEdit, 'end')):
            edit.setPlaceholderText(end)
            edit.setFixedWidth(80)
            edit.setToolTip('The fit uses the points where the scanned motor is from .. to (omega in degrees for a .ccl\n'
                            'file). Empty: the %s of the scan. The Area is summed over the whole scan all the same.' % end)
        for widget in (self.fromEdit, QtWidgets.QLabel('to'), self.toEdit):
            row.addWidget(widget)
        row.addStretch(1)
        form.addRow('fit from', holder)
        self.errorRadios = {}
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        for name, tip in (('counted', 'of Area from the errors of the counts, which enter the sum and, through the fit,\n'
                                      'the background (first order); of Function from the covariance of the fitted areas,\n'
                                      'with Poisson weights the counting errors, not scaled by the reduced chi2: a fit the\n'
                                      'counts reject (p < %g) is flagged bad fit instead (with the weights as pyzebra,\n'
                                      'scaled by sqrt(reduced chi2), as pyzebra does).' % cclFit.BAD_FIT_P),
                          ('as pyzebra', 'of Area the square root of the area, as pyzebra 0.7.12 gives it (not an error of the\n'
                                         'counts: it changes with the step and with the monitor the counts are given per);\n'
                                         'of Function the sum of the errors of the areas (the same as counted for one peak).')):
            radio = QtWidgets.QRadioButton(name)
            radio.setToolTip(tip)
            radio.setChecked(values['areaError'] == name)
            self.errorRadios[name] = radio
            row.addWidget(radio)
        row.addStretch(1)
        form.addRow('errors', holder)
        self.weightRadios = {}
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        for name in cclFit.WEIGHTS:
            radio = QtWidgets.QRadioButton(name)
            radio.setToolTip(WEIGHT_TIPS[name])
            radio.setChecked(values['weights'] == name)
            self.weightRadios[name] = radio
            row.addWidget(radio)
        row.addStretch(1)
        form.addRow('fit weights', holder)
        self.lorentzBox = QtWidgets.QCheckBox('Lorentz correction')
        self.lorentzBox.setChecked(values['lorentz'])
        self.lorentzBox.setToolTip('Divide the intensity and its error by the Lorentz factor:\n'
                                   '1 / (|sin gamma| cos nu) in normal beam, 1 / |sin 2theta| in bisecting.')
        form.addRow('', self.lorentzBox)
        self.rawAreaBox = QtWidgets.QCheckBox('raw in-range Area')
        self.rawAreaBox.setChecked(values.get('rawArea', False))
        self.rawAreaBox.setToolTip('Off (the default): the Area of a scan whose width is held at the model (a short scan)\n'
                                   'is divided by the share of the model Gaussian (fitted centre, held sigma) inside\n'
                                   'the scan, so that it is the whole peak ("tail-corrected"; counted errors only).\n'
                                   'On: that Area as counted, only the part of the peak inside the scan.')
        form.addRow('', self.rawAreaBox)
        self.precisionRadios = {}
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        for precision in cclExport.PRECISIONS:
            radio = QtWidgets.QRadioButton(str(precision))
            radio.setToolTip('Decimals of h, k and l that are not whole numbers (.incomm, .incol).')
            radio.setChecked(values['precision'] == precision)
            self.precisionRadios[precision] = radio
            row.addWidget(radio)
        row.addStretch(1)
        form.addRow('hkl decimals in the export', holder)
        start = values.get('neighbours') or DEFAULTS['neighbours']
        self.windowSpin = G.spin(start['window'], 0.01, 20.0, 0.1, 2, 100)
        self.windowSpin.setToolTip(NEIGHBOUR_TIP + '\n\nThe window: how far (degrees) the detector angles of another '
                                   'reflection may be from the scan\'s.')
        form.addRow('two maxima: window (deg)', self.windowSpin)
        self.kEdit = QtWidgets.QLineEdit(start['kVectors'])
        self.kEdit.setPlaceholderText('none: those of the file (its hkl that are not whole); e.g.  0 0 1/3   or   0 0 0.085')
        self.kEdit.setToolTip(NEIGHBOUR_TIP + '\n\nThe k-vectors (r.l.u.) of the satellites, several separated by ";". '
                              'Empty: those of the file,\neach hkl of it that is not whole less the nearest whole hkl.')
        form.addRow('two maxima: k-vectors', self.kEdit)
        self.pages.addTab(general, 'General')

        self.model = ModelEditor(values['peaks'], values['settings'])
        self.pages.addTab(self.model, 'Peaks and background')

        self.widthStart = dict(values.get('width') or DEFAULTS['width'])
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        self.widthBox = QtWidgets.QCheckBox('Hold the peak width near the width model')
        self.widthBox.setChecked(self.widthStart.get('use', True))
        self.widthBox.setToolTip(WIDTH_TIP)
        form.addRow('', self.widthBox)
        self.autoRadio = QtWidgets.QRadioButton('refitted to the strong peaks at each fit')
        self.autoRadio.setToolTip('After the scans are fitted, a and b are fitted to the strong peaks among them (Area above\n'
                                  '10 of its error, no warning, normal-beam omega scans of 10 or more points, the peak\n'
                                  'width its own), and the scans fitted again when they change. With fewer than %d such\n'
                                  'peaks, or fewer than %d at tilted nu, a and b stay as they are.'
                                  % (pointWidth.MIN_PEAKS, pointWidth.MIN_TILTED))
        self.typedRadio = QtWidgets.QRadioButton('as typed')
        self.typedRadio.setToolTip('a and b as typed here, not refitted.')
        (self.autoRadio if self.widthStart.get('auto', True) else self.typedRadio).setChecked(True)
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.autoRadio)
        row.addWidget(self.typedRadio)
        row.addStretch(1)
        form.addRow('a and b', holder)
        self.aSpin = G.spin(self.widthStart['a'], 0.0001, 10.0, 0.01, 4, 100)
        self.aSpin.setToolTip('The sigma of a peak at nu = 0, degrees of omega.')
        form.addRow('a (degrees)', self.aSpin)
        self.bSpin = G.spin(self.widthStart['b'], 0.0, 50.0, 0.05, 4, 100)
        self.bSpin.setToolTip('How the sigma grows with nu: b sin|nu| / sin gamma, degrees of omega (normal beam).')
        form.addRow('b (degrees)', self.bSpin)
        self.directionBox = QtWidgets.QCheckBox('width by direction')
        self.directionBox.setChecked(bool(self.widthStart.get('direction')))
        self.directionBox.setToolTip('Off (the default): the width model above. On: the strong peaks fit\n'
                                     'sigma^2 = s_perp^2 sin^2 psi + s_par^2 cos^2 psi, psi the angle of Q to the direction\n'
                                     'below (a stacking direction: 0 0 1 for c*), refitted with a and b at each fit; until\n'
                                     'that fit and for a file without a UB, the width model above.')
        form.addRow('', self.directionBox)
        self.directionEdit = QtWidgets.QLineEdit(' '.join('%g' % v for v in self.widthStart.get('direction', [0, 0, 1])))
        self.directionEdit.setToolTip('h k l of the reciprocal lattice: 0 0 1 for c*.')
        form.addRow('direction (h k l)', self.directionEdit)
        self.widthSource = QtWidgets.QLabel()
        self.widthSource.setWordWrap(True)
        form.addRow('from', self.widthSource)
        self._showSource(self.widthStart)
        defaultButton = QtWidgets.QPushButton('Defaults')
        defaultButton.setToolTip('a and b of the width model as the program gives them: %s.' % pointWidth.DEFAULT['source'])
        defaultButton.clicked.connect(self._widthDefaults)
        form.addRow('', defaultButton)
        self.pages.addTab(page, 'Peak width')
        self.widthPage = page

        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        outer.addWidget(box)
        self.resize(*(size or DIALOG_SIZE))

    def _showSource(self, width):
        rms = width.get('rms')
        self.widthSource.setText('%s%s%s' % (width.get('source', ''), (', scatter %.3g in ln sigma' % rms)
                                             if isinstance(rms, (int, float)) else '',
                                             ('; bisecting %.4g, %s' % (width['aBi'], width.get('sourceBi', '')))
                                             if 'aBi' in width else '') +
                                     (('; by direction s_perp %.4g, s_par %.4g, %s' % (
                                         width['sPerp'], width['sPar'], width.get('sourceDir', '')))
                                      if 'sPerp' in width and 'sPar' in width else ''))

    def _widthDefaults(self):
        self.widthStart = dict(pointWidth.DEFAULT, use=self.widthBox.isChecked(), auto=self.autoRadio.isChecked())
        self.aSpin.setValue(self.widthStart['a'])
        self.bSpin.setValue(self.widthStart['b'])
        self._showSource(self.widthStart)

    def widthValues(self):
        """The width model as set: a and b as shown (said to be typed when they were changed here)."""
        a, b = self.aSpin.value(), self.bSpin.value()
        width = dict(self.widthStart, a=a, b=b, use=self.widthBox.isChecked(), auto=self.autoRadio.isChecked())
        if abs(a - round(self.widthStart['a'], 4)) > 1e-9 or abs(b - round(self.widthStart['b'], 4)) > 1e-9:
            width.update(source='typed', peaks=None, rms=None)
        else:
            width.update(a=self.widthStart['a'], b=self.widthStart['b'])
        if self.directionBox.isChecked():
            direction = directionOf(self.directionEdit.text())
            if direction is None:
                return None
            if direction != self.widthStart.get('direction'):
                for key in ('sPerp', 'sPar', 'rmsDir', 'peaksDir', 'sourceDir'):
                    width.pop(key, None)
            width['direction'] = direction
        else:
            for key in ('direction', 'sPerp', 'sPar', 'rmsDir', 'peaksDir', 'sourceDir'):
                width.pop(key, None)
        return width

    def accept(self):
        if self.widthValues() is None:
            self.pages.setCurrentWidget(self.widthPage)
            G.errorBox(self, G.APP_NAME, 'The direction is three numbers h k l of the reciprocal lattice, not all 0 '
                       '(0 0 1 for c*).')
            return
        try:
            low, high = limit(self.fromEdit.text()), limit(self.toEdit.text())
        except ValueError:
            self.pages.setCurrentIndex(0)
            G.errorBox(self, G.APP_NAME, 'The fit range is two numbers, in the units of the scanned motor, or empty.')
            return
        if low is not None and high is not None and low >= high:
            self.pages.setCurrentIndex(0)
            G.errorBox(self, G.APP_NAME, 'The fit range runs from the lower value to the higher: from %g to %g holds no '
                       'point.' % (low, high))
            return
        if kVectorsOf(self.kEdit.text()) is None:
            self.pages.setCurrentIndex(0)
            G.errorBox(self, G.APP_NAME, 'A k-vector needs three numbers, e.g. "0 0 1/3"; several are separated by ";".'
                       '\n\nGot "%s".' % self.kEdit.text().strip())
            return
        if not self.model.read():
            self.pages.setCurrentIndex(1)
            return
        super(SettingsDialog, self).accept()

    def values(self):
        peaks, settings = self.model.model()
        return {'monitor': self.monitorSpin.value(), 'fitFrom': self.fromEdit.text().strip(),
                'fitTo': self.toEdit.text().strip(),
                'areaError': next(f for f, r in self.errorRadios.items() if r.isChecked()),
                'weights': next(w for w, r in self.weightRadios.items() if r.isChecked()),
                'lorentz': self.lorentzBox.isChecked(), 'rawArea': self.rawAreaBox.isChecked(),
                'precision': next(p for p, r in self.precisionRadios.items() if r.isChecked()),
                'peaks': peaks, 'settings': settings, 'width': self.widthValues(),
                'neighbours': {'window': self.windowSpin.value(), 'kVectors': self.kEdit.text().strip()}}
