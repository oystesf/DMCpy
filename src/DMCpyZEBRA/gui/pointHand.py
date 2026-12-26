# SPDX-License-Identifier: GPL-3.0-or-later
"""One scan of the Point detector tab set by hand (the settings of one peak changed by itself; the same
pop-up as the Integrate tab's for one reflection).

What is set is kept per scan, under the name of its file and its scan number (Append can bring the same hkl from several
files; a merged scan keeps the key of its first): its fit range, the centre and the sigma of its (first) peak held, a
width free of the width model, a flat or sloped background, and points left out. An empty box of the pop-up is
automatic, the value of the fit shown greyed in it. Preview fits with what is typed and keeps nothing; Apply keeps it,
fits the scan again and closes; Reset this scan forgets it. The row says "by hand" in the fit column, the note of the
export lists what is set; "by hand" alone never unticks a row.
"""
import copy

import numpy as np

from DMCpyZEBRA import cclFit
from DMCpyZEBRA.gui import dmc_gui as G
from DMCpyZEBRA.gui import pointModel

QtCore, QtWidgets = G.QtCore, G.QtWidgets

#: the boxes of numbers: name, label, tip
BOXES = (('fitFrom', 'fit from', 'The start of the fit range of this scan (in its motor).'),
         ('fitTo', 'fit to', 'The end of the fit range of this scan.'),
         ('centre', 'centre', 'The centre of the peak, held there. Empty: fitted.'),
         ('sigma', 'sigma', 'The sigma of the peak, held there (FWHM = 2.3548 sigma). Empty: the width model, as for\n'
                            'every scan (or fitted free with the tick below).'))
BACKGROUNDS = ('flat', 'sloped')


def key(scan):
    """The key of a scan in byHand: the name of its file and its scan number."""
    return '%s#%d' % (scan.source.name, scan.number)


def _number(value, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(value)
    if positive and value <= 0:
        raise ValueError(value)
    return float(value)


def asEntry(entry):
    """An entry of byHand as it may be kept, or None when any of it is broken."""
    if not isinstance(entry, dict):
        return None
    kept = {}
    try:
        for name in ('fitFrom', 'fitTo', 'centre'):
            if entry.get(name) is not None:
                kept[name] = _number(entry[name])
        if entry.get('sigma') is not None:
            kept['sigma'] = _number(entry['sigma'], positive=True)
        if entry.get('free'):
            kept['free'] = True
        if entry.get('broad'):
            kept['broad'] = True
        if entry.get('background') is not None:
            if entry['background'] not in BACKGROUNDS:
                return None
            kept['background'] = entry['background']
        if entry.get('dropped'):
            if not isinstance(entry['dropped'], list):
                return None
            kept['dropped'] = [_number(v) for v in entry['dropped']]
    except ValueError:
        return None
    if 'fitFrom' in kept and 'fitTo' in kept and not kept['fitFrom'] < kept['fitTo']:
        return None
    return kept or None


def asByHand(blob):
    """byHand from the settings file: {key: entry}, broken entries left out."""
    found = {}
    for name, entry in (blob.items() if isinstance(blob, dict) else ()):
        kept = asEntry(entry)
        if isinstance(name, str) and kept:
            found[name] = kept
    return found


def entryText(entry):
    """What is set by hand, in words (the fit report and the note of the export)."""
    words = []
    if 'fitFrom' in entry or 'fitTo' in entry:
        words.append('fit range %s to %s' % ('%g' % entry['fitFrom'] if 'fitFrom' in entry else 'start',
                                             '%g' % entry['fitTo'] if 'fitTo' in entry else 'end'))
    if 'centre' in entry:
        words.append('centre %g held' % entry['centre'])
    if 'sigma' in entry:
        words.append('sigma %g held' % entry['sigma'])
    elif entry.get('free'):
        words.append('width free of the width model')
    if entry.get('broad'):
        words.append('narrow + broad')
    if 'background' in entry:
        words.append('%s background' % entry['background'])
    if entry.get('dropped'):
        words.append('points left out at %s' % ', '.join('%g' % v for v in entry['dropped']))
    return 'set by hand: ' + '; '.join(words)


def _held(settings, name, value):
    settings[name] = dict(settings[name], value=value, vary=False)
    settings[name].pop('tie', None)


def handFit(scan, entry, monitor, fitFrom, fitTo, settings, peaks, weights, width, neighbours):
    """(fit, the scan fitted) of a scan with an entry of byHand over the settings of the tab: the scan fitted is a copy
    without the points left out (the scan itself when none are)."""
    settings = copy.deepcopy(settings)
    if 'centre' in entry:
        _held(settings, 'centre', entry['centre'])
    if 'sigma' in entry:
        _held(settings, 'sigma', entry['sigma'])
    if entry.get('background') == 'sloped':
        settings.update(copy.deepcopy(pointModel.SLOPED))
    elif entry.get('background') == 'flat':
        flat = cclFit.defaults()
        settings['slope'] = dict(flat['slope'])
        settings['intercept'] = dict(flat['intercept'])
    if entry.get('free') or 'sigma' in entry:
        width = None
    if entry.get('broad'):
        peaks = (cclFit.NARROW_BROAD,)
    fitted = scan
    if entry.get('dropped'):
        step = abs(scan.step) if scan.step else np.min(np.abs(np.diff(scan.x))) if scan.points > 1 else 1.0
        keep = np.ones(scan.points, dtype=bool)
        for value in entry['dropped']:
            keep &= np.abs(scan.x - value) > 0.25 * step
        fitted = copy.copy(scan)
        fitted.setPoints(scan.x[keep], scan.counts[keep],
                         None if scan.givenErrors is None else scan.givenErrors[keep], scan.monitor,
                         None if scan.givenScale is None else scan.givenScale[keep])
    fit = cclFit.fitScan(fitted, monitor, entry.get('fitFrom', fitFrom), entry.get('fitTo', fitTo), settings, peaks,
                         weights, width, neighbours, broadTest=True)
    return fit, fitted


class ByHandDialog(QtWidgets.QDialog):
    """The pop-up of one scan (see the module): the boxes on the left, the scan with its fit before (grey) and after
    (in colour) on the right, I +- sigma and the fit column of both under it; Preview, Apply, Reset this scan, Cancel."""

    def __init__(self, tab, row):
        super(ByHandDialog, self).__init__(tab)
        self.tab, self.row = tab, row
        self.scan = tab.scans[row]
        self.key = key(self.scan)
        self.before = tab.fits.get(row)
        self.beforeScan = getattr(self.before, 'byHandScan', None) or self.scan
        self.after, self.afterScan = None, None
        entry = tab.byHand.get(self.key, {})
        self.dropped = list(entry.get('dropped', []))
        self.setWindowTitle('(%s)  %s scan %d  %s' % (self.scan.hklText(), self.scan.source.name, self.scan.number,
                                                      pointModel.summary(tab.peaks, tab.modelSettings)))
        automatic = self._automatic()
        left = QtWidgets.QVBoxLayout()
        self.edits = {}
        for title, names in (('fit range', ('fitFrom', 'fitTo')), ('peak', ('centre', 'sigma'))):
            group = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(group)
            for name in names:
                label, tip = [(l, t) for n, l, t in BOXES if n == name][0]
                edit = QtWidgets.QLineEdit('' if entry.get(name) is None else '%.10g' % entry[name])
                edit.setPlaceholderText(automatic.get(name, ''))
                edit.setToolTip(tip + '\nEmpty: automatic, the value shown greyed.')
                edit.setMaximumWidth(110)
                self.edits[name] = edit
                form.addRow(label, edit)
            if title == 'peak':
                self.freeBox = QtWidgets.QCheckBox('free width')
                self.freeBox.setToolTip('Fit the width of this peak free of the width model (when no sigma is typed).')
                self.freeBox.setChecked(bool(entry.get('free')))
                form.addRow(self.freeBox)
                self.broadBox = QtWidgets.QCheckBox('narrow + broad')
                self.broadBox.setToolTip('Fit this scan as a narrow peak on a broad hump: the intensity is the narrow\n'
                                         'part, the broad part is given beside it (kept only where it fits clearly\n'
                                         'better than one Gaussian).')
                self.broadBox.setChecked(bool(entry.get('broad')))
                form.addRow(self.broadBox)
            left.addWidget(group)
        group = QtWidgets.QGroupBox('background')
        column = QtWidgets.QVBoxLayout(group)
        self.flatRadio = QtWidgets.QRadioButton('flat')
        self.slopedRadio = QtWidgets.QRadioButton('sloped')
        self.flatRadio.setToolTip('A flat background for this scan.')
        self.slopedRadio.setToolTip('A sloped background for this scan.')
        self.modelBackground = 'sloped' if tab.modelSettings.get('slope', {}).get('vary') else 'flat'
        (self.slopedRadio if entry.get('background', self.modelBackground) == 'sloped' else self.flatRadio).setChecked(True)
        column.addWidget(self.flatRadio)
        column.addWidget(self.slopedRadio)
        left.addWidget(group)
        group = QtWidgets.QGroupBox('points left out')
        column = QtWidgets.QVBoxLayout(group)
        self.droppedLabel = QtWidgets.QLabel()
        self.droppedLabel.setWordWrap(True)
        self.droppedLabel.setToolTip('A click on a point in the plot leaves it out; a second click takes it back.')
        column.addWidget(self.droppedLabel)
        left.addWidget(group)
        left.addStretch(1)
        self.canvas = G.Canvas(self, 6.5, 5.0)
        self.canvas.canvas.mpl_connect('button_press_event', self._clicked)
        self.numbers = QtWidgets.QLabel()
        self.numbers.setFont(G.monospace())
        self.numbers.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.canvas, 1)
        right.addWidget(self.numbers)
        body = QtWidgets.QHBoxLayout()
        body.addLayout(left)
        body.addLayout(right, 1)
        self.previewButton = QtWidgets.QPushButton('Preview')
        self.previewButton.setToolTip('Fit with what is set and show it, before (grey) and after (in colour);\n'
                                      'nothing is kept.')
        self.applyButton = QtWidgets.QPushButton('Apply')
        self.applyButton.setToolTip('Keep what is set for this scan, fit it again and close.')
        self.resetButton = QtWidgets.QPushButton('Reset this scan')
        self.resetButton.setToolTip('Back to automatic for this scan; fit it again and close.')
        self.resetButton.setEnabled(self.key in tab.byHand)
        self.cancelButton = QtWidgets.QPushButton('Cancel')
        self.previewButton.clicked.connect(self.preview)
        self.applyButton.clicked.connect(self.apply)
        self.resetButton.clicked.connect(self.reset)
        self.cancelButton.clicked.connect(self.reject)
        for button in (self.applyButton, self.resetButton, self.cancelButton):
            button.setAutoDefault(False)
        self.previewButton.setDefault(True)
        buttons = QtWidgets.QHBoxLayout()
        for button in (self.previewButton, self.applyButton, self.resetButton):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self.cancelButton)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addLayout(body, 1)
        outer.addLayout(buttons)
        self.resize(1050, 660)
        self._draw()

    def _automatic(self):
        """The values of the fit there is, greyed in the empty boxes."""
        fit = self.before
        if fit is None or not fit.success:
            return {'fitFrom': '%.4g' % self.scan.x.min(), 'fitTo': '%.4g' % self.scan.x.max()}
        return {'fitFrom': '%.4g' % fit.fitFrom, 'fitTo': '%.4g' % fit.fitTo, 'centre': '%.4f' % fit.values['centre'],
                'sigma': '%.4f' % fit.values['sigma']}

    def setting(self):
        """What the pop-up says, as an entry of byHand ({} when all is automatic); ValueError that names the box."""
        values = {}
        for name, label, _tip in BOXES:
            text = self.edits[name].text().strip()
            if not text:
                continue
            try:
                value = float(text)
            except ValueError:
                raise ValueError('"%s" is not a number (%s).' % (text, label))
            if not np.isfinite(value) or (name == 'sigma' and value <= 0):
                raise ValueError('%s cannot be %s.' % (label, text))
            values[name] = value
        if 'fitFrom' in values and 'fitTo' in values and not values['fitFrom'] < values['fitTo']:
            raise ValueError('The fit range must run from a smaller to a larger value.')
        if self.freeBox.isChecked() and 'sigma' not in values:
            values['free'] = True
        if self.broadBox.isChecked():
            values['broad'] = True
        background = 'sloped' if self.slopedRadio.isChecked() else 'flat'
        if background != self.modelBackground:
            values['background'] = background
        if self.dropped:
            values['dropped'] = sorted(self.dropped)
        return values

    def _fitted(self, entry):
        tab = self.tab
        limits = pointModel.fitRange(tab, tab.opts)
        if limits is None:
            return None, None
        return handFit(self.scan, entry, tab.opts['monitor'], limits[0], limits[1], tab.modelSettings, tab.peaks,
                       tab.opts['weights'], tab.opts['width'], pointModel.neighbours(tab.opts))

    def preview(self):
        try:
            entry = self.setting()
        except ValueError as error:
            G.errorBox(self, G.APP_NAME, str(error))
            return False
        self.after, self.afterScan = self._fitted(entry)
        self._draw()
        return True

    def apply(self):
        try:
            entry = self.setting()
        except ValueError as error:
            G.errorBox(self, G.APP_NAME, str(error))
            return False
        if entry:
            self.tab.byHand[self.key] = entry
        else:
            self.tab.byHand.pop(self.key, None)
        self._again()
        return True

    def reset(self):
        self.tab.byHand.pop(self.key, None)
        self._again()

    def _again(self):
        self.accept()
        self.tab._fitRows([self.row])
        self.tab.table.selectRow(self.row)

    def toggle(self, x):
        """Leave out the point nearest x, or take it back if it is left out."""
        if not len(self.scan.x):
            return
        nearest = float(self.scan.x[int(np.argmin(np.abs(self.scan.x - x)))])
        same = [v for v in self.dropped if np.isclose(v, nearest)]
        if same:
            self.dropped.remove(same[0])
        else:
            self.dropped.append(nearest)
        self._draw()

    def _clicked(self, event):
        if event.inaxes is None or event.xdata is None or (self.canvas.toolbar is not None and self.canvas.toolbar.mode):
            return
        self.toggle(event.xdata)

    def _says(self, scan, fit):
        if fit is None:
            return '(not fitted)'
        tab = self.tab
        if not (fit.success or cclFit.withoutPeakFit(fit, tab.method())):
            return 'failed: %s' % fit.message
        I, sigma = cclFit.intensity(scan, fit, monitor=tab.opts['monitor'], **tab.options())
        return 'I = %.6g +- %.3g   %s' % (I, sigma, pointModel.fitCell(fit))

    def _draw(self):
        tab, scan = self.tab, self.scan
        monitor = tab.opts['monitor']
        figure = self.canvas.figure
        figure.clear()
        ax = figure.add_subplot(111)
        counts, errors = scan.normalised(monitor)
        out = np.zeros(scan.points, dtype=bool)
        for v in self.dropped:
            out |= np.isclose(scan.x, v)
        ax.errorbar(scan.x[~out], counts[~out], yerr=errors[~out], fmt='o', color='C0', ms=4, elinewidth=0.8, capsize=0,
                    label='counts')
        if out.any():
            ax.plot(scan.x[out], counts[out], 'x', color='0.55', ms=7, label='left out')
        x = np.linspace(scan.x.min(), scan.x.max(), 400)
        for name, fit, colour in (('before', self.before, '0.55'), ('after', self.after, 'C3')):
            if fit is not None and fit.success:
                k = monitor / fit.monitor
                ax.plot(x, k * fit.total(x), '-', color=colour, lw=1.2, label=name)
                ax.plot(x, k * fit.background(x), '--', color=colour, lw=0.8)
                for end in (fit.fitFrom, fit.fitTo):
                    ax.axvline(end, color=colour, ls=':', lw=0.8)
        ax.set_xlabel('%s (%s)' % scan.quantity())
        ax.set_ylabel('counts per monitor %g' % monitor)
        ax.tick_params(direction='in', top=True, right=True)
        ax.legend(loc='upper right', fontsize=8)
        self.canvas.canvas.draw_idle()
        self.droppedLabel.setText(', '.join('%g' % v for v in sorted(self.dropped)) or
                                  'none (a click on a point in the plot leaves it out)')
        self.numbers.setText('before: %s\nafter:  %s' % (self._says(self.beforeScan, self.before),
                                                         self._says(self.afterScan, self.after) if self.after is not None
                                                         else 'press Preview'))
