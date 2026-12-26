# SPDX-License-Identifier: GPL-3.0-or-later
"""The Compare page of the Point detector tab: two files of one reflection list, measured under two conditions; their
scans paired by hkl (to HKL_TOLERANCE) and mode, whatever their order in the files (pyzebra pairs in order without
looking), both fitted alike (the Settings of the tab), and the difference of the intensities exported, first - second or
second - first, with the errors added in quadrature. An hkl measured more than once in a file is paired in file order,
the first with the first; the scans without a partner are listed, with why. No drop-down menus."""
import os

import numpy as np

from DMCpyZEBRA import cclExport, cclFit, cclMerge
from DMCpyZEBRA.gui import dmc_gui as G
from DMCpyZEBRA.gui import pointModel

QtCore, QtWidgets = G.QtCore, G.QtWidgets

COLUMNS = ['export', 'h k l', 'first', 'second', 'paired', 'I first', 'sigma', 'I second', 'sigma', 'difference', 'sigma']
#: how far the h, k and l of the two scans of a pair may differ
HKL_TOLERANCE = 0.01
#: colours of the two scans of a pair
C_FIRST, C_SECOND = '#1f5fa9', '#c1272d'


def _button(text, tip, slot):
    button = QtWidgets.QPushButton(text)
    button.setToolTip(tip)
    button.clicked.connect(slot)
    return button


def _span(values, name, unit):
    """'T 1.5 K', or 'T 10 to 12 K' when the scans differ, or 'T not in file'."""
    known = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not known:
        return '%s not in file' % name
    lo, hi = '%.3g' % (min(known) + 0.0), '%.3g' % (max(known) + 0.0)       # + 0.0: no -0
    return '%s %s %s' % (name, lo if lo == hi else '%s to %s' % (lo, hi), unit)


def conditions(f):
    """The temperature and field of the scans of a file, as they are exported."""
    return '%s, %s' % (_span([s.temperature for s in f.scans], 'T', 'K'), _span([s.field for s in f.scans], 'field', 'T'))


def sameHkl(a, b, tolerance=HKL_TOLERANCE):
    """The same h, k and l to the tolerance; not known (a .dat file) matches not known."""
    ha, hb = np.asarray(a.hkl, dtype=float), np.asarray(b.hkl, dtype=float)
    return bool(np.all((np.abs(ha - hb) <= tolerance + 1e-9) | (np.isnan(ha) & np.isnan(hb))))


def samePair(a, b):
    """Whether two scans make a pair whose difference can be written: the same mode (their angle columns differ
    otherwise), the same hkl, and the same wavelength (a difference across wavelengths is not one of the sample)."""
    return a.mode == b.mode and sameHkl(a, b) and cclMerge.sameWavelength(a, b)


def _pairedButForWavelength(a, b):
    return a.mode == b.mode and sameHkl(a, b) and not cclMerge.sameWavelength(a, b)


def pairScans(first, second, same=samePair):
    """Pair the scans of two files by hkl and mode (`same`): each scan of the first, in file order, takes the first scan
    of the second of the same mode and hkl that is not taken yet. Returns the pairs (index in first, index in second) in
    the order of the first, and the indices of the scans of the first and of the second without a partner."""
    taken, pairs = set(), []
    for i, a in enumerate(first):
        j = next((j for j, b in enumerate(second) if j not in taken and same(a, b)), None)
        if j is not None:
            taken.add(j)
            pairs.append((i, j))
    paired = {i for i, _ in pairs}
    return pairs, [i for i in range(len(first)) if i not in paired], [j for j in range(len(second)) if j not in taken]


def _among(scans, scan):
    """(k, n): scan is the k-th of the n scans of its hkl and mode in scans."""
    same = [s for s in scans if samePair(s, scan)]
    return next(k for k, s in enumerate(same, start=1) if s is scan), len(same)


def _radios(names, tip, checked=0):
    radios = []
    for i, (name, text) in enumerate(zip(names, tip)):
        radio = QtWidgets.QRadioButton(name)
        radio.setToolTip(text)
        radio.setChecked(i == checked)
        radios.append(radio)
    group = QtWidgets.QButtonGroup()
    for radio in radios:
        group.addButton(radio)
    return radios, group


class ComparePage(QtWidgets.QWidget):
    """Two files side by side; `tab` is the PointTab, whose settings, folder and summary it uses."""

    def __init__(self, tab):
        super(ComparePage, self).__init__()
        self.tab = tab
        self.first = self.second = None      # PointFile
        self._pairs, self._alone = [], ([], [])  # (first scan, second scan) of each row; indices without a partner
        self.fits = ({}, {})                 # row: ScanFit, of the first and of the second file
        self.intensities = {}                # row: ((I, sigma) first, (I, sigma) second)
        self._build()

    # ----------------------------------------------------------------- build

    def _build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        QtWidgets.QHBoxLayout(self).addWidget(split)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('files')
        grid = QtWidgets.QGridLayout(box)
        self.fileList = QtWidgets.QListWidget()
        self.fileList.setToolTip('The .ccl files of the Files tab\'s folder. Select one, and open it as the first or the\n'
                                 'second file of the comparison: two files of one reflection list.')
        self.firstButton = _button('Open as first', 'Read the selected file as the first of the pair (its duplicates merged).',
                                   lambda: self.openSelected(0))
        self.secondButton = _button('Open as second', 'Read the selected file as the second of the pair (its duplicates '
                                    'merged).', lambda: self.openSelected(1))
        self.filesLabel = QtWidgets.QLabel('first: -\nsecond: -')
        self.filesLabel.setWordWrap(True)
        self.filesLabel.setToolTip('Each file with the temperature and field of its scans (as they are exported), from\n'
                                   'the lowest to the highest when its scans differ.')
        grid.addWidget(self.fileList, 0, 0, 1, 2)
        grid.addWidget(self.firstButton, 1, 0)
        grid.addWidget(self.secondButton, 1, 1)
        grid.addWidget(self.filesLabel, 2, 0, 1, 2)
        side.addWidget(box, 1)

        box = QtWidgets.QGroupBox('pairs')
        grid = QtWidgets.QGridLayout(box)
        grid.addWidget(_button('Tick all', 'Tick every pair (but those merged into another).', self.tickAll), 0, 0)
        grid.addWidget(_button('Untick all', 'Untick every pair.', self.untickAll), 0, 1)
        grid.addWidget(_button('Merge into the first', 'Merge the other pairs selected in the table into the first of them, '
                               'in both files.', self.mergeSelected), 1, 0)
        grid.addWidget(_button('Restore', 'Undo the merges into the pairs selected in the table, in both files; a '
                               'selected pair that is merged into another is taken out of it.',
                               self.restoreSelected), 1, 1)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('intensity')
        grid = QtWidgets.QGridLayout(box)
        (self.areaRadio, self.functionRadio), self._methods = _radios(
            ('Area', 'Function'), (pointModel.areaTip(self.tab.modelSettings),      # follows the model: optionsChanged
                                   'The sum of the areas of the fitted peaks.'))
        self.areaRadio.toggled.connect(self.optionsChanged)
        self.summaryLabel = QtWidgets.QLabel('')
        self.summaryLabel.setWordWrap(True)
        grid.addWidget(self.areaRadio, 0, 0)
        grid.addWidget(self.functionRadio, 0, 1)
        grid.addWidget(_button('Settings...', 'The settings of the Point detector tab: they are the same for both pages.',
                               self.tab.openSettings), 0, 2)
        grid.addWidget(self.summaryLabel, 1, 0, 1, 3)
        grid.addWidget(_button('Fit this pair', 'Fit both scans of the pair shown.', self.fitSelected), 2, 0, 1, 2)
        grid.addWidget(_button('Fit all ticked', 'Fit both scans of every ticked pair.', self.fitTicked), 2, 2)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('export')
        grid = QtWidgets.QGridLayout(box)
        (self.firstMinusRadio, self.secondMinusRadio), self._orders = _radios(
            ('first - second', 'second - first'),
            ('I of the first file minus I of the second; hkl, angles and T of the first.',
             'I of the second file minus I of the first; hkl, angles and T of the second.'))
        (self.fullprofRadio, self.janaRadio), self._targets = _radios(
            ('FullProf', 'Jana'), ('.comm (whole-number hkl) and .incomm (the others).',
                                   '.col and .incol, with theta for 2theta, and T and the monitor at the end.'))
        for radio in (self.firstMinusRadio, self.fullprofRadio):
            radio.toggled.connect(self._preview)
        grid.addWidget(self.firstMinusRadio, 0, 0)
        grid.addWidget(self.secondMinusRadio, 0, 1)
        grid.addWidget(self.fullprofRadio, 1, 0)
        grid.addWidget(self.janaRadio, 1, 1)
        grid.addWidget(_button('Export...', 'Write the difference of the ticked, fitted pairs of the same hkl, and a note '
                               'beside it (NAME%s).' % cclExport.NOTE_SUFFIX, self.exportDialog), 1, 2)
        side.addWidget(box)
        self.infoLabel = QtWidgets.QLabel('')
        self.infoLabel.setWordWrap(True)
        side.addWidget(self.infoLabel)
        self.handLabel = QtWidgets.QLabel(pointModel.HAND_NOTE)
        self.handLabel.setWordWrap(True)
        side.addWidget(self.handLabel)
        split.addWidget(panel)

        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('The scans of the two files, paired by hkl (to %g) and mode; an hkl measured more than once\n'
                              'is paired in file order. Click one to see both; untick export to leave a pair out.'
                              % HKL_TOLERANCE)
        self.table.itemSelectionChanged.connect(self._shown)
        self.table.itemChanged.connect(self._tickChanged)
        split.addWidget(self.table)

        right = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        self.canvas = G.Canvas(self, 5.0, 3.6)
        column.addWidget(self.canvas, 3)
        self.texts = QtWidgets.QTabWidget()
        self.reportText = QtWidgets.QPlainTextEdit()
        self.previewText = QtWidgets.QPlainTextEdit()
        self.unpairedText = QtWidgets.QPlainTextEdit()
        for text in (self.reportText, self.previewText, self.unpairedText):
            text.setReadOnly(True)
            text.setFont(G.monospace())
        self.previewText.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.texts.addTab(self.reportText, 'fit')
        self.texts.addTab(self.previewText, 'export preview')
        self.texts.addTab(self.unpairedText, 'without partner')
        column.addWidget(self.texts, 1)
        split.addWidget(right)
        split.setSizes([300, 640, 560])

    # ----------------------------------------------------------------- files

    def listFolder(self):
        folder = self.tab.folder()
        self.fileList.clear()
        if not os.path.isdir(folder):
            return
        for name in sorted(n for n in os.listdir(folder) if n.lower().endswith('.ccl')
                           and os.path.isfile(os.path.join(folder, n))):
            item = QtWidgets.QListWidgetItem(name)
            item.setData(QtCore.Qt.UserRole + 1, os.path.join(folder, name))
            self.fileList.addItem(item)

    def openSelected(self, which):
        items = self.fileList.selectedItems()
        if not items:
            self.tab.statusMessage.emit('Point detector: select a file first')
            return
        self.openFile(items[0].data(QtCore.Qt.UserRole + 1), which)

    def openFile(self, path, which):
        """Read path as the first (0) or second (1) file of the pair; its duplicates are merged."""
        files = self.tab._read([path])
        if not files:
            return
        cclMerge.mergeDuplicates(files[0].scans)
        if which == 0:
            self.first = files[0]
        else:
            self.second = files[0]
        self.fits, self.intensities = ({}, {}), {}
        self._pairs, self._alone = [], ([], [])
        if self.first is not None and self.second is not None:
            indices, aloneFirst, aloneSecond = pairScans(self.first.scans, self.second.scans)
            self._pairs = [(self.first.scans[i], self.second.scans[j]) for i, j in indices]
            self._alone = (aloneFirst, aloneSecond)
        self._fillTable()

    def pairs(self):
        """(first scan, second scan) of each row: by hkl and mode (pairScans)."""
        if self.first is None or self.second is None:
            return []
        return self._pairs

    def _rowOf(self, which, scan):
        return next((row for row, pair in enumerate(self.pairs()) if pair[which] is scan), None)

    def _howPaired(self, a, b):
        (ka, na), (kb, nb) = _among(self.first.scans, a), _among(self.second.scans, b)
        if na == nb == 1:
            return 'hkl and mode'
        return 'hkl and mode, in file order: first %d of %d, second %d of %d' % (ka, na, kb, nb)

    def withoutPartner(self):
        """A line for each scan without a partner, with why."""
        lines = []
        for which, f, other in ((0, self.first, self.second), (1, self.second, self.first)):
            for i in self._alone[which]:
                s = f.scans[i]
                here, there = (sum(1 for t in g.scans if samePair(t, s)) for g in (f, other))
                modes = sorted({t.mode for t in other.scans if t.mode != s.mode and sameHkl(t, s)})
                elsewhere = next((t for t in other.scans if _pairedButForWavelength(s, t)), None)
                if there:
                    why = 'measured %d times here and %d time%s in the other file, paired in file order' % (
                        here, there, '' if there == 1 else 's')
                elif elsewhere is not None:
                    why = 'measured at another wavelength in the other file (%s here, %s there)' % (
                        cclExport.wavelengthText(cclMerge.wavelengthOf(s)),
                        cclExport.wavelengthText(cclMerge.wavelengthOf(elsewhere)))
                elif modes:
                    why = 'the other file has this hkl in mode %s' % ' and '.join(modes)
                else:
                    why = 'not in the other file'
                holder = cclMerge.holderOf(f.scans, s)
                if holder is not None:
                    why += '; merged into scan %d' % holder.number
                lines.append('%s file, scan %d (%s, %s): %s' % (('first', 'second')[which], s.number, s.hklText(), s.mode,
                                                                why))
        return lines

    # ----------------------------------------------------------------- table

    def _fillTable(self, keep=False):
        shown = self.selectedRow() if keep else None
        names = ['%s (%s, %s)' % (f.name, cclExport.wavelengthText(cclExport.fileWavelength(f)), conditions(f)) if f
                 else '-' for f in (self.first, self.second)]
        self.filesLabel.setText('first: %s\nsecond: %s' % tuple(names))
        pairs = self.pairs()
        info, how = [], [self._howPaired(a, b) for a, b in pairs]
        if self.first is not None and self.second is not None:
            info.append('%d pair%s by hkl and mode' % (len(pairs), '' if len(pairs) == 1 else 's'))
            crossed = len(pairScans(self.first.scans, self.second.scans, _pairedButForWavelength)[0])
            if crossed:
                found = cclMerge.wavelengths(self.first.scans + self.second.scans)
                info.append('%d scan%s not paired across wavelengths (%s)' % (
                    crossed, '' if crossed == 1 else 's', ' and '.join(cclExport.wavelengthText(w) for w in found)))
            for alone, name in zip(self._alone, ('first', 'second')):
                if alone:
                    info.append('%d scan%s of the %s file without a partner' % (len(alone), '' if len(alone) == 1 else 's',
                                                                               name))
            if self._alone[0] or self._alone[1]:
                info[-1] += ' (listed under "without partner")'
            repeated = []
            for (a, b), text in zip(pairs, how):
                if text != 'hkl and mode' and not any(samePair(a, r) for r in repeated):
                    repeated.append(a)
            if repeated:
                info.append('%d hkl measured more than once, paired in file order' % len(repeated))
        self.infoLabel.setText('; '.join(info))
        self.unpairedText.setPlainText('\n'.join(self.withoutPartner()) if pairs or any(self._alone) else '')
        self.table.blockSignals(True)
        self.table.setRowCount(len(pairs))
        for row, ((a, b), text) in enumerate(zip(pairs, how)):
            tick = QtWidgets.QTableWidgetItem('')
            tick.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            tick.setCheckState(QtCore.Qt.Checked if a.export and b.export else QtCore.Qt.Unchecked)
            self.table.setItem(row, 0, tick)
            cells = [a.hklText(), '%d%s' % (a.number, ' (+%d)' % len(a.merged) if a.merged else ''),
                     '%d%s' % (b.number, ' (+%d)' % len(b.merged) if b.merged else ''), text] + [''] * 6
            for column, text in enumerate(cells, start=1):
                self.table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        if pairs:
            self.table.selectRow(shown if shown is not None and shown < len(pairs) else 0)
        self.optionsChanged()

    def _tickChanged(self, item):
        pairs = self.pairs()
        if item.column() == 0 and item.row() < len(pairs):
            row, checked = item.row(), item.checkState() == QtCore.Qt.Checked
            held = self._heldBy(row) if checked else None
            if held is not None:
                # written with the pair it is merged into: a tick of its own would write its counts twice
                self.table.blockSignals(True)
                item.setCheckState(QtCore.Qt.Unchecked)
                self.table.blockSignals(False)
                checked = False
                self.tab.statusMessage.emit('Point detector: pair %d is merged into pair %d and written with it; Restore it '
                                            'to write it on its own' % (row + 1, held + 1))
            for scan in pairs[row]:
                scan.export = checked
            self._preview()

    def _heldBy(self, row):
        """The row the pair of this row is merged into (in either file), or None."""
        for which, f in enumerate((self.first, self.second)):
            holder = cclMerge.holderOf(f.scans, self.pairs()[row][which])
            held = None if holder is None else self._rowOf(which, holder)
            if held is not None:
                return held
        return None

    def _ticks(self, value):
        merged = {id(m) for f in (self.first, self.second) if f for s in f.scans for m in s.merged}
        for a, b in self.pairs():
            a.export = b.export = value and id(a) not in merged and id(b) not in merged
        self.table.blockSignals(True)
        for row, (a, b) in enumerate(self.pairs()):
            self.table.item(row, 0).setCheckState(QtCore.Qt.Checked if a.export else QtCore.Qt.Unchecked)
        self.table.blockSignals(False)
        self._preview()

    def tickAll(self):
        self._ticks(True)

    def untickAll(self):
        self._ticks(False)

    def selectedRow(self):
        row = self.table.currentRow()
        return row if 0 <= row < len(self.pairs()) else None

    def selectedRows(self):
        return sorted(index.row() for index in self.table.selectionModel().selectedRows())

    def ticked(self):
        return [row for row in range(self.table.rowCount()) if self.table.item(row, 0).checkState() == QtCore.Qt.Checked]

    def mergeSelected(self):
        rows = self.selectedRows()
        if len(rows) < 2:
            self.tab.statusMessage.emit('Point detector: select two or more pairs in the table (Ctrl or Shift) to merge them')
            return
        held = self._heldBy(rows[0])
        if held is not None:
            G.errorBox(self, G.APP_NAME, 'Not merged: pair %d is merged into pair %d. Merge into pair %d, or Restore pair '
                       '%d first.' % (rows[0] + 1, held + 1, held + 1, rows[0] + 1))
            return
        refused = ['pair %d is merged into pair %d' % (row + 1, self._heldBy(row) + 1) for row in rows[1:]
                   if self._heldBy(row) not in (None, rows[0])]
        rows = [rows[0]] + [row for row in rows[1:] if self._heldBy(row) in (None, rows[0])]
        pairs = self.pairs()
        for which in (0, 1):
            for row in rows[1:]:
                try:
                    cclMerge.merge(pairs[rows[0]][which], pairs[row][which])
                except ValueError as error:
                    G.errorBox(self, G.APP_NAME, str(error))
            self.fits[which].pop(rows[0], None)
        if refused:
            G.errorBox(self, G.APP_NAME, 'Not merged into pair %d: %s. Restore it first.' % (rows[0] + 1, '; '.join(refused)))
        self._fillTable(keep=True)

    def restoreSelected(self):
        """Undo the merges into the selected pairs; a selected pair merged into another is taken out of it."""
        for row in self.selectedRows():
            for which, f in enumerate((self.first, self.second)):
                scan = self.pairs()[row][which]
                holder = cclMerge.holderOf(f.scans, scan)
                if holder is not None:
                    cclMerge.unmerge(holder, scan)
                    self.fits[which].pop(self._rowOf(which, holder), None)
                else:
                    cclMerge.restore(scan)
                self.fits[which].pop(row, None)
        self._fillTable(keep=True)

    # ----------------------------------------------------------------- fit

    def method(self):
        return 'Area' if self.areaRadio.isChecked() else 'Function'

    def order(self):
        return 0 if self.firstMinusRadio.isChecked() else 1

    def target(self):
        return 'FullProf' if self.fullprofRadio.isChecked() else 'Jana'

    def _fitRows(self, rows):
        opts = self.tab.opts
        limits = pointModel.fitRange(self, opts)
        if limits is None:
            return
        fitFrom, fitTo = limits
        pairs = self.pairs()

        def fitOne(row):
            for which in (0, 1):
                self.fits[which][row] = cclFit.fitScan(pairs[row][which], opts['monitor'], fitFrom, fitTo,
                                                       self.tab.modelSettings, self.tab.peaks, opts['weights'],
                                                       opts['width'], pointModel.neighbours(opts))
            if (self._warnings(row) or self._failed(row)) and not self._kept(row):
                for scan in pairs[row]:              # left out until ticked: not to be trusted, or nothing
                    scan.export = False

        done = pointModel.fitEach(self, rows, fitOne, 'pair')
        self._ticksFromScans()
        self.optionsChanged()
        failed = sum(1 for row in done for which in (0, 1) if not self.fits[which][row].success and not self._kept(row))
        doubtful = sum(1 for row in done if self._warnings(row) and not self._kept(row))
        kept = sum(1 for row in done if (self._warnings(row) or self._failed(row)) and self._kept(row))
        self.tab.statusMessage.emit('Point detector: %d pairs fitted%s%s%s%s' % (
            len(done), ', %d scans failed and their pairs unticked' % failed if failed else '',
            ', %d pairs to check and unticked' % doubtful if doubtful else '',
            ', %d pairs with a peak fit that failed or is to check, kept ticked: their Area above the end points does '
            'not need it' % kept if kept else '', pointModel.cancelled(done, rows, 'pair')))

    def _kept(self, row):
        """Whether the intensities of both scans of the pair are to be trusted (cclFit.trusted): above the end points
        they need nothing of their peak fits, unless a peak reaches into the end points."""
        fits = [self.fits[which].get(row) for which in (0, 1)]
        return all(fit is not None and cclFit.trusted(fit, self.method()) for fit in fits)

    def _failed(self, row):
        """Why a fit of the pair failed, with the file it is in."""
        return ['%s: %s' % (name, self.fits[which][row].message) for which, name in ((0, 'first'), (1, 'second'))
                if self.fits[which].get(row) is not None and not self.fits[which][row].success]

    def _warnings(self, row):
        """Why a fit of the pair is not to be trusted, with the file it is in."""
        said = []
        for which, name in ((0, 'first'), (1, 'second')):
            fit = self.fits[which].get(row)
            if fit is not None and fit.success:
                said += ['%s: %s' % (name, w) for w in fit.warnings]
        return said

    def _ticksFromScans(self):
        self.table.blockSignals(True)
        for row, (a, b) in enumerate(self.pairs()):
            self.table.item(row, 0).setCheckState(QtCore.Qt.Checked if a.export and b.export else QtCore.Qt.Unchecked)
        self.table.blockSignals(False)

    def fitSelected(self):
        row = self.selectedRow()
        if row is not None:
            self._fitRows([row])

    def fitTicked(self):
        self._fitRows(self.ticked())

    def _intensity(self, which, row):
        fit = self.fits[which].get(row)
        if fit is None or not (fit.success or cclFit.withoutPeakFit(fit, self.method())):
            return None
        o = self.tab.opts
        return cclFit.intensity(self.pairs()[row][which], fit, self.method(), o['lorentz'], o['areaError'], o['monitor'],
                                o.get('rawArea', False))

    def optionsChanged(self, *_):
        """The intensities of the pairs with the options now, and the summary of the settings."""
        self.summaryLabel.setText(self.tab.summaryLabel.text())
        self.areaRadio.setToolTip(pointModel.areaTip(self.tab.modelSettings))
        self.intensities = {}
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            first, second = self._intensity(0, row), self._intensity(1, row)
            said, kept = self._warnings(row), self._kept(row)
            number = '(%.2f)' if said and not kept else '%.2f'
            cells = [''] * 6
            if first is not None:
                cells[0:2] = [number % first[0], number % first[1]]
            if second is not None:
                cells[2:4] = [number % second[0], number % second[1]]
            if first is not None and second is not None and np.all(np.isfinite(first + second)):
                self.intensities[row] = (first, second)
                cells[4:6] = [number % v for v in cclExport.difference(first, second)]
            tip = 'Not to be trusted, unticked when fitted: %s.' % '; '.join(said) if said else ''
            if self._failed(row):
                tip = 'A fit failed, so the pair was unticked when fitted and has no difference: %s.' % '; '.join(
                    self._failed(row))
            if kept and (said or self._failed(row)):
                tip = ('A peak fit failed or is not to be trusted: %s. The Areas are the sums of the counts above the '
                       'mean of the end points, which do not need the peak fits,\nso the pair stays ticked.'
                       % '; '.join(self._failed(row) + said))
            for column, text in zip(range(5, 11), cells):
                self.table.item(row, column).setText(text)
                self.table.item(row, column).setToolTip(tip)
        if self.intensities:
            self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        self._shown()
        self._preview()

    # ----------------------------------------------------------------- export

    def exported(self):
        """The rows Export writes: ticked, both fitted, of the same h k l (a .dat file has none: not written), and along
        omega (cclExport.alongOmega)."""
        return [row for row in self._writable() if all(cclExport.alongOmega(s) for s in self.pairs()[row])]

    def _writable(self):
        """The rows Export writes, but for the motor."""
        pairs = self.pairs()
        return [row for row in self.ticked() if row in self.intensities and np.all(np.isfinite(pairs[row][0].hkl))
                and samePair(*pairs[row])]

    def notAlongOmega(self):
        """Why ticked pairs are not written because they are not along omega, in words ('' when none are)."""
        rows = [row for row in self._writable() if not all(cclExport.alongOmega(s) for s in self.pairs()[row])]
        motors = sorted({s.motor for row in rows for s in self.pairs()[row] if not cclExport.alongOmega(s)})
        return '%d ticked pair%s along %s, not omega' % (len(rows), '' if len(rows) == 1 else 's', ' and '.join(motors)) \
            if rows else ''

    def exportTexts(self):
        pairs, rows = self.pairs(), self.exported()
        if self.order() == 0:
            entries = [(pairs[r][0], self.intensities[r][0], self.intensities[r][1]) for r in rows]
        else:
            entries = [(pairs[r][1], self.intensities[r][1], self.intensities[r][0]) for r in rows]
        return cclExport.compareContents(entries, self.target(), self.tab.opts['precision'], self.tab.opts['monitor'])

    def exportNote(self):
        """The note beside the export: the intensity as set now, and the model and range each written pair was fitted
        with (not the settings of now)."""
        o, rows = self.tab.opts, self.exported()
        names, files = [self.first.name, self.second.name], [cclExport.fileText(f) for f in (self.first, self.second)]
        if self.order() == 1:
            names.reverse()
            files.reverse()
        fits = []
        for row in rows:
            first, second = (pointModel.fitDescription(self.fits[which][row]) for which in (0, 1))
            fits.append(first if first == second else 'first file %s; second file %s' % (first, second))
        import DMCpyZEBRA
        along = self.notAlongOmega()
        return cclExport.note([self.pairs()[r][self.order()] for r in rows], self.target(), o['precision'],
                              o['monitor'], self.method(), o['areaError'], o['lorentz'], None, None, files,
                              getattr(DMCpyZEBRA, '__version__', ''), compare='%s - %s' % tuple(names), fits=fits,
                              ends=[self.fits[0][r].ends for r in rows],
                              leftOut=[along + ' (the intensity is an integral over omega)'] if along else [])

    def _preview(self, *_):
        if not self.pairs():
            self.previewText.setPlainText('')
            return
        texts = self.exportTexts()
        text = ''.join('%s\n%s' % (ext, text) for ext, text in texts.items()) or \
            'Nothing to export: fit the pairs, and tick them.'
        along = self.notAlongOmega()
        if along:
            text += '\n%s: FullProf and Jana take the integral over omega, divided by the Lorentz factor of an omega ' \
                    'scan, so not written.' % along
        self.previewText.setPlainText(text)

    def exportDialog(self):
        if not self.exported():
            G.errorBox(self, G.APP_NAME, 'Nothing to export: open two files, fit the pairs, and tick them.')
            return
        start = os.path.join(self.tab.folder(), 'difference')
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export the difference for %s' % self.target(), start,
                                                        'all files (*)')
        if path:
            self.exportTo(path)

    def exportTo(self, path):
        base = os.path.splitext(path)[0] if os.path.splitext(path)[1].lower() in (
            '.comm', '.incomm', '.col', '.incol', '.txt') else path
        return pointModel.writeExport(self, base, self.exportTexts(), self.exportNote(), self.target(),
                                      self.tab.statusMessage)

    # ----------------------------------------------------------------- plot

    def _shown(self, *_):
        figure = self.canvas.figure
        figure.clear()
        row, report = self.selectedRow(), []
        if row is not None:
            monitor = self.tab.opts['monitor']
            ax = figure.add_subplot(111)
            for which, (scan, colour, name) in enumerate(zip(self.pairs()[row], (C_FIRST, C_SECOND), ('first', 'second'))):
                counts, errors = scan.normalised(monitor)
                ax.errorbar(scan.x, counts, yerr=errors, fmt='o', color=colour, ecolor=colour, elinewidth=0.8, capsize=0,
                            label='%s: %s scan %d' % (name, scan.source.name, scan.number))
                fit = self.fits[which].get(row)
                if fit is not None and fit.success:
                    x = np.linspace(scan.x.min(), scan.x.max(), 400)
                    ax.plot(x, monitor / fit.monitor * fit.total(x), '-', color=colour, lw=1.0, label='_fit%d' % which)
                if fit is not None:
                    report.append('%s, %s scan %d:\n%s' % (name, scan.source.name, scan.number, fit.report()))
            scan = self.pairs()[row][0]
            ax.set_xlabel('%s (%s)' % scan.quantity())
            ax.set_ylabel('counts per monitor %g' % monitor)
            ax.legend(loc='upper right', fontsize=7)
            if row in self.intensities:
                first, second = self.intensities[row]
                d = cclExport.difference(first, second)
                report.append('I first %.6g +- %.3g, second %.6g +- %.3g, first - second %.6g +- %.3g (%s)' % (
                    first + second + d + (self.method(),)))
        self.reportText.setPlainText('\n\n'.join(report))
        self.canvas.canvas.draw_idle()
