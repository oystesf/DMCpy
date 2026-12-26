# SPDX-License-Identifier: GPL-3.0-or-later
"""The Point detector tab: ZEBRA's scans with the single detector (.ccl and .dat files).

Integrate: the .ccl and .dat files of the Files tab's folder, Open or Append them (scans of one reflection merged),
their scans in a table (all ticked for the export), the scan shown with its fit, the integrated intensity (Area or
Function), and the export for FullProf or Jana. Compare (pointCompare): two files of one list, and the difference of
their intensities. Parameter study (pointParam): scans against a parameter. hkl plane (pointPlane): the scans in a
layer of the reciprocal lattice. Reflection list (pointList): our own list of reflections to measure, read and
written as NICOS's .hkl/.mhkl. What is seldom changed is in a Settings pop-up (pointModel), the same for the pages
that fit (the hkl plane has its own). The aim:
more user friendly than PyZebra with the same functionality: no
drop-down menus. The numbers are DMCpyZEBRA.cclRead's, cclFit's, cclMerge's and cclExport's.
"""
import os
import re

import numpy as np

from DMCpyZEBRA import cclExport, cclFit, cclMerge, cclRead, pointWidth
from DMCpyZEBRA.gui import dmc_gui as G
from DMCpyZEBRA.gui import pointCompare, pointHand, pointList, pointModel, pointParam, pointPlane

QtCore, QtWidgets = G.QtCore, G.QtWidgets

#: where an item of the file list keeps the path of its file
PATH_ROLE = QtCore.Qt.UserRole + 1
#: the angle columns of the table, by the modes of the files open
ANGLE_HEADERS = {('nb',): ('gamma', 'omega', 'nu', ''), ('bi',): ('2theta', 'omega', 'chi', 'phi'),
                 ('bi', 'nb'): ('gamma / 2theta', 'omega', 'nu / chi', 'phi')}
#: the columns of the scan table; the four angle columns take their names from ANGLE_HEADERS
COLUMNS = ['export', 'file', 'scan', 'h k l', 'motor', 'points', 'step', 'a1', 'a2', 'a3', 'a4', 'T (K)', 'B (T)',
           'monitor', 'fit', 'I', 'sigma']
PHI = COLUMNS.index('a4')
FAILED = 'The fit failed, so the scan was unticked when fitted and has no numbers: %s.'
KEPT = ('The peak fit %s. The Area is the sum of the counts above the mean of the end points, which does not need the '
        'peak fit,\nso the scan stays ticked.')
#: colours: points, fit, background, peak, fit range
C_POINTS, C_FIT, C_BACKGROUND, C_PEAK, C_RANGE = '#1f5fa9', '#222222', '#2a8a3a', '#c1272d', '#9a9a9a'
MERGING = ('\nScans of the same reflection are merged: the same angles (omega ranges overlapping or at most 0.5 degrees\n'
           'apart), the same UB, and, unlike pyzebra, also T within 5 % (at least 0.04 K) and B within 0.001 T.')


def _angleValues(scan):
    """The four angle cells of a scan: nb gamma, omega, nu, ''; bi 2theta, omega, chi, phi."""
    a = scan.angles
    if scan.mode == 'nb':
        return a['gamma'], a['omega'], a['nu'], None
    return a['twoTheta'], a['omega'], a['chi'], a['phi']


def shortName(name):
    """The number of a NICOS file name, zebra2026n000042.ccl -> 42; another name as it is."""
    found = re.match(r'zebra\d{4}n0*(\d+)\.(ccl|dat)$', name, re.IGNORECASE)
    return found.group(1) if found else name


def whyNoIntensity(scan, lorentzCorrection):
    """Why a fitted scan has no intensity, in a few words."""
    if lorentzCorrection:
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = cclFit.lorentz(scan)
        if not np.isfinite(factor):
            names = (('gamma', 'gamma'), ('nu', 'nu')) if scan.mode == 'nb' else (('twoTheta', '2theta'),)
            missing = [said for name, said in names if not np.isfinite(scan.angles[name])]
            if missing:
                return 'no Lorentz factor: %s %s not in the file' % (' and '.join(missing), 'is' if len(missing) == 1
                                                                     else 'are')
            return 'no Lorentz factor where gamma (2theta) is 0'
    return 'the intensity or its error is not a number'


def fileSummary(ccl):
    """One line on a file: mode, wavelength, scans, T, whether its UB can be used, and what was left out."""
    words = ['%s: %s' % (ccl.name, {'nb': 'normal beam', 'bi': 'bisecting'}[ccl.mode])]
    if ccl.wavelength is not None:
        words.append('%.3f AA' % ccl.wavelength)
    words.append('%d scans' % len(ccl.scans))
    if ccl.temperature is not None and np.isfinite(ccl.temperature):
        words.append('T %.3g K' % ccl.temperature)
    problem = ccl.ubProblem()
    words.append('UB: ' + (problem if problem else 'fits the cell'))
    return '; '.join(words + ccl.notes)


def _button(text, tip, slot):
    button = QtWidgets.QPushButton(text)
    button.setToolTip(tip)
    button.clicked.connect(slot)
    return button


class PointTab(QtWidgets.QWidget):
    """Point-detector scans: pages inside, of which Integrate is the first."""

    statusMessage = G.Signal(str)

    def __init__(self, main):
        super(PointTab, self).__init__()
        self.main = main
        self.files = []      # PointFile, in the order opened
        self.scans = []      # PointScan, one per row of the table
        self.fits = {}       # row: ScanFit
        self.intensities = {}    # row: (I, sigma) with the options shown
        self.noIntensity = {}    # row: why a fitted scan has no intensity
        self.opts = dict(pointModel.DEFAULTS)    # what the Settings pop-up sets, but the model
        self.peaks = ['Gaussian']                # the model of the fit: its peaks, and the settings of its parameters
        self.modelSettings = cclFit.defaults(self.peaks)
        self.settingsSize = None                 # (width, height) the Settings pop-up was left at
        self.byHand = {}                         # pointHand.key(scan): what is set by hand for that scan
        self.byHandDialog = None
        self._build()
        self._summary()
        # the file list follows the folder of the Files tab, a moment after it changes
        self._listTimer = QtCore.QTimer(self)
        self._listTimer.setSingleShot(True)
        self._listTimer.setInterval(300)
        self._listTimer.timeout.connect(self.listFolder)
        self.main.filesTab.folderEdit.textChanged.connect(lambda text: self._listTimer.start())
        self.listFolder()

    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.pages = QtWidgets.QTabWidget()
        outer.addWidget(self.pages)
        page = QtWidgets.QWidget()
        self.pages.addTab(page, 'Integrate')
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        QtWidgets.QHBoxLayout(page).addWidget(split)

        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)
        box = QtWidgets.QGroupBox('files')
        grid = QtWidgets.QGridLayout(box)
        self.folderLabel = QtWidgets.QLabel('')
        self.folderLabel.setWordWrap(True)
        self.folderLabel.setToolTip('The folder of the Files tab: its .ccl and .dat files are listed here.')
        self.fileList = QtWidgets.QListWidget()
        self.fileList.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.fileList.setToolTip('The .ccl and .dat files of the Files tab\'s folder. Select one or more and Open them\n'
                                 '(or double-click one).')
        self.fileList.itemDoubleClicked.connect(lambda item: self.openSelected())
        self.openButton = _button('Open', 'Read the selected files; their scans replace those in the table.' + MERGING,
                                  self.openSelected)
        self.appendButton = _button('Append', 'Read the selected files and add their scans to those in the table.' + MERGING,
                                    self.appendSelected)
        self.refreshButton = _button('Refresh', 'List the files of the folder again: new files written during the '
                                     'experiment appear;\nwhat is selected stays selected.', self.listFolder)
        grid.addWidget(self.folderLabel, 0, 0)
        grid.addWidget(self.refreshButton, 0, 1)
        grid.addWidget(self.fileList, 1, 0, 1, 2)
        grid.addWidget(self.openButton, 2, 0)
        grid.addWidget(self.appendButton, 2, 1)
        side.addWidget(box, 1)

        box = QtWidgets.QGroupBox('scans')
        grid = QtWidgets.QGridLayout(box)
        self.tickAllButton = _button('Tick all', 'Tick the export box of every scan (but those merged into another).',
                                     self.tickAll)
        self.untickAllButton = _button('Untick all', 'Untick the export box of every scan.', self.untickAll)
        self.mergeButton = _button('Merge into the first', 'Merge the other scans selected in the table (Ctrl or Shift) into '
                                   'the first of them, whatever their angles:\ntheir points are averaged with its points '
                                   'where they lie within 0.01, and they are no longer exported.', self.mergeSelected)
        self.restoreButton = _button('Restore', 'Undo the merges into the scans selected in the table: their own points '
                                     'again,\nand the scans that were merged into them exported again. A selected scan '
                                     'that is merged into another\nis taken out of it.', self.restoreSelected)
        grid.addWidget(self.tickAllButton, 0, 0)
        grid.addWidget(self.untickAllButton, 0, 1)
        grid.addWidget(self.mergeButton, 1, 0)
        grid.addWidget(self.restoreButton, 1, 1)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('intensity')
        grid = QtWidgets.QGridLayout(box)
        self.areaRadio = QtWidgets.QRadioButton('Area')                     # its tooltip follows the model (_summary)
        self.functionRadio = QtWidgets.QRadioButton('Function')
        self.functionRadio.setToolTip('The sum of the areas of the fitted peaks.')
        self.areaRadio.setChecked(True)
        self.areaRadio.toggled.connect(self._optionsChanged)
        self.settingsButton = _button('Settings...', 'Counts per monitor, fit range, the form of the errors, Lorentz, hkl '
                                      'decimals,\nand the peaks and background of the fit.', self.openSettings)
        self.summaryLabel = QtWidgets.QLabel('')
        self.summaryLabel.setWordWrap(True)
        self.fitButton = _button('Fit this scan', 'Fit the scan shown.', self.fitSelected)
        self.fitAllButton = _button('Fit all ticked', 'Fit every scan whose export box is ticked.', self.fitTicked)
        self.byHandButton = _button('This scan...', 'Set the scan shown by hand: its fit range, the centre and width of\n'
                                    'its peak, a flat or sloped background, points left out; the automatic values shown\n'
                                    'greyed. Preview shows I before and after; Apply keeps it for this scan.\n'
                                    'A right-click on a row opens it too.', self.openByHand)
        grid.addWidget(self.areaRadio, 0, 0)
        grid.addWidget(self.functionRadio, 0, 1)
        grid.addWidget(self.settingsButton, 0, 2)
        grid.addWidget(self.summaryLabel, 1, 0, 1, 3)
        grid.addWidget(self.fitButton, 2, 0)
        grid.addWidget(self.byHandButton, 2, 1)
        grid.addWidget(self.fitAllButton, 2, 2)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('export')
        grid = QtWidgets.QGridLayout(box)
        self.fullprofRadio = QtWidgets.QRadioButton('FullProf')
        self.fullprofRadio.setToolTip('.comm (whole-number hkl) and .incomm (the others).')
        self.janaRadio = QtWidgets.QRadioButton('Jana')
        self.janaRadio.setToolTip('.col and .incol, with theta for 2theta, and T and the monitor at the end.')
        self.fullprofRadio.setChecked(True)
        self.fullprofRadio.toggled.connect(self._preview)
        self.exportButton = _button('Export...', 'Write the fitted scans whose export box is ticked, with the intensity as '
                                    'shown,\nand a note beside them (NAME%s) that says how it was made.'
                                    % cclExport.NOTE_SUFFIX, self.exportDialog)
        grid.addWidget(self.fullprofRadio, 0, 0)
        grid.addWidget(self.janaRadio, 0, 1)
        grid.addWidget(self.exportButton, 0, 2)
        side.addWidget(box)

        self.infoLabel = QtWidgets.QLabel('')
        self.infoLabel.setWordWrap(True)
        self.infoLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        side.addWidget(self.infoLabel)
        split.addWidget(panel)

        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('The scans of the files open, in the order of the files. Click one to see it; select more\n'
                              '(Ctrl or Shift) to merge them; untick export to leave a scan out.')
        self.table.itemSelectionChanged.connect(self._shown)
        self.table.itemChanged.connect(self._tickChanged)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._rightClick)
        self._setHeaders(('nb',))
        split.addWidget(self.table)

        right = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        self.canvas = G.Canvas(self, 5.0, 3.6)
        column.addWidget(self.canvas, 3)
        self.texts = QtWidgets.QTabWidget()
        self.reportText = QtWidgets.QPlainTextEdit()
        self.reportText.setReadOnly(True)
        self.reportText.setFont(G.monospace())
        self.reportText.setToolTip('The fit of the scan shown, and its intensity.')
        self.previewText = QtWidgets.QPlainTextEdit()
        self.previewText.setReadOnly(True)
        self.previewText.setFont(G.monospace())
        self.previewText.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.previewText.setToolTip('What Export writes: the fitted scans whose export box is ticked.')
        self.texts.addTab(self.reportText, 'fit')
        self.texts.addTab(self.previewText, 'export preview')
        column.addWidget(self.texts, 1)
        split.addWidget(right)
        split.setSizes([300, 640, 560])
        self.comparePage = pointCompare.ComparePage(self)
        self.pages.addTab(self.comparePage, 'Compare')
        self.paramPage = pointParam.ParamPage(self)
        self.pages.addTab(self.paramPage, 'Parameter study')
        self.planePage = pointPlane.PlanePage(self)
        self.pages.addTab(self.planePage, 'hkl plane')
        self.listPage = pointList.ListPage(self)
        self.pages.addTab(self.listPage, 'Reflection list')

    # ----------------------------------------------------------------- files

    def folder(self):
        """The folder of the Files tab."""
        return self.main.filesTab.folderEdit.text().strip()

    def listFolder(self):
        folder = self.folder()
        selected = {item.text() for item in self.fileList.selectedItems()}
        self.fileList.clear()
        self.comparePage.listFolder()
        self.paramPage.listFolder()
        self.planePage.listFolder()
        if not os.path.isdir(folder):
            self.folderLabel.setText('Choose a folder in the Files tab.' if not folder else '%s is not a folder' % folder)
            return
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(('.ccl', '.dat')) and os.path.isfile(os.path.join(folder, n)))
        for name in names:
            item = QtWidgets.QListWidgetItem(name)
            item.setData(PATH_ROLE, os.path.join(folder, name))
            self.fileList.addItem(item)
            item.setSelected(name in selected)
        self.folderLabel.setText('%d .ccl and .dat files in %s' % (len(names), os.path.basename(os.path.normpath(folder))))
        self.folderLabel.setToolTip('The folder of the Files tab: %s' % folder)

    def _selectedPaths(self):
        paths = [item.data(PATH_ROLE) for item in self.fileList.selectedItems()]
        if not paths:
            self.statusMessage.emit('Point detector: select one or more files first')
        return paths

    def openSelected(self):
        paths = self._selectedPaths()
        if paths:
            self.openFiles(paths)

    def appendSelected(self):
        paths = self._selectedPaths()
        if paths:
            self.appendFiles(paths)

    def _read(self, paths):
        """The files that can be read; the others are named."""
        files, refused, gone = [], [], False
        for path in paths:
            if not os.path.isfile(path):
                refused.append('%s: no longer in the folder (renamed or removed since it was listed); the list is '
                               'brought up to date' % os.path.basename(path))
                gone = True
                continue
            try:
                files.append(cclRead.readPointFile(path))
            except (cclRead.CclError, IOError, OSError, UnicodeDecodeError) as error:
                refused.append('%s: %s' % (os.path.basename(path), error))
        if refused:
            G.errorBox(self, G.APP_NAME, 'Not opened:\n\n' + '\n'.join(refused))
        if gone:
            self.listFolder()
        return files

    def _add(self, files):
        """Merge the scans of the files into those open, then add them all; return how many were merged and the rows that
        changed. Scans already open (the same counts: a file opened again, or a copy) are left out, and said so."""
        merged, changed, repeats = 0, set(), []
        for ccl in files:
            ccl.scans, repeated = cclMerge.newScans(self.scans, ccl.scans)
            if repeated:
                repeats.append('%s: %d scans already open (the same counts), not added again' % (ccl.name, len(repeated)))
            if not ccl.scans and repeated:
                continue
            # into the scans open, then the rest of the file into each other: the same, whatever the order of the files
            pairs = cclMerge.mergeInto(self.scans, ccl.scans) if self.scans else []
            changed.update(i for i, _ in pairs)
            taken = {j for _, j in pairs}
            merged += len(pairs) + len(cclMerge.mergeDuplicates([s for j, s in enumerate(ccl.scans) if j not in taken]))
            self.scans += ccl.scans
            self.files.append(ccl)
        if repeats:
            G.noteBox(self, G.APP_NAME, 'Left out, so that the same counts are not merged with themselves:\n\n' +
                      '\n'.join(repeats))
        return merged, changed

    def openFiles(self, paths):
        """Read the files; their scans replace those in the table, merged where they are of the same reflection. A file
        that cannot be read is named, the others open."""
        files = self._read(paths)
        if not files:
            return
        self.files, self.scans, self.fits, self.intensities, self.noIntensity = [], [], {}, {}, {}
        merged, _ = self._add(files)
        self._fillTable()
        self.statusMessage.emit('Point detector: %d scans from %d files, %d merged into others' % (
            len(self.scans), len(files), merged))

    def appendFiles(self, paths):
        """Read the files and add their scans to those in the table, merged into those of the same reflection; a scan
        that others were merged into loses its fit."""
        files = self._read(paths)
        if not files:
            return
        merged, changed = self._add(files)
        for row in changed:
            self.fits.pop(row, None)
        self._fillTable(keep=True)
        self.statusMessage.emit('Point detector: %d scans added from %d files, %d merged into others' % (
            sum(len(f.scans) for f in files), len(files), merged))

    # ----------------------------------------------------------------- scans

    def tickAll(self):
        merged = {id(m) for s in self.scans for m in s.merged}
        for scan in self.scans:
            scan.export = id(scan) not in merged
        self._ticksFromScans()

    def untickAll(self):
        for scan in self.scans:
            scan.export = False
        self._ticksFromScans()

    def _ticksFromScans(self):
        self.table.blockSignals(True)
        for row, scan in enumerate(self.scans):
            self.table.item(row, 0).setCheckState(QtCore.Qt.Checked if scan.export else QtCore.Qt.Unchecked)
        self.table.blockSignals(False)
        self._preview()

    def mergeSelected(self):
        rows = self.selectedRows()
        if len(rows) < 2:
            self.statusMessage.emit('Point detector: select two or more scans in the table (Ctrl or Shift) to merge them')
            return
        into, done = rows[0], 0
        held = self._heldBy(into)
        if held is not None:
            G.errorBox(self, G.APP_NAME, 'Not merged: row %d is merged into row %d. Merge into row %d, or Restore row %d '
                       'first.' % (into + 1, held + 1, held + 1, into + 1))
            return
        refused = []
        for row in rows[1:]:
            held = self._heldBy(row)
            if held is not None and held != into:
                refused.append('row %d is merged into row %d' % (row + 1, held + 1))
                continue
            try:
                done += cclMerge.merge(self.scans[into], self.scans[row])
            except ValueError as error:
                G.errorBox(self, G.APP_NAME, str(error))
        if refused:
            G.errorBox(self, G.APP_NAME, 'Not merged into row %d: %s. Restore it first.' % (into + 1, '; '.join(refused)))
        self.fits.pop(into, None)
        self._fillTable(keep=True)
        self.statusMessage.emit('Point detector: %d scans merged into row %d' % (done, into + 1))

    def restoreSelected(self):
        """Undo the merges into the selected rows; a selected row merged into another is taken out of it."""
        rows = self.selectedRows()
        for row in rows:
            held = self._heldBy(row)
            if held is not None:
                cclMerge.unmerge(self.scans[held], self.scans[row])
                self.fits.pop(held, None)
            else:
                cclMerge.restore(self.scans[row])
            self.fits.pop(row, None)
        self._fillTable(keep=True)
        self.statusMessage.emit('Point detector: %d scans restored' % len(rows))

    def _heldBy(self, row):
        """The row the scan of this row is merged into, or None."""
        holder = cclMerge.holderOf(self.scans, self.scans[row])
        return None if holder is None else next(i for i, s in enumerate(self.scans) if s is holder)

    # ----------------------------------------------------------------- table

    def _setHeaders(self, modes):
        angles = ANGLE_HEADERS[tuple(sorted(set(modes)))] if modes else ANGLE_HEADERS[('nb',)]
        self.table.setHorizontalHeaderLabels(COLUMNS[:7] + list(angles) + COLUMNS[11:])
        self.table.setColumnHidden(PHI, not angles[3])

    def _name(self, scan):
        """A scan in a few words: file number and scan number."""
        return '%s scan %d' % (shortName(scan.source.name), scan.number)

    def _fillTable(self, keep=False):
        """The table from the scans; keep: the row shown stays, and the fits there are fill their columns."""
        shown = self.selectedRow() if keep else None
        into = {id(m): s for s in self.scans for m in s.merged}
        self.infoLabel.setText('\n'.join(fileSummary(ccl) for ccl in self.files))
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self._setHeaders([ccl.mode for ccl in self.files])
        self.table.setRowCount(len(self.scans))
        for row, scan in enumerate(self.scans):
            tick = QtWidgets.QTableWidgetItem('')
            tick.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            tick.setCheckState(QtCore.Qt.Checked if scan.export else QtCore.Qt.Unchecked)
            if id(scan) in into:
                tick.setToolTip('merged into %s' % self._name(into[id(scan)]))
            self.table.setItem(row, 0, tick)
            number = '%d' % scan.number + (' (+%d)' % len(scan.merged) if scan.merged else '')
            cells = [shortName(scan.source.name), number, scan.hklText(), scan.motor, '%d' % scan.points,
                     '%.4g' % scan.step]
            cells += ['' if v is None or not np.isfinite(v) else '%.2f' % v for v in _angleValues(scan)]
            cells += ['' if not np.isfinite(v) else '%.3f' % v for v in (scan.temperature, scan.field)]
            cells += ['%.0f' % scan.monitor, '', '', '']
            for column, text in enumerate(cells, start=1):
                self.table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
            self.table.item(row, 1).setToolTip(scan.source.name)
            if scan.merged:
                self.table.item(row, 2).setToolTip('merged into it: ' + ', '.join(self._name(m) for m in scan.merged))
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        if self.scans:
            self.table.selectRow(shown if shown is not None and shown < len(self.scans) else 0)
        if keep:
            self._intensities()
        self._shown()
        self._preview()

    def _tickChanged(self, item):
        if item.column() == 0 and item.row() < len(self.scans):
            row, checked = item.row(), item.checkState() == QtCore.Qt.Checked
            held = self._heldBy(row) if checked else None
            if held is not None:
                # its counts are written with the row it is merged into: a tick of its own would write them twice
                self.table.blockSignals(True)
                item.setCheckState(QtCore.Qt.Unchecked)
                self.table.blockSignals(False)
                checked = False
                self.statusMessage.emit('Point detector: row %d is merged into row %d and written with it; Restore it to '
                                        'write it on its own' % (row + 1, held + 1))
            self.scans[row].export = checked
            self._preview()

    def selectedRow(self):
        """The row shown: the current one of the table."""
        row = self.table.currentRow()
        return row if 0 <= row < len(self.scans) else None

    def selectedRows(self):
        """The rows selected in the table, in order."""
        return sorted(index.row() for index in self.table.selectionModel().selectedRows())

    def selectedScan(self):
        row = self.selectedRow()
        return None if row is None else self.scans[row]

    def ticked(self):
        """The rows whose export box is ticked."""
        return [row for row in range(self.table.rowCount())
                if self.table.item(row, 0).checkState() == QtCore.Qt.Checked]

    # ----------------------------------------------------------------- options

    def method(self):
        return 'Area' if self.areaRadio.isChecked() else 'Function'

    def target(self):
        return 'FullProf' if self.fullprofRadio.isChecked() else 'Jana'

    def options(self):
        """What the intensity is: method, Lorentz, form of the errors."""
        return dict(method=self.method(), lorentzCorrection=self.opts['lorentz'], areaError=self.opts['areaError'],
                    rawArea=self.opts['rawArea'])

    def tailCorrected(self, row):
        """Whether the intensity of a row is tail-corrected (cclFit.tailCorrected) as the options are now."""
        fit, o = self.fits.get(row), self.options()
        return fit is not None and cclFit.tailCorrected(fit, o['method'], o['areaError'], o['rawArea'])

    def notCovered(self, row):
        """Whether a tail-corrected row covers too little of its peak to have an Area (cclFit.covered)."""
        fit = self.fits.get(row)
        return self.tailCorrected(row) and not cclFit.covered(getattr(fit, 'byHandScan', None) or self.scans[row], fit)

    def _summary(self):
        o = self.opts
        words = [pointModel.summary(self.peaks, self.modelSettings), pointModel.widthSummary(o['width']),
                 'per monitor %g' % o['monitor'], 'Lorentz' if o['lorentz'] else 'no Lorentz', 'errors %s' % o['areaError'],
                 'weights %s' % o['weights']]
        if o['fitFrom'] or o['fitTo']:
            words.append('fit from %s to %s' % (o['fitFrom'] or 'start', o['fitTo'] or 'end'))
        if o['rawArea']:
            words.append('raw in-range Area')
        if cclFit.SKEWED in self.peaks:
            words.append(pointModel.neighbourSummary(o['neighbours']))
        self.summaryLabel.setText('; '.join(words))
        self.areaRadio.setToolTip(pointModel.areaTip(self.modelSettings))

    def setOptions(self, **values):
        """Change what the Settings pop-up sets: monitor, fitFrom, fitTo, areaError, weights, lorentz, precision, and
        peaks with settings (the model)."""
        peaks, settings = values.pop('peaks', None), values.pop('settings', None)
        unknown = set(values) - set(pointModel.DEFAULTS)
        if unknown:
            raise ValueError('no such setting: %s' % ', '.join(sorted(unknown)))
        self.opts.update(values)
        if peaks is not None:
            self.setModel(peaks, settings if settings is not None else cclFit.defaults(peaks))
        self._summary()
        self._optionsChanged()

    def setModel(self, peaks, settings):
        """The model of the next fits: peaks and the settings of their parameters (see cclFit)."""
        self.peaks = list(peaks)
        self.modelSettings = pointModel.withPeaks(self.peaks, settings, {i: i for i in range(len(self.peaks))})
        self._summary()

    def openSettings(self):
        dialog = pointModel.SettingsDialog(self, dict(self.opts, peaks=self.peaks, settings=self.modelSettings),
                                           self.settingsSize)
        accepted = dialog.exec_()
        self.settingsSize = (dialog.width(), dialog.height())
        if accepted:
            self.setOptions(**dialog.values())
            self.statusMessage.emit('Point detector: settings changed; a changed model, fit range or fit weights take effect '
                                    'at the next fit')

    def _optionsChanged(self, *_):
        self._intensities()
        self._shown()
        self.comparePage.optionsChanged()
        self.paramPage.optionsChanged()

    # ----------------------------------------------------------------- fit

    def _fitRows(self, rows):
        limits = pointModel.fitRange(self, self.opts)
        if limits is None:
            return
        fitFrom, fitTo = limits
        failed, doubtful, kept = [], [], []
        ticks = {row: self.scans[row].export for row in rows}

        def fitOne(row):
            entry = self.byHand.get(pointHand.key(self.scans[row]))
            if entry:
                fit, fitted = pointHand.handFit(self.scans[row], entry, self.opts['monitor'], fitFrom, fitTo,
                                                self.modelSettings, self.peaks, self.opts['weights'], self.opts['width'],
                                                pointModel.neighbours(self.opts))
                if fitted is not self.scans[row]:
                    fit.byHandScan = fitted          # points left out: the intensity is of the points fitted
            else:
                fit = cclFit.fitScan(self.scans[row], self.opts['monitor'], fitFrom, fitTo, self.modelSettings,
                                     self.peaks, self.opts['weights'], self.opts['width'], pointModel.neighbours(self.opts),
                                     broadTest=True)
            self.fits[row] = fit
            if (not fit.success or fit.warnings) and cclFit.trusted(fit, self.method()):
                kept.append(row)                     # Area above the end points: the peak fit does not enter it
            elif not fit.success:
                failed.append(row)
                self.scans[row].export = False       # nothing to export: unticked, so it is seen
            elif fit.warnings:
                doubtful.append(row)
                self.scans[row].export = False       # a fit not to be trusted is left out until ticked by hand

        done = pointModel.fitEach(self, rows, fitOne)
        refitted = self._refitWidth()
        if refitted and len(done) == len(rows):
            # a and b changed: the scans again with the new width model (their ticks as before the fits, and their
            # lists afresh)
            failed, doubtful, kept = [], [], []
            for row in done:
                self.scans[row].export = ticks[row]
            done = pointModel.fitEach(self, done, fitOne)
        self._ticksFromScans()
        self._intensities()
        self._shown()
        self._summary()
        self.statusMessage.emit('Point detector: %d scans fitted%s%s%s%s%s' % (
            sum(1 for row in done if self.fits[row].success),
            ', %d failed and unticked (see the fit column)' % len(failed) if failed else '',
            ', %d to check and unticked (see the fit column)' % len(doubtful) if doubtful else '',
            ', %d with a peak fit that failed or is to check, kept ticked: their Area above the end points does not '
            'need it' % len(kept) if kept else '', pointModel.cancelled(done, rows), refitted))

    def _refitWidth(self):
        """Refit a and b of the width model to the strong normal-beam peaks of the fits there are, and the bisecting
        width to the strong bisecting peaks, when it is used and refitted; set them when they change by more than 2 %.
        What to say of it ('' when they stay)."""
        width = self.opts['width']
        if not width.get('use', True) or not width.get('auto', True):
            return ''
        rows = sorted(self.fits)
        scans, fits = [self.scans[r] for r in rows], [self.fits[r] for r in rows]
        words = []
        nu, gamma, sigma = cclFit.strongWidths(scans, fits, self.opts['monitor'])
        new, why = pointWidth.refit(nu, gamma, sigma, width, 'refitted')
        if not why and (abs(new['a'] / width['a'] - 1) > 0.02 or abs(new['b'] - width['b']) > 0.02 * max(width['b'], 1e-3)):
            width = new
            words.append('a %.4g, b %.4g (%d strong normal-beam peaks)' % (new['a'], new['b'], new['peaks']))
        _, _, sigma = cclFit.strongWidths(scans, fits, self.opts['monitor'], mode='bi')
        new, why = pointWidth.refitBisecting(sigma, width, 'refitted')
        before = pointWidth.sigma(0.0, 90.0, width, 'bi')
        if not why and abs(new['aBi'] / before - 1) > 0.02:
            width = new
            words.append('bisecting %.4g (%d strong bisecting peaks)' % (new['aBi'], new['peaksBi']))
        if width.get('direction'):
            psi, sigma = cclFit.strongDirections(scans, fits, self.opts['monitor'], width['direction'])
            new, why = pointWidth.refitDirection(psi, sigma, width, 'refitted')
            if why:
                self.statusMessage.emit('Point detector: %s' % why)
            elif 'sPerp' not in width or 'sPar' not in width or abs(new['sPerp'] / width['sPerp'] - 1) > 0.02 or \
                    abs(new['sPar'] / width['sPar'] - 1) > 0.02:
                width = new
                words.append('by direction %s: s_perp %.4g, s_par %.4g (%d strong peaks)' % (
                    ' '.join('%g' % v for v in new['direction']), new['sPerp'], new['sPar'], new['peaksDir']))
        if not words:
            return ''
        self.opts['width'] = dict(width, auto=True)
        return '; width model refitted: %s (the scans fitted again with it)' % ', '.join(words)

    def openByHand(self):
        """The pop-up of the scan shown (the button "This scan..." and a right-click on a row); returns it."""
        row = self.selectedRow()
        if row is None:
            G.errorBox(self, G.APP_NAME, 'Open a file, and select a scan in the table, first.')
            return None
        if self.byHandDialog is not None:
            self.byHandDialog.close()
        self.byHandDialog = pointHand.ByHandDialog(self, row)
        self.byHandDialog.show()
        self.byHandDialog.raise_()
        return self.byHandDialog

    def _rightClick(self, place):
        row = self.table.rowAt(place.y())
        if 0 <= row < len(self.scans):
            self.table.selectRow(row)
            self.openByHand()

    def fitSelected(self):
        row = self.selectedRow()
        if row is not None:
            self._fitRows([row])

    def fitTicked(self):
        self._fitRows(self.ticked())

    def intensityOf(self, row):
        """(I, sigma) of a fitted row per the monitor shown, or None."""
        fit = self.fits.get(row)
        if fit is None or not (fit.success or cclFit.withoutPeakFit(fit, self.method())):
            return None
        scan = getattr(fit, 'byHandScan', None) or self.scans[row]
        return cclFit.intensity(scan, fit, monitor=self.opts['monitor'], **self.options())

    def _intensities(self):
        """The fit, I and sigma columns, from the fits there are and the options of the intensity; kept in
        self.intensities ({row: (I, sigma)}) for the export."""
        self.intensities, self.noIntensity = {}, {}
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            fit, cells = self.fits.get(row), ['', '', '']
            kept = fit is not None and (not fit.success or fit.warnings) and cclFit.trusted(fit, self.method())
            doubtful = fit is not None and fit.success and fit.warnings and not kept
            if fit is not None:
                cells[0] = pointModel.fitCell(fit, pointHand.key(self.scans[row]) in self.byHand)
                values = self.intensityOf(row)
                if values is not None and self.notCovered(row):
                    cells[0] += ', ' + cclFit.NOT_COVERED_TEXT
                elif values is not None and self.tailCorrected(row):
                    cells[0] += ', tail-corrected'
                if values is not None and all(np.isfinite(v) for v in values):
                    self.intensities[row] = values
                    cells[1:] = [('(%.2f)' if doubtful else '%.2f') % v for v in values]
                elif values is not None and self.notCovered(row):
                    self.noIntensity[row] = '%s (under %g %% of it inside)' % (cclFit.NOT_COVERED_TEXT,
                                                                              100 * cclFit.MIN_COVER)
                elif values is not None:
                    self.noIntensity[row] = whyNoIntensity(self.scans[row], self.opts['lorentz'])
                else:
                    self.noIntensity[row] = 'the fit failed (see the fit column)'
            for column, text in zip((14, 15, 16), cells):
                self.table.item(row, column).setText(text)
                self.table.item(row, column).setToolTip(self.noIntensity.get(row, ''))
            if kept:
                tip = KEPT % (('failed: %s' % fit.message) if not fit.success else
                              'is not to be trusted: %s' % '; '.join(fit.warnings))
                for column in (14, 15, 16):
                    self.table.item(row, column).setToolTip(tip + (' No intensity: %s.' % self.noIntensity[row]
                                                                   if row in self.noIntensity else ''))
            elif fit is not None and not fit.success:
                for column in (14, 15, 16):
                    self.table.item(row, column).setToolTip(FAILED % fit.message)
            if doubtful:
                tip = 'Not to be trusted, unticked when fitted: %s.' % '; '.join(fit.warnings)
                for column in (14, 15, 16):
                    self.table.item(row, column).setToolTip(tip)
        self.table.blockSignals(False)
        self._preview()

    # ----------------------------------------------------------------- export

    def exported(self):
        """The rows that Export writes: ticked, fitted, with h k l (a .dat file has none: FullProf and Jana need it), and
        along omega (cclExport.alongOmega)."""
        return [row for row in self.ticked() if row in self.intensities and np.all(np.isfinite(self.scans[row].hkl))
                and cclExport.alongOmega(self.scans[row])]

    def notAlongOmega(self):
        """The ticked, fitted rows with h k l that are not written because they are not along omega."""
        return [row for row in self.ticked() if row in self.intensities and np.all(np.isfinite(self.scans[row].hkl))
                and not cclExport.alongOmega(self.scans[row])]

    def withoutHkl(self):
        """The ticked, fitted rows that are not written because they have no h k l."""
        return [row for row in self.ticked() if row in self.intensities and not np.all(np.isfinite(self.scans[row].hkl))]

    def exportTexts(self):
        """{extension: text} of what Export writes."""
        rows = self.exported()
        return cclExport.contents([self.scans[r] for r in rows], [self.intensities[r] for r in rows], self.target(),
                                  self.opts['precision'], self.opts['monitor'])

    def exportNote(self):
        """The note beside the export: the intensity as set now, and the model and range each written scan was fitted
        with (not the settings of now, which may have changed since)."""
        o, rows = self.opts, self.exported()
        import DMCpyZEBRA
        along = self.notAlongOmega()
        return cclExport.note([self.scans[r] for r in rows], self.target(), o['precision'], o['monitor'],
                              self.method(), o['areaError'], o['lorentz'], None, None,
                              [cclExport.fileText(ccl) for ccl in self.files],
                              getattr(DMCpyZEBRA, '__version__', ''),
                              fits=[self._fitText(r) for r in rows],
                              ends=[self.fits[r].ends for r in rows],
                              leftOut=[cclExport.notAlongOmega([self.scans[r] for r in along]) + ' (the intensity is '
                                       'an integral over omega)'] if along else [],
                              widths=[self.fits[r].widthModel for r in rows])

    def _fitText(self, row):
        """The fit of a row in the words of the export note, with what was set by hand."""
        entry = self.byHand.get(pointHand.key(self.scans[row]))
        fit = self.fits[row]
        text = pointModel.fitDescription(fit)
        if fit.broad and fit.broad.get('used'):
            o = self.options()
            text += '; broad part %.6g +- %.3g' % cclFit.broadIntensity(getattr(fit, 'byHandScan', None) or
                                                                       self.scans[row], fit, o['method'],
                                                                       o['lorentzCorrection'], self.opts['monitor'])
        if self.notCovered(row):
            text += '; ' + pointModel.NOT_COVERED_WORDS
        elif self.tailCorrected(row):
            text += '; ' + pointModel.TAIL_WORDS
        return text + ('; ' + pointHand.entryText(entry) if entry else '')

    def _preview(self, *_):
        if not self.scans:
            self.previewText.setPlainText('')
            return
        texts = self.exportTexts()
        text = ''.join('%s\n%s' % (ext, text) for ext, text in texts.items()) or \
            'Nothing to export: fit the scans, and tick their export box.'
        missing = len(self.withoutHkl())
        if missing:
            text += '\n%d ticked scan%s no h k l (a .dat file): FullProf and Jana need h k l, so %s not written.' % (
                missing, ' has' if missing == 1 else 's have', 'it is' if missing == 1 else 'they are')
        along = [self.scans[row] for row in self.notAlongOmega()]
        if along:
            text += '\n%d ticked scan%s along %s, not omega: FullProf and Jana take the integral over omega, divided ' \
                    'by the Lorentz factor of an omega scan, so %s not written.' % (
                        len(along), ' is' if len(along) == 1 else 's are', ' and '.join(sorted({s.motor for s in along})),
                        'it is' if len(along) == 1 else 'they are')
        if self.mixedModes():
            text += '\nThe scans to write are of normal beam and bisecting: their angle columns differ, so they cannot ' \
                    'share one file. Untick those of one mode.'
        if self.mixedWavelengths():
            text += '\n' + self._wavelengthsText()
        empty =[row for row in self.ticked() if row in self.noIntensity]
        if empty:
            text += '\n%d ticked scan%s no intensity, so %s not written: %s.' % (
                len(empty), ' has' if len(empty) == 1 else 's have', 'it is' if len(empty) == 1 else 'they are',
                '; '.join(sorted({self.noIntensity[row] for row in empty})))
        self.previewText.setPlainText(text)

    def exportDialog(self):
        if not self.exported():
            G.errorBox(self, G.APP_NAME, 'Nothing to export: fit the scans, and tick their export box.')
            return
        start = os.path.join(self.folder(), os.path.splitext(self.files[0].name)[0])
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export for %s' % self.target(), start, 'all files (*)')
        if path:
            self.exportTo(path)

    def mixedModes(self):
        """Whether the scans to write are of both normal beam and bisecting."""
        return len({self.scans[r].mode for r in self.exported()}) > 1

    def mixedWavelengths(self):
        """Whether the scans to write were measured at more than one wavelength (cclMerge.WAVELENGTH apart)."""
        return len(cclMerge.wavelengths([self.scans[r] for r in self.exported()])) > 1

    def _wavelengthsText(self):
        found = [cclExport.wavelengthText(w) for w in cclMerge.wavelengths([self.scans[r] for r in self.exported()])]
        return ('The scans to write were measured at %s (%s): their intensities are not of one measurement, so they '
                'cannot share one file. Untick those of all but one wavelength.' % (
                    'two wavelengths' if len(found) == 2 else '%d wavelengths' % len(found), ' and '.join(found)))

    def exportTo(self, path):
        """Write the export to path (its extension, if any, is replaced); return the paths written ([] when it could
        not be written, which is said)."""
        if self.mixedModes():
            G.errorBox(self, G.APP_NAME, 'Not written: the scans to write are of normal beam and bisecting, whose angle '
                       'columns differ, so they cannot share one file. Untick those of one mode, and write each mode '
                       'on its own.')
            return []
        if self.mixedWavelengths():
            G.errorBox(self, G.APP_NAME, 'Not written: ' + self._wavelengthsText())
            return []
        base = os.path.splitext(path)[0] if os.path.splitext(path)[1].lower() in (
            '.comm', '.incomm', '.col', '.incol', '.txt') else path
        return pointModel.writeExport(self, base, self.exportTexts(), self.exportNote(), self.target(), self.statusMessage)

    # ----------------------------------------------------------------- plot

    def _shown(self, *_):
        """Draw the scan shown, with its fit, and write its report."""
        figure = self.canvas.figure
        figure.clear()
        row = self.selectedRow()
        report = ''
        if row is not None:
            scan = self.scans[row]
            monitor = self.opts['monitor']
            counts, errors = scan.normalised(monitor)
            ax = figure.add_subplot(111)
            ax.errorbar(scan.x, counts, yerr=errors, fmt='o', color=C_POINTS, ecolor=C_POINTS, elinewidth=0.8,
                        capsize=0, label='counts')
            fit = self.fits.get(row)
            if fit is not None and fit.success:
                k = monitor / fit.monitor
                x = np.linspace(scan.x.min(), scan.x.max(), 400)
                ax.plot(x, k * fit.total(x), '-', color=C_FIT, label='fit')
                ax.plot(x, k * fit.background(x), '--', color=C_BACKGROUND, label='background')
                for i in range(len(fit.peaks)):
                    ax.plot(x, k * fit.component(i, x), '--', color=C_PEAK, label='peak' if i == 0 else '_peak%d' % i)
                for end in (fit.fitFrom, fit.fitTo):
                    ax.axvline(end, color=C_RANGE, ls=':', lw=0.8)
                ax.legend(loc='upper right')
            elif fit is not None and fit.ends:              # no peak fit, but the background that Area is above
                ax.axhline(monitor / fit.monitor * fit.level, ls='--', color=C_BACKGROUND, label='background')
                ax.legend(loc='upper right')
            ax.set_xlabel('%s (%s)' % scan.quantity() + (', o2t scan' if scan.motor == 'o2t' else ''))
            ax.set_ylabel('counts per monitor %g' % monitor)
            ax.text(0.02, 0.97, '%s, scan %d, (%s)' % (scan.source.name, scan.number, scan.hklText()),
                    transform=ax.transAxes, va='top', fontsize=8)
            entry = self.byHand.get(pointHand.key(scan))
            if entry and entry.get('dropped'):
                out = np.zeros(scan.points, dtype=bool)
                for v in entry['dropped']:
                    out |= np.isclose(scan.x, v)
                ax.plot(scan.x[out], counts[out], 'x', color='0.55', ms=7, label='left out')
            if fit is not None:
                report = fit.report() + ('\n' + pointHand.entryText(entry) if entry else '')
                values = self.intensityOf(row)
                if values is not None:
                    o = self.options()
                    report += '\nI = %.6g +- %.3g  (%s, errors %s%s)' % (
                        values[0], values[1], o['method'], o['areaError'],
                        ', Lorentz %.4g' % cclFit.lorentz(scan) if o['lorentzCorrection'] else ', no Lorentz')
                    _, counting, width = cclFit.intensityParts(getattr(fit, 'byHandScan', None) or scan, fit,
                                                               monitor=self.opts['monitor'], **o)
                    part = cclFit.broadIntensity(getattr(fit, 'byHandScan', None) or scan, fit, o['method'],
                                                 o['lorentzCorrection'], self.opts['monitor'])
                    if fit.broad and fit.broad.get('used'):
                        report += '\n  broad part beside it: %.6g +- %.3g' % part
                    if self.notCovered(row):
                        report += ('\n  %s: %.4g of the model Gaussian (fitted centre, held sigma) inside the scan, '
                                   'under %g: no Area' % (cclFit.NOT_COVERED_TEXT, cclFit.tailShare(
                                       getattr(fit, 'byHandScan', None) or scan, fit), cclFit.MIN_COVER))
                    elif self.tailCorrected(row):
                        report += ('\n  tail-corrected: the in-range Area / %.4g, the share of the model Gaussian '
                                   '(fitted centre, held sigma) inside the scan'
                                   % cclFit.tailShare(getattr(fit, 'byHandScan', None) or scan, fit))
                    if width:
                        report += ('\n  its error: counting %.3g, width %.3g (I at the model sigma x (1 +- %g %%), half '
                                   'the spread), in quadrature' % (counting, width, 100 * fit.heldSpread['delta']))
        self.reportText.setPlainText(report)
        self.canvas.canvas.draw_idle()

    # ----------------------------------------------------------------- settings

    def settings(self):
        return dict(self.opts, model={'peaks': list(self.peaks), 'settings': self.modelSettings}, method=self.method(),
                    target=self.target(), plane=self.planePage.settings(), list=self.listPage.settings(),
                    byHand={k: dict(v) for k, v in self.byHand.items()},
                    settingsSize=list(self.settingsSize) if self.settingsSize else None)

    def applySettings(self, blob):
        """The settings saved by settings(). Anything missing or of the wrong kind takes its default, so that a broken
        settings file does not stop the window."""
        blob = blob if isinstance(blob, dict) else {}
        d = pointModel.DEFAULTS
        opts = dict(d)
        opts['monitor'] = pointModel.asNumber(blob.get('monitor'), d['monitor'], positive=True)
        opts['fitFrom'] = pointModel.asLimit(blob.get('fitFrom'), d['fitFrom'])
        opts['fitTo'] = pointModel.asLimit(blob.get('fitTo'), d['fitTo'])
        opts['lorentz'] = pointModel.asBool(blob.get('lorentz'), d['lorentz'])
        opts['rawArea'] = pointModel.asBool(blob.get('rawArea'), d['rawArea'])
        precision = blob.get('precision')
        if isinstance(precision, (int, float)) and not isinstance(precision, bool) and precision in cclExport.PRECISIONS:
            opts['precision'] = int(precision)
        if isinstance(blob.get('areaError'), str) and blob['areaError'] in cclFit.AREA_ERRORS:
            opts['areaError'] = blob['areaError']
        if isinstance(blob.get('weights'), str) and blob['weights'] in cclFit.WEIGHTS:
            opts['weights'] = blob['weights']
        opts['width'] = pointModel.asWidth(blob.get('width'), d['width'])
        opts['neighbours'] = pointModel.asNeighbours(blob.get('neighbours'), d['neighbours'])
        self.opts = opts
        self.settingsSize = pointModel.savedSize(blob.get('settingsSize'))
        self.byHand = pointHand.asByHand(blob.get('byHand'))
        (self.functionRadio if blob.get('method') == 'Function' else self.areaRadio).setChecked(True)
        (self.janaRadio if blob.get('target') == 'Jana' else self.fullprofRadio).setChecked(True)
        model = blob.get('model') if isinstance(blob.get('model'), dict) else {}
        peaks = model.get('peaks') if isinstance(model.get('peaks'), list) else []
        peaks = [p for p in peaks if isinstance(p, str) and p in cclFit.PEAKS] or ['Gaussian']
        settings = cclFit.defaults(peaks)
        saved = model.get('settings') if isinstance(model.get('settings'), dict) else {}
        defaults = cclFit.defaults(peaks)
        for name, s in saved.items():
            if name in settings and isinstance(s, dict):
                settings[name] = pointModel.savedParameter(s, settings[name])
                if settings[name].get('tie') and settings[name]['tie'] not in settings:
                    settings[name]['tie'] = defaults[name].get('tie')
        if blob.get('background') == 'sloped' and 'model' not in blob:        # settings of before the model
            settings.update(pointModel.SLOPED)
        self.setModel(peaks, settings)
        self.planePage.applySettings(blob.get('plane'))
        self.listPage.applySettings(blob.get('list'))
        self._optionsChanged()
