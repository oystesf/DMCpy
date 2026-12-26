# SPDX-License-Identifier: GPL-3.0-or-later
"""The Parameter study page of the Point detector tab: many scans (mostly .dat files) of one thing under a changing
parameter (temperature, field, h, k, l, or typed by hand), each fitted along a chosen scan motor with the Settings of
the tab, shown one by one, all together, as a map of parameter against motor, and as a fitted parameter against the
parameter; and the table of every fitted parameter with its error, written as pyzebra 0.7.12 writes it. No drop-down
menus."""
import os

import numpy as np

from DMCpyZEBRA import cclExport, cclFit, cclMerge
from DMCpyZEBRA.gui import dmc_gui as G
from DMCpyZEBRA.gui import pointModel

QtCore, QtWidgets = G.QtCore, G.QtWidgets

#: the parameters a scan can be set against, and how to read them from a scan (typed: from the table)
PARAMETERS = {'temperature': lambda s: s.temperature, 'field': lambda s: s.field, 'h': lambda s: s.hkl[0],
              'k': lambda s: s.hkl[1], 'l': lambda s: s.hkl[2], 'typed': None}
COLUMNS = ['export', 'file', 'scan', 'h k l', 'motor', 'parameter', 'fit', 'value']
FAILED = 'The fit failed, so the scan was unticked when fitted and has no numbers: %s.'
PARAMETER, FIT, VALUE = 5, 6, 7


def _button(text, tip, slot):
    button = QtWidgets.QPushButton(text)
    button.setToolTip(tip)
    button.clicked.connect(slot)
    return button


class ParamPage(QtWidgets.QWidget):
    """Scans against a parameter; `tab` is the PointTab, whose settings, folder and file reading it uses."""

    def __init__(self, tab):
        super(ParamPage, self).__init__()
        self.tab = tab
        self.files, self.scans, self.fits, self.typed = [], [], {}, {}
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
        self.fileList.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.fileList.setToolTip('The .ccl and .dat files of the Files tab\'s folder: the scans of the study.')
        grid.addWidget(self.fileList, 0, 0, 1, 2)
        grid.addWidget(_button('Open', 'Read the selected files; their scans replace those of the study.', self.openSelected), 1, 0)
        grid.addWidget(_button('Append', 'Add the scans of the selected files to the study.', self.appendSelected), 1, 1)
        side.addWidget(box, 1)

        box = QtWidgets.QGroupBox('parameter')
        grid = QtWidgets.QGridLayout(box)
        self.parameterRadios = {}
        for i, name in enumerate(PARAMETERS):
            radio = QtWidgets.QRadioButton(name)
            radio.setToolTip('typed: type the parameter of each scan in the table.' if name == 'typed' else
                             'The %s of each scan.' % name)
            radio.setChecked(name == 'temperature')
            radio.toggled.connect(self._parameterChanged)
            self.parameterRadios[name] = radio
            grid.addWidget(radio, i // 3, i % 3)
        side.addWidget(box)

        self.motorBox = QtWidgets.QGroupBox('scan motor')
        self.motorBox.setToolTip('The motor each scan is fitted along, of those the scans scanned.')
        self.motorLayout = QtWidgets.QHBoxLayout(self.motorBox)
        self.motorRadios = {}
        side.addWidget(self.motorBox)

        box = QtWidgets.QGroupBox('fit')
        grid = QtWidgets.QGridLayout(box)
        grid.addWidget(_button('Tick all', 'Tick every scan.', self.tickAll), 0, 0)
        grid.addWidget(_button('Untick all', 'Untick every scan.', self.untickAll), 0, 1)
        grid.addWidget(_button('Settings...', 'The settings of the Point detector tab, the same for all its pages.',
                               self.tab.openSettings), 0, 2)
        self.summaryLabel = QtWidgets.QLabel('')
        self.summaryLabel.setWordWrap(True)
        grid.addWidget(self.summaryLabel, 1, 0, 1, 3)
        grid.addWidget(_button('Fit this scan', 'Fit the scan shown.', self.fitSelected), 2, 0, 1, 2)
        grid.addWidget(_button('Fit all ticked', 'Fit every ticked scan.', self.fitTicked), 2, 2)
        grid.addWidget(_button('Export...', 'Write every fitted parameter and its error of the ticked, fitted scans that have '
                               'a parameter,\nand a note beside it (NAME%s).' % cclExport.NOTE_SUFFIX, self.exportDialog),
                       3, 0, 1, 3)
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
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('The scans of the study. Click one to see it; with "typed", double-click the parameter to '
                              'type it.')
        self.table.itemSelectionChanged.connect(self._drawScan)
        self.table.itemChanged.connect(self._itemChanged)
        split.addWidget(self.table)

        right = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        self.plots = QtWidgets.QTabWidget()
        self.canvases = {}
        for name in ('scan', 'all scans', 'map', 'fitted parameter'):
            self.canvases[name] = G.Canvas(self, 5.0, 3.6)
            self.plots.addTab(self.canvases[name], name)
        self.plots.currentChanged.connect(self._draw)
        column.addWidget(self.plots, 3)
        row = QtWidgets.QHBoxLayout()
        self.fitParameterList = QtWidgets.QListWidget()
        self.fitParameterList.setToolTip('The fitted parameter drawn against the parameter of the study.')
        self.fitParameterList.setMaximumHeight(110)
        self.fitParameterList.currentRowChanged.connect(self._fitParameterChanged)
        row.addWidget(self.fitParameterList, 1)
        self.previewText = QtWidgets.QPlainTextEdit()
        self.previewText.setReadOnly(True)
        self.previewText.setFont(G.monospace())
        self.previewText.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.previewText.setMaximumHeight(110)
        self.previewText.setToolTip('What Export writes.')
        row.addWidget(self.previewText, 3)
        column.addLayout(row, 1)
        split.addWidget(right)
        split.setSizes([300, 520, 680])

    # ----------------------------------------------------------------- files

    def listFolder(self):
        folder = self.tab.folder()
        self.fileList.clear()
        if not os.path.isdir(folder):
            return
        for name in sorted(n for n in os.listdir(folder) if n.lower().endswith(('.ccl', '.dat'))
                           and os.path.isfile(os.path.join(folder, n))):
            item = QtWidgets.QListWidgetItem(name)
            item.setData(QtCore.Qt.UserRole + 1, os.path.join(folder, name))
            self.fileList.addItem(item)

    def _paths(self):
        paths = [item.data(QtCore.Qt.UserRole + 1) for item in self.fileList.selectedItems()]
        if not paths:
            self.tab.statusMessage.emit('Point detector: select one or more files first')
        return paths

    def openSelected(self):
        paths = self._paths()
        if paths:
            self.openFiles(paths)

    def appendSelected(self):
        paths = self._paths()
        if paths:
            self.openFiles(paths, append=True)

    def openFiles(self, paths, append=False):
        """Read the files into the study (after those there with append). Each scan is a point of the study: scans are not
        merged here (within 5 % of T, at least 0.04 K, as on the Integrate page, the points of a temperature study in small
        steps would become one average). A scan already in the study (the same counts: a file opened again, or a copy) is left out."""
        files = self.tab._read(paths)
        if not files:
            return
        if not append:
            self.files, self.scans, self.fits, self.typed = [], [], {}, {}
        repeats = []
        for f in files:
            f.scans, repeated = cclMerge.newScans(self.scans, f.scans)
            if repeated:
                repeats.append('%s: %d scans already in the study (the same counts), not added again' % (f.name,
                                                                                                         len(repeated)))
            if not f.scans and repeated:
                continue
            self.scans += f.scans
            self.files.append(f)
        notes = [n for f in files for n in ('%s: %s' % (f.name, note) for note in f.notes)] + repeats
        self.infoLabel.setText('%d scans from %d files%s' % (len(self.scans), len(self.files),
                                                             ('\n' + '\n'.join(notes)) if notes else ''))
        self._motors()
        self._fill()

    def _motors(self):
        """Radio buttons for the motors the scans scanned; the one most of them scan is chosen."""
        for radio in self.motorRadios.values():
            self.motorLayout.removeWidget(radio)
            radio.deleteLater()
        self.motorRadios = {}
        counts = {}
        for scan in self.scans:
            for motor in scan.scanned:
                counts[motor] = counts.get(motor, 0) + 1
        chosen = max(counts, key=lambda m: (counts[m], -list(counts).index(m))) if counts else None
        for motor in counts:
            radio = QtWidgets.QRadioButton(motor)
            radio.setChecked(motor == chosen)
            radio.toggled.connect(self._motorChanged)
            self.motorRadios[motor] = radio
            self.motorLayout.addWidget(radio)
        if chosen:
            self._useMotor(chosen)

    def motor(self):
        return next((m for m, r in self.motorRadios.items() if r.isChecked()), None)

    def _useMotor(self, motor):
        """Every scan that scanned the motor is fitted along it; the fits of the scans that change are dropped."""
        refused = []
        for row, scan in enumerate(self.scans):
            if motor in scan.scanned and scan.motor != motor:
                try:
                    scan.useMotor(motor)
                    self.fits.pop(row, None)
                except ValueError as error:
                    refused.append(str(error))
        if refused:
            G.errorBox(self, G.APP_NAME, 'Not along %s:\n\n%s' % (motor, '\n'.join(refused)))

    def _motorChanged(self, checked):
        if checked and self.motor():
            self._useMotor(self.motor())
            self._fill()

    # ----------------------------------------------------------------- table

    def parameterName(self):
        return next(n for n, r in self.parameterRadios.items() if r.isChecked())

    def parameterOf(self, row):
        """The parameter of a row, or None when it has none (typed and not typed, or not known)."""
        name = self.parameterName()
        value = self.typed.get(row) if name == 'typed' else PARAMETERS[name](self.scans[row])
        return None if value is None or not np.isfinite(value) else float(value)

    def _fill(self):
        shown = self.selectedRow()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.scans))
        typed = self.parameterName() == 'typed'
        for row, scan in enumerate(self.scans):
            tick = QtWidgets.QTableWidgetItem('')
            tick.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            tick.setCheckState(QtCore.Qt.Checked if scan.export else QtCore.Qt.Unchecked)
            self.table.setItem(row, 0, tick)
            value = self.parameterOf(row)
            cells = [scan.source.name, '%d' % scan.number, scan.hklText(), scan.motor,
                     '' if value is None else '%.6g' % value, '', '']
            for column, text in enumerate(cells, start=1):
                item = QtWidgets.QTableWidgetItem(text)
                editable = column == PARAMETER and typed
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable |
                              (QtCore.Qt.ItemIsEditable if editable else QtCore.Qt.NoItemFlags))
                self.table.setItem(row, column, item)
        self.table.blockSignals(False)
        if self.scans:
            self.table.selectRow(shown if shown is not None and shown < len(self.scans) else 0)
        self.optionsChanged()

    def _itemChanged(self, item):
        row = item.row()
        if row >= len(self.scans):
            return
        if item.column() == 0:
            self.scans[row].export = item.checkState() == QtCore.Qt.Checked
            self._preview()
        elif item.column() == PARAMETER and self.parameterName() == 'typed':
            text = item.text().strip()
            value = pointModel.asNumber(text, None) if text else None
            if text and value is None:
                G.errorBox(self, G.APP_NAME, 'The parameter of a scan is a finite number: %r' % text)
            self.typed[row] = value
            self._draw()
            self._preview()

    def _parameterChanged(self, checked):
        if checked:
            self._fill()

    def selectedRow(self):
        row = self.table.currentRow()
        return row if 0 <= row < len(self.scans) else None

    def ticked(self):
        return [r for r in range(self.table.rowCount()) if self.table.item(r, 0).checkState() == QtCore.Qt.Checked]

    def _ticks(self, value):
        merged = {id(m) for s in self.scans for m in s.merged}
        for scan in self.scans:
            scan.export = value and id(scan) not in merged
        self.table.blockSignals(True)
        for row, scan in enumerate(self.scans):
            self.table.item(row, 0).setCheckState(QtCore.Qt.Checked if scan.export else QtCore.Qt.Unchecked)
        self.table.blockSignals(False)
        self._preview()

    def tickAll(self):
        self._ticks(True)

    def untickAll(self):
        self._ticks(False)

    # ----------------------------------------------------------------- fit

    def _fitRows(self, rows):
        opts = self.tab.opts
        limits = pointModel.fitRange(self, opts)
        if limits is None:
            return
        fitFrom, fitTo = limits
        doubtful = []

        def fitOne(row):
            self.fits[row] = cclFit.fitScan(self.scans[row], opts['monitor'], fitFrom, fitTo,
                                            self.tab.modelSettings, self.tab.peaks, opts['weights'],
                                            opts['width'], pointModel.neighbours(opts))
            if not self.fits[row].success:
                self.scans[row].export = False     # nothing to export: unticked, so it is seen
            elif self.fits[row].warnings:
                doubtful.append(row)
                self.scans[row].export = False     # not to be trusted: left out until ticked by hand

        done = pointModel.fitEach(self, rows, fitOne)
        self._fill()
        failed = sum(1 for row in done if not self.fits[row].success)
        self.tab.statusMessage.emit('Point detector: %d scans fitted%s%s%s' % (
            len(done) - failed, ', %d failed and unticked' % failed if failed else '',
            ', %d to check and unticked (see the fit column)' % len(doubtful) if doubtful else '',
            pointModel.cancelled(done, rows)))

    def fitSelected(self):
        row = self.selectedRow()
        if row is not None:
            self._fitRows([row])

    def fitTicked(self):
        self._fitRows(self.ticked())

    def fitParameter(self):
        item = self.fitParameterList.currentItem()
        return item.text() if item else None

    def _values(self, row):
        """{name: (value, error)} of the fit of a row, lmfit's names, per the monitor shown; {} without a fit."""
        fit = self.fits.get(row)
        if fit is None or not fit.success:
            return {}
        return {n: (v, e) for n, v, e in fit.exportParameters(self.tab.opts['monitor'])}

    def optionsChanged(self, *_):
        """The fit and value columns, the list of fitted parameters, the summary, the plots and the preview."""
        self.summaryLabel.setText(self.tab.summaryLabel.text())
        names = next((list(self._values(r)) for r in range(len(self.scans)) if self._values(r)), [])
        chosen = self.fitParameter()
        self.fitParameterList.blockSignals(True)
        self.fitParameterList.clear()
        self.fitParameterList.addItems(names)
        if names:
            self.fitParameterList.setCurrentRow(names.index(chosen) if chosen in names else
                                                names.index('f1_amplitude') if 'f1_amplitude' in names else 0)
        self.fitParameterList.blockSignals(False)
        self._valueColumn()
        self._draw()
        self._preview()

    def _valueColumn(self):
        name = self.fitParameter()
        self.table.blockSignals(True)
        self.table.setHorizontalHeaderItem(VALUE, QtWidgets.QTableWidgetItem(name or 'value'))
        for row in range(self.table.rowCount()):
            fit = self.fits.get(row)
            state = '' if fit is None else ('failed' if not fit.success else 'check' if fit.warnings else 'yes')
            self.table.item(row, FIT).setText(state)
            self.table.item(row, FIT).setToolTip(FAILED % fit.message if fit is not None and not fit.success else
                                                 '; '.join(fit.warnings) if fit is not None and fit.success else '')
            values = self._values(row)
            self.table.item(row, VALUE).setText('%.4g +- %.2g' % values[name] if name in values else '')
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    def _fitParameterChanged(self, *_):
        self._valueColumn()
        self._draw()

    # ----------------------------------------------------------------- export

    def entries(self):
        """(parameter, fit, file name) of what Export writes: ticked, fitted, with a parameter."""
        return [(self.parameterOf(r), self.fits[r], self.scans[r].source.name) for r in self._written()]

    def _written(self):
        """The rows Export writes."""
        return [r for r in self.ticked() if r in self.fits and self.fits[r].success and self.parameterOf(r) is not None]

    def motorsText(self):
        """The motor the written scans were fitted along: one, or each with its number of scans."""
        counts = {}
        for r in self._written():
            counts[self.scans[r].motor] = counts.get(self.scans[r].motor, 0) + 1
        if len(counts) <= 1:
            return 'scan motor: %s' % (next(iter(counts)) if counts else self.motor())
        return 'scan motors: %s; each scan fitted along its own' % ', '.join(
            '%s (%d scan%s)' % (m, n, '' if n == 1 else 's') for m, n in counts.items())

    def _preview(self, *_):
        text = cclExport.paramStudyContents(self.entries(), self.tab.opts['monitor'])
        self.previewText.setPlainText(text or ('Nothing to export: fit the scans, tick them, and give them a parameter.'
                                               if self.scans else ''))

    def exportDialog(self):
        if not self.entries():
            G.errorBox(self, G.APP_NAME, 'Nothing to export: fit the scans, tick them, and give them a parameter.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export the parameter study',
                                                        os.path.join(self.tab.folder(), 'parameter_study.txt'),
                                                        'text (*.txt);;all files (*)')
        if path:
            self.exportTo(path)

    def exportTo(self, path):
        """Write the table to path and the note beside it; return the paths written."""
        base = os.path.splitext(path)[0]
        o, entries = self.tab.opts, self.entries()
        import DMCpyZEBRA
        lines = ['Parameter study exported by DMCpyZEBRA %s (Point detector tab)' % getattr(DMCpyZEBRA, '__version__', ''),
                 'files: %s' % ', '.join(f.name for f in self.files), 'parameter: %s' % self.parameterName(),
                 self.motorsText(), 'scans: %d' % len(entries), 'per monitor: %g' % o['monitor'],
                 cclExport.fitLine([pointModel.fitDescription(fit) for _, fit, _ in entries]),
                 'columns: the parameter, every fitted parameter and its error (lmfit\'s names), the file']
        note = base + cclExport.NOTE_SUFFIX
        try:
            with open(path, 'w') as fh:
                fh.write(cclExport.paramStudyContents(entries, o['monitor']))
            with open(note, 'w') as fh:
                fh.write('\n'.join(lines) + '\n')
        except (IOError, OSError) as error:
            G.errorBox(self, G.APP_NAME, 'Could not write the parameter study %s:\n\n%s' % (path, error))
            return []
        self.tab.statusMessage.emit('Point detector: written %s, %s' % (os.path.basename(path), os.path.basename(note)))
        return [path, note]

    # ----------------------------------------------------------------- plots

    def _draw(self, *_):
        name = self.plots.tabText(self.plots.currentIndex())
        {'scan': self._drawScan, 'all scans': self._drawAll, 'map': self._drawMap,
         'fitted parameter': self._drawParameter}[name]()

    def _axes(self, name):
        canvas = self.canvases[name]
        canvas.figure.clear()
        return canvas, canvas.figure.add_subplot(111)

    def _drawScan(self, *_):
        canvas, ax = self._axes('scan')
        row = self.selectedRow()
        if row is not None:
            scan, monitor = self.scans[row], self.tab.opts['monitor']
            counts, errors = scan.normalised(monitor)
            ax.errorbar(scan.x, counts, yerr=errors, fmt='o', color='#1f5fa9', elinewidth=0.8, capsize=0, label='counts')
            fit = self.fits.get(row)
            if fit is not None and fit.success:
                x = np.linspace(scan.x.min(), scan.x.max(), 400)
                ax.plot(x, monitor / fit.monitor * fit.total(x), '-', color='#222222', label='fit')
                ax.legend(loc='upper right')
            ax.set_xlabel('%s (%s)' % scan.quantity())
            ax.set_ylabel('counts per monitor %g' % monitor)
            ax.text(0.02, 0.97, '%s, scan %d' % (scan.source.name, scan.number), transform=ax.transAxes, va='top',
                    fontsize=8)
        canvas.canvas.draw_idle()

    def _withParameter(self):
        return [r for r in range(len(self.scans)) if self.parameterOf(r) is not None]

    def _drawAll(self):
        canvas, ax = self._axes('all scans')
        rows = sorted(self._withParameter(), key=self.parameterOf)
        monitor = self.tab.opts['monitor']
        colours = matplotlibColours(len(rows))
        for colour, row in zip(colours, rows):
            scan = self.scans[row]
            ax.plot(scan.x, scan.normalised(monitor)[0], '-o', ms=2.5, lw=0.8, color=colour,
                    label='%.4g' % self.parameterOf(row))
        if rows:
            scan = self.scans[rows[0]]
            ax.set_xlabel('%s (%s)' % scan.quantity())
            ax.set_ylabel('counts per monitor %g' % monitor)
            if len(rows) <= 12:
                ax.legend(title=self.parameterName(), fontsize=7, loc='upper right')
        canvas.canvas.draw_idle()

    def _drawMap(self):
        canvas, ax = self._axes('map')
        rows = sorted(self._withParameter(), key=self.parameterOf)
        if len(rows) >= 2:
            monitor = self.tab.opts['monitor']
            low = min(self.scans[r].x.min() for r in rows)
            high = max(self.scans[r].x.max() for r in rows)
            grid = np.linspace(low, high, 200)
            image = []
            for row in rows:
                scan = self.scans[row]
                order = np.argsort(scan.x)
                counts = scan.normalised(monitor)[0][order]
                image.append(np.interp(grid, scan.x[order], counts, left=np.nan, right=np.nan))
            values = np.array([self.parameterOf(r) for r in rows])
            y = values if len(np.unique(values)) == len(values) else np.arange(len(rows))
            mesh = ax.pcolormesh(grid, y, np.array(image), shading='nearest', cmap='viridis')
            canvas.figure.colorbar(mesh, ax=ax, label='counts per monitor %g' % monitor)
            ax.set_xlabel('%s (%s)' % self.scans[rows[0]].quantity())
            ax.set_ylabel(self.parameterName() if y is values else 'scans, in the order of %s' % self.parameterName())
        canvas.canvas.draw_idle()

    def _drawParameter(self):
        canvas, ax = self._axes('fitted parameter')
        name = self.fitParameter()
        points = [(self.parameterOf(r), self._values(r)[name]) for r in self._withParameter() if name in self._values(r)]
        if points:
            x = [p for p, _ in points]
            y = [v for _, (v, _) in points]
            e = [err for _, (_, err) in points]
            ax.errorbar(x, y, yerr=e, fmt='o', color='#c1272d', elinewidth=0.8, capsize=0)
            ax.set_xlabel(self.parameterName())
            ax.set_ylabel(name)
        canvas.canvas.draw_idle()


def matplotlibColours(n):
    """n colours from dark blue to yellow."""
    import matplotlib
    return [matplotlib.colormaps['viridis'](v) for v in np.linspace(0.0, 0.9, max(n, 1))][:n]
