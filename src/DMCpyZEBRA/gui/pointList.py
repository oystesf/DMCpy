# SPDX-License-Identifier: GPL-3.0-or-later
"""The Reflection list page of the Point detector tab: our own list of the reflections to measure with the point
detector. Choose the mode (normal beam, bisecting), the wavelength, the cell and UB (from the Sample tab, or from a .cfl,
.ccl or .dat file), the limits of the angles, of hkl and of sin(theta)/lambda, the centring, and k-vectors for
satellites. The list shows the reflections inside the limits with their angles, sorted by the angles in steps with a
snake order for less motor travel, and draws them. It can be opened from and saved as the .hkl (and .mhkl) lists NICOS
reads. There are no space-group extinctions beyond the centring and no structure factors (F2 is written as 1), as
the tab says. The maths is DMCpyZEBRA.cclList's. No drop-down menus."""
import os

import numpy as np

from DMCpyZEBRA import cclList, cclRead
from DMCpyZEBRA.gui import dmc_gui as G
from DMCpyZEBRA.gui import pointModel

QtCore, QtWidgets = G.QtCore, G.QtWidgets

NOTE = 'No space-group extinctions beyond the centring, and no structure factors: F2 is written as 1.'
MODES = {'nb': 'normal beam', 'bi': 'bisecting'}
#: the settings of a new page
DEFAULTS = {'mode': 'nb', 'wavelength': 1.178, 'cell': [5.0, 5.0, 5.0, 90.0, 90.0, 90.0],
            'ub': [0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2], 'limits': {m: dict(v) for m, v in cclList.LIMITS.items()},
            'useHkl': False, 'hkl': [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0], 'sRange': [0.0, 0.5], 'centring': 'P',
            'nuclear': True, 'kVectors': '', 'sort': {m: [list(level) for level in v] for m, v in cclList.SORT.items()}}
LIST_SUFFIX = '_list.txt'


def _button(text, tip, slot):
    button = QtWidgets.QPushButton(text)
    button.setToolTip(tip)
    button.clicked.connect(slot)
    return button


def kVectors(text):
    """k-vectors typed, one per line of three numbers; ValueError naming a line that is not."""
    vectors = []
    for number, line in enumerate(text.splitlines(), 1):
        words = line.replace(',', ' ').split()
        if not words:
            continue
        try:
            if len(words) != 3:
                raise ValueError
            vectors.append(tuple(float(w) for w in words))
        except ValueError:
            raise ValueError('k-vector line %d is not three numbers: %r' % (number, line))
    return vectors


class ListPage(QtWidgets.QWidget):
    """The reflection list; `tab` is the PointTab, whose folder and main window it uses."""

    def __init__(self, tab):
        super(ListPage, self).__init__()
        self.tab = tab
        self.opts = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
                     for k, v in DEFAULTS.items()}
        self.opts['limits'] = {m: dict(v) for m, v in DEFAULTS['limits'].items()}
        self.opts['sort'] = {m: [list(level) for level in v] for m, v in DEFAULTS['sort'].items()}
        self.reflections = None
        self.source = ''          # where the list came from: 'made' or the file opened
        self.sourcePath = None    # the file a list was opened from: it is not saved over
        self.badSteps = []        # the sort steps typed that are not numbers of at least cclList.MIN_STEP
        self._build()
        self._fromOpts()

    # ----------------------------------------------------------------- build

    def _build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        QtWidgets.QHBoxLayout(self).addWidget(split)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)
        scroll.setWidget(panel)

        box = QtWidgets.QGroupBox('crystal')
        grid = QtWidgets.QGridLayout(box)
        grid.addWidget(_button('From the Sample tab', 'The cell of the Sample tab, and its UB and wavelength when a UB is '
                               'applied to loaded files.', self.fromSample), 0, 0, 1, 3)
        grid.addWidget(_button('From a file...', 'The cell, UB and wavelength of a .cfl file of Sxtal_Refgen (also its hkl '
                               'and sin(theta)/lambda\nlimits and k-vectors) or of a .ccl or .dat file.', self.fromFileDialog),
                       0, 3, 1, 3)
        grid.addWidget(QtWidgets.QLabel('wavelength (AA)'), 1, 0, 1, 2)
        self.wavelengthSpin = G.spin(1.178, 0.1, 10.0, 0.001, 4, 90)
        grid.addWidget(self.wavelengthSpin, 1, 2)
        self.cellSpins = []
        for i, name in enumerate(('a', 'b', 'c', 'alpha', 'beta', 'gamma')):
            spin = G.spin(5.0, 0.1, 1000.0, 0.01, 4, 75) if i < 3 else G.spin(90.0, 10.0, 170.0, 0.1, 3, 75)
            spin.setToolTip('The cell (AA, degrees): kept with the list; the angles come from the UB.')
            self.cellSpins.append(spin)
            grid.addWidget(QtWidgets.QLabel(name), 2 + i // 3 * 2, i % 3 * 2)
            grid.addWidget(spin, 2 + i // 3 * 2, i % 3 * 2 + 1)
        self.ubEdits = []
        for row in range(3):
            edit = QtWidgets.QLineEdit()
            edit.setToolTip('Row %d of the UB (Busing and Levy, 1/AA, without 2 pi), three numbers.' % (row + 1))
            self.ubEdits.append(edit)
            grid.addWidget(QtWidgets.QLabel('UB row %d' % (row + 1) if row == 0 else ''), 6 + row, 0, 1, 2)
            grid.addWidget(edit, 6 + row, 2, 1, 4)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('mode')
        row = QtWidgets.QHBoxLayout(box)
        self.modeRadios = {}
        for mode, text in MODES.items():
            radio = QtWidgets.QRadioButton(text)
            radio.setToolTip('normal beam: gamma, omega, nu; bisecting: 2theta, omega (= theta), chi, phi in ZEBRA\'s setting.')
            radio.toggled.connect(lambda checked, m=mode: checked and self._modeChanged())
            self.modeRadios[mode] = radio
            row.addWidget(radio)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('limits')
        self.limitsGrid = QtWidgets.QGridLayout(box)
        self.limitSpins = {}
        self.hklBox = QtWidgets.QCheckBox('hkl from .. to')
        self.hklBox.setToolTip('Only the hkl inside these limits (of the reflection itself, satellites too); unticked, all '
                               'that sin(theta)/lambda allows.')
        self.hklSpins = [G.spin(0.0, -100.0, 100.0, 1.0, 2, 80) for _ in range(6)]
        self.sSpins = [G.spin(0.0, 0.0, 5.0, 0.01, 4, 75) for _ in range(2)]
        for spin in self.sSpins:
            spin.setToolTip('sin(theta)/lambda = 1 / 2d (1/AA): from .. to.')
        side.addWidget(box)

        box = QtWidgets.QGroupBox('lattice')
        grid = QtWidgets.QGridLayout(box)
        self.centringRadios = {}
        for i, name in enumerate(cclList.CENTRINGS):
            radio = QtWidgets.QRadioButton(name)
            radio.setToolTip('The centring: only the reflections it allows (R: obverse, hexagonal axes). No other '
                             'extinctions.')
            self.centringRadios[name] = radio
            grid.addWidget(radio, 0, i)
        self.nuclearBox = QtWidgets.QCheckBox('lattice points (.hkl)')
        self.nuclearBox.setToolTip('The reflections at the lattice points; untick for satellites only.')
        grid.addWidget(self.nuclearBox, 1, 0, 1, 4)
        grid.addWidget(QtWidgets.QLabel('k-vectors (.mhkl), one per line:'), 2, 0, 1, len(cclList.CENTRINGS))
        self.kEdit = QtWidgets.QPlainTextEdit()
        self.kEdit.setMaximumHeight(56)
        self.kEdit.setToolTip('Satellites G + k and G - k of each lattice point G the centring allows.')
        grid.addWidget(self.kEdit, 3, 0, 1, len(cclList.CENTRINGS))
        side.addWidget(box)

        box = QtWidgets.QGroupBox('sort')
        grid = QtWidgets.QGridLayout(box)
        self.sortTable = QtWidgets.QTableWidget(0, 2)
        self.sortTable.setHorizontalHeaderLabels(['angle', 'step'])
        self.sortTable.verticalHeader().setVisible(False)
        self.sortTable.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.sortTable.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.sortTable.setMaximumHeight(128)
        self.sortTable.setToolTip('The angles in the order of the sort, each with its step (degrees). The list goes through the\n'
                                  'first angle in steps, within each step through the second, up and down in turn (snake), and so\n'
                                  'on; the last angle in order. Move an angle with Up and Down; double-click a step to change it.')
        grid.addWidget(self.sortTable, 0, 0, 2, 1)
        grid.addWidget(_button('Up', 'Move the selected angle up.', lambda: self._move(-1)), 0, 1)
        grid.addWidget(_button('Down', 'Move the selected angle down.', lambda: self._move(1)), 1, 1)
        side.addWidget(box)

        grid = QtWidgets.QGridLayout()
        grid.addWidget(_button('Make the list', 'The reflections inside the limits, sorted.', self.makeList), 0, 0)
        grid.addWidget(_button('Sort', 'Sort the list shown again (after a change of the sort).', self.sortList), 0, 1)
        grid.addWidget(_button('Open...', 'Read a .hkl or .mhkl list: its hkl, with the angles of the crystal here; the\n'
                               'largest difference from the angles of the file is shown.', self.openDialog), 1, 0)
        grid.addWidget(_button('Save...', 'Write NAME.hkl (lattice points) and NAME.mhkl (satellites) as NICOS reads '
                               'them, in the order shown,\nand a note NAME%s with the settings.' % LIST_SUFFIX, self.saveDialog), 1, 1)
        side.addLayout(grid)
        note = QtWidgets.QLabel(NOTE)
        note.setWordWrap(True)
        note.setStyleSheet('color: #a05000;')
        side.addWidget(note)
        self.infoLabel = QtWidgets.QLabel('')
        self.infoLabel.setWordWrap(True)
        self.infoLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        side.addWidget(self.infoLabel)
        side.addStretch(1)
        split.addWidget(scroll)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setToolTip('The reflections, in the order they would be measured.')
        right.addWidget(self.table)
        self.canvas = G.Canvas(self, 6.0, 3.6)
        right.addWidget(self.canvas)
        split.addWidget(right)
        split.setSizes([470, 830])

    def _limitRows(self):
        """The rows of the limits for the angles of the mode, the hkl and sin(theta)/lambda."""
        grid = self.limitsGrid
        for spins in self.limitSpins.values():
            for spin in spins:
                spin.setParent(None)
        while grid.count():
            item = grid.takeAt(0)
            if item.widget() is not None and item.widget() not in self.hklSpins + self.sSpins + [self.hklBox]:
                item.widget().setParent(None)
        self.limitSpins = {}
        mode = self.mode()
        for row, name in enumerate(cclList.ANGLES[mode]):
            lo, hi = self.opts['limits'][mode][name]
            spins = (G.spin(lo, -720.0, 720.0, 1.0, 2, 80), G.spin(hi, -720.0, 720.0, 1.0, 2, 80))
            for spin in spins:
                spin.setToolTip('The %s of a reflection must be inside these (degrees)%s.' % (
                    name, '; it is moved by 360 degrees when that helps' if name in cclList.TURNING else ''))
            self.limitSpins[name] = spins
            grid.addWidget(QtWidgets.QLabel(name), row, 0)
            grid.addWidget(spins[0], row, 1)
            grid.addWidget(QtWidgets.QLabel('to'), row, 2)
            grid.addWidget(spins[1], row, 3)
        row = len(cclList.ANGLES[mode])
        grid.addWidget(self.hklBox, row, 0, 1, 4)
        for i, axis in enumerate('hkl'):
            grid.addWidget(QtWidgets.QLabel(axis), row + 1 + i, 0)
            grid.addWidget(self.hklSpins[2 * i], row + 1 + i, 1)
            grid.addWidget(QtWidgets.QLabel('to'), row + 1 + i, 2)
            grid.addWidget(self.hklSpins[2 * i + 1], row + 1 + i, 3)
        grid.addWidget(QtWidgets.QLabel('sin(theta)/lambda'), row + 4, 0)
        grid.addWidget(self.sSpins[0], row + 4, 1)
        grid.addWidget(QtWidgets.QLabel('to'), row + 4, 2)
        grid.addWidget(self.sSpins[1], row + 4, 3)

    def _sortRows(self):
        levels = self.opts['sort'][self.mode()]
        self.sortTable.setRowCount(len(levels))
        for row, (name, step) in enumerate(levels):
            item = QtWidgets.QTableWidgetItem(name)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            self.sortTable.setItem(row, 0, item)
            self.sortTable.setItem(row, 1, QtWidgets.QTableWidgetItem('%g' % step))

    def _move(self, by):
        rows = self.sortTable.selectionModel().selectedRows()
        if not rows:
            return
        self._toOpts()
        levels = self.opts['sort'][self.mode()]
        i = rows[0].row()
        j = min(max(i + by, 0), len(levels) - 1)
        if j != i:
            levels.insert(j, levels.pop(i))
            self._sortRows()
            self.sortTable.selectRow(j)

    # ----------------------------------------------------------------- settings

    def mode(self):
        return next((m for m, r in self.modeRadios.items() if r.isChecked()), self.opts['mode'])

    def _fromOpts(self):
        o = self.opts
        for radio in self.modeRadios.values():
            radio.blockSignals(True)
        self.modeRadios[o['mode']].setChecked(True)
        for radio in self.modeRadios.values():
            radio.blockSignals(False)
        self.wavelengthSpin.setValue(o['wavelength'])
        for spin, value in zip(self.cellSpins, o['cell']):
            spin.setValue(value)
        for row, edit in enumerate(self.ubEdits):
            edit.setText(' '.join('%.7g' % v for v in o['ub'][3 * row:3 * row + 3]))
        self.hklBox.setChecked(o['useHkl'])
        for spin, value in zip(self.hklSpins, o['hkl']):
            spin.setValue(value)
        for spin, value in zip(self.sSpins, o['sRange']):
            spin.setValue(value)
        self.centringRadios.get(o['centring'], self.centringRadios['P']).setChecked(True)
        self.nuclearBox.setChecked(o['nuclear'])
        self.kEdit.setPlainText(o['kVectors'])
        self._limitRows()
        self._sortRows()

    def _toOpts(self):
        o = self.opts
        o['mode'] = self.mode()
        o['wavelength'] = self.wavelengthSpin.value()
        o['cell'] = [s.value() for s in self.cellSpins]
        ub = []
        for edit in self.ubEdits:
            words = edit.text().replace(',', ' ').split()
            try:
                ub += [float(w) for w in words] if len(words) == 3 else [np.nan] * 3
            except ValueError:
                ub += [np.nan] * 3
        o['ub'] = ub
        for name, (lo, hi) in self.limitSpins.items():
            o['limits'][o['mode']][name] = (lo.value(), hi.value())
        o['useHkl'] = self.hklBox.isChecked()
        o['hkl'] = [s.value() for s in self.hklSpins]
        o['sRange'] = [s.value() for s in self.sSpins]
        o['centring'] = next(n for n, r in self.centringRadios.items() if r.isChecked())
        o['nuclear'] = self.nuclearBox.isChecked()
        o['kVectors'] = self.kEdit.toPlainText()
        levels = self._levelsTyped()
        if levels:
            o['sort'][o['mode']] = levels

    def _levelsTyped(self):
        """The levels of the sort table; a step that is not a number of at least cclList.MIN_STEP is 5, shown so in the
        table, and kept in self.badSteps to be said."""
        levels, self.badSteps = [], []
        for row in range(self.sortTable.rowCount()):
            name, text = self.sortTable.item(row, 0).text(), self.sortTable.item(row, 1).text()
            step = pointModel.asNumber(text, None)
            if step is None or step < cclList.MIN_STEP:
                self.badSteps.append((name, text))
                step = 5.0
                self.sortTable.item(row, 1).setText('5')
            levels.append([name, step])
        return levels

    def _stepsSaid(self):
        """The sentence on the steps typed that were not taken, or ''."""
        return ''.join(' The sort step of %s, %r, is not a number above %g: 5 is used.' % (n, t, cclList.MIN_STEP)
                       for n, t in self.badSteps)

    def _modeChanged(self):
        old = self.opts['mode']
        for name, (lo, hi) in self.limitSpins.items():
            self.opts['limits'][old][name] = (lo.value(), hi.value())
        levels = self._levelsTyped()
        if levels:
            self.opts['sort'][old] = levels
        said = self._stepsSaid()
        self.opts['mode'] = self.mode()
        self._limitRows()
        self._sortRows()
        if said:
            self.infoLabel.setText(said.strip())

    def settings(self):
        self._toOpts()
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.opts.items()}

    def applySettings(self, blob):
        """The settings saved by settings(); each key missing or of the wrong kind takes its default, alone."""
        blob = blob if isinstance(blob, dict) else {}
        opts = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
        opts['limits'] = {m: dict(v) for m, v in DEFAULTS['limits'].items()}
        opts['sort'] = {m: [list(level) for level in v] for m, v in DEFAULTS['sort'].items()}

        def numbers(value, size):
            """size finite numbers, or None."""
            if not isinstance(value, (list, tuple)) or len(value) != size:
                return None
            found = [pointModel.asNumber(v, None) for v in value]
            return None if None in found else found

        if isinstance(blob.get('mode'), str) and blob['mode'] in MODES:
            opts['mode'] = blob['mode']
        opts['wavelength'] = pointModel.asNumber(blob.get('wavelength'), DEFAULTS['wavelength'], positive=True)
        for key, size in (('cell', 6), ('ub', 9), ('hkl', 6), ('sRange', 2)):
            opts[key] = numbers(blob.get(key), size) or opts[key]
        for key in ('useHkl', 'nuclear'):
            opts[key] = pointModel.asBool(blob.get(key), DEFAULTS[key])
        if isinstance(blob.get('centring'), str) and blob['centring'] in cclList.CENTRINGS:
            opts['centring'] = blob['centring']
        if isinstance(blob.get('kVectors'), str):
            opts['kVectors'] = blob['kVectors']
        limits = blob.get('limits') if isinstance(blob.get('limits'), dict) else {}
        sort = blob.get('sort') if isinstance(blob.get('sort'), dict) else {}
        for mode in MODES:
            saved = limits.get(mode) if isinstance(limits.get(mode), dict) else {}
            for name, pair in saved.items():
                pair = numbers(pair, 2)
                if name in cclList.ANGLES[mode] and pair and pair[0] < pair[1]:
                    opts['limits'][mode][name] = tuple(pair)
            levels = sort.get(mode)
            if isinstance(levels, list) and all(isinstance(level, (list, tuple)) and len(level) == 2 for level in levels):
                names = [level[0] for level in levels]
                steps = [pointModel.asNumber(level[1], None, positive=True) for level in levels]
                if sorted(map(str, names)) == sorted(cclList.ANGLES[mode]) and None not in steps:
                    opts['sort'][mode] = [[n, s] for n, s in zip(names, steps)]
        self.opts = opts
        self._fromOpts()

    # ----------------------------------------------------------------- crystal

    def setCrystal(self, ub=None, wavelength=None, cell=None):
        if wavelength is not None:
            self.wavelengthSpin.setValue(float(wavelength))
        if cell is not None:
            for spin, value in zip(self.cellSpins, cell):
                spin.setValue(float(value))
        if ub is not None:
            ub = np.asarray(ub, dtype=float).reshape(3, 3)
            for row, edit in enumerate(self.ubEdits):
                edit.setText(' '.join('%.7g' % v for v in ub[row]))

    def crystal(self):
        """(UB, wavelength); ValueError when the UB is not nine numbers or is singular."""
        self._toOpts()
        ub = np.array(self.opts['ub'], dtype=float).reshape(3, 3)
        if not np.all(np.isfinite(ub)):
            raise ValueError('the UB is three rows of three numbers')
        norms = np.linalg.norm(ub, axis=1)
        if np.any(norms == 0) or abs(np.linalg.det(ub)) < 1e-9 * np.prod(norms):
            raise ValueError('the UB is singular')
        return ub, self.opts['wavelength']

    def fromSample(self):
        main = self.tab.main
        self.setCrystal(cell=main.sampleTab.unitCell())
        ds = getattr(main, 'ds', None)
        if ds is not None and len(ds) and getattr(main.sampleTab, 'ubApplied', False):
            self.setCrystal(ub=np.asarray(ds[0].sample.UB, dtype=float) / (2.0 * np.pi),
                            wavelength=float(np.nanmean(np.ravel(ds[0].wavelength))))
            self.infoLabel.setText('The cell, UB and wavelength of the Sample tab and its files.')
        else:
            self.infoLabel.setText('The cell of the Sample tab; it has no UB applied to loaded files, so the UB is kept.')

    def fromFileDialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Cell, UB and wavelength from a file', self.tab.folder(),
                                                        'cfl, ccl, dat (*.cfl *.ccl *.dat);;all files (*)')
        if path:
            self.fromFile(path)

    def fromFile(self, path):
        """The crystal of a .cfl file (with its limits, centring and k-vectors), or of a .ccl or .dat file."""
        name = os.path.basename(path)
        try:
            if path.lower().endswith('.cfl'):
                found = cclList.readCfl(path)
                self.setCrystal(found.get('ub'), found.get('wavelength'), found.get('cell'))
                self._toOpts()
                if 'hklLimits' in found:
                    self.opts['useHkl'] = True
                    self.opts['hkl'] = [v for pair in found['hklLimits'] for v in pair]
                if 'sRange' in found:
                    self.opts['sRange'] = list(found['sRange'])
                if 'centring' in found:
                    self.opts['centring'] = found['centring']
                if 'kVectors' in found:
                    self.opts['kVectors'] = '\n'.join(' '.join('%g' % v for v in k) for k in found['kVectors'])
                self._fromOpts()
                said = ', '.join(k for k in ('cell', 'ub', 'wavelength', 'hklLimits', 'sRange', 'centring', 'kVectors')
                                 if k in found)
            else:
                f = cclRead.readPointFile(path)
                if f.ubProblem():
                    raise ValueError(f.ubProblem())
                self.setCrystal(f.UB, f.wavelength, f.cell)
                if f.mode in MODES:
                    self.modeRadios[f.mode].setChecked(True)
                said = 'cell, UB, wavelength and mode'
        except (ValueError, IOError, OSError, cclRead.CclError) as error:
            self.infoLabel.setText('%s: not read: %s' % (name, error))
            return
        self.infoLabel.setText('From %s: %s.' % (name, said))

    # ----------------------------------------------------------------- the list

    def levels(self):
        self._toOpts()
        return [(n, s) for n, s in self.opts['sort'][self.mode()]]

    def makeList(self):
        try:
            ub, wavelength = self.crystal()
            ks = kVectors(self.opts['kVectors'])
        except ValueError as error:
            self.infoLabel.setText('No list: %s.' % error)
            return
        stepsSaid = self._stepsSaid()
        o = self.opts
        hklLimits = [(o['hkl'][0], o['hkl'][1]), (o['hkl'][2], o['hkl'][3]), (o['hkl'][4], o['hkl'][5])] if o['useHkl'] else None
        wrong = ['%s from %g to %g' % (n, lo, hi) for n, (lo, hi) in zip('hkl', hklLimits or []) if lo > hi]
        if not o['sRange'][0] < o['sRange'][1]:
            wrong.append('sin(theta)/lambda from %g to %g' % tuple(o['sRange']))
        wrong += ['%s from %g to %g' % (n, lo, hi) for n, (lo, hi) in o['limits'][o['mode']].items() if lo > hi]
        if wrong:
            self.infoLabel.setText('No list: %s %s the wrong way round, or empty: the first is the least.' % (
                '; '.join(wrong), 'is' if len(wrong) == 1 else 'are'))
            return
        try:
            with G.Busy(self.tab.main, 'making the list...'):
                made = cclList.make(ub, wavelength, o['mode'], o['limits'][o['mode']], hklLimits, tuple(o['sRange']),
                                    o['centring'], ks, o['nuclear'])
            levels = self.levels()
            sortedList = made.sorted(levels)
        except ValueError as error:
            self.infoLabel.setText('No list: %s.' % error)
            return
        self.kVectorsUsed = ks
        self.source, self.sourcePath = 'made', None
        self.reflections = sortedList
        satellites = int(np.sum(self.reflections.k >= 0))
        self.infoLabel.setText('%d reflections inside the limits: %d lattice points, %d satellites.%s' % (
            len(self.reflections), len(self.reflections) - satellites, satellites, stepsSaid))
        self.tab.statusMessage.emit('Point detector: a list of %d reflections' % len(self.reflections))
        self._show()

    def sortList(self):
        if self.reflections is None or not len(self.reflections):
            self.infoLabel.setText('Make or open a list first.')
            return
        if self.reflections.mode != self.mode():
            self.infoLabel.setText('The list is of the other mode: make it again.')
            return
        self.reflections = self.reflections.sorted(self.levels())
        if self.badSteps:
            self.infoLabel.setText(self._stepsSaid().strip())
        self._show()

    def openDialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open a reflection list', self.tab.folder(),
                                                        'reflection lists (*.hkl *.mhkl);;all files (*)')
        if path:
            self.openList(path)

    def openList(self, path):
        """Read a list: its hkl with the angles of the crystal here (in the order of the file); the largest difference
        from the file's angles is said."""
        name = os.path.basename(path)
        try:
            ub, wavelength = self.crystal()
            hkl, f2, given = cclList.read(path)
        except (ValueError, IOError, OSError, UnicodeDecodeError) as error:
            self.infoLabel.setText('%s: not read: %s' % (name, error))
            return
        mode = self.mode()
        values = cclList.angles(ub, wavelength, hkl, mode)
        _, values = cclList.inLimits(values, {n: (-1e9, 1e9) for n in values})
        whole = np.all(np.abs(hkl - np.round(hkl)) < 1e-9, axis=1)
        self.reflections = cclList.ReflectionList(hkl, np.where(whole, -1, 0), cclList.sinThetaOverLambda(ub, hkl),
                                                  values, mode, given, f2)
        self.kVectorsUsed = []
        self.source, self.sourcePath = name, path
        said = '%s: %d reflections.' % (name, len(hkl))
        names = cclList.ANGLES[mode]
        if given is not None and given.shape[1] == len(names):
            mine = np.column_stack([values[n] for n in names])
            d = mine - given
            d[:, [i for i, n in enumerate(names) if n in cclList.TURNING]] = \
                (d[:, [i for i, n in enumerate(names) if n in cclList.TURNING]] + 180.0) % 360.0 - 180.0
            said += ' Largest difference of the angles here from the file: %.4f degrees%s.' % (
                np.nanmax(np.abs(d)), '' if np.all(np.isfinite(mine)) else
                '; %d cannot be reached' % int(np.sum(~np.all(np.isfinite(mine), axis=1))))
        elif given is not None:
            said += ' The file has %d angles, not those of %s.' % (given.shape[1], MODES[mode])
        self.infoLabel.setText(said)
        self._show()

    def saveDialog(self):
        if self.reflections is None or not len(self.reflections):
            G.errorBox(self, G.APP_NAME, 'Make or open a list first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save the reflection list', os.path.join(self.tab.folder(),
                                                        'reflections.hkl'), 'reflection lists (*.hkl *.mhkl);;all files (*)')
        if path:
            self.saveTo(path)

    def saveTo(self, path):
        """NAME.hkl (lattice points) and NAME.mhkl (satellites), those there are, and NAME_list.txt; the paths."""
        stem = os.path.splitext(path)[0]
        r = self.reflections
        if self.sourcePath and any(os.path.normcase(os.path.abspath(stem + suffix)) ==
                                   os.path.normcase(os.path.abspath(self.sourcePath)) for suffix in ('.hkl', '.mhkl')):
            G.errorBox(self, G.APP_NAME, 'Not saved: %s is the list this one was opened from. Save under another name: the '
                       'angles here are those of the crystal here, not those of the file.' % os.path.basename(
                           self.sourcePath))
            return []
        lattice = np.where(np.all(np.abs(r.hkl - np.round(r.hkl)) < 1e-9, axis=1))[0]
        others = np.setdiff1d(np.arange(len(r)), lattice)
        written = []
        try:
            for rows, suffix in ((lattice, '.hkl'), (others, '.mhkl')):
                if len(rows):
                    written.append(cclList.write(stem + suffix, r.take(rows)))
            written.append(self._note(stem + LIST_SUFFIX, written))
        except (IOError, OSError) as error:
            G.errorBox(self, G.APP_NAME, 'Could not write the list %s:\n\n%s' % (path, error))
            return []
        self.infoLabel.setText('Written: ' + ', '.join(os.path.basename(p) for p in written))
        return written

    def _note(self, path, files):
        import DMCpyZEBRA
        self._toOpts()
        o, r = self.opts, self.reflections
        lines = ['Reflection list written by DMCpyZEBRA %s' % getattr(DMCpyZEBRA, '__version__', ''),
                 'files: ' + ', '.join(os.path.basename(p) for p in files),
                 'from: ' + ('made here' if self.source == 'made' else 'the list %s, angles of the crystal here' % self.source),
                 'mode: %s; wavelength %.4f AA; cell %s' % (MODES[r.mode], o['wavelength'], ' '.join('%g' % v for v in o['cell'])),
                 'UB (1/AA, without 2 pi): ' + ' '.join('%.7g' % v for v in o['ub']),
                 'limits: ' + '; '.join('%s %g to %g' % (n, lo, hi) for n, (lo, hi) in o['limits'][r.mode].items()),
                 'hkl: ' + ('%g to %g, %g to %g, %g to %g' % tuple(o['hkl']) if o['useHkl'] else 'as sin(theta)/lambda allows'),
                 'sin(theta)/lambda: %g to %g; centring %s; lattice points %s; k-vectors: %s' % (
                     o['sRange'][0], o['sRange'][1], o['centring'], 'yes' if o['nuclear'] else 'no',
                     '; '.join(l.strip() for l in o['kVectors'].splitlines() if l.strip()) or 'none'),
                 'sorted: ' + ', '.join('%s step %g' % (n, s) for n, s in self.opts['sort'][r.mode]) + ' (snake order)',
                 NOTE]
        with open(path, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        return path

    # ----------------------------------------------------------------- show

    def _show(self):
        r = self.reflections
        names = cclList.ANGLES[r.mode]
        columns = ['h', 'k', 'l', 'satellite of', 'sin(theta)/lambda'] + list(names)
        self.table.clear()
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setRowCount(len(r))
        ks = getattr(self, 'kVectorsUsed', [])
        for i in range(len(r)):
            whole = np.all(np.abs(r.hkl[i] - np.round(r.hkl[i])) < 1e-9)
            cells = [('%d' if whole else '%.4f') % (v + 0.0) for v in r.hkl[i]]
            cells.append('' if r.k[i] < 0 else ('k = ' + ' '.join('%g' % v for v in ks[r.k[i]]) if r.k[i] < len(ks) else 'k'))
            cells.append('%.4f' % r.s[i])
            cells += ['%.3f' % (r.angles[n][i] + 0.0) for n in names]
            for j, text in enumerate(cells):
                self.table.setItem(i, j, QtWidgets.QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        figure = self.canvas.figure
        figure.clear()
        ax = figure.add_subplot(111)
        levels = self.levels()
        x, y = (levels[0][0], levels[1][0]) if len(levels) > 1 else (names[0], names[1])
        if len(r):
            ax.plot(r.angles[x], r.angles[y], color='0.75', lw=0.6, zorder=1)
            lattice = r.k < 0
            ax.scatter(r.angles[x][lattice], r.angles[y][lattice], s=12, c='C0', label='lattice points', zorder=2)
            for k in sorted(set(r.k[~lattice])):
                chosen = r.k == k
                label = 'k = ' + ' '.join('%g' % v for v in ks[k]) if k < len(ks) else 'satellites'
                ax.scatter(r.angles[x][chosen], r.angles[y][chosen], s=14, marker='D', c='C%d' % ((k + 1) % 10),
                           label=label, zorder=2)
            ax.plot(r.angles[x][:1], r.angles[y][:1], ls='', marker='>', ms=9, color='k', label='first', zorder=3)
            ax.legend(loc='best', fontsize=7)
        ax.set_xlabel('%s (deg)' % x)
        ax.set_ylabel('%s (deg)' % y)
        self.canvas.canvas.draw_idle()
