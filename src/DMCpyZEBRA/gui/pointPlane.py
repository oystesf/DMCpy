# SPDX-License-Identifier: GPL-3.0-or-later
"""The hkl plane page of the Point detector tab: the scans of ticked .ccl and .dat files of the Files tab's folder, in a
layer of the reciprocal lattice (u h + v k + w l = offset, within a tolerance), each from its start to its end with a
marker at its point of most counts: size by area, colour by k-vector, symbol by file; an arrow along the scan over
the marker, or ellipses of resolution under it, in a colour of their own (ARROW); the lattice grid and the
reflections of ticked .hkl/.mhkl lists. The arrows can be drawn longer (about the point of most counts) and the
markers larger without drawing the page again. Normal-beam and bisecting files alike. The cursor shows the hkl under
it; a click on a marker names the scan. The maths is DMCpyZEBRA.cclPlane's. No drop-down menus."""
import os

import numpy as np

from DMCpyZEBRA import cclPlane, cclRead
from DMCpyZEBRA.gui import dmc_gui as G
from DMCpyZEBRA.gui import pointModel

QtCore, QtWidgets = G.QtCore, G.QtWidgets

PATH_ROLE = QtCore.Qt.UserRole + 1
#: the symbols of the files, in turn
MARKERS = ('o', 'v', 's', '^', 'D', 'P', 'X', '*', 'h', '<', '>')
#: the settings of a new page, and of its Settings pop-up (the last four)
DEFAULTS = {'normal': '0 0 1', 'offset': 0.0, 'tolerance': 0.1, 'x': '1 0 0', 'y': '', 'kVectors': '0 0 0',
            'ellipses': False, 'size': True, 'colour': True, 'symbol': True, 'grid': True, 'legend': True,
            'arrowScale': 1.0, 'markerScale': 1.0,
            'kTolerance': 0.01, 'across': 0.3, 'along': 1.0, 'magnification': 10.0}
#: the settings that must be above 0
POSITIVE = ('tolerance', 'kTolerance', 'across', 'along', 'magnification', 'arrowScale', 'markerScale')
#: the colour of the arrows (and ellipses) of the scans: near black, apart from every colour of a marker (the k-vectors
#: C0-C9 and OTHER) for normal and colour-blind eyes alike (OKLab, see the tests)
ARROW = '#1a1a1a'
#: at most this many ellipses of resolution per scan, evenly from its start to its end
ELLIPSES = 10
#: the files are named in the legend when there are at most this many
LEGEND_FILES = 8
OTHER = '0.6'


def _button(text, tip, slot):
    button = QtWidgets.QPushButton(text)
    button.setToolTip(tip)
    button.clicked.connect(slot)
    return button


def kVectors(text):
    """The k-vectors typed, one per line of three numbers; ValueError naming a line that is not."""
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


def kText(k):
    return ' '.join('%g' % v for v in k)


class SettingsDialog(QtWidgets.QDialog):
    """The seldom changed settings of the hkl plane: values() after OK."""

    def __init__(self, parent, values):
        super(SettingsDialog, self).__init__(parent)
        self.setWindowTitle('Settings of the hkl plane')
        form = QtWidgets.QFormLayout(self)
        self.spins = {}
        for name, label, lo, hi, step, decimals, tip in (
                ('kTolerance', 'k-vector tolerance', 0.0, 0.5, 0.005, 3,
                 'A scan has the colour of a k-vector when its hkl minus (or plus) k are whole numbers to within this.'),
                ('across', 'resolution across Q (degrees)', 0.0, 10.0, 0.05, 2,
                 'Full width of an ellipse of resolution along the direction a rotation of omega moves the point.'),
                ('along', 'resolution along Q (% of |Q|)', 0.0, 20.0, 0.1, 2, 'Full width of an ellipse along Q.'),
                ('magnification', 'ellipses magnified', 1.0, 1000.0, 1.0, 1,
                 'The ellipses are drawn this many times their size, to be seen beside the lattice.')):
            self.spins[name] = G.spin(values[name], lo, hi, step, decimals, 100)
            self.spins[name].setToolTip(tip)
            form.addRow(label, self.spins[name])
        note = QtWidgets.QLabel('The widths of the ellipses are guesses until set for the instrument: 0.3 degrees is about\n'
                                'the width of measured ZEBRA peaks in omega.')
        form.addRow(note)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)

    def values(self):
        return {name: spin.value() for name, spin in self.spins.items()}


class PlanePage(QtWidgets.QWidget):
    """Scans in a plane of the reciprocal lattice; `tab` is the PointTab, whose folder it lists."""

    def __init__(self, tab):
        super(PlanePage, self).__init__()
        self.tab = tab
        self.opts = dict(DEFAULTS)
        self.read = {}         # path: (modification time, PointFile or the reason it could not be read)
        self.drawn = []        # (PointFile, PointScan, hkl of its points, index of most counts) in the plane
        self.listed = []       # (list name, hkl in the plane)
        self.plane = None
        self._markers = []     # the marker of each scan drawn, for a click
        self._arrows = []      # (line, head) of each scan drawn with an arrow
        self._unscaled = []    # (points in the plane, index of most counts, marker size) of each scan drawn
        self._redraw = QtCore.QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(250)
        self._redraw.timeout.connect(self.draw)
        self._build()
        self._fromOpts()

    # ----------------------------------------------------------------- build

    def _build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        QtWidgets.QHBoxLayout(self).addWidget(split)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('files')
        QtWidgets.QVBoxLayout(box).addWidget(self._fileAndListSplit())
        side.addWidget(box, 1)

        box = QtWidgets.QGroupBox('plane')
        form = QtWidgets.QGridLayout(box)
        self.normalEdit = QtWidgets.QLineEdit()
        self.normalEdit.setToolTip('A direction [u v w] of the crystal: the plane holds the hkl with u h + v k + w l = offset.\n'
                                   '0 0 1 gives the layers h k l with l = offset. (pyzebra takes the normal as a vector of\n'
                                   'the reciprocal lattice; for 0 0 1 of a hexagonal, tetragonal, orthorhombic or cubic\n'
                                   'crystal the two are the same.)')
        self.offsetSpin = G.spin(0.0, -100.0, 100.0, 0.5, 3, 80)
        self.offsetSpin.setToolTip('u h + v k + w l of the plane: 0.5 with 0 0 1 is the layer l = 1/2.')
        self.toleranceSpin = G.spin(0.1, 0.0, 10.0, 0.05, 3, 80)
        self.toleranceSpin.setToolTip('A scan is drawn when u h + v k + w l of its point of most counts is within this of the\n'
                                      'offset; a reflection of a list likewise.')
        self.xEdit, self.yEdit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.xEdit.setToolTip('h k l along the horizontal axis; it must be in the plane (u h + v k + w l = 0).')
        self.yEdit.setPlaceholderText('chosen')
        self.yEdit.setToolTip('h k l of the second axis, in the plane, drawn at its true angle to X. Empty: the shortest\n'
                              'lattice vector of the plane nearest to 90 degrees from X. Each axis is in units of its\n'
                              'vector, as pyzebra draws it.')
        for row, (label, widget) in enumerate((('normal [u v w]', self.normalEdit), ('offset', self.offsetSpin),
                                               ('tolerance', self.toleranceSpin), ('X (h k l)', self.xEdit),
                                               ('Y (h k l)', self.yEdit))):
            form.addWidget(QtWidgets.QLabel(label), row, 0)
            form.addWidget(widget, row, 1)
        for edit in (self.normalEdit, self.xEdit, self.yEdit):
            edit.textEdited.connect(lambda text: self._redraw.start())
        for spin in (self.offsetSpin, self.toleranceSpin):
            spin.valueChanged.connect(lambda value: self._redraw.start())
        side.addWidget(box)

        box = QtWidgets.QGroupBox('k-vectors')
        column = QtWidgets.QVBoxLayout(box)
        self.kEdit = QtWidgets.QPlainTextEdit()
        self.kEdit.setToolTip('One k-vector per line, three numbers. A scan or a reflection has the colour of the first\n'
                              'k-vector of which it is a satellite (hkl - k or hkl + k whole numbers); others are grey.')
        self.kEdit.setMaximumHeight(64)
        self.kEdit.textChanged.connect(lambda: self._redraw.start())
        column.addWidget(self.kEdit)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('draw')
        grid = QtWidgets.QGridLayout(box)
        self.lineRadio = QtWidgets.QRadioButton('arrow along the scan')
        self.lineRadio.setToolTip('Each scan from its first point to its last, through every point, over its marker.')
        self.ellipseRadio = QtWidgets.QRadioButton('ellipses of resolution')
        self.ellipseRadio.setToolTip('Ellipses of resolution at up to %d points of each scan, from its first point to its last\n'
                                     '(their widths are in Settings).' % ELLIPSES)
        grid.addWidget(self.lineRadio, 0, 0, 1, 2)
        grid.addWidget(self.ellipseRadio, 1, 0, 1, 2)
        self.boxes = {}
        for i, (name, text, tip) in enumerate((
                ('size', 'size by area', 'The marker of a scan grows with its area: the counts per monitor above a straight\n'
                                         'background through its first and last three points (no fit).'),
                ('colour', 'colour by k-vector', 'The colour of the k-vector of a scan (see k-vectors).'),
                ('symbol', 'symbol by file', 'One symbol per file.'),
                ('grid', 'lattice grid', 'The lines of whole multiples of X and Y through the lattice points of the layer.'),
                ('legend', 'legend', 'Files (up to %d), k-vectors and lists.' % LEGEND_FILES))):
            self.boxes[name] = QtWidgets.QCheckBox(text)
            self.boxes[name].setToolTip(tip)
            self.boxes[name].toggled.connect(lambda checked: self.draw())
            grid.addWidget(self.boxes[name], 2 + i // 2, i % 2)
        self.lineRadio.toggled.connect(lambda checked: self.draw())
        self.arrowSpin = G.spin(1.0, 0.1, 100.0, 0.5, 1, 80)
        self.arrowSpin.setToolTip('The arrows are drawn this many times their length, about the point of most counts\n'
                                  '(which stays where it is), to see short scans beside the lattice.')
        self.markerSpin = G.spin(1.0, 0.1, 10.0, 0.1, 1, 80)
        self.markerSpin.setToolTip('The markers are drawn this many times their width.')
        for row, (label, spin) in enumerate((('arrow length x', self.arrowSpin), ('marker size x', self.markerSpin)), 5):
            spin.valueChanged.connect(lambda value: self.rescale())
            grid.addWidget(QtWidgets.QLabel(label), row, 0)
            grid.addWidget(spin, row, 1)
        grid.addWidget(_button('Settings...', 'The k-vector tolerance and the size of the ellipses.', self.openSettings),
                       7, 0, 1, 2)
        side.addWidget(box)
        self.infoLabel = QtWidgets.QLabel('')
        self.infoLabel.setWordWrap(True)
        self.infoLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        side.addWidget(self.infoLabel)
        split.addWidget(panel)

        self.canvas = G.Canvas(self, 6.0, 5.5)
        self.canvas.canvas.mpl_connect('pick_event', self._picked)
        split.addWidget(self.canvas)
        split.setSizes([320, 900])

    def _fileAndListSplit(self):
        """The file list (with Tick all, Untick all) over the reflection lists, in a splitter whose handle drags the
        line between them."""
        files = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(files)
        grid.setContentsMargins(0, 0, 0, 0)
        self.fileList = QtWidgets.QListWidget()
        self.fileList.setToolTip('The .ccl and .dat files of the Files tab\'s folder: the scans of the ticked ones are drawn.')
        self.fileList.itemChanged.connect(lambda item: self._redraw.start())
        grid.addWidget(self.fileList, 0, 0, 1, 2)
        grid.addWidget(_button('Tick all', 'Draw the scans of every file.', lambda: self._tickFiles(True)), 1, 0)
        grid.addWidget(_button('Untick all', 'Draw none.', lambda: self._tickFiles(False)), 1, 1)
        lists = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(lists)
        column.setContentsMargins(0, 0, 0, 0)
        self.listList = QtWidgets.QListWidget()
        self.listList.setToolTip('The reflection lists (.hkl, .mhkl) of the folder: the reflections of the ticked ones\n'
                                 'that are in the plane are drawn as open symbols. Drag the line above to make it larger.')
        self.listList.itemChanged.connect(lambda item: self._redraw.start())
        column.addWidget(QtWidgets.QLabel('reflection lists'))
        column.addWidget(self.listList)
        self.listSplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.listSplit.addWidget(files)
        self.listSplit.addWidget(lists)
        self.listSplit.setChildrenCollapsible(False)
        self.listSplit.setStretchFactor(0, 4)
        self.listSplit.setStretchFactor(1, 3)
        self.listSplit.setSizes([240, 180])
        return self.listSplit

    # ----------------------------------------------------------------- settings

    def _fromOpts(self):
        o = self.opts
        widgets = [self.normalEdit, self.offsetSpin, self.toleranceSpin, self.xEdit, self.yEdit, self.kEdit,
                   self.lineRadio, self.ellipseRadio, self.arrowSpin, self.markerSpin] + list(self.boxes.values())
        for w in widgets:
            w.blockSignals(True)
        self.normalEdit.setText(o['normal'])
        self.offsetSpin.setValue(o['offset'])
        self.toleranceSpin.setValue(o['tolerance'])
        self.arrowSpin.setValue(o['arrowScale'])
        self.markerSpin.setValue(o['markerScale'])
        self.xEdit.setText(o['x'])
        self.yEdit.setText(o['y'])
        self.kEdit.setPlainText(o['kVectors'])
        (self.ellipseRadio if o['ellipses'] else self.lineRadio).setChecked(True)
        for name, box in self.boxes.items():
            box.setChecked(o[name])
        for w in widgets:
            w.blockSignals(False)

    def _toOpts(self):
        self.opts.update(normal=self.normalEdit.text(), offset=self.offsetSpin.value(), tolerance=self.toleranceSpin.value(),
                         x=self.xEdit.text(), y=self.yEdit.text(), kVectors=self.kEdit.toPlainText(),
                         ellipses=self.ellipseRadio.isChecked(), arrowScale=self.arrowSpin.value(),
                         markerScale=self.markerSpin.value(), **{n: b.isChecked() for n, b in self.boxes.items()})

    def settings(self):
        self._toOpts()
        return dict(self.opts)

    def applySettings(self, blob):
        """The settings saved by settings(); a key missing or of the wrong kind takes its default."""
        opts = dict(DEFAULTS)
        for key, value in (blob.items() if isinstance(blob, dict) else ()):
            if key not in opts:
                continue
            default = DEFAULTS[key]
            if isinstance(default, bool):
                opts[key] = pointModel.asBool(value, default)
            elif isinstance(default, float):
                opts[key] = pointModel.asNumber(value, default, positive=key in POSITIVE)
            elif isinstance(value, str):
                opts[key] = value
        self.opts = opts
        self._fromOpts()
        self.draw()

    def setOptions(self, **values):
        """Set settings by name (those of DEFAULTS) and draw."""
        self._toOpts()
        self.opts.update(values)
        self._fromOpts()
        self.draw()

    def openSettings(self):
        self._toOpts()
        dialog = SettingsDialog(self, self.opts)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self.opts.update(dialog.values())
            self.draw()

    # ----------------------------------------------------------------- files

    def listFolder(self):
        folder = self.tab.folder()
        ticked = {self.fileList.item(i).text() for i in range(self.fileList.count())
                  if self.fileList.item(i).checkState() == QtCore.Qt.Checked}
        tickedLists = {self.listList.item(i).text() for i in range(self.listList.count())
                       if self.listList.item(i).checkState() == QtCore.Qt.Checked}
        for widget in (self.fileList, self.listList):
            widget.blockSignals(True)
            widget.clear()
        if os.path.isdir(folder):
            names = sorted(n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n)))
            for name in names:
                target = self.fileList if name.lower().endswith(('.ccl', '.dat')) else \
                    self.listList if name.lower().endswith(cclPlane.LIST_SUFFIXES) else None
                if target is None:
                    continue
                item = QtWidgets.QListWidgetItem(name)
                item.setData(PATH_ROLE, os.path.join(folder, name))
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.Checked if name in (ticked if target is self.fileList else tickedLists)
                                   else QtCore.Qt.Unchecked)
                target.addItem(item)
        for widget in (self.fileList, self.listList):
            widget.blockSignals(False)
        self.draw()

    def _tickFiles(self, value):
        self.fileList.blockSignals(True)
        for i in range(self.fileList.count()):
            self.fileList.item(i).setCheckState(QtCore.Qt.Checked if value else QtCore.Qt.Unchecked)
        self.fileList.blockSignals(False)
        self.draw()

    def tick(self, names, lists=()):
        """Tick these files and lists (by name) and nothing else, and draw."""
        for widget, chosen in ((self.fileList, names), (self.listList, lists)):
            widget.blockSignals(True)
            for i in range(widget.count()):
                widget.item(i).setCheckState(QtCore.Qt.Checked if widget.item(i).text() in chosen else QtCore.Qt.Unchecked)
            widget.blockSignals(False)
        self.draw()

    def _ticked(self, widget):
        return [widget.item(i).data(PATH_ROLE) for i in range(widget.count())
                if widget.item(i).checkState() == QtCore.Qt.Checked]

    def _file(self, path):
        """The PointFile of a path, read again when it changed; or the reason it cannot be read (text)."""
        try:
            stamp = os.path.getmtime(path)
        except OSError as error:
            return str(error)
        if path not in self.read or self.read[path][0] != stamp:
            try:
                self.read[path] = (stamp, cclRead.readPointFile(path))
            except (cclRead.CclError, IOError, OSError, UnicodeDecodeError) as error:
                self.read[path] = (stamp, str(error))
        return self.read[path][1]

    # ----------------------------------------------------------------- draw

    def draw(self):
        self._redraw.stop()
        self._toOpts()
        o = self.opts
        notes, files = [], []
        for path in self._ticked(self.fileList):
            f = self._file(path)
            if isinstance(f, str):
                notes.append('%s: not read: %s' % (os.path.basename(path), f))
            else:
                files.append(f)
        try:
            ks = kVectors(o['kVectors'])
        except ValueError as error:
            ks = []
            notes.append(str(error))
        ub = next((f.UB for f in files if not f.ubProblem()), None)
        self.plane, self.drawn, self.listed = None, [], []
        figure = self.canvas.figure
        figure.clear()
        self._markers, self._arrows, self._unscaled = [], [], []
        ax = figure.add_subplot(111)
        if ub is None:
            notes.insert(0, 'Tick files with a UB (and their cell) to draw them.' if not files else
                         'No ticked file has a UB that can be used: ' + '; '.join('%s: %s' % (f.name, f.ubProblem()) for f in files))
            self._finish(ax, notes)
            return
        try:
            self.plane = cclPlane.Plane(ub, o['normal'], o['offset'], o['tolerance'], o['x'], o['y'] or None)
        except (cclPlane.PlaneError, np.linalg.LinAlgError) as error:
            notes.insert(0, 'The plane cannot be drawn: %s.' % error)
            self._finish(ax, notes)
            return
        plane = self.plane
        total = 0
        for f in files:
            for scan in f.scans:
                total += 1
                why = cclPlane.problem(scan)
                if why:
                    notes.append('%s scan %d: left out, %s' % (f.name, scan.number, why))
                    continue
                hkl = cclPlane.scanHkl(scan)
                i = cclPlane.mostCounts(scan)
                if plane.inside(hkl[i]):
                    self.drawn.append((f, scan, hkl, i))
        for path in self._ticked(self.listList):
            try:
                hkl = cclPlane.readList(path)
            except (ValueError, IOError, OSError, UnicodeDecodeError) as error:
                notes.append('%s: not read: %s' % (os.path.basename(path), error))
                continue
            self.listed.append((os.path.basename(path), hkl[plane.inside(hkl)]))

        def colour(hkl):
            if not o['colour']:
                return 'C0'
            i = cclPlane.kIndex(hkl, ks, o['kTolerance'])
            return OTHER if i is None else 'C%d' % (i % 10)
        points = [plane.coordinates(hkl) for _, _, hkl, _ in self.drawn]
        extent = [p for p in points] + [plane.coordinates(h) for _, h in self.listed if len(h)]
        extent = np.vstack(extent) if extent else np.zeros((1, 2))
        lo, hi = extent.min(axis=0) - 0.6, extent.max(axis=0) + 0.6
        lo, hi = np.minimum(lo, -1.2), np.maximum(hi, 1.2)
        if o['grid']:
            for (x0, y0), (x1, y1) in plane.gridLines((lo[0], hi[0]), (lo[1], hi[1])):
                ax.plot([x0, x1], [y0, y1], color='0.85', lw=0.6, zorder=0)
        for (x0, y0), label in (((1.0, 0.0), 'X'), ((plane.cos, plane.sin), 'Y')):
            ax.annotate('', xy=(x0, y0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='0.3', lw=1.0), zorder=1)
            ax.text(x0, y0, ' %s = %s' % (label, cclPlane._text(plane.x if label == 'X' else plane.y)), color='0.3',
                    fontsize=8, va='bottom')
        for name, hkl in self.listed:
            if len(hkl):
                xy = plane.coordinates(hkl)
                ax.scatter(xy[:, 0], xy[:, 1], s=22, facecolors='none', linewidths=0.8, zorder=2,
                           edgecolors=[colour(h) for h in hkl] if o['colour'] else '0.45',
                           marker='o' if name.lower().endswith('.hkl') else 'D')
        areas = np.array([cclPlane.area(s) for _, s, _, _ in self.drawn])
        if len(areas):
            span = areas.max() - areas.min()
            sizes = 15.0 + 185.0 * (areas - areas.min()) / span if span > 0 else np.full(len(areas), 60.0)
        fileIndex = {f.name: i for i, f in enumerate(files)}
        for n, ((f, scan, hkl, i), xy) in enumerate(zip(self.drawn, points)):
            c = colour(scan.hkl if np.all(np.isfinite(scan.hkl)) else hkl[i])
            if o['ellipses']:
                for j in np.unique(np.linspace(0, len(hkl) - 1, min(ELLIPSES, len(hkl))).round().astype(int)):
                    outline = cclPlane.resolutionEllipse(scan, j, plane, o['across'], o['along'], o['magnification'])
                    ax.plot(outline[:, 0], outline[:, 1], color=ARROW, lw=0.7, zorder=3)
            else:
                line, = ax.plot(xy[:, 0], xy[:, 1], color=ARROW, lw=1.2, zorder=5)
                head = ax.annotate('', xy=xy[-1], xytext=xy[-2] if len(xy) > 1 else xy[-1], zorder=5,
                                   arrowprops=dict(arrowstyle='-|>', color=ARROW, lw=1.2, shrinkA=0, shrinkB=0,
                                                   mutation_scale=8))
                head.set_visible(len(xy) > 1)
                self._arrows.append((line, head))
            marker = MARKERS[fileIndex[f.name] % len(MARKERS)] if o['symbol'] else 'o'
            self._unscaled.append((xy, i, sizes[n] if o['size'] else 40.0))
            artist = ax.scatter([xy[i, 0]], [xy[i, 1]], s=[self._unscaled[-1][2]], c=[c], marker=marker,
                                edgecolors='k', linewidths=0.4, zorder=4, picker=4)
            self._markers.append(artist)
        self._scale()
        if o['legend']:
            others = any(colour(s.hkl if np.all(np.isfinite(s.hkl)) else h[i]) == OTHER for _, s, h, i in self.drawn) or                 any(colour(h) == OTHER for _, hkl in self.listed for h in hkl)
            self._legend(ax, files, ks, others)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('along X = %s (units of X)' % cclPlane._text(plane.x))
        ax.set_ylabel('perpendicular, in the plane (units of Y = %s at %.1f deg)' % (cclPlane._text(plane.y), plane.angle))
        ax.format_coord = self._where
        inPlane = sum(len(h) for _, h in self.listed)
        notes.insert(0, '%d of %d scans in the plane u h + v k + w l = %g +- %g ([u v w] = %s)%s.' % (
            len(self.drawn), total, plane.offset, plane.tolerance, cclPlane._text(plane.normal),
            '; %d reflections of %d lists' % (inPlane, len(self.listed)) if self.listed else ''))
        self._finish(ax, notes)

    def _scale(self):
        """The arrows and markers drawn, at the length and size set."""
        o = self.opts
        for n, (xy, i, size) in enumerate(self._unscaled):
            self._markers[n].set_sizes([size * o['markerScale'] ** 2])
            if self._arrows:
                line, head = self._arrows[n]
                scaled = xy[i] + o['arrowScale'] * (xy - xy[i])
                line.set_data(scaled[:, 0], scaled[:, 1])
                head.xy, head.xyann = tuple(scaled[-1]), tuple(scaled[-2 if len(scaled) > 1 else -1])

    def rescale(self):
        """Arrow length and marker size as set, on the page as it is drawn (nothing is worked out again)."""
        self._toOpts()
        self._scale()
        self.canvas.canvas.draw_idle()

    def _legend(self, ax, files, ks, others):
        from matplotlib.lines import Line2D
        o = self.opts
        handles = []
        if o['symbol'] and 1 < len(files) <= LEGEND_FILES:
            handles += [Line2D([], [], ls='', marker=MARKERS[i % len(MARKERS)], color='0.4', label=f.name)
                        for i, f in enumerate(files)]
        if o['colour']:
            handles += [Line2D([], [], ls='', marker='o', color='C%d' % (i % 10), label='k = %s' % kText(k))
                        for i, k in enumerate(ks)]
            if others:
                handles.append(Line2D([], [], ls='', marker='o', color=OTHER, label='other'))
        handles += [Line2D([], [], ls='', marker='o' if name.lower().endswith('.hkl') else 'D', mfc='none', color='0.45',
                           label=name) for name, h in self.listed]
        if handles:
            ax.legend(handles=handles, loc='upper right', fontsize=7, framealpha=0.85)

    def _finish(self, ax, notes):
        self.infoLabel.setText('\n'.join(notes[:12] + (['... and %d more notes' % (len(notes) - 12)] if len(notes) > 12 else [])))
        if not self.drawn and self.plane is None:
            ax.set_axis_off()
        self.canvas.canvas.draw_idle()

    def _where(self, x, y):
        """The cursor: where, and the hkl of the plane there."""
        if self.plane is None:
            return ''
        h = np.round(self.plane.hklAt(x, y), 3) + 0.0          # + 0.0: no -0.000
        return 'x %.3f  y %.3f   h k l  %.3f %.3f %.3f' % (x, y, h[0], h[1], h[2])

    def describe(self, n):
        """What a click on scan n of those drawn says."""
        f, scan, hkl, i = self.drawn[n]
        return '%s scan %d: h k l %s in the file, %.4f %.4f %.4f at its point of most counts (%s = %g); u h + v k + w l = ' \
               '%.4f' % (f.name, scan.number, scan.hklText() or '?', hkl[i][0], hkl[i][1], hkl[i][2], scan.motor,
                         scan.x[i], self.plane.layer(hkl[i]))

    def _picked(self, event):
        if event.artist in self._markers:
            self.infoLabel.setText(self.describe(self._markers.index(event.artist)))
