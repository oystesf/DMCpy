# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""DMC browser: find the files, fix the UB, plan the A3 coverage, cut the data.

    dmcgui [data_folder]
    python -m DMCpy.gui [data_folder]

The reduction is DMCpy's and the catalogue and planner live in `dmccore` next
to this file, so anything done here can be reproduced from a script and vice
versa.  Tabs, left to right, follow the order of the work:

    Files        scan a beamtime folder, filter by wavelength, temperature,
                 field and A3 step, and load a selection
    Sample       unit cell, sample height, and the UB from two reflections
    UB           find peaks, index them, refine the UB from all of them
    Integrate    integrated intensities from the UB, and their export
    Planner      which reflections the wavelength can reach, at what A3, and
                 what the loaded scans already cover
    Detector     the detector at one A3 step, or summed
    Interactive  DMCpy's InteractiveViewer of one file
    3D viewer    DMCpy's Viewer3D on the loaded data, with the peaks overlaid
    2D cut       a plane through the volume
    1D cut       a line through the volume
    Measurement  A3 regions, temperatures and fields into a script and a log

Needs PyQt5 (or PySide2), matplotlib, numpy and DMCpy.
"""

import os
import sys
import json
import datetime
import traceback
import warnings
from fractions import Fraction

import numpy as np


# --------------------------------------------------------------------------- #
#  Qt binding shim -- PyQt5 first, PySide2 as a fallback.  Before matplotlib,
#  whose Qt backend would otherwise be the one to report a missing binding.
# --------------------------------------------------------------------------- #
try:
    from PyQt5 import QtCore, QtGui, QtWidgets
    Signal = QtCore.pyqtSignal
    QT_BINDING = 'PyQt5'
except ImportError:                                        # pragma: no cover
    try:
        from PySide2 import QtCore, QtGui, QtWidgets
        Signal = QtCore.Signal
        QT_BINDING = 'PySide2'
    except ImportError:
        raise ImportError('Neither PyQt5 nor PySide2 is available.\n'
                          '    conda install -c conda-forge pyqt')

import matplotlib
# The tabs build their own Figures, never pyplot ones.  pyplot is imported
# only so that the figure DMCpy's InteractiveViewer makes for itself can be
# closed again when the tab drops it.
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from DMCpy.gui import dmccore
from DMCpy import DataSet, DataFile, UB, Integration


def useQtBackend():
    """Make pyplot build Qt canvases, unless it already does.

    The embedded viewers are figures DMCpy makes with pyplot, and their
    canvases are moved into a tab: that takes a Qt canvas, so this has to be
    done before the first of them is made. It is not done when the module is
    imported, which would switch the backend of the importing program.
    """
    if 'qt' not in matplotlib.get_backend().lower():
        matplotlib.use('Qt5Agg')


# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #

APP_NAME = 'DMC browser'
CONFIG_NAME = 'dmc_gui_config.json'
CONFIG_VERSION = 1

#: The Measurement tab writes instrument scripts from templates that have not
#: been checked against the instrument control software, and is not ready to
#: be used. It is built, so that its settings and its tests live on, but not
#: shown, and the planner's buttons that feed it are hidden with it.
SHOW_MEASUREMENT = False

STYLE = {
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'legend.frameon': False,
    'lines.linewidth': 1.2,
    'lines.markersize': 3.5,
    'figure.autolayout': False,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,
}

# Timeline colours.  Counting and positioning must be told apart at a glance,
# and the pair has to survive colour-blind viewers, so it is red against grey
# rather than red against green.
C_COUNT = '#c1272d'        # an A3 scan -- the only part that produces data
C_MOVE = '#9a9a9a'         # driving the cryostat, or waiting for it to settle
C_TRACE = '#1f5fa9'        # the temperature and field traces
C_BAND_A = '#f2f2f2'       # alternating bands, one per plan step
C_BAND_B = '#e4e4e4'

# (catalogue key, column header, format).  None means show it as text.
FILE_COLUMNS = [('numor', 'numor', '{0:.0f}'),
                ('sampleName', 'sample', None),
                ('wavelength', 'lambda', '{0:.4f}'),
                ('temperature', 'T (K)', '{0:.2f}'),
                ('magneticField', 'B (T)', '{0:.2f}'),
                ('twoThetaPosition', '2theta', '{0:.1f}'),
                ('nA3', 'nA3', '{0:.0f}'),
                ('a3Min', 'A3 from', '{0:.1f}'),
                ('a3Max', 'A3 to', '{0:.1f}'),
                ('a3Step', 'dA3', '{0:.3f}'),
                ('monitor', 'monitor', '{0:.0f}'),
                ('startTime', 'start', None),
                ('title', 'title', None)]


# --------------------------------------------------------------------------- #
#  Small helpers
# --------------------------------------------------------------------------- #

def applyStyle():
    matplotlib.rcParams.update(STYLE)


def makeFigure(width, height):
    """A Figure that lays itself out, on old and new matplotlib alike."""
    try:
        return Figure(figsize=(width, height), layout='constrained')
    except (TypeError, ValueError):                        # matplotlib < 3.5
        return Figure(figsize=(width, height), constrained_layout=True)


def label(text, bold=False):
    w = QtWidgets.QLabel(text)
    if bold:
        f = w.font()
        f.setBold(True)
        w.setFont(f)
    return w


def hline():
    line = QtWidgets.QFrame()
    line.setFrameShape(QtWidgets.QFrame.HLine)
    line.setFrameShadow(QtWidgets.QFrame.Sunken)
    return line


def spin(value, lo, hi, step=1, decimals=None, width=90):
    if decimals is None:
        w = QtWidgets.QSpinBox()
        w.setRange(int(lo), int(hi))
        w.setSingleStep(int(step))
        w.setValue(int(value))
    else:
        w = QtWidgets.QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(decimals)
        w.setSingleStep(step)
        w.setValue(value)
    w.setFixedWidth(width)
    return w


def pair(text, widget, tip=None):
    """Glue a label to its field.

    In a grid layout a right-aligned field drifts away from its label as the
    column stretches; putting the two in their own fixed holder keeps them
    together.
    """
    holder = QtWidgets.QWidget()
    box = QtWidgets.QHBoxLayout(holder)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(4)
    lab = QtWidgets.QLabel(text)
    box.addWidget(lab)
    box.addWidget(widget)
    # A field of fixed width does not take up the room of a wide window; the
    # label would, and its text would end up far from the field. The room
    # goes behind the two instead.
    if widget.maximumWidth() < 10000:
        lab.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Preferred)
        box.addStretch(1)
    if tip:
        lab.setToolTip(tip)
        widget.setToolTip(tip)
    return holder


def monospace(pointSize=8):
    f = QtGui.QFont('Consolas')
    f.setStyleHint(QtGui.QFont.Monospace)
    f.setPointSize(pointSize)
    return f


def parseVector(text, n=3):
    """'1,1,0' or '1 1 0' -> [1.0, 1.0, 0.0].

    Character-wise parsing of '110' is what the old GUI did; it cannot express
    1 -1 0 and silently mis-reads anything with two digits, so a separator is
    required here.
    """
    parts = [p for p in text.replace(',', ' ').split() if p]
    if len(parts) != n:
        raise ValueError('expected {0} numbers separated by spaces or commas, '
                         'got "{1}"'.format(n, text))
    try:
        # fractions as well: a satellite is 1/3 1/3 0, not 0.3333 0.3333 0
        return [float(Fraction(p)) for p in parts]
    except (ValueError, ZeroDivisionError):
        raise ValueError('expected {0} numbers (fractions like 1/3 are fine), got "{1}"'.format(n, text))


def signedSqrt(values):
    """sign(v) * sqrt(|v|) -- the square root, continued through zero."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.sqrt(np.abs(values))


def signedSquare(values):
    """The exact inverse of signedSqrt."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * values ** 2


def applyScale(axes, which, kind, values=None):
    """Set one axis to linear, log or sqrt.  Returns the scale actually used.

    A cut through a background-subtracted volume runs through zero, so neither
    a plain log nor a plain square root is defined on it.  Both are continued
    through zero instead of silently dropping half the points: the square root
    becomes sign(v)*sqrt(|v|), and the log falls back to symlog with a linear
    region around zero.  Nothing is done to the data -- only the axis is
    warped, so the ticks and the exported numbers stay in the units measured.
    """
    setter = axes.set_xscale if which == 'x' else axes.set_yscale
    if kind == 'sqrt':
        setter('function', functions=(signedSqrt, signedSquare))
        return 'sqrt'
    if kind == 'log':
        finite = np.asarray([], dtype=float)
        if values is not None and len(values):
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
        if finite.size and np.any(finite <= 0):
            span = float(np.max(np.abs(finite))) or 1.0
            positive = np.abs(finite[finite != 0])
            threshold = float(np.min(positive)) if positive.size else span * 0.01
            threshold = max(min(threshold, span * 0.1), span * 1e-6)
            setter('symlog', linthresh=threshold)
            return 'symlog'
        setter('log')
        return 'log'
    setter('linear')
    return 'linear'


def parseLimits(text):
    """'0, 2' -> (0.0, 2.0); anything unparseable -> None, meaning auto."""
    if not text or not text.strip():
        return None
    parts = [p for p in text.replace(',', ' ').split() if p]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def errorBox(parent, title, text):
    QtWidgets.QMessageBox.warning(parent, title, text)


def missingUB(tab, what):
    """H K L mean nothing before an orientation has been applied: without one
    the sample's UB is just its B matrix. Everything works in Q without it."""
    if tab.main.sampleTab.ubApplied:
        return False
    errorBox(tab, APP_NAME,
             '%s in reciprocal lattice units needs a UB, and none has been applied to these '
             'files.\n\nApply one on the Sample tab, or work in Q (1/AA).' % what)
    return True


def shortest(hkl):
    """The shortest integer vector along hkl: (3 3 0) -> (1 1 0). A vector
    that is not integer is returned as it is."""
    v = np.asarray(hkl, dtype=float)
    if not np.allclose(v, np.round(v), atol=1e-6) or not np.any(v):
        return list(v)
    whole = np.round(v).astype(int)
    from functools import reduce
    from math import gcd
    return list((whole // reduce(gcd, [int(v) for v in np.abs(whole)])).astype(float))


def sameLength(B, length, tolerance=0.02, most=4):
    """('(1 1 0)', |Q|) for the reflections of a cell whose length is within
    `tolerance` (relative) of `length`, one per family of equal length."""
    found = {}
    for h in range(0, most + 1):
        for k in range(-most, most + 1):
            for l in range(-2 * most, 2 * most + 1):
                if (h, k, l) == (0, 0, 0):
                    continue
                q = float(np.linalg.norm(B @ np.array([h, k, l], dtype=float)))
                if abs(q / length - 1.0) <= tolerance:
                    key = round(q, 3)
                    if key not in found or (abs(h) + abs(k) + abs(l), -l, -k) < found[key][0]:
                        found[key] = ((abs(h) + abs(k) + abs(l), -l, -k), '(%d %d %d)' % (h, k, l), q)
    return [(name, q) for _rank, name, q in sorted(found.values(), key=lambda row: abs(row[2] - length))]


def nominalSample(sample, cell, p1, p2):
    """A copy of a sample with the cell given and the plane of p1 and p2
    horizontal, p1 along x: what can be said about an experiment before any
    reflection has been found. The rotation about the vertical is arbitrary."""
    import copy
    from DMCpy import _tools
    B = UB.bMatrix(cell)
    a, b = B @ np.asarray(p1, dtype=float), B @ np.asarray(p2, dtype=float)
    z = np.cross(a, b)
    if np.linalg.norm(z) < 1e-9:
        raise ValueError('the two vectors of the scattering plane are parallel')
    x = a / np.linalg.norm(a)
    z = z / np.linalg.norm(z)
    ub = np.array([x, np.cross(z, x), z]) @ B
    nominal = copy.deepcopy(sample)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Updating UB matrix with B', category=UserWarning)
        nominal.unitCell = np.asarray(cell, dtype=float)
    nominal.UB = ub
    points = np.asarray([[0.0, 0.0, 0.0], ub @ np.array([1.0, 0.0, 0.0]), ub @ np.array([0.0, 1.0, 0.0])])
    rot, _tr = _tools.calculateRotationMatrixAndOffset2(points)
    nominal.P1, nominal.P2, nominal.P3 = np.eye(3)
    nominal.ROT = rot
    return nominal


def confirmBox(parent, title, text):
    """Factored out so the headless test can answer it."""
    reply = QtWidgets.QMessageBox.question(
        parent, title, text,
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
    return reply == QtWidgets.QMessageBox.Yes


def reportException(parent, what):
    """Show the last traceback line, keep the whole thing behind Details."""
    tb = traceback.format_exc()
    sys.stderr.write(tb)
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Critical)
    box.setWindowTitle(APP_NAME)
    lines = [l for l in tb.strip().splitlines() if l.strip()]
    box.setText('%s failed.\n\n%s' % (what, lines[-1] if lines else ''))
    box.setDetailedText(tb)
    box.exec_()


class Busy(object):
    """Wait cursor plus a status message for work too short to thread.

    The point is not decoration: a cut takes a couple of seconds and without it
    there is no way to tell a finished run from one that never started.
    """

    def __init__(self, window, message):
        self.window = window
        self.message = message

    def enter(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        if self.window is not None:
            self.window.statusBar().showMessage(self.message)
        QtWidgets.QApplication.processEvents()

    def exit(self):
        QtWidgets.QApplication.restoreOverrideCursor()

    def __enter__(self):
        self.enter()
        return self

    def __exit__(self, *exc):
        self.exit()
        return False


class NumericItem(QtWidgets.QTableWidgetItem):
    """A table cell that shows formatted text but sorts on its number."""

    def __init__(self, text, value):
        super(NumericItem, self).__init__(text)
        self.value = value

    def __lt__(self, other):
        try:
            return float(self.value) < float(other.value)
        except (TypeError, ValueError, AttributeError):
            return super(NumericItem, self).__lt__(other)


class Canvas(QtWidgets.QWidget):
    """A matplotlib figure with its navigation toolbar."""

    def __init__(self, parent=None, width=6.0, height=4.0, toolbar=True):
        super(Canvas, self).__init__(parent)
        applyStyle()
        self.figure = makeFigure(width, height)
        self.canvas = FigureCanvas(self.figure)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        if toolbar:
            self.toolbar = NavigationToolbar(self.canvas, self)
            box.addWidget(self.toolbar)
        else:
            self.toolbar = None
        box.addWidget(self.canvas, 1)

    def clear(self):
        self.figure.clear()

    def draw(self):
        self.canvas.draw_idle()

    def savePDF(self, parent, default='figure.pdf'):
        """PDF first in the filter: these figures are meant for a manuscript."""
        if not self.figure.axes:
            return ''
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            parent, 'Save figure', default,
            'PDF (*.pdf);;PNG (*.png);;SVG (*.svg)')
        if path:
            self.figure.savefig(path, bbox_inches='tight')
        return path


# --------------------------------------------------------------------------- #
#  Workers
# --------------------------------------------------------------------------- #

class ScanWorker(QtCore.QObject):
    """Catalogue a folder off the GUI thread."""

    progress = Signal(int, int, str)
    finished = Signal(list)
    failed = Signal(str)

    def __init__(self, folder, reuse=True):
        super(ScanWorker, self).__init__()
        self.folder = folder
        self.reuse = reuse
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            entries = dmccore.scanFolder(
                self.folder, reuse=self.reuse,
                progress=lambda d, t, n: self.progress.emit(d, t, n),
                stop=lambda: self._stop)
            self.finished.emit(entries)
        except Exception:
            self.failed.emit(traceback.format_exc())


class LoadWorker(QtCore.QObject):
    """Load numors into a DataSet off the GUI thread.

    Loading is where the time goes -- reading the counts of a 301-step scan is
    about half a second per file -- so it must not block the window.
    """

    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, paths, unitCell=None):
        super(LoadWorker, self).__init__()
        self.paths = paths
        self.unitCell = unitCell
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            dfs = []
            for i, path in enumerate(self.paths):
                if self._stop:
                    break
                self.progress.emit(i + 1, len(self.paths), os.path.basename(path))
                if self.unitCell is None:
                    dfs.append(DataFile.loadDataFile(path))
                else:
                    dfs.append(DataFile.loadDataFile(
                        path, unitCell=np.asarray(self.unitCell, dtype=float)))
            if not dfs:
                self.failed.emit('No files were loaded.')
                return
            self.finished.emit(DataSet.DataSet(dfs))
        except Exception:
            self.failed.emit(traceback.format_exc())


# --------------------------------------------------------------------------- #
#  Files
# --------------------------------------------------------------------------- #

class FilesTab(QtWidgets.QWidget):

    statusMessage = Signal(str)
    catalogueReady = Signal(list)
    dataLoaded = Signal(object)

    def __init__(self, main):
        super(FilesTab, self).__init__()
        self.main = main
        self.entries = []
        self.thread = None
        self.worker = None
        self.loadThread = None
        self.loadWorker = None
        self._build()

    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)

        row = QtWidgets.QHBoxLayout()
        self.folderEdit = QtWidgets.QLineEdit()
        self.folderEdit.setPlaceholderText('beamtime data folder')
        self.folderEdit.returnPressed.connect(self.scan)
        browse = QtWidgets.QPushButton('Browse...')
        browse.clicked.connect(self._browse)
        self.scanButton = QtWidgets.QPushButton('Scan')
        self.scanButton.clicked.connect(self.scan)
        self.rescanBox = QtWidgets.QCheckBox('re-read all')
        self.rescanBox.setToolTip(
            'Ignore the catalogue kept from the last scan of this folder and read every file\n'
            'again.  Only needed if a file was overwritten in place; the cache\n'
            'already notices a changed size or timestamp.')
        row.addWidget(label('Folder'))
        row.addWidget(self.folderEdit, 1)
        row.addWidget(browse)
        row.addWidget(self.scanButton)
        row.addWidget(self.rescanBox)
        outer.addLayout(row)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        outer.addWidget(self.progress)

        box = QtWidgets.QGroupBox('filters')
        grid = QtWidgets.QGridLayout(box)
        self.lamMin = spin(0.0, 0.0, 100.0, 0.1, 4, 85)
        self.lamMax = spin(0.0, 0.0, 100.0, 0.1, 4, 85)
        self.tMin = spin(0.0, -1e6, 1e6, 1.0, 2, 85)
        self.tMax = spin(0.0, -1e6, 1e6, 1.0, 2, 85)
        self.bMin = spin(0.0, -1e6, 1e6, 0.1, 2, 85)
        self.bMax = spin(0.0, -1e6, 1e6, 0.1, 2, 85)
        self.stepMin = spin(0.0, 0.0, 360.0, 0.05, 3, 85)
        self.firstSpin = spin(0, 0, 999999, 1, None, 90)
        self.firstSpin.setSpecialValueText('first')
        self.lastSpin = spin(0, 0, 999999, 1, None, 90)
        self.lastSpin.setSpecialValueText('last')
        self.searchEdit = QtWidgets.QLineEdit()
        self.searchEdit.setPlaceholderText('text in name, sample, title or command')

        zeroOff = ('Zero switches this end of the filter off.')
        grid.addWidget(pair('lambda from', self.lamMin,
                            'Wavelength in AA. ' + zeroOff), 0, 0)
        grid.addWidget(pair('to', self.lamMax, 'Wavelength in AA. ' + zeroOff), 0, 1)
        grid.addWidget(pair('T from', self.tMin,
                            'Sample temperature in K.  Files with no recorded\n'
                            'temperature are dropped once either end is set. '
                            + zeroOff), 0, 2)
        grid.addWidget(pair('to', self.tMax, 'Sample temperature in K. ' + zeroOff), 0, 3)
        grid.addWidget(pair('B from', self.bMin,
                            'Magnetic field in T. ' + zeroOff), 1, 0)
        grid.addWidget(pair('to', self.bMax, 'Magnetic field in T. ' + zeroOff), 1, 1)
        grid.addWidget(pair('min dA3', self.stepMin,
                            'Smallest A3 step, in degrees.\n\n'
                            'A powder or alignment frame has a single A3 value and\n'
                            'so no step at all, which means any value above zero\n'
                            'here keeps only real single-crystal A3 scans.'), 1, 2)
        grid.addWidget(pair('first numor', self.firstSpin,
                            'Ignore everything before this numor.\n'
                            'Zero shows "first" and means no limit.'), 1, 3)
        grid.addWidget(pair('last numor', self.lastSpin,
                            'Ignore everything after this numor.\n'
                            'Zero shows "last" and means no limit.'), 2, 3)
        grid.addWidget(label('search'), 2, 0)
        grid.addWidget(self.searchEdit, 2, 1, 1, 2)
        grid.setColumnStretch(4, 1)
        outer.addWidget(box)

        for w in (self.lamMin, self.lamMax, self.tMin, self.tMax, self.bMin,
                  self.bMax, self.stepMin):
            w.valueChanged.connect(self.repopulate)
        for w in (self.firstSpin, self.lastSpin):
            w.valueChanged.connect(self.repopulate)
        # editingFinished, not textChanged: a beamtime folder is thousands of
        # rows and re-filtering on every keystroke makes the field stutter.
        self.searchEdit.editingFinished.connect(self.repopulate)

        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(len(FILE_COLUMNS))
        self.table.setHorizontalHeaderLabels([c[1] for c in FILE_COLUMNS])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._selectionChanged)
        outer.addWidget(self.table, 1)

        row = QtWidgets.QHBoxLayout()
        self.summary = QtWidgets.QLabel('')
        self.summary.setFont(monospace())
        self.loadButton = QtWidgets.QPushButton('Load selected')
        self.loadButton.setToolTip(
            'Read the selected numors into a DataSet.\n\n'
            'The unit cell from the Sample tab is applied at load time, which\n'
            'is the only point DMCpy accepts it -- changing the cell later\n'
            'means loading again.')
        self.loadButton.clicked.connect(self.loadSelected)
        self.numorLabel = QtWidgets.QLineEdit()
        self.numorLabel.setReadOnly(True)
        self.numorLabel.setFont(monospace())
        self.numorLabel.setToolTip(
            'The selection in DMCpy numor language, ready to paste into a script.')
        row.addWidget(self.summary, 1)
        row.addWidget(label('selection'))
        row.addWidget(self.numorLabel, 1)
        row.addWidget(self.loadButton)
        outer.addLayout(row)

    # -- scanning ----------------------------------------------------------- #

    def _browse(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, 'Data folder', self.folderEdit.text())
        if folder:
            self.folderEdit.setText(folder)
            self.scan()

    def scan(self):
        folder = self.folderEdit.text().strip()
        if not os.path.isdir(folder):
            errorBox(self, APP_NAME, 'Not a folder:\n%s' % folder)
            return
        if self.thread is not None:
            return
        self.worker = ScanWorker(folder, not self.rescanBox.isChecked())
        self.thread = QtCore.QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._scanDone)
        self.worker.failed.connect(self._scanFailed)
        self.progress.setVisible(True)
        self.scanButton.setEnabled(False)
        self.statusMessage.emit('scanning %s' % folder)
        self.thread.start()

    def _progress(self, done, total, name):
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.progress.setFormat('%s  (%d/%d)' % (name, done, total))

    def _scanDone(self, entries):
        self.entries = entries
        self._finishThread()
        bad = [e for e in entries if 'error' in e]
        self.statusMessage.emit('%d files catalogued%s'
                                % (len(entries),
                                   ', %d unreadable' % len(bad) if bad else ''))
        self._seedFilters()
        self.repopulate()

    def _scanFailed(self, tb):
        self._finishThread()
        sys.stderr.write(tb)
        errorBox(self, APP_NAME, 'Scan failed.\n\n%s'
                 % tb.strip().splitlines()[-1])

    def _finishThread(self):
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait(3000)
        self.thread = None
        self.worker = None
        self.progress.setVisible(False)
        self.scanButton.setEnabled(True)

    def shutdown(self):
        """Stop any worker and join it.

        Letting the interpreter tear down a live QThread aborts the process.
        """
        for worker, thread in ((self.worker, self.thread),
                               (self.loadWorker, self.loadThread)):
            if worker is not None:
                worker.stop()
            if thread is not None:
                thread.quit()
                thread.wait(5000)
        self.thread = self.worker = None
        self.loadThread = self.loadWorker = None

    def _seedFilters(self):
        """Open the numor limits wide enough to show everything just scanned."""
        numors = [e['numor'] for e in self.entries if e.get('numor')]
        if numors:
            self.firstSpin.setMaximum(max(numors))
            self.lastSpin.setMaximum(max(numors))

    # -- filtering and display ---------------------------------------------- #

    def _span(self, lo, hi):
        lo = lo.value() or None
        hi = hi.value() or None
        return None if lo is None and hi is None else (lo, hi)

    def selected(self):
        """The catalogue rows that pass the filters."""
        return dmccore.applyFilters(
            self.entries,
            wavelength=self._span(self.lamMin, self.lamMax),
            temperature=self._span(self.tMin, self.tMax),
            field=self._span(self.bMin, self.bMax),
            minA3Step=self.stepMin.value() or None,
            firstNumor=self.firstSpin.value() or None,
            lastNumor=self.lastSpin.value() or None,
            search=self.searchEdit.text())

    def repopulate(self):
        rows = self.selected()
        self.rows = rows
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for i, entry in enumerate(rows):
            for j, (key, _, fmt) in enumerate(FILE_COLUMNS):
                v = entry.get(key, '')
                numeric = isinstance(v, (int, float, np.floating, np.integer))
                if fmt and numeric and np.isfinite(v):
                    text = fmt.format(v)
                elif numeric and not np.isfinite(v):
                    text = ''
                else:
                    text = str(v)
                item = (NumericItem(text, v) if numeric
                        else QtWidgets.QTableWidgetItem(text))
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                if 'error' in entry:
                    item.setForeground(QtGui.QBrush(QtGui.QColor('#c62828')))
                self.table.setItem(i, j, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        self._summarise(rows)
        self.catalogueReady.emit(rows)

    def _summarise(self, rows):
        dropped = len(self.entries) - len(rows)
        scans = sum(1 for e in rows if e['nA3'] > 1)
        lam = sorted(set(round(e['wavelength'], 4) for e in rows
                         if np.isfinite(e['wavelength'])))
        self.summary.setText(
            '%d of %d shown  (%d filtered out)   %d A3 scans   lambda %s'
            % (len(rows), len(self.entries), dropped, scans,
               ', '.join('%.3f' % l for l in lam[:4]) + ('...' if len(lam) > 4 else '')))

    def selectedEntries(self):
        """Catalogue rows for the highlighted table rows, or all shown rows."""
        picked = sorted(set(i.row() for i in self.table.selectedIndexes()))
        rows = getattr(self, 'rows', [])
        if not picked:
            return list(rows)
        out = []
        for r in picked:
            item = self.table.item(r, 0)
            if item is None:
                continue
            numor = int(item.value) if isinstance(item, NumericItem) else None
            for e in rows:
                if e.get('numor') == numor:
                    out.append(e)
                    break
        return out

    def _selectionChanged(self):
        entries = self.selectedEntries()
        self.numorLabel.setText(
            dmccore.numorString([e['numor'] for e in entries if e.get('numor')]))

    # -- loading ------------------------------------------------------------ #

    def loadSelected(self):
        entries = self.selectedEntries()
        if not entries:
            errorBox(self, APP_NAME, 'No files selected.')
            return
        if self.loadThread is not None:
            return
        paths = [e['path'] for e in entries]
        unitCell = self.main.sampleTab.unitCell()
        self.loadWorker = LoadWorker(paths, unitCell)
        self.loadThread = QtCore.QThread(self)
        self.loadWorker.moveToThread(self.loadThread)
        self.loadThread.started.connect(self.loadWorker.run)
        self.loadWorker.progress.connect(self._progress)
        self.loadWorker.finished.connect(self._loadDone)
        self.loadWorker.failed.connect(self._loadFailed)
        self.progress.setVisible(True)
        self.loadButton.setEnabled(False)
        self.statusMessage.emit('loading %d files' % len(paths))
        self.loadThread.start()

    def _loadDone(self, ds):
        self._finishLoadThread()
        self.statusMessage.emit('loaded %d files' % len(ds))
        self.dataLoaded.emit(ds)

    def _loadFailed(self, tb):
        self._finishLoadThread()
        sys.stderr.write(tb)
        errorBox(self, APP_NAME, 'Loading failed.\n\n%s'
                 % tb.strip().splitlines()[-1])

    def _finishLoadThread(self):
        if self.loadThread is not None:
            self.loadThread.quit()
            self.loadThread.wait(3000)
        self.loadThread = None
        self.loadWorker = None
        self.progress.setVisible(False)
        self.loadButton.setEnabled(True)


# --------------------------------------------------------------------------- #
#  Sample and UB
# --------------------------------------------------------------------------- #

class SampleTab(QtWidgets.QWidget):
    """Unit cell, and the quick UB from two reflections.

    Two reflections give the seed the UB tab starts from. There is always a UB
    through two reflections, so this one cannot be tested; it is good enough
    for its one job, which is saying where every other reflection should be.
    """

    statusMessage = Signal(str)
    ubChanged = Signal()

    def __init__(self, main):
        super(SampleTab, self).__init__()
        self.main = main
        self._build()

    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)

        box = QtWidgets.QGroupBox('unit cell')
        grid = QtWidgets.QGridLayout(box)
        self.cellEdits = []
        defaults = [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]
        for i, (name, tip) in enumerate([
                ('a (AA)', 'Lattice parameter a'),
                ('b (AA)', 'Lattice parameter b'),
                ('c (AA)', 'Lattice parameter c'),
                ('alpha (deg)', 'Angle between b and c'),
                ('beta (deg)', 'Angle between a and c'),
                ('gamma (deg)', 'Angle between a and b')]):
            w = spin(defaults[i], 0.0001, 10000.0, 0.01, 4, 100)
            self.cellEdits.append(w)
            grid.addWidget(pair(name, w, tip), i // 3, i % 3)
        note = label('The cell is put on the loaded files by Apply UB (and when files are loaded).')
        note.setStyleSheet('color: gray;')
        grid.addWidget(note, 2, 0, 1, 3)
        outer.addWidget(box)

        box = QtWidgets.QGroupBox('sample position')
        row = QtWidgets.QHBoxLayout(box)
        self.height = spin(0.0, -100.0, 100.0, 0.5, 2, 90)
        self.height.setToolTip('How far the sample sits above (+) or below (-) the centre of the\n'
                               'detector, in mm.\n\n'
                               'Set it when the sample was mounted off centre on purpose, to reach\n'
                               'out of the scattering plane: every pixel is then seen from there,\n'
                               'and without it all of reciprocal space is shifted vertically.\n'
                               'A small error of it is a different matter and is refined on the\n'
                               'UB tab, which adds its correction to this number.')
        self.heightButton = QtWidgets.QPushButton('Set height')
        self.heightButton.setToolTip('Apply the height to the loaded files.  Peaks, cuts and integrated\n'
                                     'intensities made before are discarded: they belong to the old\n'
                                     'geometry.  It is applied by itself when files are loaded.')
        self.heightButton.clicked.connect(self.applyHeight)
        row.addWidget(pair('height (mm)', self.height))
        row.addWidget(self.heightButton)
        row.addStretch(1)
        outer.addWidget(box)

        box = QtWidgets.QGroupBox('propagation vector')
        row = QtWidgets.QHBoxLayout(box)
        self.propagation = QtWidgets.QLineEdit('')
        self.propagation.setPlaceholderText('none; e.g.  1/3 1/3 0   or   0 0 1/2   or   1/3 1/3 0.085')
        self.propagation.setToolTip(
            'The propagation vector of a magnetic or modulated structure, in r.l.u.\n'
            'Satellites are looked for, predicted and integrated at G + k and G - k of\n'
            'every lattice point G.  Several vectors are separated by ";".\n\n'
            'It belongs to the sample, so it is here; the UB, 3D viewer and Integrate\n'
            'tabs all use this one.')
        self.splitBox = QtWidgets.QCheckBox('both signs of the incommensurate part')
        self.splitBox.setChecked(True)
        self.splitBox.setToolTip(
            'A component that is not a simple fraction is incommensurate: the 0.085 of\n'
            '"1/3 1/3 0.085".  The satellites of such a structure come in pairs, at\n'
            'l + 0.085 and at l - 0.085, and G + k and G - k give only one of each pair:\n'
            'the other belongs to the vector 1/3 1/3 -0.085.  Ticked, that vector is used\n'
            'as well, so both of every pair are found, predicted and integrated.\n\n'
            'Untick it if the structure really has only the one.')
        row.addWidget(self.propagation, 1)
        row.addWidget(self.splitBox)
        outer.addWidget(box)

        box = QtWidgets.QGroupBox('intensities')
        row = QtWidgets.QHBoxLayout(box)
        self.monitorScale = spin(10000.0, 1.0, 1e12, 1000.0, 0, 110)
        self.monitorScale.setToolTip('Intensities are counts divided by the monitor, which makes them small\n'
                                     'numbers.  They are shown and exported multiplied by this: counts per\n'
                                     'this much monitor.  Intensity and error are scaled alike, so nothing\n'
                                     'but the size of the numbers changes.  Used by the 3D viewer, the cuts\n'
                                     'and the integration when they are made, and written into every export.')
        row.addWidget(pair('counts per monitor of', self.monitorScale))
        row.addWidget(label('(a scale for readable numbers; errors are scaled with the intensities)'))
        row.addStretch(1)
        outer.addWidget(box)

        box = QtWidgets.QGroupBox('UB from two reflections')
        grid = QtWidgets.QGridLayout(box)
        self.q1Edit = QtWidgets.QLineEdit('0 0 0')
        self.q2Edit = QtWidgets.QLineEdit('0 0 0')
        self.hkl1Edit = QtWidgets.QLineEdit('1 0 0')
        self.hkl2Edit = QtWidgets.QLineEdit('0 0 1')
        qTip = ('The measured position of the reflection in the instrument frame,\n'
                'Qx Qy Qz in 1/AA, separated by spaces or commas.\n\n'
                'Read it off the 3D viewer.')
        hTip = ('The Miller indices of that same reflection, H K L,\n'
                'separated by spaces or commas.\n\n'
                'Write "1 -1 0", not "1-10".')
        grid.addWidget(pair('Q1 (1/AA)', self.q1Edit, qTip), 0, 0)
        grid.addWidget(pair('HKL1', self.hkl1Edit, hTip), 0, 1)
        grid.addWidget(pair('Q2 (1/AA)', self.q2Edit, qTip), 1, 0)
        grid.addWidget(pair('HKL2', self.hkl2Edit, hTip), 1, 1)
        self.p1Edit = QtWidgets.QLineEdit('')
        self.p2Edit = QtWidgets.QLineEdit('')
        projTip = ('The two HKL directions the 3D viewer plots along.\n\n'
                   'Leave empty to use the two reflections above, which is\n'
                   'what you normally want: the plane you aligned to is the\n'
                   'plane you want to look at.  The third axis is taken\n'
                   'orthogonal to these two.')
        # These two are only the directions the plots run along. They were
        # labelled 'view along' and 'and', and were taken for the place of the
        # propagation vector, which belongs on the UB tab.
        for edit, example in ((self.p1Edit, '1 1 0'), (self.p2Edit, '0 0 1')):
            edit.setPlaceholderText('empty: along the reflection above; or e.g. %s' % example)
        grid.addWidget(pair('plot axis 1 (HKL)', self.p1Edit, projTip), 2, 0)
        grid.addWidget(pair('plot axis 2 (HKL)', self.p2Edit, projTip), 2, 1)

        self.alignButton = QtWidgets.QPushButton('Apply UB')
        self.alignButton.setToolTip(
            'Run DataSet.alignToRefs with these two reflections.\n'
            'Needs data to be loaded first.')
        self.alignButton.clicked.connect(self.applyUB)
        grid.addWidget(self.alignButton, 3, 0)
        self.viewButton = QtWidgets.QPushButton('Set view only')
        self.viewButton.setToolTip('Change the two directions the plots run along and leave the UB\n'
                                   'as it is.  Apply UB would replace a refined UB by the one through\n'
                                   'the two reflections.')
        self.viewButton.clicked.connect(self.applyView)
        grid.addWidget(self.viewButton, 3, 1)
        outer.addWidget(box)

        self.ubApplied = False
        #: where the UB in use came from, for the report: '' when there is none
        self.ubSource = ''
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        outer.addWidget(self.report, 1)

    def unitCell(self):
        return [w.value() for w in self.cellEdits]

    def setUnitCell(self, cell):
        for w, v in zip(self.cellEdits, cell):
            w.setValue(float(v))

    def applyUB(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        try:
            q1 = parseVector(self.q1Edit.text())
            q2 = parseVector(self.q2Edit.text())
            h1 = parseVector(self.hkl1Edit.text())
            h2 = parseVector(self.hkl2Edit.text())
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        if np.allclose(q1, 0) or np.allclose(q2, 0):
            errorBox(self, APP_NAME, 'Q1 and Q2 must be non-zero.')
            return
        # Do the two reflections fit the cell? A UB goes through any two
        # reflections, so a wrong index or a wrong cell gives no error, only
        # an orientation in which nothing else is where it should be.
        cell = self.unitCell()
        self.checkLines, doubt = self.checkReflections(cell, (q1, q2), (h1, h2))
        if doubt and not confirmBox(self, APP_NAME, '\n'.join(self.checkLines) +
                                    '\n\nApply this UB anyway?'):
            return
        # the UB through two reflections replaces whatever is there; a refined
        # one is worth more and does not come back by itself
        if self.ubApplied and not self.ubSource.startswith('two reflections') and not confirmBox(
                self, APP_NAME, 'The UB in use is ' + self.ubSource + '.\n\nApply UB replaces it by the UB '
                'through the two reflections of this tab, and the refinement is lost.\n'
                'To change only the directions of the plots, use "Set view only".\n\nReplace it?'):
            return
        # Projection defaults to the aligned plane, as the shortest indices
        # along the two reflections: (3 3 0) and (0 0 6) are plotted along
        # (1 1 0) and (0 0 1).
        try:
            p1 = parseVector(self.p1Edit.text()) if self.p1Edit.text().strip() else shortest(h1)
            p2 = parseVector(self.p2Edit.text()) if self.p2Edit.text().strip() else shortest(h2)
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        try:
            with Busy(self.main, 'aligning'):
                # the cell as it stands in this tab, not as it was when the
                # files were loaded
                for df in ds:
                    if not np.allclose(np.ravel(df.sample.unitCell), cell):
                        with warnings.catch_warnings():
                            warnings.filterwarnings('ignore', message='Updating UB matrix with B', category=UserWarning)
                            df.sample.unitCell = np.asarray(cell, dtype=float)
                ds.alignToRefs(q1=q1, q2=q2, HKL1=h1, HKL2=h2)
                ds.setProjectionVectors(p1, p2, p3=None)
        except Exception:
            reportException(self, 'Alignment')
            return
        self.ubApplied = True
        self.ubSource = 'two reflections, (%g %g %g) and (%g %g %g)' % (tuple(h1) + tuple(h2))
        self.describe()
        self.statusMessage.emit('UB applied')
        self.ubChanged.emit()

    def applyView(self):
        """The projection vectors alone: the UB stays."""
        ds = self.main.ds
        if ds is None or not self.ubApplied:
            errorBox(self, APP_NAME, 'The view is set on a UB, and none has been applied yet.')
            return
        try:
            p1 = parseVector(self.p1Edit.text()) if self.p1Edit.text().strip() \
                else shortest(parseVector(self.hkl1Edit.text()))
            p2 = parseVector(self.p2Edit.text()) if self.p2Edit.text().strip() \
                else shortest(parseVector(self.hkl2Edit.text()))
            ds.setProjectionVectors(p1, p2, p3=None)
        except Exception as exc:
            errorBox(self, APP_NAME, 'Could not set the view:\n%s' % exc)
            return
        viewer = self.main.viewerTab
        if viewer.viewer is not None and getattr(viewer, 'builtRlu', True):
            viewer.discard()
            viewer.placeholder.setVisible(True)
        self.describe()
        self.statusMessage.emit('view along (%g %g %g) and (%g %g %g); the UB is unchanged' % (tuple(p1) + tuple(p2)))

    def typedVectors(self, quiet=False):
        """The propagation vectors as typed: a list of vectors, [] for none, or
        None when what is typed is no vector (said in a box unless quiet)."""
        vectors = []
        for piece in self.propagation.text().split(';'):
            text = piece.replace(',', ' ').split()
            if not text:
                continue
            try:
                vector = [float(Fraction(part)) for part in text]
            except (ValueError, ZeroDivisionError):
                vector = []
            if len(vector) != 3:
                if not quiet:
                    errorBox(self, APP_NAME, 'A propagation vector needs three numbers, e.g. "1/3 1/3 0"; several '
                             'are separated by ";".\n\nGot "%s".' % piece.strip())
                return None
            vectors.append(vector)
        return vectors

    def propagationVectors(self, quiet=False):
        """The vectors every tab works with: those typed and, if the box is
        ticked, each again with the sign of its incommensurate components
        changed. None for none. See `armsOf` for which is which."""
        typed = self.typedVectors(quiet)
        if not typed:
            return None
        return [arm for arm, _typed, _sign in self.armsOf(typed)]

    def armsOf(self, typed):
        """(vector, number of the typed vector it comes from, +1 or -1) for
        every vector in use; -1 marks the one with the incommensurate
        components negated."""
        arms = []
        for number, vector in enumerate(typed):
            arms.append((list(vector), number, 1))
            free = [UB.simpleFraction(float(c)) is None for c in vector]
            if self.splitBox.isChecked() and any(free):
                arms.append(([-c if f else c for c, f in zip(vector, free)], number, -1))
        return arms

    def cellOnData(self):
        """None if the cell of this tab is the cell of the loaded data, else a
        sentence saying how they differ."""
        ds = self.main.ds
        if ds is None:
            return None
        onData = [float(c) for c in np.ravel(ds[0].sample.unitCell)]
        if np.allclose(onData, self.unitCell(), atol=1e-4):
            return None
        return ('The cell on the Sample tab (%s) is not the cell of the loaded data (%s).\n\n'
                'Press Apply UB on the Sample tab, or "Index without a seed" on the UB tab, to put it on '
                'the data; or load the data again.'
                % (' '.join('%g' % c for c in self.unitCell()), ' '.join('%g' % c for c in onData)))

    def checkReflections(self, cell, qs, hkls):
        """Lines saying how well the two reflections fit the cell, and whether
        there is reason to doubt them: a length off by more than 4 % or the
        angle between them off by more than 3 degrees."""
        B = UB.bMatrix(cell)
        lines, doubt = [], False
        ideal = [B @ np.asarray(h, dtype=float) for h in hkls]
        for which, (q, h, want) in enumerate(zip(qs, hkls, ideal), start=1):
            measured, expected = float(np.linalg.norm(q)), float(np.linalg.norm(want))
            off = measured / expected - 1.0 if expected else float('inf')
            line = ('Q%d: |Q| = %.4f 1/AA measured; (%g %g %g) of this cell is %.4f 1/AA (%+.1f %%)'
                    % (which, measured, h[0], h[1], h[2], expected, 100.0 * off))
            if abs(off) > 0.04:
                doubt = True
                fits = [name for name, length in sameLength(B, measured)]
                line += ('\n     that is not this reflection.' +
                         (' Its length fits: ' + ', '.join(fits[:6]) if fits else
                          ' No reflection of this cell has that length: is the cell right?'))
            lines.append(line)
        cosine = lambda a, b: float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))
        if all(np.linalg.norm(v) > 0 for v in ideal):
            measured = np.degrees(np.arccos(cosine(qs[0], qs[1])))
            expected = np.degrees(np.arccos(cosine(ideal[0], ideal[1])))
            lines.append('angle between them: %.2f deg measured, %.2f deg for these indices'
                         % (measured, expected))
            if abs(measured - expected) > 3.0:
                doubt = True
                lines[-1] += '\n     these two cannot be that pair of reflections.'
        return lines, doubt

    def dataReplaced(self):
        """New files carry no orientation until one is applied. The height
        is a property of the mounting, so it is put on them."""
        self.ubApplied = False
        self.ubSource = ''
        if self.height.value() != 0.0:
            self.applyHeight(quiet=True)

    def applyHeight(self, *_args, quiet=False):
        ds = self.main.ds
        if ds is None:
            if not quiet:
                errorBox(self, APP_NAME, 'Load some files first.')
            return
        try:
            with Busy(self.main, 'setting the sample height'):
                for df in ds:
                    df.beamFollowsSample = self.main.ubTab.beamFollows.isChecked()
                    df.sampleOffsetZ = 1e-3 * self.height.value()
        except Exception:
            reportException(self, 'Sample height')
            return
        if quiet:
            return
        self.main.ubTab.geometryChanged()
        self.describe()
        self.statusMessage.emit('sample height set to %+.2f mm' % self.height.value())
        self.ubChanged.emit()

    def describe(self):
        ds = self.main.ds
        if ds is None:
            self.report.setPlainText('No data loaded.')
            return
        df = ds[0]
        lines = ['files      : %d' % len(ds),
                 'wavelength : %.4f AA   (Ki = %.4f 1/AA)' % (df.wavelength, df.Ki)]
        cell = getattr(df.sample, 'unitCell', None)
        if cell is not None:
            lines.append('unit cell  : ' + '  '.join('%.4f' % c for c in np.ravel(cell)))
        if self.ubApplied and getattr(self, 'checkLines', None):
            lines.append('')
            lines.append('the two reflections against the cell:')
            lines.extend('   ' + line for line in self.checkLines)
        ub = getattr(df.sample, 'UB', None)
        if not self.ubApplied:
            lines.append('')
            lines.append('No UB applied yet: everything works in Q (1/AA) only.')
        elif ub is not None:
            lines.append('')
            lines.append('UB in use: ' + (self.ubSource or 'applied'))
            for r in np.atleast_2d(ub):
                lines.append('   ' + '  '.join('%+10.6f' % v for v in np.ravel(r)))
        proj = getattr(df.sample, 'projectionVectors', None)
        if proj is not None:
            proj = np.atleast_2d(np.asarray(proj, dtype=float))
            lines.append('')
            lines.append('projection vectors (columns are p1, p2, p3):')
            for r in proj:
                lines.append('   ' + '  '.join('%+8.4f' % v for v in np.ravel(r)))
        lines.append('')
        lines.append('sample height : %+.2f mm%s   2theta zero : %+.3f deg'
                     % (1e3 * float(df.sampleOffsetZ),
                        ' (beam follows the sample)' if getattr(df, 'beamFollowsSample', False) else '',
                        float(df.twoThetaOffset)))
        if self.ubApplied and (float(df.sampleOffsetZ) or float(df.twoThetaOffset)):
            lines.append('   Q1 and Q2 above are positions as they were read; after a change of height')
            lines.append('   or zero read them again before applying the two-reflection UB anew.')
        lines.append('')
        lines.append('A3 segments:')
        for d in ds:
            lines.append('   %-24s %8.2f .. %8.2f  (%d steps)'
                         % (os.path.basename(d.fileName),
                            float(np.min(d.A3)), float(np.max(d.A3)), np.size(d.A3)))
        self.report.setPlainText('\n'.join(lines))


# --------------------------------------------------------------------------- #
#  UB
# --------------------------------------------------------------------------- #

class UBTab(QtWidgets.QWidget):
    """The UB refined from many reflections.

    The Sample tab gives the seed from two reflections. This tab finds peaks in
    the loaded data, indexes them with the seed, and refines the orientation
    from all of them -- with the sample height, the cell and a 2theta zero as
    explicit extras -- through DMCpy.UB. Every peak can be looked at and taken
    out, and nothing is applied until "Apply refined UB" is pressed.
    """

    statusMessage = Signal(str)

    PEAK_COLUMNS = ['use', 'H', 'K', 'L', 'Qx', 'Qy', 'Qz', '|Q|', 'I', 'voxels',
                    'A3', 'residual', 'ring']

    def __init__(self, main):
        super(UBTab, self).__init__()
        self.main = main
        self._build()

    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)

        box = QtWidgets.QGroupBox('UB from many reflections')
        grid = QtWidgets.QGridLayout(box)
        self.maskAl = QtWidgets.QCheckBox('mask aluminium rings')
        self.maskCu = QtWidgets.QCheckBox('mask copper rings')
        for w in (self.maskAl, self.maskCu):
            w.setToolTip('Remove everything within the ring tolerance of a powder line of\n'
                         'this metal before looking for peaks.  Off by default: which\n'
                         'metal is in the beam is something you know and the program\n'
                         'does not.')
        self.searchSigmas = spin(8.0, 1.0, 1000.0, 1.0, 1, 70)
        self.searchSigmas.setToolTip('A voxel is a candidate when it is this many sigma above the\n'
                                     'median of the binned volume.')
        self.indexTolerance = spin(0.08, 0.001, 1.0, 0.01, 3, 70)
        self.indexTolerance.setToolTip('A peak is indexed only if it lies within this distance (1/AA)\n'
                                       'of a lattice point of the current UB.  Anything further away\n'
                                       'is left unindexed rather than guessed -- magnetic satellites\n'
                                       'at fractional positions, for instance.')
        self.centring = QtWidgets.QComboBox()
        self.centring.addItems(sorted(UB.CENTRING, key=lambda c: 'PIFABCR'.index(c)))
        self.centring.setToolTip('Lattice centring, used to refuse indices the lattice forbids.\n'
                                 'R is the obverse setting on hexagonal axes.')
        self.fitHeight = QtWidgets.QCheckBox('sample height')
        self.fitHeight.setToolTip('Refine how far the sample sits above or below the centre of the\n'
                                  'detector.  Refused when the reflections cannot tell a height\n'
                                  'from a tilt.')
        self.fitCell = QtWidgets.QCheckBox('cell')
        self.fitCell.setToolTip('Refine the cell within its lattice system.  Off by default:\n'
                                'fitting cell and orientation together lets a wrong index hide\n'
                                'in a wrong cell.')
        self.fitZero = QtWidgets.QCheckBox('2theta zero')
        self.fitZero.setToolTip('Refine an offset of the detector angle.  It and the cell both\n'
                                'change |Q|, so refining the two together is flagged.')
        self.beamFollows = QtWidgets.QCheckBox('beam follows sample')
        self.beamFollows.setToolTip('Leave unticked for the focusing monochromator: the beam is\n'
                                    'aimed at the centre of the goniometer and a displaced sample\n'
                                    'is simply off centre.  Tick it for a flat monochromator.')
        self.findButton = QtWidgets.QPushButton('Find peaks')
        self.indexButton = QtWidgets.QPushButton('Index')
        self.refineButton = QtWidgets.QPushButton('Refine UB')
        self.applyRefinedButton = QtWidgets.QPushButton('Apply refined UB')
        self.applyRefinedButton.setEnabled(False)
        self.findButton.clicked.connect(self.findPeaks)
        self.indexButton.clicked.connect(self.indexPeaks)
        self.refineButton.clicked.connect(self.refineUB)
        self.applyRefinedButton.clicked.connect(self.applyRefined)
        grid.addWidget(self.maskAl, 0, 0)
        grid.addWidget(self.maskCu, 0, 1)
        grid.addWidget(pair('threshold (sigma)', self.searchSigmas), 0, 2)
        grid.addWidget(self.findButton, 0, 3)
        grid.addWidget(pair('index within (1/AA)', self.indexTolerance), 1, 0)
        grid.addWidget(pair('centring', self.centring), 1, 1)
        # the propagation vector is the sample's: the field is on the Sample
        # tab, and this is the same widget, so everything that read it here still does
        self.propagation = self.main.sampleTab.propagation
        self.kLabel = label('')
        self.kLabel.setToolTip('Set on the Sample tab.')

        def showVector(*_):
            vectors = self.main.sampleTab.propagationVectors(quiet=True)
            self.kLabel.setText('propagation vector: none (Sample tab)' if not vectors else
                                'propagation vector (Sample tab): ' + ';  '.join(
                                    ' '.join('%.4g' % v for v in vector) for vector in vectors))

        self.propagation.textChanged.connect(showVector)
        self.main.sampleTab.splitBox.toggled.connect(showVector)
        showVector()
        grid.addWidget(self.kLabel, 1, 2)
        grid.addWidget(self.indexButton, 1, 3)
        row = QtWidgets.QHBoxLayout()
        self.useSatellites = QtWidgets.QCheckBox('use satellites')
        self.useSatellites.setToolTip('Refine from the satellites G + k and G - k as well as from the\n'
                                      'lattice reflections.  Worth it when few lattice reflections are\n'
                                      'in reach, but only as good as the propagation vector: use it for\n'
                                      'a vector that is known, not for one that is being looked for.')
        self.fitK = QtWidgets.QCheckBox('propagation vector')
        self.fitK.setToolTip('Refine the incommensurate part of the propagation vector as well, on the\n'
                             'satellites, with the UB as refined.  Free are the components that are\n'
                             'not simple fractions: of "1/3 1/3 0.085" only the third.  The result is\n'
                             'in the report, and goes to the Sample tab when the refined UB is applied.')
        self.refinedK = None
        row.addWidget(label('also refine:'))
        for w in (self.fitHeight, self.fitCell, self.fitZero, self.fitK, self.beamFollows, self.useSatellites):
            row.addWidget(w)
        row.addStretch(1)
        grid.addLayout(row, 2, 0, 1, 3)
        grid.addWidget(self.refineButton, 2, 3)
        grid.addWidget(self.applyRefinedButton, 3, 3)
        self.autoIndexButton = QtWidgets.QPushButton('Index without a seed')
        self.autoIndexButton.setToolTip(
            'Find the orientation from the cell of the Sample tab and the peaks alone:\n'
            'no reflection has to be picked or named.  Pairs of the strongest peaks are\n'
            'tried against all pairs of reflections that fit in length and angle, and\n'
            'the orientation that explains most peaks is applied.\n\n'
            'It needs the right cell (and centring, and propagation vector if the\n'
            'strong peaks are satellites) and is refused when it explains too little.\n'
            'Which of the equivalent settings of the lattice comes out is arbitrary.')
        self.autoIndexButton.clicked.connect(self.autoIndex)
        grid.addWidget(self.autoIndexButton, 3, 2)
        self.friedelButton = QtWidgets.QPushButton('Check Friedel pairs')
        self.friedelButton.setToolTip(
            'The sample height from the reflections measured at both h and -h, with no\n'
            'model: the vertical position of the two, added, is twice the shift a\n'
            'sample off the plane gives to everything, whatever the orientation.\n\n'
            'Needs a scan that reaches both, i.e. more than 180 degrees of A3.')
        self.friedelButton.clicked.connect(self.checkFriedel)
        grid.addWidget(self.friedelButton, 3, 1)
        outer.addWidget(box)

        self.peaks = []
        self.refined = None
        self.peakTable = QtWidgets.QTableWidget(0, len(self.PEAK_COLUMNS))
        self.peakTable.setHorizontalHeaderLabels(self.PEAK_COLUMNS)
        self.peakTable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.peakTable.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.peakTable.verticalHeader().setVisible(False)
        self.peakTable.setToolTip('Every peak found.  Untick "use" to keep a peak out of the\n'
                                  'refinement; an unindexed peak is never used.\n\n'
                                  'Double-click a row to see that peak in the 3D viewer, if\n'
                                  'one is open.')
        self.peakTable.cellDoubleClicked.connect(self.showInViewer)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.peakTable)
        split.addWidget(self.report)
        outer.addWidget(split, 1)

    def dataReplaced(self):
        """New files: the peaks and any refined UB belonged to the old ones."""
        self.peaks = []
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()

    def geometryChanged(self):
        """The height or the zero moved: every position found before is stale."""
        self.peaks = []
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText('The geometry changed: find the peaks again.')

    def indexedText(self, count):
        text = 'indexed %d of %d with the current UB' % (count, len(self.peaks))
        if self.peaks and count < 0.5 * len(self.peaks):
            text += ('\nLess than half: either most of what was found is not this lattice (satellites,\n'
                     'a second grain, rings) or the UB is too far off for the tolerance.')
        return text

    def addPeak(self, q, hkl=None):
        """A peak picked by hand, from the 3D viewer."""
        ds = self.main.ds
        if ds is None:
            return
        df = ds[0]
        a3 = UB.braggA3(q, float(df.Ki), side=UB.detectorSide(df))
        if a3 is not None:
            middle = 0.5 * (min(float(np.min(d.A3)) for d in ds) + max(float(np.max(d.A3)) for d in ds))
            a3 += 360.0 * float(np.round((middle - a3) / 360.0))
        self.peaks.append({'q': [float(v) for v in q], 'hkl': None if hkl is None else [int(round(v)) for v in hkl],
                           'intensity': None, 'voxels': None, 'length': float(np.linalg.norm(q)), 'a3': a3,
                           'status': 'accepted' if hkl is not None else 'new', 'method': 'click',
                           'ring': '', 'residual': None, 'satellite': 0})
        self._fillPeakTable()

    def _fillPeakTable(self):
        table = self.peakTable
        table.setSortingEnabled(False)
        table.setRowCount(len(self.peaks))
        for row, peak in enumerate(self.peaks):
            use = QtWidgets.QTableWidgetItem()
            use.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            use.setCheckState(QtCore.Qt.Unchecked if peak.get('status') == 'rejected'
                              else QtCore.Qt.Checked)
            use.setData(QtCore.Qt.UserRole, row)
            table.setItem(row, 0, use)
            hkl = peak.get('hkl')
            values = [(None if hkl is None else hkl[i], '%.3f' if peak.get('satellite') else '%d')
                      for i in range(3)]
            values += [(peak['q'][i], '%.4f') for i in range(3)]
            values += [(peak.get('length'), '%.4f'), (peak.get('intensity'), '%.3g'),
                       (peak.get('voxels'), '%d'), (peak.get('a3'), '%.2f'),
                       (peak.get('residual'), '%.4f')]
            for column, (value, fmt) in enumerate(values, start=1):
                text = '' if value is None else fmt % value
                table.setItem(row, column, NumericItem(text, -1e30 if value is None else value))
            table.setItem(row, len(values) + 1, QtWidgets.QTableWidgetItem(peak.get('ring', '')))
        table.resizeColumnsToContents()
        table.setSortingEnabled(True)
        self.main.viewerTab.peaksChanged()

    def showInViewer(self, row, _column):
        """Open the 3D viewer tab on the slice holding the peak of this row."""
        viewerTab = self.main.viewerTab
        if viewerTab.viewer is None:
            errorBox(self, APP_NAME, 'Build the 3D viewer first.')
            return
        self._readPeakTable()
        peak = self.peaks[self.peakTable.item(row, 0).data(QtCore.Qt.UserRole)]
        viewerTab.foundBox.setChecked(True)
        viewerTab.peaksChanged()
        viewerTab.showPeak(peak)
        self.main.tabs.setCurrentWidget(viewerTab)

    def _readPeakTable(self):
        """Carry the 'use' ticks back onto the peaks."""
        for row in range(self.peakTable.rowCount()):
            item = self.peakTable.item(row, 0)
            peak = self.peaks[item.data(QtCore.Qt.UserRole)]
            if item.checkState() != QtCore.Qt.Checked:
                peak['status'] = 'rejected'
            elif peak.get('hkl') is not None:
                peak['status'] = 'accepted'
            else:
                peak['status'] = 'new'

    def propagationVector(self):
        """The propagation vectors in use (Sample tab), as a list, or None."""
        return self.main.sampleTab.propagationVectors()

    def findPeaks(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        materials =[name for box, name in ((self.maskAl, 'aluminium'), (self.maskCu, 'copper'))
                     if box.isChecked()]
        try:
            with Busy(self.main, 'looking for peaks'):
                self.peaks, report = UB.findPeaks(ds, materials=materials,
                                                  sigmas=self.searchSigmas.value(),
                                                  propagation=self.propagationVector())
        except Exception:
            reportException(self, 'Peak search')
            return
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        lines = ['peak search: ' + report['message']]
        if self.main.sampleTab.ubApplied:
            count = UB.indexPeaks(ds[0].sample.UB, self.peaks, self.indexTolerance.value(),
                                  self.centring.currentText(), self.propagationVector())
            lines.append(self.indexedText(count))
        else:
            lines.append('not indexed: there is no UB yet. Press "Index without a seed", or apply a UB '
                         'from two reflections on the Sample tab.')
        self._fillPeakTable()
        self.report.setPlainText('\n'.join(lines))
        self.statusMessage.emit('%d peaks found' % len(self.peaks))

    def indexPeaks(self):
        ds = self.main.ds
        if ds is None or not self.peaks:
            errorBox(self, APP_NAME, 'Find peaks first.')
            return
        if not self.main.sampleTab.ubApplied:
            errorBox(self, APP_NAME, 'Indexing needs a UB: apply one from two reflections on the Sample tab, '
                     'or press "Index without a seed".')
            return
        differ = self.main.sampleTab.cellOnData()
        if differ:
            errorBox(self, APP_NAME, differ)
            return
        self._readPeakTable()
        count = UB.indexPeaks(ds[0].sample.UB, self.peaks, self.indexTolerance.value(),
                              self.centring.currentText(), self.propagationVector())
        self._fillPeakTable()
        self.report.setPlainText(self.indexedText(count))
        self.statusMessage.emit('%d peaks indexed' % count)

    def checkFriedel(self):
        """The Friedel pairs among the indexed peaks, one by one, and the sample
        height they give."""
        ds = self.main.ds
        if ds is None or not self.peaks:
            errorBox(self, APP_NAME, 'Find and index peaks first.')
            return
        self._readPeakTable()
        df = ds[0]
        used = [p for p in self.peaks if p.get('hkl') is not None and p.get('status') != 'rejected']
        try:
            found = UB.friedelOffset(used, k=float(df.Ki), beamFollowsSample=self.beamFollows.isChecked(),
                                     radius=float(df.radius), monochromatorDistance=float(df.monochromatorDistance))
        except Exception:
            reportException(self, 'Friedel pairs')
            return
        pairs = found['pairs']
        lines = ['Friedel pairs among the %d indexed lattice reflections: %d' % (
            sum(1 for p in used if not p.get('satellite')), len(pairs))]
        if not pairs:
            lines += ['', 'None. A pair needs h and -h in the data, which takes more than 180 degrees of A3',
                      '(these scans cover %.0f).' % (max(float(np.max(d.A3)) for d in ds) - min(float(np.min(d.A3)) for d in ds))]
        else:
            lines += ['', '   h   k   l      Qz(h)     Qz(-h)    half the sum   (1/AA)']
            for row in pairs:
                lines.append('  %3g %3g %3g   %+8.4f   %+8.4f   %+8.4f' % (tuple(row['hkl']) + (row['up'], row['down'], row['offset'])))
            lines += ['',
                      'mean shift      : %+.4f 1/AA, spread %.4f over the pairs' % (found['offset'], found['spread'])]
            if found['height'] is not None:
                error = abs(found['height'] / found['offset']) * found['spread'] / np.sqrt(len(pairs)) if found['offset'] else 0.0
                lines += ['sample height   : %+.2f +- %.2f mm on top of the %+.2f mm that is set  (%s)'
                          % (1e3 * found['height'], 1e3 * error, 1e3 * float(df.sampleOffsetZ),
                             'beam follows the sample' if self.beamFollows.isChecked() else 'beam on the centre'),
                          '',
                          'No orientation and no cell enter this. To apply it: tick "sample height" and Refine UB,',
                          'which should give the same within its error, or add it to the height on the Sample tab.']
        self.report.setPlainText('\n'.join(lines))
        self.statusMessage.emit('%d Friedel pairs' % len(pairs))

    def _refineK(self, ub):
        """Refine the propagation vectors on their satellites for a given UB.
        Returns (text for the field or None, lines for the report). The peaks
        are left indexed with the UB and the vectors as they were."""
        sample = self.main.sampleTab
        typed = sample.typedVectors()
        if not typed:
            return None, ['propagation vector  : none is set on the Sample tab, so there is nothing to refine']
        arms = sample.armsOf(typed)
        vectors = [arm for arm, _number, _sign in arms]
        free = [[UB.simpleFraction(float(c)) is None for c in typed[number]] for _arm, number, _sign in arms]
        tolerance, centring = self.indexTolerance.value(), self.centring.currentText()
        peaks = [dict(p) for p in self.peaks]
        UB.indexPeaks(ub, peaks, tolerance, centring, vectors)
        first = UB.refinePropagation(ub, peaks, vectors, free=free)
        if first['message']:
            return None, ['propagation vector  : not refined: ' + first['message']]
        UB.indexPeaks(ub, peaks, tolerance, centring, first['vectors'])
        found = UB.refinePropagation(ub, peaks, first['vectors'], free=free)
        lines, refined = [], []
        for number, old in enumerate(typed):
            # the arms of this vector, each brought back to the sign that was typed
            values, errors, used = [], [], 0
            for (arm, origin, sign), new, sigma, count, mask in zip(arms, found['vectors'], found['sigmas'],
                                                                   found['counts'], free):
                if origin != number or not count:
                    continue
                values.append([(sign * v if f else v) for v, f in zip(new, mask)])
                errors.append(sigma)
                used += count
            mask = np.array(free[[origin for _arm, origin, _sign in arms].index(number)])
            if not values or not mask.any():
                refined.append(list(old))
                lines.append('propagation vector  : (%s) kept: %s' % (
                    ' '.join('%.4g' % v for v in old),
                    'no satellite is indexed with it' if mask.any() else 'all its components are simple fractions'))
                continue
            values, errors = np.array(values, dtype=float), np.array(errors, dtype=float)
            new = np.where(mask, values.mean(axis=0), np.array(old, dtype=float))
            if len(values) > 1:
                # two arms: half their difference is the component, and their mean
                # is what the UB is off by along it, which cancels here
                error = np.where(mask, 0.5 * np.sqrt(np.nansum(errors ** 2, axis=0)), np.nan)
                apart = np.abs(values[0] - values[1])[mask].max()
            else:
                error, apart = np.where(mask, errors[0], np.nan), 0.0
            refined.append([float(v) for v in new])
            lines.append('propagation vector  : (%s)  ->  (%s)   %d satellites'
                         % (' '.join('%.4f' % v for v in old), ' '.join('%.4f' % v for v in new), used))
            lines.append('                      +- (%s)' % ' '.join('%.4f' % v if np.isfinite(v) else 'held' for v in error))
            if len(values) > 1 and apart > 0.01:
                lines.append('                      the two signs give values %.4f apart: the UB is off along that '
                             'direction; refine it with the cell' % apart)
        if found['rmsBefore'] is not None:
            lines.append('                      satellites from their positions: rms %.4f -> %.4f 1/AA'
                         % (first['rmsBefore'], found['rmsAfter']))

        def text(value, held):
            simple = UB.simpleFraction(value) if held else None
            if simple is None:
                return '%.4f' % value
            return '%d' % simple[0] if simple[1] == 1 else '%d/%d' % simple

        field = '; '.join(' '.join(text(v, UB.simpleFraction(float(o)) is not None) for v, o in zip(vector, old))
                          for vector, old in zip(refined, typed))
        return field, lines

    def refinePropagation(self):
        """The propagation vector refined with the UB in use; the field on the
        Sample tab and the indices of the peaks follow. What the tick box
        "propagation vector" of "also refine" does together with the UB."""
        ds = self.main.ds
        if ds is None or not self.peaks or not self.main.sampleTab.ubApplied:
            errorBox(self, APP_NAME, 'Refining a propagation vector needs peaks that are indexed: find peaks, '
                     'get a UB, and index with a starting value of the vector first.')
            return
        if not self.main.sampleTab.typedVectors():
            errorBox(self, APP_NAME, 'Type a starting value of the propagation vector on the Sample tab first, '
                     'e.g. "1/3 1/3 0.08".')
            return
        self._readPeakTable()
        ub = np.asarray(ds[0].sample.UB, dtype=float)
        try:
            field, lines = self._refineK(ub)
        except Exception:
            reportException(self, 'Refining the propagation vector')
            return
        if field is not None:
            self.propagation.setText(field)
        count = UB.indexPeaks(ub, self.peaks, self.indexTolerance.value(), self.centring.currentText(),
                              self.propagationVector())
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText('\n'.join(['propagation vector refined on the satellites'] + lines
                                           + [self.indexedText(count)]))
        self.statusMessage.emit('propagation vector refined')

    def autoIndex(self):
        """The orientation from the cell and the peaks, with no reflection named."""
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        if not self.peaks:
            self.findPeaks()
            if not self.peaks:
                return
        sample = self.main.sampleTab
        if sample.ubApplied and not confirmBox(
                self, APP_NAME, 'The UB in use is ' + (sample.ubSource or 'applied') + '.\n\nIndexing without a '
                'seed replaces it, possibly by another of the equivalent settings of the lattice.\n\nReplace it?'):
            return
        self._readPeakTable()
        cell = sample.unitCell()
        try:
            with Busy(self.main, 'indexing without a seed'):
                found = UB.autoIndex(cell, self.peaks, self.centring.currentText(), self.propagationVector(),
                                     tolerance=min(self.indexTolerance.value(), 0.05))
        except Exception:
            reportException(self, 'Indexing')
            return
        if not found['ok']:
            errorBox(self, APP_NAME, 'No orientation found for the cell %s (centring %s).\n\n%s'
                     % (' '.join('%g' % c for c in cell), self.centring.currentText(), found['message']))
            self.report.setPlainText('index without a seed: ' + found['message'])
            return
        try:
            if sample.p1Edit.text().strip() and sample.p2Edit.text().strip():
                p1, p2 = parseVector(sample.p1Edit.text()), parseVector(sample.p2Edit.text())
            else:
                p1, p2 = UB.planeVectors(found['ub'])
            UB.applyToDataSet(ds, {'ub': found['ub'], 'cell': cell}, p1, p2)
        except Exception:
            reportException(self, 'Applying the UB')
            return
        sample.ubApplied = True
        sample.ubSource = 'indexed without a seed: ' + found['message']
        sample.checkLines = []
        count = UB.indexPeaks(found['ub'], self.peaks, self.indexTolerance.value(),
                              self.centring.currentText(), self.propagationVector())
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText('\n'.join([
            'index without a seed: ' + found['message'],
            'built on (%g %g %g) and (%g %g %g); which of the equivalent settings of the lattice this is'
            % (tuple(found['pair'][0]) + tuple(found['pair'][1])),
            'is arbitrary. View along (%g %g %g) and (%g %g %g).' % (tuple(p1) + tuple(p2)),
            self.indexedText(count),
            '', 'Next: Refine UB, then look at the predicted peaks in the 3D viewer.']))
        sample.describe()
        self.statusMessage.emit('UB found without a seed: ' + found['message'])
        sample.ubChanged.emit()

    def refineUB(self):
        ds = self.main.ds
        if ds is None or not self.peaks:
            errorBox(self, APP_NAME, 'Find and index peaks first.')
            return
        self._readPeakTable()
        satellites = self.useSatellites.isChecked()
        used = [p for p in self.peaks if p.get('hkl') is not None and p.get('status') != 'rejected'
                and (satellites or not p.get('satellite'))]
        if len(used) < 2:
            errorBox(self, APP_NAME, 'A UB needs at least two indexed reflections; %d are ticked.'
                     % len(used))
            return
        differ = self.main.sampleTab.cellOnData()
        if differ:
            errorBox(self, APP_NAME, differ)
            return
        df = ds[0]
        k = float(df.Ki)
        cell = [float(c) for c in np.ravel(df.sample.unitCell)]
        try:
            with Busy(self.main, 'refining the UB'):
                seed = UB.residuals(df.sample.UB, [(p['hkl'], p['q']) for p in used])
                fit = UB.refine(cell, used, k, fitHeight=self.fitHeight.isChecked(),
                                fitCell=self.fitCell.isChecked(), fitZero=self.fitZero.isChecked(),
                                beamFollowsSample=self.beamFollows.isChecked(),
                                radius=float(df.radius),
                                monochromatorDistance=float(df.monochromatorDistance),
                                useSatellites=satellites, reducedHeight=float(df.sampleOffsetZ))
                friedel = UB.friedelOffset(used, k=k, beamFollowsSample=self.beamFollows.isChecked(),
                                           radius=float(df.radius),
                                           monochromatorDistance=float(df.monochromatorDistance))
        except Exception:
            reportException(self, 'UB refinement')
            return
        self.refined = fit
        self.applyRefinedButton.setEnabled(True)
        self._fillPeakTable()
        lines = self.describeFit(seed, fit, friedel, df)
        self.refinedK = None
        if self.fitK.isChecked():
            try:
                self.refinedK, more = self._refineK(np.asarray(fit['ub'], dtype=float))
                lines += [''] + more
                if self.refinedK:
                    lines.append('                      goes to the Sample tab with "Apply refined UB"')
            except Exception:
                reportException(self, 'Refining the propagation vector')
        self.report.setPlainText('\n'.join(lines))
        self.statusMessage.emit('UB refined from %d reflections, rms %.4f 1/AA'
                                % (fit['count'], fit['fit']['rms']))

    def describeFit(self, seed, fit, friedel, df):
        turned = fit['ub'] @ np.linalg.inv(np.asarray(df.sample.UB, dtype=float))
        # with a changed cell this is not a pure rotation; its polar part is the turn
        u, _s, vt = np.linalg.svd(turned)
        angle = np.degrees(np.arccos(np.clip((np.trace(u @ vt) - 1.0) / 2.0, -1.0, 1.0)))
        worst = fit['fit']['each'][fit['fit']['worst']]
        lines = ['reflections used     : %d   (%s lattice%s)' % (
                     fit['count'], fit['latticeSystem'],
                     ', %d of them satellites' % fit['satellites'] if fit.get('satellites') else ''),
                 'rms |Q - UB hkl|     : %.4f 1/AA with the current UB' % seed['rms'],
                 '                       %.4f 1/AA orientation only' % fit['fitRotationOnly']['rms'],
                 '                       %.4f 1/AA as refined' % fit['fit']['rms'],
                 'worst reflection     : (%g %g %g)  %.4f 1/AA' % (tuple(worst['hkl']) + (worst['gap'],)),
                 'turned from current  : %.3f deg' % angle]
        if fit['refused']:
            lines.append('sample height        : NOT FITTED -- ' + fit['refused'])
        elif fit['height'] is not None:
            lines.append('sample height        : %+.2f +- %.2f mm on top of the %+.2f mm set   (%s; height/tilt '
                         'correlation %.2f)'
                         % (1e3 * fit['height'], 1e3 * fit['heightSigma'], 1e3 * float(df.sampleOffsetZ),
                            'seen' if fit['heightSeen'] else 'not significant', fit['correlation']))
            lines.append('                       the orientation-only fit had turned the crystal '
                         '%.3f deg to absorb it' % fit['tiltAbsorbed'])
        if fit['zero'] is not None:
            lines.append('2theta zero          : %+.3f +- %.3f deg' % (fit['zero'], fit['zeroSigma']))
        if fit['cellSigma'] is not None:
            lines.append('cell                 : ' + '  '.join('%.4f' % c for c in fit['cell']))
            lines.append('   sigma (free ones) : ' + '  '.join('%.4f' % c for c in fit['cellSigma']))
        if friedel['offset'] is None:
            lines.append('Friedel pairs        : none measured, so the height has no independent check')
        else:
            lines.append('Friedel pairs        : %d, vertical shift %+.4f +- %.4f 1/AA -> height %+.2f mm'
                         % (len(friedel['pairs']), friedel['offset'], friedel['spread'],
                            1e3 * friedel['height']))
        for warning in fit['warnings']:
            lines.append('WARNING              : ' + warning)
        lines.append('')
        lines.append('Not applied yet.  "Apply refined UB" puts it on the loaded data.')
        return lines

    def applyRefined(self):
        ds = self.main.ds
        if ds is None or self.refined is None:
            return
        try:
            h1 = parseVector(self.main.sampleTab.hkl1Edit.text())
            h2 = parseVector(self.main.sampleTab.hkl2Edit.text())
            p1 = parseVector(self.main.sampleTab.p1Edit.text()) if self.main.sampleTab.p1Edit.text().strip() else h1
            p2 = parseVector(self.main.sampleTab.p2Edit.text()) if self.main.sampleTab.p2Edit.text().strip() else h2
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        try:
            with Busy(self.main, 'applying the refined UB'):
                UB.applyToDataSet(ds, self.refined, p1, p2)
        except Exception:
            reportException(self, 'Applying the UB')
            return
        self.main.sampleTab.setUnitCell(self.refined['cell'])
        self.main.sampleTab.ubApplied = True
        self.main.sampleTab.ubSource = ('refined from %d reflections (rms %.4f 1/AA)'
                                        % (self.refined['count'], self.refined['fit']['rms']))
        if self.refinedK:
            self.propagation.setText(self.refinedK)
        self.refinedK = None
        moved = self.refined.get('height') is not None or self.refined.get('zero') is not None
        if moved:
            self.main.sampleTab.height.setValue(1e3 * float(ds[0].sampleOffsetZ))
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self.main.sampleTab.describe()
        self.statusMessage.emit('refined UB applied')
        self.main.sampleTab.ubChanged.emit()
        if moved:
            # The geometry moved, so every position in the table is stale, and
            # refining them again would apply the same correction twice. An
            # empty table is no answer to "Apply": the peaks are found again
            # where they now are, and indexed with the UB just applied.
            self.findPeaks()
            self.report.setPlainText(
                'Refined UB applied together with a sample height or a 2theta zero. That moves every peak,\n'
                'so the peaks were found again in the new geometry and indexed with the new UB:\n\n'
                + self.report.toPlainText())
        elif self.peaks:
            self.indexPeaks()


# --------------------------------------------------------------------------- #
#  Integrate
# --------------------------------------------------------------------------- #

class IntegrateTab(QtWidgets.QWidget):
    """Integrated intensities of a list of reflections.

    With a UB applied DMCpy.Integration predicts where every reflection is in
    the scans, so all that is asked for here is which reflections, which
    method and how large a region. The table holds one row per reflection and
    file, or one per reflection when the files are merged, and the rocking
    curve of the selected row is drawn next to it. The results belong to the
    data and the UB they were made with and are dropped when either changes.
    """

    statusMessage = Signal(str)

    COLUMNS = ['H', 'K', 'L', 'file', 'I', 'sigma', 'I/sigma', 'F2', 'sigma F2', 'Lorentz',
               'A3', 'gamma', 'nu', 'flags', 'T (K)', 'field (T)', 'centre', 'width']
    METHODS = ('intArea', 'profile', 'box', 'adaptive', 'ellipsoid')

    def __init__(self, main):
        super(IntegrateTab, self).__init__()
        self.main = main
        self.results = []
        self.rows = []
        self.curves = []
        self.summary = []
        self.ub = None
        self.region = {}
        self._build()

    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)

        box = QtWidgets.QGroupBox('Integrated intensities')
        grid = QtWidgets.QGridLayout(box)
        self.fromPeaks = QtWidgets.QRadioButton('indexed peaks of the UB tab')
        self.fromPeaks.setToolTip('Every peak of the UB tab that has indices and is ticked "use",\n'
                                  'satellites included.')
        self.fromReach = QtWidgets.QRadioButton('every reflection the scans reach')
        self.fromReach.setToolTip('Every reflection the lattice allows that crosses the Ewald sphere\n'
                                  'on the detector within the scan of at least one file.  The\n'
                                  'centring is the one chosen on the UB tab.')
        self.fromTyped = QtWidgets.QRadioButton('typed')
        self.fromTyped.setToolTip('The reflections typed in the field to the right.')
        self.fromPeaks.setChecked(True)
        self.sourceGroup = QtWidgets.QButtonGroup(self)
        self.typedEdit = QtWidgets.QPlainTextEdit()
        self.typedEdit.setPlaceholderText('1 1 0; 0 0 6')
        self.typedEdit.setToolTip('One "h k l" per line, or several separated by semicolons.\n'
                                  'Fractions are allowed, e.g. "1/3 1/3 0": only Q matters.')
        self.typedEdit.setMaximumHeight(80)
        self.typedEdit.setEnabled(False)
        self.fromTyped.toggled.connect(self.typedEdit.setEnabled)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('reflections:'))
        for w in (self.fromPeaks, self.fromReach, self.fromTyped):
            self.sourceGroup.addButton(w)
            row.addWidget(w)
        row.addStretch(1)
        grid.addLayout(row, 0, 0)
        grid.addWidget(self.typedEdit, 0, 1, 4, 1)

        self.methodGroup = QtWidgets.QButtonGroup(self)
        self.methodButtons = {}
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('method:'))
        for name, tip in (
                ('box', 'A window in (A3, 2theta, z).  The background is linear in A3 and\n'
                        'comes from the two ends of the A3 window.'),
                ('ellipsoid', 'An ellipsoid in Q.  The background comes from the shell around it.'),
                ('profile', 'The rocking curve of the box, fitted with a Gaussian on a line.\n'
                            'The area of the Gaussian is the intensity, and a bad fit is\n'
                            'flagged.'),
                ('intArea', 'The same fit, used for its background only: the rocking curve is\n'
                            'integrated numerically and the fitted line subtracted.  This is\n'
                            'the int_area of pyzebra, and it does not need the peak to be a\n'
                            'Gaussian.'),
                ('adaptive', 'The box, with an A3 window as wide as the rocking curves are:\n'
                             'four times the width fitted to the strong reflections.  A\n'
                             'smaller error on the weak ones than the box of fixed size.')):
            w = QtWidgets.QRadioButton(name)
            w.setToolTip(tip)
            self.methodGroup.addButton(w)
            self.methodButtons[name] = w
            row.addWidget(w)
        row.addStretch(1)
        grid.addLayout(row, 1, 0)
        self.methodButtons['intArea'].setChecked(True)

        self.radial = spin(Integration.RADIAL, 0.001, 1.0, 0.01, 3, 70)
        self.radial.setToolTip('Radius of the region round a reflection in the horizontal plane,\n'
                               'along Q, in 1/AA.')
        self.transverse = spin(Integration.TRANSVERSE, 0.001, 1.0, 0.01, 3, 70)
        self.transverse.setToolTip('Radius in the horizontal plane across Q, in 1/AA.  This is the\n'
                                   'one a mosaic spread fills.')
        self.vertical = spin(Integration.VERTICAL, 0.001, 1.0, 0.01, 3, 70)
        self.vertical.setToolTip('Vertical radius of the region, in 1/AA.')
        self.shell = spin(Integration.SHELL, 1.05, 10.0, 0.1, 2, 70)
        self.shell.setToolTip('Outer edge of the background shell of the ellipsoid, in units of\n'
                              'the radii.  The box and the profile take no notice of it.')
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('region (1/AA):'))
        for text, w in (('radial', self.radial), ('transverse', self.transverse),
                        ('vertical', self.vertical), ('shell', self.shell)):
            row.addWidget(pair(text, w))
        self.solidAngleBox = QtWidgets.QCheckBox('solid angle')
        self.solidAngleBox.setToolTip('Weight every pixel by its solid angle, cos^3 of its elevation.\n'
                                      'The vanadium normalization takes the solid angle out together\n'
                                      'with the efficiency; this puts it back.  Nothing in the\n'
                                      'scattering plane, 2.3 % at the edge of the detector.')
        self.solidAngleBox.setChecked(True)
        row.addWidget(self.solidAngleBox)
        row.addStretch(1)
        grid.addLayout(row, 2, 0)

        self.mergeBox = QtWidgets.QCheckBox('merge files')
        self.mergeBox.setToolTip('One row per reflection: the mean over the files weighted by\n'
                                 '1/sigma^2.  A measurement cut by the scan or by the detector is\n'
                                 'left out whenever a complete one exists.')
        self.mergeBox.toggled.connect(self._fillTable)
        self.skipBox = QtWidgets.QCheckBox('skip flagged')
        self.skipBox.setChecked(True)
        self.skipBox.setToolTip('Leave the rows cut by the scan or by the detector, and those with\n'
                                'another reflection inside the region, out of an export.')
        self.integrateButton = QtWidgets.QPushButton('Integrate')
        self.integrateButton.clicked.connect(self.integrate)
        self.exportButton = QtWidgets.QPushButton('Export...')
        self.exportButton.setEnabled(False)
        self.exportButton.clicked.connect(self.export)
        # A series: the same reflections in every file, each file on its own,
        # against the temperature or the field of the file.
        self.seriesBox = QtWidgets.QCheckBox('series along')
        self.seriesBox.setToolTip('The same reflections at many temperatures or fields: every file is\n'
                                  'integrated on its own (never merged or stitched), and the result is\n'
                                  'plotted against the temperature or field of the file.  An order\n'
                                  'parameter, or a peak followed through a transition.')
        self.seriesAlong = QtWidgets.QComboBox()
        self.seriesAlong.addItems(['temperature', 'field', 'file'])
        self.seriesReference = QtWidgets.QComboBox()
        self.seriesReference.addItems(['reference: lowest', 'reference: highest', 'no reference'])
        self.seriesReference.setToolTip('profile, intArea and adaptive need to know where a peak is and how\n'
                                        'wide.  Where a reflection has become too weak to say, they take\n'
                                        'that from the same reflection in the reference file (lowest or\n'
                                        'highest temperature or field) instead of from the prediction.\n'
                                        'box and ellipsoid use a fixed region and do not need it.')
        self.seriesShow = QtWidgets.QComboBox()
        self.seriesShow.addItems(['plot I', 'plot F2', 'plot centre', 'plot width'])
        self.seriesShow.currentIndexChanged.connect(self._replot)
        self.allMethodsBox = QtWidgets.QCheckBox('all methods')
        self.allMethodsBox.setToolTip('Integrate the series with every method and plot them together for the\n'
                                      'selected reflection, to see what the choice of method does.  The\n'
                                      'table shows the method chosen above.  Five times the time.')
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.mergeBox)
        row.addWidget(self.skipBox)
        row.addSpacing(20)
        for w in (self.seriesBox, self.seriesAlong, self.seriesReference, self.seriesShow, self.allMethodsBox):
            row.addWidget(w)
        row.addStretch(1)
        grid.addLayout(row, 3, 0)
        self.isSeries = False
        self.seriesByMethod = {}
        self.scale = 1.0
        # the window of single reflections, and neighbours kept out of every window
        self.narrowBox = QtWidgets.QCheckBox('keep neighbours out')
        self.narrowBox.setChecked(True)
        self.narrowBox.setToolTip('Where another reflection of the list would fall inside the window (two\n'
                                  'satellites close together), draw the window in to just under half the\n'
                                  'distance, and take the background from the other side.  Such rows are\n'
                                  'marked "narrowed".  Not for the ellipsoid.')
        self.a3Half = spin(0.5, 0.01, 30.0, 0.05, 3, 80)
        self.a3Half.setToolTip('Half-width in A3 (degrees) of the peak window of the reflection that is\n'
                               'selected in the table, instead of the one the region gives.')
        self.a3SetButton = QtWidgets.QPushButton('set for selected')
        self.a3SetButton.setToolTip('Use this A3 half-width for the selected reflection (in every file) and\n'
                                    'integrate again.')
        self.a3SetButton.clicked.connect(self.setA3Width)
        self.a3ClearButton = QtWidgets.QPushButton('clear')
        self.a3ClearButton.setToolTip('Forget the A3 half-widths set for single reflections and integrate again.')
        self.a3ClearButton.clicked.connect(self.clearA3Widths)
        self.a3Widths = {}
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.narrowBox)
        row.addSpacing(20)
        row.addWidget(pair('A3 half-width (deg)', self.a3Half))
        row.addWidget(self.a3SetButton)
        row.addWidget(self.a3ClearButton)
        self.compareButton = QtWidgets.QPushButton('every method on selected')
        self.compareButton.setToolTip('Integrate the selected reflection with all five methods and list the\n'
                                      'results in the report, to see what the choice of method does.')
        self.compareButton.clicked.connect(self.compareMethods)
        row.addSpacing(20)
        row.addWidget(self.compareButton)
        self.regionBox = QtWidgets.QCheckBox('show the region')
        self.regionBox.setChecked(True)
        self.regionBox.setToolTip('Under the rocking curve of the selected reflection: the data round it\n'
                                  'with the region it was integrated over drawn in.  Left the detector at\n'
                                  'the peak, then the scan against A3 seen along the rows and along the\n'
                                  'columns of the region.  Solid: counted as peak; dashed: as background.\n'
                                  'Red crosses: other reflections predicted in the picture.')
        self.regionBox.toggled.connect(lambda _on: self._replot())
        row.addWidget(self.regionBox)
        self.helpButton = QtWidgets.QPushButton('?  what am I looking at')
        self.helpButton.setToolTip('What each method does, how to read the rocking curve and the three\n'
                                   'pictures under it, and what to change when it does not look right.')
        self.helpButton.clicked.connect(self.showHelp)
        row.addWidget(self.helpButton)
        row.addStretch(1)
        grid.addLayout(row, 4, 0)
        grid.addWidget(self.integrateButton, 0, 2)
        grid.addWidget(self.exportButton, 1, 2)
        grid.setColumnStretch(1, 1)
        outer.addWidget(box)

        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('I is the integrated intensity, F2 = I / Lorentz.  Select a row\n'
                              'to see its rocking curve.\n\n'
                              'Double-click a row to see that reflection in the 3D viewer, if\n'
                              'one is open.')
        self.table.cellDoubleClicked.connect(self.showInViewer)
        self.table.itemSelectionChanged.connect(self._replot)
        self.canvas = Canvas(self, 5.0, 3.5)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        # the table needs the whole width; the curve and the report share the rest
        below = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        below.addWidget(self.canvas)
        below.addWidget(self.report)
        below.setSizes([950, 450])
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(below)
        # the curve with the three pictures of the region under it needs the height
        split.setSizes([230, 500])
        outer.addWidget(split, 1)

    def clearResults(self):
        """New files or another UB: the results belonged to the old ones."""
        self.results = []
        self.summary = []
        self.report.clear()
        self._fillTable()

    def method(self):
        return [name for name, w in self.methodButtons.items() if w.isChecked()][0]

    def reflections(self):
        """The hkl asked for, each of them once; None after a complaint."""
        if self.fromTyped.isChecked():
            hkls = []
            for line in self.typedEdit.toPlainText().replace(';', '\n').splitlines():
                parts = line.replace(',', ' ').split()
                if not parts:
                    continue
                try:
                    hkl = [float(Fraction(part)) for part in parts]
                except (ValueError, ZeroDivisionError):
                    hkl = []
                if len(hkl) != 3:
                    errorBox(self, APP_NAME, 'A reflection needs three numbers, e.g. "1 1 0" or '
                             '"1/3 1/3 0"; got "%s".' % line.strip())
                    return None
                hkls.append(hkl)
        elif self.fromReach.isChecked():
            ds = self.main.ds
            with Busy(self.main, 'listing the reflections the scans reach'):
                hkls = Integration.visibleReflections(ds, ds[0].sample.UB,
                                                      self.main.ubTab.centring.currentText(),
                                                      self.main.ubTab.propagationVector())
        else:
            self.main.ubTab._readPeakTable()
            hkls = [p['hkl'] for p in self.main.ubTab.peaks
                    if p.get('hkl') is not None and p.get('status') != 'rejected']
        once = []
        for hkl in hkls:
            hkl = [float(v) for v in hkl]
            if not any(np.allclose(hkl, other, atol=1e-4) for other in once):
                once.append(hkl)
        return once

    def integrate(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        if not self.main.sampleTab.ubApplied:
            errorBox(self, APP_NAME, 'Integration needs a UB: apply one on the Sample tab first.')
            return
        try:
            hkls = self.reflections()
        except Exception:
            reportException(self, 'Listing the reflections')
            return
        if hkls is None:
            return
        if not hkls:
            errorBox(self, APP_NAME, 'There are no reflections to integrate: find and index peaks on '
                     'the UB tab, or choose another list.')
            return
        ub = np.array(ds[0].sample.UB, dtype=float)
        method = self.method()
        region = {'radial': self.radial.value(), 'transverse': self.transverse.value(),
                  'vertical': self.vertical.value(), 'solidAngle': self.solidAngleBox.isChecked(),
                  'narrow': self.narrowBox.isChecked(), 'a3Widths': dict(self.a3Widths) or None}
        started = datetime.datetime.now()
        isSeries = self.seriesBox.isChecked()
        byMethod = {}
        try:
            with Busy(self.main, 'integrating %d reflections' % len(hkls)):
                if isSeries:
                    reference = {0: 'lowest', 1: 'highest', 2: None}[self.seriesReference.currentIndex()]
                    for name in (self.METHODS if self.allMethodsBox.isChecked() else (method,)):
                        byMethod[name] = Integration.series(
                            ds, ub, hkls, parameter=self.seriesAlong.currentText(), method=name,
                            reference=reference, shell=self.shell.value(),
                            centring=self.main.ubTab.centring.currentText(), **region)
                    results = byMethod[method]
                else:
                    results = Integration.integrate(ds, ub, hkls, method=method, shell=self.shell.value(),
                                                    centring=self.main.ubTab.centring.currentText(), **region)
                    for result in results:
                        index = result.get('fileIndex')
                        if index is not None and not result.get('stitched') and 0 <= index < len(ds):
                            result['temperature'] = Integration.parameterOf(ds[index], 'temperature')
                            result['field'] = Integration.parameterOf(ds[index], 'field')
                # why the others are not there
                done = set(tuple(np.round(r['hkl'], 4)) for r in results)
                missing = [0, 0, 0]
                for hkl in hkls:
                    if tuple(np.round(hkl, 4)) in done:
                        continue
                    seen = [Integration.predictReflection(df, ub, hkl) for df in ds]
                    missing[2 if any(s['inScan'] for s in seen)
                            else 1 if any(s['reachable'] for s in seen) else 0] += 1
        except Exception:
            reportException(self, 'Integration')
            return
        elapsed = (datetime.datetime.now() - started).total_seconds()
        # counts per monitor of N: intensity and error alike
        self.scale = float(self.main.sampleTab.monitorScale.value())
        for rows in ([results] if not byMethod else list(byMethod.values())):
            for row in rows:
                for name in ('intensity', 'sigma', 'F2', 'sigmaF2', 'background', 'slope'):
                    if row.get(name) is not None:
                        row[name] = row[name] * self.scale
        self.results, self.ub, self.region = results, ub, region
        self.hkls = [list(h) for h in hkls]
        self.isSeries, self.seriesByMethod = isSeries, byMethod
        source = self.sourceGroup.checkedButton().text()
        count = dict((name, sum(1 for r in results if name in Integration.flags(r)))
                     for name in ('edgeA3', 'edgeDetector', 'masked', 'onRing', 'neighbour', 'badFit'))
        narrowed = sum(1 for r in results if r.get('narrowed'))
        self.summary = [
            'intensities           : counts per monitor of %g' % self.scale,
            'window drawn in       : %d   (a neighbour kept out; %d set by hand)' % (narrowed, len(self.a3Widths)),
            'reflections asked for : %d   (%s)' % (len(hkls), source),
            'integrated            : %d   (%s; %d results in %d files)' % (len(done), method, len(results), len(ds)),
            'not reachable         : %d   (at this wavelength)' % missing[0],
            'outside the scans     : %d' % missing[1],
            'off the detector      : %d' % missing[2],
            'without a measurement : %d   (every pixel masked, or a fit that failed)'
            % sum(1 for r in results if not np.isfinite(r['intensity'])),
            'cut by the scan       : %d   (edgeA3)' % count['edgeA3'],
            'cut by the detector   : %d   (edgeDetector)' % count['edgeDetector'],
            'partly masked         : %d   (masked)' % count['masked'],
            'on a powder line      : %d   (onRing)' % count['onRing'],
            'neighbour in region   : %d   (neighbour)' % count['neighbour'],
            'time                  : %.2f s' % elapsed]
        if method in ('profile', 'intArea'):
            self.summary.insert(-1, 'bad fit               : %d   (badFit)' % count['badFit'])
        if isSeries:
            values = sorted(set(round(r['x'], 4) for r in results if np.isfinite(r['x'])))
            taken = sum(1 for r in results if r.get('fromReference'))
            self.summary[1:1] = [
                'series along          : %s, %d values from %s to %s' % (
                    self.seriesAlong.currentText(), len(values),
                    '%g' % values[0] if values else '-', '%g' % values[-1] if values else '-'),
                'reference             : %s' % (os.path.basename(str(results[0].get('referenceFile') or ''))
                                                or 'none' if results else 'none'),
                'centre from reference : %d results (the peak could not be located there)' % taken]
            if len(values) < len(ds):
                self.summary.insert(2, '   NOTE: %d files share a %s; they are plotted at the same place'
                                    % (len(ds) - len(values), self.seriesAlong.currentText()))
        self.report.setPlainText('\n'.join(self.summary))
        self._fillTable()
        self.statusMessage.emit('%d of %d reflections integrated' % (len(done), len(hkls)))

    def _rows(self):
        """What the table shows: the results as they are, or merged over the
        files. A merged row carries the flags of the results behind it."""
        if self.isSeries:
            # a series is never merged: its point is what differs between the files
            same = {}
            for r in self.results:
                same.setdefault(tuple(np.round(r['hkl'], 4)), []).append(r)
            return [dict(r, behind=same[tuple(np.round(r['hkl'], 4))]) for r in self.results]
        if not self.mergeBox.isChecked():
            return [dict(r, behind=[r]) for r in self.results]
        rows = []
        for row in Integration.merge(self.results):
            key = tuple(np.round(row['hkl'], 4))
            behind = [r for r in self.results
                      if tuple(np.round(r['hkl'], 4)) == key and r['file'] in row['files']]
            row = dict(row, behind=behind, q=behind[0]['q'],
                       file=row['files'][0] if row['count'] == 1 else '%d files' % row['count'],
                       edgeA3=any(r['edgeA3'] for r in behind),
                       edgeDetector=any(r['edgeDetector'] for r in behind),
                       masked=max(r['masked'] for r in behind),
                       onRing=([r['onRing'] for r in behind if r['onRing']] + [''])[0],
                       neighbour=([r['neighbour'] for r in behind if r['neighbour'] is not None] + [None])[0],
                       badFit=any(r['badFit'] for r in behind) or None)
            for name in ('a3', 'gamma', 'nu'):
                row[name] = behind[0][name] if len(behind) == 1 else None
            rows.append(row)
        return rows

    def _flagText(self, row):
        names = Integration.flags(row) + (['narrowed'] if row.get('narrowed') else [])
        if len(row['behind']) > 1:
            names.append('chi2 between files %.2f' % row['chi2'])
        elif row['behind'][0].get('chi2') is not None:
            names.append('chi2 %.2f' % row['behind'][0]['chi2'])
        return ', '.join(names)

    def _fillTable(self, *_):
        self.rows = self._rows()
        table = self.table
        table.blockSignals(True)
        table.setSortingEnabled(False)
        table.clearSelection()
        table.setRowCount(len(self.rows))
        for index, row in enumerate(self.rows):
            whole = all(abs(v - round(v)) < 1e-4 for v in row['hkl'])
            values = [(int(round(v)) if whole else v, '%d' if whole else '%.3f') for v in row['hkl']]
            values.append((row['file'], None))
            good = np.isfinite(row['sigma']) and row['sigma'] > 0
            values += [(row['intensity'], '%.5g'), (row['sigma'], '%.5g'),
                       (row['intensity'] / row['sigma'] if good else None, '%.1f'),
                       (row['F2'], '%.5g'), (row['sigmaF2'], '%.5g'), (row['lorentz'], '%.3f'),
                       (row['a3'], '%.2f'), (row['gamma'], '%.2f'), (row['nu'], '%.2f'),
                       (self._flagText(row), None)]
            for name, fmt in (('temperature', '%.3f'), ('field', '%.3f'), ('centre', '%.3f'), ('width', '%.3f')):
                value = row.get(name)
                values.append((None if value is None or not np.isfinite(value) else value, fmt))
            for column, (value, fmt) in enumerate(values):
                if fmt is None:
                    item = QtWidgets.QTableWidgetItem(value)
                else:
                    item = NumericItem('' if value is None else fmt % value, -1e30 if value is None else value)
                table.setItem(index, column, item)
            table.item(index, 0).setData(QtCore.Qt.UserRole, index)
        table.resizeColumnsToContents()
        table.setSortingEnabled(True)
        table.blockSignals(False)
        self.exportButton.setEnabled(bool(self.rows))
        if self.rows:
            table.selectRow(0)
        else:
            self._replot()

    def _selected(self):
        """The row of self.rows that is selected in the table, or None."""
        chosen = self.table.selectionModel().selectedRows()
        if not chosen or self.table.item(chosen[0].row(), 0) is None:
            return None
        return self.rows[self.table.item(chosen[0].row(), 0).data(QtCore.Qt.UserRole)]

    def _replot(self):
        """The rocking curve of the selected row, one per file behind it."""
        self.canvas.clear()
        self._layout(True)
        self.curves = []
        row = self._selected()
        ds = self.main.ds
        if row is None or ds is None:
            self.canvas.draw()
            return
        try:
            for result in row['behind']:
                scan = result.get('source') or ds[result['fileIndex']]
                curve = Integration.rockingCurve(
                    scan, self.ub, result['hkl'], details=True,
                    **dict((name, self.region[name]) for name in ('radial', 'transverse', 'vertical', 'solidAngle')))
                if curve is not None:
                    a3, profile, sigma, window = curve
                    if result.get('a3HalfWidth'):
                        # the window that was used: drawn in at a neighbour, or set by hand
                        window = dict(window, half=result['a3HalfWidth'])
                    self.curves.append((result, a3, profile * self.scale, sigma * self.scale, window))
        except Exception:
            reportException(self, 'Rocking curve')
            self.curves = []
            self.canvas.draw()
            return
        if self.isSeries:
            self._plotSeries(row)
            return
        views = None
        if len(self.curves) == 1 and self.regionBox.isChecked():
            try:
                result = self.curves[0][0]
                views = Integration.regionImages(result.get('source') or ds[result['fileIndex']], result,
                                                 solidAngle=self.region['solidAngle'])
            except Exception:
                reportException(self, 'Region of the reflection')
        # four axes laid out by the constrained layout take most of a second
        # to draw; with fixed places they take a fifth of one
        if views is None:
            ax = self.canvas.figure.add_subplot(111)
        else:
            self._layout(False)
            grid = self.canvas.figure.add_gridspec(2, 3, height_ratios=[1.2, 1.0], hspace=0.5, wspace=0.34,
                                                   left=0.075, right=0.985, top=0.975, bottom=0.11)
            ax = self.canvas.figure.add_subplot(grid[0, :])
            self._drawRegion([self.canvas.figure.add_subplot(grid[1, i]) for i in range(3)], views)
        notes = []
        for index, (result, a3, profile, sigma, window) in enumerate(self.curves):
            notes.append(self._drawAnatomy(ax, result, (a3, profile, sigma, window), 'C%d' % (index % 10),
                                           alone=len(self.curves) == 1))
        ax.set_xlabel('A3 (deg)')
        ax.set_ylabel('counts per monitor of %g' % self.scale, **({} if views is None else {'fontsize': 8}))
        if self.curves:
            ax.legend(title='(%s)' % ' '.join('%g' % round(v, 3) for v in row['hkl']), fontsize=7, loc='upper right')
            ax.text(0.015, 0.98, '\n\n'.join(notes), transform=ax.transAxes, va='top', ha='left', fontsize=7,
                    family='monospace', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='0.7'))
        self.canvas.draw()

    def _layout(self, automatic):
        """The figure lays itself out, or keeps the places it is given."""
        figure = self.canvas.figure
        try:
            figure.set_layout_engine('constrained' if automatic else 'none')
        except AttributeError:                                 # matplotlib < 3.6
            figure.set_constrained_layout(bool(automatic))

    #: what the help button of the tab says
    HELP = """
<h3>What the five methods do</h3>
<p>Every method cuts a block of the scan out round the predicted position of a reflection:
some A3 steps, some detector rows, some detector columns. The size of the block comes from the
three radii (1/&Aring;) above the table.</p>
<p><b>box, adaptive, profile and intArea use the same rows and columns</b>, so their picture of
the detector is the same. They differ only in what they do along A3, which is what the rocking
curve (top) and the two pictures against A3 show.</p>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>method</th><th>along A3</th><th>in the rocking curve</th><th>in the A3 pictures</th></tr>
<tr><td><b>box</b></td><td>the steps in the middle are the peak, the steps at the two ends give a
straight background line; intensity = peak steps minus that line</td><td>circles = peak, squares =
background, shaded = what was summed</td><td>solid = peak steps, dashed = with the background
ends</td></tr>
<tr><td><b>adaptive</b></td><td>as box, but the peak part is only four rocking-curve widths wide
(width from the strong reflections), and centred where the peak is</td><td>as box, with a narrower
window</td><td>the solid outline is narrower than for box</td></tr>
<tr><td><b>profile</b></td><td>a Gaussian on a straight line is fitted to all steps; intensity =
area of the Gaussian (pyzebra: fit_area)</td><td>black curve = the fit. If it misses the points,
do not trust the number</td><td>one solid outline: every step is fitted</td></tr>
<tr><td><b>intArea</b></td><td>the same fit, but only its straight line is used; intensity = all
steps summed above that line (pyzebra: int_area)</td><td>shaded = what was summed</td><td>one solid
outline</td></tr>
<tr><td><b>ellipsoid</b></td><td>not a block: all pixel-steps inside an ellipsoid in Q, minus the
average of a shell round it. No rocking curve is used</td><td>shown for orientation only (the box
of the same radii)</td><td>solid = ellipsoid, dashed = outside of the shell; here the detector
picture differs too</td></tr>
</table>
<h3>The three pictures</h3>
<ul>
<li><b>detector at the peak</b>: the detector (2&theta; across, height up), summed over the A3
steps of the peak. Is the whole spot inside the outline? Is it cut by the edge of the detector?</li>
<li><b>summed over its rows</b>: A3 across, 2&theta; up. A reflection is a short streak. A powder
ring is a horizontal band (same 2&theta; at every A3).</li>
<li><b>summed over its columns</b>: A3 across, height up.</li>
</ul>
<p>Red cross with indices: another reflection predicted there. The colours are on a square-root
scale so that weak things show.</p>
<h3>Good and bad</h3>
<ul>
<li>Good: the whole spot inside the solid line in all three pictures, nothing else inside it, and
the dashed part flat.</li>
<li>Spot cut by the outline: make the radius larger (radial and transverse: 2&theta; and A3;
vertical: height).</li>
<li>A neighbour or a ring inside: make the radius smaller, tick <i>keep neighbours out</i>, or set
an A3 half-width for this reflection.</li>
<li>Background not flat, or taken on a neighbour: the box and adaptive numbers are off; look at
intArea or set the A3 half-width.</li>
<li>Peak not Gaussian (the black curve misses the points): do not use profile.</li>
</ul>
<p><b>every method on selected</b> lists the selected reflection with all five methods. Where they
agree within their errors the choice does not matter.</p>
"""

    def showHelp(self):
        """A window, not a dialog: it stays open next to the pictures."""
        if getattr(self, 'helpWindow', None) is None:
            window = QtWidgets.QDialog(self)
            window.setWindowTitle('Integration: the methods and the pictures')
            text = QtWidgets.QTextBrowser(window)
            text.setHtml(self.HELP)
            layout = QtWidgets.QVBoxLayout(window)
            layout.addWidget(text)
            window.resize(760, 720)
            self.helpWindow = window
        self.helpWindow.show()
        self.helpWindow.raise_()

    def _drawRegion(self, axes, views):
        """The three pictures of `Integration.regionImages`: the data round
        the reflection with the region it was integrated over."""
        from matplotlib.colors import PowerNorm
        panels = (('detector', 'twoTheta', 'height', 'detector at the peak'),
                  ('a3TwoTheta', 'a3', 'twoTheta', 'summed over its rows'),
                  ('a3Height', 'a3', 'height', 'summed over its columns'))
        names = {'a3': 'A3 (deg)', 'twoTheta': '|2theta| (deg)', 'height': 'height on detector (mm)'}
        for ax, (name, across, along, title) in zip(axes, panels):
            image = np.asarray(views[name], dtype=float) * self.scale
            if name != 'detector':
                image = image.T
            x, y = np.asarray(views[across]), np.asarray(views[along])
            # the square root of the scale: the background and what is in it
            # are to be seen next to the peak
            low, top = np.nanmin(image), np.nanmax(image)
            dx, dy = (x[-1] - x[0]) / max(len(x) - 1, 1), (y[-1] - y[0]) / max(len(y) - 1, 1)
            ax.imshow(image, origin='lower', aspect='auto', interpolation='nearest', cmap='viridis',
                      extent=(x[0] - 0.5 * dx, x[-1] + 0.5 * dx, y[0] - 0.5 * dy, y[-1] + 0.5 * dy),
                      norm=PowerNorm(0.5, vmin=low, vmax=top if top > low else low + 1.0))
            xs, ys = sorted([x.min(), x.max()]), sorted([y.min(), y.max()])
            for px, py, kind in views['outlines'][name]:
                ax.plot(px, py, color='w', lw=1.3 if kind == 'peak' else 0.9,
                        ls='-' if kind == 'peak' else '--')
            for other in views['nearby']:
                # only those that are in the picture: within the region along
                # the direction it is summed over
                if not other['inside'][name] or \
                        not (xs[0] <= other[across] <= xs[1] and ys[0] <= other[along] <= ys[1]):
                    continue
                ax.plot(other[across], other[along], 'x', ms=6, mew=1.4, color='r')
                ax.annotate(' '.join('%g' % round(v, 3) for v in other['hkl']), (other[across], other[along]),
                            xytext=(3, 3), textcoords='offset points', fontsize=6, color='r', clip_on=True,
                            annotation_clip=True)
            ax.set_xlim(xs[0] - 0.5 * abs(dx), xs[1] + 0.5 * abs(dx))
            ax.set_ylim(ys[0] - 0.5 * abs(dy), ys[1] + 0.5 * abs(dy))
            ax.minorticks_off()
            ax.set_xlabel(names[across], fontsize=8)
            ax.set_ylabel(names[along], fontsize=8)
            ax.tick_params(labelsize=7, color='w')
            ax.set_title(title + ('' if views['exact'] else ' (outline approximate)'), fontsize=8)

    #: what each method does with the rocking curve, in a line
    WHAT = {'box': 'sum of the peak points minus the line through the background points',
            'adaptive': 'as box, the window four widths of the strong reflections wide',
            'profile': 'area of the Gaussian fitted on a line (the fit_area of pyzebra)',
            'intArea': 'points summed minus the line of that fit (the int_area of pyzebra)',
            'ellipsoid': 'sum inside an ellipsoid in Q minus a shell round it; shown: the box of the same radii'}

    def _drawAnatomy(self, ax, result, fallback, colour, alone=True):
        """Draw how one result was arrived at, and return the lines that say
        it: the points that count as peak and those that count as background,
        the line that was subtracted, and what was summed (shaded) or the
        curve that was fitted (black). The curve is the one the integration
        used, pixel for pixel; for the ellipsoid, which does not work on a
        rocking curve, it is that of the box of the same radii."""
        method = result.get('method', '')
        curve = result.get('curve')
        if curve is None:
            a3, y, sigma, window = fallback
            used = np.asarray(window['used'], dtype=float)
            predicted, half, blocked = window['a3'], window['half'], []
        else:
            a3, used = np.asarray(curve['a3'], dtype=float), np.asarray(curve['used'], dtype=float)
            y, sigma = np.asarray(curve['y']) * self.scale, np.asarray(curve['sigma']) * self.scale
            predicted, half, blocked = curve['predicted'], curve['half'], curve['blocked']
        pixels = float(used.max()) if used.size and used.max() > 0 else 1.0
        have = used > 0
        full = np.where(have, y * pixels / np.where(have, used, 1.0), np.nan)
        error = np.where(have, sigma * pixels / np.where(have, used, 1.0), np.nan)
        # the window of the peak: where it was put and how wide it came out
        middle = result['centre'] if method == 'adaptive' and result.get('centre') is not None else predicted
        half = result.get('window') or result.get('a3HalfWidth') or half
        inPeak = have & (np.abs(a3 - middle) <= half)
        label = os.path.basename(str(result.get('file', ''))) or method
        ax.errorbar(a3[inPeak], full[inPeak], yerr=error[inPeak], fmt='o', ms=4.5, mfc='white', color=colour,
                    elinewidth=0.7, capsize=1.5, label=label + ': peak', zorder=4)
        ax.errorbar(a3[have & ~inPeak], full[have & ~inPeak], yerr=error[have & ~inPeak], fmt='s', ms=3.5,
                    color='0.45', elinewidth=0.6, capsize=1.2, label='background', zorder=3)
        ax.plot(a3[have], full[have], '-', color=colour, lw=0.6, alpha=0.5, zorder=2)
        if (~have).any() and blocked:
            # taken out because a neighbouring reflection is on that side
            ax.plot(a3[~have], np.zeros((~have).sum()), 'x', color='0.6', ms=4, label='left out (neighbour)')
        for side in (-1.0, 1.0):
            ax.axvline(middle + side * half, color=colour, ls=':', lw=0.7)
        ax.axvline(predicted, color=colour, ls='--', lw=0.6)
        says = ['%s: %s' % (method, self.WHAT.get(method, ''))]
        if method != 'ellipsoid' and result.get('background') is not None and np.isfinite(result['background']):
            origin = result.get('lineOrigin', predicted)
            line = (result['background'] + result.get('slope', 0.0) * (a3 - origin)) * pixels
            ax.plot(a3, line, '--', color='0.3', lw=0.9, label='background line', zorder=3)
            if method in ('box', 'adaptive'):
                ax.fill_between(a3, line, np.where(inPeak, full, np.nan), where=inPeak, color=colour, alpha=0.22,
                                label='summed', zorder=1)
            elif method == 'intArea':
                ax.fill_between(a3, line, np.where(have, full, np.nan), where=have, color=colour, alpha=0.22,
                                label='summed', zorder=1)
            if result.get('centre') is not None and result.get('width') and method in ('profile', 'intArea'):
                x = np.linspace(a3.min(), a3.max(), 300)
                base = (result['background'] + result.get('slope', 0.0) * (x - origin)) * pixels
                if method == 'profile' and np.isfinite(result['intensity']):
                    bell = np.rad2deg(result['intensity']) / (result['width'] * np.sqrt(2.0 * np.pi)) \
                        * np.exp(-0.5 * ((x - result['centre']) / result['width']) ** 2)
                    ax.plot(x, base + bell, '-', color='k', lw=1.1, label='fitted', zorder=5)
                    ax.fill_between(x, base, base + bell, color=colour, alpha=0.18, zorder=1)
                ax.axvline(result['centre'], color='k', ls='-.', lw=0.5)
        good = np.isfinite(result['sigma']) and result['sigma'] > 0
        says.append('I = %.5g +- %.2g%s' % (result['intensity'], result['sigma'],
                                            '   (I/sigma %.1f)' % (result['intensity'] / result['sigma']) if good else ''))
        says.append('window +-%.2f deg about %.2f; %d points peak, %d background'
                    % (half, middle, int(inPeak.sum()), int((have & ~inPeak).sum())))
        if result.get('background') is not None and np.isfinite(result['background']):
            says.append('background %.3g per pixel and step%s' % (
                result['background'], ', slope %.2g per deg' % result['slope'] if result.get('slope') else ''))
        if result.get('centre') is not None and result.get('width') and method in ('profile', 'intArea'):
            says.append('fit: centre %.3f, width %.3f deg%s%s' % (
                result['centre'], result['width'],
                ', chi2 %.1f' % result['chi2'] if result.get('chi2') is not None else '',
                '; centre and width HELD (no peak to locate)' if result.get('constrained') else ''))
        extra = Integration.flags(result) + (['narrowed'] if result.get('narrowed') else [])
        if extra:
            says.append('flags: ' + ', '.join(extra))
        if method == 'profile' and result.get('badFit') and (result.get('chi2') or 0.0) > Integration.CHI2_LIMIT:
            says.append('badFit: chi2 > %g, the peak is not a Gaussian (see the black curve\n'
                        'against the points); its area leaves out the tails. intArea sums the points.'
                        % Integration.CHI2_LIMIT)
        return '\n'.join(says)

    def compareMethods(self):
        """The selected reflection integrated with every method, side by side
        in the report: what the choice of method does to this one number."""
        row = self._selected()
        ds = self.main.ds
        if row is None or ds is None or not self.results:
            errorBox(self, APP_NAME, 'Integrate, and select a reflection in the table, first.')
            return
        lines = ['', 'every method on (%s):' % ' '.join('%g' % round(v, 3) for v in row['hkl']),
                 '  method      file                         I          sigma     I/sigma   flags']
        try:
            with Busy(self.main, 'integrating with every method'):
                # with the whole list, as the table was made: the others are what a
                # window is drawn in against, and where a held fit takes its width from
                wanted = Integration._key(row['hkl'])
                for method in self.METHODS:
                    for result in Integration.integrate(ds, self.ub, getattr(self, 'hkls', [row['hkl']]),
                                                        method=method, shell=self.shell.value(),
                                                        centring=self.main.ubTab.centring.currentText(),
                                                        stitch=False, **self.region):
                        if Integration._key(result['hkl']) != wanted:
                            continue
                        value, sigma = result['intensity'] * self.scale, result['sigma'] * self.scale
                        good = np.isfinite(sigma) and sigma > 0
                        lines.append('  %-10s  %-24s %10.5g  %9.2g  %8s   %s' % (
                            method, os.path.basename(str(result.get('file', '')))[:24], value, sigma,
                            '%.1f' % (value / sigma) if good else '-',
                            ', '.join(Integration.flags(result) + (['narrowed'] if result.get('narrowed') else [])) or '-'))
        except Exception:
            reportException(self, 'Comparing the methods')
            return
        self.report.setPlainText(self.report.toPlainText().split('\n\nevery method on (')[0] + '\n' + '\n'.join(lines))

    def setA3Width(self):
        """The A3 half-width of the selected reflection, set by hand."""
        row = self._selected()
        if row is None:
            errorBox(self, APP_NAME, 'Select a reflection in the table first.')
            return
        self.a3Widths[Integration._key(row['hkl'])] = float(self.a3Half.value())
        self.integrate()

    def clearA3Widths(self):
        if self.a3Widths:
            self.a3Widths = {}
            if self.results:
                self.integrate()

    def _plotSeries(self, row):
        """Left: the rocking curves of the selected reflection in every file,
        coloured along the series. Right: what was asked for against the
        temperature or field, for the method of the table or for all."""
        from matplotlib import cm
        figure = self.canvas.figure
        left, right = figure.add_subplot(121), figure.add_subplot(122)
        values = [result['x'] for result, _a, _p, _s, _w in self.curves]
        finite = [v for v in values if np.isfinite(v)]
        low, high = (min(finite), max(finite)) if finite else (0.0, 1.0)
        along = self.seriesAlong.currentText()
        unit = {'temperature': 'K', 'field': 'T'}.get(along, '')
        for result, a3, profile, sigma, window in self.curves:
            shade = cm.coolwarm(0.5 if high == low or not np.isfinite(result['x']) else (result['x'] - low) / (high - low))
            chosen = result is row or (result['fileIndex'] == row.get('fileIndex'))
            left.errorbar(a3, profile, yerr=sigma, fmt='o-', ms=2.5 if not chosen else 4.0, mfc='white', color=shade,
                          elinewidth=0.5, lw=0.8 if not chosen else 1.8, zorder=3 if chosen else 2,
                          label='%g %s' % (result['x'], unit) if len(self.curves) <= 8 or chosen else None)
        left.set_xlabel('A3 (deg)')
        left.set_ylabel('counts per monitor of %g' % self.scale)
        name = '(%s)' % ' '.join('%g' % round(v, 3) for v in row['hkl'])
        left.legend(title=name, fontsize=7)
        quantity, error = {0: ('intensity', 'sigma'), 1: ('F2', 'sigmaF2'), 2: ('centre', None),
                           3: ('width', None)}[self.seriesShow.currentIndex()]
        key = Integration._key(row['hkl'])
        for index, (method, results) in enumerate(sorted(self.seriesByMethod.items(),
                                                         key=lambda item: item[0] != self.results[0]['method'])):
            curve = Integration.seriesCurves(results).get(key)
            if curve is None:
                continue
            y = np.array(curve[quantity], dtype=float)
            if not np.isfinite(y).any():
                continue
            right.errorbar(curve['x'], y, yerr=None if error is None else curve[error], fmt='o-', ms=4.0,
                           mfc='white', color='C%d' % index, elinewidth=0.8, capsize=2.0, label=method)
        if quantity in ('intensity', 'F2'):
            right.axhline(0.0, color='0.6', lw=0.6)
        if np.isfinite(row.get('x', np.nan)):
            right.axvline(row['x'], color='0.6', ls=':', lw=0.8)
        right.set_xlabel('%s%s' % (along, ' (%s)' % unit if unit else ''))
        right.set_ylabel({'intensity': 'I', 'F2': 'F2', 'centre': 'centre in A3 (deg)',
                          'width': 'width in A3 (deg)'}[quantity])
        if right.get_legend_handles_labels()[0]:
            right.legend(fontsize=7)
        else:
            right.text(0.5, 0.5, 'the %s method gives no %s' % (self.results[0]['method'], quantity),
                       ha='center', va='center', transform=right.transAxes, fontsize=8)
        figure.tight_layout()
        self.canvas.draw()

    def showInViewer(self, row, _column):
        """Open the 3D viewer tab on the slice holding the reflection of this row."""
        viewerTab = self.main.viewerTab
        if viewerTab.viewer is None:
            errorBox(self, APP_NAME, 'Build the 3D viewer first.')
            return
        result = self.rows[self.table.item(row, 0).data(QtCore.Qt.UserRole)]
        viewerTab.foundBox.setChecked(True)
        viewerTab.peaksChanged()
        viewerTab.showPeak({'hkl': result['hkl'], 'q': result['q']})
        self.main.tabs.setCurrentWidget(viewerTab)

    def export(self):
        if not self.rows:
            errorBox(self, APP_NAME, 'Nothing to export -- integrate first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export integrated intensities', 'integrated.int',
            'FullProf (*.int);;Text table (*.txt *.dat)')
        if path:
            self.exportTo(path)

    def exportTo(self, path):
        """A FullProf .int if the name ends so, the text table otherwise."""
        skip = self.skipBox.isChecked()
        name = os.path.basename(path)
        try:
            if self.isSeries and not path.lower().endswith('.int'):
                # two shapes: a line per reflection and file, and a line per
                # file with a pair of columns per reflection, for plotting
                header = json.dumps(self.main.provenance(series=self.seriesAlong.currentText(),
                                                         method=self.results[0]['method'], **self.region), indent=1)
                written = Integration.writeSeries(path, self.results, header=header)
                wide = os.path.splitext(path)[0] + '_wide' + (os.path.splitext(path)[1] or '.txt')
                files = Integration.writeSeries(wide, self.results, wide=True, header=header)
                lines = ['exported %s: %d rows, one per reflection and file' % (name, written),
                         'exported %s: %d rows, one per file, I and sigma of every reflection in columns'
                         % (os.path.basename(wide), files)]
                for method, results in sorted(self.seriesByMethod.items()):
                    if method != self.results[0]['method']:
                        other = os.path.splitext(path)[0] + '_' + method + (os.path.splitext(path)[1] or '.txt')
                        Integration.writeSeries(other, results, header=header.replace(
                            '"method": "%s"' % self.results[0]['method'], '"method": "%s"' % method))
                        lines.append('exported %s: the same with the method %s' % (os.path.basename(other), method))
            elif not path.lower().endswith('.int'):
                written = Integration.writeTable(path, self.rows, skipFlagged=skip)
                lines = ['exported %s: %d of %d rows' % (name, written, len(self.rows))]
            else:
                ds = self.main.ds
                wavelength = float(ds[0].wavelength)
                title = 'DMCpy %s integration of %s' % (self.results[0]['method'],
                                                        ', '.join(df.fileName for df in ds))
                done = Integration.writeFullProf(path, self.rows, wavelength, title=title, skipFlagged=skip)
                lines = ['exported %s: %d of %d rows, F2 and sigma multiplied by %g'
                         % (name, done['written'], len(self.rows), done['scale'])]
                k = self.main.ubTab.propagationVector() if done['leftOut'] else None
                if k is not None:
                    second = os.path.splitext(path)[0] + '_k.int'
                    # one scale for the two files, unless the first is empty
                    also = Integration.writeFullProf(second, self.rows, wavelength, title=title, propagation=k,
                                                     scale=done['scale'] if done['written'] else None,
                                                     skipFlagged=skip)
                    lines.append('satellites: %d written to %s, multiplied by %g'
                                 % (also['written'], os.path.basename(second), also['scale']))
                    lines.append('            the PCR file needs these propagation vectors, in this order:')
                    for number, vector in enumerate(also['listed'], start=1):
                        lines.append('            %d: (%g %g %g)' % ((number,) + tuple(vector)))
                    if also['written'] < done['leftOut']:
                        lines.append('            %d left out: they are neither G + k nor G - k'
                                     % (done['leftOut'] - also['written']))
                elif done['leftOut']:
                    lines.append('satellites: %d left out -- this layout holds integer hkl only.  With the\n'
                                 '            propagation vector on the UB tab they go to a second file.'
                                 % done['leftOut'])
        except Exception:
            reportException(self, 'Export')
            return
        self.report.setPlainText('\n'.join(self.summary + [''] + lines))
        self.statusMessage.emit('exported %s' % name)


# --------------------------------------------------------------------------- #
#  Planner
# --------------------------------------------------------------------------- #

class PlannerTab(QtWidgets.QWidget):
    """Which reflections the wavelength reaches, and at what A3.

    DMCpy has no equivalent: Predict.py draws the accessible |Q| rings and stops
    there.  See the note in dmccore for why A3 has to be wrapped onto a branch
    before it can be compared with a scan range.
    """

    statusMessage = Signal(str)

    def __init__(self, main):
        super(PlannerTab, self).__init__()
        self.main = main
        self.reflections = []
        self.df = None
        # Set properly by compute().  Defined here so that any call order --
        # a replot before the first compute, a drag on an empty map -- is a
        # quiet no-op rather than an AttributeError out of a slot.
        self.qMin, self.qMax, self.branch = 0.0, 0.0, 0.0
        self.hklMax = (0, 0, 0)
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)

        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('A3 range to measure')
        grid = QtWidgets.QGridLayout(box)
        rangeTip = ('The A3 range you want to know about.  Everything the map\n'
                    'and the list below call "measured" is what this range\n'
                    'brings into reflection.\n\n'
                    'A3 is periodic, so a range that runs backwards is read as\n'
                    'wrapping through 360 -- 300 to 60 means 300..420.')
        self.a3Start = spin(0.0, -720.0, 720.0, 1.0, 1, 90)
        self.a3Stop = spin(180.0, -720.0, 720.0, 1.0, 1, 90)
        grid.addWidget(pair('A3 from', self.a3Start, rangeTip), 0, 0)
        grid.addWidget(pair('to', self.a3Stop, rangeTip), 1, 0)
        self.fromLoadedButton = QtWidgets.QPushButton('from loaded files')
        self.fromLoadedButton.setToolTip(
            'Fill the range from the A3 span of the files currently loaded.')
        self.fromLoadedButton.clicked.connect(self._rangeFromLoaded)
        grid.addWidget(self.fromLoadedButton, 2, 0)
        self.addRegionButton = QtWidgets.QPushButton('send to measurement')
        self.addRegionButton.setToolTip(
            'Add this A3 range to the measurement plan as a region to scan.\n'
            'It appears on the Measurement tab and is shaded on the map.')
        self.addRegionButton.clicked.connect(self.addRegion)
        grid.addWidget(self.addRegionButton, 3, 0)
        self.dragButton = QtWidgets.QPushButton('measure region (drag on map)')
        self.dragButton.setCheckable(True)
        self.dragButton.setToolTip(
            'Arm the map, then drag across it.  The A3 that reaches the point\n'
            'you press and the point you release become the ends of a new\n'
            'region, which is added to the measurement plan.\n\n'
            'The button disarms itself after one drag.')
        self.dragButton.toggled.connect(self._armDrag)
        grid.addWidget(self.dragButton, 4, 0)
        self.showMeasured = QtWidgets.QCheckBox('mark what is loaded')
        self.showMeasured.setChecked(True)
        self.showMeasured.setToolTip(
            'Draw a ring around the reflections the loaded files already cover,\n'
            'so you can tell new coverage from a repeat of what you have.')
        grid.addWidget(self.showMeasured, 5, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('map')
        grid = QtWidgets.QGridLayout(box)
        self.viewCombo = QtWidgets.QComboBox()
        self.viewCombo.addItems(['reciprocal space map', 'A3 coverage'])
        self.viewCombo.setToolTip(
            'The map shows where the reflections sit in the scattering plane,\n'
            'labelled with their indices -- where you are measuring in HKL.\n\n'
            'The A3 view plots the same reflections against the A3 that brings\n'
            'each into reflection, which is what you set the scan range from.')
        self.planeTol = spin(0.05, 0.0, 10.0, 0.01, 3, 90)
        self.planeTol.setToolTip(
            'Only reflections within this distance of the scattering plane are\n'
            'drawn on the map, in 1/AA.\n\n'
            'After alignToRefs the plane is Qz = 0, so this is |Qz|.  Widen it\n'
            'to see what lies just out of the plane; set it very large to see\n'
            'everything projected onto the plane.')
        self.labelBox = QtWidgets.QCheckBox('label indices')
        self.labelBox.setChecked(True)
        self.labelBox.setToolTip(
            'Write H K L next to each reflection.  Turned off automatically\n'
            'when there are too many to read.')
        self.shadeBox = QtWidgets.QCheckBox('shade swept region')
        self.shadeBox.setChecked(True)
        self.shadeBox.setToolTip(
            'Shade the part of reciprocal space the A3 range actually sweeps.\n\n'
            'It is a spiral band rather than a plain annular sector: the arc a\n'
            'given A3 reaches sits at the Bragg angle for that |Q|, so the band\n'
            'turns as the radius grows.')
        self.ringBox = QtWidgets.QCheckBox('|Q| rings')
        self.ringBox.setChecked(True)
        self.ringBox.setToolTip(
            'Circles at the smallest and largest |Q| the detector reaches.\n'
            'Nothing outside the annulus can be measured at this wavelength.')
        grid.addWidget(pair('view', self.viewCombo), 0, 0, 1, 2)
        grid.addWidget(pair('plane tol.', self.planeTol), 1, 0, 1, 2)
        grid.addWidget(self.labelBox, 2, 0, 1, 2)
        grid.addWidget(self.ringBox, 3, 0, 1, 2)
        grid.addWidget(self.shadeBox, 4, 0, 1, 2)
        side.addWidget(box)
        for w in (self.viewCombo,):
            w.currentIndexChanged.connect(self._replot)
        for w in (self.labelBox, self.ringBox, self.shadeBox, self.showMeasured):
            w.toggled.connect(self._replot)
        self.planeTol.valueChanged.connect(self._replot)
        for w in (self.a3Start, self.a3Stop):
            w.valueChanged.connect(self._replot)

        self.computeButton = QtWidgets.QPushButton('Compute')
        self.computeButton.clicked.connect(self.compute)
        side.addWidget(self.computeButton)
        self.saveButton = QtWidgets.QPushButton('Save figure...')
        self.saveButton.clicked.connect(
            lambda: self.canvas.savePDF(self, 'a3_coverage.pdf'))
        side.addWidget(self.saveButton)
        side.addWidget(hline())

        side.addStretch(1)

        controls = QtWidgets.QScrollArea()
        controls.setWidget(panel)
        controls.setWidgetResizable(True)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)

        # controls above, report below, with a handle between them so the
        # list of what is measured can be given as much room as it needs
        scroll = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        scroll.addWidget(controls)
        scroll.addWidget(self.report)
        scroll.setSizes([420, 380])
        scroll.setMinimumWidth(300)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        self.canvas = Canvas(self, 8.0, 5.0)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        outer.addWidget(split)
        self._dragFrom = None
        self.canvas.canvas.mpl_connect('button_press_event', self._pressed)
        self.canvas.canvas.mpl_connect('button_release_event', self._released)

    def measuredSegments(self):
        ds = self.main.ds
        if ds is None:
            return []
        return [(float(np.min(d.A3)), float(np.max(d.A3))) for d in ds]

    def reset(self):
        """Forget everything tied to a particular DataSet.

        Without this, loading a second sample leaves the map shaded with the
        first one's wavelength while measuredSegments() already reports the
        new file's A3 -- a picture that mixes two experiments and looks
        perfectly plausible.
        """
        self.reflections = []
        self.df = None
        self.qMin, self.qMax, self.branch = 0.0, 0.0, 0.0
        self.hklMax = (0, 0, 0)
        self.report.setPlainText('')
        self.canvas.clear()
        self.canvas.draw()

    def compute(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        df = ds[0]
        # A powder file has no orientation and no A3 axis, so "the A3 that
        # brings this reflection into reflection" has no meaning.  Without
        # this the planner happily draws a map from the B matrix alone.
        if str(getattr(df, 'fileType', '')).lower() != 'singlecrystal':
            errorBox(self, APP_NAME,
                     'The planner needs a single-crystal A3 scan.\n\n'
                     '%s is a %s file: it has no orientation to plan against.'
                     % (os.path.basename(df.fileName),
                        getattr(df, 'fileType', 'unknown')))
            self.reset()
            return
        # Which reflections a scan reaches is a question about the orientation.
        # Without a UB the planner still says what the scattering plane holds:
        # the cell of the Sample tab with the plane of its two directions
        # horizontal. The rotation about the vertical is then unknown, so the
        # A3 values are relative to the first direction and nothing is marked
        # as measured.
        sample = df.sample
        self.nominal = not self.main.sampleTab.ubApplied
        if self.nominal:
            tab = self.main.sampleTab
            try:
                p1 = parseVector(tab.p1Edit.text() if tab.p1Edit.text().strip() else tab.hkl1Edit.text())
                p2 = parseVector(tab.p2Edit.text() if tab.p2Edit.text().strip() else tab.hkl2Edit.text())
                sample = nominalSample(df.sample, tab.unitCell(), p1, p2)
            except Exception as exc:
                errorBox(self, APP_NAME, 'No UB has been applied, and the scattering plane cannot be '
                         'taken from the Sample tab either:\n\n%s\n\nGive the cell and two directions '
                         'in the plane there (HKL1 and HKL2, or the two plot axes).' % exc)
                self.reset()
                return
            self.nominalPlane = (shortest(p1), shortest(p2))
        segments = [] if self.nominal else self.measuredSegments()
        branch = min(s[0] for s in segments) if segments else self.a3Start.value()
        try:
            with Busy(self.main, 'computing reachable reflections'):
                qMin, qMax = dmccore.qRange(df.twoTheta, df.Ki)
                # the search range follows from the shell and the cell, so
                # every reflection that can be reached is found and none of
                # reciprocal space is swept pointlessly
                self.hklMax = dmccore.hklBounds(sample, qMax)
                self.reflections = dmccore.reachableReflections(
                    sample, df.Ki, qMin, qMax, radius=df.radius,
                    hklMax=self.hklMax, a3Branch=branch)
        except Exception:
            reportException(self, 'Planning')
            return
        self.qMin, self.qMax, self.branch = qMin, qMax, branch
        self.df = df
        self._report(segments)
        self._plot(segments)
        if self.nominal:
            self.statusMessage.emit(
                '%d reachable reflections; NO UB: plane of (%g %g %g) and (%g %g %g) from the Sample tab, '
                'A3 relative to the first' % ((len(self.reflections),) + tuple(self.nominalPlane[0])
                                               + tuple(self.nominalPlane[1])))
        else:
            self.statusMessage.emit('%d reachable reflections' % len(self.reflections))

    def _report(self, segments):
        """What the requested A3 range measures, listed in the order it is met."""
        requested = self.requestedSegments()
        tol = self.planeTol.value()
        pool = (dmccore.inPlane(self.reflections, tol)
                if self.viewCombo.currentText().startswith('reciprocal')
                else self.reflections)
        measured = [r for r in pool
                    if any(lo <= r['A3'] <= hi for lo, hi in requested)]
        loadedSet = set()
        for r in pool:
            if any(lo <= r['A3'] <= hi
                   for lo, hi in dmccore.mergeSegments(segments)):
                loadedSet.add((r['H'], r['K'], r['L']))

        lines = []
        if getattr(self, 'nominal', False):
            lines += ['*** NO UB APPLIED ***',
                      'This is not a plan for the crystal as it is mounted. It shows what the scattering',
                      'plane of (%g %g %g) and (%g %g %g) holds for the cell of the Sample tab.'
                      % (tuple(self.nominalPlane[0]) + tuple(self.nominalPlane[1])),
                      'A3 is counted from the first direction and means nothing on the instrument;',
                      'no region can be sent to the measurement from here.', '']
        lines += ['reachable |Q| : %.4f .. %.4f 1/AA' % (self.qMin, self.qMax),
                 'A3 branch     : [%.1f, %.1f)' % (self.branch, self.branch + 360),
                 'HKL searched  : +-%d, +-%d, +-%d  (from the shell and cell)'
                 % self.hklMax,
                 'reflections   : %d reachable' % len(self.reflections)]
        if self.viewCombo.currentText().startswith('reciprocal'):
            lines.append('              : %d within %.3g 1/AA of the plane'
                         % (len(pool), tol))
        lines.append('')
        lines.append('A3 %.1f .. %.1f measures %d of them'
                     % (self.a3Start.value(), self.a3Stop.value(), len(measured)))
        if len(requested) > 1:
            lines.append('  (the range wraps through 360)')
        if segments:
            merged = dmccore.mergeSegments(segments)
            lines.append('loaded files cover A3 '
                         + ', '.join('%.0f..%.0f' % s for s in merged))
            fresh = [r for r in measured
                     if (r['H'], r['K'], r['L']) not in loadedSet]
            lines.append('  of which %d would be new' % len(fresh))
        lines.append('')
        lines.append('measured, in the order the scan meets them:')
        lines.append('%-11s %8s %9s %9s %8s  %s'
                     % ('HKL', '|Q|', 'A3', 'A4', 'Qz', 'new'))
        for r in sorted(measured, key=lambda x: x['A3'])[:400]:
            lines.append('%-11s %8.4f %9.2f %9.2f %8.3f  %s'
                         % ('%d %d %d' % (r['H'], r['K'], r['L']),
                            r['q'], r['A3'], r['A4'], r['Qz'],
                            '' if (r['H'], r['K'], r['L']) in loadedSet else 'yes'))
        if len(measured) > 400:
            lines.append('... %d more' % (len(measured) - 400))
        if not measured:
            lines.append('  (nothing -- widen the range or the HKL search)')
        self.report.setPlainText('\n'.join(lines))

    def _replot(self):
        """Redraw from the reflections already computed, without recomputing.

        The A3 range only re-selects among reflections that are already known,
        so changing it must not cost another sweep over HKL.
        """
        if not self.reflections:
            return
        segments = self.measuredSegments()
        self._report(segments)
        self._plot(segments)

    def _rangeFromLoaded(self):
        segments = self.measuredSegments()
        if not segments:
            errorBox(self, APP_NAME, 'No files loaded.')
            return
        self.a3Start.setValue(min(s[0] for s in segments))
        self.a3Stop.setValue(max(s[1] for s in segments))

    # -- regions ------------------------------------------------------------ #

    def addRegion(self, a3Start=None, a3Stop=None):
        """Add the current A3 range to the measurement plan."""
        if getattr(self, 'nominal', False):
            errorBox(self, APP_NAME, 'There is no UB: the A3 values of this map are counted from an arbitrary '
                     'direction and are not angles of the instrument.\n\nApply a UB, compute again, and '
                     'then send the region.')
            return
        lo = self.a3Start.value() if a3Start is None else a3Start
        hi = self.a3Stop.value() if a3Stop is None else a3Stop
        if abs(hi - lo) < 1e-9:
            errorBox(self, APP_NAME, 'The A3 range is empty.')
            return
        region = dmccore.newRegion(
            lo, hi, label='region %d' % (len(self.main.regions) + 1))
        self.main.addRegion(region)
        self.statusMessage.emit(
            'added A3 %.1f..%.1f to the measurement plan (%d points)'
            % (region['a3Start'], region['a3Stop'],
               dmccore.regionPoints(region)))

    def plannedSegments(self):
        """The planned regions as segments on the plot branch, like the range
        asked about: the reflections are wrapped onto that branch, and a region
        given a turn away, or running off its end, has to be found there."""
        segments = []
        for region in self.main.regions:
            segments += self._onBranch(region['a3Start'], region['a3Stop'])
        return segments

    def _armDrag(self, on):
        if on:
            self.statusMessage.emit(
                'drag across the map: press and release mark the ends of the '
                'A3 range')

    def _pressed(self, event):
        if not self.dragButton.isChecked() or self.df is None:
            return
        if event.inaxes is None or event.xdata is None:
            return
        self._dragFrom = (event.xdata, event.ydata)

    def _released(self, event):
        if not self.dragButton.isChecked() or self.df is None:
            return
        start = getattr(self, '_dragFrom', None)
        self._dragFrom = None
        if start is None or event.inaxes is None or event.xdata is None:
            return
        self.dragButton.setChecked(False)
        if not self.viewCombo.currentText().startswith('reciprocal'):
            self.statusMessage.emit('dragging works on the reciprocal space map')
            return
        a3a, qa = dmccore.a3OfPoint(start[0], start[1], self.df.Ki)
        a3b, qb = dmccore.a3OfPoint(event.xdata, event.ydata, self.df.Ki)
        a3a = float(dmccore.wrapInto(a3a, self.branch))
        a3b = float(dmccore.wrapInto(a3b, self.branch))
        lo, hi = min(a3a, a3b), max(a3a, a3b)
        # the short way round is almost always what was meant
        if hi - lo > 180.0:
            lo, hi = hi, lo + 360.0
        if hi - lo < 1e-6:
            self.statusMessage.emit('that drag covers no A3 range')
            return
        self.a3Start.setValue(lo)
        self.a3Stop.setValue(hi)
        self.addRegion(lo, hi)

    def requestedSegments(self):
        """The A3 range the user asked about, as segments on the plot branch.

        A3 is periodic: a range entered backwards is read as wrapping through
        360, and since the reflections are wrapped onto [branch, branch+360) a
        wrapping range has to be split into the two pieces that branch sees.
        """
        return self._onBranch(self.a3Start.value(), self.a3Stop.value())

    def _onBranch(self, lo, hi):
        if hi < lo:
            hi += 360.0
        width = hi - lo
        if width <= 0.0:
            return []
        if width >= 360.0:
            return [(self.branch, self.branch + 360.0)]
        start = float(dmccore.wrapInto(lo, self.branch))
        stop = start + width
        if stop <= self.branch + 360.0:
            return [(start, stop)]
        # it runs off the end of the branch and comes back in at the start
        return [(start, self.branch + 360.0),
                (self.branch, stop - 360.0)]

    def _covered(self, reflections, segments):
        """Boolean array: is each reflection's A3 inside one of the segments."""
        merged = dmccore.mergeSegments(segments)
        return np.array([any(lo <= r['A3'] <= hi for lo, hi in merged)
                         for r in reflections], dtype=bool)

    def _plot(self, segments):
        self.canvas.clear()
        fig = self.canvas.figure
        ax = fig.add_subplot(111)
        if not self.reflections:
            self.canvas.draw()
            return
        if self.viewCombo.currentText().startswith('reciprocal'):
            self._plotMap(ax, segments)
        else:
            self._plotA3(ax, segments)
        self.canvas.draw()

    def _plotMap(self, ax, segments):
        """Where the reflections sit in the scattering plane, indexed.

        After alignToRefs the plane is Qz = 0, so a reflection's position on
        the map is simply (Qx, Qy) and |Qz| says how far out of the plane it
        lies.  This is the view that answers "where in HKL am I measuring".
        """
        refl = dmccore.inPlane(self.reflections, self.planeTol.value())
        if not refl:
            ax.text(0.5, 0.5, 'no reflections within %.3g 1/AA of the plane'
                    % self.planeTol.value(), transform=ax.transAxes,
                    ha='center', va='center', color='0.4')
            ax.set_xlabel(r'$Q_x$ (1/$\mathrm{\AA}$)')
            ax.set_ylabel(r'$Q_y$ (1/$\mathrm{\AA}$)')
            return
        qx = np.array([r['Qx'] for r in refl])
        qy = np.array([r['Qy'] for r in refl])
        loaded = self._covered(refl, segments)
        planned = self._covered(refl, self.plannedSegments())
        candidate = self._covered(refl, self.requestedSegments())

        # Two shadings, deliberately different colours: what has been measured
        # already, and what the plan would add.  Each is a spiral band rather
        # than an annular sector, because the Bragg angle turns the reachable
        # arc as the radius grows.
        def shade(segs, colour, alpha, name, style=None):
            first = True
            for lo, hi in segs:
                sx, sy = dmccore.sweptRegion(self.qMin, self.qMax,
                                             self.df.Ki, lo, hi)
                if not sx.size:
                    continue
                if style is None:
                    ax.fill(sx, sy, color=colour, alpha=alpha, lw=0, zorder=0,
                            label=name if first else '_nolegend_')
                else:
                    ax.plot(sx, sy, style, color=colour, lw=1.0, zorder=1,
                            label=name if first else '_nolegend_')
                first = False

        if self.shadeBox.isChecked():
            if self.showMeasured.isChecked() and segments:
                shade(dmccore.mergeSegments(segments), 'tab:blue', 0.16,
                      'measured (loaded files)')
            if self.main.regions:
                shade(self.plannedSegments(), 'tab:orange', 0.20,
                      'planned (%d region%s)'
                      % (len(self.main.regions),
                         '' if len(self.main.regions) == 1 else 's'))
            shade(self.requestedSegments(), 'tab:green', 1.0,
                  'A3 %.0f..%.0f' % (self.a3Start.value(), self.a3Stop.value()),
                  style='--')

        if self.ringBox.isChecked():
            theta = np.linspace(0, 2 * np.pi, 361)
            for radius, style in ((self.qMin, ':'), (self.qMax, '-')):
                ax.plot(radius * np.cos(theta), radius * np.sin(theta),
                        style, color='0.6', lw=0.8, zorder=0)

        neither = ~loaded & ~planned
        ax.plot(qx[neither], qy[neither], 'o', ms=4, mfc='none', mec='0.55',
                label='not covered (%d)' % int(neither.sum()))
        onlyPlanned = planned & ~loaded
        if onlyPlanned.any():
            ax.plot(qx[onlyPlanned], qy[onlyPlanned], 'o', ms=5,
                    color='tab:orange',
                    label='planned (%d)' % int(onlyPlanned.sum()))
        if loaded.any():
            ax.plot(qx[loaded], qy[loaded], 'o', ms=5, color='tab:blue',
                    label='measured (%d)' % int(loaded.sum()))
        both = loaded & planned
        if both.any():
            ax.plot(qx[both], qy[both], 'o', ms=11, mfc='none',
                    mec='tab:orange', mew=1.0, zorder=1,
                    label='planned again (%d)' % int(both.sum()))
        del candidate

        if self.labelBox.isChecked():
            if len(refl) <= 150:
                for r, x, y in zip(refl, qx, qy):
                    ax.annotate('%d %d %d' % (r['H'], r['K'], r['L']),
                                (x, y), textcoords='offset points',
                                xytext=(4, 3), fontsize=6, color='0.25')
            else:
                self.statusMessage.emit(
                    '%d reflections in the plane -- too many to label; '
                    'narrow the plane tolerance or the HKL range' % len(refl))
        ax.set_xlabel(r'$Q_x$ (1/$\mathrm{\AA}$)')
        ax.set_ylabel(r'$Q_y$ (1/$\mathrm{\AA}$)')
        ax.set_aspect('equal')
        ax.legend(loc='upper right', fontsize=7)

    def _plotA3(self, ax, segments):
        """The A3 that brings each reflection into reflection."""
        a3 = np.array([r['A3'] for r in self.reflections])
        q = np.array([r['q'] for r in self.reflections])
        measured = self._covered(self.reflections, self.requestedSegments())
        if self.showMeasured.isChecked():
            for lo, hi in dmccore.mergeSegments(segments):
                ax.axvspan(lo, hi, color='tab:orange', alpha=0.13, lw=0,
                           label='_loaded')
        for lo, hi in self.requestedSegments():
            ax.axvspan(lo, hi, color='tab:blue', alpha=0.16, lw=0)
        ax.plot(a3[~measured], q[~measured], 'o', ms=3.5, mfc='none', mec='0.55',
                label='not measured (%d)' % int((~measured).sum()))
        if measured.any():
            ax.plot(a3[measured], q[measured], 'o', ms=3.5, color='tab:blue',
                    label='measured by A3 %.0f..%.0f (%d)'
                    % (self.a3Start.value(), self.a3Stop.value(),
                       int(measured.sum())))
        ax.set_xlabel('A3 (deg)')
        ax.set_ylabel(r'$|Q|$ (1/$\mathrm{\AA}$)')
        ax.set_xlim(self.branch, self.branch + 360)
        ax.legend(loc='best')


# --------------------------------------------------------------------------- #
#  Detector
# --------------------------------------------------------------------------- #

class DetectorTab(QtWidgets.QWidget):
    """One file at a time: the raw detector image, stepped through in A3.

    DMCpy's own InteractiveViewer builds its own figure with matplotlib
    sliders, which will not embed in a tab, so the same job is done here with
    Qt widgets driving an embedded canvas.
    """

    statusMessage = Signal(str)

    def __init__(self, main):
        super(DetectorTab, self).__init__()
        self.main = main
        self.df = None
        self._building = False
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('file')
        grid = QtWidgets.QGridLayout(box)
        self.fileCombo = QtWidgets.QComboBox()
        self.fileCombo.setToolTip('Which of the loaded files to look at.')
        self.fileCombo.currentIndexChanged.connect(self._fileChanged)
        grid.addWidget(self.fileCombo, 0, 0, 1, 2)
        self.sumBox = QtWidgets.QCheckBox('sum over A3')
        self.sumBox.setToolTip(
            'Add every A3 step together.  Good for seeing where the powder\n'
            'rings and the dead pixels are; useless for locating a peak in A3.')
        self.sumBox.toggled.connect(self._replot)
        grid.addWidget(self.sumBox, 1, 0, 1, 2)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('A3 step')
        grid = QtWidgets.QGridLayout(box)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.valueChanged.connect(self._sliderMoved)
        self.indexSpin = spin(0, 0, 0, 1, None, 90)
        self.indexSpin.valueChanged.connect(self._spinMoved)
        self.a3Label = QtWidgets.QLabel('')
        self.a3Label.setFont(monospace())
        grid.addWidget(self.slider, 0, 0, 1, 2)
        grid.addWidget(pair('index', self.indexSpin), 1, 0)
        grid.addWidget(self.a3Label, 2, 0, 1, 2)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('colour')
        grid = QtWidgets.QGridLayout(box)
        self.autoScale = QtWidgets.QCheckBox('auto')
        self.autoScale.setChecked(True)
        self.cmin = spin(0.0, -1e12, 1e12, 1.0, 3, 110)
        self.cmax = spin(1.0, -1e12, 1e12, 1.0, 3, 110)
        self.cmin.setEnabled(False)
        self.cmax.setEnabled(False)
        self.autoScale.toggled.connect(
            lambda on: [w.setEnabled(not on) for w in (self.cmin, self.cmax)])
        self.logBox = QtWidgets.QCheckBox('log colour scale')
        grid.addWidget(self.autoScale, 0, 0)
        grid.addWidget(self.logBox, 1, 0)
        grid.addWidget(pair('min', self.cmin), 2, 0)
        grid.addWidget(pair('max', self.cmax), 3, 0)
        for w in (self.autoScale, self.logBox):
            w.toggled.connect(self._replot)
        for w in (self.cmin, self.cmax):
            w.valueChanged.connect(self._replot)
        row = QtWidgets.QHBoxLayout()
        for text, factor, tip in (
                ('darker', 0.7, 'Pull the top of the scale down, bringing weak features up.'),
                ('brighter', 1.4, 'Push the top of the scale up.')):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _checked=False, f=factor: self._nudge(f))
            row.addWidget(b)
        grid.addLayout(row, 4, 0)
        side.addWidget(box)
        self._mesh = None

        b = QtWidgets.QPushButton('Save figure...')
        b.clicked.connect(lambda: self.canvas.savePDF(self, 'detector.pdf'))
        side.addWidget(b)
        self.info = QtWidgets.QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setFont(monospace())
        self.info.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.info.setMinimumHeight(110)
        side.addWidget(self.info)
        side.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        self.canvas = Canvas(self, 8.0, 4.5)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        outer.addWidget(split)

    def setDataSet(self, ds):
        self._building = True
        self.fileCombo.clear()
        for df in ds:
            self.fileCombo.addItem(os.path.basename(df.fileName))
        self._building = False
        if len(ds):
            self.fileCombo.setCurrentIndex(0)
            self._fileChanged()

    def _fileChanged(self, *args):
        if self._building or self.main.ds is None:
            return
        index = max(self.fileCombo.currentIndex(), 0)
        if index >= len(self.main.ds):
            return
        self.df = self.main.ds[index]
        n = int(np.size(self.df.A3))
        self._building = True
        self.slider.setMaximum(max(n - 1, 0))
        self.indexSpin.setMaximum(max(n - 1, 0))
        self.slider.setValue(0)
        self.indexSpin.setValue(0)
        self._building = False
        self._describe()
        self._replot()

    def _sliderMoved(self, value):
        if self._building:
            return
        self._building = True
        self.indexSpin.setValue(value)
        self._building = False
        self._replot()

    def _spinMoved(self, value):
        if self._building:
            return
        self._building = True
        self.slider.setValue(value)
        self._building = False
        self._replot()

    def _describe(self):
        df = self.df
        if df is None:
            return
        a3 = np.atleast_1d(np.asarray(df.A3, dtype=float))
        self.info.setPlainText('\n'.join([
            'shape      : %s' % (tuple(df.countShape),),
            'A3         : %.2f .. %.2f deg, %d steps' % (a3.min(), a3.max(), a3.size),
            'twoTheta   : %.1f .. %.1f deg' % (np.min(df.twoTheta), np.max(df.twoTheta)),
            'vertical   : %.3f .. %.3f m' % (np.min(df.verticalPosition),
                                             np.max(df.verticalPosition)),
            'wavelength : %.4f AA' % df.wavelength]))

    def _nudge(self, factor):
        """Scale the top of the colour range of what is shown, keeping the
        bottom; the limits go to min and max and 'auto' is switched off."""
        if self.df is None or self._mesh is None:
            return
        lo, hi = self._mesh.get_clim()
        if self.logBox.isChecked():
            lo = max(lo, 1e-12)
            hi = lo * (max(hi, lo * 1.0001) / lo) ** (1.0 / 0.7 if factor > 1 else 0.7)
        else:
            hi = lo + max(hi - lo, 1e-12) * factor
        for w, value in ((self.cmin, lo), (self.cmax, hi)):
            w.blockSignals(True)
            w.setValue(value)
            w.blockSignals(False)
        if self.autoScale.isChecked():
            self.autoScale.setChecked(False)          # this redraws
        else:
            self._replot()

    def _replot(self):
        if self.df is None:
            return
        df = self.df
        index = int(self.indexSpin.value())
        a3 = np.atleast_1d(np.asarray(df.A3, dtype=float))
        if self.sumBox.isChecked():
            image = np.asarray(df.intensity, dtype=float).sum(axis=0)
            title = 'summed over %d A3 steps' % a3.size
        else:
            # one step, not the whole scan divided by the normalization each time
            index = min(index, df.countShape[0] - 1)
            image = np.asarray(df.intensitySliced(index), dtype=float).reshape(df.countShape[1:])
            title = 'A3 = %.2f deg  (step %d)' % (a3[min(index, a3.size - 1)], index)
        self.a3Label.setText(title)

        self.canvas.clear()
        fig = self.canvas.figure
        ax = fig.add_subplot(111)
        # As a positive angle, as the interactive viewer shows it: the detector
        # of DMC is on the side of negative 2theta, and the sign says nothing here.
        twoTheta = np.abs(np.asarray(df.twoTheta, dtype=float))
        vertical = np.asarray(df.verticalPosition, dtype=float)
        # twoTheta is (nZ, nTwoTheta) and varies a little down the detector, so
        # the mesh is built from it rather than from an extent.
        Y = np.repeat(vertical.reshape(-1, 1), twoTheta.shape[1], axis=1)
        norm = None
        kwargs = {}
        if self.logBox.isChecked():
            from matplotlib.colors import LogNorm
            positive = image[np.isfinite(image) & (image > 0)]
            lo = positive.min() if positive.size else 1e-3
            hi = positive.max() if positive.size else 1.0
            if not self.autoScale.isChecked():
                lo = max(self.cmin.value(), 1e-12)
                hi = max(self.cmax.value(), lo * 10)
            norm = LogNorm(vmin=lo, vmax=hi)
        elif not self.autoScale.isChecked():
            kwargs['vmin'] = self.cmin.value()
            kwargs['vmax'] = self.cmax.value()
        mesh = ax.pcolormesh(twoTheta, Y, image, shading='nearest',
                             norm=norm, **kwargs)
        self._mesh = mesh
        ax.set_xlabel(r'$2\theta$ (deg)')
        ax.set_ylabel('vertical position (m)')
        bar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
        bar.set_label('intensity', fontsize=9)
        bar.ax.tick_params(labelsize=8, direction='in')
        self.canvas.draw()


# --------------------------------------------------------------------------- #
#  Interactive viewer
# --------------------------------------------------------------------------- #

class InteractiveTab(QtWidgets.QWidget):
    """DMCpy's own InteractiveViewer, embedded rather than in its own window.

    The viewer builds its figure through pyplot, but the canvas that comes back
    is a Qt widget, so it can simply be reparented into this tab.  Nothing in
    DMCpy is patched or reimplemented: its slider, its key and scroll handling
    and its click readout all keep working exactly as they do standalone.

    Building it reads the whole intensity array and draws three panels, so it
    is done lazily -- on first showing the tab, and again only when the file
    changes.
    """

    statusMessage = Signal(str)

    def __init__(self, main):
        super(InteractiveTab, self).__init__()
        self.main = main
        self.viewer = None
        self.toolbar = None
        self._wanted = None          # file index the viewer should be showing
        self._building = False
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('file')
        grid = QtWidgets.QGridLayout(box)
        self.fileCombo = QtWidgets.QComboBox()
        self.fileCombo.setToolTip('Which of the loaded files to view.')
        self.fileCombo.currentIndexChanged.connect(self._fileChanged)
        grid.addWidget(self.fileCombo, 0, 0)
        self.rebuildButton = QtWidgets.QPushButton('Rebuild')
        self.rebuildButton.setToolTip(
            'Throw the viewer away and build it again.  Needed after the data\n'
            'has been changed underneath it, for instance by subtracting a\n'
            'background.')
        self.rebuildButton.clicked.connect(self.rebuild)
        grid.addWidget(self.rebuildButton, 1, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('colour scale')
        grid = QtWidgets.QGridLayout(box)
        self.scaleCombo = QtWidgets.QComboBox()
        self.scaleCombo.addItems(['full range', '1 - 99 %', '5 - 95 %',
                                  '0 - 90 %', 'manual'])
        self.scaleCombo.setCurrentText('1 - 99 %')
        self.scaleCombo.setToolTip(
            'How the colour limits are chosen, from the data actually shown.\n\n'
            'Full range is almost always useless on a detector image: one hot\n'
            'pixel sets the top of the scale and everything real goes dark.\n'
            'A percentile clip throws that away.  0 - 90 % is the aggressive\n'
            'one for finding weak peaks.')
        self.scaleCombo.currentIndexChanged.connect(self._scaleChanged)
        grid.addWidget(pair('scaling', self.scaleCombo), 0, 0, 1, 2)

        self.panelCombo = QtWidgets.QComboBox()
        self.panelCombo.addItems(['all three panels', 'single step',
                                  'sum over z', 'sum over 2theta'])
        self.panelCombo.setToolTip(
            'Which panel the scaling applies to.  Each panel gets its limits\n'
            'from its own data, so "all three" does not force one range on\n'
            'everything -- it applies the same rule to each.')
        self.panelCombo.currentIndexChanged.connect(self._scaleChanged)
        grid.addWidget(pair('apply to', self.panelCombo), 1, 0, 1, 2)

        self.cmin = spin(0.0, -1e12, 1e12, 1.0, 3, 110)
        self.cmax = spin(1.0, -1e12, 1e12, 1.0, 3, 110)
        for w in (self.cmin, self.cmax):
            w.setEnabled(False)
            w.valueChanged.connect(self._manualChanged)
        grid.addWidget(pair('min', self.cmin), 2, 0)
        grid.addWidget(pair('max', self.cmax), 2, 1)

        row = QtWidgets.QHBoxLayout()
        for text, slot, tip in (
                ('darker', lambda: self._nudge(0.7),
                 'Pull the top of the scale down, bringing weak features up.'),
                ('brighter', lambda: self._nudge(1.4),
                 'Push the top of the scale up.'),
                ('reset', self._scaleChanged,
                 'Recompute the limits from the current rule.')):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        grid.addLayout(row, 3, 0, 1, 2)
        side.addWidget(box)

        hint = label('The viewer keeps its own controls: drag the slider, or '
                     'use the arrow keys and the scroll wheel over the figure '
                     'to step through A3.  Clicking on the data prints the '
                     'position to the status bar.')
        hint.setWordWrap(True)
        hint.setStyleSheet('color: gray;')
        side.addWidget(hint)
        side.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)

        self.plotHost = QtWidgets.QWidget()
        self.plotBox = QtWidgets.QVBoxLayout(self.plotHost)
        self.plotBox.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QtWidgets.QLabel('Load some files first.')
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.placeholder.setStyleSheet('color: gray;')
        self.plotBox.addWidget(self.placeholder)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.plotHost)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        outer.addWidget(split)

    # -- lifecycle ---------------------------------------------------------- #

    def setDataSet(self, ds):
        self._building = True
        self.fileCombo.clear()
        for df in ds:
            self.fileCombo.addItem(os.path.basename(df.fileName))
        self._building = False
        self._wanted = 0 if len(ds) else None
        self.discard()
        if len(ds):
            self.fileCombo.setCurrentIndex(0)
        if self.isVisible():
            self.rebuild()

    def _fileChanged(self, *args):
        if self._building:
            return
        self._wanted = max(self.fileCombo.currentIndex(), 0)
        self.discard()
        if self.isVisible():
            self.rebuild()

    def showEvent(self, event):
        """Build on first sight, not on load: it is an expensive figure."""
        super(InteractiveTab, self).showEvent(event)
        if self.viewer is None and self.main.ds is not None:
            # deferred so the tab paints first, and re-checked when it fires:
            # something else may have built the viewer in the meantime, and
            # building it twice costs a full pass over the detector array
            QtCore.QTimer.singleShot(0, self._buildIfNeeded)

    def _buildIfNeeded(self):
        if self.viewer is None and self.main.ds is not None:
            self.rebuild()

    def discard(self):
        """Drop the current viewer and the pyplot figure behind it."""
        if self.viewer is None:
            return
        canvas = self.viewer.fig.canvas
        self.plotBox.removeWidget(canvas)
        canvas.setParent(None)
        if self.toolbar is not None:
            self.plotBox.removeWidget(self.toolbar)
            self.toolbar.setParent(None)
            self.toolbar = None
        try:
            plt.close(self.viewer.fig)
        except RuntimeError:
            pass
        self.viewer = None

    def rebuild(self):
        ds = self.main.ds
        if ds is None or self._wanted is None or self._wanted >= len(ds):
            return
        self.discard()
        self.placeholder.setVisible(False)
        df = ds[self._wanted]
        try:
            with Busy(self.main, 'building the interactive viewer'):
                # DataFile.InteractiveViewer already fixes colorbar=True and
                # the scan parameter, so passing either again is a duplicate
                # keyword and raises.
                self.viewer = df.InteractiveViewer(
                    outputFunction=lambda text: self.statusMessage.emit(str(text)))
        except Exception:
            reportException(self, 'Interactive viewer')
            self.placeholder.setVisible(True)
            return
        canvas = self.viewer.fig.canvas
        # the viewer made its own pyplot window; take the canvas out of it
        manager = getattr(canvas, 'manager', None)
        if manager is not None and getattr(manager, 'window', None) is not None:
            try:
                manager.window.hide()
            except RuntimeError:
                pass
        canvas.setParent(None)
        self.toolbar = NavigationToolbar(canvas, self.plotHost)
        self.plotBox.addWidget(self.toolbar)
        self.plotBox.addWidget(canvas, 1)
        canvas.draw_idle()
        self._scaleChanged()
        self.readLimits()
        self.statusMessage.emit('interactive viewer showing %s'
                                % os.path.basename(df.fileName))

    # -- colour limits ------------------------------------------------------ #

    def _panels(self):
        """(name, axes, setter) for each panel, in the order of panelCombo."""
        return [('single step', getattr(self.viewer, 'ax_singleStep', None),
                 'set_clim'),
                ('sum over z', getattr(self.viewer, 'ax_alphaIntegrated', None),
                 'set_clim_zIntegrated'),
                ('sum over 2theta',
                 getattr(self.viewer, 'ax_thetaIntegrated', None),
                 'set_clim_thetaIntegrated')]

    def _targetPanels(self):
        """The panels the current 'apply to' choice covers.

        Not named _wanted: that is already the index of the file the viewer
        should be showing.
        """
        panels = self._panels()
        choice = self.panelCombo.currentIndex()
        return panels if choice == 0 else [panels[choice - 1]]

    def _limitsFor(self, axes):
        """Colour limits for one panel under the current rule.

        Percentiles are taken from what the artist is actually drawing, so
        they follow the data rather than an assumption about it.
        """
        rule = self.scaleCombo.currentText()
        mesh = getattr(axes, '_pcolormesh', None)
        if mesh is None:
            return None
        try:
            values = np.asarray(mesh.get_array(), dtype=float).ravel()
        except Exception:
            return None
        values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        if rule.startswith('full'):
            return float(values.min()), float(values.max())
        if rule.startswith('1 -'):
            lo, hi = 1.0, 99.0
        elif rule.startswith('5 -'):
            lo, hi = 5.0, 95.0
        elif rule.startswith('0 -'):
            lo, hi = 0.0, 90.0
        else:
            return None
        a, b = np.percentile(values, [lo, hi])
        if not np.isfinite(a) or not np.isfinite(b) or b <= a:
            return float(values.min()), float(values.max())
        return float(a), float(b)

    def _scaleChanged(self, *args):
        if self.viewer is None or self._building:
            return
        manual = self.scaleCombo.currentText() == 'manual'
        for w in (self.cmin, self.cmax):
            w.setEnabled(manual)
        if manual:
            self._applyManual()
            return
        applied = []
        for name, axes, setter in self._targetPanels():
            limits = self._limitsFor(axes)
            fn = getattr(self.viewer, setter, None)
            if limits is None or fn is None:
                continue
            try:
                fn(*limits)
                applied.append(name)
            except Exception:
                reportException(self, 'Setting the %s colour limits' % name)
                return
        self.readLimits()
        self.viewer.fig.canvas.draw_idle()
        if applied:
            self.statusMessage.emit('%s scaled %s'
                                    % (self.scaleCombo.currentText(),
                                       ', '.join(applied)))

    def _manualChanged(self, *args):
        if self.viewer is None or self._building:
            return
        if self.scaleCombo.currentText() == 'manual':
            self._applyManual()

    def _applyManual(self):
        lo, hi = self.cmin.value(), self.cmax.value()
        if hi <= lo:
            return
        for name, axes, setter in self._targetPanels():
            fn = getattr(self.viewer, setter, None)
            if fn is None:
                continue
            try:
                fn(lo, hi)
            except Exception:
                reportException(self, 'Setting the %s colour limits' % name)
                return
        self.viewer.fig.canvas.draw_idle()

    def _nudge(self, factor):
        """Scale the top of the range, keeping the bottom where it is."""
        if self.viewer is None:
            return
        # Every panel from its own limits: the single step and the two sums
        # differ by orders of magnitude, and the limits of one saturate the
        # others. Which panels is what 'apply to' says.
        done = []
        for name, axes, setter in self._targetPanels():
            current, fn = self._clim(axes), getattr(self.viewer, setter, None)
            if current is None or fn is None:
                continue
            lo, hi = current
            try:
                fn(lo, lo + max(hi - lo, 1e-12) * factor)
                done.append(name)
            except Exception:
                reportException(self, 'Setting the %s colour limits' % name)
                return
        self._building = True
        self.scaleCombo.setCurrentText('manual')
        for w in (self.cmin, self.cmax):
            w.setEnabled(True)
        self._building = False
        self.readLimits()
        self.viewer.fig.canvas.draw_idle()
        self.statusMessage.emit('colour scale of %s: top %s'
                                % (', '.join(done) or 'no panel', 'raised' if factor > 1 else 'lowered'))

    def _clim(self, axes):
        mesh = getattr(axes, '_pcolormesh', None)
        if mesh is None:
            return None
        try:
            return mesh.get_clim()
        except Exception:
            return None

    def readLimits(self):
        """Show what the panel selected in 'apply to' is currently using."""
        if self.viewer is None:
            return
        panels = self._targetPanels()
        clim = self._clim(panels[0][1]) if panels else None
        if clim is None:
            return
        self._building = True
        self.cmin.setValue(float(clim[0]))
        self.cmax.setValue(float(clim[1]))
        self._building = False

# --------------------------------------------------------------------------- #
#  3D viewer
# --------------------------------------------------------------------------- #

class ViewerTab(QtWidgets.QWidget):
    """DMCpy's Viewer3D, embedded.

    It builds its figure through pyplot and never shows the window, which is
    why opening it appeared to do nothing at all.  The canvas is a Qt widget,
    so the same treatment as the interactive viewer applies: take it out of
    the pyplot window and put it in the tab.

    Binning the whole volume is expensive, so nothing is built until asked.
    """

    statusMessage = Signal(str)

    def __init__(self, main):
        super(ViewerTab, self).__init__()
        self.main = main
        self.viewer = None
        self.toolbar = None
        self._marker = None
        self._overlay = []
        self._building = False
        self._lastRefine = None
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)
        panel = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(panel)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        self.spaceCombo = QtWidgets.QComboBox()
        self.spaceCombo.addItems(['HKL', 'Q (1/AA)'])
        self.spaceCombo.setToolTip(
            'Which space to bin and display in.\n\n'
            'HKL needs a UB, so apply one on the Sample tab first.  Q needs\n'
            'nothing and always works.')
        self.spaceCombo.setCurrentIndex(1)      # Q: it needs nothing, and it is where a UB is found
        self.spaceCombo.currentIndexChanged.connect(self._spaceChanged)
        form.addRow('space', self.spaceCombo)

        self.dqx = spin(0.015, 0.0001, 5.0, 0.005, 4, 110)
        self.dqy = spin(0.015, 0.0001, 5.0, 0.005, 4, 110)
        self.dqz = spin(0.040, 0.0001, 5.0, 0.005, 4, 110)
        tip = ('Bin size along each axis, in whichever space is selected.\n\n'
               'Halving all three multiplies the memory by eight.')
        for name, w in (('dQx', self.dqx), ('dQy', self.dqy), ('dQz', self.dqz)):
            w.setToolTip(tip)
            form.addRow(name, w)

        self.axisCombo = QtWidgets.QComboBox()
        self.axisCombo.addItems(['x', 'y', 'z'])
        self.axisCombo.setCurrentIndex(2)
        self.axisCombo.setToolTip('Which axis to slice along when it opens.')
        form.addRow('slice along', self.axisCombo)

        self.logBox = QtWidgets.QCheckBox('log colour scale')
        form.addRow('', self.logBox)

        self.scaleCombo = QtWidgets.QComboBox()
        self.scaleCombo.addItems(['full range', '1 - 99 %', '5 - 95 %',
                                  '0 - 90 %', 'manual'])
        self.scaleCombo.setCurrentText('1 - 99 %')
        self.scaleCombo.setToolTip(
            'How the colour limits are chosen, from the binned volume.\n\n'
            'Full range puts one hot cell at the top of the scale and leaves\n'
            'every real peak in the dark, which on a 3D volume is worse than\n'
            'on a single image.')
        self.scaleCombo.currentIndexChanged.connect(self._scaleChanged)
        form.addRow('colour', self.scaleCombo)
        self.cmin = spin(0.0, -1e12, 1e12, 0.001, 6, 120)
        self.cmax = spin(1.0, -1e12, 1e12, 0.001, 6, 120)
        for w in (self.cmin, self.cmax):
            w.setEnabled(False)
            w.valueChanged.connect(self._manualScale)
        form.addRow('min', self.cmin)
        form.addRow('max', self.cmax)

        self.ubPeakBox = QtWidgets.QCheckBox('reference peaks')
        self.ubPeakBox.setToolTip(
            'Mark the two reflections the UB is built from, so you can see\n'
            'which peaks were used and whether they sit on real intensity.')
        self.predictedBox = QtWidgets.QCheckBox('predicted peaks')
        self.predictedBox.setChecked(True)      # drawn as soon as there is a UB
        self.predictedBox.setToolTip(
            'Mark every reflection the current UB predicts within reach.\n\n'
            'This is the check that the UB is right: the crosses should land\n'
            'on the peaks. Needs a UB, so apply one on the Sample tab.')
        self.foundBox = QtWidgets.QCheckBox('found peaks')
        self.foundBox.setToolTip(
            'Mark the peaks the search on the UB tab found, so you can see\n'
            'what it took for a peak.\n\n'
            'Filled diamonds are indexed, open ones are not, and a peak you\n'
            'unticked there is left out. Nothing to show until you have\n'
            'pressed Find peaks.')
        self.labelPeaksBox = QtWidgets.QCheckBox('label them')
        self.labelPeaksBox.setChecked(True)
        self.sliceTol = spin(0.05, 0.001, 10.0, 0.01, 3, 120)
        self.sliceTol.setToolTip(
            'Only reflections within this distance of the slice being shown\n'
            'are drawn, in the units of the slice axis.')
        self.satelliteBox = QtWidgets.QCheckBox('predicted satellites')
        self.satelliteBox.setToolTip(
            'Mark where the current UB and the propagation vector of the UB tab\n'
            'put the satellites G + k and G - k of every lattice point in reach.\n\n'
            'Needs a UB and a propagation vector.  The crosses of the lattice\n'
            'points are the upright ones, those of the satellites the slanted.')
        for w in (self.ubPeakBox, self.predictedBox, self.satelliteBox, self.foundBox,
                  self.labelPeaksBox):
            w.toggled.connect(self._drawOverlays)
        self.sliceTol.valueChanged.connect(self._drawOverlays)
        form.addRow('show', self.ubPeakBox)
        form.addRow('', self.predictedBox)
        form.addRow('', self.satelliteBox)
        form.addRow('', self.foundBox)
        form.addRow('', self.labelPeaksBox)
        form.addRow('slice tol.', self.sliceTol)

        self.buildButton = QtWidgets.QPushButton('Build')
        self.buildButton.setToolTip(
            'Bin the volume and show it.  This is the slow step -- the whole\n'
            'detector array is binned into the grid above.')
        self.buildButton.clicked.connect(self.rebuild)
        form.addRow('', self.buildButton)

        form.addRow('', hline())
        form.addRow('', label('alignment', bold=True))
        self.pickButton = QtWidgets.QPushButton('Pick peak on the map')
        self.pickButton.setCheckable(True)
        self.pickButton.setToolTip(
            'Arm the map, then click on a peak.  The click is read as a Q\n'
            'position and marked with a cross.\n\n'
            'Works in Q space without a UB, which is the point: this is how\n'
            'you get the first UB rather than something that needs one.')
        self.pickButton.toggled.connect(self._armPick)
        form.addRow('', self.pickButton)

        self.qEdit = QtWidgets.QLineEdit('')
        self.qEdit.setPlaceholderText('Qx Qy Qz')
        self.qEdit.setToolTip(
            'The picked position, in 1/AA.  Editable if you would rather type\n'
            'it than click.')
        self.qEdit.editingFinished.connect(self._markCurrent)
        form.addRow('Q', self.qEdit)

        self.alignHKLEdit = QtWidgets.QLineEdit('')
        self.alignHKLEdit.setPlaceholderText('H K L')
        self.alignHKLEdit.setToolTip('What this peak is indexed as.')
        form.addRow('HKL', self.alignHKLEdit)

        self.refineButton = QtWidgets.QPushButton('Refine')
        self.refineButton.setToolTip(
            'Cut through the picked position along three directions and take\n'
            'the centre of each: along Q, transverse to Q in the plane, and\n'
            'vertical.\n\n'
            'Those are the resolution axes.  Cutting along Qx, Qy, Qz instead\n'
            'would mix them, so the centre found in one direction would\n'
            'depend on the width in another.  The marker moves to the result.')
        self.refineButton.clicked.connect(self.refinePeak)
        self.showCutsButton = QtWidgets.QPushButton('Show cuts')
        self.showCutsButton.setToolTip(
            'Open the three profiles the refinement measured, with the fitted\n'
            'centre drawn on each -- the only way to tell a real peak from a\n'
            'shoulder that happened to give a number.')
        self.showCutsButton.clicked.connect(self.showCuts)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.refineButton)
        row.addWidget(self.showCutsButton)
        holder = QtWidgets.QWidget()
        holder.setLayout(row)
        form.addRow('', holder)

        row = QtWidgets.QHBoxLayout()
        for text, which in (('Send as peak 1', 1), ('Send as peak 2', 2)):
            b = QtWidgets.QPushButton(text)
            b.setToolTip('Copy this Q and HKL into reference %d on the '
                         'Sample tab.' % which)
            b.clicked.connect(lambda checked=False, w=which: self.sendToUB(w))
            row.addWidget(b)
        b = QtWidgets.QPushButton('Add to UB peaks')
        b.setToolTip('Put this Q into the peak table of the UB tab, with its H K L if one\n'
                     'is given here.  That is how a peak the search missed gets into the\n'
                     'refinement.')
        b.clicked.connect(self.addToPeaks)
        row.addWidget(b)
        holder = QtWidgets.QWidget()
        holder.setLayout(row)
        form.addRow('', holder)

        self.alignReport = QtWidgets.QPlainTextEdit()
        self.alignReport.setReadOnly(True)
        self.alignReport.setFont(monospace())
        self.alignReport.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.alignReport.setMinimumHeight(90)
        form.addRow('', self.alignReport)

        hint = label('Use the slider or the arrow keys to move through the '
                     'stack. Pick a peak, refine it, send it to the Sample '
                     'tab, then do the same for the second one.')
        hint.setWordWrap(True)
        hint.setStyleSheet('color: gray;')
        form.addRow('', hint)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(280)

        self.plotHost = QtWidgets.QWidget()
        self.plotBox = QtWidgets.QVBoxLayout(self.plotHost)
        self.plotBox.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QtWidgets.QLabel(
            'Load some files, then press Build.')
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.placeholder.setStyleSheet('color: gray;')
        self.plotBox.addWidget(self.placeholder)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.plotHost)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        outer.addWidget(split)

    def rlu(self):
        return self.spaceCombo.currentIndex() == 0

    def _spaceChanged(self, *args):
        """Bin sizes that suit HKL are wrong for 1/AA and the other way round."""
        if self.rlu():
            self.dqx.setValue(0.015)
            self.dqy.setValue(0.015)
            self.dqz.setValue(0.040)
        else:
            self.dqx.setValue(0.02)
            self.dqy.setValue(0.02)
            self.dqz.setValue(0.05)

    def discard(self):
        if self.viewer is None:
            return
        fig = getattr(self.viewer, 'figure', None)
        if fig is None and hasattr(self.viewer, 'ax'):
            fig = self.viewer.ax.get_figure()
        if fig is not None:
            canvas = fig.canvas
            self.plotBox.removeWidget(canvas)
            canvas.setParent(None)
            try:
                plt.close(fig)
            except RuntimeError:
                pass
        if self.toolbar is not None:
            self.plotBox.removeWidget(self.toolbar)
            self.toolbar.setParent(None)
            self.toolbar = None
        self.viewer = None
        self._marker = None
        self._overlay = []

    def rebuild(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        if self.rlu() and missingUB(self, 'A viewer'):
            return
        self.discard()
        self.builtRlu = self.rlu()
        try:
            with Busy(self.main, 'binning the volume'):
                self.viewer = ds.Viewer3D(
                    self.dqx.value(), self.dqy.value(), self.dqz.value(),
                    rlu=self.rlu(), axis=2,
                    multiplicationFactor=self.main.sampleTab.monitorScale.value(),
                    log=self.logBox.isChecked(),
                    outputFunction=lambda text: self.statusMessage.emit(str(text)))
                # Viewer3D built directly along x or y keeps the slider and the
                # image of the z geometry and fails; changing the axis
                # afterwards, as its 0/1/2 keys do, rebuilds both.
                if self.axisCombo.currentIndex() != 2:
                    self.viewer.changeAxis(self.axisCombo.currentIndex())
                # Viewer3D opens on its first slice, which along z is the bottom
                # edge of the detector. The scattering plane is where to start.
                edges = np.asarray(self.viewer.Z[0, 0], dtype=float)
                if edges.size > 1:
                    self.viewer.setPlane(int(np.argmin(np.abs(0.5 * (edges[1:] + edges[:-1])))))
        except Exception:
            reportException(self, '3D viewer')
            self.placeholder.setVisible(True)
            return
        fig = getattr(self.viewer, 'figure', None)
        if fig is None and hasattr(self.viewer, 'ax'):
            fig = self.viewer.ax.get_figure()
        if fig is None:
            errorBox(self, APP_NAME, 'The viewer built no figure.')
            return
        self.placeholder.setVisible(False)
        canvas = fig.canvas
        manager = getattr(canvas, 'manager', None)
        if manager is not None and getattr(manager, 'window', None) is not None:
            try:
                manager.window.hide()
            except RuntimeError:
                pass
        canvas.setParent(None)
        self.toolbar = NavigationToolbar(canvas, self.plotHost)
        self.plotBox.addWidget(self.toolbar)
        self.plotBox.addWidget(canvas, 1)
        canvas.setFocusPolicy(QtCore.Qt.StrongFocus)
        canvas.setFocus()
        canvas.mpl_connect('button_press_event', self._clicked)
        self._marker = None
        self._overlay = []
        self._equaliseAxes()
        self._scaleChanged()
        # the markers have to follow the slice, so ride the viewer's own slider;
        # its 0/1/2 keys replace that slider, so hook the new one after a key
        self._hookedSlider = None
        self._hookSlider()
        canvas.mpl_connect('key_release_event', lambda event: self._hookSlider(redraw=True))
        self._markCurrent()
        self._drawOverlays()
        canvas.draw_idle()
        self.statusMessage.emit(
            '3D viewer built in %s' % ('HKL' if self.rlu() else 'Q'))

    # -- colour scale ------------------------------------------------------- #

    def _volume(self):
        data = getattr(self.viewer, 'Data', None)
        if data is None:
            return None
        v = np.asarray(data, dtype=float).ravel()
        v = v[np.isfinite(v)]
        return v if v.size else None

    def _scaleChanged(self, *args):
        if self.viewer is None:
            return
        manual = self.scaleCombo.currentText() == 'manual'
        for w in (self.cmin, self.cmax):
            w.setEnabled(manual)
        if manual:
            self._manualScale()
            return
        values = self._volume()
        if values is None:
            return
        rule = self.scaleCombo.currentText()
        if rule.startswith('full'):
            lo, hi = float(values.min()), float(values.max())
        else:
            a, b = {'1 - 99 %': (1.0, 99.0), '5 - 95 %': (5.0, 95.0),
                    '0 - 90 %': (0.0, 90.0)}[rule]
            lo, hi = [float(x) for x in np.percentile(values, [a, b])]
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                lo, hi = float(values.min()), float(values.max())
        self._applyClim(lo, hi)
        self._building = True
        self.cmin.setValue(lo)
        self.cmax.setValue(hi)
        self._building = False

    def _manualScale(self, *args):
        if self.viewer is None or getattr(self, '_building', False):
            return
        if self.scaleCombo.currentText() != 'manual':
            return
        lo, hi = self.cmin.value(), self.cmax.value()
        if hi > lo:
            self._applyClim(lo, hi)

    def _applyClim(self, lo, hi):
        try:
            self.viewer.caxis = [lo, hi]
        except Exception:
            return
        fig = getattr(self.viewer, 'figure', None) or self.viewer.ax.get_figure()
        fig.canvas.draw_idle()

    # -- overlays ----------------------------------------------------------- #

    def _sliceAxes(self):
        """(order, slice coordinate) for the slice being shown."""
        axis = int(getattr(self.viewer, 'axis', 2))
        order = {2: (0, 1, 2), 1: (0, 2, 1), 0: (1, 2, 0)}.get(axis, (0, 1, 2))
        try:
            return order, float(self.viewer.calculateValue())
        except Exception:
            return order, None

    def viewerPosition(self, q, crystal):
        """Where a Q of 1/AA lands in the viewer's own coordinates.

        binData3D(rlu=True) does pos = sample.ROT @ q: it rotates reciprocal
        space into the projection frame but stays in 1/AA.  It never converts
        to HKL, whatever the axis labels say -- those come from the RLU axes
        applying their own transform for labelling only.

        Plotting a reflection at its raw (H, K, L) therefore puts it in the
        wrong place.  Verified against the data: (1 1 0) is the brightest
        voxel at (1.762, 0.00, 0.00) and ROT @ Q gives (1.741, 0, 0), while
        the raw indices would have put it at (1, 1, 0).
        """
        q = np.asarray(q, dtype=float).ravel()[:3]
        if not self.rlu():
            return q
        rot = getattr(crystal, 'ROT', None)
        if rot is None:
            return q
        return np.asarray(rot, dtype=float).dot(q)

    def overlayPeaks(self):
        """(position, label, kind) for everything to draw on the slice.

        Positions are in the viewer's own coordinates, which are 1/AA in both
        spaces -- rotated into the projection frame when showing rlu.
        """
        out = []
        sample = self.main.sampleTab
        ds = self.main.ds
        if ds is None:
            return out
        crystal = ds[0].sample
        if self.ubPeakBox.isChecked():
            for which, (qEdit, hklEdit) in enumerate(
                    ((sample.q1Edit, sample.hkl1Edit),
                     (sample.q2Edit, sample.hkl2Edit)), start=1):
                try:
                    q = np.asarray(parseVector(qEdit.text()), dtype=float)
                    hkl = parseVector(hklEdit.text())
                except ValueError:
                    continue
                if np.allclose(q, 0):
                    continue
                pos = self.viewerPosition(q, crystal)
                # which of the two it is matters as much as what it is: the
                # UB depends on the pair, so you need to see both and tell
                # them apart
                out.append((pos, 'peak %d: %g %g %g' % ((which,) + tuple(hkl)),
                            'reference%d' % which))
        if self.predictedBox.isChecked() and self.main.sampleTab.ubApplied:
            planner = self.main.plannerTab
            refl = None if getattr(planner, 'nominal', False) else planner.reflections
            if not refl:
                try:
                    df = ds[0]
                    qMin, qMax = dmccore.qRange(df.twoTheta, df.Ki)
                    refl = dmccore.reachableReflections(
                        crystal, df.Ki, qMin, qMax, radius=df.radius,
                        hklMax=dmccore.hklBounds(crystal, qMax))
                except Exception:
                    refl = []
            for r in refl:
                pos = self.viewerPosition(
                    np.array([r['Qx'], r['Qy'], r['Qz']], dtype=float), crystal)
                out.append((pos, '%d %d %d' % (r['H'], r['K'], r['L']),
                            'predicted'))
        if self.satelliteBox.isChecked() and self.main.sampleTab.ubApplied:
            # every satellite the scans reach, from the same list the Integrate
            # tab uses, so a satellite whose lattice point is out of reach is there
            ubTab = self.main.ubTab
            vectors = self.main.sampleTab.propagationVectors(quiet=True)
            if vectors:
                try:
                    ub = np.asarray(crystal.UB, dtype=float)
                    for hkl in Integration.visibleReflections(ds, ub, ubTab.centring.currentText(), vectors):
                        if all(abs(v - round(v)) < 1e-6 for v in hkl):
                            continue
                        pos = self.viewerPosition(ub @ np.asarray(hkl, dtype=float), crystal)
                        out.append((pos, ' '.join('%.3g' % v for v in hkl), 'satellite'))
                except Exception:
                    reportException(self, 'Placing the predicted satellites')
        if self.foundBox.isChecked():
            ubTab = getattr(self.main, 'ubTab', None)
            for peak in getattr(ubTab, 'peaks', None) or []:
                if peak.get('status') in ('rejected', 'not found'):
                    continue
                pos = self.viewerPosition(peak['q'], crystal)
                hkl = peak.get('hkl')
                if hkl is None:
                    out.append((pos, '', 'unindexed'))
                elif peak.get('satellite'):
                    out.append((pos, '%.2f %.2f %.2f' % tuple(hkl), 'found'))
                else:
                    out.append((pos, '%d %d %d' % tuple(hkl), 'found'))
        return out

    def _drawOverlays(self, *args):
        """Redraw the peak markers on whichever slice is showing."""
        for artist in getattr(self, '_overlay', []):
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        self._overlay = []
        if self.viewer is None:
            return
        ax = getattr(self.viewer, 'ax', None)
        if ax is None:
            return
        order, slicePos = self._sliceAxes()
        tol = self.sliceTol.value()
        styles = {'reference1': dict(marker='o', ms=13, mew=2.2,
                                     mec='#c1272d', mfc='none'),
                  'reference2': dict(marker='s', ms=12, mew=2.2,
                                     mec='#e08214', mfc='none'),
                  'predicted': dict(marker='+', ms=10, mew=1.6,
                                    color='#ffffff'),
                  'satellite': dict(marker='x', ms=8, mew=1.6,
                                    color='#7dffd0'),
                  'found': dict(marker='D', ms=7, mew=1.4,
                                mec='#e7298a', mfc='#e7298a'),
                  'unindexed': dict(marker='D', ms=7, mew=1.4,
                                    mec='#e7298a', mfc='none')}
        # The background is the data: dark violet where there is nothing, yellow
        # on a peak. Light markers with a dark rim are readable on both; the
        # dark blue of before was not.
        from matplotlib import patheffects
        rim = [patheffects.withStroke(linewidth=2.6, foreground='black')]
        labelColour = {'reference1': '#ff8a80', 'reference2': '#ffcc80',
                       'predicted': '#ffffff', 'satellite': '#7dffd0', 'found': '#ffb3e0',
                       'unindexed': '#ffb3e0'}
        shown = 0
        for pos, text, kind in self.overlayPeaks():
            if slicePos is not None and abs(pos[order[2]] - slicePos) > tol:
                continue
            x, y = pos[order[0]], pos[order[1]]
            self._overlay.append(
                ax.plot([x], [y], linestyle='none', zorder=90, path_effects=rim,
                        **styles[kind])[0])
            shown += 1
            if self.labelPeaksBox.isChecked() and text and shown <= 60:
                self._overlay.append(
                    ax.annotate(text, (x, y), textcoords='offset points',
                                xytext=(7, 5), zorder=91,
                                fontsize=8 if kind.startswith('reference') else 7,
                                fontweight=('bold' if kind.startswith('reference')
                                            else 'normal'),
                                color=labelColour[kind], path_effects=rim))
        ax.get_figure().canvas.draw_idle()
        if shown:
            self.statusMessage.emit('%d peak%s on this slice'
                                    % (shown, '' if shown == 1 else 's'))

    def _hookSlider(self, redraw=False):
        slider = getattr(self.viewer, 'Energy_slider', None)
        if slider is None or slider is self._hookedSlider:
            return
        try:
            slider.on_changed(lambda value: self._drawOverlays())
        except Exception:
            return
        self._hookedSlider = slider
        if redraw:
            self._drawOverlays()

    def peaksChanged(self):
        """The UB tab found, indexed or unticked peaks: show the new list."""
        if self.viewer is not None:
            self._drawOverlays()

    def showPeak(self, peak):
        """Move to the slice a found peak lies on."""
        ds = self.main.ds
        if self.viewer is None or ds is None:
            return
        order = self._sliceAxes()[0]
        pos = self.viewerPosition(peak['q'], ds[0].sample)
        edges = np.asarray(self.viewer.Z[0, 0], dtype=float)
        centres = 0.5 * (edges[1:] + edges[:-1])
        self.viewer.setPlane(int(np.argmin(np.abs(centres - pos[order[2]]))))
        self._drawOverlays()

    # -- alignment ---------------------------------------------------------- #

    def _armPick(self, on):
        if not on:
            return
        if self.viewer is None:
            self.pickButton.setChecked(False)
            errorBox(self, APP_NAME, 'Build the viewer first.')
            return
        if self.rlu():
            self.pickButton.setChecked(False)
            errorBox(self, APP_NAME,
                     'Picking works in Q space.\n\n'
                     'Switch space to Q, rebuild, and click again -- that is '
                     'the whole point of aligning here: it needs no UB.')
            return
        self.statusMessage.emit('click on a peak in the map')

    def _clicked(self, event):
        if not self.pickButton.isChecked() or self.viewer is None:
            return
        if event.inaxes is None or event.xdata is None:
            return
        q = self._qOfClick(event)
        if q is None:
            return
        self.pickButton.setChecked(False)
        self.qEdit.setText('%.4f %.4f %.4f' % tuple(q))
        self._markCurrent()
        self.statusMessage.emit(
            'picked Q = %.4f %.4f %.4f -- give it an HKL and refine'
            % tuple(q))

    def _qOfClick(self, event):
        """Turn a click on the displayed slice into a full Q.

        The viewer transposes its bins so the two shown axes are X and Y and
        the slice runs along Z; which lab axis each corresponds to depends on
        the slice axis, so the mapping has to be undone here.
        """
        viewer = self.viewer
        try:
            slicePos = float(viewer.calculateValue())
        except Exception:
            return None
        axis = int(getattr(viewer, 'axis', 2))
        # setAxis uses these orderings: the third entry is the slice axis
        order = {2: (0, 1, 2), 1: (0, 2, 1), 0: (1, 2, 0)}.get(axis, (0, 1, 2))
        q = np.zeros(3)
        q[order[0]] = float(event.xdata)
        q[order[1]] = float(event.ydata)
        q[order[2]] = slicePos
        return q

    def currentQ(self):
        try:
            return np.asarray(parseVector(self.qEdit.text()), dtype=float)
        except ValueError:
            return None

    def _markCurrent(self):
        """Draw a cross at the current Q on whichever axes is showing."""
        if self.viewer is None:
            return
        q = self.currentQ()
        ax = getattr(self.viewer, 'ax', None)
        if ax is None:
            return
        marker = getattr(self, '_marker', None)
        if marker is not None:
            try:
                marker.remove()
            except (ValueError, NotImplementedError):
                pass
            self._marker = None
        if q is None:
            self.viewer.fig.canvas.draw_idle() if hasattr(self.viewer, 'fig') \
                else ax.get_figure().canvas.draw_idle()
            return
        axis = int(getattr(self.viewer, 'axis', 2))
        order = {2: (0, 1, 2), 1: (0, 2, 1), 0: (1, 2, 0)}.get(axis, (0, 1, 2))
        x, y = q[order[0]], q[order[1]]
        self._marker = ax.plot([x], [y], marker='+', ms=14, mew=2.0,
                               color='#c1272d', zorder=100, linestyle='none')[0]
        ax.get_figure().canvas.draw_idle()

    def refinePeak(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        q = self.currentQ()
        if q is None:
            errorBox(self, APP_NAME,
                     'Pick a peak first, or type Qx Qy Qz.')
            return
        try:
            with Busy(self.main, 'refining the peak'):
                result = dmccore.refinePeak(ds, q)
        except Exception:
            reportException(self, 'Refining')
            return
        self._lastRefine = result
        lines = []
        for name in dmccore.DIRECTION_NAMES:
            cut = result['cuts'].get(name, {})
            if 'error' in cut:
                lines.append('%-11s %s' % (name, cut['error']))
            else:
                lines.append('%-11s centre %+.4f  width %.4f  peak/median %.0f'
                             % (name, cut['centre'], cut['sigma'],
                                cut['ratio']))
        if result['ok']:
            self.qEdit.setText('%.4f %.4f %.4f' % tuple(result['q']))
            self._markCurrent()
            lines.append('')
            lines.append('moved by %.4f 1/AA'
                         % float(np.linalg.norm(result['shift'])))
            # which reflection can this be? Its length says, for the cell of
            # the Sample tab; the user should not have to work it out
            length = float(np.linalg.norm(result['q']))
            fits = sameLength(UB.bMatrix(self.main.sampleTab.unitCell()), length)
            lines.append('|Q| = %.4f 1/AA: %s' % (length, (
                'for the cell of the Sample tab that is ' + ', '.join(
                    '%s (%.4f)' % (name, q) for name, q in fits[:5]) + ' or one of their equivalents')
                if fits else 'no reflection of the cell of the Sample tab has that length'))
            self.statusMessage.emit(
                'refined using %s' % ', '.join(result['used']))
        else:
            lines.append('')
            lines.append('nothing moved: no direction had a peak')
            self.statusMessage.emit(
                'refine found no peak here -- pick closer, or widen the cut')
        self.alignReport.setPlainText('\n'.join(lines))

    def showCuts(self):
        """Open the three refinement cuts so the fit can be judged by eye.

        A refinement that returns a number is not the same as a refinement
        that is right: a shoulder, a neighbouring peak or a flat profile all
        give an answer.  Seeing the three profiles with the fitted centre on
        them is the only honest check.
        """
        result = getattr(self, '_lastRefine', None)
        if result is None:
            errorBox(self, APP_NAME, 'Refine a peak first.')
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Refinement cuts')
        dialog.resize(900, 720)
        box = QtWidgets.QVBoxLayout(dialog)
        canvas = Canvas(dialog, 7.5, 7.5)
        box.addWidget(canvas, 1)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        save = QtWidgets.QPushButton('Save figure...')
        save.clicked.connect(lambda: canvas.savePDF(dialog, 'refinement.pdf'))
        row.addWidget(save)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(dialog.accept)
        row.addWidget(close)
        box.addLayout(row)

        fig = canvas.figure
        axes = fig.subplots(3, 1)
        for ax, name in zip(np.atleast_1d(axes), dmccore.DIRECTION_NAMES):
            cut = result['cuts'].get(name, {})
            x = cut.get('offsets')
            y = cut.get('intensity')
            if x is None or y is None or not len(x):
                ax.text(0.5, 0.5, '%s: %s' % (name, cut.get('error', 'no data')),
                        transform=ax.transAxes, ha='center', va='center',
                        color='0.4')
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            err = cut.get('error_bars', cut.get('error'))
            if isinstance(err, np.ndarray) and err.shape == np.shape(y):
                ax.errorbar(x, y, yerr=err, fmt='o', ms=3, mfc='none',
                            color='tab:blue', elinewidth=0.7, capsize=1.5)
            else:
                ax.plot(x, y, 'o', ms=3, mfc='none', color='tab:blue')
            centre = cut.get('centre')
            method = cut.get('method', '')
            if centre is not None:
                ax.axvline(centre, color=C_COUNT, lw=1.2)
                base = cut.get('base', float(np.nanmedian(y)))
                height = cut.get('height', float(np.nanmax(y) - base))
                width = cut.get('sigma', 0.0) or 0.0
                grid = np.linspace(np.min(x), np.max(x), 400)
                if method == 'gauss' and width > 0:
                    ax.plot(grid, base + height *
                            np.exp(-(grid - centre) ** 2 / (2 * width ** 2)),
                            '-', color=C_COUNT, lw=1.0)
                elif method == 'flatTop' and width > 0:
                    # the edges are what was measured, so show them
                    for edge in (centre - width, centre + width):
                        ax.axvline(edge, color=C_COUNT, lw=0.8, ls=':')
                    ax.axhline(base + 0.5 * height, color='0.6', lw=0.8, ls='--')
            ax.axvline(0.0, color='0.6', lw=0.8, ls='--')
            used = 'used' if cut.get('used') else 'NOT used'
            ax.set_ylabel('intensity')
            ax.set_title('%s  --  %s, centre %+.4f, peak/median %.0f  (%s)'
                         % (name, method or 'no fit', centre if centre is not None
                            else float('nan'), cut.get('ratio', 0.0), used),
                         fontsize=8)
            ax.tick_params(direction='in')
        np.atleast_1d(axes)[-1].set_xlabel(
            r'offset from the starting point (1/$\mathrm{\AA}$).  '
            r'The dashed line is where you clicked.')
        canvas.draw()
        dialog.exec_()

    def sendToUB(self, which):
        q = self.currentQ()
        if q is None:
            errorBox(self, APP_NAME, 'No Q to send.')
            return
        try:
            hkl = parseVector(self.alignHKLEdit.text())
        except ValueError:
            errorBox(self, APP_NAME,
                     'Give the indices of this peak as H K L first.')
            return
        sample = self.main.sampleTab
        qText = '%.4f %.4f %.4f' % tuple(q)
        hklText = '%g %g %g' % tuple(hkl)
        if which == 1:
            sample.q1Edit.setText(qText)
            sample.hkl1Edit.setText(hklText)
        else:
            sample.q2Edit.setText(qText)
            sample.hkl2Edit.setText(hklText)
        self.statusMessage.emit(
            'sent to the Sample tab as peak %d: %s = %s' % (which, hklText, qText))

    def addToPeaks(self):
        q = self.currentQ()
        if q is None:
            errorBox(self, APP_NAME, 'No Q to send.')
            return
        try:
            hkl = parseVector(self.alignHKLEdit.text()) if self.alignHKLEdit.text().strip() else None
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        self.main.ubTab.addPeak(q, hkl)
        self.statusMessage.emit('added to the UB peak table: %.4f %.4f %.4f' % tuple(q))

    def _equaliseAxes(self):
        """One 1/AA across must be one 1/AA up, in Q space too.

        With rlu=True DMCpy builds RLU axes and those already set aspect 1.
        With rlu=False it passes no axes at all, so the viewer makes plain
        ones and nothing constrains them -- which stretches reciprocal space
        by whatever the window happens to be shaped like.
        """
        if self.viewer is None or self.rlu():
            return
        for ax in getattr(self.viewer, '_axes', []) or []:
            try:
                ax.set_aspect('equal')
                ax.set_anchor('C')
            except Exception:
                pass


# --------------------------------------------------------------------------- #
#  2D cut
# --------------------------------------------------------------------------- #

class Cut2DTab(QtWidgets.QWidget):

    statusMessage = Signal(str)

    def __init__(self, main):
        super(Cut2DTab, self).__init__()
        self.main = main
        self.result = None
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('plane')
        grid = QtWidgets.QGridLayout(box)
        self.p1Edit = QtWidgets.QLineEdit('0 0 0')
        self.p2Edit = QtWidgets.QLineEdit('1 0 0')
        self.p3Edit = QtWidgets.QLineEdit('0 1 0')
        tip = ('Three points that define the plane, as H K L (or Qx Qy Qz if the\n'
               'rlu box is unticked).  The first is the origin, the second sets\n'
               'the x direction, the third completes the plane.')
        grid.addWidget(pair('P1', self.p1Edit, tip), 0, 0)
        grid.addWidget(pair('P2', self.p2Edit, tip), 1, 0)
        grid.addWidget(pair('P3', self.p3Edit, tip), 2, 0)
        self.width = spin(0.5, 0.0001, 100.0, 0.05, 4, 100)
        self.width.setToolTip(
            'Total thickness of the slab collapsed onto the plane, out of plane.')
        grid.addWidget(pair('width', self.width), 3, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('binning')
        grid = QtWidgets.QGridLayout(box)
        self.dQx = spin(0.01, 0.0001, 5.0, 0.005, 4, 100)
        self.dQy = spin(0.01, 0.0001, 5.0, 0.005, 4, 100)
        grid.addWidget(pair('dQx', self.dQx), 0, 0)
        grid.addWidget(pair('dQy', self.dQy), 0, 1)
        self.rluBox = QtWidgets.QCheckBox('reciprocal lattice units')
        self.rluBox.setChecked(True)
        self.rluBox.setToolTip(
            'How the three points and the bin sizes are read: ticked means\n'
            'HKL, unticked means 1/AA.\n\n'
            'It does not change the axes of the figure.  cutQPlane always\n'
            'works in the plane\'s own metric frame, so the plot is in 1/AA\n'
            'either way, and the aspect ratio is always equal.')
        grid.addWidget(self.rluBox, 1, 0, 1, 2)
        self.steps = spin(151, 1, 100000, 1, None, 100)
        self.steps.setToolTip(
            'How many A3 steps to process at once.  Lower it if memory is tight.')
        grid.addWidget(pair('steps', self.steps), 2, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('colour')
        grid = QtWidgets.QGridLayout(box)
        self.autoScale = QtWidgets.QCheckBox('auto')
        self.autoScale.setChecked(True)
        self.autoScale.setToolTip(
            'Scale the colour map to the data.  Untick to set the limits by hand.')
        self.cmin = spin(0.0, -1e12, 1e12, 0.001, 6, 110)
        self.cmax = spin(1.0, -1e12, 1e12, 0.001, 6, 110)
        self.logBox = QtWidgets.QCheckBox('log colour scale')
        grid.addWidget(self.autoScale, 0, 0)
        grid.addWidget(pair('min', self.cmin), 1, 0)
        grid.addWidget(pair('max', self.cmax), 1, 1)
        grid.addWidget(self.logBox, 2, 0)
        side.addWidget(box)
        self.autoScale.toggled.connect(
            lambda on: [w.setEnabled(not on) for w in (self.cmin, self.cmax)])
        self.cmin.setEnabled(False)
        self.cmax.setEnabled(False)
        for w in (self.autoScale, self.logBox):
            w.toggled.connect(self._recolour)
        for w in (self.cmin, self.cmax):
            w.valueChanged.connect(self._recolour)

        self.cutButton = QtWidgets.QPushButton('Cut')
        self.cutButton.clicked.connect(self.cut)
        side.addWidget(self.cutButton)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Save figure...')
        b.clicked.connect(lambda: self.canvas.savePDF(self, 'cut2d.pdf'))
        row.addWidget(b)
        b = QtWidgets.QPushButton('Export data...')
        b.setToolTip('Write the binned arrays to a .npz next to a name you choose.')
        b.clicked.connect(self.export)
        row.addWidget(b)
        side.addLayout(row)
        side.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        self.canvas = Canvas(self, 8.0, 6.0)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        outer.addWidget(split)

    def cut(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        try:
            points = np.array([parseVector(self.p1Edit.text()),
                               parseVector(self.p2Edit.text()),
                               parseVector(self.p3Edit.text())])
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        if self.rluBox.isChecked() and missingUB(self, 'A cut'):
            return
        self.resultRlu = self.rluBox.isChecked()
        self.settings = self.main.provenance(
            made='DataSet.cutQPlane', points=points.tolist(), width=self.width.value(),
            dQx=self.dQx.value(), dQy=self.dQy.value(), rlu=self.resultRlu, steps=int(self.steps.value()))
        try:
            with Busy(self.main, 'cutting the plane'):
                out = ds.cutQPlane(points=points, width=self.width.value(),
                                   dQx=self.dQx.value(), dQy=self.dQy.value(),
                                   rlu=self.rluBox.isChecked(),
                                   steps=self.steps.value())
        except Exception:
            reportException(self, '2D cut')
            return
        self.result = out
        self._plot()
        self.statusMessage.emit('2D cut done')

    def _intensity(self):
        """Normalised intensity and the Qx, Qy meshes from a cutQPlane result.

        cutQPlane returns bins as two 2-D meshgrids, not as 1-D bin edges, and
        the normalisation DMCpy itself applies in plotQPlane is
        intensity * NormCount / (monitorCount * Normalization) -- not a plain
        divide by the monitor.
        """
        data, bins = self.result[0], self.result[1]
        intensity, monitorCount, normalization, normCount = data
        with np.errstate(divide='ignore', invalid='ignore'):
            I = np.divide(np.asarray(intensity) * np.asarray(normCount),
                          np.asarray(monitorCount) * np.asarray(normalization))
        I = np.asarray(I, dtype=float) * float(self.settings.get('intensityPerMonitor', 1.0))
        I[np.asarray(normCount) == 0] = np.nan
        return I, bins

    def _plot(self):
        if self.result is None:
            return
        self.canvas.clear()
        fig = self.canvas.figure
        ax = self._latticeAxes(fig) if getattr(self, 'resultRlu', False) else None
        lattice = ax is not None
        if ax is None:
            ax = fig.add_subplot(111)
        I, bins = self._intensity()
        Qx, Qy = bins
        norm = None
        kwargs = {}
        if self.logBox.isChecked():
            from matplotlib.colors import LogNorm
            lo, hi = self._limits(I)
            positive = I[np.isfinite(I) & (I > 0)]
            if lo is None or lo <= 0:
                lo = positive.min() if positive.size else 1e-12
            if hi is None or hi <= lo:
                hi = positive.max() if positive.size else 1.0
            norm = LogNorm(vmin=lo, vmax=hi)
        else:
            lo, hi = self._limits(I)
            if lo is not None:
                kwargs['vmin'] = lo
            if hi is not None:
                kwargs['vmax'] = hi
        if lattice:
            ax.grid(False)
        self.mesh = ax.pcolormesh(Qx, Qy, I, norm=norm, zorder=10, **kwargs)
        if lattice:
            # the grid of the reciprocal lattice over the data, as plotQPlane has it
            ax.grid(True, zorder=20, color='white', alpha=0.35, linewidth=0.6)
        else:
            # cutQPlane works in the plane's own metric frame, so these are 1/AA
            ax.set_xlabel(r'$Q_x$ in the plane (1/$\mathrm{\AA}$)')
            ax.set_ylabel(r'$Q_y$ in the plane (1/$\mathrm{\AA}$)')
        # never optional: unequal axes make a reciprocal-space map lie about
        # angles and distances.  Anchor it centrally, or an equal-aspect axes
        # drifts to whichever edge the layout leaves room at.
        ax.set_aspect('equal')
        bar = fig.colorbar(self.mesh, ax=ax, fraction=0.046, pad=0.03)
        bar.set_label('normalised intensity', fontsize=9)
        bar.ax.tick_params(labelsize=8, direction='in')
        # after the colourbar, not before: adding it re-lays the axes out and
        # throws an earlier anchor away, which left the map jammed against the
        # right-hand edge with a band of white on the left
        ax.set_anchor('C')
        self.canvas.draw()

    def _latticeAxes(self, fig):
        """DMCpy's reciprocal-lattice axes for the plane of the cut: the data
        stay in 1/AA, so angles are true, and the ticks and the grid are those
        of the lattice, also when it is not orthogonal. Built as
        DataSet.plotQPlane builds them. None if that fails; the cut is then
        drawn on plain Q axes."""
        import copy
        from DMCpy import _tools
        try:
            ds = self.main.ds
            points = np.asarray(self.settings['points'], dtype=float)
            sample = copy.deepcopy(ds[0].sample)
            p1, p2 = points[1] - points[0], points[2] - points[0]
            sample.P1, sample.P2 = p1, p2
            sample.P3 = _tools.LengthOrder(np.dot(np.linalg.inv(sample.B),
                                                  np.cross(np.dot(sample.B, p1), np.dot(sample.B, p2))))
            sample.projectionVectors = np.array([sample.P1, sample.P2, sample.P3]).T
            sample.ROT = self.result[2]
            ax = ds.createRLUAxes(sample=sample, figure=fig)
            ax._step = self.result[3]
            return ax
        except Exception:
            self.statusMessage.emit('the reciprocal-lattice axes could not be made; drawn in Q instead')
            for extra in list(fig.axes):
                fig.delaxes(extra)
            return None

    def _limits(self, I):
        """(vmin, vmax), or (None, None) when the scale is automatic."""
        if self.autoScale.isChecked():
            return None, None
        return self.cmin.value(), self.cmax.value()

    def _recolour(self):
        if self.result is not None:
            self._plot()

    def export(self):
        if self.result is None:
            errorBox(self, APP_NAME, 'Nothing to export -- make a cut first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export 2D cut', 'cut2d.npz', 'NumPy archive (*.npz)')
        if not path:
            return
        data = self.result[0]
        I, bins = self._intensity()
        # Qx, Qy are in the frame of the plane: rotation and translation take a
        # position in the sample frame (1/AA) into it, so the map can be placed
        np.savez(path, intensity=data[0], monitorCount=data[1],
                 normalization=data[2], normCount=data[3],
                 Qx=bins[0], Qy=bins[1], normalised=I,
                 rotation=np.asarray(self.result[2], dtype=float),
                 translation=np.asarray(self.result[3], dtype=float),
                 provenance=json.dumps(self.settings))
        self.statusMessage.emit('exported %s' % os.path.basename(path))


# --------------------------------------------------------------------------- #
#  1D cut
# --------------------------------------------------------------------------- #

class Cut1DTab(QtWidgets.QWidget):

    statusMessage = Signal(str)

    AXES_HKL = ['H', 'K', 'L']
    AXES_Q = ['Qx', 'Qy', 'Qz']

    def __init__(self, main):
        super(Cut1DTab, self).__init__()
        self.main = main
        self.result = None
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('line')
        grid = QtWidgets.QGridLayout(box)
        self.p1Edit = QtWidgets.QLineEdit('0 0 0')
        self.p2Edit = QtWidgets.QLineEdit('0 0 1')
        tip = ('Start and end of the cut, as H K L (or Qx Qy Qz if rlu is off).')
        grid.addWidget(pair('from', self.p1Edit, tip), 0, 0)
        grid.addWidget(pair('to', self.p2Edit, tip), 1, 0)
        self.width = spin(0.05, 0.0001, 100.0, 0.01, 4, 100)
        self.width.setToolTip('Diameter of the integration cylinder, in 1/AA.')
        self.widthZ = spin(0.05, 0.0001, 100.0, 0.01, 4, 100)
        self.widthZ.setToolTip('Integration width along Qz, in 1/AA.')
        self.stepSize = spin(0.01, 0.00001, 10.0, 0.005, 5, 100)
        self.stepSize.setToolTip('Bin size along the cut.')
        grid.addWidget(pair('width', self.width), 2, 0)
        grid.addWidget(pair('widthZ', self.widthZ), 3, 0)
        grid.addWidget(pair('step', self.stepSize), 4, 0)
        self.rluBox = QtWidgets.QCheckBox('reciprocal lattice units')
        self.rluBox.setChecked(True)
        grid.addWidget(self.rluBox, 5, 0)
        self.optimizeBox = QtWidgets.QCheckBox('optimize')
        self.optimizeBox.setToolTip(
            'DMCpy\'s bounding-box prefilter.  Left off by default: on the\n'
            'tutorial data it is currently slower than leaving it off, because\n'
            'the A3 part of the box does not match the scan.')
        grid.addWidget(self.optimizeBox, 6, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('plot')
        grid = QtWidgets.QGridLayout(box)
        self.xAxis = QtWidgets.QComboBox()
        self.resultNames = self.AXES_HKL
        self.xAxis.addItems(self.AXES_HKL + ['distance', 'all three'])
        self.xAxis.setCurrentIndex(4)
        self.xAxis.setToolTip('What to put on x: one component of the position, the distance along the cut,' + chr(10) +
                              'or all three components under every tick.')
        self.xAxis.currentIndexChanged.connect(self._replot)
        self.yScale = QtWidgets.QComboBox()
        self.yScale.addItems(['linear', 'log', 'sqrt'])
        self.yScale.setToolTip(
            'A background-subtracted cut runs through zero, where a plain log\n'
            'is undefined.  Rather than drop those points, log falls back to\n'
            'symlog with a linear region around zero, and sqrt becomes\n'
            'sign(y)*sqrt(|y|).  Only the axis is warped; the numbers you\n'
            'export are untouched.')
        self.yScale.currentIndexChanged.connect(self._replot)
        self.errorBars = QtWidgets.QCheckBox('error bars')
        self.errorBars.setChecked(True)
        self.errorBars.toggled.connect(self._replot)
        self.xLimEdit = QtWidgets.QLineEdit()
        self.xLimEdit.setPlaceholderText('auto, or  -0.5 0.5')
        self.yLimEdit = QtWidgets.QLineEdit()
        self.yLimEdit.setPlaceholderText('auto')
        for w in (self.xLimEdit, self.yLimEdit):
            w.editingFinished.connect(self._replot)
        grid.addWidget(pair('x axis', self.xAxis), 0, 0)
        grid.addWidget(pair('y scale', self.yScale), 1, 0)
        grid.addWidget(self.errorBars, 2, 0)
        grid.addWidget(label('x limits'), 3, 0)
        grid.addWidget(self.xLimEdit, 4, 0)
        grid.addWidget(label('y limits'), 5, 0)
        grid.addWidget(self.yLimEdit, 6, 0)
        side.addWidget(box)

        self.cutButton = QtWidgets.QPushButton('Cut')
        self.cutButton.clicked.connect(self.cut)
        side.addWidget(self.cutButton)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Save figure...')
        b.clicked.connect(lambda: self.canvas.savePDF(self, 'cut1d.pdf'))
        row.addWidget(b)
        b = QtWidgets.QPushButton('Export data...')
        b.clicked.connect(self.export)
        row.addWidget(b)
        side.addLayout(row)
        side.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        self.canvas = Canvas(self, 8.0, 5.0)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        outer.addWidget(split)

    def cut(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        try:
            # arrays, not lists: with rlu=False cut1D subtracts the two points
            # directly, and a plain list raises TypeError
            P1 = np.asarray(parseVector(self.p1Edit.text()), dtype=float)
            P2 = np.asarray(parseVector(self.p2Edit.text()), dtype=float)
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        if np.allclose(P1, P2):
            errorBox(self, APP_NAME, 'The two ends of the cut are the same point.')
            return
        rlu = self.rluBox.isChecked()
        if rlu and missingUB(self, 'A cut'):
            return
        self.resultRlu = rlu
        self.settings = self.main.provenance(
            made='DataSet.cut1D', P1=P1.tolist(), P2=P2.tolist(), rlu=rlu, stepSize=self.stepSize.value(),
            width=self.width.value(), widthZ=self.widthZ.value())
        try:
            with Busy(self.main, 'cutting the line'):
                pos, I, err = ds.cut1D(P1, P2, rlu=rlu,
                                       stepSize=self.stepSize.value(),
                                       width=self.width.value(),
                                       widthZ=self.widthZ.value(),
                                       optimize=self.optimizeBox.isChecked())
        except Exception:
            reportException(self, '1D cut')
            return
        scale = float(self.settings.get('intensityPerMonitor', 1.0))
        I, err = np.asarray(I, dtype=float) * scale, np.asarray(err, dtype=float) * scale
        self.result = (np.asarray(pos), np.asarray(I), np.asarray(err))
        # the positions are in what the cut was made in, whatever the box says later
        names = self.AXES_HKL if rlu else self.AXES_Q
        if [self.xAxis.itemText(i) for i in range(3)] != names:
            index = self.xAxis.currentIndex()
            self.xAxis.blockSignals(True)
            self.xAxis.clear()
            self.xAxis.addItems(names + ['distance', 'all three'])
            self.xAxis.setCurrentIndex(index)
            self.xAxis.blockSignals(False)
        self.resultNames = names
        self._replot()
        good = np.isfinite(I)
        self.statusMessage.emit('1D cut done, %d of %d bins with data'
                                % (int(good.sum()), I.size))

    def _xData(self):
        pos = self.result[0]
        index = self.xAxis.currentIndex()
        if index >= 3:
            d = pos - pos[:, :1]
            return np.sqrt((d ** 2).sum(axis=0)), 'distance along cut'
        name = self.resultNames[index]
        return pos[index], name if self.resultNames is self.AXES_HKL else name + ' (1/AA)'

    def _replot(self):
        if self.result is None:
            return
        self.canvas.clear()
        ax = self.canvas.figure.add_subplot(111)
        x, xlabel = self._xData()
        pos, I, err = self.result
        if self.errorBars.isChecked():
            ax.errorbar(x, I, yerr=err, fmt='o-', ms=3.5, mfc='white',
                        color='tab:blue', elinewidth=0.7, capsize=1.5)
        else:
            ax.plot(x, I, 'o-', ms=3.5, mfc='none', color='tab:blue')
        scale = applyScale(ax, 'y', self.yScale.currentText(), I)
        if self.xAxis.currentIndex() == 4:
            # All three under every tick, as DataSet.plotCut1D does: where
            # along the cut one is in H, K and L at once.
            from matplotlib.ticker import FuncFormatter
            names = self.resultNames
            along = np.argsort(x)

            def three(value, _position, x=x[along], pos=pos[:, along]):
                return '\n'.join('%.3f' % (round(float(np.interp(value, x, row)), 3) + 0.0) for row in pos)

            ax.xaxis.set_major_formatter(FuncFormatter(three))
            ax.annotate('\n'.join(names), xy=(0.0, 0.0), xycoords='axes fraction', xytext=(-10, -5),
                        textcoords='offset points', ha='right', va='top', fontsize=9)
            ax.set_xlabel('')
            self.canvas.figure.subplots_adjust(bottom=0.2)
        else:
            ax.set_xlabel(xlabel)
        ax.set_ylabel('normalised intensity')
        limits = parseLimits(self.xLimEdit.text())
        if limits:
            ax.set_xlim(*limits)
        limits = parseLimits(self.yLimEdit.text())
        if limits:
            ax.set_ylim(*limits)
        self.canvas.draw()
        if scale == 'symlog':
            self.statusMessage.emit(
                'the intensity runs through zero, so y is on a symlog axis '
                'with a linear region around zero rather than a plain log')

    def export(self):
        if self.result is None:
            errorBox(self, APP_NAME, 'Nothing to export -- make a cut first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export 1D cut', 'cut1d.dat',
            'Text (*.dat *.txt);;NumPy archive (*.npz)')
        if not path:
            return
        pos, I, err = self.result
        if path.lower().endswith('.npz'):
            np.savez(path, position=pos, intensity=I, error=err, provenance=json.dumps(self.settings))
        else:
            x, xlabel = self._xData()
            head = '\n'.join('%s: %s' % (key, json.dumps(value)) for key, value in sorted(self.settings.items()))
            head += ('\n%s  %s  intensity  error' % (xlabel, '  '.join(self.resultNames)))
            np.savetxt(path, np.column_stack([x, pos[0], pos[1], pos[2], I, err]),
                       header=head)
        self.statusMessage.emit('exported %s' % os.path.basename(path))


# --------------------------------------------------------------------------- #
#  Measurement
# --------------------------------------------------------------------------- #

REGION_COLUMNS = [('label', 'label', None),
                  ('a3Start', 'A3 from', '{0:.2f}'),
                  ('a3Stop', 'A3 to', '{0:.2f}'),
                  ('a3Step', 'dA3', '{0:.3f}'),
                  ('preset', 'preset', '{0:.0f}')]


class MeasurementTab(QtWidgets.QWidget):
    """Turn planned regions into a script.

    The shape of a DMC measurement is fixed: put the sample environment where
    it should be, wait for it to settle, then run A3 scans counting to a
    monitor preset, and repeat over whatever temperatures or fields are wanted.
    That is what this builds.

    The command names are a template, not verified syntax -- scanCommand is
    empty in every numor, so there is nothing in the data to copy.  They are
    editable, and the generated script says so at the top.
    """

    statusMessage = Signal(str)

    def __init__(self, main):
        super(MeasurementTab, self).__init__()
        self.main = main
        self._building = False
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('cryostat conditions')
        grid = QtWidgets.QGridLayout(box)
        self.tempEdit = QtWidgets.QLineEdit()
        self.tempEdit.setPlaceholderText('e.g.  1.5, 5, 10, 20')
        self.tempEdit.setToolTip(
            'Temperatures to loop over, in K, separated by commas or spaces.\n'
            'Leave empty to measure at whatever the cryostat is already at.')
        self.fieldEdit = QtWidgets.QLineEdit()
        self.fieldEdit.setPlaceholderText('e.g.  0, 1, 2')
        self.fieldEdit.setToolTip(
            'Fields to loop over, in T.  Leave empty for no field loop.\n\n'
            'Given both temperatures and fields, every combination is\n'
            'measured, fields innermost.')
        self.settleSpin = spin(300.0, 0.0, 1e6, 30.0, 0, 100)
        self.settleSpin.setToolTip(
            'Seconds to wait after setting a temperature or field, before\n'
            'counting.  This is the sleep that keeps you from measuring while\n'
            'the sample is still drifting.')
        self.sleepSpin = spin(0.0, 0.0, 1e6, 30.0, 0, 100)
        self.sleepSpin.setToolTip('Extra seconds to wait after each A3 scan.')
        grid.addWidget(label('temperatures (K)'), 0, 0)
        grid.addWidget(self.tempEdit, 1, 0)
        grid.addWidget(label('fields (T)'), 2, 0)
        grid.addWidget(self.fieldEdit, 3, 0)
        grid.addWidget(pair('settle (s)', self.settleSpin), 4, 0)
        grid.addWidget(pair('sleep after scan (s)', self.sleepSpin), 5, 0)
        self.orderCombo = QtWidgets.QComboBox()
        self.orderCombo.addItems(['condition outer, regions inner',
                                  'region outer, conditions inner'])
        self.orderCombo.setToolTip(
            'Condition outer sets the temperature once and measures every\n'
            'region there before moving on -- almost always what you want,\n'
            'because changing temperature is the slow part.')
        grid.addWidget(self.orderCombo, 6, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('counting')
        grid = QtWidgets.QGridLayout(box)
        self.rateSpin = spin(dmccore.DEFAULT_MONITOR_RATE, 0.1, 1e6, 10.0, 1, 100)
        self.rateSpin.setToolTip(
            'Monitor counts per second, used only for the time estimate.\n\n'
            'The default of 300 is what real DMC scans show: preset 4000 took\n'
            '13.3 s per step and preset 11000 took 36.7 s, both about 300/s.\n'
            'It depends on the wavelength and the beam, so adjust it.')
        grid.addWidget(pair('monitor / s', self.rateSpin), 0, 0)
        self.tRateSpin = spin(dmccore.DEFAULT_T_RATE, 0.001, 1e4, 0.5, 3, 100)
        self.tRateSpin.setToolTip(
            'Nominal cryostat ramp rate, K per minute.  Used to work out how\n'
            'long driving between temperatures costs, which is otherwise\n'
            'invisible in the plan.')
        self.bRateSpin = spin(dmccore.DEFAULT_B_RATE, 0.001, 1e4, 0.1, 3, 100)
        self.bRateSpin.setToolTip(
            'Nominal magnet ramp rate, T per minute.')
        grid.addWidget(pair('K / min', self.tRateSpin), 1, 0)
        grid.addWidget(pair('T / min', self.bRateSpin), 2, 0)
        note = label('Ramp rates are nominal, so the total is a lower bound.')
        note.setWordWrap(True)
        note.setStyleSheet('color: gray;')
        grid.addWidget(note, 3, 0)
        side.addWidget(box)

        box = QtWidgets.QGroupBox('commands')
        grid = QtWidgets.QGridLayout(box)
        warn = label('Templates, not verified syntax -- check them against '
                     'the instrument.')
        warn.setWordWrap(True)
        warn.setStyleSheet('color: #c62828;')
        grid.addWidget(warn, 0, 0)
        self.templateEdits = {}
        for i, (key, text) in enumerate(
                [('setTemperature', 'set T'), ('setField', 'set B'),
                 ('sleep', 'sleep'), ('scan', 'A3 scan'),
                 ('comment', 'comment')]):
            edit = QtWidgets.QLineEdit(dmccore.DEFAULT_TEMPLATES[key])
            edit.setToolTip('Fields available: %s'
                            % ', '.join('{%s}' % f
                                        for f in dmccore.TEMPLATE_FIELDS[key]))
            edit.editingFinished.connect(self.refresh)
            self.templateEdits[key] = edit
            grid.addWidget(label(text), 1 + 2 * i, 0)
            grid.addWidget(edit, 2 + 2 * i, 0)
        reset = QtWidgets.QPushButton('reset templates')
        reset.clicked.connect(self._resetTemplates)
        grid.addWidget(reset, 12, 0)
        side.addWidget(box)
        side.addStretch(1)

        for w in (self.tempEdit, self.fieldEdit):
            w.editingFinished.connect(self.refresh)
        for w in (self.settleSpin, self.sleepSpin, self.rateSpin,
                  self.tRateSpin, self.bRateSpin):
            w.valueChanged.connect(self.refresh)
        self.orderCombo.currentIndexChanged.connect(self.refresh)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)

        centre = QtWidgets.QWidget()
        centre.setMinimumWidth(420)
        centreBox = QtWidgets.QVBoxLayout(centre)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('regions to scan', bold=True))
        row.addStretch(1)
        for text, slot, tip in (
                ('Add', self._addBlank, 'Add an empty region to fill in by hand.'),
                ('Remove', self._removeSelected, 'Remove the selected regions.'),
                ('Up', lambda: self._move(-1), 'Move the selected region earlier.'),
                ('Down', lambda: self._move(1), 'Move it later.'),
                ('Clear', self._clear, 'Remove every region.')):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        centreBox.addLayout(row)

        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(len(REGION_COLUMNS) + 2)
        self.table.setHorizontalHeaderLabels(
            [c[1] for c in REGION_COLUMNS] + ['points', 'time'])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._itemChanged)



        self.script = QtWidgets.QPlainTextEdit()
        self.script.setReadOnly(True)
        self.script.setFont(monospace(9))
        self.script.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)

        # The log lives here rather than in a notebook because what was
        # actually measured, and what went wrong while measuring it, only
        # makes sense next to the plan it departed from.
        logHost = QtWidgets.QWidget()
        logBox = QtWidgets.QVBoxLayout(logHost)
        logBox.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('log', bold=True))
        row.addStretch(1)
        for text, slot, tip in (
                ('Stamp', self.stampLog,
                 'Start a new entry with the current date and time.'),
                ('Note plan', self.logPlan,
                 'Write the current plan -- regions, conditions and estimate --\n'
                 'into the log, so what was intended is recorded next to what\n'
                 'happened.'),
                ('Save log...', self.saveLog, 'Write the log to a text file.')):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        logBox.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setFont(monospace(9))
        self.log.setPlaceholderText(
            'What was actually measured, and anything that went wrong. '
            'Saved with the settings.')
        logBox.addWidget(self.log, 1)

        centreSplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        centreSplit.addWidget(self.table)
        centreSplit.addWidget(self.script)
        centreSplit.addWidget(logHost)
        centreSplit.setSizes([220, 240, 200])
        centreBox.addWidget(centreSplit, 1)

        row = QtWidgets.QHBoxLayout()
        self.summary = QtWidgets.QLabel('')
        self.summary.setFont(monospace())
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        for text, slot in (('Save script...', self.saveScript),
                           ('Copy', self.copyScript)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        centreBox.addLayout(row)

        self.canvas = Canvas(self, 5.4, 6.4)
        # without a floor the centre pane's minimum squeezes the timeline down
        # to a strip a hundred pixels wide, which is worse than not drawing it
        self.canvas.setMinimumWidth(380)
        self.table.itemSelectionChanged.connect(self._drawTimeline)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(centre)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 2)
        split.setSizes([340, 600, 520])
        outer.addWidget(split)

    # -- regions ------------------------------------------------------------ #

    def _resetTemplates(self):
        for key, edit in self.templateEdits.items():
            edit.setText(dmccore.DEFAULT_TEMPLATES[key])
        self.refresh()

    def templates(self):
        return dict((k, e.text()) for k, e in self.templateEdits.items())

    def _addBlank(self):
        self.main.addRegion(dmccore.newRegion(
            0.0, 90.0, label='region %d' % (len(self.main.regions) + 1)))

    def _selectedRows(self):
        return sorted(set(i.row() for i in self.table.selectedIndexes()))

    def _removeSelected(self):
        rows = self._selectedRows()
        if not rows:
            errorBox(self, APP_NAME, 'No region selected.')
            return
        for r in reversed(rows):
            if 0 <= r < len(self.main.regions):
                del self.main.regions[r]
        self.main.regionsChanged()

    def _move(self, delta):
        rows = self._selectedRows()
        if len(rows) != 1:
            errorBox(self, APP_NAME, 'Select exactly one region to move.')
            return
        i = rows[0]
        j = i + delta
        regions = self.main.regions
        if not (0 <= i < len(regions) and 0 <= j < len(regions)):
            return
        regions[i], regions[j] = regions[j], regions[i]
        self.main.regionsChanged()
        self.table.selectRow(j)

    def _clear(self):
        if not self.main.regions:
            return
        if not confirmBox(self, APP_NAME, 'Remove all %d regions?'
                          % len(self.main.regions)):
            return
        del self.main.regions[:]
        self.main.regionsChanged()

    def _itemChanged(self, item):
        """Write an edited cell back into the region it came from."""
        if self._building:
            return
        row, col = item.row(), item.column()
        if row >= len(self.main.regions) or col >= len(REGION_COLUMNS):
            return
        key = REGION_COLUMNS[col][0]
        region = self.main.regions[row]
        text = item.text().strip()
        if key == 'label':
            region[key] = text
        else:
            try:
                region[key] = float(text)
            except ValueError:
                errorBox(self, APP_NAME, '"%s" is not a number.' % text)
        if region['a3Stop'] < region['a3Start']:
            region['a3Start'], region['a3Stop'] = \
                region['a3Stop'], region['a3Start']
        self.main.regionsChanged()

    # -- rendering ---------------------------------------------------------- #

    def refresh(self):
        self._fillTable()
        self._generate()
        self._drawTimeline()

    def legs(self):
        return dmccore.timeline(self.steps(), rate=self.rateSpin.value(),
                                tRate=self.tRateSpin.value(),
                                bRate=self.bRateSpin.value())

    def _drawTimeline(self):
        """What the instrument will actually do: T and B against elapsed time.

        Borrowed from seqplot.py in systems/49_Stacy.  The point of the top
        lane is to separate counting from positioning, so it is obvious how
        much of the night actually produces data.
        """
        self.canvas.clear()
        fig = self.canvas.figure
        legs, total = self.legs()
        if not legs:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, 'no regions to measure', transform=ax.transAxes,
                    ha='center', va='center', color='0.4')
            ax.set_xticks([])
            ax.set_yticks([])
            self.canvas.draw()
            return

        hours = total > 2 * 3600
        scale = 3600.0 if hours else 60.0
        xlabel = 'elapsed time (h)' if hours else 'elapsed time (min)'

        grid = fig.add_gridspec(3, 1, height_ratios=[0.34, 1, 1], hspace=0.10)
        axLane = fig.add_subplot(grid[0])
        axT = fig.add_subplot(grid[1], sharex=axLane)
        axB = fig.add_subplot(grid[2], sharex=axLane)

        # the lane: one bar per leg, coloured by whether it counts
        for leg in legs:
            axLane.plot([leg['t0'] / scale, leg['t1'] / scale], [0.5, 0.5],
                        lw=6, solid_capstyle='butt',
                        color=C_COUNT if leg['kind'] == 'count' else C_MOVE)
        axLane.set_ylim(0, 1)
        axLane.set_yticks([])
        axLane.tick_params(direction='in', labelbottom=False)
        for side in ('left', 'right', 'top'):
            axLane.spines[side].set_visible(False)
        share = dmccore.countingFraction(legs)
        axLane.set_ylabel('counting\n%.0f%%' % (100 * share), fontsize=8,
                          rotation=0, ha='right', va='center')

        # highlight the scans belonging to the selected region
        rows = self._selectedRows()
        if len(rows) == 1 and rows[0] < len(self.main.regions):
            counts = [l for l in legs if l['kind'] == 'count']
            nRegions = max(len(self.main.regions), 1)
            for i, leg in enumerate(counts):
                if i % nRegions == rows[0]:
                    for ax in (axLane, axT, axB):
                        ax.axvspan(leg['t0'] / scale, leg['t1'] / scale,
                                   facecolor='none', edgecolor=C_TRACE,
                                   lw=1.0, zorder=5)

        for ax, key0, key1, ylabel in ((axT, 'T0', 'T1', '$T$ (K)'),
                                       (axB, 'B0', 'B1', r'$\mu_0 H$ (T)')):
            x, y = [], []
            for leg in legs:
                x.extend([leg['t0'] / scale, leg['t1'] / scale])
                y.extend([leg[key0], leg[key1]])
            ax.plot(x, y, '-', color=C_TRACE, lw=1.2)
            # thicken the parts where data is actually recorded
            for leg in legs:
                if leg['kind'] != 'count':
                    continue
                ax.plot([leg['t0'] / scale, leg['t1'] / scale],
                        [leg[key0], leg[key1]], '-', color=C_COUNT, lw=2.6,
                        solid_capstyle='butt')
            ax.set_ylabel(ylabel)
            ax.tick_params(direction='in')
        axT.tick_params(labelbottom=False)
        axB.set_xlabel(xlabel)
        if np.all(~np.isfinite([l['T0'] for l in legs])):
            axT.text(0.5, 0.5, 'no temperature set', transform=axT.transAxes,
                     ha='center', va='center', color='0.5', fontsize=8)
        self.canvas.draw()

    def _fillTable(self):
        self._building = True
        regions = self.main.regions
        self.table.setRowCount(len(regions))
        rate = self.rateSpin.value()
        for i, region in enumerate(regions):
            for j, (key, _, fmt) in enumerate(REGION_COLUMNS):
                v = region.get(key, '')
                text = fmt.format(v) if fmt else str(v)
                item = QtWidgets.QTableWidgetItem(text)
                self.table.setItem(i, j, item)
            for j, text in enumerate(
                    ['%d' % dmccore.regionPoints(region),
                     dmccore.formatDuration(dmccore.regionTime(region, rate))]):
                item = QtWidgets.QTableWidgetItem(text)
                item.setFlags(QtCore.Qt.ItemIsEnabled)
                self.table.setItem(i, len(REGION_COLUMNS) + j, item)
        self.table.resizeColumnsToContents()
        self._building = False

    def steps(self):
        try:
            temperatures = dmccore.parseValues(self.tempEdit.text())
            fields = dmccore.parseValues(self.fieldEdit.text())
        except ValueError:
            temperatures, fields = [], []
        return dmccore.buildSteps(
            self.main.regions, temperatures=temperatures, fields=fields,
            settle=self.settleSpin.value(),
            sleepAfterScan=self.sleepSpin.value(),
            conditionsOuter=self.orderCombo.currentIndex() == 0)

    def _generate(self):
        for edit, text in ((self.tempEdit, self.tempEdit.text()),
                           (self.fieldEdit, self.fieldEdit.text())):
            try:
                dmccore.parseValues(text)
                edit.setStyleSheet('')
            except ValueError:
                edit.setStyleSheet('background: #ffdddd;')
        steps = self.steps()
        rate = self.rateSpin.value()
        legs, total = self.legs()
        lines = dmccore.formatScript(steps, self.templates(), rate=rate,
                                     totalSeconds=total)
        self.script.setPlainText('\n'.join(lines))
        scans = sum(1 for s in steps if s['kind'] == 'scan')
        points = sum(s.get('points', 0) for s in steps if s['kind'] == 'scan')
        legs, total = self.legs()
        self.summary.setText(
            '%d region%s, %d scan%s, %d points, about %s  (%.0f%% counting)'
            % (len(self.main.regions),
               '' if len(self.main.regions) == 1 else 's',
               scans, '' if scans == 1 else 's', points,
               dmccore.formatDuration(total),
               100 * dmccore.countingFraction(legs)))

    # -- output ------------------------------------------------------------- #

    def saveScript(self):
        if not self.main.regions:
            errorBox(self, APP_NAME, 'No regions to measure.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Save measurement script', 'measurement.txt',
            'Text (*.txt *.dat);;All files (*)')
        if not path:
            return
        try:
            with open(path, 'w') as fh:
                fh.write(self.script.toPlainText() + '\n')
        except (IOError, OSError) as exc:
            errorBox(self, APP_NAME, 'Could not write:\n%s' % exc)
            return
        self.statusMessage.emit('wrote %s' % path)

    def stampLog(self):
        stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
        text = self.log.toPlainText()
        if text and not text.endswith('\n'):
            text += '\n'
        self.log.setPlainText('%s\n%s  ' % (text, stamp))
        self.log.moveCursor(QtGui.QTextCursor.End)
        self.log.setFocus()

    def logPlan(self):
        """Record the plan as it stands, so the log says what was intended."""
        steps = self.steps()
        legs, total = self.legs()
        lines = ['%s  plan:' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M')]
        for region in self.main.regions:
            lines.append('    A3 %.1f..%.1f step %.3f preset %.0f  (%s)'
                         % (region['a3Start'], region['a3Stop'],
                            region['a3Step'], region['preset'],
                            region.get('label', '')))
        if self.tempEdit.text().strip():
            lines.append('    T = %s K' % self.tempEdit.text().strip())
        if self.fieldEdit.text().strip():
            lines.append('    B = %s T' % self.fieldEdit.text().strip())
        lines.append('    %d scans, about %s, %.0f%% counting'
                     % (sum(1 for x in steps if x['kind'] == 'scan'),
                        dmccore.formatDuration(total),
                        100 * dmccore.countingFraction(legs)))
        text = self.log.toPlainText()
        if text and not text.endswith('\n'):
            text += '\n'
        self.log.setPlainText(text + '\n'.join(lines) + '\n')
        self.log.moveCursor(QtGui.QTextCursor.End)
        self.statusMessage.emit('plan written to the log')

    def saveLog(self):
        if not self.log.toPlainText().strip():
            errorBox(self, APP_NAME, 'The log is empty.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Save log', 'measurement_log.txt',
            'Text (*.txt *.dat);;All files (*)')
        if not path:
            return
        try:
            with open(path, 'w') as fh:
                fh.write(self.log.toPlainText() + '\n')
        except (IOError, OSError) as exc:
            errorBox(self, APP_NAME, 'Could not write:\n%s' % exc)
            return
        self.statusMessage.emit('wrote %s' % path)

    def copyScript(self):
        QtWidgets.QApplication.clipboard().setText(self.script.toPlainText())
        self.statusMessage.emit('script copied to the clipboard')


# --------------------------------------------------------------------------- #
#  Main window
# --------------------------------------------------------------------------- #

class MainWindow(QtWidgets.QMainWindow):

    def __init__(self, folder=''):
        useQtBackend()
        super(MainWindow, self).__init__()
        self.ds = None
        # The regions to measure are shared: the planner adds to them, the
        # measurement tab edits them, and both draw from the same list.
        self.regions = []

        self.setWindowTitle(APP_NAME)
        self.resize(1450, 900)
        self.autosave = False

        self.tabs = QtWidgets.QTabWidget()
        self.filesTab = FilesTab(self)
        self.sampleTab = SampleTab(self)
        self.ubTab = UBTab(self)
        self.integrateTab = IntegrateTab(self)
        self.plannerTab = PlannerTab(self)
        self.detectorTab = DetectorTab(self)
        self.interactiveTab = InteractiveTab(self)
        self.viewerTab = ViewerTab(self)
        self.cut2DTab = Cut2DTab(self)
        self.cut1DTab = Cut1DTab(self)
        self.measurementTab = MeasurementTab(self)
        # in the order of the work: look at the data, pick two reflections,
        # then refine
        self.allTabs = [self.filesTab, self.sampleTab, self.viewerTab, self.ubTab, self.integrateTab,
                        self.plannerTab, self.detectorTab, self.interactiveTab,
                        self.cut2DTab, self.cut1DTab,
                        self.measurementTab]
        for w, name in zip(self.allTabs, ['Files', 'Sample', '3D viewer', 'UB', 'Integrate', 'Planner',
                                          'Detector', 'Interactive',
                                          '2D cut', '1D cut',
                                          'Measurement']):
            if w is self.measurementTab and not SHOW_MEASUREMENT:
                continue
            self.tabs.addTab(w, name)
        for button in (self.plannerTab.addRegionButton, self.plannerTab.dragButton):
            button.setVisible(SHOW_MEASUREMENT)
        self.setCentralWidget(self.tabs)

        self.status = self.statusBar()
        for w in self.allTabs:
            w.statusMessage.connect(self._status)
        self.filesTab.dataLoaded.connect(self._dataLoaded)
        self.sampleTab.ubChanged.connect(self._ubChanged)

        self._makeMenu()
        self._autoload()
        if folder:
            self.filesTab.folderEdit.setText(folder)
            QtCore.QTimer.singleShot(150, self.filesTab.scan)

    def _makeMenu(self):
        menu = self.menuBar().addMenu('&File')
        for text, slot, key in (
                ('&Scan folder', self.filesTab.scan, 'F5'),
                ('&Load selected', self.filesTab.loadSelected, 'Ctrl+O'),
                (None, None, None),
                ('Save &UB...', self.saveUB, None),
                ('Load U&B...', self.loadUB, None),
                (None, None, None),
                ('&Release memory', self.releaseMemory, None),
                ('Save &settings', self.saveConfig, 'Ctrl+S'),
                ('&Load settings...', self.loadConfigDialog, 'Ctrl+L'),
                (None, None, None),
                ('&Quit', self.close, 'Ctrl+Q')):
            if text is None:
                menu.addSeparator()
                continue
            act = menu.addAction(text, slot)
            if key:
                act.setShortcut(key)
        menu = self.menuBar().addMenu('&Help')
        menu.addAction('&About', self.about)

    def about(self):
        import DMCpy
        try:
            from DMCpy import _numba
            numba = 'yes' if _numba.HAS_NUMBA else 'no'
        except ImportError:
            numba = 'not available'
        QtWidgets.QMessageBox.information(
            self, APP_NAME,
            '%s\n\nQt binding : %s\nnumpy      : %s\nmatplotlib : %s\n'
            'DMCpy      : %s\nnumba      : %s'
            % (__doc__.strip().splitlines()[0], QT_BINDING, np.__version__,
               matplotlib.__version__, os.path.dirname(DMCpy.__file__), numba))

    def _status(self, text):
        self.status.showMessage(text, 15000)

    def addRegion(self, region):
        self.regions.append(region)
        self.regionsChanged()

    def regionsChanged(self):
        """Keep the plan and the map in step after the region list changes."""
        self.measurementTab.refresh()
        self.plannerTab._replot()

    def _dataLoaded(self, ds):
        self.ds = ds
        df = ds[0]
        cell = getattr(df.sample, 'unitCell', None)
        if cell is not None and np.size(cell) >= 6:
            self.sampleTab.setUnitCell(np.ravel(cell)[:6])
        self.sampleTab.dataReplaced()
        self.ubTab.dataReplaced()
        self.integrateTab.clearResults()
        self.sampleTab.describe()
        self.detectorTab.setDataSet(ds)
        self.interactiveTab.setDataSet(ds)
        if self.viewerTab.viewer is not None:
            self.viewerTab.discard()
            self.viewerTab.placeholder.setVisible(True)
        self.viewerTab._lastRefine = None
        self.viewerTab.qEdit.clear()
        # anything computed from the previous DataSet is now wrong, not stale:
        # a different sample means a different wavelength and A3 branch
        self.plannerTab.reset()
        for tab in (self.cut1DTab, self.cut2DTab):
            tab.result = None
            tab.canvas.clear()
            tab.canvas.draw()
        segments = self.plannerTab.measuredSegments()
        if segments:
            self.plannerTab.a3Start.setValue(min(s[0] for s in segments))
            self.plannerTab.a3Stop.setValue(max(s[1] for s in segments))
        self._status('%d files loaded, lambda = %.4f AA'
                     % (len(ds), df.wavelength))

    def _ubChanged(self):
        """A new orientation: what was made in H K L with the old one is not
        stale but wrong, so it goes. What was made in Q stays."""
        self.plannerTab.reset()
        self.integrateTab.clearResults()
        for tab in (self.cut1DTab, self.cut2DTab):
            if tab.result is not None and getattr(tab, 'resultRlu', True):
                tab.result = None
                tab.canvas.clear()
                tab.canvas.draw()
        viewer = self.viewerTab
        if viewer.viewer is not None:
            if getattr(viewer, 'builtRlu', True):
                viewer.discard()
                viewer.placeholder.setVisible(True)
            else:
                viewer._drawOverlays()

    def releaseMemory(self):
        """Drop the cached counts of the loaded files; they are read again
        when next needed."""
        if self.ds is None:
            return
        held = sum(0 if df._counts is None else df._counts.nbytes for df in self.ds)
        self.ds.clearCache()
        self._status('released %.0f MB of cached counts' % (held / 1024.0 ** 2))

    def provenance(self, **settings):
        """What a result was made from, for the file it is exported to."""
        import DMCpy
        df = self.ds[0]
        info = {'DMCpy': DMCpy.__version__, 'exported': datetime.datetime.now().isoformat(timespec='seconds'),
                'files': [os.path.basename(d.fileName) for d in self.ds],
                'wavelength': float(df.wavelength),
                'unitCell': [float(v) for v in np.ravel(df.sample.unitCell)],
                'UB': np.asarray(df.sample.UB, dtype=float).tolist() if self.sampleTab.ubApplied else None,
                'sampleHeight_m': float(df.sampleOffsetZ), 'twoThetaZero_deg': float(df.twoThetaOffset),
                'intensityPerMonitor': float(self.sampleTab.monitorScale.value())}
        info.update(settings)
        return info

    # -- settings ----------------------------------------------------------- #

    def configDict(self):
        f, s = self.filesTab, self.sampleTab
        return {'version': CONFIG_VERSION,
                'folder': f.folderEdit.text(),
                'filters': {'lamMin': f.lamMin.value(), 'lamMax': f.lamMax.value(),
                            'tMin': f.tMin.value(), 'tMax': f.tMax.value(),
                            'bMin': f.bMin.value(), 'bMax': f.bMax.value(),
                            'stepMin': f.stepMin.value(),
                            'first': f.firstSpin.value(), 'last': f.lastSpin.value(),
                            'search': f.searchEdit.text()},
                'unitCell': s.unitCell(),
                'monitorScale': s.monitorScale.value(),
                'propagation': s.propagation.text(),
                'propagationBothSigns': s.splitBox.isChecked(),
                'refs': {'q1': s.q1Edit.text(), 'q2': s.q2Edit.text(),
                         'hkl1': s.hkl1Edit.text(), 'hkl2': s.hkl2Edit.text(),
                         'p1': s.p1Edit.text(), 'p2': s.p2Edit.text()},
                'regions': [dict(r) for r in self.regions],
                'measurement': {
                    'temperatures': self.measurementTab.tempEdit.text(),
                    'fields': self.measurementTab.fieldEdit.text(),
                    'settle': self.measurementTab.settleSpin.value(),
                    'sleep': self.measurementTab.sleepSpin.value(),
                    'rate': self.measurementTab.rateSpin.value(),
                    'tRate': self.measurementTab.tRateSpin.value(),
                    'bRate': self.measurementTab.bRateSpin.value(),
                    'order': self.measurementTab.orderCombo.currentIndex(),
                    'templates': self.measurementTab.templates(),
                    'log': self.measurementTab.log.toPlainText()}}

    def applyConfig(self, blob):
        if blob.get('version') != CONFIG_VERSION:
            return
        f, s = self.filesTab, self.sampleTab
        f.folderEdit.setText(blob.get('folder', ''))
        d = blob.get('filters', {})
        for widget, key in ((f.lamMin, 'lamMin'), (f.lamMax, 'lamMax'),
                            (f.tMin, 'tMin'), (f.tMax, 'tMax'),
                            (f.bMin, 'bMin'), (f.bMax, 'bMax'),
                            (f.stepMin, 'stepMin')):
            widget.setValue(float(d.get(key, 0.0)))
        f.firstSpin.setValue(int(d.get('first', 0)))
        f.lastSpin.setValue(int(d.get('last', 0)))
        f.searchEdit.setText(d.get('search', ''))
        cell = blob.get('unitCell')
        if cell and len(cell) == 6:
            s.setUnitCell(cell)
        s.monitorScale.setValue(float(blob.get('monitorScale', s.monitorScale.value())))
        s.propagation.setText(blob.get('propagation', ''))
        s.splitBox.setChecked(bool(blob.get('propagationBothSigns', True)))
        d = blob.get('refs', {})
        s.q1Edit.setText(d.get('q1', '0 0 0'))
        s.q2Edit.setText(d.get('q2', '0 0 0'))
        s.hkl1Edit.setText(d.get('hkl1', '1 0 0'))
        s.hkl2Edit.setText(d.get('hkl2', '0 0 1'))
        s.p1Edit.setText(d.get('p1', ''))
        s.p2Edit.setText(d.get('p2', ''))
        self.regions[:] = [dict(r) for r in blob.get('regions', [])]
        m = self.measurementTab
        d = blob.get('measurement', {})
        m.tempEdit.setText(d.get('temperatures', ''))
        m.fieldEdit.setText(d.get('fields', ''))
        m.settleSpin.setValue(float(d.get('settle', 300.0)))
        m.sleepSpin.setValue(float(d.get('sleep', 0.0)))
        m.rateSpin.setValue(float(d.get('rate', dmccore.DEFAULT_MONITOR_RATE)))
        m.tRateSpin.setValue(float(d.get('tRate', dmccore.DEFAULT_T_RATE)))
        m.bRateSpin.setValue(float(d.get('bRate', dmccore.DEFAULT_B_RATE)))
        m.orderCombo.setCurrentIndex(int(d.get('order', 0)))
        for key, edit in m.templateEdits.items():
            edit.setText(d.get('templates', {}).get(
                key, dmccore.DEFAULT_TEMPLATES[key]))
        m.log.setPlainText(d.get('log', ''))
        m.refresh()

    def configPath(self):
        """Where the settings are kept: the file named by the environment
        variable DMCGUI_CONFIG, or the user's configuration folder. Not next to
        this file -- an installed package is not a place to write to, and is
        shared by everybody who uses the installation."""
        given = os.environ.get('DMCGUI_CONFIG')
        if given:
            return given
        folder = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.AppConfigLocation)
        return os.path.join(folder or os.path.expanduser('~'), CONFIG_NAME)

    def writeConfig(self):
        path = self.configPath()
        folder = os.path.dirname(path)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        with open(path, 'w') as fh:
            json.dump(self.configDict(), fh, indent=2)

    def saveConfig(self):
        try:
            self.writeConfig()
            self._status('settings saved')
        except (IOError, OSError) as exc:
            errorBox(self, APP_NAME, 'Could not save settings:\n%s' % exc)

    def _autoload(self):
        try:
            with open(self.configPath(), 'r') as fh:
                self.applyConfig(json.load(fh))
        except (IOError, OSError, ValueError):
            pass

    def saveUB(self, path=None):
        """The UB in use, with the cell and the geometry it belongs to, as JSON."""
        if self.ds is None or not self.sampleTab.ubApplied:
            errorBox(self, APP_NAME, 'There is no UB to save: none has been applied.')
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save UB', 'ub.json', 'JSON (*.json)')
        if not path:
            return
        df = self.ds[0]
        blob = self.provenance(source=self.sampleTab.ubSource,
                               projection=np.asarray(df.sample.projectionVectors, dtype=float).T[:2].tolist())
        try:
            with open(path, 'w') as fh:
                json.dump(blob, fh, indent=2)
        except (IOError, OSError) as exc:
            errorBox(self, APP_NAME, 'Could not save the UB:\n%s' % exc)
            return
        self._status('UB saved to %s' % os.path.basename(path))

    def loadUB(self, path=None):
        """Put a saved UB, its cell, sample height and 2theta zero on the loaded data."""
        if self.ds is None:
            errorBox(self, APP_NAME, 'Load some files first: a UB is put on data.')
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load UB', '', 'JSON (*.json)')
        if not path:
            return
        try:
            with open(path, 'r') as fh:
                blob = json.load(fh)
            ub = np.asarray(blob['UB'], dtype=float).reshape(3, 3)
            cell = [float(c) for c in blob['unitCell']]
        except (IOError, OSError, ValueError, KeyError, TypeError) as exc:
            errorBox(self, APP_NAME, 'Could not read a UB from that file:\n%s' % exc)
            return
        df = self.ds[0]
        notes = []
        if abs(float(blob.get('wavelength', df.wavelength)) - float(df.wavelength)) > 1e-3:
            notes.append('it was saved at %.4f AA and the data are at %.4f AA (a UB does not depend on the '
                         'wavelength, but a refined cell or zero may)' % (blob['wavelength'], df.wavelength))
        if list(blob.get('files', [])) != [os.path.basename(d.fileName) for d in self.ds]:
            notes.append('it was saved for other files; it only holds if the crystal has not been touched since')
        if notes and not confirmBox(self, APP_NAME, 'About this UB:\n- ' + '\n- '.join(notes) + '\n\nApply it?'):
            return
        try:
            projection = blob.get('projection') or UB.planeVectors(ub)
            for d in self.ds:
                d.sampleOffsetZ = float(blob.get('sampleHeight_m', 0.0))
                d.twoThetaOffset = float(blob.get('twoThetaZero_deg', 0.0))
            UB.applyToDataSet(self.ds, {'ub': ub, 'cell': cell}, projection[0], projection[1])
        except Exception:
            reportException(self, 'Loading the UB')
            return
        s = self.sampleTab
        s.setUnitCell(cell)
        s.height.setValue(1e3 * float(self.ds[0].sampleOffsetZ))
        s.ubApplied = True
        s.ubSource = 'loaded from %s (%s)' % (os.path.basename(path), blob.get('source') or 'no source given')
        s.checkLines = []
        self.ubTab.geometryChanged()
        s.describe()
        self._status('UB loaded from %s' % os.path.basename(path))
        s.ubChanged.emit()

    def loadConfigDialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Load settings', self.configPath(), 'JSON (*.json)')
        if not path:
            return
        try:
            with open(path, 'r') as fh:
                self.applyConfig(json.load(fh))
            self._status('settings loaded')
        except (IOError, OSError, ValueError) as exc:
            errorBox(self, APP_NAME, 'Could not load settings:\n%s' % exc)

    def closeEvent(self, event):
        # the measurement log and the regions live in the settings; a window
        # started by main() keeps them without being asked
        if self.autosave:
            try:
                self.writeConfig()
            except (IOError, OSError):
                pass
        self.filesTab.shutdown()
        self.interactiveTab.discard()
        self.viewerTab.discard()
        super(MainWindow, self).closeEvent(event)


def unhandledException(excType, exc, tb):
    """PyQt5 aborts the process when an exception escapes a slot, taking the
    loaded data, the UB and the measurement log with it. Report it instead."""
    text = ''.join(traceback.format_exception(excType, exc, tb))
    sys.stderr.write(text)
    box = QtWidgets.QMessageBox(QtWidgets.QApplication.activeWindow())
    box.setIcon(QtWidgets.QMessageBox.Critical)
    box.setWindowTitle(APP_NAME)
    box.setText('Unexpected error.\n\n%s: %s' % (excType.__name__, exc))
    box.setDetailedText(text)
    box.exec_()


def main(argv=None):
    argv = sys.argv if argv is None else argv
    folder = argv[1] if len(argv) > 1 else ''
    useQtBackend()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    sys.excepthook = unhandledException
    # Load the compiled kernels now, off the window's thread, so that the first
    # cut does not wait for them -- on a new machine that is the compilation.
    import threading
    from DMCpy import _numba
    threading.Thread(target=_numba.warmup, daemon=True).start()
    win = MainWindow(folder)
    win.autosave = True
    win.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
