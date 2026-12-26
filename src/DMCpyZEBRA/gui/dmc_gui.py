# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""DMC browser: find the files, fix the UB, plan the A3 coverage, cut the data.

    zebragui [data_folder]
    python -m DMCpyZEBRA.gui [data_folder]

The reduction is DMCpy's and the catalogue and planner live in `dmccore` next
to this file, so anything done here can be reproduced from a script and vice
versa.  Four tabs, left to right; the two of the detectors hold the tabs of
their work, in its order:

    Files        scan a beamtime folder, filter by wavelength, temperature,
                 field and A3 step, and load a selection
    Sample       unit cell, sample height, and the UB from two reflections
    2D detector
      3D viewer    DMCpy's Viewer3D on the loaded data, with the peaks overlaid
      UB           find peaks, index them, refine the UB from all of them
      Integrate    integrated intensities from the UB, and their export
      Planner      which reflections the wavelength can reach, at what A3, and
                   what the loaded scans already cover
      Detector     the detector at one A3 step, or summed
      Interactive  DMCpy's InteractiveViewer of one file
      2D cut       a plane through the volume
      1D cut       a line through the volume
      Measurement  A3 regions, temperatures and fields into a script and a log
    Point detector  scans of the single detector (.ccl files), gui/pointTab.py

Needs PyQt5 (or PySide2), matplotlib, numpy and DMCpy.
"""

import os
import sys
import json
import datetime
import traceback
import weakref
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

from DMCpyZEBRA.gui import dmccore
from DMCpyZEBRA import DataSet, DataFile, UB, Integration, flatPanel, zebraUB, autoUB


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

APP_NAME = 'ZEBRA browser'
CONFIG_NAME = 'zebra_gui_config.json'
CONFIG_VERSION = 1

#: a reflection within this |Q| distance (1/AA) of a powder line is marked as lying on it
RING_TOLERANCE = 0.05
#: more HKL than this is not searched: it is a wavelength or a cell that was mistyped
MAX_INDICES = 1000000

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
                ('mode', 'mode', None),
                ('wavelength', 'lambda', '{0:.4f}'),
                ('distance', 'distance', '{0:.1f}'),
                ('twoThetaPosition', 'gamma', '{0:.2f}'),
                ('nu', 'nu', '{0:.2f}'),
                ('axis', 'axis', None),
                ('axisFrom', 'from', '{0:.2f}'),
                ('axisTo', 'to', '{0:.2f}'),
                ('axisStep', 'step', '{0:.3f}'),
                ('frames', 'frames', '{0:.0f}'),
                ('temperature', 'T (K)', '{0:.2f}'),
                ('magneticField', 'B (T)', '{0:.2f}'),
                ('monitor', 'monitor', '{0:.0f}'),
                ('startTime', 'start', None),
                ('title', 'title', None),
                ('name', 'file', None),
                ('remark', 'remark', None)]

# where a row of the file table keeps the path of its file
PATH_ROLE = QtCore.Qt.UserRole + 1
# what a blank cell of the file table means
NOT_IN_FILE = {'temperature': 'No temperature in the file: entry1/sample/temperature is not there, or has no value above 0.',
               'magneticField': 'No field in the file: entry1/sample/magnetic_field is not there.'}


# --------------------------------------------------------------------------- #
#  Small helpers
# --------------------------------------------------------------------------- #

FONTS = {'window': 0.0, 'figure': 0.0}


def applyStyle():
    matplotlib.rcParams.update(STYLE)
    size = FONTS['figure']
    if size:
        matplotlib.rcParams.update({'font.size': size, 'axes.labelsize': size + 1, 'axes.titlesize': size,
                                    'xtick.labelsize': max(size - 1, 4), 'ytick.labelsize': max(size - 1, 4),
                                    'legend.fontsize': max(size - 2, 4)})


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


def stepButtons(owner, combo, grid, row):
    """'◀ Previous' and 'Next ▶' in columns 0 and 1 of a grid row under a list of files: each moves the list by one, so
    the list's own handler does the rest. Off at the ends of the list. Returns the function that sets them on and off."""
    owner.previousButton = QtWidgets.QPushButton('◀ Previous')
    owner.nextButton = QtWidgets.QPushButton('Next ▶')
    for column, (button, step) in enumerate(((owner.previousButton, -1), (owner.nextButton, 1))):
        button.setToolTip('Show the %s loaded file.' % ('previous' if step < 0 else 'next'))
        button.clicked.connect(lambda checked=False, step=step: combo.setCurrentIndex(combo.currentIndex() + step))
        grid.addWidget(button, row, column)

    def update(*args):
        index, count = combo.currentIndex(), combo.count()
        owner.previousButton.setEnabled(index > 0)
        owner.nextButton.setEnabled(0 <= index < count - 1)
    combo.currentIndexChanged.connect(update)
    update()
    return update


def seriesGroups(ds, parameter='temperature', tolerance=0.05, values=None):
    """The files of a data set as the values of a series: ([(value, [file indices])], [(file index, why left out)]).

    The value of a file is what the Integrate tab's series takes (Integration.parameterOf: the measured temperature or
    field, not the title, or the scan number of 'file number'), or `values`, one per file typed by hand (nan: none).
    Sorted along it; a file within `tolerance` (a fraction) of the lowest file of the value before joins that value, as
    several files loaded at once are put together. The value is the mean of its files. File numbers and typed values
    take no tolerance: only equal values join.
    """
    tolerance = tolerance if values is None and parameter != 'file number' else 0.0
    why = 'no %s recorded' % parameter if values is None else 'no value typed'
    values = [Integration.parameterOf(df, parameter) for df in ds] if values is None else [float(v) for v in values]
    groups, left = [], []
    for i in sorted(range(len(values)), key=lambda i: values[i] if np.isfinite(values[i]) else np.inf):
        if not np.isfinite(values[i]):
            left.append((i, why))
        elif groups and abs(values[i] - values[groups[-1][0]]) <= tolerance * max(abs(values[groups[-1][0]]), 1e-3):
            groups[-1].append(i)
        else:
            groups.append([i])
    return [(float(np.mean([values[i] for i in g])), g) for g in groups], left


def seriesSets(widget, main):
    """[(name, value, DataSet of its files)] of the series in use (its differences after "Subtract..."), or None after
    saying what to do."""
    if main.series is None:
        errorBox(widget, APP_NAME, 'Make a series first: Files tab, "Series...".')
        return None
    if main.series.get('sets') is not None:
        return main.series['sets']
    return [(seriesName(v, main.series['parameter']), v, DataSet.DataSet([main.ds[i] for i in g])) for v, g in main.series['groups']]


def commonA3(widget, sets):
    """The series with every scan cut to the A3 range all its scans share, and that range: ([(name, value, DataSet)],
    (low, high)); None after naming the scans when they share none. The loaded files are not changed (a3Steps)."""
    files = [df for _name, _value, sub in sets for df in sub]
    low, high = max(np.min(df.A3) for df in files), min(np.max(df.A3) for df in files)
    inside = [np.flatnonzero((np.asarray(df.A3) >= low - 0.01) & (np.asarray(df.A3) <= high + 0.01)) for df in files]
    if any(steps.size == 0 for steps in inside):
        errorBox(widget, APP_NAME, 'The scans of the series share no A3 range. Untick "same A3 range for all" to cut each '
                 'scan whole.\n\n' + '\n'.join('%s: A3 %.2f .. %.2f' % (os.path.basename(df.fileName), np.min(df.A3),
                                                                      np.max(df.A3)) for df in files))
        return None
    cut = iter([df if steps.size == len(df) else a3Steps(df, steps) for df, steps in zip(files, inside)])
    return [(name, value, DataSet.DataSet([next(cut) for _df in sub])) for name, value, sub in sets], (low, high)


def a3Steps(df, steps):
    """A copy of a scan with only the given steps, as an aborted scan is read: counts, monitor and mask (and the variance
    of subtracted counts) cut to them, the rotations computed again from their A3. The normalisation is as before."""
    import copy
    steps = slice(steps[0], steps[-1] + 1) if steps[-1] - steps[0] + 1 == len(steps) else steps   # a view, not a copy
    new = copy.copy(df)
    new.sample = copy.copy(df.sample)               # A3 is kept in the sample
    new.countShape = (np.arange(len(df))[steps].size,) + tuple(df.countShape[1:])
    new._counts, new.monitor, new.mask = df.counts[steps], np.asarray(df.monitor)[steps], df.mask[steps]
    if getattr(df, 'hasBackground', False):
        new._variance = df.variance[steps]
    for name in ('chi', 'phiRaw', 'frameMask', 'fileFrameMask'):    # (ZEBRA) one value per step, before the rotations of a bisecting scan
        if np.size(getattr(df, name, None)) == len(df):
            new.__dict__[name] = np.asarray(getattr(df, name))[steps]
    new.A3 = np.asarray(df.A3)[steps]               # the setter computes the rotations of these steps
    return new


def sameA3Box(seriesBox):
    """The "same A3 range for all" box beside a "whole series" box: ticked, and used only with it."""
    box = QtWidgets.QCheckBox('same A3 range for all')
    box.setToolTip('Cut every value of the series from the A3 range that all its scans share, so that every panel is\n'
                   'the mean over the same part of reciprocal space. Frames a longer scan adds reach a bin away from\n'
                   'its peak and make the peak look weaker. Unticked, every scan is cut whole.')
    box.setChecked(True)
    box.setEnabled(seriesBox.isChecked())
    seriesBox.toggled.connect(box.setEnabled)
    return box


def seriesPairs(ds, files, reference):
    """Each of `files` with the file of `reference` that has the same A3 steps: ([(file, reference file)], [(file, why)])."""
    pairs, left = [], []
    for i in files:
        match = [j for j in reference if np.size(ds[j].A3) == np.size(ds[i].A3) and np.allclose(ds[j].A3, ds[i].A3, atol=0.01)]
        if match:
            pairs.append((i, match[0]))
        else:
            left.append((i, 'no file of the reference with the same A3 steps'))
    return pairs, left


def seriesName(value, parameter='temperature'):
    """A value of a series as it is written on a panel: 50 mK, 5.12 K, 0.5 T, file number 12105; typed values with the
    name (unit) they were given: field 0.5 T."""
    if parameter == 'temperature':
        return '%.0f mK' % (value * 1e3) if value < 1 else '%.2f K' % value
    if parameter in ('field', 'file number'):
        return '%.3g T' % value if parameter == 'field' else 'file number %d' % value
    name, _, unit = parameter.partition(' (')
    return ('%s %.4g %s' % (name, value, unit.rstrip(')'))).strip()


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
    except (ValueError, ZeroDivisionError, OverflowError):      # OverflowError: 1e400 is a Fraction but no float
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


def noteBox(parent, title, text):
    QtWidgets.QMessageBox.information(parent, title, text)


def writeStatus(figure):
    """Below a figure, also when it is exported: what its numbers are not. A layout engine keeps the axes above it."""
    words, old = flatPanel.status(flatPanel.NOTE), [text for text in figure.texts if text.get_gid() == 'status']
    if old:
        old[0].set_text(words)
    else:
        figure.text(0.005, 0.005, words, fontsize=6, color='0.5', gid='status')
    engine = figure.get_layout_engine() if hasattr(figure, 'get_layout_engine') else None
    if engine is not None and 'rect' in engine.get():
        bottom = 0.005 + 1.5 * 6.0 / 72.0 / figure.get_figheight()
        engine.set(rect=(0.0, bottom, 1.0, 1.0 - bottom))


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


def noWheel(widget):
    """The wheel over this widget scrolls what it sits in instead of changing the widget."""
    widget.wheelEvent = lambda event: event.ignore()
    return widget


def cellProblem(cell):
    """None if the six numbers can be a unit cell, else a sentence saying why not."""
    c = np.asarray(cell, dtype=float)
    if c.shape != (6,) or not np.all(np.isfinite(c)) or np.any(c[:3] <= 0.0):
        return 'the cell needs three positive lengths and three angles.'
    if np.any(c[3:] <= 0.0) or np.any(c[3:] >= 180.0):
        return 'the cell angles must be between 0 and 180 deg.'
    cosines = np.cos(np.radians(c[3:]))
    if 1.0 - np.sum(cosines ** 2) + 2.0 * np.prod(cosines) <= 1e-9:
        return 'these three angles cannot belong to a cell.'
    return None


def projectionProblem(cell, p1, p2):
    """None if p1 and p2 are two non-parallel vectors in this cell, else a sentence saying why not."""
    problem = cellProblem(cell)
    if problem:
        return problem
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    if p1.shape != (3,) or p2.shape != (3,) or not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
        return 'a projection vector is three numbers.'
    if not np.any(p1) or not np.any(p2):
        return 'a projection vector cannot be zero.'
    with np.errstate(all='ignore'):
        B = UB.bMatrix(cell)
        a, b = B @ p1, B @ p2
        cross = np.cross(a, b)
        scale = np.linalg.norm(a) * np.linalg.norm(b)
    if not (np.all(np.isfinite(cross)) and np.isfinite(scale)):
        return 'the vectors are too large.'
    if np.linalg.norm(cross) <= 1e-9 * scale:
        return 'p1 and p2 are parallel: they give no plane.'
    return None


def detectorText(twoTheta, radius, ofFile):
    """What the report says about the detector range and radius a plan used."""
    t = np.abs(np.asarray(twoTheta, dtype=float))
    t = t[np.isfinite(t)]
    return ('of the file (|2theta| %g to %g deg, radius %g m)' if ofFile else
            'assumed (position 0, |2theta| %g to %g deg, radius %g m)') % (t.min(), t.max(), radius)


def projectionTriple(cell, p1, p2):
    """(p1, p2, p3, angle between p1 and p2 in degrees) as Sample.setProjectionVectors makes them: p3
    perpendicular to p1 and p2 in Q. The angle is in the cell."""
    from DMCpyZEBRA import _tools
    B = UB.bMatrix(cell)
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    a, b = B @ p1, B @ p2
    p3 = _tools.LengthOrder(np.linalg.inv(B) @ np.cross(a, b))
    angle = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))
    return p1, p2, np.asarray(p3, dtype=float), angle


def nominalSample(sample, cell, p1, p2, a3Shift=0.0):
    """A copy of a sample with the cell given and the plane of p1 and p2
    horizontal, p1 along x: what can be said about an experiment before any
    reflection has been found. The rotation about the vertical is arbitrary,
    unless a3Shift (degrees) is given: every A3 is then that much larger."""
    import copy
    from DMCpyZEBRA import _tools
    B = UB.bMatrix(cell)
    a, b = B @ np.asarray(p1, dtype=float), B @ np.asarray(p2, dtype=float)
    z = np.cross(a, b)
    if np.linalg.norm(z) < 1e-9:
        raise ValueError('the two vectors of the scattering plane are parallel')
    x = a / np.linalg.norm(a)
    z = z / np.linalg.norm(z)
    ub = np.array([x, np.cross(z, x), z]) @ B
    if a3Shift:
        # A3(q, phi) = A3(q, 0) - phi: turning the crystal by -shift about z adds the shift to every A3
        c, s = np.cos(np.radians(-a3Shift)), np.sin(np.radians(-a3Shift))
        ub = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ ub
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


def cellNote(stored, used, name):
    """Words for the status line when a stored cell is not the cell of the UB in use (0.1 % in a length, 0.05 deg in an angle)."""
    stored, used = np.ravel(stored)[:6].astype(float), np.ravel(used)[:6].astype(float)
    if np.all(np.abs(stored[:3] / used[:3] - 1) <= 1e-3) and np.all(np.abs(stored[3:] - used[3:]) <= 0.05):
        return ''
    show = lambda cell: ' '.join('%.5g' % v for v in cell)
    return 'cell of the UB used, %s; %s stores %s' % (show(used), name, show(stored))


def cellFromUB(ub):
    """[a, b, c, alpha, beta, gamma] (AA, degrees) of a UB with 2 pi inside (Q = UB hkl): the metric of the cell is
    4 pi^2 (UB^T UB)^-1."""
    g = 4.0 * np.pi ** 2 * np.linalg.inv(np.asarray(ub, dtype=float).T @ np.asarray(ub, dtype=float))
    length = np.sqrt(np.diag(g))
    return [float(v) for v in length] + [float(np.degrees(np.arccos(g[j, k] / (length[j] * length[k]))))
                                         for j, k in ((1, 2), (0, 2), (0, 1))]


def confirmBox(parent, title, text):
    """Factored out so the headless test can answer it."""
    reply = QtWidgets.QMessageBox.question(
        parent, title, text,
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
    return reply == QtWidgets.QMessageBox.Yes


def choiceBox(parent, title, text, yes, no):
    """Two named buttons; True for the first.  Factored out so the headless test can answer it."""
    box = QtWidgets.QMessageBox(parent)
    box.setWindowTitle(title)
    box.setFont(monospace())
    box.setText(text)
    use = box.addButton(yes, QtWidgets.QMessageBox.AcceptRole)
    box.addButton(no, QtWidgets.QMessageBox.RejectRole)
    box.exec_()
    return box.clickedButton() is use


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


class ElidedLabel(QtWidgets.QLabel):
    """One line, cut with '...' to the width it is given; text() and the tooltip give all of it."""

    def __init__(self, text='', minimum=120, parent=None):
        super(ElidedLabel, self).__init__(parent)
        self.fullText = ''
        self.minimum = minimum
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.setText(text)

    def setText(self, text):
        self.fullText = text or ''
        self.setToolTip(self.fullText)
        self.updateGeometry()
        self._elide()

    def text(self):
        return self.fullText

    def _elide(self):
        shown = self.fontMetrics().elidedText(self.fullText, QtCore.Qt.ElideRight, max(self.width() - 2, 0))
        QtWidgets.QLabel.setText(self, shown)

    def sizeHint(self):
        hint = super(ElidedLabel, self).sizeHint()
        return QtCore.QSize(self.fontMetrics().boundingRect(self.fullText).width() + 8, hint.height())

    def minimumSizeHint(self):
        return QtCore.QSize(min(self.minimum, self.sizeHint().width()), super(ElidedLabel, self).minimumSizeHint().height())

    def resizeEvent(self, event):
        super(ElidedLabel, self).resizeEvent(event)
        self._elide()

    def changeEvent(self, event):
        super(ElidedLabel, self).changeEvent(event)
        if event.type() == QtCore.QEvent.FontChange:
            self.updateGeometry()
            self._elide()


class StatusBar(QtWidgets.QStatusBar):
    """Messages in a label of their own left of the fixed labels, so that the two never share space: each is cut with
    '...' to its room (the fixed ones keep theirs first) and says all of itself in its tooltip. showMessage, clearMessage
    and currentMessage as QStatusBar's."""

    def __init__(self, parent=None):
        super(StatusBar, self).__init__(parent)
        self.message = ''
        self.messageLabel = ElidedLabel()
        self.messageLabel.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.messageLabel.setMinimumWidth(150)      # the fixed labels keep their room first, the message this much
        self.addWidget(self.messageLabel, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.clearMessage)

    def showMessage(self, text, timeout=0):
        self.timer.stop()
        self.message = text or ''
        self.messageLabel.setText(self.message)
        if timeout > 0 and self.message:
            self.timer.start(timeout)
        self.messageChanged.emit(self.message)

    def clearMessage(self):
        self.showMessage('')

    def currentMessage(self):
        return self.message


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
        writeStatus(self.figure)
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
    """Catalogue a folder off the GUI thread, from the headers; the rows are handed on in blocks as they are read."""

    progress = Signal(int, int, str)
    found = Signal(object)          # the rows themselves, not copies: a row picked while the scan runs is the row it ends with
    finished = Signal(object)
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
                stop=lambda: self._stop, found=lambda rows: self.found.emit(list(rows)))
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

    def __init__(self, paths, anyway=(), rows=None):
        super(LoadWorker, self).__init__()
        self.paths = paths
        self.anyway = set(anyway)
        self.rows = rows or {}          # path: the row of the Files tab, whose frames are checked here if not yet
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        """One file that is refused does not stop the others. Emits (DataSet or None, what was refused, the rows of the Files
        tab that are checked now)."""
        try:
            dfs, refused, checked = [], [], []
            for i, path in enumerate(self.paths):
                if self._stop:
                    break
                self.progress.emit(i + 1, len(self.paths), os.path.basename(path))
                if path in self.rows and not self.rows[path].get('checked'):
                    checked.append(dmccore.checkEntry(self.rows[path]))
                try:
                    dfs.append(DataFile.loadDataFile(path, useBadFrames=path in self.anyway))
                except Exception as error:
                    sys.stderr.write(traceback.format_exc())
                    text = ' '.join(str(error).split())
                    refused.append({'path': path, 'text': '%s: %s' % (os.path.basename(path), text.replace(path, '').lstrip(': ')),
                                    'cure': 'useBadFrames=True' in text})
            self.finished.emit((DataSet.DataSet(dfs) if dfs else None, refused, checked))
        except Exception:
            self.failed.emit(traceback.format_exc())


class IntegrateWorker(QtCore.QObject):
    """An integration off the GUI thread (IntegrateTab._inWorker): `job(progress, stop)` is run, and what it gives,
    the exception it raised, whether it was stopped and how far it came are kept for the GUI thread."""

    progress = Signal(int, int, str)
    finished = Signal()

    def __init__(self, job):
        super(IntegrateWorker, self).__init__()
        self.job = job
        self.result = self.error = None
        self.reached = (0, 0, '')
        self._stop = False

    def stop(self):
        self._stop = True

    @property
    def stopped(self):
        return self._stop

    def _progress(self, done, total, name):
        self.reached = (done, total, name)
        self.progress.emit(done, total, name)

    def run(self):
        try:
            self.result = self.job(self._progress, lambda: self._stop)
        except Exception as exc:        # handed to the GUI thread, which shows it in the crash box
            self.error = exc
        self.finished.emit()


# --------------------------------------------------------------------------- #
#  Files
# --------------------------------------------------------------------------- #

def deliver(slot, worker, arguments):
    """What a worker sent, to the slot of a tab held weakly, with the worker (FilesTab._inThread)."""
    method = slot()
    if method is not None:
        method(*arguments, worker=worker)


class FilesTab(QtWidgets.QWidget):

    statusMessage = Signal(str)
    catalogueReady = Signal(list)
    dataLoaded = Signal(object)

    def __init__(self, main):
        super(FilesTab, self).__init__()
        self.main = main
        self.entries = []
        self.rows = []
        self._checked = {}      # path: (key of the file, its row) checked on loading, in case a scan running meanwhile lists it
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
        self.scanButton.setToolTip('List the files of the folder from their headers; the table fills as they are read.\n'
                                   'Scan again while it reads: the reading is stopped and starts anew.')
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
        self.table.cellDoubleClicked.connect(lambda _row, _column: self.loadSelected())
        outer.addWidget(self.table, 1)

        row = QtWidgets.QHBoxLayout()
        self.summary = QtWidgets.QLabel('')
        self.summary.setFont(monospace())
        self.loadButton = QtWidgets.QPushButton('Load selected')
        self.loadButton.setToolTip(
            'Read the selected numors into a DataSet.\n\n'
            'The unit cell is that of the files; the cell of the Sample tab follows it.')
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
        self.seriesButton = QtWidgets.QPushButton('Series...')
        self.seriesButton.setToolTip('The loaded files as a temperature or field series: files within the tolerance count as\n'
                                     'one value.  The 1D and 2D cut tabs then cut every value with "whole series".')
        self.seriesButton.clicked.connect(self.seriesDialog)
        row.addWidget(self.seriesButton)
        self.subtractButton = QtWidgets.QPushButton('Subtract...')
        self.subtractButton.setToolTip('One value of the series minus another, or the series minus a reference, file by file\n'
                                       'with scale 1.0 on the monitor.  The loaded files keep their counts.')
        self.subtractButton.clicked.connect(self.subtractDialog)
        row.addWidget(self.subtractButton)
        self.calibrationButton = QtWidgets.QPushButton('Detector calibration...')
        self.calibrationButton.setToolTip('Distance, zeros of gamma and nu, and centre pixel of the panel, set by hand for those of the\n'
                                          'files.  Provisional, and the status line says so.  Empty boxes: the values of the files.')
        self.calibrationButton.clicked.connect(self.calibrationDialog)
        row.addWidget(self.calibrationButton)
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
            self._cancelScan()
        self.entries, self.rows = [], []
        self.table.setRowCount(0)
        self.worker = ScanWorker(folder, not self.rescanBox.isChecked())
        self.thread = self._inThread(self.worker, [(self.worker.progress, self._progress), (self.worker.found, self._found),
                                                   (self.worker.finished, self._scanDone),
                                                   (self.worker.failed, self._scanFailed)])
        self.progress.setVisible(True)
        self.statusMessage.emit('scanning %s' % folder)
        self.thread.start()

    def _cancelScan(self):
        """Stop the scan that is running and forget what it still sends: it stops after the file it reads."""
        worker, thread = self.worker, self.thread
        for signal in (worker.progress, worker.found, worker.finished, worker.failed):
            try:
                signal.disconnect()
            except (TypeError, RuntimeError):
                pass
        worker.stop()
        thread.quit()
        thread.wait(30000)
        self.thread = self.worker = None

    def _inThread(self, worker, slots):
        """Start `worker` in a thread of its own; each (signal, slot) reaches the slot with the worker that sent it, as
        slot(*arguments, worker=worker). Not by sender(): a worker may be gone when what it sent arrives, and sender() then
        points at freed memory (the Scan crash). The connections hold the worker; Qt deletes it, and the thread, only when
        the thread has finished, which is after its last signal was handled (quit comes from that slot) or after it was
        stopped and disconnected. Never deleted by Python inside one of its own slots."""
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        for signal, slot in slots:      # the tab held weakly: a connection keeps only its worker alive, not the window
            signal.connect(lambda *arguments, slot=weakref.WeakMethod(slot), worker=worker: deliver(slot, worker, arguments))
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.start()
        return thread

    def _fromRunningScan(self, worker=None):
        """Whether a signal comes from the scan that runs now, not from one that was stopped (a slot called directly, and
        the loading, count)."""
        return worker is None or worker is self.worker or not isinstance(worker, ScanWorker)

    def _progress(self, done, total, name, worker=None):
        if not self._fromRunningScan(worker):
            return
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.progress.setFormat('%s  (%d/%d)' % (name, done, total))

    def _found(self, rows, worker=None):
        """A block of rows of the scan that runs: shown at once, below those already there."""
        if not self._fromRunningScan(worker):
            return
        rows = [self._checkedRow(e) for e in rows]
        self.entries.extend(rows)
        self._seedFilters()
        self._appendRows(self._filtered(rows))
        self._summarise(self.rows)

    def _checkedRow(self, entry):
        """The row checked on loading in place of the one of the header, if its file has not changed since."""
        kept = self._checked.get(entry['path'])
        return kept[1] if kept and kept[0] == dmccore._cacheKey(entry['path']) else entry

    def _scanDone(self, entries, worker=None):
        if not self._fromRunningScan(worker):
            return
        self._finishThread()
        entries = [self._checkedRow(e) for e in entries]
        self.entries = entries
        if self._checked:
            dmccore.rememberChecked([e for e in entries if self._checked.get(e['path'], (None, None))[1] is e])
        bad = [e for e in entries if 'error' in e]
        self.statusMessage.emit('%d files catalogued%s'
                                % (len(entries),
                                   ', %d unreadable' % len(bad) if bad else ''))
        self._seedFilters()
        rows = self.selected()
        if len(rows) == self.table.rowCount() == len(self.rows) and set(id(e) for e in rows) == set(id(e) for e in self.rows):
            self.rows = rows                # all shown already, as they came: kept, with what is picked in it
            self.table.resizeColumnsToContents()
            self._summarise(rows)
            self.catalogueReady.emit(rows)
        else:
            self.repopulate()

    def _scanFailed(self, tb, worker=None):
        if not self._fromRunningScan(worker):
            return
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
        return self._filtered(self.entries)

    def _filtered(self, entries):
        """Those of some catalogue rows that pass the filters."""
        return dmccore.applyFilters(
            entries,
            wavelength=self._span(self.lamMin, self.lamMax),
            temperature=self._span(self.tMin, self.tMax),
            field=self._span(self.bMin, self.bMax),
            minA3Step=self.stepMin.value() or None,
            firstNumor=self.firstSpin.value() or None,
            lastNumor=self.lastSpin.value() or None,
            search=self.searchEdit.text())

    def _fillRow(self, i, entry):
        unchecked = entry.get('remark') == dmccore.NOT_CHECKED
        for j, (key, _, fmt) in enumerate(FILE_COLUMNS):
            v = entry.get(key, '')
            numeric = isinstance(v, (int, float, np.floating, np.integer))
            if fmt and numeric and np.isfinite(v):
                text = fmt.format(v)
            elif v is None or (numeric and not np.isfinite(v)):
                text = ''
            else:
                text = str(v)
            item = (NumericItem(text, v) if numeric
                    else QtWidgets.QTableWidgetItem(text))
            item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            if 'error' in entry:
                item.setForeground(QtGui.QBrush(QtGui.QColor('#c62828')))
            if unchecked:
                item.setToolTip(dmccore.NOT_CHECKED_TIP)
                if key == 'remark':
                    item.setForeground(QtGui.QBrush(QtGui.QColor('#757575')))
            elif entry.get('remark'):
                item.setToolTip(entry['remark'])
            if text == '' and key in NOT_IN_FILE:
                item.setToolTip('\n'.join([NOT_IN_FILE[key]] + ([entry['remark']] if entry.get('remark') and not unchecked else [])))
            item.setData(PATH_ROLE, entry['path'])
            self.table.setItem(i, j, item)

    def _appendRows(self, entries):
        """Rows below those of the table, sorted in as the table is sorted."""
        if not entries:
            return
        start = self.table.rowCount()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(start + len(entries))
        for k, entry in enumerate(entries):
            self._fillRow(start + k, entry)
        self.table.setSortingEnabled(True)
        if start == 0:
            self.table.resizeColumnsToContents()
        self.rows.extend(entries)

    def applyChecked(self, checked):
        """Rows whose frames were checked on loading, in place of those of their headers: in the table, the catalogue and the
        catalogue kept on disk."""
        if not checked:
            return
        by = dict((e['path'], e) for e in checked)
        for e in checked:
            self._checked[e['path']] = (dmccore._cacheKey(e['path']), e)
        self.entries = [by.get(e['path'], e) for e in self.entries]
        self.rows = [by.get(e['path'], e) for e in self.rows]
        self.table.setSortingEnabled(False)
        for i in range(self.table.rowCount()):
            item = self.table.item(i, 0)
            if item is not None and item.data(PATH_ROLE) in by:
                self._fillRow(i, by[item.data(PATH_ROLE)])
        self.table.setSortingEnabled(True)
        dmccore.rememberChecked(checked)

    def repopulate(self):
        rows = self.selected()
        self.rows = list(rows)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for i, entry in enumerate(rows):
            self._fillRow(i, entry)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        self._summarise(rows)
        self.catalogueReady.emit(rows)

    def _summarise(self, rows):
        if not self.entries:
            self.summary.setText(self._nothingFound())
            return
        dropped = len(self.entries) - len(rows)
        scans = sum(1 for e in rows if e['frames'] > 1)
        lam = sorted(set(round(e['wavelength'], 4) for e in rows
                         if np.isfinite(e['wavelength'])))
        self.summary.setText(
            '%d of %d shown  (%d filtered out)   %d scans   lambda %s'
            % (len(rows), len(self.entries), dropped, scans,
               ', '.join('%.3f' % l for l in lam[:4]) + ('...' if len(lam) > 4 else '')))

    def _nothingFound(self):
        """Why the table is empty: no data file in the folder, and in which folders inside it there are some."""
        try:
            inside = dmccore.foldersWithFiles(self.folderEdit.text().strip())
        except OSError:
            inside = []
        text = 'no %s file in this folder' % ', '.join(dmccore.HDF_EXTENSIONS)
        return text + ''.join('; %d in the folder %s' % (count, name) for name, count in inside[:6])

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
            path = item.data(PATH_ROLE)
            for e in rows:
                if e['path'] == path:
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
        self._startLoading([e['path'] for e in entries])

    def _startLoading(self, paths, anyway=()):
        wanted = set(paths)
        self.loadWorker = LoadWorker(paths, anyway, dict((e['path'], e) for e in self.entries if e['path'] in wanted))
        self.progress.setVisible(True)
        self.loadButton.setEnabled(False)
        self.statusMessage.emit('loading %d files' % len(paths))
        self._loadingPaths = paths
        self.loadThread = self._inThread(self.loadWorker, [(self.loadWorker.progress, self._progress),
                                                           (self.loadWorker.finished, self._loadDone),
                                                           (self.loadWorker.failed, self._loadFailed)])

    def _loadDone(self, result, worker=None):
        paths = self._loadingPaths
        self._finishLoadThread()
        ds, refused, checked = result
        self.applyChecked(checked)
        shown = lambda some: '\n'.join(r['text'] for r in some[:8]) + ('\nand %d more' % (len(some) - 8) if len(some) > 8 else '')
        curable = [r for r in refused if r['cure']]
        lost = [r for r in refused if not r['cure']]
        if lost:
            errorBox(self, APP_NAME, 'Not loaded:\n\n%s' % shown(lost))
        if curable and confirmBox(
                self, APP_NAME, 'The frames of these scans cannot be judged, and they are not loaded:\n\n%s\n\nLoad them anyway, '
                'with all frames that have a monitor? A wrong angle is then not noticed.' % shown(curable)):
            gone = [r['path'] for r in lost]
            self._startLoading([p for p in paths if p not in gone], [r['path'] for r in curable])
            return
        if ds is None:
            self.statusMessage.emit('no file was loaded')
            return
        self.statusMessage.emit('loaded %d files' % len(ds))
        self.dataLoaded.emit(ds)

    def _loadFailed(self, tb, worker=None):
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

    def calibrationDialog(self):
        """A pop-up with the calibration of the panel in use, an empty box for a value of the files; "Apply" sets it."""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Detector calibration')
        form = QtWidgets.QFormLayout(dialog)
        form.addRow(label('Provisional, for the values of the files, and the status line says so.  Empty: the value of the file;\n'
                          "the distance is that of each file changed by the change, %g mm when empty (also provisional)."
                          % flatPanel.DISTANCE_CHANGE))
        dialog.edits = {}
        for key, name in zip(flatPanel.KEYS, ('distance change (mm)', 'gamma zero (deg)', 'nu zero (deg)', 'centre (column row)')):
            value = flatPanel.CALIBRATION.get(key)
            dialog.edits[key] = QtWidgets.QLineEdit('' if value is None else ' '.join('%g' % v for v in np.ravel(value)))
            dialog.edits[key].setPlaceholderText("%g (the file's distance less %g mm)" % (flatPanel.DISTANCE_CHANGE, -flatPanel.DISTANCE_CHANGE)
                                                 if key == 'distanceChange' else 'the value of the file')
            form.addRow(name, dialog.edits[key])
        buttons = QtWidgets.QDialogButtonBox()
        dialog.applyButton = buttons.addButton('Apply', QtWidgets.QDialogButtonBox.ApplyRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        buttons.rejected.connect(dialog.reject)
        dialog.applyButton.clicked.connect(lambda *_args: self.applyCalibration({k: e.text() for k, e in dialog.edits.items()}) and dialog.accept())
        form.addRow(buttons)
        dialog.show()
        return dialog

    def applyCalibration(self, texts):
        """Set the calibration from the texts of the boxes and load the loaded files again with it; False if one is not a value."""
        try:
            new = {k: tuple(float(v) for v in t.split()) if k == 'centre' else float(t) for k, t in texts.items() if t.strip()}
            if len(new.get('centre', (0, 0))) != 2:
                raise ValueError('the centre is two numbers, column and row')
        except ValueError as exc:
            errorBox(self, APP_NAME, 'Not a calibration: %s' % exc)
            return False
        flatPanel.CALIBRATION.clear()
        flatPanel.CALIBRATION.update(new)
        self.main.replacedNote = ''
        if self.main.ds is not None and self.loadThread is None:
            self._startLoading([os.path.join(df.folder, df.fileName) for df in self.main.ds])
        return True

    def seriesDialog(self):
        """The loaded files grouped into the values of a series; "Use this series" hands it to the cut tabs."""
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return None
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Series of the loaded files')
        box = QtWidgets.QVBoxLayout(dialog)
        row = QtWidgets.QHBoxLayout()
        dialog.alongT = QtWidgets.QRadioButton('temperature')
        dialog.alongT.setChecked(True)
        dialog.alongB = QtWidgets.QRadioButton('field')
        dialog.alongN = QtWidgets.QRadioButton('file number')
        dialog.alongN.setToolTip('The scan number in the file name (dmc2022n012105: 12105); every file is its own value.')
        dialog.alongX = QtWidgets.QRadioButton('typed')
        dialog.alongX.setToolTip('A value typed for each file in the value column, e.g. the field set by hand.\n'
                                 'Files left empty are left out; files with the same value are joined.')
        dialog.labelEdit = QtWidgets.QLineEdit('field (T)')
        dialog.labelEdit.setToolTip('What the typed values are, as name (unit): on the panels and in the export.')
        dialog.typed = [float('nan')] * len(ds)
        dialog.tolerance = spin(5.0, 0.0, 100.0, 1.0, 2, 80)
        dialog.tolerance.setToolTip('A file within this many per cent of the lowest file of a value joins that value.')
        for w in (label('along'), dialog.alongT, dialog.alongB, dialog.alongN, dialog.alongX, dialog.labelEdit):
            row.addWidget(w)
        row.addWidget(pair('tolerance (%)', dialog.tolerance))
        row.addStretch(1)
        box.addLayout(row)
        dialog.table = QtWidgets.QTableWidget(0, 6)
        dialog.table.setHorizontalHeaderLabels(['value', 'files', 'of each file', 'spread', 'A3 (deg)', 'title'])
        box.addWidget(dialog.table, 1)

        def fill(*args):
            typed = dialog.alongX.isChecked()
            parameter = ('temperature' if dialog.alongT.isChecked() else 'field' if dialog.alongB.isChecked()
                         else 'file number' if dialog.alongN.isChecked() else dialog.labelEdit.text().strip() or 'typed')
            unit = {'temperature': 'K', 'field': 'T'}.get(parameter, '')
            groups, left = seriesGroups(ds, parameter, dialog.tolerance.value() / 100.0, dialog.typed if typed else None)
            # typed: a row per file, the value column to type in; else a row per value
            entries = [('%.6g' % v if np.isfinite(v) else '', [i]) for i, v in enumerate(dialog.typed)] if typed else \
                [(seriesName(v, parameter), g) for v, g in groups] + [('left out', [i]) for i, _ in left]
            rows = []
            for value, files in entries:
                each = [dialog.typed[i] if typed else Integration.parameterOf(ds[i], parameter) for i in files]
                spread = ('%.3g %s' % (max(each) - min(each), unit)).strip() if len(files) > 1 else ''
                a3 = '%.1f to %.1f' % (min(float(np.min(ds[i].A3)) for i in files), max(float(np.max(ds[i].A3)) for i in files))
                title = ', '.join(sorted(set(str(np.ravel(getattr(ds[i], 'title', ''))[0]) for i in files)))
                why = dict(left).get(files[0], '')
                rows.append([value, ', '.join(os.path.basename(ds[i].fileName) for i in files),
                             ', '.join('%.4g' % v for v in each if np.isfinite(v)), spread, a3, (title + '  ' + why).strip()])
            dialog.table.blockSignals(True)
            dialog.table.setRowCount(len(rows))
            for r, cells in enumerate(rows):
                for c, text in enumerate(cells):
                    # the cell being typed in is changed, not replaced
                    item = dialog.table.item(r, c)
                    item.setText(text) if item is not None else dialog.table.setItem(r, c, QtWidgets.QTableWidgetItem(text))
            dialog.table.blockSignals(False)
            dialog.table.resizeColumnsToContents()
            dialog.tolerance.setEnabled(parameter in ('temperature', 'field'))
            dialog.labelEdit.setEnabled(typed)
            dialog.series = {'parameter': parameter, 'tolerance': dialog.tolerance.value() / 100.0, 'groups': groups,
                             'left': left, 'values': list(dialog.typed) if typed else None}

        def edited(item):
            if dialog.alongX.isChecked() and item.column() == 0:
                try:
                    dialog.typed[item.row()] = float(item.text())
                except ValueError:
                    dialog.typed[item.row()] = float('nan')
                fill()
        dialog.table.itemChanged.connect(edited)
        for w in (dialog.alongT, dialog.alongB, dialog.alongN, dialog.alongX):
            w.toggled.connect(lambda on: on and fill())
        dialog.labelEdit.textChanged.connect(fill)
        dialog.tolerance.valueChanged.connect(fill)
        fill()
        buttons = QtWidgets.QDialogButtonBox()
        dialog.useButton = buttons.addButton('Use this series', QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)

        def use():
            self.main.series = dialog.series
            # the viewer steps through the files along the series, each with its value
            order = [(i, seriesName(v, dialog.series['parameter'])) for v, g in dialog.series['groups'] for i in g]
            self.main.interactiveTab.setDataSet(ds, [i for i, _n in order], ['%s   %s' % (n, os.path.basename(ds[i].fileName)) for i, n in order])
            self.statusMessage.emit('series of %d values along %s' % (len(dialog.series['groups']), dialog.series['parameter']))
        dialog.accepted.connect(use)
        dialog.resize(860, 420)
        dialog.show()
        self._seriesDialog = dialog
        return dialog

    def subtractDialog(self):
        """One value of the series minus another, or every value minus a reference: file by file with the file of the same
        A3 steps, scaled to the monitor of every step (DataSet.directSubtractDS, on copies: the loaded files keep their
        counts). The cut tabs' "whole series" then cuts the differences."""
        import copy
        series = self.main.series
        if series is None:
            errorBox(self, APP_NAME, 'Make a series first: "Series...".')
            return None
        p = series['parameter']
        names = [seriesName(v, p) for v, _g in series['groups']]
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Subtract')
        box = QtWidgets.QVBoxLayout(dialog)
        dialog.seriesMinus = QtWidgets.QRadioButton('the series minus the reference')
        dialog.seriesMinus.setChecked(True)
        dialog.oneMinus = QtWidgets.QRadioButton('one value minus another')
        box.addWidget(dialog.seriesMinus)
        box.addWidget(dialog.oneMinus)
        lists = QtWidgets.QHBoxLayout()
        dialog.first, dialog.second = QtWidgets.QListWidget(), QtWidgets.QListWidget()
        for w, title, row in ((dialog.first, 'value', 0), (dialog.second, 'minus (the reference)', len(names) - 1)):
            w.addItems(names)
            w.setCurrentRow(row)
            column = QtWidgets.QVBoxLayout()
            column.addWidget(label(title))
            column.addWidget(w)
            lists.addLayout(column)
        dialog.first.setEnabled(False)
        dialog.oneMinus.toggled.connect(dialog.first.setEnabled)
        box.addLayout(lists)
        buttons = QtWidgets.QDialogButtonBox()
        dialog.subtractButton = buttons.addButton('Subtract', QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)

        def subtract():
            ds, reference = self.main.ds, series['groups'][dialog.second.currentRow()]
            values = [series['groups'][dialog.first.currentRow()]] if dialog.oneMinus.isChecked() else [g for g in series['groups'] if g is not reference]
            sets, left = [], []
            with Busy(self.main, 'subtracting'):
                for value, files in values:
                    pairs, out = seriesPairs(ds, files, reference[1])
                    left += out
                    if pairs:
                        fg = DataSet.DataSet([copy.copy(ds[i]) for i, _j in pairs])
                        fg.directSubtractDS(DataSet.DataSet([ds[j] for _i, j in pairs]))
                        sets.append(('%s - %s' % (seriesName(value, p), seriesName(reference[0], p)), value, fg))
            if not sets:
                # no difference at all: the series is kept as it was (an empty one made the whole-series cuts raise)
                errorBox(self, APP_NAME, 'Nothing was subtracted: no file has a file of the reference with the same A3 '
                         'steps. The series is kept as it was.\n\n'
                         + '\n'.join(os.path.basename(ds[i].fileName) for i, _why in left))
                return
            self.main.series = dict(series, sets=sets)
            if left:
                errorBox(self, APP_NAME, 'Left out, without a file of the reference with the same A3 steps:\n'
                         + '\n'.join(os.path.basename(ds[i].fileName) for i, _why in left))
            self.statusMessage.emit('%d differences; "whole series" in the cut tabs cuts them' % len(sets))
        dialog.accepted.connect(subtract)
        dialog.show()
        for w in (dialog.first, dialog.second):     # once shown: the reference, at the end, in view
            w.scrollToItem(w.currentItem())
        self._subtractDialog = dialog
        return dialog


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
        self.alignButton = QtWidgets.QPushButton('Apply UB')
        self.alignButton.setToolTip(
            'Run DataSet.alignToRefs with these two reflections.\n'
            'Needs data to be loaded first.\n\n'
            'The projection vectors below stay as they are; when both are\n'
            'empty they become the two reflections.')
        self.alignButton.clicked.connect(self.applyUB)
        grid.addWidget(self.alignButton, 2, 0)
        self.fileUBButton = QtWidgets.QPushButton('Use the UB of the file')
        self.fileUBButton.setToolTip('Take the orientation and the cell that are stored in the loaded files, instead of two\n'
                                     'reflections.  Refused if it is a placeholder, does not belong to the cell of the\n'
                                     'file, or differs between the files.  It is what the instrument had, not verified.\n'
                                     'On loading it is applied by itself when it passes these checks.')
        self.fileUBButton.clicked.connect(lambda _checked=False: self.applyFileUB())
        grid.addWidget(self.fileUBButton, 2, 1)
        self.otherUBButton = QtWidgets.QPushButton('UB from another file...')
        self.otherUBButton.setToolTip('The UB stored in another ZEBRA file (read only), for files that have none yet; checked and\n'
                                      'applied as "Use the UB of the file", with the cell that follows from it.')
        self.otherUBButton.clicked.connect(lambda *_args: self.ubFromOtherFile())
        grid.addWidget(self.otherUBButton, 2, 2)
        self.ubHandButton = QtWidgets.QPushButton('UB by hand...')
        self.ubHandButton.setToolTip('Type or paste a UB (Q = UB hkl in 1/AA, as the report below prints it) and apply it;\n'
                                     'the cell follows from it.')
        self.ubHandButton.clicked.connect(lambda *_args: self.ubByHand())
        grid.addWidget(self.ubHandButton, 2, 3)
        outer.addWidget(box)

        box = QtWidgets.QGroupBox('projection vectors')
        grid = QtWidgets.QGridLayout(box)
        #: (p1, p2) as set with the button or by Apply UB; None before
        self.projection = None
        #: said in the label when the vectors could not be put on new files
        self.projectionNote = ''
        #: what Index without a seed put into the empty boxes, and the cell it was found with: {'p1': text, 'p2': text,
        #: 'cell': [a, b, c, alpha, beta, gamma]}, a box typed into since as None; None when it put nothing there
        self.filledProjection = None
        self.p1Edit = QtWidgets.QLineEdit('')
        self.p2Edit = QtWidgets.QLineEdit('')
        projTip = ('The two HKL directions the 3D viewer plots along.\n\n'
                   'They need no UB: they are kept and used as soon as there is one.\n'
                   'Apply UB leaves them as they are; if both are empty there, they\n'
                   'become the two reflections of the box above.  The third axis is\n'
                   'taken orthogonal to these two.\n\n'
                   'Index without a seed (UB tab) names the plane by them: of the\n'
                   'equivalent settings it takes the one with p1 and p2 horizontal.\n'
                   'If both are empty it fills them with the scattering plane it found,\n'
                   'with (0 0 1) as p2, upwards in the figures, when it is in the plane.\n'
                   'Those it filled are cleared when a new cell comes, typed or with new\n'
                   'files: a, b or c more than %g %% from the cell they were found with, or\n'
                   'alpha, beta or gamma more than %g deg (another lattice type).  An\n'
                   'adjusted or refined cell keeps them, and so does another scan of the\n'
                   'same crystal.  Vectors typed here are never cleared.'
                   % (100 * autoUB.NEW_CELL_LENGTH, autoUB.NEW_CELL_ANGLE))
        for key, edit, example in (('p1', self.p1Edit, '1 1 0'), ('p2', self.p2Edit, '0 0 1')):
            edit.setPlaceholderText('e.g. %s' % example)
            edit.textEdited.connect(lambda _text, key=key: self._typedInto(key))
        grid.addWidget(pair('p1 (HKL)', self.p1Edit, projTip), 0, 0)
        grid.addWidget(pair('p2 (HKL)', self.p2Edit, projTip), 0, 1)
        self.setProjectionButton = QtWidgets.QPushButton('Set projection vectors')
        self.setProjectionButton.setToolTip(
            'Set the two directions the plots run along, with or without a UB.\n'
            'Without one they are kept and applied when a UB is; the viewer and the\n'
            'plots show r.l.u. only once there is a UB, and are in Q (1/AA) until then.')
        self.setProjectionButton.clicked.connect(lambda *_args: self.setProjection())
        grid.addWidget(self.setProjectionButton, 1, 0)
        self.projectionLabel = QtWidgets.QLabel('')
        self.projectionLabel.setWordWrap(True)
        self.projectionLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        grid.addWidget(self.projectionLabel, 2, 0, 1, 2)
        outer.addWidget(box)

        self.ubApplied = False
        #: where the UB in use came from, for the report: '' when there is none
        self.ubSource = ''
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        outer.addWidget(self.report, 1)
        self.ubChanged.connect(self.updateProjectionLabel)
        for w in self.cellEdits:
            w.valueChanged.connect(self._cellChanged)
            # typed: judged when the box is left, not at every key (5.1 typed over 5.0 passes through 5)
            w.editingFinished.connect(lambda: self.forgetFilledProjection())
        self.updateProjectionLabel()

    def unitCell(self):
        return [w.value() for w in self.cellEdits]

    def fillProjection(self, p1, p2):
        """Put p1 and p2 (text) into the boxes for Index without a seed; they are its own until typed into."""
        self.p1Edit.setText(p1)
        self.p2Edit.setText(p2)
        self.filledProjection = {'p1': p1, 'p2': p2, 'cell': [float(v) for v in self.unitCell()]}

    def _typedInto(self, key):
        if self.filledProjection is not None:
            self.filledProjection[key] = None

    def forgetFilledProjection(self):
        """Clear the boxes Index without a seed filled, and nobody typed into since, when the cell is a new one
        (autoUB.newCell against the cell they were found with); an adjusted cell keeps them."""
        filled = self.filledProjection
        if filled is None or not autoUB.newCell(filled['cell'], self.unitCell()):
            return
        self.filledProjection = None
        cleared = [key for key, edit in (('p1', self.p1Edit), ('p2', self.p2Edit))
                   if filled[key] is not None and edit.text() == filled[key]]
        for key in cleared:
            getattr(self, key + 'Edit').setText('')
        if cleared:
            text = lambda cell: ' '.join('%g' % round(float(v), 4) for v in cell)
            self.statusMessage.emit('%s from Index without a seed cleared: new cell %s, they were found with %s'
                                    % (' and '.join(cleared), text(self.unitCell()), text(filled['cell'])))

    def filledSettings(self):
        """For the settings file: what Index without a seed filled ('' for nothing) and the cell then (the cell now when
        it filled nothing, so that the entry is always of one kind)."""
        filled = self.filledProjection or {}
        return {'p1': filled.get('p1') or '', 'p2': filled.get('p2') or '',
                'cell': [float(v) for v in filled.get('cell', self.unitCell())]}

    def setFilledSettings(self, saved):
        """Back from the settings file, after the boxes; anything not of that kind is taken as nothing filled."""
        self.filledProjection = None
        try:
            p1, p2, cell = saved.get('p1'), saved.get('p2'), [float(v) for v in saved.get('cell')]
        except (AttributeError, TypeError, ValueError):
            return
        if len(cell) == 6 and isinstance(p1, str) and isinstance(p2, str) and (p1 or p2):
            self.filledProjection = {'p1': p1 or None, 'p2': p2 or None, 'cell': cell}

    def _cellChanged(self, *_args):
        """Without a UB the vectors on the files follow the cell typed here; the label always does."""
        ds = getattr(self.main, 'ds', None)
        if ds is not None and self.projection is not None and not self.ubApplied:
            try:
                self.putProjection(ds, *self.projection)
            except Exception:
                pass
        self.updateProjectionLabel()

    def setUnitCell(self, cell):
        for w, v in zip(self.cellEdits, cell):
            w.setValue(float(v))
        self.forgetFilledProjection()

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
        if np.linalg.norm(np.cross(h1, h2)) < 1e-6 * np.linalg.norm(h1) * np.linalg.norm(h2):
            errorBox(self, APP_NAME, 'HKL1 (%g %g %g) and HKL2 (%g %g %g) are %s: two reflections on one line through the '
                     'origin do not fix the orientation.\n\nIndex the second reflection with indices that are not a '
                     'multiple of the first.' % (tuple(h1) + tuple(h2) + ('opposite' if np.dot(h1, h2) < 0 else 'parallel',)))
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
                'To change only the projection vectors, use "Set projection vectors".\n\nReplace it?'):
            return
        # The projection vectors stay as they are. An empty field defaults to
        # the aligned plane, as the shortest indices
        # along the two reflections: (3 3 0) and (0 0 6) are plotted along
        # (1 1 0) and (0 0 1).
        typed1, typed2 = self.p1Edit.text().strip(), self.p2Edit.text().strip()
        try:
            p1 = parseVector(typed1) if typed1 else shortest(h1)
            p2 = parseVector(typed2) if typed2 else shortest(h2)
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        problem = projectionProblem(cell, p1, p2)
        if problem:
            errorBox(self, APP_NAME, 'Projection vectors: ' + problem)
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
        self.projection = (list(p1), list(p2))
        self.projectionNote = ''
        self.ubSource = 'two reflections, (%g %g %g) and (%g %g %g)' % (tuple(h1) + tuple(h2))
        self.describe()
        self.statusMessage.emit('UB applied')
        self.ubChanged.emit()

    def applyFileUB(self, quiet=False):
        """The UB and the cell that the loaded files carry. quiet, on loading: only when no UB is in use, without a word
        when it is not applied. True when it was applied."""
        ds = self.main.ds
        errorBox = (lambda *_args: None) if quiet else globals()['errorBox']
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        if quiet and self.ubApplied:
            return
        for df in ds:
            problem = zebraUB.problem(df.fileUB / (2.0 * np.pi), df.fileCell)
            if problem:
                none = 'placeholder' in problem or not np.any(df.fileUB)
                errorBox(self, APP_NAME, '%s: %s%s.\n\nIt is not applied.  To get a UB:\n'
                         '- 3D viewer: Pick peak on the map for Q1 and Q2 of this tab, and press Apply UB; or\n'
                         '- 3D viewer: Collect peaks, then UB tab: Index without a seed; or\n'
                         '- File menu: Load UB.' % (os.path.basename(df.fileName), problem, ': no UB was stored' if none else ''))
                return
            if not zebraUB.same(ds[0].fileUB, df.fileUB):
                errorBox(self, APP_NAME, 'The files have different UB: that of %s is not that of %s.\n\nNone is applied.'
                         % (os.path.basename(df.fileName), os.path.basename(ds[0].fileName)))
                return
        try:
            typed = [edit.text().strip() for edit in (self.p1Edit, self.p2Edit)]
            axes = [parseVector(text) if text else default for text, default in zip(typed, ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))]
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        if self.ubApplied and not self.ubSource.startswith('the UB of the file') and not confirmBox(
                self, APP_NAME, 'The UB in use is %s.\n\nThe UB of the file replaces it.\n\nReplace it?' % self.ubSource):
            return
        cell = cellFromUB(ds[0].fileUB)
        try:
            for df in ds:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='Updating UB matrix with B', category=UserWarning)
                    df.sample.unitCell = np.array(cell)
                df.sample.UB = np.array(df.fileUB)
                df.sample.getProjectionVectorsFromUB()
            if any(typed):
                ds.setProjectionVectors(axes[0], axes[1], p3=None)
        except Exception:
            reportException(self, 'The UB of the file')
            return
        self.setUnitCell(cell)
        self.cellNote = cellNote(ds[0].fileCell, cell, os.path.basename(ds[0].fileName))
        self.checkLines = []
        self.ubApplied = True
        proj = np.asarray(ds[0].sample.projectionVectors, dtype=float)
        self.projection, self.projectionNote = (list(proj[:, 0]), list(proj[:, 1])), ''
        self.ubSource = 'the UB of the file %s%s (as stored, not verified%s)' % (
            os.path.basename(ds[0].fileName), ' and %d more' % (len(ds) - 1) if len(ds) > 1 else '',
            '; applied on loading' if quiet else '')
        self.describe()
        self.statusMessage.emit('UB of the file applied')
        self.ubChanged.emit()
        return True

    def ubByHand(self):
        """A pop-up with the UB as nine boxes, filled with the UB in use; "Apply this UB" applies what is typed."""
        if self.main.ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return None
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('UB by hand')
        box = QtWidgets.QVBoxLayout(dialog)
        dialog.note = label('Q = UB hkl in 1/AA, as the report prints it.  Nine numbers pasted into a box fill all nine.')
        box.addWidget(dialog.note)
        grid = QtWidgets.QGridLayout()
        dialog.cells = [QtWidgets.QLineEdit() for _ in range(9)]

        def spread(text):
            numbers = text.replace(',', ' ').split()
            for edit, number in zip(dialog.cells, numbers if len(numbers) == 9 else []):
                edit.blockSignals(True)
                edit.setText(number)
                edit.blockSignals(False)
        # (ZEBRA) the convention of the numbers: DMCpy's (Q = UB hkl, 2 pi inside), or the ZEBRA file's (without 2 pi), as
        # "Use the UB of the file" takes it. Each fills the boxes with the UB in use in its convention.
        dialog.asReport = QtWidgets.QRadioButton('as the report prints it (DMCpy)')
        dialog.asZebra = QtWidgets.QRadioButton('as in the ZEBRA file')
        dialog.asZebra.setToolTip('entry1/sample/UB as NICOS stores it, without 2 pi: the UB applied is 2 pi times it, as\n'
                                  '"Use the UB of the file" does.  Choose before pasting: the boxes are filled again.')
        (dialog.asZebra if getattr(self, 'ubConvention', 'report') == 'zebra' else dialog.asReport).setChecked(True)

        def fill(*_args):
            self.ubConvention = 'zebra' if dialog.asZebra.isChecked() else 'report'
            dialog.note.setText(('entry1/sample/UB as the ZEBRA file stores it, without 2 pi (2 pi times it is applied).' if dialog.asZebra.isChecked()
                                 else 'Q = UB hkl in 1/AA, as the report prints it.') + '  Nine numbers pasted into a box fill all nine.')
            scale = 2.0 * np.pi if dialog.asZebra.isChecked() else 1.0
            for k, edit in enumerate(dialog.cells):
                edit.blockSignals(True)
                edit.setText('%+.6f' % (np.ravel(self.main.ds[0].sample.UB)[k] / scale) if self.ubApplied else edit.text())
                edit.blockSignals(False)
        for k, edit in enumerate(dialog.cells):
            edit.textChanged.connect(spread)
            grid.addWidget(edit, k // 3, k % 3)
        fill()
        dialog.asZebra.toggled.connect(fill)
        row = QtWidgets.QHBoxLayout()
        for w in (dialog.asReport, dialog.asZebra):
            row.addWidget(w)
        row.addStretch(1)
        box.addLayout(row)
        box.addLayout(grid)
        buttons = QtWidgets.QDialogButtonBox()
        dialog.applyButton = buttons.addButton('Apply this UB', QtWidgets.QDialogButtonBox.ApplyRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        buttons.rejected.connect(dialog.reject)
        dialog.applyButton.clicked.connect(lambda *_args: self.applyTypedUB(
            [e.text() for e in dialog.cells], 2.0 * np.pi if dialog.asZebra.isChecked() else 1.0) and dialog.accept())
        box.addWidget(buttons)
        dialog.show()
        self._ubDialog = dialog
        return dialog

    def ubFromOtherFile(self, path=None):
        """entry1/sample/UB and the cell of another ZEBRA file, read only, checked as the UB of the file; True when applied."""
        if self.main.ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return False
        path = path or QtWidgets.QFileDialog.getOpenFileName(self, 'UB from another file', '', 'ZEBRA files (*.hdf)')[0]
        if not path:
            return False
        try:
            import h5py
            with h5py.File(path, 'r') as f:
                if 'entry1/ZEBRA' not in f:
                    raise ValueError('not a ZEBRA file')
                ub, cell = [np.ravel(f[k][()]).astype(float) if k in f else np.zeros(0) for k in ('entry1/sample/UB', 'entry1/sample/cell')]
            problem = 'no UB is stored' if ub.size != 9 or cell.size < 6 else zebraUB.problem(ub.reshape(3, 3), cell[:6])
        except (OSError, ValueError) as exc:
            problem = str(exc)
        if problem:
            errorBox(self, APP_NAME, '%s: %s.\n\nIt is not applied.' % (os.path.basename(path), problem))
            return False
        return self.applyTypedUB(list(ub), 2.0 * np.pi, 'from file %s (read only, not verified)' % os.path.basename(path), cell[:6])

    def applyTypedUB(self, texts, scale=1.0, source='typed by hand', stored=None):
        """The UB of nine numbers, row by row, times scale (2 pi for the ZEBRA file's), on every file, with the cell that
        follows from it; True when applied."""
        try:
            ub = scale * np.array([float(t) for t in texts], dtype=float).reshape(3, 3)
        except ValueError:
            errorBox(self, APP_NAME, 'A UB is nine numbers, row by row.')
            return False
        if not np.linalg.det(ub) > 1e-12 * np.abs(ub).max() ** 3:
            errorBox(self, APP_NAME, 'This UB has the determinant %.3g.  It must be positive: a singular matrix has no cell,\n'
                     'and a negative one is a mirror image.' % np.linalg.det(ub))
            return False
        if self.ubApplied and not confirmBox(self, APP_NAME, 'The UB in use is ' + self.ubSource + '.\n\nReplace it by the UB %s?' % source):
            return False
        cell, use = cellFromUB(ub), self.projectionInUse()
        try:     # the projection vectors as the UB tab's Apply does
            p1 = parseVector(self.p1Edit.text()) if self.p1Edit.text().strip() else (list(use[0]) if use else parseVector(self.hkl1Edit.text()))
            p2 = parseVector(self.p2Edit.text()) if self.p2Edit.text().strip() else (list(use[1]) if use else parseVector(self.hkl2Edit.text()))
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return False
        try:
            with Busy(self.main, 'applying the UB'):
                UB.applyToDataSet(self.main.ds, {'ub': ub, 'cell': cell}, p1, p2)
        except Exception:
            reportException(self, 'Applying the UB')
            return False
        # before the cell is set: its signal refreshes the label and rewrites vectors when there is no UB
        self.projection, self.ubApplied, self.ubSource, self.checkLines = ([float(v) for v in p1], [float(v) for v in p2]), True, source, []
        df = self.main.ds[0]
        self.cellNote = cellNote(df.fileCell if stored is None else stored, cell, 'the file' if stored is not None else os.path.basename(df.fileName))
        self.setUnitCell(cell)
        self.describe()
        self.statusMessage.emit('UB applied')
        self.ubChanged.emit()
        return True

    def setProjection(self):
        """The projection vectors alone, with or without a UB; the UB stays.

        Without a UB DMCpyZEBRA's Sample.setProjectionVectors is not called (it would build the rotation
        from the B matrix alone): the vectors are kept here and written on the samples as P1, P2, P3
        and projectionVectors, and ds.setProjectionVectors puts them on when a UB is applied."""
        try:
            p1 = parseVector(self.p1Edit.text())
            p2 = parseVector(self.p2Edit.text())
            problem = projectionProblem(self.unitCell(), p1, p2)
            if problem:
                raise ValueError(problem)
        except ValueError as exc:
            errorBox(self, APP_NAME, 'Could not set the projection vectors:\n%s' % exc)
            return
        ds = self.main.ds
        if ds is not None:
            try:
                self.putProjection(ds, p1, p2)
            except Exception as exc:
                errorBox(self, APP_NAME, 'Could not set the projection vectors:\n%s' % exc)
                return
        self.projection = (list(p1), list(p2))
        self.projectionNote = ''
        self.describe()
        if ds is not None and self.ubApplied:
            viewer = self.main.viewerTab
            if viewer.viewer is not None and getattr(viewer, 'builtRlu', True):
                viewer.discard()
                viewer.placeholder.setVisible(True)
        self.statusMessage.emit('projection vectors (%g %g %g) and (%g %g %g)%s'
                                % (tuple(p1) + tuple(p2) + ('' if self.ubApplied else '; no UB yet, they wait for one',)))

    def putProjection(self, ds, p1, p2):
        """On the files: with a UB through DataSet.setProjectionVectors, without one only the vectors."""
        if self.ubApplied:
            ds.setProjectionVectors(p1, p2, p3=None)
            return
        p1, p2, p3, _angle = projectionTriple(self.unitCell(), p1, p2)
        for sample in ds.sample:
            sample.P1, sample.P2, sample.P3 = p1.copy(), p2.copy(), p3.copy()
            sample.projectionVectors = np.array([p1, p2, p3]).T

    def projectionInUse(self):
        """(p1, p2) now on the first file, else the ones kept here, else None."""
        ds = self.main.ds
        if ds is not None:
            proj = getattr(ds[0].sample, 'projectionVectors', None)
            if proj is getattr(ds[0].sample, 'projectionOfLoading', None):
                proj = None                 # ZEBRA's loading put them there, from the UB of the file
            if proj is not None and np.shape(proj) == (3, 3):
                proj = np.asarray(proj, dtype=float)
                return list(proj[:, 0]), list(proj[:, 1])
        return self.projection

    def updateProjectionLabel(self, *_args):
        vectors = self.projectionInUse()
        ds = self.main.ds
        ub = 'UB applied: ' + (self.ubSource or 'applied') if self.ubApplied else 'no UB applied'
        if vectors is None:
            self.projectionLabel.setText('No projection vectors set%s; %s' % (self.projectionNote, ub))
            return
        # with a UB the cell that counts is the one on the data, otherwise the one typed here
        cell = np.ravel(ds[0].sample.unitCell) if (self.ubApplied and ds is not None) else self.unitCell()
        text = lambda v: '(' + ' '.join('%g' % round(float(x), 4) for x in v) + ')'
        try:
            p1, p2, p3, angle = projectionTriple(cell, *vectors)
            self.projectionLabel.setText('p1 = %s, p2 = %s, p3 = %s; angle between p1 and p2 = %.2f deg; %s'
                                         % (text(p1), text(p2), text(p3), angle, ub))
        except Exception:
            self.projectionLabel.setText('p1 = %s, p2 = %s; %s' % (text(vectors[0]), text(vectors[1]), ub))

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
            except (ValueError, ZeroDivisionError, OverflowError):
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
        # the projection vectors set before belong to the sample, not to the files: put them on these
        if self.projection is not None and self.main.ds is not None:
            try:
                self.putProjection(self.main.ds, *self.projection)
            except Exception as exc:
                self.projection = None
                self.projectionNote = ' (the earlier ones could not be put on the new files: %s)' % exc
                self.statusMessage.emit('Projection vectors not kept for the new files (%s): set them again.' % exc)
        self.updateProjectionLabel()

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
        self.updateProjectionLabel()
        if ds is None:
            self.report.setPlainText('No data loaded.')
            return
        df = ds[0]
        lines = ['files      : %d' % len(ds),
                 'wavelength : %.4f AA   (Ki = %.4f 1/AA)' % (df.wavelength, df.Ki),
                 flatPanel.UNVERIFIED, flatPanel.EFFICIENCY] + ([flatPanel.NOTE] if flatPanel.NOTE else [])
        lines += ['%s: %s' % (os.path.basename(d.fileName), d.remark) for d in ds if d.remark]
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
        lines.append('sample height : %+.2f mm%s   2theta zero : %+.3f deg%s'
                     % (1e3 * float(df.sampleOffsetZ),
                        ' (beam follows the sample)' if getattr(df, 'beamFollowsSample', False) else '',
                        float(df.twoThetaOffset), ' (+ lowers |2theta|)' if flatPanel.CYLINDER else ''))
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
                    'A3', 'residual', 'ring', 'status', 'kind', 'S/N', 'distance']

    def __init__(self, main):
        super(UBTab, self).__init__()
        self.main = main
        self._volume = None
        self._ticks = {}
        self._ticksSig = self._rowsSig = None
        self._filling = False
        self._undo = []
        self._build()

    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(self._buildPredict())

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
                                  'from a tilt, and on the flat panel of ZEBRA, where the nu zero\n'
                                  'of the panel moves the reflections the same way.')
        self.fitCell = QtWidgets.QCheckBox('cell')
        self.fitCell.setToolTip('Refine the cell within its lattice system, in the parameters the reflections\n'
                                'determine: c is held when they are all (h k 0).  Which parameters: What to\n'
                                'refine.  Off by default: fitting cell and orientation together lets a wrong\n'
                                'index hide in a wrong cell.')
        self.fitZero = QtWidgets.QCheckBox('2theta zero')
        self.fitZero.setToolTip('Refine an offset of the detector angle (on ZEBRA the gamma of the panel; its nu\n'
                                'zero and distance are in What to refine).  It and the cell both change |Q|, so\n'
                                'refining the two together is flagged.\n\n' +
                                ('A positive zero lowers |2theta|: it is added to the 2theta of the\n'
                                 'pixels, which is negative on DMC.  The twoThetaOffset of the powder\n'
                                 'export goes the other way: it is added to |2theta|.' if flatPanel.CYLINDER else
                                 'On ZEBRA a positive zero is added to the gamma of the arm, as the gamma\n'
                                 'zero of the panel calibration ("Detector calibration..." in the Files tab).'))
        self.beamFollows = QtWidgets.QCheckBox('beam follows sample')
        self.beamFollows.setToolTip('Leave unticked for the focusing monochromator: the beam is\n'
                                    'aimed at the centre of the goniometer and a displaced sample\n'
                                    'is simply off centre.  Tick it for a flat monochromator.')
        self.findButton = QtWidgets.QPushButton('Find peaks')
        self.refineButton = QtWidgets.QPushButton('Refine UB')
        self.applyRefinedButton = QtWidgets.QPushButton('Apply refined UB')
        self.applyRefinedButton.setEnabled(False)
        self.findButton.clicked.connect(self.findPeaks)
        self.refineButton.clicked.connect(self.refineUB)
        self.applyRefinedButton.clicked.connect(self.applyRefined)
        grid.addWidget(self.maskAl, 0, 0)
        grid.addWidget(self.maskCu, 0, 1)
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
        # the cell parameters chosen in What to refine, by name, whatever the lattice ('a' is a = b of a hexagonal cell)
        self.refineCell = {name: True for name in UB.CELL_PARAMETERS['triclinic']}
        # the extras of ZEBRA's flat panel that have no tick of their own in this row
        self.refineExtra = {'nuZero': False, 'distance': False}
        self.choiceButton = QtWidgets.QPushButton('What to refine...')
        self.choiceButton.setToolTip('One tick per free parameter of the cell of the Sample tab, and the sample height,\n'
                                     'the 2theta zero and the propagation vector.  What the ticked reflections do not\n'
                                     'determine is greyed, the reason in its tooltip, and held when refining.  The\n'
                                     'choice is saved with the settings.')
        self.choiceButton.clicked.connect(self.whatToRefine)
        row.addWidget(label('also refine:'))
        for w in (self.fitHeight, self.fitCell, self.fitZero, self.fitK, self.beamFollows, self.useSatellites,
                  self.choiceButton):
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
            'strong peaks are satellites) and is refused when it explains too little,\n'
            'or when another orientation explains as much.  Of the equivalent settings\n'
            'it takes the one nearest the UB of the file, if the files have one.\n\n'
            'With an empty peak table it first finds the peaks in the loaded scans itself\n'
            '(those at the edge of the data or on a powder ring flagged); with peaks in the\n'
            'table, collected in the 3D viewer or found before, it uses those that are ticked.')
        self.autoIndexButton.clicked.connect(self.autoIndex)
        self.alignedBox = QtWidgets.QCheckBox('aligned: the plane of p1 and p2 is horizontal')
        self.alignedBox.setToolTip('The crystal is aligned with the plane of p1 and p2 (Sample tab) horizontal,\n'
                                   'within %g degrees, and only the turn about the A3 axis is unknown: one\n'
                                   'reflection is then enough.  Unticked: the crystal is not aligned at all.' % autoUB.TILT)
        self.friedelButton = QtWidgets.QPushButton('Check Friedel pairs')
        self.friedelButton.setToolTip(
            'The sample height from the reflections measured at both h and -h, with no\n'
            'model: the vertical position of the two, added, is twice the shift a\n'
            'sample off the plane gives to everything, whatever the orientation.\n\n'
            'Needs a scan that reaches both, i.e. more than 180 degrees of A3.')
        self.friedelButton.clicked.connect(self.checkFriedel)
        grid.addWidget(self.friedelButton, 3, 1)
        outer.addWidget(box)
        unknown = QtWidgets.QGroupBox('Unknown orientation: index without a seed')
        unknownRow = QtWidgets.QHBoxLayout(unknown)
        unknownRow.addWidget(self.autoIndexButton)
        unknownRow.addWidget(self.alignedBox)
        unknownRow.addWidget(label('Uses the cell, centring and propagation vector, and the peaks in the table (collected in the '
                                   '3D viewer), or finds them itself when the table is empty.  The UB in use is replaced only '
                                   'if you choose it.'))
        unknownRow.addStretch(1)
        outer.addWidget(unknown)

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
        self.peakTable.itemChanged.connect(self._tickChanged)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.report.setPlaceholderText('A UB from the data: press Index without a seed (it finds the peaks itself, or uses the peaks '
                                       'you collected in the 3D viewer). Tick aligned when the plane of p1 and p2 (Sample tab) is '
                                       'horizontal.')
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        tableBox = QtWidgets.QWidget()
        tableLayout = QtWidgets.QVBoxLayout(tableBox)
        tableLayout.setContentsMargins(0, 0, 0, 0)
        tableLayout.addLayout(self.filterRow)
        tableLayout.addWidget(self.peakTable, 1)
        split.addWidget(tableBox)
        split.addWidget(self.report)
        outer.addWidget(split, 1)

    def _buildPredict(self):
        box = QtWidgets.QGroupBox('Predict from the UB, then check')
        row = QtWidgets.QHBoxLayout(box)
        self.predictButton = QtWidgets.QPushButton('Predict the reflections')
        self.predictButton.setToolTip(
            'Every reflection the lattice centring allows, and every satellite G + k and\n'
            'G - k of each propagation vector typed on the Sample tab, that the loaded files\n'
            'reach: on the detector and within the A3 scan.  They go into the table as\n'
            '"predicted", not ticked.  Predicting again replaces the predicted rows and keeps\n'
            'the collected peaks.  Needs a UB.')
        self.measureButton = QtWidgets.QPushButton('Check reflections')
        self.measureButton.setToolTip(
            'Look for each predicted peak in the data, inside a sphere of the radius given\n'
            'round the prediction and nowhere else.  Found: signal to noise high enough, the\n'
            'centre inside the sphere and not at its edge, enough of the sphere measured.\n'
            'Found lattice reflections are ticked; found satellites are not (a wrong k would\n'
            'pull the UB), tick them yourself.  The reason a peak was not found is the tooltip\n'
            'of its status.')
        self.limits = [spin(0, 0, 99, 1, None, 56) for _ in 'hkl']
        for w in self.limits:
            w.setSpecialValueText('none')
            w.setToolTip('Largest |index| predicted along this axis; none = no limit.')
        self.radius = spin(0.12, 0.02, 1.0, 0.01, 3, 70)
        self.radius.setToolTip('Radius (1/AA) of the sphere round a prediction in which its peak is looked\n'
                               'for.  Default 0.12: four voxels of 0.03, several times what the UB of\n'
                               'the tutorial data is off by, and well below half the distance between\n'
                               'neighbouring reflections (0.35 along c*).  Larger when the UB is rough.')
        self.minSN = spin(6.0, 1.0, 1000.0, 0.5, 1, 70)
        self.minSN.setToolTip('Signal over noise a peak needs to count as found.  In 3000 spheres of pure\n'
                              'noise it was 2.2 at the median and 5.1 at most; 6 keeps a margin.')
        self.settingsDialog = QtWidgets.QDialog(self)
        self.settingsDialog.setWindowTitle('Predict and check: settings')
        form = QtWidgets.QFormLayout(self.settingsDialog)
        holder = QtWidgets.QWidget()
        holderBox = QtWidgets.QHBoxLayout(holder)
        holderBox.setContentsMargins(0, 0, 0, 0)
        for w in self.limits:
            holderBox.addWidget(w)
        form.addRow('|h| |k| |l| up to', holder)
        form.addRow('radius (1/AA)', self.radius)
        form.addRow('S/N at least', self.minSN)
        self.settingsButton = QtWidgets.QPushButton('Settings...')
        self.settingsButton.setToolTip('The largest |h| |k| |l|, the radius and the S/N for Predict and Check.\n'
                                       'The defaults suit most data.  The same values are used when peaks are\n'
                                       'collected in the 3D viewer.')
        self.settingsButton.clicked.connect(self.openSettings)
        self.plotButton = QtWidgets.QPushButton('Check against the lattice')
        self.plotButton.setToolTip('The planner\'s map with the reflections on it: the region the loaded files measured (blue),\n'
                                   'the Al/Cu rings if ticked, and the rows the "show" buttons let through: open circle =\n'
                                   'predicted, not checked; dot at the measured position with a line to the prediction =\n'
                                   'found; open square at the prediction = not found; satellites orange.')
        self.plotButton.clicked.connect(self.plotReflections)
        self.cutsButton = QtWidgets.QPushButton('Show cuts')
        self.cutsButton.setToolTip('Select up to 6 rows in the table.  Three cuts through the volume round each: along Q,\n'
                                   'across Q in the horizontal plane, and vertical (length 2 x 2 radius, summed over a\n'
                                   'third of the radius).  Dashed = predicted place, solid = where it is now.  Click in a\n'
                                   'panel to put the reflection there along that direction: the row becomes found,\n'
                                   '"by hand", ticked, and Check reflections leaves it alone.')
        self.cutsButton.clicked.connect(self.showCuts)
        self.filterRow = QtWidgets.QHBoxLayout()
        self.filterRow.addWidget(label('show'))
        self.filterButtons = {}
        for name in ('all', 'found', 'not found', 'in use'):
            button = QtWidgets.QRadioButton(name)
            button.setChecked(name == 'all')
            button.toggled.connect(self.applyFilter)
            self.filterButtons[name] = button
            self.filterRow.addWidget(button)
        self.filterRow.addStretch(1)
        self.predictButton.clicked.connect(self.predictReflections)
        self.measureButton.clicked.connect(self.measurePositions)
        row.addWidget(self.predictButton)
        row.addWidget(self.measureButton)
        row.addWidget(self.plotButton)
        row.addWidget(self.cutsButton)
        row.addWidget(self.settingsButton)
        row.addStretch(1)
        return box

    def showCuts(self):
        """Three cuts and three maps through the volume round each selected row; a click moves the row in that panel's directions."""
        table = self.peakTable
        rows = [self.peaks[table.item(r, 0).data(QtCore.Qt.UserRole)] for r in sorted({i.row() for i in table.selectedIndexes()})]
        rows = [p for p in rows if p.get('state')]
        if self.main.ds is None or not rows or len(rows) > 6:
            errorBox(self, APP_NAME, 'Select one to six predicted or checked rows in the table first (%d now).' % len(rows))
            return
        intensity, centres, _voxel = self.volume()
        data = np.asarray(intensity, dtype=float)
        steps = [float(c[1] - c[0]) for c in centres]
        radius, step = self.radius.value(), min(steps)
        t = np.arange(-2 * radius, 2 * radius + 0.5 * step, step)
        tube = np.arange(-0.5 * radius / 3.0, 0.5 * radius / 3.0 + 0.5 * step, step)
        z = np.array([0.0, 0.0, 1.0])

        def look(c0, dirs, grids, keep):
            pts = (c0 + grids[0][:, None, None, None] * dirs[0] + grids[1][None, :, None, None] * dirs[1]
                   + grids[2][None, None, :, None] * dirs[2])
            index = [np.rint((pts[..., a] - centres[a][0]) / steps[a]).astype(int) for a in range(3)]
            ok = np.all([(index[a] >= 0) & (index[a] < len(centres[a])) for a in range(3)], axis=0)
            values = np.where(ok, data[tuple(np.clip(index[a], 0, len(centres[a]) - 1) for a in range(3))], np.nan)
            return np.nansum(values, axis=tuple(range(keep, 3)))

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Cuts round the selected reflections: click where the peak is')
        dialog.resize(1000, 460 * len(rows) + 90)
        box = QtWidgets.QVBoxLayout(dialog)
        box.addWidget(label('Click in a cut to put the peak there (along that direction), in a map to put it there in both.'))
        canvas = Canvas(dialog, 10.0, 4.6 * len(rows))
        box.addWidget(canvas, 1)
        axes = np.atleast_2d(canvas.figure.subplots(2 * len(rows), 3))
        hkls = [' '.join('%.3g' % v for v in p['hkl']) if p.get('hkl') is not None else '?' for p in rows]
        panels, marks = {}, {}
        for r, p in enumerate(rows):
            c0 = np.asarray(p['q'] if p['state'] == 'found' else p.get('qpred', p['q']), dtype=float)
            along = c0 / np.linalg.norm(c0)
            across = np.cross(z, along)
            across = across / np.linalg.norm(across) if np.linalg.norm(across) > 1e-6 else np.array([1.0, 0.0, 0.0])
            names = {'a': ('along Q', along), 'c': ('across Q', across), 'v': ('vertical', z)}
            for k, (keys, keep) in enumerate((('acv', 1), ('cav', 1), ('vac', 1), ('acv', 2), ('avc', 2), ('cva', 2))):
                dirs = [names[x][1] for x in keys]
                shown = dirs[:keep]
                ax = axes[2 * r + (keep == 2), k % 3]
                grids = (t, t if keep == 2 else tube, tube)
                curve = look(c0, dirs, grids, keep)
                coords = lambda q, c0=c0, shown=shown: [float((np.asarray(q) - c0) @ d) for d in shown]
                where = coords(p['q']) if p['state'] == 'found' else [0.0] * keep
                if keep == 1:
                    ax.plot(t, curve, '-', color='0.3', lw=0.8)
                    ax.axvline(coords(p.get('qpred', c0))[0], color='tab:blue', ls='--', lw=0.9)
                    marks[ax] = ax.axvline(where[0], color='tab:red', lw=0.9)
                    ax.set_xlabel(names[keys[0]][0] + ' (1/AA)', fontsize=7)
                else:
                    ax.pcolormesh(t, t, curve.T, cmap='Greys', shading='nearest')
                    ax.plot(*[[v] for v in coords(p.get('qpred', c0))], '+', color='tab:blue', ms=9)
                    marks[ax] = ax.plot([where[0]], [where[1]], 'o', mfc='none', mec='tab:red', ms=8)[0]
                    ax.set_xlabel(names[keys[0]][0], fontsize=7)
                    ax.set_ylabel(names[keys[1]][0], fontsize=7)
                ax.tick_params(labelsize=7)
                panels[ax] = (p, c0, shown, coords)
            axes[2 * r, 1].set_title(hkls[r] + '  ' + p['state'], fontsize=8)

        def click(event):
            if event.inaxes not in panels or event.xdata is None or (canvas.toolbar and canvas.toolbar.mode):
                return
            p, c0, shown, _coords = panels[event.inaxes]
            target = np.array([event.xdata, event.ydata][:len(shown)], dtype=float)
            q = np.asarray(p['q'], dtype=float)
            D = np.array(shown)
            self.moveByHand(p, q + np.linalg.solve(D @ D.T, target - D @ (q - c0)) @ D)
            for a, (other, _c, _s, coords) in panels.items():
                if other is p:
                    v = coords(p['q'])
                    marks[a].set_xdata([v[0]] * 2) if len(v) == 1 else marks[a].set_data([v[0]], [v[1]])
            axes[2 * rows.index(p), 1].set_title(hkls[rows.index(p)] + '  found', fontsize=8)
            canvas.draw()
        canvas.canvas.mpl_connect('button_press_event', click)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(dialog.accept)
        box.addWidget(close)
        self._cutRows, self._cutAxes, self._cutDialog = rows, axes, dialog
        dialog.show()

    def moveByHand(self, peak, q):
        """The row is where the user put it: found, "by hand", ticked; Check leaves it alone."""
        self._readPeakTable()
        q = [float(v) for v in q]
        peak.update(q=q, length=float(np.linalg.norm(q)), a3=self._a3Of(q), state='found', method='by hand', clicked=True,
                    status='rejected' if peak.get('satellite') else 'accepted', reason='', residual=None,
                    distance=float(np.linalg.norm(np.asarray(q) - np.asarray(peak.get('qpred', q)))))
        self._fillPeakTable()

    def openSettings(self):
        self.settingsDialog.show()
        self.settingsDialog.raise_()

    def plotReflections(self):
        """The planner's map (light, the measured region of the loaded files, the Al/Cu rings if ticked) with the rows the filter lets through on it."""
        rows = [self.peaks[self.peakTable.item(r, 0).data(QtCore.Qt.UserRole)] for r in range(self.peakTable.rowCount())
                if not self.peakTable.isRowHidden(r)]
        rows = [p for p in rows if p.get('state')]
        if self.main.ds is None or not rows:
            errorBox(self, APP_NAME, 'Predict the reflections first (and apply a UB); there is nothing to check.')
            return None
        df = self.main.ds[0]
        qMin, qMax = dmccore.qRange(df.twoTheta, df.Ki)
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Reflections in the scattering plane')
        dialog.resize(900, 720)
        box = QtWidgets.QVBoxLayout(dialog)
        canvas = Canvas(dialog, 8.5, 7.0)
        box.addWidget(canvas, 1)
        ax = canvas.figure.subplots()
        first = True
        for lo, hi in dmccore.mergeSegments(self.main.plannerTab.measuredSegments()):
            sx, sy = dmccore.sweptRegion(qMin, qMax, df.Ki, lo, hi)
            if sx.size:
                ax.fill(sx, sy, color='tab:blue', alpha=0.16, lw=0, zorder=0, label='measured (loaded files)' if first else '_nolegend_')
                first = False
        theta = np.linspace(0, 2 * np.pi, 361)
        for radius, style in ((qMin, ':'), (qMax, '-')):
            ax.plot(radius * np.cos(theta), radius * np.sin(theta), style, color='0.6', lw=0.8, zorder=0)
        for box_, metal, short, colour in ((self.maskAl, 'aluminium', 'Al', 'tab:purple'), (self.maskCu, 'copper', 'Cu', 'tab:brown')):
            if box_.isChecked():
                for _n, hkl, q in UB.powderRings([metal], maxQ=qMax):
                    if q >= qMin:
                        ax.plot(q * np.cos(theta), q * np.sin(theta), '--', color=colour, lw=0.6, zorder=1)
                        ax.annotate(self.main.plannerTab.ringName((short, hkl, q, colour)), (q * 0.7071, q * 0.7071), fontsize=6, color=colour)
        plane = self.main.sampleTab.projectionInUse()
        if plane is None:
            ax.set_title('no projection vectors on the Sample tab: no lattice drawn', fontsize=8)
        else:   # the lattice in the plane of P1 and P2, dashed and light under the marks, inside the map
            axes = [(np.asarray(df.sample.UB, dtype=float) @ np.asarray(v, dtype=float))[:2] for v in plane]
            spacing = abs(axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0]) / max(np.linalg.norm(axes[0]), np.linalg.norm(axes[1]), 1e-9)
            n = min(int(np.ceil(qMax / max(spacing, 1e-3))) + 1, 40)
            for fixed in range(-n, n + 1):
                for axis in (0, 1):     # the line fixed*axes[axis] + t*axes[1-axis], cut where it leaves the map (|Q| = qMax)
                    c, d = fixed * axes[axis], axes[1 - axis]
                    disc = (c @ d) ** 2 - (d @ d) * (c @ c - qMax ** 2)
                    if disc > 0:
                        xy = c[:, None] + np.outer(d, (-(c @ d) + np.array([-1.0, 1.0]) * np.sqrt(disc)) / (d @ d))
                        ax.plot(xy[0], xy[1], '--', color='0.72', lw=0.5, zorder=1)
            ax.plot([], [], '--', color='0.72', lw=0.5, label='lattice')
        for p in rows:
            colour = 'tab:orange' if p.get('satellite') else 'tab:green'
            predicted = p.get('qpred', p['q'])
            if p['state'] == 'found':
                found = p['q']
                ax.plot([found[0], predicted[0]], [found[1], predicted[1]], '-', color='0.4', lw=0.6, zorder=2)
                ax.plot(found[0], found[1], 'o', color=colour, ms=5, zorder=3)
                if len(rows) <= 40 and p.get('hkl') is not None:
                    ax.annotate(' '.join('%.3g' % v for v in p['hkl']), found[:2], color='0.25', fontsize=6, xytext=(4, 3),
                                textcoords='offset points')
            else:
                ax.plot(predicted[0], predicted[1], 's' if p['state'] == 'not found' else 'o', mfc='none',
                        mec='tab:red' if p['state'] == 'not found' else '0.45', ms=5, zorder=3)
        for text, marker, face, colour in (('found', 'o', 'tab:green', 'tab:green'), ('found satellite', 'o', 'tab:orange', 'tab:orange'),
                                           ('not found', 's', 'none', 'tab:red'), ('not checked', 'o', 'none', '0.45')):
            ax.plot([], [], marker, mfc=face, mec=colour, color=colour, label=text)
        ax.set_xlabel(r'$Q_x$ (1/$\mathrm{\AA}$)')
        ax.set_ylabel(r'$Q_y$ (1/$\mathrm{\AA}$)')
        ax.set_aspect('equal')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor='white', edgecolor='0.7')
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(dialog.accept)
        row.addWidget(close)
        box.addLayout(row)
        self._plotAxes = ax
        self._plotDialog = dialog
        dialog.show()
        return ax

    def ticked(self):
        """How many reflections (one per hkl) the Integrate tab takes from this table."""
        once = set()
        for row in range(self.peakTable.rowCount()):
            item = self.peakTable.item(row, 0)
            hkl = self.peaks[item.data(QtCore.Qt.UserRole)].get('hkl')
            if hkl is not None and item.checkState() == QtCore.Qt.Checked:
                once.add(tuple(round(float(v), 4) for v in hkl))
        return len(once)

    def predictSettings(self):
        return {'radius': self.radius.value(), 'sn': self.minSN.value(), 'limits': [w.value() for w in self.limits]}

    def searchSettings(self):
        """The settings of the peak search and of indexing, for the settings file."""
        return {'sigmas': self.searchSigmas.value(), 'tolerance': self.indexTolerance.value(),
                'maskAluminium': self.maskAl.isChecked(), 'maskCopper': self.maskCu.isChecked()}

    def setSearchSettings(self, saved):
        """The settings of the peak search from the settings file; a key that is missing keeps its value."""
        saved = saved if isinstance(saved, dict) else {}
        for key, box in (('sigmas', self.searchSigmas), ('tolerance', self.indexTolerance)):
            if key in saved:
                box.setValue(float(saved[key]))
        for key, box in (('maskAluminium', self.maskAl), ('maskCopper', self.maskCu)):
            if isinstance(saved.get(key), bool):
                box.setChecked(saved[key])

    def setPredictSettings(self, d):
        self.radius.setValue(float(d.get('radius', 0.12)))
        self.minSN.setValue(float(d.get('sn', 6.0)))
        for w, v in zip(self.limits, list(d.get('limits', [])) + [0, 0, 0]):
            w.setValue(int(v))

    def _a3Of(self, q):
        df = self.main.ds[0]
        a3 = UB.braggA3(q, float(df.Ki), side=UB.detectorSide(df))
        if a3 is not None:
            middle = 0.5 * (min(float(np.min(d.A3)) for d in self.main.ds) + max(float(np.max(d.A3)) for d in self.main.ds))
            a3 += 360.0 * float(np.round((middle - a3) / 360.0))
        return a3

    def _ubInUse(self):
        """The UB of the data, or None after saying what to do."""
        sample = self.main.sampleTab
        if self.main.ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
        elif not sample.ubApplied:
            errorBox(self, APP_NAME, 'There is no UB to predict from: apply one from two reflections on the '
                     'Sample tab, or press "Index without a seed" after collecting peaks.')
        elif sample.cellOnData():
            errorBox(self, APP_NAME, sample.cellOnData())
        else:
            return np.asarray(self.main.ds[0].sample.UB, dtype=float)
        return None

    def _kindOf(self, hkl, vectors, allowed):
        """('main', 0, 0), or ('+k of (h k l)', +1 or -1, number of the vector) for a satellite."""
        if all(abs(v - round(v)) < 1e-6 for v in hkl):
            return 'main', 0, 0
        for number, vector in enumerate(vectors, start=1):
            for sign in (1, -1):
                parent = [int(round(v - sign * c)) for v, c in zip(hkl, vector)]
                if np.allclose(np.add(parent, sign * np.asarray(vector, dtype=float)), hkl, atol=1e-6) \
                        and allowed(*parent):
                    return ('%sk%s of (%d %d %d)' % ('+' if sign > 0 else '-', number if len(vectors) > 1 else '',
                                                    parent[0], parent[1], parent[2]), sign, number)
        return 'satellite', 1, 1

    def _ubSig(self):
        sample = self.main.ds[0].sample
        return np.r_[np.ravel(np.asarray(sample.UB, dtype=float)), np.ravel(np.asarray(sample.unitCell, dtype=float))]

    def _sameUB(self, sig):
        now = self._ubSig()
        return sig is not None and sig.shape == now.shape and bool(np.allclose(sig, now, rtol=1e-9, atol=1e-12))

    def _tickChanged(self, item):
        """A tick or untick the user makes on a predicted/measured row is kept, by (hkl, kind)."""
        if self._filling or item.column() != 0 or item.data(QtCore.Qt.UserRole) is None:
            return
        if hasattr(self.main, 'integrateTab'):
            self.main.integrateTab.showCount()
        peak = self.peaks[item.data(QtCore.Qt.UserRole)]
        if peak.get('state') and peak.get('hkl') is not None:
            if not self._ticks:
                self._ticksSig = self._ubSig()
            self._ticks[(tuple(peak['hkl']), peak['kind'])] = item.checkState() == QtCore.Qt.Checked

    def predictReflections(self):
        ub = self._ubInUse()
        if ub is None:
            return False
        if self._ticks and not self._sameUB(self._ticksSig):
            self._ticks = {}                     # the UB or the cell changed other than by Apply refined
        self._readPeakTable()
        allRings = UB.powderRings(maxQ=2.0 * float(self.main.ds[0].Ki))
        vectors = self.propagationVector() or []
        centring = self.centring.currentText()
        limits = [w.value() for w in self.limits]
        try:
            with Busy(self.main, 'predicting the reflections'):
                hkls = Integration.visibleReflections(self.main.ds, ub, centring, vectors or None)
        except Exception:
            reportException(self, 'Prediction')
            return False
        rows = []
        have = {tuple(round(float(v), 4) for v in p['hkl']) for p in self.peaks
                if p.get('clicked') and p.get('hkl') is not None}
        for hkl in hkls:
            if any(lim and abs(v) > lim + 1e-9 for v, lim in zip(hkl, limits)):
                continue
            if tuple(round(float(v), 4) for v in hkl) in have:
                continue                          # a clicked row has this reflection already
            kind, sign, number = self._kindOf(hkl, vectors, UB.CENTRING[centring])
            q = ub @ np.asarray(hkl, dtype=float)
            rows.append({'q': [float(v) for v in q], 'qpred': [float(v) for v in q],
                         'hkl': [float(v) for v in hkl] if sign else [int(v) for v in hkl],
                         'intensity': None, 'voxels': None, 'length': float(np.linalg.norm(q)),
                         'a3': self._a3Of(q), 'status': 'rejected', 'method': 'predicted',
                         'ring': UB.ringAt(float(np.linalg.norm(q)), allRings, 0.05),
                         'residual': None, 'satellite': sign, 'vector': number, 'state': 'predicted',
                         'kind': kind, 'reason': '', 'snr': None, 'distance': None})
        for r in rows:
            if self._ticks.get((tuple(r['hkl']), r['kind'])):
                r['status'] = 'accepted'
        self.peaks = [p for p in self.peaks if not p.get('state') or p.get('clicked')] + rows
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText('%d reflections predicted (%d satellites) within the reach of the loaded files.\n'
                                 'Press "Check reflections" to look for them.'
                                 % (len(rows), sum(1 for r in rows if r['satellite'])))
        self.statusMessage.emit('%d reflections predicted' % len(rows))
        self._rowsSig = self._ubSig()
        return True

    def volume(self):
        """The binned volume, kept while the files, the sample height, the 2theta zero, the panel and the voxel stay the
        same."""
        ds, vectors = self.main.ds, self.propagationVector()
        key = (tuple(d.fileName for d in ds), tuple(float(d.sampleOffsetZ) for d in ds),
               tuple(float(d.twoThetaOffset) for d in ds), repr(vectors),
               repr([[getattr(d, name, None) for name in ('radius', 'nu', 'twoThetaPosition', 'pixelOffset')] for d in ds]),
               tuple(float(c) for c in np.ravel(ds[0].sample.unitCell)))
        if self._volume is None or self._volume[0] != key:
            self._volume = (key,) + tuple(UB.binVolume(ds, vectors))
        return self._volume[1:]

    def measurePositions(self):
        rows = [p for p in self.peaks if p.get('state') and not p.get('clicked')]
        if not rows or self.main.ds is None:
            errorBox(self, APP_NAME, 'Predict the reflections first.')
            return
        self._readPeakTable()
        note = ''
        if not self._sameUB(self._rowsSig):
            if not self.predictReflections():
                return
            rows = [p for p in self.peaks if p.get('state') and not p.get('clicked')]
            note = 'The UB or the cell changed since the rows were predicted: predicted again first.' + chr(10)
        df = self.main.ds[0]
        allRings = UB.powderRings(maxQ=2.0 * float(df.Ki))
        materials = [name for box, name in ((self.maskAl, 'aluminium'), (self.maskCu, 'copper')) if box.isChecked()]
        try:
            with Busy(self.main, 'measuring the positions'):
                intensity, centres, _voxel = self.volume()
                rings = UB.powderRings(materials, maxQ=2.0 * float(df.Ki)) if materials else None
                answers = UB.measurePositions(intensity, centres, [p['qpred'] for p in rows], self.radius.value(),
                                              self.minSN.value(), rings=rings)
        except Exception:
            reportException(self, 'Measuring the positions')
            return
        lost = []
        for p, a in zip(rows, answers):
            p.update(state='found' if a['found'] else 'not found', reason=a['reason'], snr=a['snr'],
                     distance=a['distance'], q=a['q'], length=float(np.linalg.norm(a['q'])),
                     intensity=a['intensity'], voxels=a['voxels'], a3=self._a3Of(a['q']), residual=None,
                     ring=UB.ringAt(float(np.linalg.norm(a['q'])), allRings, 0.05),
                     status='accepted' if a['found'] and not p['satellite'] else 'rejected')
            wish = self._ticks.get((tuple(p['hkl']), p['kind']))
            if wish is not None:
                p['status'] = 'accepted' if wish and a['found'] else 'rejected'
                if wish and not a['found']:
                    lost.append('(%s) %s' % (' '.join('%.3g' % v for v in p['hkl']), p['kind']))
            if p['ring']:
                p['status'] = 'rejected'          # on a powder line: never ticked by Check
        taken = {tuple(p['hkl']) for p in rows if p['status'] == 'accepted'}
        for p in self.peaks:
            if not p.get('state') and p.get('hkl') is not None and tuple(p['hkl']) in taken:
                p['status'] = 'rejected'          # a reflection goes into the refinement once
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText(note + self.measureReport(rows) + (chr(10) + 'Ticked by you, not found now, so unticked: ' + ', '.join(lost) if lost else ''))
        self.statusMessage.emit('%d of %d predicted peaks found' % (sum(p['state'] == 'found' for p in rows), len(rows)))

    def measureReport(self, rows):
        found = [p for p in rows if p['state'] == 'found']
        lines = ['predicted %d, found %d, not found %d' % (len(rows), len(found), len(rows) - len(found))]
        for reason in ('no data here', 'too weak', 'at the edge', 'on a powder line'):
            count = sum(1 for p in rows if p['state'] == 'not found' and p['reason'] == reason)
            if count:
                lines.append('   not found, %s: %d' % (reason, count))
        radius = self.radius.value()
        median = float(np.median([p['distance'] for p in found])) if found else None
        if median is not None:
            lines.append('median distance measured - predicted: %.4f 1/AA (radius %.3f)' % (median, radius))
        # the strong ones: the lattice reflections with data, the lower-|Q| half (form factor)
        mains = sorted((p for p in rows if not p['satellite'] and p['reason'] != 'no data here'),
                       key=lambda p: p['length'])
        strong = mains[:max(1, len(mains) // 2)]
        if (strong and sum(p['state'] == 'found' for p in strong) < 0.5 * len(strong)) or \
                (median is not None and median > 0.5 * radius):
            lines.append('WARNING: the UB or the radius is off (fewer than half of the %d strong lattice '
                         'reflections found, or the median distance is above half the radius).' % len(strong))
        return '\n'.join(lines)

    def applyFilter(self, *_):
        mode = next(name for name, button in self.filterButtons.items() if button.isChecked())
        for row in range(self.peakTable.rowCount()):
            item = self.peakTable.item(row, 0)
            state = self.peaks[item.data(QtCore.Qt.UserRole)].get('state')
            show = {'all': True, 'found': state == 'found', 'not found': state == 'not found',
                    'in use': item.checkState() == QtCore.Qt.Checked}[mode]
            self.peakTable.setRowHidden(row, not show)

    def dataReplaced(self):
        """New files: the peaks and any refined UB belonged to the old ones."""
        self._volume = None
        self._ticks = {}
        self._undo = []
        self.peaks = []
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()

    def geometryChanged(self):
        """The height or the zero moved: every position found before is stale."""
        self._volume = None
        self._undo = []
        self.peaks = []
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText('The geometry changed: find the peaks again.')

    def indexedText(self, _count=None):
        count = sum(1 for p in self.peaks if p.get('hkl') is not None)
        text = 'indexed %d of %d with the current UB' % (count, len(self.peaks))
        if self.peaks and count < 0.5 * len(self.peaks):
            text += ('\nLess than half: either most of what was found is not this lattice (satellites,\n'
                     'a second grain, rings) or the UB is too far off for the tolerance.')
        return text

    def addClicked(self, q):
        """A peak clicked in the 3D viewer: measured round q with the radius and S/N above, indexed, and
        added -- or, within the radius of a row already there, that row measured again.
        Returns (found, text)."""
        ds = self.main.ds
        if ds is None:
            return False, 'load files first'
        q = np.asarray(q, dtype=float)
        self._readPeakTable()
        try:
            with Busy(self.main, 'measuring the clicked peak'):
                intensity, centres, _voxel = self.volume()
                gaps = [(np.linalg.norm(np.asarray(p['q']) - q), p['q']) for p in self.peaks if p.get('state') == 'found']
                others = [g[1] for g in gaps if 0.03 < g[0] < 2.5 * self.radius.value()]    # rows near it share the voxels
                a = UB.measurePositions(intensity, centres, [q] + others, self.radius.value(), self.minSN.value())[0]
        except Exception:
            reportException(self, 'Measuring the clicked peak')
            return False, 'measuring failed'
        if not a['found']:
            return False, 'not found: ' + a['reason']
        vectors = self.propagationVector() or []
        allowed = UB.CENTRING[self.centring.currentText()]
        tmp = {'q': a['q'], 'status': 'accepted'}
        if self.main.sampleTab.ubApplied and not self.main.sampleTab.cellOnData():
            UB.indexPeaks(ds[0].sample.UB, [tmp], self.indexTolerance.value(), self.centring.currentText(),
                          self.propagationVector())
        hkl = tmp.get('hkl')
        kind = '' if hkl is None else self._kindOf(hkl, vectors, allowed)[0]
        near = next((p for p in self.peaks if hkl is not None and p.get('hkl') is not None
                     and np.allclose(p['hkl'], hkl, atol=1e-4) and (p.get('kind') or kind) == kind), None)
        allRings = UB.powderRings(maxQ=2.0 * float(ds[0].Ki))
        length = float(np.linalg.norm(a['q']))
        row = {'q': a['q'], 'qpred': a['q'], 'hkl': hkl, 'intensity': a['intensity'], 'voxels': a['voxels'],
               'length': length, 'a3': self._a3Of(a['q']), 'status': 'new' if hkl is None else 'rejected' if tmp.get('satellite') else 'accepted',
               'method': 'clicked', 'ring': UB.ringAt(length, allRings, 0.05), 'residual': tmp.get('residual'),
               'satellite': tmp.get('satellite') or 0, 'vector': tmp.get('vector') or 0, 'state': 'found',
               'clicked': True, 'kind': kind,
               'reason': '', 'snr': a['snr'], 'distance': a['distance']}
        if near is None:
            self._undo.append((row, None))
            self.peaks.append(row)
        else:
            self._undo.append((near, dict(near)))
            row['status'] = near['status'] if tmp.get('satellite') else row['status']
            near.update(row)
            row = near
        if hkl is not None:
            for p in self.peaks:       # one reflection once: the other rows with this index stay out of Refine
                if p is not row and p.get('hkl') is not None and np.allclose(p['hkl'], hkl, atol=1e-4) \
                        and p.get('state') in (None, 'predicted', 'not found'):
                    p['status'] = 'rejected'
        self._fillPeakTable()
        return True, 'clicked peak %s, S/N %.0f' % (
            'not indexed' if hkl is None else '(%s)' % ' '.join('%.3g' % v for v in hkl), a['snr'])

    def undoClicked(self):
        """Take back the last click: its row, or the row as it was before."""
        if not self._undo:
            return False
        row, old = self._undo.pop()
        if old is None:
            self.peaks = [p for p in self.peaks if p is not row]
        else:
            row.clear()
            row.update(old)
        self._fillPeakTable()
        return True

    def addPeak(self, q, hkl=None):
        """A peak picked by hand, from the 3D viewer."""
        ds = self.main.ds
        if ds is None:
            return
        df = ds[0]
        a3 = None if any(d.instrGeometry == 'bi' for d in ds) else UB.braggA3(q, float(df.Ki), side=UB.detectorSide(df))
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
        self._filling = True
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
            status = QtWidgets.QTableWidgetItem('by hand' if peak.get('method') == 'by hand' else peak.get('state') or '')
            status.setToolTip(peak.get('reason') or '')
            table.setItem(row, len(values) + 2, status)
            table.setItem(row, len(values) + 3, QtWidgets.QTableWidgetItem(peak.get('kind') or ''))
            for column, (key, fmt) in enumerate((('snr', '%.1f'), ('distance', '%.4f')), start=len(values) + 4):
                value = peak.get(key)
                table.setItem(row, column, NumericItem('' if value is None else fmt % value,
                                                       -1e30 if value is None else value))
        table.resizeColumnsToContents()
        table.setSortingEnabled(True)
        self._filling = False
        self.applyFilter()
        self.main.viewerTab.peaksChanged()
        if hasattr(self.main, 'integrateTab'):
            self.main.integrateTab.showCount()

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
        self.main.showTab(viewerTab)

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
            errorBox(self, APP_NAME, 'Collect some peaks first.')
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
        for p in self.peaks:
            if p.get('clicked'):
                p['kind'] = '' if p['hkl'] is None else self._kindOf(
                    p['hkl'], self.propagationVector() or [], UB.CENTRING[self.centring.currentText()])[0]
        self._fillPeakTable()
        self.report.setPlainText(self.indexedText(count))
        self.statusMessage.emit('%d peaks indexed' % count)

    def checkFriedel(self):
        """The Friedel pairs among the indexed peaks, one by one, and the sample
        height they give."""
        ds = self.main.ds
        if ds is None or not self.peaks:
            errorBox(self, APP_NAME, 'Collect and index peaks first.')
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
                      'mean shift      : %+.4f 1/AA, %s' % (found['offset'], 'one pair' if found['spread'] is None else
                                                            'standard deviation %.4f over the pairs' % found['spread'])]
            if found['height'] is not None:
                error = 'no error from one pair' if found['heightSigma'] is None else '+- %.2f' % (1e3 * found['heightSigma'])
                lines += ['sample height   : %+.2f %s mm on top of the %+.2f mm that is set  (%s)'
                          % (1e3 * found['height'], error, 1e3 * float(df.sampleOffsetZ),
                             'beam follows the sample' if self.beamFollows.isChecked() else 'beam on the centre'),
                          '',
                          'No orientation and no cell enter this. To apply it: tick "sample height" and Refine UB,',
                          'which should give the same within its error, or add it to the height on the Sample tab.']
        self.report.setPlainText('\n'.join(lines))
        self.statusMessage.emit('%d Friedel pairs' % len(pairs))

    def _refineK(self, ub, fit=None, panels=None):
        """Refine the propagation vectors on their satellites for a given UB.
        Returns (text for the field or None, lines for the report). The peaks
        are left indexed with the UB and the vectors as they were. With `fit`,
        the result of UB.refine that gave the UB, the positions are first moved
        by its height and zero (ZEBRA: by its panel, on `panels`), as the UB was
        fitted to them."""
        sample = self.main.sampleTab
        typed = sample.typedVectors()
        if not typed:
            return None, ['propagation vector  : none is set on the Sample tab, so there is nothing to refine']
        arms = sample.armsOf(typed)
        vectors = [arm for arm, _number, _sign in arms]
        free = [[UB.simpleFraction(float(c)) is None for c in typed[number]] for _arm, number, _sign in arms]
        tolerance, centring = self.indexTolerance.value(), self.centring.currentText()
        peaks = UB.correctedPeaks(self.peaks, fit, panels) if fit is not None else [dict(p) for p in self.peaks]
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
            errorBox(self, APP_NAME, 'Refining a propagation vector needs peaks that are indexed: collect peaks, '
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

    def _chooseUB(self, old, new):
        """The fit values of the UB in use and of the new one side by side; True when the new one is chosen."""
        rows = [p for p in self.peaks if p.get('status') != 'rejected' and p.get('state') not in ('predicted', 'not found')]
        columns = []
        for ub in (old, np.asarray(new, dtype=float)):
            trial = [{'q': p['q']} for p in rows]
            count = UB.indexPeaks(ub, trial, self.indexTolerance.value(), self.centring.currentText(), self.propagationVector())
            residual = [t['residual'] for t in trial if t['hkl'] is not None]
            cell = 2 * np.pi * np.sqrt(np.diag(np.linalg.inv(ub.T @ ub)))
            columns.append(('%d of %d' % (count, len(rows)), '%.4f' % float(np.sqrt(np.mean(np.square(residual)))) if residual else '-',
                            ' '.join('%.3f' % c for c in cell)))
        turn = np.linalg.svd(np.asarray(new, dtype=float) @ np.linalg.inv(old))
        angle = float(np.degrees(np.arccos(np.clip((np.trace(turn[0] @ turn[2]) - 1) / 2, -1, 1))))
        text = '\n'.join(['%-22s%-24s%s' % ('', 'current UB', 'new UB')] + [
            '%-22s%-24s%s' % (name, columns[0][i], columns[1][i])
            for i, name in enumerate(('reflections indexed', 'rms residual (1/AA)', 'cell a b c (AA)'))] +
            ['', 'angle between the two orientations: %.2f deg' % angle])
        return choiceBox(self, APP_NAME, text, 'Use the new UB', 'Keep the current UB')

    def autoIndex(self):
        """The orientation from the cell and the peaks, with no reflection named."""
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        sample = self.main.sampleTab
        if not self.peaks:
            # nothing collected: the automatic search on the loaded scans, as Find peaks did; the table shows what it found
            materials = [name for box, name in ((self.maskAl, 'aluminium'), (self.maskCu, 'copper')) if box.isChecked()]
            try:
                with Busy(self.main, 'looking for peaks'):
                    self.peaks, search = UB.findPeaks(ds, materials=materials, sigmas=self.searchSigmas.value(),
                                                      propagation=self.propagationVector())
            except Exception:
                reportException(self, 'Peak search')
                return
            self.refined = None
            self.applyRefinedButton.setEnabled(False)
            self._fillPeakTable()
            if not self.peaks:
                errorBox(self, APP_NAME, 'The automatic peak search found no peaks: %s' % search['message'])
                self.report.setPlainText('peak search: ' + search['message'])
                return
        self._readPeakTable()
        usable = [p for p in self.peaks if p.get('status') != 'rejected']
        searched = [p for p in usable if p.get('method') == 'search']
        if len(searched) == len(usable):
            source = '%d peaks found automatically, %d flagged (edge of the data or powder ring)' % (
                len(usable), sum(1 for p in usable if p.get('edge') or p.get('ring')))
        else:
            source = 'the %s you collected%s' % ('peak' if len(usable) == 1 else '%d peaks' % len(usable),
                                                 ' (%d of them found automatically)' % len(searched) if searched else '')
        cell = sample.unitCell()
        plane = None
        if self.alignedBox.isChecked():
            try:
                plane = (parseVector(sample.p1Edit.text()), parseVector(sample.p2Edit.text()))
            except ValueError:
                errorBox(self, APP_NAME, 'Type p1 and p2, the plane the crystal is aligned in, on the Sample tab first.')
                return
        # typed p1 and p2 choose which of the equivalent settings comes out (the one with them horizontal, if any);
        # both empty: they are filled with the scattering plane found
        typed = [sample.p1Edit.text().strip(), sample.p2Edit.text().strip()]
        projection = plane
        if projection is None and all(typed):
            try:
                projection = (parseVector(typed[0]), parseVector(typed[1]))
            except ValueError as exc:
                errorBox(self, APP_NAME, 'p1 and p2 on the Sample tab: %s' % exc)
                return
        # the UB the files carry only chooses which of the equivalent settings comes out
        reference = ds[0].fileUB if all(getattr(df, 'fileUB', None) is not None and not zebraUB.problem(
            df.fileUB / (2.0 * np.pi), df.fileCell) and zebraUB.same(ds[0].fileUB, df.fileUB) for df in ds) else None
        try:
            with Busy(self.main, 'indexing without a seed'):
                found = autoUB.findUB(cell, self.peaks, self.centring.currentText(), self.propagationVector(),
                                      plane=plane, reference=reference, projection=projection,
                                      tolerance=min(self.indexTolerance.value(), 0.05))
        except Exception:
            reportException(self, 'Indexing')
            return
        if not found['ok']:
            errorBox(self, APP_NAME, 'No orientation found for the cell %s (centring %s).\n\n%s'
                     % (' '.join('%g' % c for c in cell), self.centring.currentText(), found['message']))
            self.report.setPlainText('\n'.join(['index without a seed, from ' + source + ':'] + found['lines']))
            return
        if sample.ubApplied and not self._chooseUB(np.asarray(ds[0].sample.UB, dtype=float), found['ub']):
            self.report.setPlainText('index without a seed, from %s: %s\nThe current UB was kept.' % (source, found['message']))
            return
        scattering = found['scatteringPlane']
        if projection is not None:
            p1, p2 = projection
            said = 'Projection vectors (%s) and (%s), as typed on the Sample tab' % (autoUB.hklText(p1), autoUB.hklText(p2))
            if found['projectionTilt'] > autoUB.TILT:
                said += (', kept; they are not the scattering plane (%.1f deg from the horizontal), which is %s'
                         % (found['projectionTilt'], '(%s) and (%s)' % (autoUB.hklText(scattering[0]), autoUB.hklText(
                             scattering[1])) if scattering else 'not one of low indices'))
        elif scattering is not None:
            p1, p2 = scattering[:2]
            said = 'Projection vectors (%s) and (%s): the scattering plane' % (autoUB.hklText(p1), autoUB.hklText(p2))
            if not any(typed):
                said += ', put into the empty boxes p1 and p2 of the Sample tab'
        else:
            p1, p2 = UB.planeVectors(found['ub'])
            said = ('Projection vectors (%s) and (%s): the horizontal plane is not one of low indices'
                    % (autoUB.hklText(p1), autoUB.hklText(p2)))
        try:
            UB.applyToDataSet(ds, {'ub': found['ub'], 'cell': cell}, p1, p2)
        except Exception:
            reportException(self, 'Applying the UB')
            return
        if projection is None and scattering is not None and not any(typed):
            sample.fillProjection(autoUB.hklText(p1), autoUB.hklText(p2))
        sample.projection = ([float(v) for v in p1], [float(v) for v in p2])
        sample.ubApplied = True
        sample.ubSource = 'indexed without a seed: ' + found['message']
        sample.checkLines = []
        self.peaks = [p for p in self.peaks if not p.get('state') or p.get('clicked')]
        count = UB.indexPeaks(found['ub'], self.peaks, self.indexTolerance.value(),
                              self.centring.currentText(), self.propagationVector())
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        self._fillPeakTable()
        self.report.setPlainText('\n'.join(['index without a seed, from ' + source + ':'] + found['lines'] + [
            'Predict again with the new UB.',
            said + '.',
            self.indexedText(count),
            '', 'Next: Refine UB, then look at the predicted peaks in the 3D viewer.']))
        sample.describe()
        self.statusMessage.emit('UB found without a seed: ' + found['message'])
        sample.ubChanged.emit()

    def _usedForRefine(self):
        """The peaks Refine UB uses: indexed and ticked "use", satellites only when asked for, and of a reflection both
        predicted (measured) and found the measured one, each hkl once."""
        satellites = self.useSatellites.isChecked()
        used = [p for p in self.peaks if p.get('hkl') is not None and p.get('status') != 'rejected'
                and p.get('state') not in ('predicted', 'not found')
                and (satellites or not p.get('satellite'))]
        measured = {tuple(p['hkl']) for p in used if p.get('state')}
        used = [p for p in used if p.get('state') or tuple(p['hkl']) not in measured]   # one hkl once
        seen = set()
        return [p for p in used if not p.get('state') or not (tuple(p['hkl']) in seen or seen.add(tuple(p['hkl'])))]

    def refineChoices(self):
        """What to refine, for the settings: one bool per key."""
        choices = {'cell': self.fitCell.isChecked()}
        choices.update((name, bool(self.refineCell.get(name, True))) for name in UB.CELL_PARAMETERS['triclinic'])
        choices.update({'height': self.fitHeight.isChecked(), 'zero': self.fitZero.isChecked(),
                        'propagation': self.fitK.isChecked()})
        choices.update((name, bool(self.refineExtra[name])) for name in ('nuZero', 'distance'))
        return choices

    def setRefineChoices(self, saved):
        """What to refine from the settings; a key that is missing keeps its default."""
        saved = saved if isinstance(saved, dict) else {}
        for key, box in (('cell', self.fitCell), ('height', self.fitHeight), ('zero', self.fitZero),
                         ('propagation', self.fitK)):
            if isinstance(saved.get(key), bool):
                box.setChecked(saved[key])
        for name in UB.CELL_PARAMETERS['triclinic']:
            if isinstance(saved.get(name), bool):
                self.refineCell[name] = saved[name]
        for name in ('nuZero', 'distance'):
            if isinstance(saved.get(name), bool):
                self.refineExtra[name] = saved[name]

    def _kProblem(self):
        """Why the propagation vector cannot be refined with these peaks, or ''."""
        typed = self.main.sampleTab.typedVectors(quiet=True)
        if not typed:
            return 'none is set on the Sample tab'
        if all(UB.simpleFraction(float(c)) is not None for vector in typed for c in vector):
            return 'all its components are simple fractions'
        if not any(p.get('satellite') and p.get('hkl') is not None and p.get('status') != 'rejected' for p in self.peaks):
            return 'no satellite is indexed'
        return ''

    def whatToRefine(self):
        """The pop-up "What to refine": a tick per free parameter of the cell (in a box that is the "cell" tick), the
        sample height, the 2theta zero and the propagation vector. What the reflections ticked "use" do not determine is
        greyed, the reason in its tooltip, judged again at every tick; a greyed tick keeps the choice. OK sets it."""
        if self.peaks:
            self._readPeakTable()
        cell = self.main.sampleTab.unitCell()
        system, names = UB.cellParameters(cell)
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('What to refine')
        layout = QtWidgets.QVBoxLayout(dialog)
        dialog.judged = label('')
        layout.addWidget(dialog.judged)
        dialog.cellBox = QtWidgets.QGroupBox('cell, %s lattice (%s)' % (system, UB.CELL_KEPT[system]))
        dialog.cellBox.setCheckable(True)
        dialog.cellBox.setChecked(self.fitCell.isChecked())
        cellLayout = QtWidgets.QVBoxLayout(dialog.cellBox)
        dialog.ticks = {}
        for name in names:
            dialog.ticks[name] = QtWidgets.QCheckBox(UB.CELL_LABELS.get((system, name), name))
            dialog.ticks[name].setChecked(bool(self.refineCell.get(name, True)))
            cellLayout.addWidget(dialog.ticks[name])
        layout.addWidget(dialog.cellBox)
        instrument = QtWidgets.QGroupBox('instrument and sample')
        instrumentLayout = QtWidgets.QVBoxLayout(instrument)
        # DMC: a sample height and a 2theta zero; ZEBRA's flat panel: its gamma and nu zeros and distance (a height
        # there moves the reflections as the nu zero does, and is greyed)
        extras = ((('height', 'sample height'), ('zero', '2theta zero')) if flatPanel.CYLINDER else
                  (('zero', '2theta zero (gamma)'), ('nuZero', 'nu zero'), ('distance', 'panel distance'),
                   ('height', 'sample height')))
        state = {'height': self.fitHeight.isChecked(), 'zero': self.fitZero.isChecked()}
        state.update(self.refineExtra)
        for key, words in extras:
            dialog.ticks[key] = QtWidgets.QCheckBox(words)
            dialog.ticks[key].setChecked(bool(state[key]))
            instrumentLayout.addWidget(dialog.ticks[key])
        layout.addWidget(instrument)
        magnetic = QtWidgets.QGroupBox('magnetic')
        magneticLayout = QtWidgets.QVBoxLayout(magnetic)
        dialog.ticks['propagation'] = QtWidgets.QCheckBox('propagation vector')
        dialog.ticks['propagation'].setChecked(self.fitK.isChecked())
        magneticLayout.addWidget(dialog.ticks['propagation'])
        layout.addWidget(magnetic)
        dialog.tips = {'height': self.fitHeight.toolTip(), 'zero': self.fitZero.toolTip(), 'propagation': self.fitK.toolTip(),
                       'nuZero': 'A tilt of the panel off the arm\'s nu.  It lifts every reflection alike, as a sample\n'
                                 'height does on DMC, and is refused the same way.',
                       'distance': 'A change of the distance from the sample to the panel, the same for every file (the\n'
                                   'angle per pixel).  Only reflections away from the middle of the panel carry it.'}
        dialog.cell = cell
        buttons = QtWidgets.QDialogButtonBox()
        dialog.okButton = buttons.addButton(QtWidgets.QDialogButtonBox.Ok)
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        buttons.rejected.connect(dialog.reject)
        dialog.okButton.clicked.connect(lambda *_args: (self._takeChoice(dialog), dialog.accept()))
        layout.addWidget(buttons)
        dialog.cellBox.toggled.connect(lambda *_args: self._judgeChoice(dialog))
        for box in dialog.ticks.values():
            box.toggled.connect(lambda *_args: self._judgeChoice(dialog))
        self._judgeChoice(dialog)
        self.choiceDialog = dialog
        dialog.setModal(True)
        dialog.show()
        return dialog

    def _judgeChoice(self, dialog):
        """Grey in the pop-up what the reflections do not determine with the ticks as they stand (UB.undetermined),
        and the height and the zero by what a refinement with each of them ticked would do."""
        ds, ticks = self.main.ds, dialog.ticks
        used = self._usedForRefine() if self.peaks else []
        names = [name for name in UB.CELL_PARAMETERS['triclinic'] if name in ticks]
        judged, error = {}, ''
        if not flatPanel.CYLINDER and 'height' in ticks:
            judged['height'] = UB.HEIGHT_ON_PANEL         # with files or without
        if ds is not None:
            df = ds[0]
            options = dict(k=float(df.Ki), useSatellites=self.useSatellites.isChecked(),
                           hold=tuple(name for name in names if not ticks[name].isChecked()),
                           beamFollowsSample=self.beamFollows.isChecked(), radius=float(df.radius),
                           monochromatorDistance=float(df.monochromatorDistance), reducedHeight=float(df.sampleOffsetZ))
            extras = [key for key in ('height', 'zero', 'nuZero', 'distance') if key in ticks]
            flags = {'fitHeight': 'height', 'fitZero': 'zero', 'fitNuZero': 'nuZero', 'fitDistance': 'distance'}
            asked = {flag: key in ticks and ticks[key].isChecked() for flag, key in flags.items()}
            try:
                if not flatPanel.CYLINDER:
                    options['panels'] = UB.panelGeometries(ds)
                judged = UB.undetermined(dialog.cell, used, fitCell=dialog.cellBox.isChecked(), **dict(options, **asked))
            except ValueError as exc:                    # not judged; Refine UB says the same
                judged, error = {}, str(exc)
            for key in extras:
                if not ticks[key].isChecked() and not error:      # what it would be ticked; each on its own
                    try:
                        trial = UB.undetermined(dialog.cell, used, fitCell=dialog.cellBox.isChecked(), **dict(
                            options, **{flag: asked[flag] or name == key for flag, name in flags.items()}))
                    except ValueError as exc:
                        trial = {key: str(exc)}
                    if key in trial:
                        judged[key] = trial[key]
        problem = self._kProblem()
        if problem:
            judged['propagation'] = problem
        for key, box in ticks.items():
            # a cell parameter only inside a ticked cell box (Qt greys them when it is unticked, before this is called)
            box.setEnabled(key not in judged and (key not in names or dialog.cellBox.isChecked()))
            box.setToolTip('held: ' + judged[key] if key in judged else dialog.tips.get(key, 'Refined when ticked and the cell box is ticked.'))
        if error:
            dialog.judged.setText('Not judged: %s.' % error)
        elif len(used) >= 2:
            dialog.judged.setText('Judged on the %d indexed reflections ticked "use": %s.'
                                  % (len(used), UB.reflectionSet([p['hkl'] for p in used])))
        else:
            dialog.judged.setText('Fewer than two indexed reflections are ticked "use": nothing is greyed for the cell; '
                                  'what they do not determine is held when you refine.')
        dialog.held = judged
        return judged

    def _takeChoice(self, dialog):
        """OK in the pop-up: the ticks as they are, greyed ones too (they are held by the reflections, not by choice)."""
        self.fitCell.setChecked(dialog.cellBox.isChecked())
        for name, box in dialog.ticks.items():
            if name in self.refineCell:
                self.refineCell[name] = box.isChecked()
        self.fitHeight.setChecked(dialog.ticks['height'].isChecked())
        self.fitZero.setChecked(dialog.ticks['zero'].isChecked())
        self.fitK.setChecked(dialog.ticks['propagation'].isChecked())
        for name in self.refineExtra:
            if name in dialog.ticks:
                self.refineExtra[name] = dialog.ticks[name].isChecked()
        self.statusMessage.emit('what to refine: ' + (', '.join(
            [name for name, box in dialog.ticks.items() if box.isChecked() and box.isEnabled() and
             (name not in self.refineCell or dialog.cellBox.isChecked())]) or 'the orientation only'))

    def _panelExtras(self):
        """(fitNuZero, fitDistance, panels) for UB.refine: the extras of ZEBRA's flat panel as chosen, and the files'
        panels when any extra of the panel is asked for; nothing on DMC."""
        if flatPanel.CYLINDER:
            return False, False, None
        nu, distance = bool(self.refineExtra['nuZero']), bool(self.refineExtra['distance'])
        wanted = nu or distance or self.fitZero.isChecked()
        return nu, distance, (UB.panelGeometries(self.main.ds) if wanted else None)

    def refineUB(self):
        ds = self.main.ds
        if ds is None or not self.peaks:
            errorBox(self, APP_NAME, 'Collect and index peaks first.')
            return
        self._readPeakTable()
        satellites = self.useSatellites.isChecked()
        used = self._usedForRefine()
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
                fitNuZero, fitDistance, panels = self._panelExtras()
                fit = UB.refine(cell, used, k, fitHeight=self.fitHeight.isChecked(),
                                fitCell=self.fitCell.isChecked(), fitZero=self.fitZero.isChecked(),
                                beamFollowsSample=self.beamFollows.isChecked(),
                                radius=float(df.radius),
                                monochromatorDistance=float(df.monochromatorDistance),
                                useSatellites=satellites, reducedHeight=float(df.sampleOffsetZ),
                                hold=tuple(name for name, on in self.refineCell.items() if not on),
                                fitNuZero=fitNuZero, fitDistance=fitDistance, panels=panels)
                try:
                    friedel = UB.friedelOffset(used, k=k, beamFollowsSample=self.beamFollows.isChecked(),
                                               radius=float(df.radius),
                                               monochromatorDistance=float(df.monochromatorDistance))
                except ValueError as refused:
                    friedel = {'pairs': [], 'offset': None, 'spread': None, 'height': None, 'heightSigma': None,
                               'refused': str(refused)}
        except ValueError as refused:       # what the refinement refuses, e.g. reflections all along one line: said plainly
            errorBox(self, APP_NAME, 'The UB is not refined: %s.' % refused)
            return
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
                self.refinedK, more = self._refineK(np.asarray(fit['ub'], dtype=float), fit, panels)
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
        signed = lambda value, sigma: ('+' if value >= 0 else '') + UB.withError(value, sigma, least=2)
        if fit['refused']:
            lines.append('sample height        : NOT FITTED -- ' + fit['refused'])
        elif fit['height'] is not None:
            set_, change, sigma = 1e3 * float(df.sampleOffsetZ), 1e3 * fit['height'], 1e3 * fit['heightSigma']
            lines.append('sample height        : %+.2f -> %s mm (a correction of %s mm; %s; height/tilt correlation %.2f)'
                         % (set_, signed(set_ + change, sigma), signed(change, sigma),
                            'seen' if fit['heightSeen'] else 'not significant', fit['correlation']))
            lines.append('                       the orientation-only fit had turned the crystal '
                         '%.3f deg to absorb it' % fit['tiltAbsorbed'])
        zeroName = '2theta zero (gamma)' if fit.get('panel') or not flatPanel.CYLINDER else '2theta zero'

        def calibrated(key):        # (ZEBRA) the zero of the calibration the panel of the file was made with
            return float(flatPanel.calibrationOf(df).get(key, 0.0)) if hasattr(df, 'panelGeometry') else 0.0
        # a zero as Apply puts it on the data: what is set -> that plus the correction
        if fit.get('zeroRefused'):
            lines.append('%-21s: NOT FITTED -- %s' % (zeroName, fit['zeroRefused']))
        elif fit['zero'] is not None:
            set_ = calibrated('gamma0') if fit.get('panel') else float(df.twoThetaOffset)
            lines.append('%-21s: %+.3f -> %s deg (a correction of %s deg)'
                         % (zeroName, set_, signed(set_ + fit['zero'], fit['zeroSigma']), signed(fit['zero'], fit['zeroSigma'])))
        if fit.get('nuZeroRefused'):
            lines.append('nu zero              : NOT FITTED -- ' + fit['nuZeroRefused'])
        elif fit.get('nuZero') is not None:
            set_ = calibrated('nu0')
            lines.append('nu zero              : %+.3f -> %s deg (a correction of %s deg)'
                         % (set_, signed(set_ + fit['nuZero'], fit['nuZeroSigma']), signed(fit['nuZero'], fit['nuZeroSigma'])))
        if fit.get('distanceRefused'):
            lines.append('panel distance       : NOT FITTED -- ' + fit['distanceRefused'])
        elif fit.get('distance') is not None:
            change, sigma = 1e3 * fit['distance'], 1e3 * fit['distanceSigma']
            pairs = sorted({(round(1e3 * float(d.radius), 1), round(float(d.panelGeometry['distance'][1]), 1))
                            for d in self.main.ds if hasattr(d, 'panelGeometry')})
            lines.append('panel distance       : %s mm (a change of %s mm; the files: %s)' % (
                '; '.join('%g -> %s' % (used_, UB.withError(used_ + change, sigma, least=1)) for used_, _file in pairs),
                signed(change, sigma), ', '.join('%g mm' % file_ for _used, file_ in pairs)))
        if fit.get('panel'):
            lines.append('panel geometry       : ' + fit['panelNote'])
        for i, line in enumerate(UB.refinedLines(fit)):
            lines.append(('%-21s: ' % ('cell (%s)' % fit['latticeSystem']) if i == 0 else ' ' * 23) + line)
        if friedel.get('refused'):
            lines.append('Friedel pairs        : ' + friedel['refused'])
        elif friedel['offset'] is None:
            lines.append('Friedel pairs        : none measured, so the height has no independent check')
        else:
            # a correction on top of the height that is set, as the button "Check Friedel pairs" says it
            error = ' (no error from one pair)' if friedel['heightSigma'] is None else ''
            lines.append('Friedel pairs        : %d, height %+.2f%s mm on top of the %+.2f mm that is set%s'
                         % (len(friedel['pairs']), 1e3 * friedel['height'],
                            '' if error else ' +- %.2f' % (1e3 * friedel['heightSigma']),
                            1e3 * float(df.sampleOffsetZ), error))
        for warning in fit['warnings']:
            lines.append('WARNING              : ' + warning)
        lines.append('')
        lines.append('Not applied yet.  "Apply refined UB" puts it on the loaded data.')
        return lines

    def applyRefined(self):
        ds, refined = self.main.ds, self.refined
        if ds is None or refined is None:
            return
        self._readPeakTable()
        try:
            h1 = parseVector(self.main.sampleTab.hkl1Edit.text())
            h2 = parseVector(self.main.sampleTab.hkl2Edit.text())
            use = self.main.sampleTab.projectionInUse()
            p1 = parseVector(self.main.sampleTab.p1Edit.text()) if self.main.sampleTab.p1Edit.text().strip() \
                else (list(use[0]) if use is not None else h1)
            p2 = parseVector(self.main.sampleTab.p2Edit.text()) if self.main.sampleTab.p2Edit.text().strip() \
                else (list(use[1]) if use is not None else h2)
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        # taken before the wait cursor: Busy processes the events, and the second click of a double click would apply
        # it again inside this one; that click now finds nothing to apply
        self.refined = None
        self.applyRefinedButton.setEnabled(False)
        try:
            with Busy(self.main, 'applying the refined UB'):
                UB.applyToDataSet(ds, refined, p1, p2)
        except Exception:
            self.refined = refined
            self.applyRefinedButton.setEnabled(True)
            reportException(self, 'Applying the UB')
            return
        # before the cell is set: its signal refreshes the label and rewrites vectors when there is no UB
        self.main.sampleTab.projection = ([float(v) for v in p1], [float(v) for v in p2])
        self.main.sampleTab.ubApplied = True
        self.main.sampleTab.ubSource = ('refined from %d reflections (rms %.4f 1/AA)'
                                        % (refined['count'], refined['fit']['rms']))
        self.main.sampleTab.setUnitCell(refined['cell'])
        if self.refinedK:
            self.propagation.setText(self.refinedK)
        self.refinedK = None
        moved = any(refined.get(name) is not None for name in ('height', 'zero', 'nuZero', 'distance'))
        if refined.get('panel'):
            # the panel of every file loaded later is made the same way, and the status line says so (provisional)
            flatPanel.CALIBRATION.clear()
            flatPanel.CALIBRATION.update(flatPanel.calibrationOf(ds[0]))
            self.main.calibrationNote = flatPanel.note([d.panelGeometry for d in ds if hasattr(d, 'panelGeometry')])
            self.main.refreshStatus()
        elif moved:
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
                'Refined UB applied together with a sample height, a zero or a panel distance. That moves every peak,\n'
                'so the peaks were found again in the new geometry and indexed with the new UB:\n\n'
                + self.report.toPlainText())
        elif self.peaks:
            self.indexPeaks()
        if self._ticks:
            self._ticksSig = self._ubSig()       # ticks survive Apply refined
        self.report.appendPlainText('\nThe UB changed: predict and check again.')


# --------------------------------------------------------------------------- #
#  Integrate
# --------------------------------------------------------------------------- #

#: the methods whose region has an A3 window and background ends, and those whose region is in
#: standard deviations of the spot: what the pop-up "this reflection..." offers
BOX_FAMILY = ('box', 'adaptive', 'profile', 'intArea')
SHAPE_FAMILY = ('shape', 'gaussian')


def _byHandFrom(blob):
    """What was set by hand, from the settings file: {'h k l': {...}}, the hkl as text and the centre a list."""
    found = {}
    for text, entry in (blob if isinstance(blob, dict) else {}).items():
        try:
            key = Integration._key([float(v) for v in str(text).split()])
            if len(key) != 3 or not isinstance(entry, dict):
                continue
            kept = {}
            centre = entry.get('centre')
            if centre is not None:
                centre = tuple(None if v is None else float(v) for v in centre)
                if len(centre) == 3 and any(v is not None for v in centre):
                    kept['centre'] = centre
            for name in ('a3Half', 'background', 'peakSigmas', 'shellSigmas'):
                if entry.get(name) is not None:
                    kept[name] = float(entry[name])
        except (TypeError, ValueError):
            continue
        if kept:
            found[key] = kept
    return found


class ByHandDialog(QtWidgets.QDialog):
    """One reflection set by hand, in a pop-up: its centre, the size of its region and its background, as the method has
    them. An empty box is automatic, the automatic value greyed in it. Preview integrates with what is typed and keeps
    nothing; Apply keeps it in the tab's byHand, for that reflection in every file, and integrates again; Reset this
    reflection forgets it."""

    #: the boxes: name, label, tip
    BOXES = (('a3', 'A3 (deg)', 'The centre in A3.  A click in the rocking curve puts it there.'),
             ('angle', '%s (deg)', 'The centre across the detector, with its sign.  A click in a picture puts it there.'),
             ('height', 'height (mm)', 'The centre in height on the detector.  A click in a picture puts it there.'),
             ('a3Half', 'A3 half-width (deg)', 'Half-width in A3 of the peak window of this reflection.'),
             ('peakSigmas', 'peak (sd)', 'The peak region of this reflection, in standard deviations of its spot.'),
             ('background', 'background ends', 'Width of each background end of the A3 window, as a fraction of the\n'
                                                'half-width of the peak part (at least two steps); 0 for no background.'),
             ('shellSigmas', 'shell (sd)', 'The outer edge of the background shell of this reflection, in standard\n'
                                           'deviations of its spot; it must reach beyond the peak.'))

    def __init__(self, tab, row):
        super(ByHandDialog, self).__init__(tab)
        self.tab, self.row = tab, row
        self.key = Integration._key(row['hkl'])
        self.before, self.after, self.afterScan = row['behind'][0], None, None
        self.beforeScan = self.before.get('source') or tab.main.ds[self.before['fileIndex']]
        self.method = self.before.get('method') or tab.method()
        self.clickAxes = {}
        files = sorted(set(os.path.basename(str(r.get('file', ''))) for r in row['behind']))
        self.setWindowTitle('(%s)  %s  %s' % (' '.join('%g' % round(v, 3) for v in row['hkl']), ', '.join(files),
                                              self.method))
        self.used = ('a3', 'angle', 'height') + (('a3Half', 'background') if self.method in BOX_FAMILY else
                                                 ('peakSigmas', 'shellSigmas') if self.method in SHAPE_FAMILY else ())
        self.automatic = self._automatic()
        typed = self._typed(tab.byHand.get(self.key, {}))
        self.edits = {}
        left = QtWidgets.QVBoxLayout()
        across = '2theta' if flatPanel.CYLINDER else 'gamma'
        for title, names in (('centre', ('a3', 'angle', 'height')), ('size of the region', ('a3Half', 'peakSigmas')),
                             ('background', ('background', 'shellSigmas'))):
            group = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(group)
            for name in names:
                label, tip = [(l, t) for n, l, t in self.BOXES if n == name][0]
                edit = QtWidgets.QLineEdit(typed.get(name, ''))
                edit.setPlaceholderText(self.automatic.get(name, ''))
                edit.setToolTip(tip + '\nEmpty: automatic, the value shown greyed.')
                edit.setMaximumWidth(110)
                self.edits[name] = edit
                form.addRow(label % across if '%s' in label else label, edit)
                if name not in self.used:
                    edit.setVisible(False)
                    form.labelForField(edit).setVisible(False)
            group.setVisible(any(name in self.used for name in names))
            left.addWidget(group)
        if self.method == 'ellipsoid':
            left.addWidget(QtWidgets.QLabel('The ellipsoid takes the centre only:\nits size is the radii of Settings.'))
        left.addStretch(1)
        self.canvas = Canvas(self, 6.5, 5.0)
        self.canvas.canvas.mpl_connect('button_press_event', self._clicked)
        self.numbers = QtWidgets.QLabel()
        self.numbers.setFont(monospace())
        self.numbers.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.canvas, 1)
        right.addWidget(self.numbers)
        body = QtWidgets.QHBoxLayout()
        body.addLayout(left)
        body.addLayout(right, 1)
        self.previewButton = QtWidgets.QPushButton('Preview')
        self.previewButton.setToolTip('Integrate with what is typed and show it, before (grey) and after (in colour);\n'
                                      'nothing is kept.')
        self.applyButton = QtWidgets.QPushButton('Apply')
        self.applyButton.setToolTip('Keep what is typed for this reflection, in every file, integrate again and close.')
        self.resetButton = QtWidgets.QPushButton('Reset this reflection')
        self.resetButton.setToolTip('Back to automatic for this reflection; integrate again and close.')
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
        """The values the integration took for this reflection, greyed in the empty boxes."""
        region = self.before.get('region') or {}
        centre = region.get('centre')
        automatic = {}
        if centre is not None:
            automatic.update(a3='%.3f' % centre[0], angle='%.3f' % np.degrees(centre[1]), height='%.2f' % (1e3 * centre[2]))
        half = self.before.get('a3HalfWidth') or (region.get('halves') or [None])[0]
        if half:
            automatic['a3Half'] = '%.3f' % half
        automatic['background'] = '%g' % Integration.BACKGROUND
        automatic['peakSigmas'] = '%g' % self.tab.region.get('peakSigmas', Integration.SHAPE_PEAK)
        automatic['shellSigmas'] = '%g' % self.tab.region.get('shellSigmas', Integration.SHAPE_SHELL)
        return automatic

    @staticmethod
    def _typed(entry):
        """An entry of byHand as the text of the boxes."""
        typed = {}
        for name, value, factor in zip(('a3', 'angle', 'height'), entry.get('centre') or (None, None, None), (1.0, 1.0, 1e3)):
            if value is not None:
                typed[name] = '%.10g' % (value * factor)
        for name in ('a3Half', 'background', 'peakSigmas', 'shellSigmas'):
            if entry.get(name) is not None:
                typed[name] = '%.10g' % entry[name]
        return typed

    def setting(self):
        """What the boxes say, as an entry of byHand ({} when every box is empty); ValueError that names the box."""
        values = {}
        for name in self.used:
            text = self.edits[name].text().strip()
            if not text:
                continue
            label = [l for n, l, _t in self.BOXES if n == name][0].replace(' (%s', '').replace('%s', 'angle')
            try:
                value = float(text)
            except ValueError:
                raise ValueError('"%s" is not a number (%s).' % (text, label))
            if not np.isfinite(value) or (name in ('a3Half', 'peakSigmas', 'shellSigmas') and value <= 0) \
                    or (name == 'background' and value < 0):
                raise ValueError('%s cannot be %s.' % (label, text))
            values[name] = value
        entry = {}
        centre = (values.get('a3'), values.get('angle'), None if values.get('height') is None else 1e-3 * values['height'])
        if any(v is not None for v in centre):
            entry['centre'] = centre
        for name in ('a3Half', 'background', 'peakSigmas', 'shellSigmas'):
            if name in values:
                entry[name] = values[name]
        if 'peakSigmas' in entry or 'shellSigmas' in entry:
            peak = entry.get('peakSigmas', float(self.automatic['peakSigmas']))
            if entry.get('shellSigmas', float(self.automatic['shellSigmas'])) <= peak:
                raise ValueError('The shell must reach beyond the peak (%g sd).' % peak)
        return entry

    def _integrated(self, entry):
        """This reflection integrated with `entry` set by hand, in the files of its row, with the whole list as the table
        was made (the others are what a window is drawn in against and where a weak spot takes its shape from)."""
        tab = self.tab
        byHand = dict(tab.byHand)
        if entry:
            byHand[self.key] = entry
        else:
            byHand.pop(self.key, None)
        indices = sorted(set(r['fileIndex'] for r in self.row['behind'] if r.get('fileIndex') is not None and not r.get('stitched')))
        files = [tab.main.ds[i] for i in indices] or list(tab.main.ds)
        region = dict(tab.region, byHand=byHand or None)
        for result in Integration.integrate(files, tab.ub, tab.hkls, method=self.method, shell=tab.shell.value(),
                                            centring=tab.main.ubTab.centring.currentText(), stitch=False, **region):
            if Integration._key(result['hkl']) == self.key:
                result = dict(result, intensity=result['intensity'] * tab.scale, sigma=result['sigma'] * tab.scale)
                return result, result.get('source') or files[result['fileIndex']]
        return None, None

    def preview(self):
        try:
            entry = self.setting()
        except ValueError as error:
            errorBox(self, APP_NAME, str(error))
            return
        try:
            with Busy(self.tab.main, 'integrating %s by hand' % self.windowTitle().split('  ')[0]):
                self.after, self.afterScan = self._integrated(entry)
        except Exception:
            reportException(self, 'Preview')
            return
        self._draw()

    def apply(self):
        try:
            entry = self.setting()
        except ValueError as error:
            errorBox(self, APP_NAME, str(error))
            return
        if entry:
            self.tab.byHand[self.key] = entry
        else:
            self.tab.byHand.pop(self.key, None)
        self._again()

    def reset(self):
        self.tab.byHand.pop(self.key, None)
        self._again()

    def _again(self):
        self.accept()
        self.tab.integrate()
        self.tab._selectKey(self.key)

    def _says(self, result):
        if result is None:
            return '(not integrated)'
        return 'I = %.5g +- %.2g   %s' % (result['intensity'], result['sigma'], ', '.join(Integration.flags(result)) or 'no flags')

    def _draw(self):
        """Top: the counts of the pictures against A3, before (grey) and after (in colour), with the A3 window of each.
        Under it the three pictures of the region (after, or before until Preview), the region before in grey."""
        tab = self.tab
        figure = self.canvas.figure
        figure.clear()
        try:
            figure.set_layout_engine('none')
        except AttributeError:                                 # matplotlib < 3.6
            figure.set_constrained_layout(False)
        self.clickAxes = {}
        views = {}
        for name, result, scan in (('before', self.before, self.beforeScan), ('after', self.after, self.afterScan)):
            if result is not None and scan is not None:
                try:
                    views[name] = Integration.regionImages(scan, result, solidAngle=tab.region['solidAngle'])
                except Exception:
                    views[name] = None
        grid = figure.add_gridspec(2, 3, height_ratios=[1.0, 1.2], hspace=0.5, wspace=0.4,
                                   left=0.09, right=0.985, top=0.97, bottom=0.1)
        top = figure.add_subplot(grid[0, :])
        self.clickAxes[top] = ('a3', None)
        for name, result, colour in (('before', self.before, '0.55'), ('after', self.after, 'C0')):
            view = views.get(name)
            if view is None:
                continue
            counts = np.nansum(np.asarray(view['a3TwoTheta'], dtype=float), axis=1) * tab.scale
            top.plot(np.asarray(view['a3']), counts, 'o-', ms=3.0, lw=1.0, mfc='white', color=colour, label=name)
            region = result.get('region') or {}
            half = result.get('a3HalfWidth') or (region.get('halves') or [None])[0]
            if region.get('centre') is not None and half:
                top.axvspan(region['centre'][0] - half, region['centre'][0] + half, color=colour, alpha=0.15, lw=0)
        top.set_xlabel('A3 (deg)', fontsize=8)
        top.set_ylabel('counts in the pictures', fontsize=8)
        top.tick_params(labelsize=7)
        if top.get_legend_handles_labels()[0]:
            top.legend(fontsize=7, loc='upper right')
        shown = views.get('after') or views.get('before')
        if shown is not None:
            axes = [figure.add_subplot(grid[1, i]) for i in range(3)]
            tab._drawRegion(axes, shown, clickAxes=self.clickAxes)
            if views.get('after') is not None and views.get('before') is not None:
                for ax, panel in zip(axes, ('detector', 'a3TwoTheta', 'a3Height')):
                    for px, py, kind in views['before']['outlines'][panel]:
                        ax.plot(px, py, color='0.6', lw=0.9, ls='-' if kind == 'peak' else '--')
        self.canvas.draw()
        self.numbers.setText('before: %s\nafter:  %s' % (self._says(self.before), self._says(self.after) if self.after
                                                          is not None else 'press Preview'))

    def _clicked(self, event):
        """A click in a picture puts the two coordinates it shows in the boxes, one in the rocking curve the A3."""
        names = self.clickAxes.get(event.inaxes)
        if names is None or event.xdata is None or (self.canvas.toolbar is not None and self.canvas.toolbar.mode):
            return
        centre = (self.before.get('region') or {}).get('centre') or (0.0, 0.0, 0.0)
        side = -1.0 if centre[1] < 0 else 1.0
        for name, value in zip(names, (event.xdata, event.ydata)):
            if name == 'a3':
                self.edits['a3'].setText('%.4f' % value)
            elif name == 'twoTheta':
                self.edits['angle'].setText('%.4f' % (side * value))
            elif name == 'height':
                self.edits['height'].setText('%.3f' % value)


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
        self.region, self.centring = {}, 'P'
        self._build()
        self.showCount()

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
        self.countLabel = label('')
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
        row.addWidget(self.countLabel)
        row.addStretch(1)
        grid.addLayout(row, 0, 0)
        grid.addWidget(self.typedEdit, 0, 1, 4, 1)

        self.methodGroup = QtWidgets.QButtonGroup(self)
        self.methodButtons = {}
        self.methods = self.METHODS + (() if flatPanel.CYLINDER else ('shape', 'gaussian'))     # (ZEBRA) two more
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
            if flatPanel.CYLINDER:
                row.addWidget(w)
        if not flatPanel.CYLINDER:      # (ZEBRA) the region from the spot's own shape, and a 3D Gaussian
            for name, text, tip in (
                    ('shape', 'shape', 'An ellipsoid of the spot\'s own shape, tilted as the spot is: 3 standard deviations\n'
                                       'of it, from its moments in A3, row and column; along A3 at least 4.5 and 2.5 steps.\n'
                                       'The background is the mean of the shell out to 4.5.  Weak reflections take the\n'
                                       'shape of the strong ones round them on the panel, not their own, so that they are\n'
                                       'not biased.  The sum is divided by the share of a Gaussian spot it holds\n'
                                       '(0.958).  The default on ZEBRA.\n'
                                       'The error: for a strong spot that sets its own region it is about 18 % too\n'
                                       'small (the region follows the noise; forward model), not corrected.  That of\n'
                                       'the 3D Gaussian is right.  The 3 and 4.5 are settings.'),
                    ('gaussian', '3D Gaussian', 'A tilted 3D Gaussian on a flat background, fitted in the same region out to 4.5\n'
                                                'standard deviations; the intensity is its volume and the error that of the fit.\n'
                                                'Strong reflections are fitted free; weak ones with the shape and centre of the\n'
                                                'strong ones round them held.  Its error is right in the forward model.')):
                w = QtWidgets.QRadioButton(text)
                w.setToolTip(tip)
                self.methodGroup.addButton(w)
                self.methodButtons[name] = w
            # shown: shape, 3D Gaussian and intArea, after the evaluation against a known structure; the other four are under
            # Settings, "other methods", in the same group of buttons
            for name in ('shape', 'gaussian', 'intArea'):
                row.addWidget(self.methodButtons[name])
        self.methodRow = row            # 'all methods' goes here too
        row.addStretch(1)
        grid.addLayout(row, 1, 0)
        self.methodButtons[Integration.defaultMethod()].setChecked(True)

        self.radial = spin(Integration.RADIAL, 0.001, 1.0, 0.01, 3, 70)
        self.radial.setToolTip('Radius of the region round a reflection in the horizontal plane,\n'
                               'along Q, in 1/AA.')
        self.transverse = spin(Integration.TRANSVERSE, 0.001, 1.0, 0.01, 3, 70)
        self.transverse.setToolTip('Radius in the horizontal plane across Q, in 1/AA.  This is the\n'
                                   'one a mosaic spread fills.')
        self.vertical = spin(Integration.defaultRadii()[2], 0.001, 1.0, 0.01, 3, 70)     # (ZEBRA) taller
        self.vertical.setToolTip('Vertical radius of the region, in 1/AA.' + ('' if flatPanel.CYLINDER else
                                 '  ZEBRA: 0.24 by default, the spots are tall\n(5 to 6.5 rows rms on the scans tried).'))
        if not flatPanel.CYLINDER:      # (ZEBRA) what the radii do for the shape
            for spinBox in (self.radial, self.transverse, self.vertical):       # not 'box': that is the group box of this tab
                spinBox.setToolTip(spinBox.toolTip() + '\nZEBRA: for "shape" and "3D Gaussian" the ellipsoid of the radii is only where the\n'
                                                       'search for the shape of a spot starts, and the region when no spot is strong enough.')
        self.shell = spin(Integration.SHELL, 1.05, 10.0, 0.1, 2, 70)
        self.shell.setToolTip('Outer edge of the background shell of the ellipsoid, in units of\n'
                              'the radii.  The box and the profile take no notice of it.' +
                              ('' if flatPanel.CYLINDER else '\nZEBRA: "shape" and "3D Gaussian" have their own, the two boxes below.'))
        self.settingsDialog = QtWidgets.QDialog(self)
        self.settingsDialog.setWindowTitle('Integrate: settings')
        form = QtWidgets.QFormLayout(self.settingsDialog)
        for text, w in (('radial (1/AA)', self.radial), ('transverse (1/AA)', self.transverse),
                        ('vertical (1/AA)', self.vertical), ('shell', self.shell)):
            form.addRow(text, w)
        if not flatPanel.CYLINDER:      # (ZEBRA) the peak and the shell of 'shape' and '3D Gaussian'
            self.peakSigmas = spin(Integration.SHAPE_PEAK, 1.0, 8.0, 0.5, 2, 70)
            self.peakSigmas.setToolTip('"shape" and "3D Gaussian": the peak is everything within this many standard deviations\n'
                                       'of the spot.  3 by default; 4 holds a little more of the wings of a real spot (on one\n'
                                       'real spot 0.93 of a large box against 0.88), in a larger region.')
            self.shellSigmas = spin(Integration.SHAPE_SHELL, 1.5, 12.0, 0.5, 2, 70)
            self.shellSigmas.setToolTip('"shape": the background is the mean of the shell out to this many standard deviations;\n'
                                        '"3D Gaussian" fits everything within it.  4.5 by default; it must reach beyond the peak.')
            form.addRow('shape: peak (sd)', self.peakSigmas)
            form.addRow('shape: shell (sd)', self.shellSigmas)
            # integrate at the peak: the search round every prediction, for every method
            self.searchA3 = spin(Integration.SEARCH_A3, 0.0, 10.0, 0.1, 2, 70)
            self.searchA3.setToolTip('The peak is looked for this far either way of its prediction in A3 (degrees), and the\n'
                                     'region centred where it is found.  With the pixels 0 as well, no search.')
            self.searchPixels = spin(Integration.SEARCH_PIXELS, 0, 100, 1, None, 70)
            self.searchPixels.setToolTip('... and this many rows and columns either way on the panel.  A peak needs I/sigma above %g;\n'
                                         'with none, or with two in the window, the prediction is kept and the table says so.'
                                         % Integration.SEARCH_SIGNIFICANCE)
            form.addRow('peak search: A3 (deg)', self.searchA3)
            form.addRow('peak search: pixels', self.searchPixels)
            # the methods that are not shown on the tab: one choice with those that are
            others = QtWidgets.QWidget()
            others.setToolTip('Methods for checks.  Choosing one here works as on the tab; the table, the report and the\n'
                              'title of an exported .int say which method was used.')
            line = QtWidgets.QHBoxLayout(others)
            line.setContentsMargins(0, 0, 0, 0)
            for name in ('box', 'ellipsoid', 'profile', 'adaptive'):
                line.addWidget(self.methodButtons[name])
            line.addStretch(1)
            form.addRow('other methods', others)
        self.solidAngleBox = QtWidgets.QCheckBox('solid angle')
        self.solidAngleBox.setToolTip('Weight every pixel by its solid angle, cos^3 of its elevation.\n'
                                      'The vanadium normalization takes the solid angle out together\n'
                                      'with the efficiency; this puts it back.  Nothing in the\n'
                                      'scattering plane, 2.3 % at the edge of the detector.')
        self.solidAngleBox.setChecked(True)
        if not flatPanel.CYLINDER:      # (ZEBRA) the files have no detector normalisation: there is no solid angle to put back
            self.solidAngleBox.setChecked(False)
            self.solidAngleBox.setEnabled(False)
            self.solidAngleBox.setToolTip('ZEBRA: the files have no detector normalisation, so there is no solid angle to put\n'
                                          'back: the counts of the pixels are summed as they are.')
        form.addRow(self.solidAngleBox)
        # by default every region is centred on its peak, found, or where the UB refitted to the peaks
        # found puts it; this tick keeps every region where the UB predicts it
        self.ubPositionsBox = QtWidgets.QCheckBox('use UB positions')
        self.ubPositionsBox.setToolTip('Off (the default): the peak of every reflection is looked for and its region centred\n'
                                       'there; the strong peaks found refit the UB, which places the reflections not found.\n'
                                       'On: every region where the UB predicts it, with no search at all. On DMC that is how it\n'
                                       'integrated before; ZEBRA searched round every prediction before, so there the default\n'
                                       'is the one close to the old way.  The table says where each centre came from, and the\n'
                                       'report when the strong spots sit off the UB.')
        self.ubPositionsBox.setChecked(False)
        form.addRow(self.ubPositionsBox)
        # what is set by hand for single reflections in the pop-up "this reflection...": all forgotten
        self.clearByHandButton = QtWidgets.QPushButton('clear all set by hand')
        self.clearByHandButton.setToolTip('Forget what was set by hand for single reflections (their centre, the size of\n'
                                          'their region and its background) and integrate again.')
        self.clearByHandButton.clicked.connect(self.clearByHand)
        form.addRow(self.clearByHandButton)
        self.settingsButton = QtWidgets.QPushButton('Settings...')
        self.settingsButton.setToolTip('The region round a reflection (radial, transverse, vertical, in 1/AA), the shell\n'
                                       'of the ellipsoid and the solid angle.  The defaults suit most data.')
        self.settingsButton.clicked.connect(self.openSettings)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.settingsButton)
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
        self.seriesAlong.addItems(['temperature', 'field', 'file number', 'file', 'typed'])
        self.seriesAlong.setToolTip('file number: the scan number in the file name.  file: the order of the files.\n'
                                    'typed: the values typed in the Series dialog of the Files tab.')
        self.seriesReference = QtWidgets.QComboBox()
        self.seriesReference.addItems(['reference: lowest', 'reference: highest', 'no reference'])
        self.seriesReference.setToolTip('profile, intArea and adaptive need to know where a peak is and how\n'
                                        'wide.  Where a reflection has become too weak to say, they take\n'
                                        'that from the same reflection in the reference file (lowest or\n'
                                        'highest temperature or field) instead of from the prediction.\n'
                                        'shape and 3D Gaussian (ZEBRA) take the shape and place of a\n'
                                        'reflection that is not strong from the same reflection where it\n'
                                        'is strong in the reference file, before that of its neighbours.\n'
                                        'box and ellipsoid use a fixed region and do not need it.')
        self.seriesShow = QtWidgets.QComboBox()
        self.seriesShow.addItems(['plot I', 'plot F2', 'plot centre', 'plot width'])
        self.seriesShow.currentIndexChanged.connect(self._replot)
        self.allMethodsBox = QtWidgets.QCheckBox('all methods')
        self.allMethodsBox.setToolTip('Integrate with every method, to see what the choice of method does.  The\n'
                                      'table shows the method chosen; the tab "compare methods" beside the\n'
                                      'report, shown when it is done, has every method against the chosen one\n'
                                      'for each reflection, and a series plots them together for the selected\n'
                                      'reflection.  %s times the time.' % ('Five' if flatPanel.CYLINDER else 'Seven'))
        self.methodRow.insertWidget(self.methodRow.count() - 1, self.allMethodsBox)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.mergeBox)
        row.addWidget(self.skipBox)
        row.addSpacing(20)
        for w in (self.seriesBox, self.seriesAlong, self.seriesReference, self.seriesShow):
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
        # a tick, on as the library's default
        self.splitPeaksBox = QtWidgets.QCheckBox('split peaks')
        self.splitPeaksBox.setChecked(Integration.SPLIT_PEAKS)
        self.splitPeaksBox.setToolTip('A second maximum in the region of a reflection that no predicted reflection explains\n'
                                      '(a split spot, a second grain) is added to it, and the row is flagged secondMaximum\n'
                                      'with the share and the offset of that part.  Where a reflection of the list, or a\n'
                                      'satellite of the propagation vector on the Sample tab, is predicted there, it stays\n'
                                      'that reflection; where one is predicted near, the row is only flagged.  A hkl that is\n'
                                      'not integer is only flagged when no propagation vector is typed (type 0 0 0 for none).')
        # one reflection set by hand: its centre, the size of its
        # region and its background, in a pop-up; the A3 half-width and the centre button of this row went into it
        self.byHand = {}
        self.byHandDialog = None
        self.byHandButton = QtWidgets.QPushButton('this reflection...')
        self.byHandButton.setToolTip('Set the selected reflection by hand: its centre (typed, or clicked in its pictures),\n'
                                     'the size of its region and its background, the automatic values shown greyed.\n'
                                     'Preview shows the number before and after; Apply keeps it for that reflection in\n'
                                     'every file.  A right-click on a row opens it too.')
        self.byHandButton.clicked.connect(self.openByHand)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.narrowBox)
        row.addWidget(self.splitPeaksBox)
        row.addSpacing(20)
        row.addWidget(self.byHandButton)
        self.compareButton = QtWidgets.QPushButton('every method on selected')
        self.compareButton.setToolTip('Integrate the selected reflection with all %s methods and list the\n'
                                      'results in the report, to see what the choice of method does.'
                                      % ('five' if flatPanel.CYLINDER else 'seven'))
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

        self.columns = self.COLUMNS + ([] if flatPanel.CYLINDER else ['shift (A3 row col)'])     # (ZEBRA) the search
        # where the centre came from, and (shape, gaussian) 'trimmed', the share of the spot given to an overlapping
        # neighbour
        self.columns += ['centre from'] + ([] if flatPanel.CYLINDER else ['trimmed'])
        self.table = QtWidgets.QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('I is the integrated intensity, F2 = I / Lorentz.  Select a row\n'
                              'to see its rocking curve.\n\n'
                              'Double-click a row to see that reflection in the 3D viewer, if\n'
                              'one is open.\n\n'
                              'Right-click a row to set that reflection by hand.')
        self.table.cellDoubleClicked.connect(self.showInViewer)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._rightClick)
        self.table.itemSelectionChanged.connect(self._replot)
        self.canvas = Canvas(self, 5.0, 3.5)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(monospace())
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        # beside the report, every method against the chosen one: shown by itself
        # after an all-methods run and after 'every method on selected'
        self.comparePage = QtWidgets.QWidget()
        compare = QtWidgets.QVBoxLayout(self.comparePage)
        compare.setContentsMargins(0, 0, 0, 0)
        self.compareTable = QtWidgets.QTableWidget(0, 0)
        self.compareTable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.compareTable.verticalHeader().setVisible(False)
        self.compareTable.setToolTip('Every method on each reflection: I, sigma, and I over the I of the method\n'
                                     'chosen.  The plot under it shows those ratios.')
        self.compareCanvas = Canvas(self, 4.0, 2.2)
        compare.addWidget(self.compareTable, 1)
        compare.addWidget(self.compareCanvas, 1)
        self.reportPage = self.report
        self.reportTabs = QtWidgets.QTabWidget()
        self.reportTabs.addTab(self.report, 'report')
        self.reportTabs.addTab(self.comparePage, 'compare methods')
        self.byMethod = {}
        # the table needs the whole width; the curve and the report share the rest
        below = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        below.addWidget(self.canvas)
        below.addWidget(self.reportTabs)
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

    def _inWorker(self, job, text):
        """`job(progress, stop)` in a worker thread under a progress dialog with Stop, the window drawing meanwhile
        (on the GUI thread 'shape' held the window). The dialog is modal to
        the window, so nothing else is changed while it runs. Returns (what job gave, whether it was stopped, (n, N,
        method) where it came to), or None after the crash box."""
        worker = IntegrateWorker(job)
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        dialog = QtWidgets.QProgressDialog(text, 'Stop', 0, 0, self)
        dialog.setWindowTitle(APP_NAME)
        dialog.setWindowModality(QtCore.Qt.WindowModal)
        dialog.setMinimumDuration(300)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(self.stopIntegration)
        self._progressDialog, self._worker = dialog, worker
        worker.progress.connect(self._integrationProgress)
        loop = QtCore.QEventLoop()
        worker.finished.connect(loop.quit)
        thread.started.connect(worker.run)
        thread.start()
        loop.exec_()
        thread.quit()
        thread.wait()
        self._progressDialog = self._worker = None
        dialog.close()
        dialog.deleteLater()
        worker.deleteLater()
        thread.deleteLater()
        if worker.error is not None:
            try:
                raise worker.error
            except Exception:
                reportException(self, 'Integration')
            return None
        return worker.result, worker.stopped, worker.reached

    def _integrationProgress(self, done, total, name):
        dialog = getattr(self, '_progressDialog', None)
        if dialog is not None:
            dialog.setMaximum(max(total, 1))
            dialog.setValue(min(done, total))
            dialog.setLabelText('%s: reflection %d of %d' % (name, done, total))

    def stopIntegration(self):
        """Stop the integration that runs (Stop of its dialog): no more reflections are begun, the rows done are kept."""
        worker = getattr(self, '_worker', None)
        if worker is not None:
            worker.stop()

    SOURCES = ('peaks', 'reach', 'typed')
    #: (ZEBRA) the boxes of the Settings pop-up that only ZEBRA has
    ZEBRA_BOXES = ('peakSigmas', 'shellSigmas', 'searchA3', 'searchPixels')

    def settings(self):
        """The boxes of the tab and of its Settings pop-up, and the method, for the settings file. Only Load settings...
        takes the method back (setSettings with method): every start of the window is on shape."""
        buttons = [self.fromPeaks, self.fromReach, self.fromTyped]
        saved = {'source': self.SOURCES[buttons.index(self.sourceGroup.checkedButton())],
                 'typed': self.typedEdit.toPlainText(),
                 'radial': self.radial.value(), 'transverse': self.transverse.value(), 'vertical': self.vertical.value(),
                 'shell': self.shell.value(), 'solidAngle': self.solidAngleBox.isChecked(),
                 'merge': self.mergeBox.isChecked(), 'skipFlagged': self.skipBox.isChecked(), 'method': self.method(),
                 'ubPositions': self.ubPositionsBox.isChecked()}
        saved.update((name, getattr(self, name).value()) for name in self.ZEBRA_BOXES if hasattr(self, name))
        saved['byHand'] = dict(('%g %g %g' % key, dict((name, list(value) if name == 'centre' else value)
                                                       for name, value in entry.items()))
                               for key, entry in self.byHand.items())
        return saved

    def setSettings(self, saved, method=False):
        """The boxes from the settings file; a key that is missing keeps its value. (ZEBRA) The solid angle stays off
        where its box is greyed (the files have no detector normalisation). With method (Load settings...), the method
        of the file too, or the default (shape) when the file has none this window has, as DMC's Load does."""
        saved = saved if isinstance(saved, dict) else {}
        if saved.get('source') in self.SOURCES:
            [self.fromPeaks, self.fromReach, self.fromTyped][self.SOURCES.index(saved['source'])].setChecked(True)
        if isinstance(saved.get('typed'), str):
            self.typedEdit.setPlainText(saved['typed'])
        names = ('radial', 'transverse', 'vertical', 'shell') + tuple(name for name in self.ZEBRA_BOXES if hasattr(self, name))
        for key in names:
            if key in saved:
                box = getattr(self, key)
                box.setValue(int(round(float(saved[key]))) if isinstance(box, QtWidgets.QSpinBox) else float(saved[key]))
        for key, box in (('solidAngle', self.solidAngleBox), ('merge', self.mergeBox), ('skipFlagged', self.skipBox),
                         ('ubPositions', self.ubPositionsBox)):
            if isinstance(saved.get(key), bool) and box.isEnabled():
                box.setChecked(saved[key])
        if isinstance(saved.get('byHand'), dict):
            self.byHand = _byHandFrom(saved['byHand'])
        if method:
            name = saved.get('method')
            self.methodButtons[name if isinstance(name, str) and name in self.methodButtons
                               else Integration.defaultMethod()].setChecked(True)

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
                except (ValueError, ZeroDivisionError, OverflowError):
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

    def openSettings(self):
        self.settingsDialog.show()
        self.settingsDialog.raise_()

    def showCount(self):
        self.countLabel.setText('%d reflections ticked in the UB tab' % self.main.ubTab.ticked())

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
        # the regions are centred on UB hkl: a UB that misses the checked peaks puts every region beside its peak
        found = [p for p in self.main.ubTab.peaks if p.get('state') == 'found' and not p.get('satellite') and p.get('hkl') is not None]
        miss = float(np.median([np.linalg.norm(np.asarray(p['q'], float) - ub @ np.asarray(p['hkl'], float)) for p in found])) if found else 0.0
        if miss > 0.015 and not choiceBox(self, APP_NAME, 'The UB misses the checked reflections by %.3f 1/Å (median of %d).\n'
                                          'Refine the UB (with cell) and apply it first?' % (miss, len(found)), 'Integrate anyway', 'Cancel'):
            return
        if self.main.sampleTab.typedVectors() is None:      # what is typed is no vector: said in a box
            return
        method = self.method()
        # the propagation vector of the Sample tab and the tick go wherever the region goes (series, Compare methods): its
        # satellites are predicted reflections, windows are narrowed against them and kept out of the background map
        region = {'radial': self.radial.value(), 'transverse': self.transverse.value(),
                  'vertical': self.vertical.value(), 'solidAngle': self.solidAngleBox.isChecked(),
                  'narrow': self.narrowBox.isChecked(),
                  'byHand': dict((key, dict(entry)) for key, entry in self.byHand.items()) or None,
                  'propagation': self.main.ubTab.propagationVector(),
                  'splitPeaks': self.splitPeaksBox.isChecked(), 'ubPositions': self.ubPositionsBox.isChecked()}
        if not flatPanel.CYLINDER:      # (ZEBRA)
            region.update(peakSigmas=self.peakSigmas.value(), shellSigmas=self.shellSigmas.value(),
                          searchA3=self.searchA3.value(), searchPixels=int(self.searchPixels.value()))
        started = datetime.datetime.now()
        isSeries = self.seriesBox.isChecked()
        along, typed = self.seriesAlong.currentText(), None
        if isSeries and along == 'typed':
            if not (self.main.series or {}).get('values'):
                errorBox(self, APP_NAME, 'Type the values first: Files tab, "Series...", along "typed".')
                return
            along, typed = self.main.series['parameter'], self.main.series['values']
        # read here: the job runs in a worker thread, where no widget is touched
        reference = {0: 'lowest', 1: 'highest', 2: None}[self.seriesReference.currentIndex()]
        # every method, for one file as for a series: the chosen one first
        names = (method,) + tuple(n for n in self.methods if n != method) if self.allMethodsBox.isChecked() else (method,)
        shell, centring = self.shell.value(), self.main.ubTab.centring.currentText()

        def job(progress, stop):
            byMethod = {}
            if isSeries:
                for name in names:
                    if stop():
                        break
                    byMethod[name] = Integration.series(
                        ds, ub, hkls, parameter=along, values=typed, method=name,
                        reference=reference, shell=shell, centring=centring,
                        progress=lambda done, total, name=name: progress(done, total, name), stop=stop, **region)
                results = byMethod.get(method, [])
            else:
                for name in names:
                    if stop() and name != method:
                        break
                    found = Integration.integrate(ds, ub, hkls, method=name, shell=shell, centring=centring,
                                                  progress=lambda done, total, name=name: progress(done, total, name),
                                                  stop=stop, **region)
                    for result in found:
                        index = result.get('fileIndex')
                        if index is not None and not result.get('stitched') and 0 <= index < len(ds):
                            result['temperature'] = Integration.parameterOf(ds[index], 'temperature')
                            result['field'] = Integration.parameterOf(ds[index], 'field')
                    byMethod[name] = found
                results = byMethod[method]
                if len(names) == 1:
                    byMethod = {}
            return results, byMethod
        outcome = self._inWorker(job, 'integrating %d reflections' % len(hkls))
        if outcome is None:
            return
        (results, byMethod), stopped, reached = outcome
        done = set(tuple(np.round(r['hkl'], 4)) for r in results)
        missing = None
        if not stopped:
            try:
                # why the others are not there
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
        self.results, self.ub, self.region, self.centring = results, ub, region, centring
        self.hkls = [list(h) for h in hkls]
        self.isSeries, self.seriesByMethod, self.along = isSeries, (byMethod if isSeries else {}), along
        self.byMethod = byMethod
        source = self.sourceGroup.checkedButton().text()
        count = dict((name, sum(1 for r in results if name in Integration.flags(r)))
                     for name in ('edgeA3', 'edgeDetector', 'masked', 'onRing', 'neighbour', 'neighbourInBackground',
                                  'badFit', 'noBackground'))
        narrowed = sum(1 for r in results if r.get('narrowed'))
        self.summary = [
            'intensities           : counts per monitor of %g' % self.scale,
            'window drawn in       : %d   (a neighbour kept out)' % narrowed,
            'set by hand           : %d%s' % (len(self.byHand), self._byHandText()),
            'reflections asked for : %d   (%s)' % (len(hkls), source),
            'integrated            : %d   (%s; %d results in %d files)' % (len(done), method, len(results), len(ds))] + (
            ['not integrated        : %d   (stopped before them)' % (len(hkls) - len(done))] if stopped else [
             'not reachable         : %d   (at this wavelength)' % missing[0],
             'outside the scans     : %d' % missing[1],
             'off the detector      : %d' % missing[2]]) + [
            'without a measurement : %d   (every pixel masked, or a fit that failed)'
            % sum(1 for r in results if not np.isfinite(r['intensity'])),
            'cut by the scan       : %d   (edgeA3)' % count['edgeA3'],
            'cut by the detector   : %d   (edgeDetector)' % count['edgeDetector'],
            'partly masked         : %d   (masked)' % count['masked'],
            'on a powder line      : %d   (onRing)' % count['onRing'],
            'neighbour in region   : %d   (neighbour)' % count['neighbour'],
            'neighbour in background: %d   (neighbourInBackground; kept by skip flagged)' % count['neighbourInBackground'],
            'time                  : %.2f s' % elapsed]
        # every method run: a large gap between box and shape named
        # the strong spots of a file off their predictions by more than their width
        offUB = Integration.ubOffsetMessage(results)
        if offUB:
            self.summary.insert(-1, 'UB                    : ' + offUB)
        gap = Integration.methodGap(byMethod) if byMethod else None
        if gap is not None and gap['large']:
            self.summary.insert(-1, 'box / shape           : %.2f   (median of %d strong reflections%s: the spots reach well '
                                'beyond the box - streaks, stacking faults, or a UB off the spots? The box counts the '
                                'core of a spot, shape all of it)'
                                % (gap['ratio'], gap['count'], '' if gap['gaussian'] is None
                                   else '; gaussian / shape %.2f' % gap['gaussian']))
        # the box family's windows widened to elongated spots, named with the axis and the factor
        elongated = Integration.elongatedMessage(byMethod.get('box', results) if byMethod else results)
        if elongated:
            self.summary.insert(-1, 'elongated spots       : ' + elongated)
        if method in ('profile', 'intArea', 'gaussian'):
            self.summary.insert(-1, 'bad fit               : %d   (badFit)' % count['badFit'])
        fallback = ''
        if not flatPanel.CYLINDER:      # (ZEBRA)
            fallback = Integration.fullBoxMessage(byMethod.get('adaptive', []) if byMethod else results)
            if fallback:
                self.summary.insert(-1, 'full box              : ' + fallback)
            self.summary.insert(-1, 'no background         : %d   (noBackground: the window is wider than the scan)'
                                % count['noBackground'])
            searched = [sum(1 for r in results if r.get(name)) for name in ('moved', 'peakNotFound', 'twoPeaks')]
            self.summary.insert(-1, 'peak search           : %d moved to the peak, %d no peak found, %d two peaks (prediction kept)'
                                % tuple(searched))
            if method in ('shape', 'gaussian'):
                origin = [sum(1 for r in results if r.get('shapeFrom') == name) for name in ('own', 'neighbours', 'radii')]
                self.summary.insert(-1, 'shape                 : %d their own, %d from the strong ones round them, %d of the radii'
                                    % tuple(origin))
        if isSeries:
            values = sorted(set(round(r['x'], 4) for r in results if np.isfinite(r['x'])))
            taken = sum(1 for r in results if r.get('fromReference'))
            self.summary[1:1] = [
                'series along          : %s, %d values from %s to %s' % (
                    self.along, len(values),
                    '%g' % values[0] if values else '-', '%g' % values[-1] if values else '-'),
                'reference             : %s' % (os.path.basename(str(results[0].get('referenceFile') or ''))
                                                or 'none' if results else 'none'),
                'centre from reference : %d results (the peak could not be located there)' % taken]
            if len(values) < len(ds):
                self.summary.insert(2, '   NOTE: %d files share a %s; they are plotted at the same place'
                                    % (len(ds) - len(values), self.along))
        if stopped:
            self.summary.insert(0, 'STOPPED               : at reflection %d of %d (%s); the rows done are kept'
                                % reached)
        self.report.setPlainText('\n'.join(self.summary))
        self._fillTable()
        if len(byMethod) > 1:
            self._fillCompare(byMethod, method)
            self.reportTabs.setCurrentWidget(self.comparePage)
        else:
            self.reportTabs.setCurrentWidget(self.reportPage)
        self.statusMessage.emit('%d of %d reflections integrated' % (len(done), len(hkls)) + ('; ' + fallback if fallback else ''))

    def _fillCompare(self, byMethod, chosen):
        """The tab 'compare methods': per reflection (and file) I, sigma and I over the chosen method's I of every method,
        and those ratios plotted, the selected reflection marked."""
        names = [chosen] + [n for n in self.methods if n != chosen and n in byMethod]

        def keyOf(r):
            return tuple(np.round(r['hkl'], 4)), r.get('fileIndex'), r.get('x')
        found = dict((name, dict((keyOf(r), r) for r in byMethod[name])) for name in names)
        keys = [keyOf(r) for r in byMethod[chosen]]
        heads = ['h k l', 'file'] + [h % name for name in names for h in ('%s I', '%s sigma', '%%s / %s' % chosen)]
        table = self.compareTable
        table.clear()
        table.setColumnCount(len(heads))
        table.setRowCount(len(keys))
        table.setHorizontalHeaderLabels(heads)
        ratios = dict((name, []) for name in names)
        for i, key in enumerate(keys):
            first = found[chosen][key]
            values = ['%g %g %g' % tuple(round(float(v), 4) + 0.0 for v in key[0]),
                      os.path.basename(str(first.get('file', '')))]
            for name in names:
                r = found[name].get(key)
                value = np.nan if r is None else float(r['intensity'])
                sigma = np.nan if r is None else float(r['sigma'])
                ratio = value / float(first['intensity']) if first['intensity'] else np.nan
                ratios[name].append(ratio)
                values += ['%.6g' % value, '%.4g' % sigma, '%.4f' % ratio]
            for j, text in enumerate(values):
                table.setItem(i, j, QtWidgets.QTableWidgetItem(text))
        table.resizeColumnsToContents()
        self.compareCanvas.clear()
        ax = self.compareCanvas.figure.add_subplot(111)
        x = np.arange(len(keys))
        for k, name in enumerate(names):
            ax.plot(x, ratios[name], 'o' if name == chosen else 'os^vDx+'[k % 7], ms=4, mfc='none' if name != chosen else None,
                    ls='none', label=name)
        ax.axhline(1.0, color='0.6', lw=0.8, zorder=0)
        ax.set_xlabel('reflection (row of the table)')
        ax.set_ylabel('I / I(%s)' % chosen)
        ax.legend(fontsize=7, ncol=min(len(names), 4))
        self.compareCanvas.figure.tight_layout()
        self.compareCanvas.draw()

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
                       neighbourInBackground=([r.get('neighbourInBackground') for r in behind
                                               if r.get('neighbourInBackground') is not None] + [None])[0],
                       badFit=any(r['badFit'] for r in behind) or None,
                       moved=any(r.get('moved') for r in behind), twoPeaks=any(r.get('twoPeaks') for r in behind),
                       peakNotFound=any(r.get('peakNotFound') for r in behind),
                       shift=behind[0].get('shift') if len(behind) == 1 else None)
            for name in ('a3', 'gamma', 'nu'):
                row[name] = behind[0][name] if len(behind) == 1 else None
            rows.append(row)
        return rows

    def _flagText(self, row):
        names = Integration.flags(row) + (['narrowed'] if row.get('narrowed') else [])
        names += ['by hand'] if any(r.get('byHand') or r.get('centreByHand') for r in row['behind']) else []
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
            if not flatPanel.CYLINDER:      # (ZEBRA) where the region was moved to, from the prediction
                shift = row.get('shift')
                values.append(('' if shift is None else '%+.2f  %+.1f  %+.1f' % tuple(shift), None))
            values.append((row.get('centreFrom') or '', None))
            if not flatPanel.CYLINDER:      # (ZEBRA) ellipsoid, box, shape and gaussian; none for the others
                trimmed = row.get('trimmed')
                values.append((None if trimmed is None or not np.isfinite(trimmed) else trimmed, '%.3f'))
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
        self.curves, self._clickAxes = [], {}
        row = self._selected()
        ds = self.main.ds
        if row is None or ds is None:
            self.canvas.draw()
            return
        try:
            for result in row['behind']:
                scan = result.get('source') or ds[result['fileIndex']]
                # with the centring, the propagation vector and the tick 'narrow' integrated with: the window is drawn in
                # and the other reflections' windows are left out of the background ends as they were of the box
                curve = Integration.rockingCurve(
                    scan, self.ub, result['hkl'], details=True, centring=self.centring,
                    propagation=self.region.get('propagation'), narrow=self.region.get('narrow', True),
                    trim=result.get('method') == 'box', others=getattr(self, 'hkls', None), region=result.get('region'),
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
        self._clickAxes[ax] = ('a3', None)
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
an A3 half-width for this reflection (<i>this reflection...</i>, or a right-click on its row).</li>
<li>Background not flat, or taken on a neighbour: the box and adaptive numbers are off; look at
intArea or set the A3 half-width.</li>
<li>Peak not Gaussian (the black curve misses the points): do not use profile.</li>
</ul>
<p><b>all methods</b>, beside the methods, integrates every reflection with every method; the table keeps the method
chosen, and the tab <b>compare methods</b> beside the report, shown when it is done, has I, sigma and I over that of the
chosen method for each reflection and each method, with a plot of those ratios. <b>every method on selected</b> does the
same for the selected reflection only. Where they agree within their errors the choice does not matter.</p>
<p><b>this reflection...</b> (or a right-click on a row) opens a pop-up for the selected reflection: its centre (A3, the
angle across the detector and the height; a click in its pictures puts them there), the size of its region (the A3
half-width for box, adaptive, profile and intArea; the peak in standard deviations for shape and the 3D Gaussian) and its
background. An empty box is automatic; the automatic value is shown greyed in it. <b>Preview</b> integrates with what is
typed and keeps nothing, <b>Apply</b> keeps it for that reflection in every file, <b>Reset this reflection</b> goes back to
automatic. The row then says <b>by hand</b>, which alone does not drop it with skip flagged; an exported table lists what
was set. Settings..., <i>clear all set by hand</i>, forgets it all.</p>
"""

    #: (ZEBRA) what the help says of the two methods of the flat panel
    HELP_ZEBRA = """
<h3>ZEBRA: the methods on the tab</h3>
<p>The tab shows shape (the default), 3D Gaussian and intArea. Box, ellipsoid, profile and adaptive are under Settings...,
"other methods": chosen there, they work as described above. <b>all methods</b> and <b>every method on selected</b> use
all seven.</p>
<h3>ZEBRA: shape and 3D Gaussian</h3>
<p>These two do not use the radii for the region. They work in A3, row and column, and take the region from the
spot itself.</p>
<ul>
<li><b>shape</b> (the default on ZEBRA): the moments of the spot above its background give its centre and covariance,
tilted as the spot is (a streak in A3 against height is a tilted ellipse). The peak is everything within 3 standard
deviations of it, the background the mean of the shell from 3 to 4.5. Along A3 the region reaches at least 4.5 standard
deviations and 2.5 scan steps to each side: the tails of real spots reach about 4.5 in A3, and those of a spot narrower
than the step lie on the steps beyond 3. The sum is divided by the share of a Gaussian spot of the spot's own shape it
holds, 0.958 for a whole one within 3. Only reflections with I/sigma above 20 whose shape settles use their own;
the others take the shape of the strong ones round them on the panel, so that a weak one is not drawn to its own noise.
Without any strong one the region is the ellipsoid of the radii, summed as it is.</li>
<li><b>3D Gaussian</b>: a tilted Gaussian on a flat background fitted to everything within 4.5 standard deviations
(of the region of shape, wider along A3); the intensity is its volume. Strong reflections are fitted free, weak ones
with the shape of the strong ones held.</li>
</ul>
<p>The 3 and the 4.5 are settings (Settings..., "shape: peak" and "shape: shell"). The errors: for a strong spot that sets
its own region the error of shape is about 18 % too small, because the region follows the counting noise (forward model,
200 draws); it is not corrected. The error of the 3D Gaussian is right.</p>
<p>In the pictures: solid = the region (3 standard deviations, wider along A3), dashed = the outside of the shell. The
rocking curve shows, step by step, the sum over the pixels of that step inside the ellipsoid, the background there
(dashed) and, for the 3D Gaussian, the fit (black).</p>
<h3>ZEBRA: integrated at the peak</h3>
<p>Every method looks for the peak round its prediction (1.5 degrees in A3 and 15 pixels either way by default, Settings) and
centres its region there: a UB that is a little off does not move the region off the spot. The table shows the shift (A3,
row, column) and the flag <b>moved</b> when it is more than a width. With no peak above I/sigma 5 in the window
(<b>peakNotFound</b>), or with two (<b>twoPeaks</b>, a splitting or a neighbour), the prediction is kept. On ZEBRA the
vertical radius is 0.24 1/&Aring; by default: the spots are tall.</p>
<p><b>noBackground</b> (any method): the window leaves no background inside the scan, so there is no intensity. profile
and intArea keep their number when the fitted line has at least 3 steps beyond 2 fitted widths on each side of the peak;
the rocking curve says which. Otherwise make the A3 half-width of the reflection smaller (<b>this reflection...</b>), or use shape.</p>
<p><b>full box</b> (adaptive): no reflection is located in the files integrated together (no peak fitted with I/sigma
above 10), so there is no width to set the windows by. Every reflection takes the full box of the radii, also where a
reference gives a window; the report, the status line and the rocking curve say so and name the files.</p>
"""

    def showHelp(self):
        """A window, not a dialog: it stays open next to the pictures."""
        if getattr(self, 'helpWindow', None) is None:
            window = QtWidgets.QDialog(self)
            window.setWindowTitle('Integration: the methods and the pictures')
            text = QtWidgets.QTextBrowser(window)
            text.setHtml(self.HELP + ('' if flatPanel.CYLINDER else self.HELP_ZEBRA))
            layout = QtWidgets.QVBoxLayout(window)
            layout.addWidget(text)
            window.resize(760, 720)
            self.helpWindow = window
        self.helpWindow.show()
        self.helpWindow.raise_()

    def _drawRegion(self, axes, views, clickAxes=None):
        """The three pictures of `Integration.regionImages`: the data round
        the reflection with the region it was integrated over."""
        from matplotlib.colors import PowerNorm
        panels = (('detector', 'twoTheta', 'height', 'detector at the peak'),
                  ('a3TwoTheta', 'a3', 'twoTheta', 'summed over its rows'),
                  ('a3Height', 'a3', 'height', 'summed over its columns'))
        names = {'a3': 'A3 (deg)', 'twoTheta': '|2theta| (deg)', 'height': 'height on detector (mm)'}
        if not flatPanel.CYLINDER:      # (ZEBRA) Integration._flatGeometry
            names.update({'twoTheta': '|gamma| across the panel (deg)', 'height': 'height on the panel (mm)'})
        for ax, (name, across, along, title) in zip(axes, panels):
            (self._clickAxes if clickAxes is None else clickAxes)[ax] = (across, along)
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
            'ellipsoid': 'sum inside an ellipsoid in Q minus a shell round it; shown: the box of the same radii',
            'shape': 'sum inside the ellipsoid of the spot (3 widths; along A3 at least 4.5 and 2.5 steps) minus the mean '
                     'of the shell to 4.5',
            'gaussian': 'volume of a tilted 3D Gaussian on a flat background fitted out to 4.5 widths (of the region of '
                        'shape)'}

    def _drawAnatomy(self, ax, result, fallback, colour, alone=True):
        """Draw how one result was arrived at, and return the lines that say
        it: the points that count as peak and those that count as background,
        the line that was subtracted, and what was summed (shaded) or the
        curve that was fitted (black). The curve is the one the integration
        used, pixel for pixel; for the ellipsoid, which does not work on a
        rocking curve, it is that of the box of the same radii."""
        method = result.get('method', '')
        curve = result.get('curve')
        if curve is not None and curve.get('kind') == 'ellipsoid':
            return self._drawSpot(ax, result, colour)       # (ZEBRA) shape, 3D Gaussian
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
            if flatPanel.CYLINDER or a3.min() <= middle + side * half <= a3.max():     # (ZEBRA) not beyond the scan
                ax.axvline(middle + side * half, color=colour, ls=':', lw=0.7)
        ax.axvline(predicted, color=colour, ls='--', lw=0.6)
        says = ['%s: %s' % (method, self.WHAT.get(method, ''))] + self._searchWords(result)
        sides = result.get('backgroundSteps')            # (ZEBRA) profile and intArea, the window wider than the scan
        if result.get('backgroundFrom') == 'fit':
            says.append('background: the line of the fit, on %d steps left and %d right beyond %g widths\n'
                        '(the window is wider than the scan)' % (sides[0], sides[1], Integration.SIDE_WIDTHS))
        if result.get('noBackground'):
            if sides is not None:
                says.append('no background: the window is wider than the scan, and the fit has %d steps left and\n'
                            '%d right beyond %g widths (%d needed on each side), so no intensity'
                            % (sides[0], sides[1], Integration.SIDE_WIDTHS, Integration.SIDE_STEPS))
            else:
                says.append('no background: the window is wider than the scan, so no intensity')
        if result.get('noneLocated'):                   # (ZEBRA) adaptive
            says.append('full box: no reflection located in the files integrated together (no peak fitted with I/sigma\n'
                        'above 10), so no width to set the window by%s'
                        % ('; the window of the reference is not used' if result.get('referenceNotUsed') else ''))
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
        if method == 'profile' and result.get('badFit') and result.get('pValue') is not None \
                and result['pValue'] < Integration.BAD_FIT_P:
            says.append('badFit: chi2 %.1f, p %.2g below %g: the counts reject a Gaussian (see the black curve\n'
                        'against the points); its area leaves out the tails, and its error is that of the counts,\n'
                        'not scaled up. intArea sums the points.'
                        % (result['chi2'], result['pValue'], Integration.BAD_FIT_P))
        return '\n'.join(says)

    @staticmethod
    def _searchWords(result):
        """(ZEBRA) What the peak search did, in a line; nothing on DMC."""
        if result.get('twoPeaks'):
            return ['peak search: two peaks in the window, integrated at the prediction']
        if result.get('peakNotFound'):
            return ['peak search: no peak above I/sigma %g, integrated at the prediction' % Integration.SEARCH_SIGNIFICANCE]
        if result.get('shift') is not None:
            return ['peak search: centred %+.2f deg, %+.1f rows, %+.1f columns from the prediction%s'
                    % (tuple(result['shift']) + ('' if result.get('moved') else ' (within a width)',))]
        return []

    def _drawSpot(self, ax, result, colour):
        """(ZEBRA) How a result of 'shape' or 'gaussian' was arrived at: step by step the sum over the pixels of the step
        inside the ellipsoid (points), the background there, the mean of the shell times those pixels (dashed), what was
        summed above it (shaded), and for 'gaussian' the fitted model over the same pixels (black)."""
        curve, method = result['curve'], result.get('method', '')
        a3, used = np.asarray(curve['a3'], dtype=float), np.asarray(curve['used'], dtype=float)
        y, sigma = np.asarray(curve['y']) * self.scale, np.asarray(curve['sigma']) * self.scale
        have = used > 0
        level = curve['background'] * used * self.scale
        label = os.path.basename(str(result.get('file', ''))) or method
        ax.errorbar(a3[have], y[have], yerr=sigma[have], fmt='o', ms=4.5, mfc='white', color=colour, elinewidth=0.7,
                    capsize=1.5, label=label + ': inside the ellipsoid', zorder=4)
        ax.plot(a3[have], y[have], '-', color=colour, lw=0.6, alpha=0.5, zorder=2)
        if np.isfinite(curve['background']):
            ax.plot(a3[have], level[have], '--', color='0.3', lw=0.9, label='background (mean of the shell)', zorder=3)
            ax.fill_between(a3, level, np.where(have, y, np.nan), where=have, color=colour, alpha=0.22, label='summed',
                            zorder=1)
        if curve.get('model') is not None:
            ax.plot(a3[have], np.asarray(curve['model'])[have] * self.scale, '-', color='k', lw=1.1, label='fitted', zorder=5)
        for side in (-1.0, 1.0):
            ax.axvline(curve['centre'] + side * curve['half'], color=colour, ls=':', lw=0.7)
        ax.axvline(curve['predicted'], color=colour, ls='--', lw=0.6)
        says = ['%s: %s' % (method, self.WHAT.get(method, ''))] + self._searchWords(result)
        good = np.isfinite(result['sigma']) and result['sigma'] > 0
        says.append('I = %.5g +- %.2g%s' % (result['intensity'], result['sigma'],
                                            '   (I/sigma %.1f)' % (result['intensity'] / result['sigma']) if good else ''))
        source = {'own': 'its own', 'neighbours': 'of the strong ones round it', 'radii': 'the ellipsoid of the radii (no strong one)'}
        widths = np.sqrt(np.diag(np.asarray(result['covariance'], dtype=float)))
        says.append('shape %s: widths %.3f deg, %.1f rows, %.1f columns' % (source.get(result.get('shapeFrom'), '?'), *widths))
        if result.get('a3Widened'):     # (ZEBRA)
            says.append('A3 %.3f +- %.3f deg (widened along A3 to at least %g steps and %g widths of the spot); %d pixel-steps '
                        'summed' % (curve['centre'], curve['half'], Integration.SHAPE_A3_STEPS, Integration.SHAPE_A3_SIGMAS,
                                    result.get('count', 0)))
        else:
            says.append('A3 %.3f +- %.3f deg (3 widths); %d pixel-steps summed' % (curve['centre'], curve['half'], result.get('count', 0)))
        if result.get('completeness'):
            says.append('divided by %.3f, the share of a Gaussian of this shape the sum holds' % result['completeness'])
        if result.get('chi2') is not None:
            says.append('fit: chi2 %.2f' % result['chi2'])
        if result.get('background') is not None and np.isfinite(result['background']):
            says.append('background %.3g per pixel and step' % result['background'])
        extra = Integration.flags(result)
        if extra:
            says.append('flags: ' + ', '.join(extra))
        if result.get('noBackground'):
            says.append('no background: the shell holds no pixel that can be used, so no intensity')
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
                each = {}
                for method in self.methods:
                    each[method] = []
                    for result in Integration.integrate(ds, self.ub, getattr(self, 'hkls', [row['hkl']]),
                                                        method=method, shell=self.shell.value(),
                                                        centring=self.main.ubTab.centring.currentText(),
                                                        stitch=False, **self.region):
                        if Integration._key(result['hkl']) != wanted:
                            continue
                        value, sigma = result['intensity'] * self.scale, result['sigma'] * self.scale
                        each[method].append(dict(result, intensity=value, sigma=sigma))
                        good = np.isfinite(sigma) and sigma > 0
                        lines.append('  %-10s  %-24s %10.5g  %9.2g  %8s   %s' % (
                            method, os.path.basename(str(result.get('file', '')))[:24], value, sigma,
                            '%.1f' % (value / sigma) if good else '-',
                            ', '.join(Integration.flags(result) + (['narrowed'] if result.get('narrowed') else [])) or '-'))
        except Exception:
            reportException(self, 'Comparing the methods')
            return
        self.report.setPlainText(self.report.toPlainText().split('\n\nevery method on (')[0] + '\n' + '\n'.join(lines))
        # and in the tab 'compare methods', which is shown
        chosen = self.method()
        if each.get(chosen):
            self._fillCompare(each, chosen)
            self.reportTabs.setCurrentWidget(self.comparePage)

    def openByHand(self):
        """The pop-up of the selected reflection: the button "this reflection..." and a right-click on a row."""
        row = self._selected()
        if row is None or not self.results or self.main.ds is None:
            errorBox(self, APP_NAME, 'Integrate, and select a reflection in the table, first.')
            return
        if self.byHandDialog is not None:
            self.byHandDialog.close()
        try:
            self.byHandDialog = ByHandDialog(self, row)
        except Exception:
            reportException(self, 'Setting a reflection by hand')
            return
        self.byHandDialog.show()
        self.byHandDialog.raise_()

    def _rightClick(self, place):
        index = self.table.rowAt(place.y())
        if index >= 0:
            self.table.selectRow(index)
            self.openByHand()

    def clearByHand(self):
        if self.byHand:
            self.byHand = {}
            if self.results:
                self.integrate()

    def _selectKey(self, key):
        match = [i for i in range(self.table.rowCount())
                 if Integration._key(self.rows[self.table.item(i, 0).data(QtCore.Qt.UserRole)]['hkl']) == key]
        if match:
            self.table.selectRow(match[0])

    def _byHandText(self):
        """What is set by hand, for the report: the reflections and what is set for each."""
        if not self.byHand:
            return ''
        return '   (%s)' % '; '.join('(%s) %s' % (' '.join('%g' % v for v in key), ', '.join(sorted(entry)))
                                     for key, entry in sorted(self.byHand.items()))

    def _plotSeries(self, row):
        """Left: the rocking curves of the selected reflection in every file,
        coloured along the series. Right: what was asked for against the
        temperature or field, for the method of the table or for all."""
        from matplotlib import cm
        figure = self.canvas.figure
        left, right = figure.add_subplot(121), figure.add_subplot(122)
        self._clickAxes[left] = ('a3', None)
        values = [result['x'] for result, _a, _p, _s, _w in self.curves]
        finite = [v for v in values if np.isfinite(v)]
        low, high = (min(finite), max(finite)) if finite else (0.0, 1.0)
        along = self.along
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
        self.main.showTab(viewerTab)

    def export(self):
        if not self.rows:
            errorBox(self, APP_NAME, 'Nothing to export -- integrate first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export integrated intensities', 'integrated.int',
            'FullProf (*.int);;Text table (*.txt *.dat)')
        if path:
            self.exportTo(path)

    def _provenance(self, **settings):
        """What the results were made from, as JSON for the header of an export: the files, wavelength, cell, UB,
        height and zero, and on ZEBRA the panel calibration (MainWindow.provenance), the counts per monitor N the values
        were multiplied by when they were integrated, the method and the region."""
        # the hkl keys of what was set by hand as text: JSON keys are strings
        info = dict(self.region, **dict((name, dict(('%g %g %g' % k, v) for k, v in self.region[name].items()))
                                        for name in ('a3Widths', 'centres', 'byHand') if self.region.get(name)))
        info.update(method=self.results[0]['method'], intensityPerMonitor=self.scale)
        info.update(settings)
        return json.dumps(self.main.provenance(**info), indent=1)

    def exportTo(self, path):
        """A FullProf .int if the name ends so, the text table otherwise."""
        skip = self.skipBox.isChecked()
        name = os.path.basename(path)
        if self.isSeries and path.lower().endswith('.int'):
            errorBox(self, APP_NAME, 'A series cannot go into a FullProf .int file: such a file holds one set of '
                     'intensities, and a series has one for every value.\n\nExport the series as a text table '
                     '(.txt), or export one value at a time: load the files of that value only, integrate them, '
                     'and export to .int.')
            return
        try:
            if self.isSeries and not path.lower().endswith('.int'):
                # two shapes: a line per reflection and file, and a line per
                # file with a pair of columns per reflection, for plotting
                header = self._provenance(series=self.along)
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
                written = Integration.writeTable(path, self.rows, skipFlagged=skip,      # (ZEBRA) the status first
                                                 header=self._provenance() if flatPanel.CYLINDER else
                                                 flatPanel.integrationStatus(flatPanel.NOTE) + '\n' + self._provenance())
                lines = ['exported %s: %d of %d rows' % (name, written, len(self.rows))]
            else:
                ds = self.main.ds
                wavelength = float(ds[0].wavelength)
                sample = self.main.sampleTab
                # (ZEBRA) no height and no 2theta zero: the panel calibration is in the status that comes first
                title = ('DMCpy %s integration, counts per monitor of %g, %sUB %s; files %s' % (
                    self.results[0]['method'], self.scale,
                    'height %+.2f mm, 2theta zero %+.3f deg, ' % (1e3 * float(ds[0].sampleOffsetZ), float(ds[0].twoThetaOffset))
                    if flatPanel.CYLINDER else '',
                    sample.ubSource or ('applied' if sample.ubApplied else 'none applied'),
                    ', '.join(os.path.basename(df.fileName) for df in ds)))
                if not flatPanel.CYLINDER:
                    title = '%s; %s' % (flatPanel.integrationStatus(flatPanel.NOTE), title)     # (ZEBRA)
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
        if self.region.get('byHand'):
            lines.append('set by hand: %s' % ', '.join('(%s)' % ' '.join('%g' % v for v in key)
                                                       for key in sorted(self.region['byHand'])))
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
        #: the Ki of the last compute: the file's, or the one of the typed wavelength
        self.Ki = None
        self.typed = False
        self.nominal = False
        self.used = {}
        self.wavelengthUsed = 0.0
        self.wavelengthSource = 'from the file'
        #: cell, p1, p2 follow the Sample tab until something is typed here
        self.follow = True
        self._filling = False
        self._snapshot = None
        self._wasStale = False
        self._ringCache = None
        self._build()

    def _build(self):
        outer = QtWidgets.QHBoxLayout(self)

        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox('orientation')
        grid = QtWidgets.QGridLayout(box)
        self.orientCombo = noWheel(QtWidgets.QComboBox())
        self.orientCombo.addItems(['UB of the data', 'cell and projection vectors'])
        self.orientCombo.setToolTip(
            'UB of the data: the loaded files, with the UB of the Sample tab (without one: its\n'
            'cell and plane, as a nominal orientation).\n\n'
            'cell and projection vectors: the cell, p1 and p2 typed below.  No files are needed;\n'
            'with files the detector range and radius are theirs.  Nothing is marked as measured\n'
            'and no region can be sent.')
        grid.addWidget(pair('orientation from', self.orientCombo), 0, 0)
        self.typedBox = QtWidgets.QWidget()
        typed = QtWidgets.QGridLayout(self.typedBox)
        typed.setContentsMargins(0, 0, 0, 0)
        self.cellEdits = []
        defaults = [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]
        for i, name in enumerate(['a (AA)', 'b (AA)', 'c (AA)', 'alpha (deg)', 'beta (deg)', 'gamma (deg)']):
            w = noWheel(spin(defaults[i], 0.0001, 10000.0, 0.01, 4, 90))
            self.cellEdits.append(w)
            typed.addWidget(pair(name, w), i // 3, i % 3)
        self.p1Edit = QtWidgets.QLineEdit('')
        self.p2Edit = QtWidgets.QLineEdit('')
        for edit, example in ((self.p1Edit, '1 1 0'), (self.p2Edit, '0 0 1')):
            edit.setPlaceholderText('e.g. %s' % example)
        typed.addWidget(pair('p1 (HKL)', self.p1Edit), 2, 0, 1, 2)
        typed.addWidget(pair('p2 (HKL)', self.p2Edit), 2, 2)
        self.fromSampleButton = QtWidgets.QPushButton('from the Sample tab')
        self.fromSampleButton.setToolTip('Fill the cell, p1 and p2 from the Sample tab (p1 and p2 there, or\n'
                                         'else the two reflections) and follow it again.  With files loaded it\n'
                                         'also clears a typed wavelength.')
        self.fromSampleButton.clicked.connect(self._fromSampleTab)
        typed.addWidget(self.fromSampleButton, 3, 0)
        self.a3Shift = noWheel(spin(0.0, -720.0, 720.0, 1.0, 2, 90))
        self.a3Shift.setToolTip('Added to every A3 of the list.  Without it p1 is perpendicular to the beam at\n'
                                'A3 = 0 (it reflects at shift - theta), so the zero is arbitrary.  To match the\n'
                                'instrument, add to the shift the difference between the A3 where a reflection was\n'
                                'found and the A3 in the list.  p1 x p2 is taken to point up (use -p2 if it points down).')
        typed.addWidget(pair('A3 shift (deg)', self.a3Shift), 3, 1, 1, 2)
        self.sourceLabel = label('from the Sample tab')
        typed.addWidget(self.sourceLabel, 4, 0, 1, 3)
        for w in self.cellEdits:
            w.valueChanged.connect(self._typedHere)
        for w in (self.p1Edit, self.p2Edit):
            w.textChanged.connect(self._typedHere)
        grid.addWidget(self.typedBox, 1, 0)
        self.wavelengthEdit = QtWidgets.QLineEdit('')
        self.wavelengthEdit.setPlaceholderText('type it')
        self.wavelengthEdit.setFixedWidth(90)
        self.wavelengthEdit.setToolTip('Empty: the wavelength of the first loaded file.  Typed: used instead of the\n'
                                       'file\'s everywhere in the planner (search, map, drag, report), in both\n'
                                       'orientation modes.  With no usable file it must be typed.')
        grid.addWidget(pair('wavelength (AA)', self.wavelengthEdit), 2, 0)
        for w in self.cellEdits + [self.a3Shift]:
            w.valueChanged.connect(self._boxesChanged)
        for w in (self.p1Edit, self.p2Edit, self.wavelengthEdit):
            w.textChanged.connect(self._boxesChanged)
        self.orientCombo.currentIndexChanged.connect(self._orientChanged)
        self._orientChanged()
        side.addWidget(box)

        box = QtWidgets.QGroupBox('A3 range to measure')
        grid = QtWidgets.QGridLayout(box)
        rangeTip = ('The A3 range you want to know about.  Everything the map\n'
                    'and the list below call "measured" is what this range\n'
                    'brings into reflection.\n\n'
                    'A3 is periodic, so a range that runs backwards is read as\n'
                    'wrapping through 360 -- 300 to 60 means 300..420.\n\n'
                    'On the plot, drag an end of the range to move it, or drag\n'
                    'inside the range to move the whole of it.')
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
        self.alRings = QtWidgets.QCheckBox('Al rings')
        self.cuRings = QtWidgets.QCheckBox('Cu rings')
        for ringBox, metal in ((self.alRings, 'aluminium'), (self.cuRings, 'copper')):
            ringBox.setToolTip('Draw the powder lines of %s (UB.powderRings) inside the reachable |Q|: as\n'
                           'dashed circles on the map, as lines where |Q| is an axis.  The report lists them\n'
                           'and marks the reflections within %g 1/AA of a line.' % (metal, RING_TOLERANCE))
        grid.addWidget(self.shadeBox, 4, 0, 1, 2)
        grid.addWidget(self.alRings, 5, 0)
        grid.addWidget(self.cuRings, 5, 1)
        side.addWidget(box)
        for w in (self.viewCombo,):
            w.currentIndexChanged.connect(self._replot)
        for w in (self.labelBox, self.ringBox, self.shadeBox, self.showMeasured, self.alRings, self.cuRings):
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
        # wider, and the report lower, by default
        scroll = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        scroll.addWidget(controls)
        scroll.addWidget(self.report)
        scroll.setSizes([660, 180])
        scroll.setMinimumWidth(340)
        self.sideSplit = scroll

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(scroll)
        self.canvas = Canvas(self, 8.0, 5.0)
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([760, 900])
        self.planSplit = split
        outer.addWidget(split)
        self._dragFrom = None
        self._grab = None
        self.canvas.canvas.mpl_connect('button_press_event', self._pressed)
        self.canvas.canvas.mpl_connect('motion_notify_event', self._moved)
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
        self.Ki = None
        self.typed = False
        self._ringCache, self._snapshot, self._wasStale = None, None, False
        self.report.setPlainText('')
        self.canvas.clear()
        self.canvas.draw()
        self._wavelengthHint()

    def usableFile(self):
        """The first file when it is a single-crystal scan (what compute and _computeTyped accept), else None."""
        ds = getattr(self.main, 'ds', None)
        if ds is None:
            return None
        df = ds[0]
        return df if str(getattr(df, 'fileType', '')).lower() == 'singlecrystal' else None

    def _wavelengthHint(self):
        text = 'type it'
        df = self.usableFile()
        if df is not None:
            try:
                text = '%.4f from the file' % float(df.wavelength)
            except Exception:
                pass
        self.wavelengthEdit.setPlaceholderText(text)
        metrics = self.wavelengthEdit.fontMetrics()
        advance = metrics.horizontalAdvance(text) if hasattr(metrics, 'horizontalAdvance') else metrics.width(text)
        self.wavelengthEdit.setFixedWidth(max(90, advance + 24))

    def _orientChanged(self, *_args):
        self.typedBox.setEnabled(self.orientCombo.currentIndex() == 1)
        if self.orientCombo.currentIndex() == 1 and self.follow and hasattr(self.main, 'sampleTab'):
            self._fill()

    def _setFollow(self, on):
        self.follow = bool(on)
        self.sourceLabel.setText('from the Sample tab' if self.follow else 'typed here')

    def _typedHere(self, *_args):
        if not self._filling:
            self._setFollow(False)

    def _boxState(self):
        return (tuple(w.value() for w in self.cellEdits), self.p1Edit.text(), self.p2Edit.text(),
                self.a3Shift.value(), self.wavelengthEdit.text().strip())

    def isStale(self):
        """Typed mode only: have the boxes changed since Compute?"""
        return bool(self.typed and self._snapshot is not None and self._boxState() != self._snapshot)

    def _boxesChanged(self, *_args):
        if not self.typed:
            return
        stale = self.isStale()
        if stale != self._wasStale:
            self._wasStale = stale
            if self.reflections:
                self._report([])
            if stale:
                self.statusMessage.emit('the boxes changed since Compute: the map and the list show the old values')

    def sampleChanged(self, *_args):
        if self.follow:
            self._fill()

    def _fill(self):
        """Cell, p1 and p2 from the Sample tab; filling is not typing."""
        tab = self.main.sampleTab
        self._filling = True
        try:
            for w, v in zip(self.cellEdits, tab.unitCell()):
                w.setValue(float(v))
            p1, p2 = self._sampleVectors()
            self.p1Edit.setText(p1)
            self.p2Edit.setText(p2)
        finally:
            self._filling = False

    def _sampleVectors(self):
        """p1 and p2 as text: the Sample tab's boxes, else the vectors in use there, else HKL1 and HKL2."""
        tab = self.main.sampleTab
        use = tab.projectionInUse()
        out = []
        for i, (box, hkl) in enumerate(((tab.p1Edit, tab.hkl1Edit), (tab.p2Edit, tab.hkl2Edit))):
            if box.text().strip():
                out.append(box.text().strip())
            elif use is not None:
                out.append(' '.join('%g' % round(float(v), 4) for v in use[i]))
            else:
                out.append(hkl.text().strip())
        return out

    def _fromSampleTab(self):
        self._setFollow(True)
        self._fill()
        if self.usableFile() is not None:
            self.wavelengthEdit.clear()

    def _search(self, sample, twoTheta, Ki, radius, branch, limit=False, height=0.0):
        """(qMin, qMax, hklMax, reflections), or None after saying why not. Sets nothing. `height`: of the sample (m)."""
        try:
            with Busy(self.main, 'computing reachable reflections'):
                qMin, qMax = dmccore.qRange(twoTheta, Ki)
                # the search range follows from the shell and the cell, so
                # every reflection that can be reached is found and none of
                # reciprocal space is swept pointlessly
                hklMax = dmccore.hklBounds(sample, qMax)
                count = float(np.prod([2.0 * b + 1.0 for b in hklMax]))
                if limit and count > MAX_INDICES:
                    errorBox(self, APP_NAME, 'The search would run over %.0f indices (HKL up to +-%d, +-%d, +-%d), '
                             'more than %d: is the wavelength or the cell mistyped?'
                             % ((count,) + tuple(hklMax) + (MAX_INDICES,)))
                    return None
                reflections = dmccore.reachableReflections(
                    sample, Ki, qMin, qMax, radius=radius,
                    hklMax=hklMax, a3Branch=branch, height=height)
                # what the lattice forbids is left out, by the centring of the UB tab
                allowed = UB.CENTRING[self.main.ubTab.centring.currentText()]
                reflections = [r for r in reflections
                               if allowed(int(round(r['H'])), int(round(r['K'])), int(round(r['L'])))]
        except Exception:
            reportException(self, 'Planning')
            return None
        return qMin, qMax, hklMax, reflections

    def _typedWavelength(self):
        """(True, the number or None for an empty box), or (False, None) after an error box."""
        text = self.wavelengthEdit.text().strip()
        if not text:
            return True, None
        try:
            value = float(text)
        except ValueError:
            value = float('nan')
        if np.isfinite(value) and value > 0.0 and np.isfinite(2.0 * np.pi / value):
            return True, value
        errorBox(self, APP_NAME, 'The wavelength must be a positive number in AA, or empty to take the '
                 'file\'s.\n\nGot "%s".' % text)
        return False, None

    def _computeTyped(self):
        """The planner from the cell, p1 and p2 typed here: with no usable file, or with the
        detector range and radius of the first file; the wavelength typed, or the file's.
        Nothing of the tab is changed unless every step succeeds."""
        ds = self.main.ds
        cell = [w.value() for w in self.cellEdits]
        ok, typedWavelength = self._typedWavelength()
        if not ok:
            self.reset()
            return
        try:
            p1, p2 = parseVector(self.p1Edit.text()), parseVector(self.p2Edit.text())
            problem = projectionProblem(cell, p1, p2)
            if problem:
                raise ValueError(problem)
        except ValueError as exc:
            errorBox(self, APP_NAME, 'The scattering plane cannot be taken from the cell and p1, p2 of the '
                     'planner:\n\n%s' % exc)
            self.reset()
            return
        df = ds[0] if ds is not None else None
        usable = self.usableFile() is not None
        note = '' if df is None or usable else (
            '%s is a %s file: it is ignored here, as if no file were loaded.'
            % (os.path.basename(df.fileName), getattr(df, 'fileType', 'unknown')))
        if typedWavelength is not None:
            wavelength, Ki, source = typedWavelength, 2.0 * np.pi / typedWavelength, 'typed'
        elif usable:
            wavelength, Ki, source = float(df.wavelength), df.Ki, 'from the file'
        else:
            errorBox(self, APP_NAME, 'There is no usable file: type the wavelength (AA).' + ('\n\n' + note if note else ''))
            self.reset()
            return
        if usable:
            twoTheta, radius = df.twoTheta, df.radius
        else:
            twoTheta, radius = dmccore.defaultTwoTheta(), dmccore.DEFAULT_RADIUS
        try:
            from DMCpyZEBRA import Sample
            template = df.sample if usable else Sample.Sample(*cell, projectionVector1=[1, 0, 0],
                                                              projectionVector2=[0, 1, 0])
            sample = nominalSample(template, cell, p1, p2, a3Shift=self.a3Shift.value())
        except Exception as exc:
            errorBox(self, APP_NAME, 'The scattering plane cannot be taken from the cell and p1, p2 of the '
                     'planner:\n\n%s' % exc)
            self.reset()
            return
        branch = self.a3Start.value()
        height = float(df.sampleOffsetZ) if usable else 1e-3 * self.main.sampleTab.height.value()
        found = self._search(sample, twoTheta, Ki, radius, branch, limit=True, height=height)
        if found is None:
            self.reset()
            return
        self.qMin, self.qMax, self.hklMax, self.reflections = found
        self._ringCache = None
        self.typed, self.nominal = True, True
        self.nominalPlane = (shortest(p1), shortest(p2))
        self.Ki, self.branch = Ki, branch
        self.wavelengthUsed, self.wavelengthSource = wavelength, source
        self.df = df if usable else None
        self.used = {'cell': cell, 'p1': p1, 'p2': p2, 'shift': self.a3Shift.value(),
                     'detector': detectorText(twoTheta, radius, usable), 'note': note}
        self._snapshot, self._wasStale = self._boxState(), False
        self._report([])
        self._plot([])
        self.statusMessage.emit(
            '%s; typed orientation, plane of (%g %g %g) and (%g %g %g), wavelength %.4f AA (%s), '
            'A3 shift %g deg' % ((self._countText(),) + tuple(self.nominalPlane[0]) + tuple(self.nominalPlane[1])
                                 + (wavelength, source, self.used['shift'])))

    def compute(self):
        if self.orientCombo.currentIndex() == 1:
            self._computeTyped()
            return
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            self.reset()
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
        ok, typedWavelength = self._typedWavelength()
        if not ok:
            self.reset()
            return
        if typedWavelength is not None:
            wavelength, Ki, source = typedWavelength, 2.0 * np.pi / typedWavelength, 'typed'
        else:
            wavelength, Ki, source = float(df.wavelength), df.Ki, 'from the file'
        # Which reflections a scan reaches is a question about the orientation.
        # Without a UB the planner still says what the scattering plane holds:
        # the cell of the Sample tab with the plane of its two directions
        # horizontal. The rotation about the vertical is then unknown, so the
        # A3 values are relative to the first direction and nothing is marked
        # as measured.
        sample = df.sample
        nominal = not self.main.sampleTab.ubApplied
        plane = None
        if nominal:
            tab = self.main.sampleTab
            try:
                use = tab.projectionInUse()
                p1 = parseVector(tab.p1Edit.text() if tab.p1Edit.text().strip()
                                 else ' '.join('%r' % float(v) for v in use[0]) if use is not None else tab.hkl1Edit.text())
                p2 = parseVector(tab.p2Edit.text() if tab.p2Edit.text().strip()
                                 else ' '.join('%r' % float(v) for v in use[1]) if use is not None else tab.hkl2Edit.text())
                sample = nominalSample(df.sample, tab.unitCell(), p1, p2)
            except Exception as exc:
                errorBox(self, APP_NAME, 'No UB has been applied, and the scattering plane cannot be '
                         'taken from the Sample tab either:\n\n%s\n\nGive the cell and two directions '
                         'in the plane there (HKL1 and HKL2, or the projection vectors).' % exc)
                self.reset()
                return
            plane = (shortest(p1), shortest(p2))
        segments = [] if nominal or source == 'typed' else self.measuredSegments()
        branch = min(s[0] for s in segments) if segments else self.a3Start.value()
        # limited in every mode, the file's wavelength too: a wrong cell or UB
        # can ask for millions of indices as a mistyped wavelength can
        found = self._search(sample, df.twoTheta, Ki, df.radius, branch, limit=True,
                             height=float(df.sampleOffsetZ))
        if found is None:
            self.reset()
            return
        self.qMin, self.qMax, self.hklMax, self.reflections = found
        self._ringCache = None
        self.typed, self.nominal = False, nominal
        self._snapshot, self._wasStale = None, False
        if nominal:
            self.nominalPlane = plane
        self.branch, self.df, self.Ki = branch, df, Ki
        self.wavelengthUsed, self.wavelengthSource = wavelength, source
        self.used = {'detector': detectorText(df.twoTheta, df.radius, True), 'note': '',
                     'fileWavelength': float(df.wavelength)}
        self._report(segments)
        self._plot(segments)
        if source == 'typed':
            self.statusMessage.emit('%s; WAVELENGTH TYPED: %g AA, the files have %g AA; '
                                    'nothing is marked as measured' % (self._countText(), wavelength, float(df.wavelength)))
        elif self.nominal:
            self.statusMessage.emit(
                '%s; NO UB: plane of (%g %g %g) and (%g %g %g) from the Sample tab, '
                'A3 relative to the first' % ((self._countText(),) + tuple(self.nominalPlane[0])
                                               + tuple(self.nominalPlane[1])))
        else:
            self.statusMessage.emit(self._countText())

    def _countText(self):
        """'N reachable reflections'; (ZEBRA) the whole layer of the shell, and how many of it the lit panel reaches where the arm stands."""
        if not any('reached' in r for r in self.reflections):
            return '%d reachable reflections' % len(self.reflections)
        return '%d reflections in the layer, %d reached by the panel' % (len(self.reflections), sum(r['reached'] for r in self.reflections))

    def ringLines(self):
        """[(metal, hkl, |Q|, colour)] of the ticked metals inside the reachable |Q|, nearest first."""
        return self._ringData()[0]

    def _ringData(self):
        """(lines, {HKL: 'Al 111, ...'}), worked out once per Compute and per tick, not per A3 step."""
        key = (self.alRings.isChecked(), self.cuRings.isChecked())
        if self._ringCache is not None and self._ringCache[0] == key:
            return self._ringCache[1], self._ringCache[2]
        out, marks = [], {}
        if self.Ki is not None:
            for tick, metal, short, colour in ((self.alRings, 'aluminium', 'Al', 'tab:purple'),
                                               (self.cuRings, 'copper', 'Cu', 'tab:brown')):
                if tick.isChecked():
                    out += [(short, hkl, q, colour) for _n, hkl, q in UB.powderRings([metal], maxQ=self.qMax)
                            if q >= self.qMin]
            out.sort(key=lambda row: row[2])
            if out and self.reflections:
                qs = np.array([r['q'] for r in self.reflections])
                names = {}
                for line in out:
                    for i in np.nonzero(np.abs(qs - line[2]) <= RING_TOLERANCE)[0]:
                        names.setdefault(int(i), []).append(self.ringName(line))
                marks = {(self.reflections[i]['H'], self.reflections[i]['K'], self.reflections[i]['L']): ', '.join(n)
                         for i, n in names.items()}
        self._ringCache = (key, out, marks)
        return out, marks

    @staticmethod
    def ringName(line):
        hkl = line[1]
        return '%s %s' % (line[0], ''.join('%d' % v for v in hkl) if max(hkl) < 10 else ' '.join('%d' % v for v in hkl))

    def _twoTheta(self, q):
        return float(np.degrees(2.0 * np.arcsin(min(1.0, q / (2.0 * self.Ki)))))

    def _drawRings(self, ax, onMap, taken=()):
        """taken: (x, y, text) of the labels already on the map; a ring label goes where it touches none of them."""
        boxes = []
        if onMap:
            span = abs(np.diff(ax.get_xlim())[0])
            boxes = [(x, y, 0.011 * span * len(t) + 0.01 * span, 0.025 * span) for x, y, t in taken]
        for i, line in enumerate(self.ringLines()):
            q, colour, name = line[2], line[3], self.ringName(line)
            if onMap:
                theta = np.linspace(0, 2 * np.pi, 361)
                ax.plot(q * np.cos(theta), q * np.sin(theta), '--', color=colour, lw=0.6, zorder=1)
                w, h = 0.011 * span * len(name), 0.025 * span
                best = None
                for deg in range(2, 360, 2):
                    x, y = q * np.cos(np.radians(deg)), q * np.sin(np.radians(deg))
                    touches = sum(1 for bx, by, bw, bh in boxes
                                  if x < bx + bw + 0.1 * w and bx < x + w + 0.1 * w and y < by + bh and by < y + h)
                    score = (touches, 0 if 0 < deg < 90 else 1, deg)
                    if best is None or score < best[0]:
                        best = (score, x, y)
                _s, x, y = best
                boxes.append((x, y, w, h))
                ax.annotate(name, (x, y), xytext=(1, 1), textcoords='offset points', fontsize=5.5, color=colour,
                            ha='left', va='bottom', clip_on=True)
            else:
                ax.axhline(q, ls='--', color=colour, lw=0.6, zorder=1)
                ax.annotate(name, (1.0, q), xycoords=('axes fraction', 'data'), fontsize=6, color=colour,
                            ha='right', va='bottom')

    def _report(self, segments):
        """What the requested A3 range measures, listed in the order it is met."""
        requested = self.requestedSegments()
        tol = self.planeTol.value()
        pool = (dmccore.inPlane(self.reflections, tol)
                if self.viewCombo.currentText().startswith('reciprocal')
                else self.reflections)
        measured = [r for r in pool
                    if r.get('reached', True) and any(lo <= r['A3'] <= hi for lo, hi in requested)]    # (ZEBRA) reached: _layerOnPanel
        loadedSet = set()
        for r in pool:
            if r.get('reached', True) and any(lo <= r['A3'] <= hi
                                              for lo, hi in dmccore.mergeSegments(segments)):
                loadedSet.add((r['H'], r['K'], r['L']))

        lines = []
        used = self.used
        if self.isStale():
            lines += ['*** the boxes changed since Compute: this is the result for the old values; press Compute ***', '']
        if not self.typed and self.wavelengthSource == 'typed':
            lines += ['WAVELENGTH TYPED: %g AA, the files have %g AA; nothing is marked as measured'
                      % (self.wavelengthUsed, used['fileWavelength'])]
        if self.typed:
            vector = lambda v: '(' + ' '.join('%g' % x for x in v) + ')'
            lines += ['*** TYPED ORIENTATION, not the crystal as mounted: nothing is marked as measured ***',
                      '*** and no region can be sent to the measurement                                   ***',
                      'cell          : ' + '  '.join('%g' % c for c in used['cell']),
                      'p1, p2        : %s and %s' % (vector(used['p1']), vector(used['p2'])),
                      'A3 shift      : %.2f deg, added to every A3 of the list.  Without it p1 is perpendicular to the beam' % used['shift'],
                      '                at A3 = 0 (it reflects at shift - theta), so the zero is arbitrary.  To match the',
                      '                instrument, add to the shift the difference between the A3 where a reflection was found and',
                      '                the A3 in the list.  p1 x p2 is taken to point up (use -p2 if it points down).', '']
        elif getattr(self, 'nominal', False):
            lines += ['*** NO UB APPLIED ***',
                      'This is not a plan for the crystal as it is mounted. It shows what the scattering',
                      'plane of (%g %g %g) and (%g %g %g) holds for the cell of the Sample tab.'
                      % (tuple(self.nominalPlane[0]) + tuple(self.nominalPlane[1])),
                      'A3 is counted from the first direction and means nothing on the instrument;',
                      'no region can be sent to the measurement from here.', '']
        lines += ['wavelength    : %.4f AA (%s)' % (self.wavelengthUsed, self.wavelengthSource),
                  'detector      : ' + used['detector'],
                  'reachable |Q| : %.4f .. %.4f 1/AA' % (self.qMin, self.qMax),
                 'A3 branch     : [%.1f, %.1f)' % (self.branch, self.branch + 360),
                 'HKL searched  : +-%d, +-%d, +-%d  (from the shell and cell)'
                 % self.hklMax,
                 'reflections   : ' + self._countText().replace(' reachable reflections', ' reachable')]
        if used.get('note'):
            lines.append('file          : ' + used['note'])
        if self.viewCombo.currentText().startswith('reciprocal'):
            lines.append('              : %d within %.3g 1/AA of the plane'
                         % (len(pool), tol))
        rings, marks = self._ringData()
        if rings:
            lines.append('powder lines  : %d (|Q|, 2theta; a reflection within %g 1/AA of one is marked)' % (len(rings), RING_TOLERANCE))
            for line in rings:
                lines.append('                %-8s |Q| %.4f 1/AA  2theta %.2f deg' % (self.ringName(line), line[2], self._twoTheta(line[2])))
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
                            ('' if (r['H'], r['K'], r['L']) in loadedSet else 'yes')
                            + ('  powder: ' + marks[(r['H'], r['K'], r['L'])] if (r['H'], r['K'], r['L']) in marks else '')))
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
        segments = [] if self.nominal or self.wavelengthSource == 'typed' else self.measuredSegments()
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
        if self.nominal:
            errorBox(self, APP_NAME, 'There is no UB, or this map is made from typed vectors: its A3 values are counted from an '
                     'arbitrary direction and are not angles of the instrument.\n\nApply a UB, compute again, and '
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

    #: how near an end of the A3 range (degrees of A3) a press takes that end rather than the whole range
    GRAB_END = 4.0

    def _a3At(self, event):
        """The A3 of the place under the mouse: the x of the A3 view, or the A3 that reaches the point of the map."""
        if event.inaxes is None or event.xdata is None or self.Ki is None:
            return None
        if not self.viewCombo.currentText().startswith('reciprocal'):
            return float(event.xdata)
        a3 = dmccore.a3OfPoint(event.xdata, event.ydata, self.Ki)[0]
        return float(a3) if np.isfinite(a3) else None

    def _pressed(self, event):
        if not self.dragButton.isChecked():
            # the A3 range is dragged on the plot: an end, or inside it the whole range
            if self.reflections and event.button == 1 and not self.canvas.toolbar.mode:
                a3 = self._a3At(event)
                if a3 is not None:
                    self._grab = self._grabOf(a3)
            return
        if self.Ki is None:
            return
        if event.inaxes is None or event.xdata is None:
            return
        self._dragFrom = (event.xdata, event.ydata)

    def _grabOf(self, a3):
        """What a press at this A3 takes: (part, A3 from, A3 to, A3 pressed, moved) or None outside the range."""
        start, stop = self.a3Start.value(), self.a3Stop.value()
        width = stop - start + (360.0 if stop < start else 0.0)

        def apart(a, b):
            return (a - b + 180.0) % 360.0 - 180.0
        ends = [(abs(apart(a3, start)), 'start'), (abs(apart(a3, start + width)), 'stop')]
        near, part = min(ends)
        if near > self.GRAB_END:
            part = 'whole' if (a3 - start) % 360.0 <= width else None
        return None if part is None else [part, start, stop, a3, 0.0]

    def _moved(self, event):
        if self._grab is None:
            return
        a3 = self._a3At(event)
        if a3 is None:
            return
        self._grab[4] += (a3 - self._grab[3] + 180.0) % 360.0 - 180.0      # A3 is periodic: summed step by step
        self._grab[3] = a3
        part, start, stop, _a, moved = self._grab
        for box, value, moves in ((self.a3Start, start, part in ('start', 'whole')),
                                  (self.a3Stop, stop, part in ('stop', 'whole'))):
            box.blockSignals(True)
            box.setValue(value + moved if moves else value)
            box.blockSignals(False)
        now = datetime.datetime.now()
        if (now - getattr(self, '_drawn', datetime.datetime.min)).total_seconds() > 0.08:
            self._drawn = now
            self._plot([] if self.nominal or self.wavelengthSource == 'typed' else self.measuredSegments())

    def _released(self, event):
        if self._grab is not None:
            self._moved(event)
            self._grab = None
            self._replot()
            return
        if not self.dragButton.isChecked() or self.Ki is None:
            return
        start = getattr(self, '_dragFrom', None)
        self._dragFrom = None
        if start is None or event.inaxes is None or event.xdata is None:
            return
        self.dragButton.setChecked(False)
        if not self.viewCombo.currentText().startswith('reciprocal'):
            self.statusMessage.emit('dragging works on the reciprocal space map')
            return
        a3a, qa = dmccore.a3OfPoint(start[0], start[1], self.Ki)
        a3b, qb = dmccore.a3OfPoint(event.xdata, event.ydata, self.Ki)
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
        return np.array([r.get('reached', True) and any(lo <= r['A3'] <= hi for lo, hi in merged)      # (ZEBRA) as _report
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
        planned = self._covered(refl, [] if self.nominal else self.plannedSegments())
        candidate = self._covered(refl, self.requestedSegments())

        # Two shadings, deliberately different colours: what has been measured
        # already, and what the plan would add.  Each is a spiral band rather
        # than an annular sector, because the Bragg angle turns the reachable
        # arc as the radius grows.
        def shade(segs, colour, alpha, name, style=None):
            first = True
            for lo, hi in segs:
                sx, sy = dmccore.sweptRegion(self.qMin, self.qMax,
                                             self.Ki, lo, hi)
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
            if self.main.regions and not self.nominal:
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
        if self.ringLines():
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            taken = []
            if self.labelBox.isChecked() and len(refl) <= 150:
                taken = [(x + 0.012 * abs(np.diff(xlim)[0]), y, '%d %d %d' % (r['H'], r['K'], r['L']))
                         for r, x, y in zip(refl, qx, qy)]
            self._drawRings(ax, True, taken)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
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
        self._drawRings(ax, False)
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
        self._stepButtons = stepButtons(self, self.fileCombo, grid, 1)
        self.sumBox = QtWidgets.QCheckBox('sum over A3')
        self.sumBox.setToolTip(
            'Add every A3 step together.  Good for seeing where the powder\n'
            'rings and the dead pixels are; useless for locating a peak in A3.')
        self.sumBox.toggled.connect(self._replot)
        grid.addWidget(self.sumBox, 2, 0, 1, 2)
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
                ('darker', 1.4, 'Push the top of the scale up: less of the picture is bright.'),
                ('brighter', 0.7, 'Pull the top of the scale down, bringing weak features up.')):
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
        split.setSizes([630, 1000])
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
        self._stepButtons()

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
        if flatPanel.CYLINDER:
            angles = ['twoTheta   : %.1f .. %.1f deg' % (np.min(df.twoTheta), np.max(df.twoTheta)),
                      'height     : %.3f .. %.3f m' % (np.min(df.pixelPosition[2]),
                                                       np.max(df.pixelPosition[2]))]
        else:       # (ZEBRA) twoTheta is minus gamma
            angles = ['gamma      : %.1f .. %.1f deg' % (-np.max(df.twoTheta), -np.min(df.twoTheta)),
                      'nu         : %.1f .. %.1f deg' % (np.min(df.nuPixel), np.max(df.nuPixel))]
        self.info.setPlainText('\n'.join([
            'shape      : %s' % (tuple(df.countShape),),
            'A3         : %.2f .. %.2f deg, %d steps' % (a3.min(), a3.max(), a3.size)] + angles + [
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
            image = np.where(df.mask, 0.0, df.intensity).sum(axis=0)
            image[df.mask.all(axis=0)] = np.nan
            title = 'summed over %d steps' % int((~df.frameMask).sum())
            if df.frameMask.any():
                title += ', %d left out' % int(df.frameMask.sum())
        else:
            # one step, not the whole scan divided by the normalization each time
            index = min(index, df.countShape[0] - 1)
            image = np.asarray(df.intensitySliced(index), dtype=float).reshape(df.countShape[1:])
            image = np.where(df.mask[index], np.nan, image)
            title = 'A3 = %.2f deg  (step %d)' % (a3[min(index, a3.size - 1)], index)
            if df.frameMask[index]:
                title += '  left out'
        self.a3Label.setText(title)

        self.canvas.clear()
        fig = self.canvas.figure
        ax = fig.add_subplot(111)
        # As a positive angle, as the interactive viewer shows it: the detector
        # of DMC is on the side of negative 2theta, and the sign says nothing here.
        twoTheta = np.abs(np.asarray(df.twoTheta, dtype=float))
        if flatPanel.CYLINDER:
            # twoTheta is (nZ, nTwoTheta) and varies a little down the detector, so
            # the mesh is built from it rather than from an extent. Upward is the
            # height of the pixel, pixelPosition[2] = -verticalPosition, as the
            # Interactive tab draws it.
            Y = np.asarray(df.pixelPosition, dtype=float)[2].reshape(twoTheta.shape)
            xlabel, ylabel = r'$2\theta$ (deg)', 'height (m)'
        else:
            # (ZEBRA) the flat panel as the Interactive tab has it, nu upward; what
            # runs along is gamma (twoTheta is minus gamma), not 2theta once the arm
            # is lifted: cos 2theta = cos gamma cos nu
            Y = np.asarray(df.nuPixel, dtype=float)
            xlabel, ylabel = 'gamma (deg)', 'nu (deg)'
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
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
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
        self.order = []              # the file of each entry of the list (a series sorts them)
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
        grid.addWidget(self.fileCombo, 0, 0, 1, 2)
        self._stepButtons = stepButtons(self, self.fileCombo, grid, 1)
        self.rebuildButton = QtWidgets.QPushButton('Rebuild')
        self.rebuildButton.setToolTip(
            'Throw the viewer away and build it again.  Needed after the data\n'
            'has been changed underneath it, for instance by subtracting a\n'
            'background.')
        self.rebuildButton.clicked.connect(self.rebuild)
        grid.addWidget(self.rebuildButton, 2, 0, 1, 2)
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
                ('darker', lambda: self._nudge(1.4),
                 'Push the top of the scale up: less of the picture is bright.'),
                ('brighter', lambda: self._nudge(0.7),
                 'Pull the top of the scale down, bringing weak features up.'),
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
        split.setSizes([630, 1000])
        outer.addWidget(split)

    # -- lifecycle ---------------------------------------------------------- #

    def setDataSet(self, ds, order=None, labels=None):
        """The files to view, in `order` (indices into ds, e.g. along a series) and with `labels` (default: file names)."""
        self.order = list(range(len(ds))) if order is None else list(order)
        self._building = True
        self.fileCombo.clear()
        for k, i in enumerate(self.order):
            self.fileCombo.addItem(os.path.basename(ds[i].fileName) if labels is None else labels[k])
        self._building = False
        self._wanted = self.order[0] if self.order else None
        self.discard()
        if len(ds):
            self.fileCombo.setCurrentIndex(0)
        self._stepButtons()
        if self.isVisible():
            self.rebuild()

    def _fileChanged(self, *args):
        if self._building:
            return
        self._wanted = self.order[max(self.fileCombo.currentIndex(), 0)]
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
        if axes is getattr(self.viewer, 'ax_singleStep', None):     # 99 % -> 99.9 %, 95 % -> 99.5 %, 90 % -> 99 %
            b = self._scanTop(100.0 - (100.0 - hi) / 10.0) or b
        if not np.isfinite(a) or not np.isfinite(b) or b <= a:
            return float(values.min()), float(values.max())
        return float(a), float(b)

    def _scanTop(self, percent):
        """The top of the single step's scale from every frame of the scan, not the one shown: a high percentile (99.9 %
        by default) of the non-zero values, so that a frame of zeros and single counts does not give 0 - 1, a scan whose
        counts are almost all 1 or 2 does not give 2, and a few hot pixels do not set it. Where that is the smallest
        value (single counts), the median of the values above it."""
        values = np.asarray(self.viewer.data, dtype=float)
        values = values[values > 0]                 # (a scan is some 340 MB: one copy of its non-zero values, no more)
        if not np.isfinite(values).all():
            values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        top = float(np.percentile(values, percent, overwrite_input=True))
        above = values[values > top]
        return float(np.median(above)) if top <= values.min() and above.size else top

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
        self._missed = []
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
        self.predictedBox.setChecked(False)     # off until ticked
        self.predictedBox.setToolTip(
            'Mark every reflection the current UB predicts within reach.\n\n'
            'This is the check that the UB is right: the rings should sit round\n'
            'the peaks. Needs a UB, so apply one on the Sample tab.')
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
            'Needs a UB and a propagation vector.  Lattice points are rings,\n'
            'satellites slanted crosses.')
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

        self.collectButton = QtWidgets.QPushButton('Collect peaks')
        self.collectButton.setCheckable(True)
        self.collectButton.setToolTip(
            'While on, every click on the map is one peak: it is measured in the data (radius and\n'
            'S/N from Settings..., the same values as on the UB tab), indexed with the UB in use if there is one, and\n'
            'put into the UB tab and so into Integrate.  A peak not found gives a grey cross and the\n'
            'reason in the status line.  A click near a row of the table measures that row again.\n'
            'Press again or Escape to stop.  Works in Q and in HKL.')
        self.collectButton.toggled.connect(self._armCollect)
        self.undoButton = QtWidgets.QPushButton('Undo last')
        self.undoButton.setToolTip('Take back the last collected peak (or restore the row it measured again).')
        self.undoButton.clicked.connect(lambda: self.statusMessage.emit(
            'last click taken back' if self.main.ubTab.undoClicked() else 'nothing to take back'))
        self.collectSettings = QtWidgets.QPushButton('Settings...')
        self.collectSettings.setToolTip('Radius and S/N for the peaks collected (the same values as on the UB tab).')
        self.collectSettings.clicked.connect(self.main.ubTab.openSettings)
        row = QtWidgets.QHBoxLayout()
        for w in (self.collectButton, self.undoButton, self.collectSettings):
            row.addWidget(w)
        holder = QtWidgets.QWidget()
        holder.setLayout(row)
        form.addRow('', holder)

        self.qEdit = QtWidgets.QLineEdit('')
        self.qEdit.setPlaceholderText('Qx Qy Qz')
        self.qEdit.setToolTip(
            'The picked position, in 1/AA.  Editable if you would rather type\n'
            'it than click.')
        self.qEdit.editingFinished.connect(self._qEdited)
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
        split.setSizes([630, 1000])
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
        self._markActive = False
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
                # With the arm raised there are no data in it: then the slice with most.
                edges = np.asarray(self.viewer.Z[0, 0], dtype=float)
                if edges.size > 1:
                    plane = int(np.argmin(np.abs(0.5 * (edges[1:] + edges[:-1]))))
                    filled = (self.viewer.masked_array > self.viewer.masked_array.min()).filled(False).sum(axis=(0, 1))
                    if not edges.min() <= 0.0 <= edges.max() or not filled[plane]:
                        plane = int(np.argmax(filled))
                    self.viewer.setPlane(plane)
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
        writeStatus(fig)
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
        canvas.mpl_connect('key_press_event', lambda event: event.key == 'escape' and self._escape())
        self._marker = None
        self._overlay = []
        self._equaliseAxes()
        self._scaleChanged()
        # the markers have to follow the slice, so ride the viewer's own slider;
        # its 0/1/2 keys replace that slider, so hook the new one after a key
        self._hookedSlider = None
        self._hookSlider()
        canvas.mpl_connect('key_release_event', lambda event: (self._hookSlider(redraw=True), self._drawMarker()))
        self._markActive = False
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
        if not self._builtRlu():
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
            # (ZEBRA) every reflection of the lattice out to the largest |Q| of the loaded scans, in 3D, not the planner's map
            # at Qz = 0: a lifted arm measures l other than 0, and each slice shows what was measured at its height
            ub = np.asarray(crystal.UB, dtype=float)
            key = (tuple(id(df) for df in ds), ub.tobytes(), self.main.ubTab.centring.currentText())
            if getattr(self, '_predictedKey', None) != key:
                qMax = max(float(np.nanmax(np.asarray(df.Q)[0])) for df in ds)
                lattice = [dict(H=h[0], K=h[1], L=h[2]) for h, _q in UB.allowedReflections(ub, qMax, key[2], most=10 ** 5)]
                self._predictedKey, self._predicted = key, self._reached(ds, lattice)
            for r in self._predicted:
                hkl = np.array([r['H'], r['K'], r['L']], dtype=float)
                out.append((self.viewerPosition(ub @ hkl, crystal), '%d %d %d' % tuple(hkl), 'predicted'))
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
                    # once: this runs at every step of the slice
                    self.satelliteBox.blockSignals(True)
                    self.satelliteBox.setChecked(False)
                    self.satelliteBox.blockSignals(False)
                    reportException(self, 'Placing the predicted satellites')
        if self.foundBox.isChecked():
            ubTab = getattr(self.main, 'ubTab', None)
            for peak in getattr(ubTab, 'peaks', None) or []:
                if peak.get('state'):
                    # predicted or measured by the UB tab: found marks, and predicted marks for the rest
                    hkl = peak.get('hkl')
                    out.append((self.viewerPosition(peak['q'], crystal),
                                '' if hkl is None else ' '.join('%.3g' % v for v in hkl),
                                'unindexed' if hkl is None else 'found' if peak['state'] == 'found' else 'predicted'))
                    continue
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
        out += [(pos, '', 'missed') for pos in self._missed]
        return out

    @staticmethod
    def _reached(ds, refl):
        """The reflections of `refl` that the scans reach. (ZEBRA) On the lit part of the flat panel within the A3 range of a
        scan, by Integration's own prediction for it (_onPanel), with one A3 step and three pixels to spare at every edge;
        all of them when a scan is bisecting, which has no prediction."""
        from scipy import ndimage
        ub, files = np.asarray(ds[0].sample.UB, dtype=float), []
        for df in ds:
            try:
                geo = dict(Integration._panelGeometry(df))
            except ValueError:
                return list(refl)
            a3 = np.sort(np.asarray(df.A3, dtype=float))
            step = float(np.median(np.diff(a3))) if a3.size > 1 else 0.0
            geo['first'], geo['width'] = geo['first'] - step, geo['width'] + 2.0 * step
            geo['edge'] = ndimage.binary_erosion(geo['edge'], iterations=3, border_value=True)
            files.append(geo)
        return [r for r in refl if any(Integration._onPanel(ub @ np.array([r['H'], r['K'], r['L']], dtype=float), geo) for geo in files)]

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
                  'predicted': dict(marker='o', ms=16, mew=2.2,
                                    mec='#ffffff', mfc='none'),
                  'satellite': dict(marker='x', ms=8, mew=1.6,
                                    color='#7dffd0'),
                  'found': dict(marker='D', ms=7, mew=1.4,
                                mec='#e7298a', mfc='#e7298a'),
                  'unindexed': dict(marker='D', ms=7, mew=1.4,
                                    mec='#e7298a', mfc='none'),
                  'missed': dict(marker='x', ms=10, mew=1.6, color='#9a9a9a')}
        # The background is the data: dark violet where there is nothing, yellow
        # on a peak. Light markers with a dark rim are readable on both; the
        # dark blue of before was not.
        from matplotlib import patheffects
        rim = [patheffects.withStroke(linewidth=2.6, foreground='black')]
        textRim = [patheffects.withStroke(linewidth=2.0, foreground='black')]
        labelColour = {'reference1': '#ff8a80', 'reference2': '#ffcc80',
                       'predicted': '#ffffff', 'satellite': '#7dffd0', 'found': '#ffb3e0',
                       'unindexed': '#ffb3e0', 'missed': '#9a9a9a'}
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
                                xytext=(11, 6), zorder=91,
                                fontsize=10 if kind.startswith('reference') else 9,
                                fontweight=('bold' if kind.startswith('reference')
                                            else 'normal'),
                                color=labelColour[kind], path_effects=textRim))
        ax.get_figure().canvas.draw_idle()
        if shown:
            self.statusMessage.emit('%d peak%s on this slice'
                                    % (shown, '' if shown == 1 else 's'))

    def _hookSlider(self, redraw=False):
        slider = getattr(self.viewer, 'Energy_slider', None)
        if slider is None or slider is self._hookedSlider:
            return
        try:
            slider.on_changed(lambda value: (self._drawOverlays(), self._drawMarker()))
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
            self._clearMarker()
            return
        if self.viewer is None:
            self.pickButton.setChecked(False)
            errorBox(self, APP_NAME, 'Build the viewer first.')
            return
        if self._builtRlu():
            self.pickButton.setChecked(False)
            errorBox(self, APP_NAME,
                     'Picking works in Q space.\n\n'
                     'Switch space to Q, rebuild, and click again -- that is '
                     'the whole point of aligning here: it needs no UB.')
            return
        self.collectButton.setChecked(False)
        self.statusMessage.emit('click on a peak in the map')

    def _armCollect(self, on):
        self._missed = []
        if on and self.viewer is None:
            self.collectButton.setChecked(False)
            errorBox(self, APP_NAME, 'Build the viewer first.')
            return
        if on:
            self.pickButton.setChecked(False)
            self.foundBox.setChecked(True)
            self.statusMessage.emit('click on the peaks in the map; Escape or the button ends it')
        self.peaksChanged()

    def _clicked(self, event):
        collecting = self.collectButton.isChecked()
        if not (self.pickButton.isChecked() or collecting) or self.viewer is None:
            return
        if event.inaxes is None or event.inaxes is not getattr(self.viewer, 'ax', None) or event.xdata is None:
            return                                   # not the slider, the colour bar or the colour sliders
        mode = getattr(self.toolbar, 'mode', '') if self.toolbar is not None else ''
        if getattr(mode, 'value', mode):
            return                                   # the toolbar's zoom or pan owns the mouse
        try:
            outside = not (np.nanmin(self.viewer.X) <= event.xdata <= np.nanmax(self.viewer.X)
                           and np.nanmin(self.viewer.Y) <= event.ydata <= np.nanmax(self.viewer.Y))
        except Exception:
            outside = False
        if outside:
            self.statusMessage.emit('outside the measured volume: nothing picked')
            return
        q = self._qOfClick(event)
        if q is None:
            return
        if not self._hasData(event):
            self.statusMessage.emit('no data at that position in this slice: nothing picked')
            return
        if collecting:
            rot = getattr(self.main.ds[0].sample, 'ROT', None)
            found, text = self.main.ubTab.addClicked(q if not self._builtRlu() or rot is None
                                                     else np.asarray(rot, dtype=float).T.dot(q))
            if not found:
                self._missed.append(q)
                self.peaksChanged()
            self.statusMessage.emit(text)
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

    def _hasData(self, event):
        """Is there a measured (not masked, finite) bin under the click, as Viewer3D.onclick finds it."""
        try:
            v = self.viewer
            idz = int(v.value)
            XX, YY = v.X[:, :, idz], v.Y[:, :, idz]
            XX = 0.25 * (XX[:-1, :-1] + XX[1:, :-1] + XX[:-1, 1:] + XX[1:, 1:])
            YY = 0.25 * (YY[:-1, :-1] + YY[1:, :-1] + YY[:-1, 1:] + YY[1:, 1:])
            idx = np.unravel_index(np.argmin(np.abs(XX - event.xdata)), XX.shape)[0]
            idy = np.unravel_index(np.argmin(np.abs(YY - event.ydata)), YY.shape)[1]
            value = v.masked_array[idx, idy, idz]
            return not np.ma.is_masked(value) and bool(np.isfinite(value))
        except Exception:
            return True

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape and (self.pickButton.isChecked() or self.collectButton.isChecked()
                                                    or getattr(self, "_marker", None) is not None):
            self._escape()
            return
        super(ViewerTab, self).keyPressEvent(event)

    def _escape(self):
        self.pickButton.setChecked(False)
        self.collectButton.setChecked(False)
        self._clearMarker()

    def _builtRlu(self):
        """HKL or Q is what the viewer was BUILT in, not what the combo shows now."""
        return bool(getattr(self, 'builtRlu', self.rlu()))

    def _gotoSlice(self, q):
        """Show the slice the refined peak lies on, so that its cross is drawn."""
        if self.viewer is None or self._builtRlu():
            return
        try:
            order = {2: (0, 1, 2), 1: (0, 2, 1), 0: (1, 2, 0)}.get(int(getattr(self.viewer, 'axis', 2)), (0, 1, 2))
            edges = np.asarray(self.viewer.Z[0, 0], dtype=float)
            self.viewer.setPlane(int(np.argmin(np.abs(0.5 * (edges[1:] + edges[:-1]) - float(q[order[2]])))))
        except Exception:
            pass

    def _qEdited(self):
        if self.qEdit.text() != getattr(self, '_qMarked', None):
            self._markCurrent()

    def _clearMarker(self):
        """The pick is used or cancelled: no cross until the next pick or typed Q."""
        self._markActive = False
        self._removeMarker()

    def _removeMarker(self):
        marker = getattr(self, '_marker', None)
        if marker is None:
            return
        try:
            marker.remove()
        except (ValueError, NotImplementedError):
            pass
        self._marker = None
        ax = getattr(self.viewer, 'ax', None)
        if ax is not None:
            ax.get_figure().canvas.draw_idle()

    def currentQ(self):
        try:
            return np.asarray(parseVector(self.qEdit.text()), dtype=float)
        except ValueError:
            return None

    def _markCurrent(self):
        """The Q of the box is the mark now, on the slice and axis it is drawn on."""
        self._qMarked = self.qEdit.text()
        self._markActive = True
        self._markAxis = int(getattr(self.viewer, 'axis', 2)) if self.viewer is not None else None
        self._drawMarker()

    def _drawMarker(self):
        """A cross at the marked Q: only in Q space (as built), inside the plotted range, on its slice and axis."""
        self._removeMarker()
        ax = getattr(self.viewer, 'ax', None)
        if ax is None or not getattr(self, '_markActive', False) or self._builtRlu():
            return
        q = self.currentQ()
        axis = int(getattr(self.viewer, 'axis', 2))
        if q is None or axis != getattr(self, '_markAxis', axis):
            return
        order = {2: (0, 1, 2), 1: (0, 2, 1), 0: (1, 2, 0)}.get(axis, (0, 1, 2))
        x, y, z = q[order[0]], q[order[1]], q[order[2]]
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return
        try:
            edges = np.asarray(self.viewer.Z[0, 0], dtype=float)
            i = int(self.viewer.value)
            if not (min(edges[i], edges[i + 1]) <= z <= max(edges[i], edges[i + 1])):
                return
        except Exception:
            pass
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
            self._gotoSlice(result['q'])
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
        self._clearMarker()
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
        if hkl is not None and any(abs(v - round(v)) > 1e-6 for v in hkl):
            # rounded, 1/3 1/3 0 would go into Refine UB as the lattice reflection 0 0 0
            errorBox(self, APP_NAME, '"Add to UB peaks" takes the indices of a lattice reflection: three whole '
                     'numbers, and "%s" is not.\n\nA satellite is indexed from the propagation vector on the Sample '
                     'tab: add the peak with H K L empty, and index the table on the UB tab.'
                     % self.alignHKLEdit.text().strip())
            return
        self.main.ubTab.addPeak(q, hkl)
        self._clearMarker()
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

GRID_MIN_PIXELS = 8.0


def wholeStep(ax, which, minimum=GRID_MIN_PIXELS):
    """The step of the grid lines of h (which 0) or of k (which 1) on lattice axes: 1, or 2 where the lines of step 1 would
    be closer than `minimum` pixels on the screen; never a fraction. The lines of one h are parallel in the plane, and their
    distance apart is measured across them, so it holds also for a lattice that is not orthogonal."""
    origin, one, other = ax.transData.transform(np.array([np.ravel(ax.sample.tr(x, y)) for x, y in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))],
                                                         dtype=float))
    along, across = (other - origin, one - origin) if which == 0 else (one - origin, other - origin)
    length = np.hypot(*along)
    gap = abs(along[0] * across[1] - along[1] * across[0]) / length if length > 0 else 0.0
    return 1.0 if gap >= minimum else 2.0


def wholeLatticeGrid(ax):
    """The grid lines and ticks of the lattice axes `ax` (createRLUAxes) at whole h and k, the step from wholeStep, found
    again at every draw so that a zoom or a resize keeps them whole. The step createRLUAxes picks from the span (0.2, 0.25,
    2, 5 ...) is set aside."""
    import matplotlib.ticker as mticker
    from DMCpyZEBRA import RLUAxes

    class WholeStep(RLUAxes.MultipleLocator):
        def __init__(self, which):
            super(WholeStep, self).__init__(base=1.0)
            self.which = which

        def set_params(self, *args, **kwargs):      # createRLUAxes sets its own step after every change of the limits
            pass

        def __call__(self, v1, v2):
            mticker.MultipleLocator.set_params(self, base=wholeStep(ax, self.which))
            return super(WholeStep, self).__call__(v1, v2)

    ax._grid_helper.update_grid_finder(grid_locator1=WholeStep(0), grid_locator2=WholeStep(1))
    ax.xbase = ax.ybase = 1.0
    return ax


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
        side.addWidget(box)

        box = QtWidgets.QGroupBox('binning')
        grid = QtWidgets.QGridLayout(box)
        self.width = spin(0.5, 0.0001, 100.0, 0.05, 4, 100)
        self.width.setToolTip(
            'Total thickness of the slab collapsed onto the plane, out of plane,\n'
            'in 1/Å, whatever the rlu box says.')
        grid.addWidget(pair('width (1/Å)', self.width), 0, 0)
        self.dQx = spin(0.01, 0.0001, 5.0, 0.005, 4, 100)
        self.dQy = spin(0.01, 0.0001, 5.0, 0.005, 4, 100)
        grid.addWidget(pair('dQx (1/Å)', self.dQx), 1, 0)
        grid.addWidget(pair('dQy (1/Å)', self.dQy), 2, 0)
        self.rluBox = QtWidgets.QCheckBox('reciprocal lattice units')
        self.rluBox.setChecked(True)
        self.rluBox.setToolTip(
            'How the three points are read: ticked means H K L, unticked\n'
            'means Qx Qy Qz in 1/Å.  The width and the bin sizes are\n'
            'always in 1/Å.\n\n'
            'Ticked, the figure gets the ticks and the grid of the lattice.\n'
            'cutQPlane always works in the plane\'s own metric frame, so the\n'
            'data are in 1/Å either way, and the aspect ratio is always equal.')
        grid.addWidget(self.rluBox, 3, 0)
        self.steps = spin(151, 1, 100000, 1, None, 100)
        self.steps.setToolTip(
            'How many A3 steps to process at once.  Lower it if memory is tight.')
        grid.addWidget(pair('steps', self.steps), 4, 0)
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
            w.setKeyboardTracking(False)    # applied on Enter or leaving the box, not at every key

        box = QtWidgets.QGroupBox('range')
        grid = QtWidgets.QGridLayout(box)
        self.autoRange = QtWidgets.QCheckBox('auto')
        self.autoRange.setChecked(True)
        self.autoRange.setToolTip('Show all the data.  Untick to set the range of x and y by hand.')
        self.xmin, self.xmax, self.ymin, self.ymax = [spin(v, -1e4, 1e4, 0.1, 4, 100) for v in (-1.0, 1.0, -1.0, 1.0)]
        tip = ('In the units of the axes: with the rlu box ticked, lattice units along the plane\'s two axes, the\n'
               'numbers on the bottom and left axes; unticked, 1/Å.  One range for the single cut and every panel\n'
               'of a series.  Applied on Enter or when the box loses focus; a min not below its max is ignored.\n\n'
               'When the two axes of the plane are not at right angles, the top axis reads other numbers than\n'
               'the bottom one: x is read on the bottom axis.')
        for k, (name, w) in enumerate(zip(('x min', 'x max', 'y min', 'y max'), (self.xmin, self.xmax, self.ymin, self.ymax))):
            grid.addWidget(pair(name, w, tip), 1 + k // 2, k % 2)
            w.setEnabled(False)
            w.valueChanged.connect(self._recolour)
            w.setKeyboardTracking(False)
        grid.addWidget(self.autoRange, 0, 0)
        side.addWidget(box)
        self.autoRange.toggled.connect(
            lambda on: [w.setEnabled(not on) for w in (self.xmin, self.xmax, self.ymin, self.ymax)])
        self.autoRange.toggled.connect(self._recolour)

        self.seriesBox = QtWidgets.QCheckBox('whole series')
        self.seriesBox.setToolTip('Cut every value of the series (Files tab, "Series...") with these settings: one panel\n'
                                  'each, one colour scale (1 - 99 % of all panels when auto).')
        self.sameA3 = sameA3Box(self.seriesBox)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.seriesBox)
        row.addWidget(self.sameA3)
        side.addLayout(row)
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
        try:        # the equal-aspect frame centred, with the colour bar next to it at its height, not at the edge
            self.canvas.figure.set_layout_engine('compressed')
        except AttributeError:                                 # matplotlib < 3.6: constrained, as before
            pass
        split.addWidget(self.canvas)
        split.setStretchFactor(1, 1)
        split.setSizes([630, 1000])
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
        d1, d2 = points[1] - points[0], points[2] - points[0]
        if not np.linalg.norm(np.cross(d1, d2)) > 1e-9 * np.linalg.norm(d1) * np.linalg.norm(d2):
            errorBox(self, APP_NAME, 'P1, P2 and P3 lie on one line (or two of them are the same point), so they do not '
                     'give a plane: P2 - P1 and P3 - P1 must point in different directions.')
            return
        if self.rluBox.isChecked() and missingUB(self, 'A cut'):
            return
        # the settings go with the map: set together with it once the cut is made, so that a cut that fails or is
        # not made leaves the map shown with the settings it was made with (else Export wrote the old map with the
        # settings of the failed cut)
        rlu = self.rluBox.isChecked()
        settings = self.main.provenance(
            made='DataSet.cutQPlane', points=points.tolist(), width=self.width.value(),
            dQx=self.dQx.value(), dQy=self.dQy.value(), rlu=rlu, steps=int(self.steps.value()))
        sets = seriesSets(self, self.main) if self.seriesBox.isChecked() else None
        if self.seriesBox.isChecked() and sets is None:
            return
        common = commonA3(self, sets) if sets is not None and self.sameA3.isChecked() else (sets, None)
        if common is None:
            return
        sets, window = common
        settings['commonA3'] = None if window is None else [float(v) for v in window]
        cutArgs = dict(points=points, width=self.width.value(), dQx=self.dQx.value(), dQy=self.dQy.value(),
                       rlu=rlu, steps=self.steps.value())
        try:
            with Busy(self.main, 'cutting the plane'):
                if sets is None:
                    out, seriesResult = ds.cutQPlane(**cutArgs), None
                else:   # the same cut of the files of every value
                    out, seriesResult = None, [(name, value, sub.cutQPlane(**cutArgs)) for name, value, sub in sets]
        except Exception:
            reportException(self, '2D cut')
            return
        if sets is not None:
            self.seriesFiles = [[os.path.basename(df.fileName) for df in sub] for _name, _value, sub in sets]
        self.result, self.seriesResult, self.resultRlu, self.settings = out, seriesResult, rlu, settings
        self._plot()
        self.statusMessage.emit(('2D cut done' if sets is None else '2D cut of %d values done' % len(sets)) +
                                ('; A3 %.2f..%.2f for all values (common range)' % window if window else ''))

    def _intensity(self, result=None):
        """Normalised intensity and the Qx, Qy meshes from a cutQPlane result.

        cutQPlane returns bins as two 2-D meshgrids, not as 1-D bin edges, and
        the normalisation DMCpy itself applies in plotQPlane is
        intensity * NormCount / (monitorCount * Normalization) -- not a plain
        divide by the monitor.
        """
        data, bins = (self.result if result is None else result)[:2]
        intensity, monitorCount, normalization, normCount = data
        with np.errstate(divide='ignore', invalid='ignore'):
            I = np.divide(np.asarray(intensity) * np.asarray(normCount),
                          np.asarray(monitorCount) * np.asarray(normalization))
        I = np.asarray(I, dtype=float) * float(self.settings.get('intensityPerMonitor', 1.0))
        I[np.asarray(normCount) == 0] = np.nan
        return I, bins

    def _plotSeries(self):
        """One panel per value of the series, the same cut of each; one colour scale (1 - 99 % of all panels when auto)."""
        from matplotlib.colors import LogNorm, Normalize
        self.canvas.clear()
        fig = self.canvas.figure
        maps = [self._intensity(out) for _name, _value, out in self.seriesResult]
        log = self.logBox.isChecked()
        pool = np.concatenate([I[np.isfinite(I) & ((I > 0) if log else True)] for I, _bins in maps])
        lo, hi = self._limits(None)
        if lo is None and pool.size:
            lo, hi = [float(v) for v in np.percentile(pool, [1, 99])]
        if log and lo is not None and lo <= 0:
            lo = float(pool.min()) if pool.size else 1e-12
        norm = (LogNorm if log else Normalize)(vmin=lo, vmax=hi)
        n = len(maps)
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        # on the axes of the reciprocal lattice when the single cut would be, every panel with its own
        axes = [self._latticeAxes(fig, out, (rows, cols, k + 1)) for k, (_n, _v, out) in enumerate(self.seriesResult)] \
            if getattr(self, 'resultRlu', False) else [None]
        lattice = all(ax is not None for ax in axes)
        if not lattice:
            fig.clear()
            axes = list(fig.subplots(rows, cols, sharex=True, sharey=True, squeeze=False).flat)
        for k, ax in enumerate(axes):
            if k >= n:
                ax.set_visible(False)
                continue
            I, (Qx, Qy) = maps[k]
            ax.grid(False)
            self.mesh = ax.pcolormesh(Qx, Qy, I, norm=norm, cmap='viridis', zorder=10)
            if lattice:
                ax.grid(True, zorder=20, color='white', alpha=0.35, linewidth=0.6)
            ax.set_aspect('equal')
            ax.text(0.03, 0.95, self.seriesResult[k][0], transform=ax.transAxes, va='top', fontsize=8, zorder=30,
                    bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
            if k % cols == 0 and not lattice:
                ax.set_ylabel(r'$Q_y$ in the plane (1/$\mathrm{\AA}$)')
            if k >= n - cols and not lattice:
                ax.set_xlabel(r'$Q_x$ in the plane (1/$\mathrm{\AA}$)')
        if lattice:     # one extent for all, as the shared axes in Q have
            x, y = [ax.get_xlim() for ax in axes], [ax.get_ylim() for ax in axes]
            for ax in axes:
                ax.set_xlim(min(v[0] for v in x), max(v[1] for v in x))
                ax.set_ylim(min(v[0] for v in y), max(v[1] for v in y))
        self._setRange(axes[:n])
        self._colourBar(fig, axes, rows, cols).set_label('normalised intensity, one scale', fontsize=9)
        self.canvas.draw()

    def _plot(self):
        if getattr(self, 'seriesResult', None):
            return self._plotSeries()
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
        self._setRange([ax])
        bar = self._colourBar(fig, [ax], 1, 1)
        bar.set_label('normalised intensity', fontsize=9)
        bar.ax.tick_params(labelsize=8, direction='in')
        # after the colourbar, not before: adding it re-lays the axes out and
        # throws an earlier anchor away, which left the map jammed against the
        # right-hand edge with a band of white on the left
        ax.set_anchor('C')
        self.canvas.draw()

    def _latticeAxes(self, fig, result=None, ids=(1, 1, 1)):
        """DMCpy's reciprocal-lattice axes for the plane of the cut: the data
        stay in 1/AA, so angles are true, and the ticks and the grid are those
        of the lattice, also when it is not orthogonal. Built as
        DataSet.plotQPlane builds them. None if that fails; the cut is then
        drawn on plain Q axes. The grid is at whole h, k, l (wholeLatticeGrid). `result` is the cut (default the single one) and
        `ids` the place of the axes, (rows, columns, number), for a series."""
        result = self.result if result is None else result
        import copy
        from DMCpyZEBRA import _tools
        try:
            ds = self.main.ds
            points = np.asarray(self.settings['points'], dtype=float)
            sample = copy.deepcopy(ds[0].sample)
            p1, p2 = points[1] - points[0], points[2] - points[0]
            sample.P1, sample.P2 = p1, p2
            sample.P3 = _tools.LengthOrder(np.dot(np.linalg.inv(sample.B),
                                                  np.cross(np.dot(sample.B, p1), np.dot(sample.B, p2))))
            sample.projectionVectors = np.array([sample.P1, sample.P2, sample.P3]).T
            sample.ROT = result[2]
            ax = wholeLatticeGrid(ds.createRLUAxes(sample=sample, figure=fig, ids=list(ids)))
            ax._step = result[3]
            return ax
        except Exception:
            self.statusMessage.emit('the reciprocal-lattice axes could not be made; drawn in Q instead')
            for extra in list(fig.axes):
                fig.delaxes(extra)
            return None

    def _setRange(self, axes):
        """The range typed in the boxes on every axes; nothing when auto. On lattice axes these are the numbers on the
        bottom and left axes: lines of constant y are horizontal, so y is read on the left axis, and x on the bottom
        one, at the lowest y shown. An axis whose min is not below its max stays automatic."""
        if self.autoRange.isChecked():
            return
        x, y = (self.xmin.value(), self.xmax.value()), (self.ymin.value(), self.ymax.value())
        bad = [name for name, (lo, hi) in (('x', x), ('y', y)) if not lo < hi]
        if bad:
            self.statusMessage.emit('range: ' + '; '.join('%s min is not below %s max, so %s is automatic' % (n, n, n) for n in bad))
        for ax in axes:
            sample = getattr(ax, 'sample', None)
            tr, inv = (sample.tr, sample.inv_tr) if sample is not None else ((lambda a, b: (a, b)),) * 2
            if 'y' not in bad:
                ax.set_ylim(*tr(np.zeros(2), np.array(y))[1])
            if 'x' not in bad:
                ax.set_xlim(*tr(np.array(x), np.full(2, inv(0.0, ax.get_ylim()[0])[1]))[0])

    def _colourBar(self, fig, axes, rows, cols):
        """The colour bar beside the frames and as tall as they are. r is their height over their width (the same in Q, the
        aspect being equal). The bar is 0.046 of their longer side wide, at most a third of their height; matplotlib
        takes that width as a fraction of the frames' width, and the height as that width times `aspect`."""
        (x0, x1), (y0, y1) = axes[0].get_xlim(), axes[0].get_ylim()
        r = rows * abs(y1 - y0) / (cols * abs(x1 - x0))
        width = min(0.046 * max(1.0, r), r / 3)
        return fig.colorbar(self.mesh, ax=axes, fraction=width, aspect=r / width, pad=0.03 * min(1.0, r))

    def _limits(self, I):
        """(vmin, vmax), or (None, None) when the scale is automatic."""
        if self.autoScale.isChecked():
            return None, None
        return self.cmin.value(), self.cmax.value()

    def _recolour(self):
        if self.result is not None or getattr(self, 'seriesResult', None):
            self._plot()

    def export(self):
        series = getattr(self, 'seriesResult', None)
        if self.result is None and not series:
            errorBox(self, APP_NAME, 'Nothing to export -- make a cut first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export 2D cut', 'cut2d.npz', 'NumPy archive (*.npz)')
        if not path:
            return
        if series:      # one archive per value of the series, _00, _01, ..., each with its value and files
            for k, ((name, value, out), files) in enumerate(zip(series, self.seriesFiles)):
                self._save('%s_%02d.npz' % (os.path.splitext(path)[0], k), out, value=value, name=name, files=files)
        else:
            self._save(path, self.result)
        self.statusMessage.emit('exported %s' % os.path.basename(path) + (' as %d files' % len(series) if series else ''))

    def _save(self, path, result, **extra):
        data = result[0]
        I, bins = self._intensity(result)
        # Qx, Qy are in the frame of the plane: rotation and translation take a
        # position in the sample frame (1/AA) into it, so the map can be placed
        np.savez(path, intensity=data[0], monitorCount=data[1],
                 normalization=data[2], normCount=data[3],
                 Qx=bins[0], Qy=bins[1], normalised=I,
                 rotation=np.asarray(result[2], dtype=float),
                 translation=np.asarray(result[3], dtype=float),
                 provenance=json.dumps(dict(self.settings, **extra)))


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
        self.fromTo = QtWidgets.QRadioButton('from – to')
        self.fromTo.setChecked(True)
        self.byCentre = QtWidgets.QRadioButton('centre, step, points')
        self.byCentre.setToolTip('N points a step apart, centred on the centre: (1 0 0), (0 0.01 0), 50 gives 50 bins of\n'
                                 'one step from 1 -0.25 0 to 1 0.25 0, centred on 1 -0.245 0 ... 1 0.245 0.')
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.fromTo)
        row.addWidget(self.byCentre)
        row.addStretch(1)
        grid.addLayout(row, 0, 0)
        self.p1Edit = QtWidgets.QLineEdit('0 0 0')
        self.p2Edit = QtWidgets.QLineEdit('0 0 1')
        tip = ('Start and end of the cut, as H K L (or Qx Qy Qz if rlu is off).')
        grid.addWidget(pair('from', self.p1Edit, tip), 1, 0)
        grid.addWidget(pair('to', self.p2Edit, tip), 2, 0)
        self.centreEdit = QtWidgets.QLineEdit('1 0 0')
        self.stepEdit = QtWidgets.QLineEdit('0 0.01 0')
        self.points = spin(50, 2, 100000, 1, None, 100)
        tip = ('The centre, the step from one point to the next (as H K L, or Qx Qy Qz if rlu is off), and how\n'
               'many points.  The bin size in 1/AA follows from the step and is shown below.')
        grid.addWidget(pair('centre', self.centreEdit, tip), 3, 0)
        grid.addWidget(pair('step', self.stepEdit, tip), 4, 0)
        grid.addWidget(pair('points', self.points, tip), 5, 0)
        self.width = spin(0.05, 0.0001, 100.0, 0.01, 4, 100)
        self.width.setToolTip('Diameter of the integration cylinder, in 1/AA.')
        self.widthZ = spin(0.05, 0.0001, 100.0, 0.01, 4, 100)
        self.widthZ.setToolTip('Integration width along Qz, in 1/AA.')
        self.stepSize = spin(0.01, 0.00001, 10.0, 0.005, 5, 100)
        self.stepSize.setToolTip('Bin size along the cut.')
        grid.addWidget(pair('width (1/Å)', self.width), 6, 0)
        grid.addWidget(pair('widthZ (1/Å)', self.widthZ), 7, 0)
        grid.addWidget(pair('step (1/Å)', self.stepSize), 8, 0)

        def mode(*args):
            for w in (self.p1Edit, self.p2Edit, self.stepSize):
                w.setEnabled(not self.byCentre.isChecked())
            for w in (self.centreEdit, self.stepEdit, self.points):
                w.setEnabled(self.byCentre.isChecked())
        self.byCentre.toggled.connect(mode)
        mode()
        self.rluBox = QtWidgets.QCheckBox('reciprocal lattice units')
        self.rluBox.setChecked(True)
        grid.addWidget(self.rluBox, 9, 0)
        self.optimizeBox = QtWidgets.QCheckBox('optimize')
        self.optimizeBox.setToolTip(
            'DMCpy\'s bounding-box prefilter.  Left off by default: on the\n'
            'tutorial data it is currently slower than leaving it off, because\n'
            'the A3 part of the box does not match the scan.')
        grid.addWidget(self.optimizeBox, 10, 0)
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

        row = QtWidgets.QHBoxLayout()
        self.seriesBox = QtWidgets.QCheckBox('whole series')
        self.seriesBox.setToolTip('Cut every value of the series (Files tab, "Series...") with these settings.')
        self.onePanel = QtWidgets.QRadioButton('in one panel')
        self.onePanel.setToolTip('All values in one panel, coloured along the series, with a colour bar.')
        self.onePanel.setChecked(True)
        self.eachPanel = QtWidgets.QRadioButton('one panel each')
        self.eachPanel.setToolTip('A panel for every value, with the same axes.')
        self.onePanel.toggled.connect(self._replot)
        for w in (self.seriesBox, self.onePanel, self.eachPanel):
            row.addWidget(w)
        side.addLayout(row)
        self.sameA3 = sameA3Box(self.seriesBox)
        side.addWidget(self.sameA3)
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
        split.setSizes([630, 1000])
        outer.addWidget(split)

    def cut(self):
        ds = self.main.ds
        if ds is None:
            errorBox(self, APP_NAME, 'Load some files first.')
            return
        byCentre = self.byCentre.isChecked()
        try:
            # arrays, not lists: with rlu=False cut1D subtracts the two points
            # directly, and a plain list raises TypeError
            if byCentre:    # N points a step apart round the centre; cut1D centres its bins on P1, P1 + step, ..., P2
                centre = np.asarray(parseVector(self.centreEdit.text()), dtype=float)
                step = np.asarray(parseVector(self.stepEdit.text()), dtype=float)
                P1, P2 = centre - 0.5 * (self.points.value() - 1) * step, centre + 0.5 * (self.points.value() - 1) * step
            else:
                P1 = np.asarray(parseVector(self.p1Edit.text()), dtype=float)
                P2 = np.asarray(parseVector(self.p2Edit.text()), dtype=float)
        except ValueError as exc:
            errorBox(self, APP_NAME, str(exc))
            return
        if np.allclose(P1, P2):
            errorBox(self, APP_NAME, 'The step is zero.' if byCentre else 'The two ends of the cut are the same point.')
            return
        rlu = self.rluBox.isChecked()
        if rlu and missingUB(self, 'A cut'):
            return
        stepSize = self.stepSize.value()
        if byCentre:    # the bin size in 1/AA, unrounded; the box shows it
            stepSize = float(np.linalg.norm(ds[0].sample.calculateHKLToQxQyQz(*step) if rlu else step))
            self.stepSize.setValue(stepSize)
        # the settings go with the curve: set once the cut is made, as for the 2D cut
        settings = self.main.provenance(
            made='DataSet.cut1D', P1=P1.tolist(), P2=P2.tolist(), rlu=rlu, stepSize=stepSize,
            width=self.width.value(), widthZ=self.widthZ.value(),
            **(dict(centre=centre.tolist(), step=step.tolist(), points=int(self.points.value())) if byCentre else {}))
        sets = seriesSets(self, self.main) if self.seriesBox.isChecked() else None
        if self.seriesBox.isChecked() and sets is None:
            return
        common = commonA3(self, sets) if sets is not None and self.sameA3.isChecked() else (sets, None)
        if common is None:
            return
        sets, window = common
        settings['commonA3'] = None if window is None else [float(v) for v in window]
        cutArgs = dict(rlu=rlu, stepSize=stepSize, width=self.width.value(), widthZ=self.widthZ.value(),
                       optimize=self.optimizeBox.isChecked())
        try:
            with Busy(self.main, 'cutting the line'):
                if sets is None:
                    results = [(None, None, ds.cut1D(P1, P2, **cutArgs))]
                else:   # the same cut of the files of every value
                    results = [(name, value, sub.cut1D(P1, P2, **cutArgs)) for name, value, sub in sets]
        except Exception:
            reportException(self, '1D cut')
            return
        if sets is not None:
            self.seriesFiles = [[os.path.basename(df.fileName) for df in sub] for _name, _value, sub in sets]
        self.resultRlu, self.settings = rlu, settings
        scale = float(self.settings.get('intensityPerMonitor', 1.0))
        results = [(name, value, (np.asarray(pos), np.asarray(I, dtype=float) * scale, np.asarray(err, dtype=float) * scale))
                   for name, value, (pos, I, err) in results]
        self.seriesResult = results if sets is not None else None
        pos, I, err = results[0][2]
        self.result = (pos, I, err) if sets is None else None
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
        self.statusMessage.emit('1D cut done, %d of %d bins with data' % (int(good.sum()), I.size) +
                                ('; A3 %.2f..%.2f for all values (common range)' % window if window else ''))

    def _xData(self, result=None):
        pos = (self.result if result is None else result)[0]
        index = self.xAxis.currentIndex()
        if index >= 3:
            d = pos - pos[:, :1]
            return np.sqrt((d ** 2).sum(axis=0)), 'distance along cut %s' % (
                '(rlu, length in H K L)' if self.resultNames is self.AXES_HKL else '(1/AA)')
        name = self.resultNames[index]
        return pos[index], name if self.resultNames is self.AXES_HKL else name + ' (1/AA)'

    def _replotSeries(self):
        """Every value of the series: in one panel, coloured along the series with a colour bar, or one panel each."""
        from matplotlib import cm, colors
        self.canvas.clear()
        fig = self.canvas.figure
        values = [value for _name, value, _result in self.seriesResult]
        norm = colors.Normalize(min(values), max(values) if max(values) > min(values) else min(values) + 1.0)
        if min(values) > 0 and max(values) > 10 * min(values):   # e.g. 50 mK to 5 K: colour along log T, or all but one look alike
            norm = colors.LogNorm(min(values), max(values))
        n = len(values)
        if self.onePanel.isChecked():
            axes = [fig.add_subplot(111)] * n
        else:
            cols = int(np.ceil(np.sqrt(n)))
            grid = fig.subplots(int(np.ceil(n / cols)), cols, sharex=True, sharey=True, squeeze=False)
            for ax in grid.flat[n:]:
                ax.set_visible(False)
            axes = list(grid.flat[:n])
        for ax, (name, value, result) in zip(axes, self.seriesResult):
            x, xlabel = self._xData(result)
            pos, I, err = result
            colour = cm.viridis(norm(value))
            if self.errorBars.isChecked():
                ax.errorbar(x, I, yerr=err, fmt='o-', ms=2.5, color=colour, elinewidth=0.6, capsize=1, label=name)
            else:
                ax.plot(x, I, 'o-', ms=2.5, mfc='none', color=colour, label=name)
            if not self.onePanel.isChecked():
                ax.text(0.97, 0.92, name, transform=ax.transAxes, ha='right', va='top', fontsize=8)
        pooled = np.concatenate([result[1] for _name, _value, result in self.seriesResult])
        for ax in dict.fromkeys(axes):
            self._dress(ax, x, pos, xlabel, pooled)
        if self.onePanel.isChecked():
            p = self.main.series['parameter']
            fig.colorbar(cm.ScalarMappable(norm=norm, cmap='viridis'), ax=axes[0]).set_label({'temperature': 'temperature (K)', 'field': 'field (T)'}.get(p, p))
        self.canvas.draw()

    def _replot(self):
        if getattr(self, 'seriesResult', None):
            return self._replotSeries()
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
        scale = self._dress(ax, x, pos, xlabel, I)
        self.canvas.draw()
        if scale == 'symlog':
            self.statusMessage.emit(
                'the intensity runs through zero, so y is on a symlog axis '
                'with a linear region around zero rather than a plain log')

    def _dress(self, ax, x, pos, xlabel, I):
        """The y scale, the x axis (all three of H, K, L under a tick if chosen), the labels and the limits of a cut's panel."""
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
        return scale

    def export(self):
        series = getattr(self, 'seriesResult', None)
        if self.result is None and not series:
            errorBox(self, APP_NAME, 'Nothing to export -- make a cut first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export 1D cut', 'cut1d.dat',
            'Text (*.dat *.txt);;NumPy archive (*.npz)')
        if not path:
            return
        if not series:
            self._save(path, self.result)
            self.statusMessage.emit('exported %s' % os.path.basename(path))
            return
        # a file per value, _00, _01, ..., each with its value and files; and the chosen file: one table, a column per value
        root, ending = os.path.splitext(path)
        for k, ((name, value, result), files) in enumerate(zip(series, self.seriesFiles)):
            self._save('%s_%02d%s' % (root, k, ending), result, value=value, name=name, files=files)
        x, xlabel = self._xData(series[0][2])
        names = [name for name, _value, _result in series]
        I, err = np.array([r[1] for _n, _v, r in series]), np.array([r[2] for _n, _v, r in series])
        if ending.lower() == '.npz':
            np.savez(path, x=x, intensity=I, error=err, names=names, values=[v for _n, v, _r in series], provenance=json.dumps(self.settings))
        else:
            head = '\n'.join('%s: %s' % (key, json.dumps(value)) for key, value in sorted(self.settings.items()))
            np.savetxt(path, np.column_stack([x, *I, *err]), header=head + '\n%s  %s  %s' % (
                xlabel, '  '.join('I(%s)' % n for n in names), '  '.join('error(%s)' % n for n in names)))
        self.statusMessage.emit('exported %s and %d files, one per value' % (os.path.basename(path), len(series)))

    def _save(self, path, result, **extra):
        pos, I, err = result
        settings = dict(self.settings, **extra)
        if path.lower().endswith('.npz'):
            np.savez(path, position=pos, intensity=I, error=err, provenance=json.dumps(settings))
        else:
            x, xlabel = self._xData(result)
            head = '\n'.join('%s: %s' % (key, json.dumps(value)) for key, value in sorted(settings.items()))
            head += ('\n%s  %s  intensity  error' % (xlabel, '  '.join(self.resultNames)))
            np.savetxt(path, np.column_stack([x, pos[0], pos[1], pos[2], I, err]),
                       header=head)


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
        split.setSizes([510, 600, 520])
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

        Borrowed from a plotting script for CFMS sequences.  The point of the top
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

#: sections of the settings that check themselves (the tab takes a default for anything of the wrong kind)
SELF_CHECKED = ('point',)
_LEFT_OUT = object()


def checkedSettings(blob, example):
    """The settings `blob` without the entries that are not of the kind the window writes (`example`, what configDict()
    gives): a dict where a dict belongs, a number where a number belongs, and so on, inside dicts too. What is left out
    takes its default. Returns the settings and the names of what was left out. Entries the window does not write (other
    versions) are kept, and the sections in SELF_CHECKED are left to their tabs."""
    bad = []

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)

    def numbers(v, count=None):
        return isinstance(v, list) and all(number(x) for x in v) and (count is None or len(v) == count)

    def same(value, kind, name):
        if name == 'regions':
            ok = isinstance(value, list) and all(isinstance(r, dict) for r in value)
        elif name == 'panelCalibration':
            ok = isinstance(value, dict) and all(numbers(v, 2) if k == 'centre' else number(v) for k, v in value.items())
        elif isinstance(kind, bool):
            ok = isinstance(value, bool)
        elif isinstance(kind, (int, float)):
            ok = number(value)
        elif isinstance(kind, str):
            ok = isinstance(value, str)
        elif isinstance(kind, dict):
            if not isinstance(value, dict):
                ok = False
            else:
                out = {}
                for key, entry in value.items():
                    entry = same(entry, kind[key], name + '.' + key) if key in kind else entry
                    if entry is not _LEFT_OUT:
                        out[key] = entry
                return out
        elif isinstance(kind, list):
            ok = isinstance(value, list) and (not kind or not numbers(kind) or numbers(value, len(kind)))
        else:
            ok = True
        if not ok:
            bad.append(name)
            return _LEFT_OUT
        return value

    out = {}
    for key, value in blob.items():
        value = value if key in SELF_CHECKED or key not in example else same(value, example[key], key)
        if value is not _LEFT_OUT:
            out[key] = value
    return out, bad


class MainWindow(QtWidgets.QMainWindow):

    def __init__(self, folder=''):
        useQtBackend()
        super(MainWindow, self).__init__()
        self.ds = None
        self.series = None      # the values of a series (Files tab, "Series..."): parameter, tolerance, groups, left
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
        from DMCpyZEBRA.gui import pointTab                 # scans of the single detector (.ccl), its own module
        self.pointTab = pointTab.PointTab(self)
        # in the order of the work: look at the data, pick two reflections,
        # then refine
        self.allTabs = [self.filesTab, self.sampleTab, self.viewerTab, self.ubTab, self.integrateTab,
                        self.plannerTab, self.detectorTab, self.interactiveTab,
                        self.cut2DTab, self.cut1DTab, self.pointTab,
                        self.measurementTab]
        # Files and Sample on top, then one tab for each detector with the tabs of its work below
        self.detector2DTabs = QtWidgets.QTabWidget()
        for w, name in zip(self.allTabs, ['Files', 'Sample', '3D viewer', 'UB', 'Integrate', 'Planner',
                                          'Detector', 'Interactive',
                                          '2D cut', '1D cut', 'Point detector',
                                          'Measurement']):
            if w is self.measurementTab and not SHOW_MEASUREMENT:
                continue
            if w in (self.filesTab, self.sampleTab):
                self.tabs.addTab(w, name)
            elif w is self.pointTab:
                self.tabs.addTab(self.detector2DTabs, '2D detector')
                self.tabs.addTab(w, name)
            else:
                self.detector2DTabs.addTab(w, name)
        for button in (self.plannerTab.addRegionButton, self.plannerTab.dragButton):
            button.setVisible(SHOW_MEASUREMENT)
        self.setCentralWidget(self.tabs)

        self.status = StatusBar(self)       # the long messages and the fixed line never share space
        self.setStatusBar(self.status)
        self.statusLabel = ElidedLabel(flatPanel.STATUS)
        self.status.addPermanentWidget(self.statusLabel)
        # what the area detector's numbers are not: not said on the tab of the single detector
        self.tabs.currentChanged.connect(lambda i: self.statusLabel.setVisible(self.tabs.widget(i) is not self.pointTab))
        for w in self.allTabs:
            w.statusMessage.connect(self._status)
        self.filesTab.dataLoaded.connect(self._dataLoaded)
        self.sampleTab.ubChanged.connect(self._ubChanged)
        self.sampleTab.ubChanged.connect(self.plannerTab.sampleChanged)
        for w in self.sampleTab.cellEdits:
            w.valueChanged.connect(self.plannerTab.sampleChanged)
        for w in (self.sampleTab.p1Edit, self.sampleTab.p2Edit, self.sampleTab.hkl1Edit, self.sampleTab.hkl2Edit):
            w.textChanged.connect(self.plannerTab.sampleChanged)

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
        self._natural = QtWidgets.QApplication.font()
        self.fontsDialog = QtWidgets.QDialog(self)
        self.fontsDialog.setWindowTitle('Fonts')
        form = QtWidgets.QFormLayout(self.fontsDialog)
        self.windowFont = spin(0, 0, 40, 1, None, 70)
        self.windowFont.setToolTip('Size of the text in the windows, at once.  0 = the size the program started with.')
        self.figureFont = spin(0, 0, 40, 1, None, 70)
        self.figureFont.setToolTip('Size of the text in the figures, from the next figure on.  0 = the default (10 points).')
        for w in (self.windowFont, self.figureFont):
            w.valueChanged.connect(self.setFonts)
        form.addRow('Windows (points)', self.windowFont)
        form.addRow('Figures (points)', self.figureFont)
        button = QtWidgets.QPushButton('Fonts')
        button.setToolTip('The font size of the windows and of the figures.')
        button.clicked.connect(self.fontsDialog.show)
        self.menuBar().setCornerWidget(button)

    def setFonts(self, *_):
        FONTS['window'], FONTS['figure'] = float(self.windowFont.value()), float(self.figureFont.value())
        font = QtGui.QFont(self._natural)
        if FONTS['window']:
            font.setPointSizeF(FONTS['window'])
        QtWidgets.QApplication.setFont(font)
        applyStyle()

    def about(self):
        import DMCpyZEBRA as DMCpy
        try:
            from DMCpyZEBRA import _numba
            numba = 'yes' if _numba.HAS_NUMBA else 'no'
        except ImportError:
            numba = 'not available'
        QtWidgets.QMessageBox.information(
            self, APP_NAME,
            '%s\n\nQt binding : %s\nnumpy      : %s\nmatplotlib : %s\n'
            'DMCpy      : %s\nnumba      : %s'
            % (__doc__.strip().splitlines()[0], QT_BINDING, np.__version__,
               matplotlib.__version__, os.path.dirname(DMCpy.__file__), numba))

    def showTab(self, widget):
        """Bring the tab `widget` forward, with the tab of its detector if it is one of those."""
        if self.detector2DTabs.indexOf(widget) >= 0:
            self.detector2DTabs.setCurrentWidget(widget)
            widget = self.detector2DTabs
        self.tabs.setCurrentWidget(widget)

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
        self.calibrationNote, self.sampleTab.cellNote = flatPanel.note([df.panelGeometry for df in ds if hasattr(df, 'panelGeometry')]), ''
        self.refreshStatus()
        dmccore.usePanel(ds[0])
        self.series = None
        df = ds[0]
        cell = getattr(df.sample, 'unitCell', None)
        if cell is not None and np.size(cell) >= 6:
            self.sampleTab.setUnitCell(np.ravel(cell)[:6])
        self.sampleTab.dataReplaced()
        self.ubTab.dataReplaced()
        fileUB = self.sampleTab.applyFileUB(quiet=True)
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
            tab.result = tab.seriesResult = None
            tab.canvas.clear()
            tab.canvas.draw()
        segments = self.plannerTab.measuredSegments()
        if segments:
            self.plannerTab.a3Start.setValue(min(s[0] for s in segments))
            self.plannerTab.a3Stop.setValue(max(s[1] for s in segments))
        self._status('%d files loaded, lambda = %.4f AA%s'
                     % (len(ds), df.wavelength, '; the UB of the file is applied' if fileUB else ''))
        self._frameNotes(ds)

    def _frameNotes(self, ds, most=8):
        """What is wrong with the frames of the loaded files, in one box."""
        found = [d for d in ds if d.remark]
        text = []
        if found:
            lines = ['%s: %s' % (os.path.basename(d.fileName), d.remark if len(d.remark) < 400 else d.remark[:400] + ' ...')
                     for d in found[:most]]
            if len(found) > most:
                lines.append('and %d more files; the remarks of all are in the Files tab.' % (len(found) - most))
            text.append('What was found in the frames:\n\n%s' % '\n'.join(lines))
            anyway = [os.path.basename(d.fileName) for d in found if d.useBadFrames]
            if anyway:
                text.append('Loaded anyway (%s): all frames with a monitor are used, also the ones listed.' % (
                    ', '.join(anyway[:most]) + (', ...' if len(anyway) > most else '')))
            if len(anyway) < len(found):
                text.append('Frames with a wrong angle or monitor%s are left out.' % (' in the other files' if anyway else ''))
        if ds.parkedApart():
            text.append(ds.parkedApart() + '.')
        if text:
            noteBox(self, APP_NAME, 'The files are loaded.\n\n' + '\n\n'.join(text))

    def refreshStatus(self):
        """The status line under the figures and in the status bar: the calibration of the panel and the cell, when they say anything."""
        flatPanel.NOTE = '; '.join(w for w in (getattr(self, 'calibrationNote', ''), getattr(self.sampleTab, 'cellNote', '')) if w)
        replaced = getattr(self, 'replacedNote', '')        # (ZEBRA) an old typed distance, until a calibration is applied
        self.statusLabel.setText(flatPanel.status(flatPanel.NOTE) + ('; ' + replaced if replaced else ''))

    def _ubChanged(self):
        """A new orientation: what was made in H K L with the old one is not
        stale but wrong, so it goes. What was made in Q stays."""
        self.refreshStatus()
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
        import DMCpyZEBRA as DMCpy
        df = self.ds[0]
        info = {'DMCpy': DMCpy.__version__, 'exported': datetime.datetime.now().isoformat(timespec='seconds'),
                'files': [os.path.basename(d.fileName) for d in self.ds],
                'wavelength': float(df.wavelength),
                'unitCell': [float(v) for v in np.ravel(df.sample.unitCell)],
                'UB': np.asarray(df.sample.UB, dtype=float).tolist() if self.sampleTab.ubApplied else None,
                'sampleHeight_m': float(df.sampleOffsetZ), 'twoThetaZero_deg': float(df.twoThetaOffset),
                'intensityPerMonitor': float(self.sampleTab.monitorScale.value()),
                'geometry': flatPanel.UNVERIFIED, 'efficiency': flatPanel.EFFICIENCY,
                'panelCalibration': dict(flatPanel.CALIBRATION), 'note': flatPanel.NOTE}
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
                         'p1': s.p1Edit.text(), 'p2': s.p2Edit.text(), 'filled': s.filledSettings()},
                'planner': {'mode': self.plannerTab.orientCombo.currentIndex(),
                            'cell': [w.value() for w in self.plannerTab.cellEdits],
                            'p1': self.plannerTab.p1Edit.text(), 'p2': self.plannerTab.p2Edit.text(),
                            'a3shift': self.plannerTab.a3Shift.value(),
                            'wavelength': self.plannerTab.wavelengthEdit.text(),
                            'follow': self.plannerTab.follow,
                            'alRings': self.plannerTab.alRings.isChecked(),
                            'cuRings': self.plannerTab.cuRings.isChecked()},
                'ubSearch': self.ubTab.searchSettings(),
                'integrate': self.integrateTab.settings(),
                'regions': [dict(r) for r in self.regions],
                'panelCalibration': dict(flatPanel.CALIBRATION),
                'ubPredict': self.ubTab.predictSettings(),
                'point': self.pointTab.settings(),
                'ubRefine': self.ubTab.refineChoices(),
                'fonts': dict(FONTS),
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

    def applyConfig(self, blob, method=False):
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
        flatPanel.CALIBRATION.clear()
        saved = dict(blob.get('panelCalibration', {}))
        typed = saved.pop('distance', None)
        flatPanel.CALIBRATION.update(saved)
        if typed is not None:       # (ZEBRA) settings of before the change of the distance: an absolute distance is not used
            self.replacedNote = 'the typed distance of the saved settings, %g mm, is not used: distance = file %s %g mm' % (
                float(typed), '-' if flatPanel.DISTANCE_CHANGE < 0 else '+', abs(flatPanel.DISTANCE_CHANGE))
            self.status.showMessage(self.replacedNote, 30000)
            self.refreshStatus()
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
        s.setFilledSettings(d.get('filled'))
        s.updateProjectionLabel()
        p, d = self.plannerTab, blob.get('planner', {})
        cell = d.get('cell')
        p._filling = True
        try:
            if cell and len(cell) == 6:
                for w, v in zip(p.cellEdits, cell):
                    w.setValue(float(v))
            p.p1Edit.setText(d.get('p1', ''))
            p.p2Edit.setText(d.get('p2', ''))
        finally:
            p._filling = False
        p._setFollow(d['follow'] if 'follow' in d else not (d.get('p1') or d.get('p2')))
        if p.follow:
            p._fill()
        p.alRings.setChecked(bool(d.get('alRings', False)))
        p.cuRings.setChecked(bool(d.get('cuRings', False)))
        p.a3Shift.setValue(float(d.get('a3shift', 0.0)))
        p.wavelengthEdit.setText(d.get('wavelength', ''))
        p.orientCombo.setCurrentIndex(min(max(int(d.get('mode', 0)), 0), p.orientCombo.count() - 1))
        self.regions[:] = [dict(r) for r in blob.get('regions', [])]
        self.ubTab.setPredictSettings(blob.get('ubPredict', {}))
        self.pointTab.applySettings(blob.get('point', {}))
        self.ubTab.setRefineChoices(blob.get('ubRefine', {}))
        self.windowFont.setValue(int(blob.get('fonts', {}).get('window', 0)))
        self.figureFont.setValue(int(blob.get('fonts', {}).get('figure', 0)))
        self.ubTab.setSearchSettings(blob.get('ubSearch', {}))
        self.integrateTab.setSettings(blob.get('integrate', {}), method=method)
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
                blob = json.load(fh)
        except (IOError, OSError, ValueError):
            return
        self.applySettingsFile(blob, self.configPath())

    def applySettingsFile(self, blob, path, method=False):
        """Apply settings read from `path`, whatever is in them: what is not of the kind the window writes takes its
        default, and if they still cannot be applied, all take their defaults. The message says which. Returns it, or
        '' when all were used. With method (Load settings..., not the start) the Integrate tab takes the saved method."""
        defaults = self.configDict()
        name = os.path.basename(path)
        if isinstance(blob, dict):
            blob, bad = checkedSettings(blob, defaults)
            note = 'settings in %s: %s could not be used, the defaults are used instead' % (name, ', '.join(bad))
        else:
            blob, bad = dict(defaults), True
            note = 'settings in %s: the file holds no settings, the defaults are used' % name
        try:
            self.applyConfig(blob, method)
        except Exception:
            failure = traceback.format_exc()
            sys.stderr.write(failure)
            self.applyConfig(defaults)
            bad = True
            note = 'settings in %s could not be applied (%s), the defaults are used' % (name, failure.strip().splitlines()[-1])
        if not bad:
            return ''
        sys.stderr.write(note + '\n')
        self.status.showMessage(note, 60000)
        return note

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
            height, zero = float(blob.get('sampleHeight_m', 0.0)), float(blob.get('twoThetaZero_deg', 0.0))
        except (IOError, OSError, ValueError, KeyError, TypeError) as exc:
            errorBox(self, APP_NAME, 'Could not read a UB from that file:\n%s' % exc)
            return
        # checked before anything is set
        problem = zebraUB.problem(ub / (2.0 * np.pi), cell, placeholder=False)
        if not problem and not (np.isfinite(height) and np.isfinite(zero)):
            problem = 'the sample height and the 2theta zero must be finite numbers'
        if problem:
            errorBox(self, APP_NAME, '%s: %s.\n\nIt is not applied.' % (os.path.basename(path), problem))
            return
        df = self.ds[0]
        notes = []
        if abs(float(blob.get('wavelength', df.wavelength)) - float(df.wavelength)) > 1e-3:
            notes.append('it was saved at %.4f AA and the data are at %.4f AA (a UB does not depend on the '
                         'wavelength, but a refined cell or zero may)' % (blob['wavelength'], df.wavelength))
        if list(blob.get('files', [])) != [os.path.basename(d.fileName) for d in self.ds]:
            notes.append('it was saved for other files; it only holds if the crystal has not been touched since')
        # (ZEBRA) the panel calibration the UB was refined on, when it is not the one in use
        calibration = None
        if not flatPanel.CYLINDER and blob.get('panelCalibration') is not None:
            try:
                calibration = flatPanel.readCalibration(blob['panelCalibration'], self.ds)
            except (TypeError, ValueError) as exc:
                notes.append('its panel calibration cannot be put on these files (%s); the UB goes on the calibration in use'
                             % exc)
            else:
                if flatPanel.sameCalibration(calibration, flatPanel.CALIBRATION):
                    calibration = None
        if notes and not confirmBox(self, APP_NAME, 'About this UB:\n- ' + '\n- '.join(notes) + '\n\nApply it?'):
            return
        if calibration is not None and not confirmBox(
                self, APP_NAME, '%s was saved with another calibration of the panel than the one in use:\n'
                '  in the file: %s\n  in use:      %s\n\nPut the calibration of the file on the loaded files before the UB, so '
                'that the UB is on the panel it was refined on?\n(No: the UB goes on the calibration in use.)'
                % (os.path.basename(path), flatPanel.describe(calibration), flatPanel.describe(flatPanel.CALIBRATION))):
            calibration = None
        # what applying the UB changes, given back if it fails (applyToDataSet itself changes nothing then)
        before = [(d.sampleOffsetZ, d.twoThetaOffset, flatPanel.calibrationOf(d) if hasattr(d, 'panelGeometry') else None)
                  for d in self.ds]
        beforeCalibration, beforeNote = dict(flatPanel.CALIBRATION), getattr(self, 'calibrationNote', '')
        if calibration is not None:
            try:
                with Busy(self, 'putting the panel calibration of the UB file on the files'):
                    for d in self.ds:
                        flatPanel.recalibrate(d, calibration)
            except Exception:
                reportException(self, 'Putting the panel calibration of the UB file on the files')
                return
            # every file loaded later is made the same way, and the status line says so (provisional)
            flatPanel.CALIBRATION.clear()
            flatPanel.CALIBRATION.update(calibration)
            self.calibrationNote = flatPanel.note([d.panelGeometry for d in self.ds if hasattr(d, 'panelGeometry')])
            self.refreshStatus()
        try:
            projection = blob.get('projection') or UB.planeVectors(ub)
            for d in self.ds:
                d.sampleOffsetZ = height
                d.twoThetaOffset = zero
            UB.applyToDataSet(self.ds, {'ub': ub, 'cell': cell}, projection[0], projection[1])
        except Exception:
            for d, (h, z, _calibration) in zip(self.ds, before):
                d.sampleOffsetZ, d.twoThetaOffset = h, z
            if calibration is not None:         # (ZEBRA) and the calibration put on for this UB
                for d, (_h, _z, old) in zip(self.ds, before):
                    flatPanel.recalibrate(d, old)
                flatPanel.CALIBRATION.clear()
                flatPanel.CALIBRATION.update(beforeCalibration)
                self.calibrationNote = beforeNote
                self.refreshStatus()
            reportException(self, 'Loading the UB')
            return
        s = self.sampleTab
        # before the cell is set: its signal refreshes the label and rewrites vectors when there is no UB
        s.projection = ([float(v) for v in projection[0]], [float(v) for v in projection[1]])
        s.ubApplied = True
        s.ubSource = 'loaded from %s (%s)' % (os.path.basename(path), blob.get('source') or 'no source given')
        s.setUnitCell(cell)
        s.height.setValue(1e3 * float(self.ds[0].sampleOffsetZ))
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
                blob = json.load(fh)
        except (IOError, OSError, ValueError) as exc:
            errorBox(self, APP_NAME, 'Could not load settings:\n%s' % exc)
            return
        note = self.applySettingsFile(blob, path, method=True)
        if note:
            noteBox(self, APP_NAME, note[0].upper() + note[1:] + '.')
        else:
            self._status('settings loaded')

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
    from DMCpyZEBRA import _numba
    threading.Thread(target=_numba.warmup, daemon=True).start()
    win = MainWindow(folder)
    win.autosave = True
    win.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
