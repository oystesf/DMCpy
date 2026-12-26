# SPDX-License-Identifier: GPL-3.0-or-later
"""Point-detector scans of ZEBRA: the .ccl and .dat files that NICOS writes.

Both have a header of `name = value` lines, then `#data`. In a .ccl file one
block per scan follows:

    number  h  k  l  the angles at the centre of the scan  two more numbers
    points  step  monitor  T  B  date  time  motor  step
    the counts, ten to a line, one per point

The angles are gamma, omega, nu in normal-beam mode (zebramode = nb) and
2theta, omega, chi, phi in bisecting mode (bi). The two numbers after them are
kept as they are (`extra`). The motor is om, or o2t (omega with 2theta), and
the omega of each point is the centre plus or minus whole steps.

A .dat file holds one scan of any motor:

    Scanning Variables: om, Steps: 0.2
    43 Points, Mode: Monitor, Preset 5000.000000
    NP  om  Counts  Monitor1  Proton  Time
    one line per point measured
    END-OF-DATA

Counts are kept as counted; `PointScan.normalised` gives them per a monitor.

Written for DMCpyZEBRA from the files themselves. Its numbers are compared with
pyzebra 0.7.12, run as a separate program; pyzebra is not imported here.
"""
import os
import re

import numpy as np

from DMCpyZEBRA import zebraUB

#: the monitor that counts are given per, unless another is chosen
MONITOR = 100000.0

#: the angles of the first line of a scan, in the order of the file
ANGLES = {'nb': ('gamma', 'omega', 'nu'), 'bi': ('twoTheta', 'omega', 'chi', 'phi')}

#: the motors of a scan that move omega
OMEGA_MOTORS = ('om', 'o2t')

#: header names of the cell, in order
CELL_NAMES = ('a', 'b', 'c', 'alpha', 'beta', 'gamma')

#: what a scanned motor is, for the axis of a plot: name and unit
QUANTITIES = {'om': ('omega', 'deg'), 'o2t': ('omega', 'deg'), 'phi': ('phi', 'deg'), 'chi': ('chi', 'deg'),
              'nu': ('nu', 'deg'), 'se_mf': ('field', 'T'), 'mf': ('field', 'T'), 'tt': ('temperature', 'K'),
              'temp': ('temperature', 'K')}
#: which angle a motor moves
MOTOR_ANGLES = {'om': 'omega', 'o2t': 'omega', 'phi': 'phi', 'chi': 'chi', 'nu': 'nu'}
#: the columns of a .dat file that give the temperature and the field, when they are scanned
TEMPERATURE_COLUMNS, FIELD_COLUMNS = ('tt', 'temp'), ('se_mf', 'mf')


class CclError(ValueError):
    """A .ccl file that cannot be read, with the line where it fails."""


class _Unfinished(CclError):
    """The file ends inside a scan: NICOS writes the first line of a scan when it starts, the rest when it ends."""


class PointScan(object):
    """One scan of a .ccl or .dat file, as counted.

    number (as in the file; 0 for a .dat file), hkl (3 floats, nan when not known), integral (all three whole
    numbers), mode ('nb' or 'bi'), angles ({name: value at the centre}), extra (the numbers after the angles of a .ccl
    scan), points, step (of the motor), monitor, temperature (K), field (T), time (text), motor (the scanned motor),
    x (its value at each point), omega (one per point, degrees), counts (one per point), source (the PointFile).
    export: whether it is written (False once merged into another scan). A scan that others were merged into
    (cclMerge) holds the merged points per monitor MONITOR, with their own errors and what one count is of each
    (countScale); `original` keeps what it was.
    """

    def __init__(self, source, number, hkl, angles, extra, points, step, monitor, temperature, field, time, motor,
                 counts, x=None):
        self.source = source
        self.number = number
        self.hkl = np.asarray(hkl, dtype=float)
        self.integral = bool(np.all(self.hkl == np.round(self.hkl)))
        self.mode = source.mode
        self.angles = angles
        self.extra = extra
        self.points = points
        self.step = step
        self.monitor = monitor
        self.temperature = temperature
        self.field = field
        self.time = time
        self.motor = motor
        self.counts = np.asarray(counts, dtype=float)
        if x is None:
            half = (points - 1) / 2.0 * step          # evenly from the centre - half to the centre + half
            x = np.linspace(angles['omega'] - half, angles['omega'] + half, points)
        self.x = np.asarray(x, dtype=float)
        self.omega = self.x if motor in OMEGA_MOTORS else np.full(points, angles['omega'])
        self.export = True
        self.givenErrors = None      # errors of merged points; None: from the counts
        self.givenScale = None       # one count of each merged point in its counts; None: 1
        self.original = None         # (x, counts, givenErrors, monitor, givenScale) before the first merge
        self.merged = []             # the scans merged into this one
        self.scanned = {motor: (self.x, step)}    # every scanned motor: its values and step (a .dat file may have more)

    def useMotor(self, motor):
        """Make another scanned motor of the scan its x (a .dat file that scans more than one); ValueError if the scan
        did not scan it, or was merged (its points then belong to the motor it was merged along)."""
        if motor not in self.scanned:
            raise ValueError('%s did not scan %s; it scanned %s' % (self.source.name, motor, ', '.join(self.scanned)))
        if motor != self.motor and (self.merged or self.original is not None):
            raise ValueError('%s scan %d has scans merged into it along %s' % (self.source.name, self.number, self.motor))
        values, step = self.scanned[motor]
        self.motor, self.x, self.step = motor, np.asarray(values, dtype=float), step
        self.omega = self.x if motor in OMEGA_MOTORS else np.full(self.points, self.angles['omega'])

    def setPoints(self, x, counts, errors, monitor, scale=None):
        """Replace the points (merging, restoring); errors None: from the counts; scale (one count of each point in its
        counts) None: 1."""
        self.x, self.counts = np.asarray(x, dtype=float), np.asarray(counts, dtype=float)
        self.givenErrors = None if errors is None else np.asarray(errors, dtype=float)
        self.givenScale = None if scale is None else np.asarray(scale, dtype=float)
        self.monitor, self.points = monitor, len(self.x)
        self.omega = self.x if self.motor in OMEGA_MOTORS else np.full(self.points, self.angles['omega'])

    def quantity(self):
        """What the motor moves, for the axis of a plot: name and unit."""
        return QUANTITIES.get(self.motor, (self.motor, ''))

    def errors(self):
        """The error of each count: its square root, and 1 where nothing was counted (of a merged point: its own)."""
        if self.givenErrors is not None:
            return self.givenErrors
        return np.sqrt(np.maximum(self.counts, 1.0))

    def normalised(self, monitor=MONITOR):
        """(counts, errors) per `monitor` instead of per the scan's own."""
        scale = float(monitor) / self.monitor
        return self.counts * scale, self.errors() * scale

    def countScale(self, monitor=MONITOR):
        """What one count is at each point, per `monitor`: monitor / the monitor of the scan. Of a merged point, the summed
        counts of its points over their summed monitors, monitor / the summed monitors, so that its variance is this times
        its expected counts per monitor."""
        scale = np.ones(self.points) if self.givenScale is None else self.givenScale
        return scale * (float(monitor) / self.monitor)

    def hklText(self):
        """hkl as whole numbers when they are, else with two decimals; '' when not known."""
        if not np.all(np.isfinite(self.hkl)):
            return ''
        if self.integral:
            return ' '.join('%d' % v for v in np.round(self.hkl))
        return ' '.join('%.2f' % v for v in self.hkl)


class PointFile(object):
    """A .ccl or .dat file: path, header ({name: text, None for UNKNOWN}), mode, wavelength (AA), cell (6 floats or
    None), UB (3 x 3 without 2 pi, or None), temperature, field, scans, and notes on what was left out."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.header = {}
        self.scans = []
        self.notes = []

    def _number(self, name):
        value = self.header.get(name)
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            raise CclError('%s: %s = %r is not a number' % (self.name, name, value))

    def ubProblem(self):
        """Why the UB of the file cannot be used for hkl, or ''."""
        if self.UB is None:
            return 'the file has no UB'
        if self.cell is None:
            return 'the file has no cell'
        return zebraUB.problem(self.UB, self.cell)


CclFile = PointFile


def _ubOf(header, name):
    """The UB of the header: one line UB = (9 numbers), or three lines ub1j, ub2j, ub3j of three."""
    if header.get('UB') is not None:
        values = header['UB'].strip().strip('()[]').replace(',', ' ').split()
        if len(values) != 9:
            raise CclError('%s: UB has %d numbers, not 9' % (name, len(values)))
        return np.array([float(v) for v in values]).reshape(3, 3)
    rows = [header.get('ub%dj' % i) for i in (1, 2, 3)]
    if all(r is not None for r in rows):
        try:
            return np.array([[float(v) for v in r.split()] for r in rows]).reshape(3, 3)
        except ValueError:
            raise CclError('%s: ub1j, ub2j, ub3j are not three numbers each' % name)
    return None


def _readHeader(ccl, lines):
    """Read the header into ccl, and return the index of the first line after #data."""
    for i, line in enumerate(lines):
        if line.strip().lower().startswith('#data'):
            break
        if '=' not in line:
            continue
        name, value = line.split('=', 1)
        value = value.strip()
        ccl.header[name.strip()] = None if value == 'UNKNOWN' else value
    else:
        raise CclError('%s: no #data line' % ccl.name)
    mode = ccl.header.get('zebramode', ccl.header.get('zebra_mode')) or 'nb'
    if mode not in ANGLES:
        raise CclError('%s: zebramode = %r is neither nb nor bi' % (ccl.name, mode))
    ccl.mode = mode
    ccl.wavelength = ccl._number('wavelength')
    cell = [ccl._number(n) for n in CELL_NAMES]
    ccl.cell = None if None in cell else np.array(cell)
    ccl.UB = _ubOf(ccl.header, ccl.name)
    ccl.temperature = ccl._number('temperature')
    ccl.field = ccl._number('magnetic_field')
    return i + 1


def _readScan(ccl, lines, i):
    """Read the scan that starts at line i; return it and the index of the line after it."""
    where = lambda j: '%s, line %d' % (ccl.name, j + 1)
    names = ANGLES[ccl.mode]
    words = lines[i].split()
    if len(words) < 4 + len(names):
        raise CclError('%s: a scan line needs a number, h, k, l and %d angles: %r' % (where(i), len(names), lines[i]))
    try:
        number = int(words[0])
        hkl = [float(w) for w in words[1:4]]
        angles = dict(zip(names, [float(w) for w in words[4:4 + len(names)]]))
        extra = [float(w) for w in words[4 + len(names):]]
    except ValueError:
        raise CclError('%s: not a scan line: %r' % (where(i), lines[i]))
    if _ended(lines, i + 1):
        raise _Unfinished('the file ends after its first line')
    words = lines[i + 1].split()
    try:
        points, step, monitor, temperature, field = int(words[0]), float(words[1]), float(words[2]), float(words[3]), \
            float(words[4])
        time, motor = words[5] + ' ' + words[6], words[7]
    except (ValueError, IndexError):
        raise CclError('%s: not the second line of a scan: %r' % (where(i + 1), lines[i + 1]))
    if motor not in OMEGA_MOTORS:
        raise CclError('%s: scan %d moves %s; only omega scans (om, o2t) can be read' % (where(i + 1), number, motor))
    if points < 1 or monitor <= 0:
        raise CclError('%s: scan %d has %d points and monitor %g' % (where(i + 1), number, points, monitor))
    counts, j = [], i + 2
    while len(counts) < points:
        if _ended(lines, j):
            raise _Unfinished('the file ends after %d of its %d counts' % (len(counts), points))
        if not lines[j].strip():
            raise CclError('%s: scan %d has %d of its %d counts' % (where(j - 1), number, len(counts), points))
        try:
            counts.extend(float(w) for w in lines[j].split())
        except ValueError:
            raise CclError('%s: scan %d: not a line of counts: %r' % (where(j), number, lines[j]))
        j += 1
    if len(counts) != points:
        raise CclError('%s: scan %d has %d counts for %d points' % (where(j - 1), number, len(counts), points))
    scan = PointScan(ccl, number, hkl, angles, extra, points, step, monitor, temperature, field, time, motor, counts)
    return scan, j


def _ended(lines, j):
    """Whether nothing but blank lines is left from line j on."""
    return all(not line.strip() for line in lines[j:])


def readCcl(path):
    """The CclFile of a .ccl file; CclError says where it cannot be read. A scan that the file ends inside (stopped
    before NICOS wrote its counts) is left out, and a note says so."""
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        lines = fh.read().splitlines()
    ccl = CclFile(path)
    i = _readHeader(ccl, lines)
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        try:
            scan, i = _readScan(ccl, lines, i)
        except _Unfinished as unfinished:
            words = lines[i].split()
            ccl.notes.append('scan %s (%s) at the end of the file is not finished and is left out: %s'
                             % (words[0], ' '.join(words[1:4]), unfinished))
            break
        ccl.scans.append(scan)
        if np.any(scan.counts < 0):
            ccl.notes.append('scan %d has negative counts at %d points, which cannot be counted: read as they are'
                             % (scan.number, np.count_nonzero(scan.counts < 0)))
    return ccl


def _median(columns, names, otherwise):
    """The median of the first of these columns there is, else `otherwise`."""
    for name in names:
        if name in columns:
            return float(np.median(columns[name]))
    return otherwise


def readDat(path):
    """The PointFile of a NICOS .dat file, with its one scan. The motor is the first scanned variable with a step (the
    first one when none has), the counts the Counts column, the monitor the preset. A scan stopped before its planned
    points keeps those it has, and a note says so."""
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        lines = fh.read().splitlines()
    dat = PointFile(path)
    i = _readHeader(dat, lines)
    where = lambda j: '%s, line %d' % (dat.name, j + 1)
    while i < len(lines) and not lines[i].strip():
        i += 1
    found = re.match(r'\s*Scanning Variables:\s*(.*),\s*Steps:\s*(.*)$', lines[i]) if i < len(lines) else None
    if not found:
        raise CclError('%s: no "Scanning Variables: ..., Steps: ..." line after #data' % where(min(i, len(lines) - 1)))
    variables = [v.strip().lower() for v in found.group(1).split(',')]
    try:
        steps = [float(s) for s in found.group(2).replace(',', ' ').split()]
    except ValueError:
        raise CclError('%s: the steps are not numbers: %r' % (where(i), found.group(2)))
    if len(steps) != len(variables):
        raise CclError('%s: %d scanned variables and %d steps' % (where(i), len(variables), len(steps)))
    found = re.match(r'\s*(\d+)\s+Points,\s*Mode:\s*(\w+),\s*Preset\s+(\S+)', lines[i + 1]) if i + 1 < len(lines) else None
    if not found:
        raise CclError('%s: no "N Points, Mode: ..., Preset ..." line' % where(i + 1))
    planned, mode, preset = int(found.group(1)), found.group(2), float(found.group(3))
    if mode != 'Monitor' or preset <= 0:
        raise CclError('%s: counted in mode %s, preset %g; only scans counted to a monitor can be read'
                       % (where(i + 1), mode, preset))
    names = [n.lower() for n in lines[i + 2].split()] if i + 2 < len(lines) else []
    missing = [n for n in ['counts'] + variables if n not in names]
    if missing:
        raise CclError('%s: the columns %s are missing from %r' % (where(i + 2), ', '.join(missing), names))
    rows = []
    for j in range(i + 3, len(lines)):
        if 'END-OF-DATA' in lines[j]:
            break
        if not lines[j].strip():
            continue
        try:
            row = [float(w) for w in lines[j].split()]
        except ValueError:
            raise CclError('%s: not a line of numbers: %r' % (where(j), lines[j]))
        if len(row) != len(names):
            raise CclError('%s: %d numbers for %d columns' % (where(j), len(row), len(names)))
        rows.append(row)
    if not rows:
        dat.notes.append('the scan has no points')
        return dat
    columns = dict(zip(names, np.array(rows).T))
    moving = [v for v, s in zip(variables, steps) if s != 0]
    motor = (moving or variables)[0]
    if len(rows) < planned:
        dat.notes.append('the scan stopped after %d of its %d points' % (len(rows), planned))
    h = dat.header
    header = lambda name: dat._number(name) if h.get(name) is not None else np.nan
    if dat.mode == 'nb':
        gamma = dat._number('gamma_angle') if h.get('gamma_angle') is not None else header('twotheta')
        angles = {'gamma': gamma, 'omega': _median(columns, ['om'], header('omega')),
                  'nu': _median(columns, ['nu'], header('nu'))}
    else:
        angles = {'twoTheta': header('twotheta'), 'omega': _median(columns, ['om'], header('omega')),
                  'chi': _median(columns, ['chi'], header('chi')), 'phi': _median(columns, ['phi'], header('phi'))}
    hkl = [_median(columns, [n], np.nan) for n in 'hkl']
    temperature = _median(columns, TEMPERATURE_COLUMNS, header('temperature'))
    field = _median(columns, FIELD_COLUMNS, header('magnetic_field'))
    scan = PointScan(dat, 0, hkl, angles, [], len(rows), steps[variables.index(motor)], preset, temperature, field,
                     h.get('date') or '', motor, columns['counts'], x=columns[motor])
    scan.scanned = {v: (columns[v], s) for v, s in zip(variables, steps)}
    dat.scans.append(scan)
    if np.any(scan.counts < 0):
        dat.notes.append('the scan has negative counts at %d points, which cannot be counted: read as they are'
                         % np.count_nonzero(scan.counts < 0))
    return dat


def readPointFile(path):
    """readCcl for a .ccl file, readDat for a .dat file."""
    if path.lower().endswith('.dat'):
        return readDat(path)
    return readCcl(path)
