# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading ZEBRA area-detector files, normal beam ('nb') and bisecting ('bi').

Everything is given as it is stored. A file that does not have what a scan must
have is refused with ZebraFileError, which names the key and the file. Frames
whose angle or monitor cannot be right are named, in `ZebraScan.report()` and a
warning; they are not sorted, corrected or removed. `ZebraScan.good` leaves
them out for whoever asks, and leaves out all frames of a scan whose frames
cannot be judged.

A scan that was stopped has one more point in its lists than it has frames.
It is loaded with its frames, and this is said.

Nothing here turns a pixel into an angle or an hkl.
"""
import operator
import os
import warnings
from collections import namedtuple

import h5py
import numpy as np

DETECTOR = 'entry1/ZEBRA/area_detector2/'
COUNTS = DETECTOR + 'data'
WAVELENGTH = 'entry1/ZEBRA/monochromator/wavelength'
MONITOR = 'entry1/control/Monitor'
TIME = 'entry1/control/time'
ANGLES = {'omega': 'entry1/sample/rotation_angle', 'phi': 'entry1/sample/phi', 'chi': 'entry1/sample/chi'}
#: the link by which a file says which angle is scanned
SCAN_LINKS = {'omega': 'rotation_angle', 'phi': 'phi', 'chi': 'chi'}
COLUMNS, ROWS = 256, 128

#: a value per frame that is meant to stay the same, and how much it may differ from frame to frame
CONSTANT = {WAVELENGTH: 5e-4, DETECTOR + 'distance': 0.02, DETECTOR + 'polar_angle': 0.02,
            DETECTOR + 'tilt_angle': 0.02, DETECTOR + 'x_pixel_size': 1e-4, DETECTOR + 'y_pixel_size': 1e-4,
            DETECTOR + 'x_pixel_offset': 1e-3, DETECTOR + 'y_pixel_offset': 1e-3}
POSITIVE = {WAVELENGTH, DETECTOR + 'distance', DETECTOR + 'x_pixel_size', DETECTOR + 'y_pixel_size'}
UNITS = {WAVELENGTH: ('A', 'Angstrom', 'angstrom', 'AA', 'Å'), DETECTOR + 'distance': ('mm',),
         DETECTOR + 'x_pixel_size': ('mm',), DETECTOR + 'y_pixel_size': ('mm',)}
UNITS.update({key: ('degree', 'degrees', 'deg') for key in
              (DETECTOR + 'polar_angle', DETECTOR + 'tilt_angle') + tuple(ANGLES.values())})

#: more frames, or a longer log, than any scan has
MAX_FRAMES, MAX_LOG = 100000, 1000000

#: a frame further than this from the even axis, in steps, has a wrong angle
WRONG_BY = 0.5
#: with more than this part of the frames off, the axis cannot be judged
UNEVEN_PART = 0.2
#: fewer frames than this cannot be judged
FEWEST = 5
#: angles closer than this (degrees) are the same
SAME_ANGLE = 2e-3
#: an angle that stays within this (degrees) of its median rests, apart from at most this many wrong values
RESTS_WITHIN = 0.02
MOST_WRONG_AT_REST = 2

BadFrame = namedtuple('BadFrame', 'index stored expected startAngle axis')


class ZebraFileError(Exception):
    """The file cannot be read as a ZEBRA area-detector scan."""


class FrameWarning(UserWarning):
    """Some frames of a scan cannot be used as they are, or cannot be judged."""


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _restingAngle(v):
    """The angle most frames have, taking account of turns."""
    return v[0] + np.median(_wrap(v - v[0]))


def _evenAxis(v):
    """The (step, expected) of the even axis that most frames lie on. The step
    comes from medians of differences at growing lags, up to a quarter of the
    scan, so that neither wrong frames nor one jump in the middle move it."""
    n = len(v)
    index = np.arange(n)
    step = np.median(_wrap(np.diff(v)))
    lag = 1
    while lag <= max(1, n // 4):
        step += np.median(_wrap(v[lag:] - v[:n - lag] - step * lag)) / lag
        lag *= 2
    starts = (v - step * index)[::max(1, n // 25)]
    start = min(starts, key=lambda s: np.median(np.abs(_wrap(v - step * index - s))))
    from_start = _wrap(v - step * index - start)
    near = np.abs(from_start) <= max(WRONG_BY * abs(step), 1e-12)
    start += np.median(from_start[near])
    return step, start + step * index


def _steadilyMoving(v):
    """Whether an angle moves evenly over the scan, however slow: nearly all steps in the same direction."""
    if len(v) < FEWEST:
        return False
    d = _wrap(np.diff(v))
    step = np.median(d)
    return abs(step) >= SAME_ANGLE and np.mean(np.sign(d) == np.sign(step)) >= 0.8


def cellProblem(cell):
    """Why a cell (a, b, c, alpha, beta, gamma) cannot be a crystal, or ''."""
    if np.any(np.asarray(cell[:3]) <= 0):
        return 'a length is not positive'
    angles = np.asarray(cell[3:])
    if np.any((angles <= 10) | (angles >= 170)):
        return 'an angle is not between 10 and 170 degrees'
    a, b, g = np.cos(np.radians(angles))
    if 1 - a * a - b * b - g * g + 2 * a * b * g <= 1e-9:
        return 'the angles do not make a cell'
    return ''


def _checkMovingAxis(v):
    """(wrong frames [(index, expected)], evenly spaced) of a moving angle; evenly spaced is None if
    there are too few frames to say, and False if the frames cannot be judged. In that case nothing is blamed."""
    n = len(v)
    if n < FEWEST:
        return [], None
    step, expected = _evenAxis(v)
    residual = _wrap(v - expected)
    off = np.abs(residual) > WRONG_BY * abs(step)
    if abs(step) < SAME_ANGLE or off.sum() > UNEVEN_PART * n:
        return [], False
    indices = np.flatnonzero(off)
    for end in (0, n - 1):
        run = []
        for i in (range(n) if end == 0 else range(n - 1, -1, -1)):
            if not off[i]:
                break
            run.append(i)
        if len(run) >= 2 and np.ptp(residual[run]) <= 0.25 * abs(step):
            return [], False        # the whole end is shifted: one jump, and either side may be the right one
    good = np.flatnonzero(~off)
    wrong = []
    for i in indices:
        near = good[np.argmin(np.abs(good - i))]
        turns = 360.0 * np.round((v[near] - expected[near]) / 360.0)
        wrong.append((int(i), float(expected[i] + turns)))
    return wrong, True


class ZebraScan(object):
    """One scan. Angles in degrees, lengths in mm, wavelength in AA.

    omega, phi, chi, monitor and time have one value per frame. UB is the
    matrix of the file (without 2 pi), hkl what NICOS stored. temperatureLog
    is a log of its own length and does not belong to the frames.

    stopped: the scan was stopped (see the module). badFrames: frames with a wrong angle. badMonitor: frames with a monitor
    that cannot be divided by. axisUniform: True if the scanned angle is even,
    False if its frames cannot be judged, None if there is none or too few
    frames. good: frames that can be used (none, if they cannot be judged).
    """

    def __init__(self, source):
        self.source = source
        self._key = ''
        self._noUnit = []
        try:
            with self._open() as f:
                self._read(f)
            self._check()
        except (ZebraFileError, FileNotFoundError):
            raise
        except Exception as error:
            raise self._fail('{}: {}: {}'.format(self._key or 'the file', type(error).__name__, error)) from error
        if self.report():
            warnings.warn('{}: {}'.format(self.name_of_source, self.report()), FrameWarning, stacklevel=3)

    # --- the file

    @property
    def name_of_source(self):
        return str(getattr(self.source, 'name', None) or self.source)

    def _fail(self, message):
        return ZebraFileError('{}: {}'.format(self.name_of_source, message))

    def _identity(self):
        if hasattr(self.source, 'getbuffer'):
            return len(self.source.getbuffer())
        stat = os.stat(self.source)
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    def _open(self):
        try:
            return h5py.File(self.source, 'r')
        except FileNotFoundError:
            raise
        except Exception as error:
            raise self._fail('not a readable HDF file: {}'.format(error)) from error

    def _dataset(self, f, key, required=True):
        """The dataset at a key, or None if it may be missing and is."""
        self._key = key
        if key not in f:
            if required:
                raise self._fail('{} is not in the file'.format(key))
            return None
        item = f[key]
        if not isinstance(item, h5py.Dataset) or item.shape is None:
            raise self._fail('{} is not a dataset with a value'.format(key))
        return item

    def _numbers(self, f, key, shapes):
        """The values of a key, as floats and in one dimension, if it has one of the shapes."""
        item = self._dataset(f, key)
        if item.dtype.kind not in 'iuf':
            raise self._fail('{} is not made of numbers ({})'.format(key, item.dtype))
        if item.shape not in shapes:
            if len(item.shape) == 1:
                raise self._fail('{} has {} values for {} frames or {}'.format(
                    key, item.shape[0], self.frames, 'the shape it must have: ' + str(shapes)))
            raise self._fail('{} has the shape {}, not {}'.format(key, item.shape, ' or '.join(map(str, shapes))))
        unit = item.attrs.get('units')
        if unit is None and key in UNITS:
            self._noUnit.append(key)
        if unit is not None and key in UNITS:
            text = unit.decode('utf8', 'replace') if isinstance(unit, bytes) else str(unit)
            if text.strip() not in UNITS[key]:
                raise self._fail("{} is in '{}', not in {}".format(key, text, UNITS[key][0]))
        return np.ravel(item[()]).astype(float)

    def _finite(self, f, key, shapes):
        values = self._numbers(f, key, shapes)
        if len(values) == 0 or not np.all(np.isfinite(values)):
            raise self._fail('{} has values that are not numbers'.format(key))
        return values

    def _perFrame(self, values):
        """Values of a list that has an entry for each point, as far as there are frames."""
        return values[:self.frames] if len(values) == self._points else values

    def _steady(self, f, key):
        """One number, from a key that has one value or one per frame that does not change."""
        values = self._perFrame(self._finite(f, key, ((), (1,), (self._points,))))
        if key in POSITIVE and not np.all(values > 0):
            raise self._fail('{} must be positive, not {}'.format(key, values[values <= 0][0]))
        if np.ptp(values) > CONSTANT[key]:
            raise self._fail('{} changes during the scan, from {} to {}'.format(key, values.min(), values.max()))
        return float(values[0])

    def _text(self, f, key, required=False):
        item = self._dataset(f, key, required)
        if item is None:
            return ''
        if item.dtype.kind not in 'SUO' or item.shape not in ((), (1,)):
            raise self._fail('{} is not one text'.format(key))
        value = np.ravel(item[()])[0] if item.shape else item[()]
        return value.decode('utf8', 'replace').strip() if isinstance(value, bytes) else str(value).strip()

    def _read(self, f):
        item = self._dataset(f, COUNTS)
        if item.dtype.kind not in 'iu':
            raise self._fail('{} does not hold whole numbers ({})'.format(COUNTS, item.dtype))
        if len(item.shape) != 3 or item.shape[1:] != (COLUMNS, ROWS):
            raise self._fail('{} has the shape {}, not (frames, {}, {})'.format(COUNTS, item.shape, COLUMNS, ROWS))
        self.frames = item.shape[0]
        if self.frames == 0:
            raise self._fail('no frames in {}'.format(COUNTS))
        if self.frames > MAX_FRAMES:
            raise self._fail('{} has {} frames, more than any scan has'.format(COUNTS, self.frames))
        self._countsType = item.dtype

        if 'entry1/experiment_identifier' in f:
            raise self._fail('entry1/experiment_identifier is in the file: an old format whose counts are stored another way')

        self.mode = self._text(f, 'entry1/zebra_mode', required=True)
        if self.mode not in ('nb', 'bi'):
            raise self._fail("the mode is '{}', not 'nb' or 'bi'".format(self.mode))

        self._points = self._countPoints(f)
        self.stopped = self._points != self.frames
        per = (self._points,)
        one = ((), (1,))
        self.wavelength = self._steady(f, WAVELENGTH)
        self.distance = self._steady(f, DETECTOR + 'distance')
        self.gamma = self._steady(f, DETECTOR + 'polar_angle')
        self.nu = self._steady(f, DETECTOR + 'tilt_angle')
        self.x = self._finite(f, DETECTOR + 'x', ((COLUMNS,),))
        self.y = self._finite(f, DETECTOR + 'y', ((ROWS,),))
        self.pixelSize = tuple(self._steady(f, DETECTOR + a + '_pixel_size') for a in 'xy')
        self.pixelOffset = tuple(self._steady(f, DETECTOR + a + '_pixel_offset') for a in 'xy')

        for name, key in ANGLES.items():
            values = self._perFrame(self._finite(f, key, one + (per,)))
            setattr(self, name, np.resize(values, self.frames))
        self.monitor = self._perFrame(self._numbers(f, MONITOR, (per,)))
        self.time = self._perFrame(self._finite(f, TIME, (per,)))

        self.UB = self._finite(f, 'entry1/sample/UB', ((9,),)).reshape(3, 3)
        self.cell = self._finite(f, 'entry1/sample/cell', ((6,),))
        self.hkl = np.array([self._index(f, 'entry1/sample/' + a) for a in 'hkl'])

        log = self._dataset(f, 'entry1/sample/temperature', required=False)
        self.temperatureLog = None
        if log is not None:
            if log.dtype.kind not in 'iuf' or len(log.shape) != 1 or log.size > MAX_LOG:
                raise self._fail('{} is not a log of numbers (dtype {}, shape {})'.format(
                    'entry1/sample/temperature', log.dtype, log.shape))
            self.temperatureLog = log[()].astype(float)
        self.name = self._text(f, 'entry1/sample/name')
        self.title = self._text(f, 'entry1/title')
        self.startTime = self._text(f, 'entry1/start_time')

        links = [name for name, link in SCAN_LINKS.items() if 'entry1/area_detector2/' + link in f]
        self._linked = links[0] if len(links) == 1 else None
        self._manyLinks = links if len(links) > 1 else []
        self._identityWhenLoaded = self._identity()
        self._key = ''

    def _countPoints(self, f):
        """How many points the lists of the scan have: as many as frames, or one more if it was
        stopped before the last point was written. Only then, and only if every list agrees."""
        lists = [self._dataset(f, key).shape for key in (MONITOR, TIME) + tuple(ANGLES.values())]
        longer = (self.frames + 1,)
        if lists[0] == lists[1] == longer and all(shape in (longer, (), (1,)) for shape in lists[2:]):
            return self.frames + 1
        return self.frames

    def _index(self, f, key):
        """The hkl NICOS stored, one number. NaN in every point is a scan that was given no hkl (61 real files store it
        so); the package does not use it, so that file loads, its hkl NaN."""
        values = self._perFrame(self._numbers(f, key, ((), (1,), (self._points,))))
        if len(values) and np.all(np.isnan(values)):
            return float('nan')
        if len(values) == 0 or not np.all(np.isfinite(values)):
            raise self._fail('{} has values that are not numbers'.format(key))
        if np.any(values != values[0]):
            raise self._fail('{} changes during the scan'.format(key))
        return float(values[0])

    # --- the frames

    def _check(self):
        rests, moving, wrong = {}, [], []
        few = self.frames < FEWEST
        for name in ANGLES:
            v = getattr(self, name)
            if not few and _steadilyMoving(v):
                moving.append(name)
                continue
            median = _restingAngle(v)
            off = np.abs(_wrap(v - median)) > RESTS_WITHIN
            many = off.sum() > UNEVEN_PART * self.frames or off.sum() > MOST_WRONG_AT_REST
            if not off.any():
                rests[name] = ()
            elif name != self._linked and not many:
                rests[name] = np.flatnonzero(off)
                wrong += [BadFrame(int(i), float(v[i]), float(median), False, name) for i in rests[name]]
            else:
                moving.append(name)
        if len(moving) > 1:
            raise self._fail('more than one angle moves: {}'.format(', '.join(moving)))
        self.axis = moving[0] if moving else None
        self.axisUniform = None
        self._judged = not few
        if moving and not few:
            found, self.axisUniform = _checkMovingAxis(getattr(self, self.axis))
            self._judged = self.axisUniform is True
            v = getattr(self, self.axis)
            bad = {i for i, _ in found}
            wrong += [BadFrame(i, float(v[i]), expected, bool(i > 0 and 0 not in bad and abs(v[i] - v[0]) < SAME_ANGLE),
                               self.axis) for i, expected in found]
        elif not few and self._linked and self.frames > 1:
            self._judged = False
        self.badFrames = sorted(wrong, key=operator.attrgetter('index'))
        usable = np.isfinite(self.monitor) & (self.monitor > 0)
        self.badMonitor = [int(i) for i in np.flatnonzero(~usable)]
        self.good = usable.copy()
        self.good[[b.index for b in self.badFrames]] = False
        if not self._judged:
            self.good[:] = False

    def report(self):
        """What is wrong with the frames, in words; empty if nothing is."""
        lines = []
        if self.stopped:
            lines.append('the scan was stopped: {} frames, {} points; possibly the last point has no frame and it is left '
                         'out, a frame lost in the middle looks the same'.format(self.frames, self._points))
        if self._manyLinks:
            lines.append('the file names more than one scan axis: {}'.format(', '.join(self._manyLinks)))
        elif self._linked and self.axis and self._linked != self.axis:
            lines.append('the file says {} is the scan axis, but {} moves'.format(self._linked, self.axis))
        if self._noUnit:
            lines.append('no unit is given for {}'.format(', '.join(self._noUnit)))
        size = np.abs(self.UB).max()
        if size == 0 or abs(np.linalg.det(self.UB / size)) < 1e-6:
            lines.append('the UB is zero or singular: there is no hkl')
        if cellProblem(self.cell):
            lines.append('the cell cannot be a crystal ({})'.format(cellProblem(self.cell)))
        if self.frames < FEWEST:
            lines.append('only {} frame{}, too few to judge the angles'.format(self.frames, '' if self.frames == 1 else 's'))
        elif not self._judged:
            if self.axis is None:
                lines.append('the file says {} is the scan axis, but it does not move: it cannot be judged'.format(self._linked))
            else:
                lines.append('{} is not evenly spaced, or too many of its frames are off: they cannot be judged'.format(self.axis))
        for b in self.badFrames:
            lines.append('frame {}: {} is stored as {:.3f}{}, expected {:.3f}'.format(
                b.index, b.axis, b.stored, ' (the start of the scan)' if b.startAngle else '', b.expected))
        for i in self.badMonitor:
            lines.append('frame {}: the monitor is {}'.format(i, self.monitor[i]))
        return '; '.join(lines)

    # --- the counts

    def _selection(self, frames):
        """(what to read, where each wanted frame is in it) of a selection of frames."""
        n = self.frames
        message = 'frames must be a frame number, a slice, or a list or mask of frames, not {}'.format(type(frames).__name__)
        if isinstance(frames, slice):
            wanted = np.arange(*frames.indices(n))
        elif isinstance(frames, (list, np.ndarray)):
            wanted = np.asarray(frames)
            if wanted.ndim != 1:
                raise TypeError(message)
            if wanted.dtype.kind == 'b':
                if len(wanted) != n:
                    raise IndexError('a mask of {} values for {} frames'.format(len(wanted), n))
                wanted = np.flatnonzero(wanted)
            elif wanted.dtype.kind not in 'iu':
                if len(wanted):
                    raise TypeError(message)
                wanted = wanted.astype(int)
        elif isinstance(frames, (int, np.integer)) and not isinstance(frames, (bool, np.bool_)):
            wanted = np.array([operator.index(frames)])
        else:
            raise TypeError(message)
        low = np.where(wanted < 0, wanted + n, wanted).astype(int)
        if len(low) and (low.min() < 0 or low.max() >= n):
            raise IndexError('frame {} does not exist, the scan has {} frames'.format(
                int(wanted[(low < 0) | (low >= n)][0]), n))
        if len(low) == 0:
            return None, low
        unique, where = np.unique(low, return_inverse=True)
        if len(unique) == unique[-1] - unique[0] + 1:
            return slice(int(unique[0]), int(unique[-1]) + 1), where
        return unique.tolist(), where

    def counts(self, frames=slice(None)):
        """Counts of some frames (all by default), as (frame, row, column); a single frame keeps its axis."""
        what, where = self._selection(frames)
        if what is None:
            return np.zeros((0, ROWS, COLUMNS), dtype=self._countsType)
        if self._identity() != self._identityWhenLoaded:
            raise self._fail('the file has changed since it was loaded')
        try:
            with self._open() as f:
                item = f[COUNTS]
                if item.shape != (self.frames, COLUMNS, ROWS):
                    raise self._fail('the file has changed since it was loaded')
                read = item[what]
        except ZebraFileError:
            raise
        except Exception as error:
            raise self._fail('the counts cannot be read: {}'.format(error)) from error
        return np.swapaxes(read, -1, -2)[where]


def load(source):
    """Read a ZEBRA scan from a path or an open binary file."""
    return ZebraScan(source)


# --- not in the reference library

#: where phi and chi may stand in normal beam. All scans seen have phi 0 and chi 180; chi 0 has not been seen, it is taken
#: because it is no turn at all
PARKED = {'phi': (0.0,), 'chi': (0.0, 180.0)}
PARKED_WITHIN = 0.1


def normalBeamProblem(scan):
    """Why a scan in normal beam cannot be worked out from omega alone, or ''."""
    if scan.mode != 'nb':
        return ''
    for name, places in PARKED.items():
        if scan.axis == name:
            return 'a normal-beam scan in which {} moves: only omega is known to turn the crystal there'.format(name)
        rest = float(_restingAngle(getattr(scan, name)))
        if all(abs(_wrap(rest - place)) > PARKED_WITHIN for place in places):
            return 'a normal-beam scan with {} at {:.3f}, not at {}: only omega is known to turn the crystal there'.format(
                name, rest, ' or '.join('%g' % place for place in places))
    return ''
