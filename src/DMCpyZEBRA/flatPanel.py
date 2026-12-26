# SPDX-License-Identifier: GPL-3.0-or-later
"""The detector of ZEBRA: a flat panel on an arm. UNVERIFIED.

The panel is flat and tilts rigidly with the arm when nu is raised, so that it keeps facing the sample. That is assumed,
it is not measured. Which pixel is at the stored gamma and nu is taken from the pixel
offsets of the file, and that gamma rises with the column and nu with the row is assumed.

Some functions of DMCpy hold for DMC only, whose detector is an upright cylinder about the sample. `onlyForCylinder`
refuses them.
"""
import numpy as np

ROWS, COLUMNS = 128, 256

#: what every result from pixels has to carry
UNVERIFIED = 'UNVERIFIED geometry: flat panel that tilts with the arm, not measured'
EFFICIENCY = 'intensities not corrected for the efficiency of the detector'
STATUS = UNVERIFIED + '; ' + EFFICIENCY

#: a calibration of the panel set by hand: distanceChange (mm, added to the file's distance, file by file; DISTANCE_CHANGE when
#: not set), gamma0 and nu0 (degrees, added to the arm's), centre (column, row: the pixel at the arm's gamma and nu, for the
#: file's offsets). Provisional, and said so. An absolute distance is not taken: one number cannot be right for files with
#: different distances
CALIBRATION = {}
#: the change of the distance when none is set by hand, mm (the pixels were placed better with 20 mm less than the files
#: say). Provisional, and said so with both numbers
DISTANCE_CHANGE = -20.0
#: what the status line says of the calibration in use for the files the window has loaded
NOTE = ''
KEYS = ('distanceChange', 'gamma0', 'nu0', 'centre')


def calibrated(scan, calibration=None):
    """The geometry to use, {name: value}, and {name: (used, file, source)}; what the calibration (CALIBRATION when None)
    does not set is the file's."""
    given = {k: v for k, v in (CALIBRATION if calibration is None else calibration).items() if v is not None}
    if 'distance' in given:
        raise ValueError('A panel calibration takes no absolute distance: it changes the distance of each file by distanceChange '
                         '(mm, %g when not set)' % DISTANCE_CHANGE)
    if set(given) - set(KEYS):
        raise ValueError('A panel calibration sets {}, not {}'.format(', '.join(KEYS), ', '.join(sorted(set(given) - set(KEYS)))))
    file = {'distance': scan.distance, 'gamma': scan.gamma, 'nu': scan.nu, 'centre': tuple(scan.pixelOffset)}
    used = {'distance': float(scan.distance) + float(given.get('distanceChange', DISTANCE_CHANGE)),
            'gamma': scan.gamma + float(given.get('gamma0', 0.0)), 'nu': scan.nu + float(given.get('nu0', 0.0)),
            'centre': tuple(float(v) for v in given.get('centre', scan.pixelOffset))}
    if not used['distance'] > 0:
        raise ValueError('the distance of the panel, %g mm from the file and a change of %g mm, is not above 0'
                         % (scan.distance, used['distance'] - scan.distance))
    return used, {k: (used[k], file[k], 'calibration' if key in given else 'default' if k == 'distance' else 'file')
                  for k, key in zip(used, KEYS)}


def calibrationOf(df):
    """The calibration a loaded file's panel was made with (keys of KEYS): what its panelGeometry says a calibration set,
    and the change of the distance whenever it is not the default."""
    g = df.panelGeometry
    calibration = {}
    if g['distance'][2] == 'calibration':
        calibration['distanceChange'] = round(float(g['distance'][0]) - float(g['distance'][1]), 9)
    for key, name in (('gamma0', 'gamma'), ('nu0', 'nu')):
        if g[name][2] == 'calibration':
            calibration[key] = round(float(g[name][0]) - float(g[name][1]), 9)
    if g['centre'][2] == 'calibration':
        calibration['centre'] = tuple(float(v) for v in g['centre'][0])
    return calibration


def _fileValues(df):
    """The panel of a loaded file as its file gives it, for `calibrated`."""
    import types
    file = {name: value[1] for name, value in df.panelGeometry.items()}
    return types.SimpleNamespace(distance=file['distance'], gamma=file['gamma'], nu=file['nu'], pixelOffset=file['centre'])


def readCalibration(given, dfs=()):
    """A calibration as a file holds it (JSON: the centre a list), as CALIBRATION holds one; ValueError or TypeError if it
    is none, or if recalibrate could not put it on the panels of these loaded files."""
    calibration = {k: tuple(float(v) for v in value) if k == 'centre' else float(value)
                   for k, value in dict(given).items() if value is not None}
    if len(calibration.get('centre', (0, 0))) != 2:
        raise ValueError('the centre is two numbers, column and row')
    for df in dfs:
        calibrated(_fileValues(df), calibration)
    return calibration


def sameCalibration(first, second, tolerance=1e-6):
    """Whether two calibrations make the same panels: an unset change of the distance is DISTANCE_CHANGE, unset zeros are 0,
    an unset centre is the file's."""
    def values(calibration):
        given = {k: v for k, v in calibration.items() if v is not None}
        return ([float(given.get('distanceChange', DISTANCE_CHANGE)), float(given.get('gamma0', 0.0)), float(given.get('nu0', 0.0))],
                None if 'centre' not in given else [float(v) for v in given['centre']])
    (a, centreA), (b, centreB) = values(first), values(second)
    if (centreA is None) != (centreB is None):
        return False
    return np.allclose(a + (centreA or []), b + (centreB or []), rtol=0.0, atol=tolerance)


def describe(calibration):
    """A calibration in words: the change of the distance (the default when it sets none), and the zeros and centre it sets."""
    given = {k: v for k, v in calibration.items() if v is not None}
    parts = ['distance change %g mm%s' % (float(given.get('distanceChange', DISTANCE_CHANGE)),
                                          '' if 'distanceChange' in given else ' (the default)')]
    for key, name in (('gamma0', 'gamma zero'), ('nu0', 'nu zero')):
        if key in given:
            parts.append('%s %+g deg' % (name, float(given[key])))
    if 'centre' in given:
        parts.append('centre column %g, row %g' % tuple(float(v) for v in given['centre']))
    return ', '.join(parts)


def recalibrate(df, calibration):
    """A loaded file's panel with another calibration, in place: the geometry loadDataFile gives it from the file's
    values (`calibrated`), its pixels and Q made again (the mask kept), and its status."""
    used, df.panelGeometry = calibrated(_fileValues(df), calibration)
    # DataFile refuses these after loading because set alone they would change nothing in Q; here Q is made again
    object.__setattr__(df, 'radius', used['distance'] / 1000.0)
    object.__setattr__(df, 'nu', used['nu'])
    object.__setattr__(df, 'pixelOffset', used['centre'])
    df.twoThetaPosition = used['gamma']          # its setter makes the pixels and Q again, and keeps the mask
    df.status = status(note([df.panelGeometry]))


def note(geometries):
    """The words for the status line on the distance of these panelGeometry of DataFiles (the file's changed by the same number of
    mm, file by file: both numbers) and on gamma0, nu0 and centre where a calibration sets them; '' for none."""
    if not geometries:
        return ''
    g = geometries[0]
    change = round(float(g['distance'][0]) - float(g['distance'][1]), 3) + 0.0
    pairs = sorted({(round(float(x['distance'][0]), 2), round(float(x['distance'][1]), 2)) for x in geometries}, key=lambda pair: pair[1])
    parts = ['distance = file %s %g mm (%sprovisional): %s' % ('-' if change < 0 else '+', abs(change),
                                                               'calibration, ' if g['distance'][2] == 'calibration' else '',
                                                               ', '.join('%g mm from %g mm' % pair for pair in pairs))]
    names = [k for k in ('gamma', 'nu', 'centre') if any(x[k][2] == 'calibration' for x in geometries)]
    words = {'gamma': 'gamma zero %+g deg' % (g['gamma'][0] - g['gamma'][1]), 'nu': 'nu zero %+g deg' % (g['nu'][0] - g['nu'][1]),
             'centre': 'centre column %g, row %g' % g['centre'][0]}
    if names:
        parts.append('%s (calibration, provisional)' % ', '.join(words[k] for k in names))
    return '; '.join(parts)


def status(note=''):
    """What every result from pixels carries, with the calibration in use."""
    return '; '.join([UNVERIFIED] + ([note] if note else []) + [EFFICIENCY])


#: the efficiency of every pixel (row, column) relative to the others, by which the integration divides the counts; None while
#: it is not measured. The efficiency
#: alone: a vanadium image holds the solid angle of the pixels as well, which is to be divided out of it first
FLAT_FIELD = None


def efficiency(shape):
    """The flat field the integration divides the counts by: FLAT_FIELD, or ones while there is none."""
    return np.ones(shape) if FLAT_FIELD is None else np.asarray(FLAT_FIELD, dtype=float).reshape(shape)


def integrationStatus(note=''):
    """status() for integrated intensities, which a flat field corrects for the efficiency."""
    if FLAT_FIELD is None:
        return status(note)
    return '; '.join([UNVERIFIED] + ([note] if note else []) + ['integrated intensities divided by the flat field (FLAT_FIELD)'])


#: rows and columns that are used, first and last: inside the lit area in all seven scans looked at
LIT_ROWS, LIT_COLUMNS = (12, 115), (24, 232)


class UnverifiedGeometry(UserWarning):
    """Pixel angles were used that nobody has verified."""


def edgeMask(shape=(ROWS, COLUMNS)):
    """The pixels that are left out, (row, column)."""
    mask = np.ones(shape, dtype=bool)
    mask[LIT_ROWS[0]:LIT_ROWS[1] + 1, LIT_COLUMNS[0]:LIT_COLUMNS[1] + 1] = False
    return mask


#: True only where the functions for DMC's detector are tested
CYLINDER = False


def onlyForCylinder(what):
    """Refuse a function that holds for an upright cylindrical detector only."""
    if not CYLINDER:
        raise ValueError('{} is refused: it is for the upright cylindrical detector of DMC, and the detector of ZEBRA is a '
                         'flat panel that tilts with the arm'.format(what))


class FlatPanel(object):
    """Where the pixels are. The beam is along y, z is up, the sample at the origin; lengths in the unit of the arguments.

    - gamma, nu: of the arm, degrees
    - distance: from the sample to the middle of the panel
    - size, offset: (column, row) size of a pixel, and the pixel that is at gamma and nu
    """

    def __init__(self, gamma, nu, distance, size, offset, shape=(ROWS, COLUMNS)):
        self.gamma, self.nu, self.distance, self.shape = float(gamma), float(nu), float(distance), shape
        self.size, self.offset = tuple(float(v) for v in size), tuple(float(v) for v in offset)
        cg, sg, cn, sn = [f(np.radians(v)) for v in (self.gamma, self.nu) for f in (np.cos, np.sin)]
        self.ahead = np.array([sg * cn, cg * cn, sn])           # from the sample to the middle of the panel
        self.along = np.array([cg, -sg, 0.0])                   # the way the columns count
        self.up = np.array([-sg * sn, -cg * sn, cn])            # the way the rows count

    def at(self, row, column):
        """The place of a point of the panel, (3, ...); row and column need not be whole."""
        x = (np.asarray(column, float) - self.offset[0]) * self.size[0]
        z = (np.asarray(row, float) - self.offset[1]) * self.size[1]
        x, z = np.broadcast_arrays(x, z)
        direction = (slice(None),) + (np.newaxis,) * x.ndim
        return self.distance * self.ahead[direction] + self.along[direction] * x + self.up[direction] * z

    def positions(self):
        """The place of every pixel, (3, row, column)."""
        rows, columns = np.ogrid[:self.shape[0], :self.shape[1]]
        return self.at(rows, columns)

    def angles(self):
        """(gamma, nu) of every pixel, degrees, (row, column). gamma is within half a turn of the arm's."""
        x, y, z = self.positions()
        gamma = np.degrees(np.arctan2(x, y))
        gamma = self.gamma + (gamma - self.gamma + 180.0) % 360.0 - 180.0
        return gamma, np.degrees(np.arctan2(z, np.hypot(x, y)))

    def pixelOf(self, direction, origin=(0.0, 0.0, 0.0)):
        """(row, column), not whole, that a ray hits, or None if it does not hit the panel."""
        direction, origin = np.asarray(direction, float), np.asarray(origin, float)
        towards = float(direction @ self.ahead)
        if towards <= 1e-9 * np.linalg.norm(direction):
            return None
        point = origin + direction * (self.distance - origin @ self.ahead) / towards
        column = float(point @ self.along) / self.size[0] + self.offset[0]
        row = float(point @ self.up) / self.size[1] + self.offset[1]
        # a ray through the very edge is not lost to rounding
        inside = -0.5 - 1e-6 <= row <= self.shape[0] - 0.5 + 1e-6 and -0.5 - 1e-6 <= column <= self.shape[1] - 0.5 + 1e-6
        return (row, column) if inside else None
