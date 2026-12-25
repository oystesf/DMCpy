# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Non-GUI core for the DMC browser: cataloguing files and planning A3 coverage.

Kept separate from dmc_gui.py so that everything the GUI does can be reproduced
from a script, and so the physics can be tested without a display.  Nothing in
here imports Qt.

    from DMCpyZEBRA.gui.dmccore import scanFolder, reachableReflections, coverage

The reduction itself is DMCpy's; this module only adds the two things DMCpy has
no equivalent for -- a fast metadata catalogue for a beamtime folder, and the
HKL -> A3 prediction the experiment planner needs.

Needs numpy, h5py and DMCpy.
"""

import os
import itertools
import json
import re
import warnings

import h5py
import numpy as np

from DMCpyZEBRA import TasUBlibDEG, UB, flatPanel, zebraLoader
from DMCpyZEBRA.FileStructure import shallowRead
from DMCpyZEBRA._tools import gauss_fit


# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #

CACHE_VERSION = 3          # bumped when a new field is recorded per file (3: checked)

# What shallowRead pulls out of every numor.  These are cheap: shallowRead
# opens the HDF5 and reads only these entries, never the detector array, so a
# file costs milliseconds rather than the ~0.3 s a full load would.
SCAN_PARAMETERS = ['name', 'sampleName', 'title', 'wavelength', 'temperature',
                   'magneticField', 'electricField', 'A3', 'twoThetaPosition',
                   'startTime', 'monitor', 'unitCell']

# zebra{year}n{number:06d}.hdf; dmc files keep their number, but are listed as no ZEBRA files
HDF_EXTENSIONS = ('.hdf', '.hdf5', '.h5', '.nxs')
NUMOR_RE = re.compile(r'^(?:zebra|dmc)(\d{4})n(\d{6})\.(?:hdf|hdf5|h5|nxs)$', re.IGNORECASE)


# --------------------------------------------------------------------------- #
#  Numors and files
# --------------------------------------------------------------------------- #

def parseNumor(fileName):
    """(year, number) from the name of a ZEBRA (or DMC) file, or (None, None) if it is not one."""
    m = NUMOR_RE.match(os.path.basename(fileName))
    if m is None:
        return None, None
    return int(m.group(1)), int(m.group(2))


def numorString(numbers):
    """Collapse a sorted list of numors into DMCpy's '201-205,207' language.

    The inverse of _tools.fileListGenerator's parser, so a selection made in the
    GUI can be pasted straight into a script.
    """
    numbers = sorted(set(int(n) for n in numbers))
    if not numbers:
        return ''
    parts = []
    start = prev = numbers[0]
    for n in numbers[1:]:
        if n == prev + 1:
            prev = n
            continue
        parts.append(str(start) if start == prev else '{0}-{1}'.format(start, prev))
        start = prev = n
    parts.append(str(start) if start == prev else '{0}-{1}'.format(start, prev))
    return ','.join(parts)


def _isHDF(path):
    return path.lower().endswith(HDF_EXTENSIONS) and os.path.isfile(path)


def _order(numor, name):
    """Sort key: by number, the files whose name has none last."""
    return (numor is None, numor or 0, name)


def findFiles(folder):
    """Every HDF file in a folder, sorted by number; whether it is ZEBRA's is seen from its content."""
    paths = [os.path.join(folder, name) for name in os.listdir(folder)]
    return sorted((p for p in paths if _isHDF(p)), key=lambda p: _order(parseNumor(p)[1], os.path.basename(p)))


def foldersWithFiles(folder):
    """(name, number of HDF files) of the folders directly inside a folder that have any."""
    found = []
    for name in sorted(os.listdir(folder)):
        inside = os.path.join(folder, name)
        try:
            count = len(findFiles(inside)) if os.path.isdir(inside) else 0
        except OSError:
            count = 0
        if count:
            found.append((name, count))
    return found


def _scalar(value):
    """First element of whatever shallowRead returned, as a float, or nan."""
    if value is None:
        return float('nan')
    a = np.atleast_1d(np.asarray(value, dtype=object).ravel())
    if a.size == 0:
        return float('nan')
    try:
        return float(a[0])
    except (TypeError, ValueError):
        return float('nan')


def _text(value):
    if value is None:
        return ''
    a = np.atleast_1d(np.asarray(value).ravel())
    if a.size == 0:
        return ''
    v = a[0]
    if isinstance(v, bytes):
        v = v.decode('utf-8', 'replace')
    return str(v).strip()


def _entryFromShallow(vals):
    """One catalogue row from one shallowRead result.

    A3 is the interesting one: powder and alignment frames have a single A3
    value, an A3 scan has hundreds.  nA3 and the step therefore separate single
    crystal scans from everything else without having to trust the file type.
    """
    path = vals.get('file', '')
    year, number = parseNumor(path)
    a3 = vals.get('A3')
    a3 = np.atleast_1d(np.asarray(a3, dtype=float).ravel()) if a3 is not None \
        else np.array([np.nan])
    if a3.size > 1:
        d = np.abs(np.diff(a3))
        d = d[d > 0]
        step = float(np.min(d)) if d.size else float('nan')
        a3Min, a3Max = float(np.min(a3)), float(np.max(a3))
    else:
        step = float('nan')
        a3Min = a3Max = _scalar(a3)
    return {'path': path,
            'name': os.path.basename(path),
            'year': year,
            'numor': number,
            'sampleName': _text(vals.get('sampleName')),
            'title': _text(vals.get('title')),
            'scanCommand': _text(vals.get('scanCommand')),
            'startTime': _text(vals.get('startTime')),
            'wavelength': _scalar(vals.get('wavelength')),
            'temperature': _scalar(vals.get('temperature')),
            'magneticField': _scalar(vals.get('magneticField')),
            'electricField': _scalar(vals.get('electricField')),
            'twoThetaPosition': _scalar(vals.get('twoThetaPosition')),
            'monitor': _scalar(vals.get('monitor')),
            'nA3': int(a3.size),
            'a3Min': a3Min,
            'a3Max': a3Max,
            'a3Step': step}


#: what a row of the catalogue has when the file does not say
_UNKNOWN = dict(sampleName='', title='', scanCommand='', startTime='', mode='', axis='', remark='', frames=0, nA3=0,
                **dict.fromkeys(('wavelength', 'distance', 'temperature', 'magneticField', 'electricField', 'twoThetaPosition', 'nu',
                                 'monitor', 'axisFrom', 'axisTo', 'axisStep', 'a3Min', 'a3Max', 'a3Step'), float('nan')))

_TEXTS = dict(sampleName='entry1/sample/name', title='entry1/title', startTime='entry1/start_time', mode='entry1/zebra_mode')
_NUMBERS = dict(wavelength=zebraLoader.WAVELENGTH, distance=zebraLoader.DETECTOR + 'distance',
                twoThetaPosition=zebraLoader.DETECTOR + 'polar_angle', nu=zebraLoader.DETECTOR + 'tilt_angle',
                magneticField='entry1/sample/magnetic_field', electricField='entry1/sample/electric_field',
                monitor=zebraLoader.MONITOR)


#: the remark of a row read from the header only, until the file is loaded
NOT_CHECKED = 'not checked yet'
NOT_CHECKED_TIP = ('The frames and angles of this file are checked when it is loaded.  Until then from, to, step and the\n'
                   'A3 range are those of all its frames, also of any with a wrong angle, and a file the check\n'
                   'refuses is not yet red.')
#: the columns that the check of the frames (zebraLoader.load) sets
_CHECKED_KEYS = ('mode', 'frames', 'axis', 'remark', 'nA3', 'axisFrom', 'axisTo', 'axisStep', 'a3Step', 'a3Min', 'a3Max')


def _readHeader(f):
    """What can be read of the header of an open ZEBRA file, whatever is missing or wrong in it."""
    if 'entry1/ZEBRA' not in f and 'entry1/zebra_mode' not in f:
        raise ValueError('not a ZEBRA file (there is no entry1/ZEBRA in it)')
    found = {}

    def take(name, key, convert):
        try:
            found[name] = convert(f[key])
        except Exception:
            pass
    for name, key in _TEXTS.items():
        take(name, key, lambda item: _text(item[()]))
    for name, key in _NUMBERS.items():
        take(name, key, lambda item: _scalar(item[()]))
    take('frames', zebraLoader.COUNTS, lambda item: int(item.shape[0]))
    # a log of its own length: the mean of what was measured
    take('temperature', 'entry1/sample/temperature', lambda item: measured(item[()]))
    return found


def _looseHeader(path):
    """What can be read of the header of a ZEBRA file, whatever is missing or wrong in it."""
    with h5py.File(path, 'r') as f:
        return _readHeader(f)


def _anglesOf(f, frames):
    """The columns of the angles as the file has them, without the check of the frames: the angle that moves, its first
    and last value and its step, and the A3 range of all frames. Empty if they cannot be read."""
    values = {}
    for name, key in zebraLoader.ANGLES.items():
        try:
            v = np.ravel(np.asarray(f[key][()], dtype=float))
        except Exception:
            return {}
        if v.size == 0:
            return {}
        values[name] = np.resize(v, frames) if v.size == 1 else v[:frames]
    moving = [name for name, v in values.items() if v.size > 1 and np.isfinite(v).all()
              and np.ptp(v) > zebraLoader.RESTS_WITHIN]
    if len(moving) > 1:
        links = [name for name in moving if 'entry1/area_detector2/' + zebraLoader.SCAN_LINKS[name] in f]
        moving = links if len(links) == 1 else []
    found = {'nA3': 1, 'axis': moving[0] if moving else ''}
    if moving:
        v = values[moving[0]]
        step = float(np.median(np.diff(v)))
        found.update(axisFrom=float(v[0]), axisTo=float(v[-1]), axisStep=step, a3Step=abs(step))
        if moving[0] == 'omega':
            found['nA3'] = int(frames)
    omega = values['omega'][np.isfinite(values['omega'])]
    if omega.size:
        found.update(a3Min=float(-omega.max()), a3Max=float(-omega.min()))
    return found


def measured(log):
    """The mean of a temperature log without the zeros NICOS writes before what this scan measured: of the finite values
    above 0, nan if none are left."""
    values = np.ravel(np.asarray(log, dtype=float))
    values = values[np.isfinite(values) & (values > 0)]
    return float(values.mean()) if values.size else float('nan')


def _finite(values):
    values = np.ravel(np.asarray(values, dtype=float))
    return values[np.isfinite(values)] if np.isfinite(values).any() else np.array([np.nan])


def _scanOf(scan):
    """The columns that come from the angles of a ZebraScan. Frames with a wrong angle are left out of from and to."""
    use = scan.good if scan.good.any() else np.ones(scan.frames, bool)
    found = {'mode': scan.mode, 'frames': int(scan.frames), 'axis': scan.axis or '', 'remark': scan.report(), 'nA3': 1}
    if scan.axis:
        v = getattr(scan, scan.axis)
        step = float(np.median(np.diff(v)))
        found.update(axisFrom=float(v[use][0]), axisTo=float(v[use][-1]), axisStep=step, a3Step=abs(step))
        if scan.axis == 'omega':
            found['nA3'] = int(scan.frames)
    # A3 as the data files have it, minus omega
    found.update(a3Min=float(-scan.omega[use].max()), a3Max=float(-scan.omega[use].min()))
    return found


def _reason(error, path):
    """What is wrong with a file, without the path in front of it."""
    text = str(error) if isinstance(error, (zebraLoader.ZebraFileError, ValueError)) else '{0}: {1}'.format(type(error).__name__, error)
    return text.replace(path + ': ', '', 1).replace(path, os.path.basename(path))


def headerEntry(path):
    """One row of the catalogue from the header of a ZEBRA file, read in one opening of the file and without the check of
    its frames: 'checked' is False and the remark says so. One that cannot be read as a ZEBRA file has the reason in
    'error' and 'remark'."""
    year, number = parseNumor(path)
    entry = dict(_UNKNOWN, path=path, name=os.path.basename(path), year=year, numor=number, checked=False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                f = h5py.File(path, 'r')
            except OSError as error:
                raise zebraLoader.ZebraFileError('not a readable HDF file: {0}'.format(error))
            with f:
                entry.update(_readHeader(f))
                if entry['frames'] > 0:
                    entry.update(_anglesOf(f, entry['frames']))
        entry['remark'] = NOT_CHECKED
    except Exception as error:
        entry['error'] = entry['remark'] = _reason(error, path)
    return entry


def checkEntry(entry):
    """The row of a file with the check of its frames (zebraLoader.load): what is wrong with them in the remark, and the
    reason in 'error' if the file cannot be used. The same row as zebraEntry gives."""
    if entry.get('checked'):
        return entry
    path = entry['path']
    if 'error' in entry:                    # the header could not be read: read all again, it may be there now
        return zebraEntry(path)
    out = dict(entry, checked=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')         # what is wrong with the frames is in the row
            scan = zebraLoader.load(path)
            out.update(_scanOf(scan))
    except Exception as error:
        # as if the angles had not been read: only the header, and the reason
        out.update((key, _UNKNOWN[key]) for key in _CHECKED_KEYS if key not in ('mode', 'frames'))
        out['error'] = out['remark'] = _reason(error, path)
        return out
    if zebraLoader.normalBeamProblem(scan):
        out['error'] = out['remark'] = _reason(zebraLoader.ZebraFileError(zebraLoader.normalBeamProblem(scan)), path)
    return out


def zebraEntry(path):
    """One row of the catalogue from a ZEBRA file, with the check of its frames. One that cannot be read has the reason in
    'error' and 'remark', and what could be read of its header."""
    year, number = parseNumor(path)
    entry = dict(_UNKNOWN, path=path, name=os.path.basename(path), year=year, numor=number, checked=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')         # what is wrong with the frames is in the row
            try:
                entry.update(_looseHeader(path))
            except OSError as error:
                raise zebraLoader.ZebraFileError('not a readable HDF file: {0}'.format(error))
            scan = zebraLoader.load(path)
            entry.update(_scanOf(scan))
            if zebraLoader.normalBeamProblem(scan):
                raise zebraLoader.ZebraFileError(zebraLoader.normalBeamProblem(scan))
    except Exception as error:
        entry['error'] = entry['remark'] = _reason(error, path)
    return entry


#: the rows of a scan of a folder are handed on in blocks of this many, or after this many seconds
BLOCK, BLOCK_SECONDS = 50, 0.5


def scanFiles(paths, progress=None, stop=None, check=False, found=None):
    """Catalogue a list of numor files.

    progress(done, total, name) is called per file; stop() may return True to
    abandon the scan early.  Files that cannot be read are reported with an
    'error' key rather than aborting the whole scan -- a beamtime folder
    routinely contains a half-written numor.  check: also check the frames of
    each file (zebraEntry), not only read the header (headerEntry).  found(rows)
    is given the rows as they are read, in blocks (BLOCK, BLOCK_SECONDS).
    """
    import time
    read = zebraEntry if check else headerEntry
    entries, block = [], []
    total = len(paths)
    last = time.monotonic()
    for i, path in enumerate(paths):
        if stop is not None and stop():
            break
        if progress is not None:
            progress(i + 1, total, os.path.basename(path))
        entries.append(read(path))
        if found is not None:
            block.append(entries[-1])
            if len(block) >= BLOCK or time.monotonic() - last >= BLOCK_SECONDS:
                found(block)
                block, last = [], time.monotonic()
    if found is not None and block:
        found(block)
    return entries


def _cacheKey(path):
    """Size and mtime, so an unchanged file is not re-read on the next scan."""
    try:
        st = os.stat(path)
        return '{0}:{1}'.format(int(st.st_size), int(st.st_mtime))
    except OSError:
        return ''


def cachePath(folder):
    """Where the catalogue of a data folder is kept: in the user's own
    configuration folder, under a name made from the path of the data folder.
    Never in the data folder itself: that is the instrument's, often read-only
    or archived, and not a place for a program's files. DMCGUI_CACHE names
    another folder."""
    import hashlib
    base = os.environ.get('DMCGUI_CACHE')
    if not base:
        home = os.environ.get('APPDATA') or os.environ.get('XDG_CONFIG_HOME') \
            or os.path.join(os.path.expanduser('~'), '.config')
        base = os.path.join(home, 'zebragui', 'cache')
    name = hashlib.sha1(os.path.normcase(os.path.abspath(folder)).encode('utf8')).hexdigest()[:16]
    return os.path.join(base, name + '.json')


def loadCache(folder):
    try:
        with open(cachePath(folder), 'r') as fh:
            blob = json.load(fh)
    except (IOError, OSError, ValueError):
        return {}
    entries = blob.get('entries', {})
    if blob.get('version') == 2:            # the rows of version 2 were all checked; one that could not be read is tried again
        for hit in entries.values():
            hit['entry']['checked'] = 'error' not in hit['entry']
    elif blob.get('version') != CACHE_VERSION:
        return {}
    return entries


def _saveCache(folder, entries):
    blob = {'version': CACHE_VERSION,
            'entries': dict((e['path'], {'key': _cacheKey(e['path']), 'entry': e})
                            for e in entries if e.get('path'))}
    try:
        path = cachePath(folder)
        if not os.path.isdir(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
        # written beside it and then put in its place: the scan and a load may both write it
        import threading
        part = '{0}.{1}.{2}.part'.format(path, os.getpid(), threading.get_ident())
        with open(part, 'w') as fh:
            json.dump(blob, fh)
        os.replace(part, path)
    except (IOError, OSError):
        pass       # the cache is optional


def rememberChecked(rows):
    """Put checked rows into the catalogue kept of their folders, so that the next scan has them."""
    byFolder = {}
    for row in rows:
        if row.get('checked') and row.get('path'):
            byFolder.setdefault(os.path.dirname(row['path']), []).append(row)
    for folder, some in byFolder.items():
        kept = dict((path, hit['entry']) for path, hit in loadCache(folder).items()
                    if hit.get('key') == _cacheKey(path))
        kept.update((row['path'], row) for row in some)
        _saveCache(folder, list(kept.values()))


def _reusable(hit, path, check):
    """A kept row that can be used again: of the same file, read (one whose header could not be read may have been in
    use, and is tried again), and checked if a check is asked for."""
    if not hit or hit.get('key') != _cacheKey(path):
        return False
    entry = hit['entry']
    if 'error' in entry and not entry.get('checked'):
        return False
    return entry.get('checked', False) or not check


def scanFolder(folder, reuse=True, progress=None, stop=None, check=False, found=None):
    """Catalogue every numor in a folder, reusing the on-disk cache. Only the headers are read (headerEntry), unless
    check. found(rows) is given the rows as they come: first those of the cache, then the others in blocks."""
    paths = findFiles(folder)
    cache = loadCache(folder) if reuse else {}
    entries = []
    fresh = []
    for path in paths:
        hit = cache.get(path)
        if _reusable(hit, path, check):
            entries.append(hit['entry'])
        else:
            fresh.append(path)
    if found is not None and entries:
        found(list(entries))
    if fresh:
        entries.extend(scanFiles(fresh, progress=progress, stop=stop, check=check, found=found))
    entries.sort(key=lambda e: _order(e.get('numor'), e['name']))
    _saveCache(folder, entries)
    return entries


# --------------------------------------------------------------------------- #
#  Filtering
# --------------------------------------------------------------------------- #

def applyFilters(entries, wavelength=None, temperature=None, field=None,
                 minA3Step=None, firstNumor=None, lastNumor=None, search=''):
    """Select catalogue rows.

    wavelength/temperature/field are (lo, hi) pairs or None; either end may be
    None for open.  minA3Step keeps only files whose A3 step is at least that
    large -- which, because single frames have no step at all, is also how the
    powder and alignment frames are dropped.
    """
    def inRange(value, span):
        if span is None:
            return True
        lo, hi = span
        if np.isnan(value):
            return False
        if lo is not None and value < lo:
            return False
        if hi is not None and value > hi:
            return False
        return True

    text = search.strip().lower()
    out = []
    for e in entries:
        if not inRange(e['wavelength'], wavelength):
            continue
        if not inRange(e['temperature'], temperature):
            continue
        if not inRange(e['magneticField'], field):
            continue
        if minA3Step is not None:
            step = e['a3Step']
            if np.isnan(step) or step < minA3Step:
                continue
        if firstNumor is not None and (e.get('numor') or 0) < firstNumor:
            continue
        if lastNumor is not None and (e.get('numor') or 0) > lastNumor:
            continue
        if text:
            hay = ' '.join([e['name'], e['sampleName'], e['title'],
                            e['scanCommand']]).lower()
            if text not in hay:
                continue
        out.append(e)
    return out


# --------------------------------------------------------------------------- #
#  Experiment planner
# --------------------------------------------------------------------------- #
#
# DMCpy has no HKL -> A3 predictor.  Predict.py draws the accessible |Q| rings
# and stops there, and calcualteHKLToA3A4Z answers for one reflection at a time
# with no notion of what a scan covers.
#
# The relation used here is the same one alignToRefs inverts:
# converterToA3A4Z takes a Q in the sample's frame and returns the A3, A4 and
# vertical position that put it on the detector.  Two things need care.
#
#   * A3 comes back on an arbitrary branch.  A scan running 140..212 deg will
#     not contain a reflection reported at -182.91, even though +177.09 is the
#     same setting.  Everything is therefore wrapped into one branch anchored
#     on the scan itself before any comparison.
#
#   * |Q| is bounded by the detector's 2theta coverage, not by 2k.  With the
#     detector at -4..-136 deg the reachable shell is 0.097..2.58 1/AA while 2k
#     is 2.78, so the outer 8% of reciprocal space is not measurable at all.
#
# Validated against dmc2022n012105/12106 (CsCuCl3, lambda 4.5153): both
# reflections used to fix the UB, (1 1 0) and (0 0 6), are predicted into the
# measured A3 segments, and cutting the data at the predicted (1 1 0) gives a
# peak at L = -0.011 with a peak-to-median ratio of 199.


def wrapInto(angle, lo):
    """Bring an angle onto the branch [lo, lo+360)."""
    return lo + np.mod(np.asarray(angle, dtype=float) - lo, 360.0)


# What the planner asks for a ZEBRA file: the names, arguments and returns of DMCpy, for the lit part of the flat panel
# (flatPanel, UNVERIFIED) in normal beam. The arguments have no place for the arm, which is that of the file given to
# usePanel, nor for a layer of the map, which is Qz = 0 or `qz`. An arm nearer to the beam than half the panel is not meant.

_file = None


def usePanel(df):
    """The file whose arm the planner's functions are worked out for (the window gives the first one loaded)."""
    global _file
    _file = df


def _planned():
    if _file is None:
        raise ValueError('where the arm of the detector stands comes from a file, and none is loaded')
    if _file.instrGeometry != 'nb':
        raise ValueError('%s: a bisecting scan turns the crystal about another axis than A3: there is no plan for it'
                         % _file.fileName)
    return _file


def _sweptByPanel(qMin, qMax, Ki, a3Start, a3Stop, nRadius, nArc, qz):
    df = _planned()
    rows, columns = [np.flatnonzero((~df.edgeMask).any(axis=axis)) for axis in (1, 0)]
    height = df.q_temp[2] * Ki / df.Ki
    # gamma at which each lit column has that layer, if it has
    gammas = np.array([np.interp(qz, height[rows, c], -df.twoTheta[rows, c]) for c in columns
                       if height[rows[0], c] <= qz <= height[rows[-1], c]])
    lo, hi = float(a3Start), float(a3Stop)
    hi += 360.0 if hi < lo else 0.0
    if len(gammas) < 2 or hi - lo <= 0.0:
        return np.array([]), np.array([])
    gamma = np.deg2rad(np.linspace(gammas.min(), gammas.max(), 8 * nRadius))
    cosine = np.sqrt(1.0 - (qz / Ki) ** 2)
    q = np.array([Ki * np.sin(gamma) * cosine, Ki * (np.cos(gamma) * cosine - 1.0)])
    length = np.sqrt(q[0] ** 2 + q[1] ** 2 + qz ** 2)
    q = q[:, (length >= qMin - 1e-9) & (length <= qMax + 1e-9)]
    if q.shape[1] < 2:
        return np.array([]), np.array([])
    q = q[:, np.argsort(np.hypot(*q))]

    def turned(v, a3):
        a = np.deg2rad(a3)
        return np.array([np.cos(a) * v[0] + np.sin(a) * v[1], -np.sin(a) * v[0] + np.cos(a) * v[1]])
    if hi - lo >= 360.0:
        turn = np.linspace(0.0, 360.0, 361)
        x, y = np.concatenate([turned(q[:, -1], turn), turned(q[:, 0], turn[::-1])], axis=1)
    else:
        turn = np.linspace(hi, lo, nArc)
        x, y = np.concatenate([turned(q, hi), turned(q[:, -1], turn), turned(q[:, ::-1], lo), turned(q[:, 0], turn[::-1])], axis=1)
    return x, y


def _a3OnPanel(qx, qy, Ki, qz):
    side, rho = 1.0 if _planned().twoThetaPosition >= 0 else -1.0, float(np.hypot(qx, qy))
    if rho < 1e-12:
        return 0.0, rho
    turn = np.arccos(np.clip(-(rho ** 2 + qz ** 2) / (2.0 * Ki * rho), -1.0, 1.0))
    a = [np.arctan2(qx, qy) + sign * turn for sign in (1.0, -1.0)]
    a3 = max(a, key=lambda v: side * (np.cos(v) * qx - np.sin(v) * qy))       # the one that leaves to the side of the panel
    return float(np.rad2deg(a3)), rho


def qRange(twoTheta, Ki):
    """(|Q|min, |Q|max) reachable given the detector's 2theta coverage."""
    if not flatPanel.CYLINDER:
        q = np.linalg.norm(_planned().q_temp, axis=0)[~_file.edgeMask] * Ki / _file.Ki
        return float(q.min()), float(q.max())
    tth = np.abs(np.asarray(twoTheta, dtype=float))
    tth = tth[np.isfinite(tth)]
    if tth.size == 0:
        return 0.0, 2.0 * Ki
    return (2.0 * Ki * np.sin(np.deg2rad(tth.min()) / 2.0),
            2.0 * Ki * np.sin(np.deg2rad(tth.max()) / 2.0))


#: The radius of the detector that loadDataFile gives a file (a literal there, not a name).
DEFAULT_RADIUS = 0.8


def defaultTwoTheta():
    """The two theta of the pixels of a detector at position 0, as DMCpyZEBRA's own
    DataFile sets them (its twoThetaPosition setter is run on a stand-in), for the
    planner without any file: what a file would have, shifted by its position."""
    if not flatPanel.CYLINDER:
        return None             # where the arm of a flat panel stands comes from a file: qRange and the others say so
    import types
    from DMCpyZEBRA import DataFile
    stand = types.SimpleNamespace(A3=np.zeros(1), countShape=(1, 1, 1), _twoThetaOffset=0.0)
    DataFile.DataFile.twoThetaPosition.fset(stand, None)
    return np.asarray(stand.twoTheta, dtype=float)


def reachableReflections(sample, Ki, qMin, qMax, radius=0.8, hklMax=(4, 4, 8),
                         a3Branch=0.0, zMax=0.1024, height=0.0):
    """Every HKL whose |Q| is on the reachable shell, with the A3 that reaches it.

    Returns a list of dicts with H, K, L, q, Qx, Qy, Qz, A3, A4, Z.  A3 is
    wrapped onto the branch starting at a3Branch so it can be compared with a
    scan range.

    Qx, Qy, Qz are in the sample frame after alignToRefs, where the scattering
    plane is the xy plane -- so |Qz| is the reflection's distance out of the
    plane, and Qx, Qy are its position on the reciprocal-space map.

    A reflection further out of the plane than the detector is high is left
    out: the scattered beam leaves at sin(nu) = Qz / Ki, and the detector
    reaches from tan(nu) = (-zMax - height) / radius to (zMax - height) / radius
    as seen from a sample at `height` (m, DataFile.sampleOffsetZ).

    qMin and qMax are those of `qRange`: the |Q| at the two ends of the
    detector's 2theta range in the scattering plane. A reflection is kept when
    its in-plane angle A4 is within that range -- the detector is a range of
    in-plane angles at every height, and cos(2theta) = cos(A4) cos(nu), so out
    of the plane |Q| alone lets through reflections just beyond either end.

    (ZEBRA) On the flat panel the reach is that of `_layerOnPanel`, which sees
    the panel from the height of the file itself; `height` is not used there.
    """
    if not flatPanel.CYLINDER:
        return _layerOnPanel(sample, float(Ki), qMin, qMax, hklMax, a3Branch)
    hMax, kMax, lMax = hklMax
    a4Min, a4Max = [float(np.rad2deg(2.0 * np.arcsin(min(q / (2.0 * Ki), 1.0)))) for q in (qMin, qMax)]
    top = Ki * (zMax - height) / np.hypot(radius, zMax - height)
    bottom = -Ki * (zMax + height) / np.hypot(radius, zMax + height)
    out = []
    for H in range(-hMax, hMax + 1):
        for K in range(-kMax, kMax + 1):
            for L in range(-lMax, lMax + 1):
                if H == 0 and K == 0 and L == 0:
                    continue
                qx, qy, qz = [float(v) for v in
                              np.ravel(sample.calculateHKLToQxQyQz(H, K, L))[:3]]
                q = float(np.sqrt(qx * qx + qy * qy + qz * qz))
                if q > 2.0 * Ki or qz > top or qz < bottom:
                    continue
                A3, A4, Z = TasUBlibDEG.converterToA3A4Z(
                    qx, qy, qz, Ki, Ki, A4Sign=-1, radius=radius)
                A3, A4, Z = float(A3), float(A4), float(Z)
                if not np.isfinite(A4) or not a4Min - 1e-7 <= abs(A4) <= a4Max + 1e-7:
                    continue
                out.append({'H': H, 'K': K, 'L': L, 'q': q,
                            'Qx': qx, 'Qy': qy, 'Qz': qz,
                            'A3': float(wrapInto(A3, a3Branch)),
                            'A4': A4, 'Z': Z})
    out.sort(key=lambda r: r['q'])
    return out


def _layerOnPanel(sample, k, qMin, qMax, hklMax, a3Branch):
    """(ZEBRA) What the lit panel reaches where the arm stands ('reached'), and with it every reflection of the shell within the
    half height of the lit panel of the horizontal plane, whatever the arm's nu, at the A3 that brings it to the side of the arm
    (the planner predicts all the peaks around). 'offPlane': the distance from the plane of the projection
    vectors, what the plane tolerance of the planner is about."""
    df = _planned()
    out = [dict(r, reached=True) for r in reachableOnPanel(df, sample, hklMax, a3Branch, lit=True, Ki=k) if qMin <= r['q'] <= qMax]
    panel, rows = df.panel(), np.flatnonzero((~df.edgeMask).any(axis=1))
    zMax = k * np.sin(np.arctan(max(panel.offset[1] - rows[0] + 0.5, rows[-1] + 0.5 - panel.offset[1]) * panel.size[1] / panel.distance))
    taken = {(r['H'], r['K'], r['L']) for r in out}
    for H, K, L in itertools.product(*[range(-int(n), int(n) + 1) for n in hklMax]):
        q = np.ravel(sample.calculateHKLToQxQyQz(H, K, L))[:3].astype(float)
        length = float(np.linalg.norm(q))
        if (H, K, L) in taken or length < 1e-12 or not qMin <= length <= qMax or abs(q[2]) > zMax or length ** 2 / (2.0 * k) > np.hypot(q[0], q[1]):
            continue
        a3 = _a3OnPanel(q[0], q[1], k, q[2])[0]
        a = np.deg2rad(a3)
        kf = np.array([np.cos(a) * q[0] - np.sin(a) * q[1], np.sin(a) * q[0] + np.cos(a) * q[1] + k, q[2]])
        out.append({'H': H, 'K': K, 'L': L, 'q': length, 'Qx': q[0], 'Qy': q[1], 'Qz': q[2], 'A3': float(wrapInto(a3, a3Branch)),
                    'A4': float(-np.rad2deg(np.arctan2(kf[0], kf[1]))), 'Z': None, 'reached': False})
    vectors = getattr(sample, 'projectionVectors', None)
    normal = None if vectors is None else np.cross(*[np.ravel(sample.calculateHKLToQxQyQz(*np.asarray(vectors, float)[:, i]))[:3] for i in (0, 1)])
    for r in out:
        r['offPlane'] = abs(r['Qz']) if normal is None else abs(float(np.dot([r['Qx'], r['Qy'], r['Qz']], normal / np.linalg.norm(normal))))
    out.sort(key=lambda r: r['q'])
    return out


def panelQRange(df):
    """(|Q|min, |Q|max) of the pixels of a scan."""
    q = np.linalg.norm(df.q_temp, axis=0)
    return float(q.min()), float(q.max())


def reachableOnPanel(df, sample, hklMax, a3Branch=0.0, lit=False, Ki=None):
    """Every HKL that a turn of A3 brings onto the panel of a normal-beam scan, where its arm stands.

    As `reachableReflections`, with the row and the column it arrives at (not whole). A reflection that crosses the panel
    at two A3 is there twice. The panel is flat and tilts with the arm (flatPanel, UNVERIFIED). lit: only on the part of
    it that is used.
    """
    if df.instrGeometry != 'nb':
        raise ValueError('a bisecting scan turns the crystal about another axis than A3: there is no plan for it')
    panel, k, height = df.panel(), float(Ki or df.Ki), np.array([0.0, 0.0, float(df.sampleOffsetZ)])
    out = []
    ranges = [range(-int(n), int(n) + 1) for n in hklMax]
    for H, K, L in ((h, k_, l) for h in ranges[0] for k_ in ranges[1] for l in ranges[2]):
        qx, qy, qz = [float(v) for v in np.ravel(sample.calculateHKLToQxQyQz(H, K, L))[:3]]
        rho, length = np.hypot(qx, qy), np.sqrt(qx * qx + qy * qy + qz * qz)
        target = -length ** 2 / (2.0 * k)           # the y of Q in the laboratory that elastic scattering needs
        if rho < 1e-12 or abs(target) > rho:
            continue
        turn = np.arccos(target / rho)
        for sign in (1.0, -1.0) if 0.0 < turn < np.pi else (1.0,):
            a = np.arctan2(qx, qy) + sign * turn
            kf = np.array([np.cos(a) * qx - np.sin(a) * qy, target + k, qz])
            pixel = panel.pixelOf(kf, height)
            if pixel is None:
                continue
            row, column = [int(np.clip(round(v), 0, n - 1)) for v, n in zip(pixel, df.edgeMask.shape)]
            if lit and df.edgeMask[row, column]:
                continue
            place = panel.at(*pixel)
            out.append({'H': H, 'K': K, 'L': L, 'q': length, 'Qx': qx, 'Qy': qy, 'Qz': qz,
                        'A3': float(wrapInto(np.rad2deg(a), a3Branch)), 'A4': float(-np.rad2deg(np.arctan2(place[0], place[1]))),
                        'Z': float(place[2]), 'row': pixel[0], 'column': pixel[1]})
    out.sort(key=lambda r: r['q'])
    return out


def predictedInScan(df, sample):
    """{(H, K, L): Q} of what a scan has in the Bragg condition on the part of the panel that is used: within its A3, from half
    a step before its first usable frame to half a step after the last. Nothing for a bisecting scan."""
    if df.instrGeometry != 'nb':
        return {}
    a3 = np.sort(np.asarray(df.A3, dtype=float)[~df.frameMask])
    half = 0.5 * float(np.median(np.diff(a3))) if len(a3) > 1 else 0.0
    found = reachableOnPanel(df, sample, hklBounds(sample, panelQRange(df)[1]), a3Branch=a3[0] - half, lit=True)
    return {(r['H'], r['K'], r['L']): [r['Qx'], r['Qy'], r['Qz']] for r in found if r['A3'] <= a3[-1] + half + 1e-9}


def hklBounds(sample, qMax):
    """Smallest H, K, L search range that cannot miss a reflection.

    A reflection at (H,K,L) has |Q| >= |H| * d(a*) where d(a*) is the spacing
    of the a* planes -- the component of a* perpendicular to b* and c*.  So
    once |H| exceeds qMax / d(a*) nothing further out can be inside the shell,
    and the same for K and L.  Deriving it beats asking the user for a guess
    that is either too small (missing peaks) or far too large (slow).
    """
    axes = [np.ravel(sample.calculateHKLToQxQyQz(*hkl))[:3]
            for hkl in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
    bounds = []
    for i in range(3):
        a = axes[i]
        b, c = axes[(i + 1) % 3], axes[(i + 2) % 3]
        n = np.cross(b, c)
        norm = np.linalg.norm(n)
        # perpendicular spacing; falls back to |a| for a degenerate cell
        spacing = abs(float(np.dot(a, n)) / norm) if norm > 1e-12             else float(np.linalg.norm(a))
        if spacing < 1e-9:
            bounds.append(1)
        else:
            bounds.append(int(np.ceil(float(qMax) / spacing)))
    return tuple(max(b, 1) for b in bounds)


def inPlane(reflections, tolerance):
    """Reflections lying within tolerance of the scattering plane (|Qz| small)."""
    return [r for r in reflections if r.get('offPlane', abs(r['Qz'])) <= tolerance]      # (ZEBRA) offPlane: _layerOnPanel


# --------------------------------------------------------------------------- #
#  The region an A3 range sweeps
# --------------------------------------------------------------------------- #
#
# Rotating the sample about z rotates reciprocal space rigidly under a fixed
# Ewald sphere, so the A3 that brings an in-plane point into reflection depends
# on the point's azimuth only through a shift:
#
#     A3(q, phi) = A3(q, 0) - phi
#
# and A3(q, 0) is just the Bragg angle, -arcsin(q / 2k).  Both were checked
# against TasUBlibDEG.converterToA3A4Z to machine precision (0.0e+00 over
# several radii and azimuths), and A4 was confirmed to depend on |Q| alone.
#
# So the set an A3 range reaches is, at each radius, an arc of angular width
# equal to the range, whose position turns with radius because the Bragg angle
# does.  The region is that arc family: an annular band with a spiral twist,
# bounded by two curves of constant A3 and the two circles of the reachable
# shell.  Writing it down closed-form means the shading costs no calls to the
# converter at all, and cannot drift away from the point-by-point colouring.


def braggA3(q, Ki):
    """The A3 that puts a point of length q, lying on +x, into reflection.

    UB.braggA3 for the vector (q, 0, 0) and a detector on positive x, for one
    length or an array of them. A length beyond backscattering is held at
    the limit, -90 degrees, and a negative one mirrors the positive.
    """
    Ki = float(Ki)

    def one(length):
        if not abs(length) < 2.0 * Ki:
            return -90.0 * np.sign(length)
        a3 = UB.braggA3([abs(length), 0.0, 0.0], Ki)
        return 0.0 if a3 is None else np.sign(length) * a3      # None: the origin

    return np.vectorize(one, otypes=[float])(q)[()]


def sweptRegion(qMin, qMax, Ki, a3Start, a3Stop, nRadius=241, nArc=181, qz=0.0):
    """Polygon (x, y) outlining the reciprocal space an A3 range sweeps.

    Returns a pair of arrays tracing a closed boundary, ready for fill().  A
    range of 360 degrees or more returns the whole annulus, as two rings that
    fill to an annulus under either winding rule.
    """
    if not flatPanel.CYLINDER:
        return _sweptByPanel(qMin, qMax, Ki, a3Start, a3Stop, nRadius, nArc, qz)
    qMin, qMax = float(min(qMin, qMax)), float(max(qMin, qMax))
    lo, hi = float(a3Start), float(a3Stop)
    if hi < lo:
        hi += 360.0
    width = hi - lo
    if width <= 0.0:
        return np.array([]), np.array([])

    if width >= 360.0:
        theta = np.linspace(0.0, 2.0 * np.pi, 361)
        x = np.concatenate([qMax * np.cos(theta), qMin * np.cos(theta[::-1])])
        y = np.concatenate([qMax * np.sin(theta), qMin * np.sin(theta[::-1])])
        return x, y

    q = np.linspace(qMin, qMax, nRadius)
    a3q = braggA3(q, Ki)
    # leading edge (A3 = hi), outer arc, trailing edge (A3 = lo), inner arc
    leading = np.deg2rad(a3q - hi)
    trailing = np.deg2rad(a3q - lo)
    outer = np.deg2rad(np.linspace(a3q[-1] - hi, a3q[-1] - lo, nArc))
    inner = np.deg2rad(np.linspace(a3q[0] - lo, a3q[0] - hi, nArc))
    x = np.concatenate([q * np.cos(leading), qMax * np.cos(outer),
                        q[::-1] * np.cos(trailing[::-1]), qMin * np.cos(inner)])
    y = np.concatenate([q * np.sin(leading), qMax * np.sin(outer),
                        q[::-1] * np.sin(trailing[::-1]), qMin * np.sin(inner)])
    return x, y


def mergeSegments(segments, tol=1e-6):
    """Merge overlapping or touching (lo, hi) A3 ranges."""
    spans = sorted((min(a, b), max(a, b)) for a, b in segments
                   if np.isfinite(a) and np.isfinite(b))
    if not spans:
        return []
    merged = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1] + tol:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [tuple(s) for s in merged]


def coverage(segments, reflections):
    """Split reflections into those inside the measured A3 segments and those not.

    Returns (covered, missed, gaps) where gaps are the A3 intervals between the
    merged segments -- what you would have to measure to complete the coverage.
    """
    merged = mergeSegments(segments)
    covered, missed = [], []
    for r in reflections:
        if any(lo <= r['A3'] <= hi for lo, hi in merged):
            covered.append(r)
        else:
            missed.append(r)
    gaps = []
    for i in range(len(merged) - 1):
        gaps.append((merged[i][1], merged[i + 1][0]))
    return covered, missed, gaps


# --------------------------------------------------------------------------- #
#  Measurement plans
# --------------------------------------------------------------------------- #
#
# A DMC single-crystal measurement is an A3 scan counting to a monitor preset
# at each step, repeated over whatever sample environment conditions are
# wanted.  The numbers below come from real DMC scans: presets of 4000,
# 11000 and 22000 monitor counts, with a total time per step of 13.3 s at
# preset 4000 and 36.7 s at
# preset 11000 -- about 300 monitor counts per second in both cases.
#
# The instrument command syntax is NOT recorded in the data files: scanCommand
# is 'None' in every numor checked.  The templates below are therefore a
# starting point to be checked against the instrument, not verified syntax,
# and they are editable so that a wrong guess costs nothing.

DEFAULT_MONITOR_RATE = 300.0        # monitor counts per second, measured above

DEFAULT_TEMPLATES = {
    'setTemperature': 'drive te {temperature:g}',
    'setField': 'drive ma {field:g}',
    'sleep': 'wait {seconds:g}',
    'scan': 'scan a3 {start:g} {stop:g} {step:g} {preset:g}',
    'comment': '# {text}',
}

TEMPLATE_FIELDS = {
    'setTemperature': ['temperature'],
    'setField': ['field'],
    'sleep': ['seconds'],
    'scan': ['start', 'stop', 'step', 'preset', 'points', 'label'],
    'comment': ['text'],
}


def newRegion(a3Start, a3Stop, a3Step=0.25, preset=11000.0, label=''):
    lo, hi = float(min(a3Start, a3Stop)), float(max(a3Start, a3Stop))
    return {'a3Start': lo, 'a3Stop': hi, 'a3Step': float(a3Step),
            'preset': float(preset), 'label': label}


def regionPoints(region):
    """Steps in an A3 scan, counting both ends as the real scans do."""
    step = abs(float(region['a3Step']))
    if step <= 0:
        return 0
    span = abs(float(region['a3Stop']) - float(region['a3Start']))
    return int(round(span / step)) + 1


def regionTime(region, rate=DEFAULT_MONITOR_RATE):
    """Estimated seconds for one A3 scan, from the monitor preset."""
    if rate <= 0:
        return float('nan')
    return regionPoints(region) * float(region['preset']) / float(rate)


def parseValues(text):
    """'1.5, 5, 10' or '1.5 5 10' -> [1.5, 5.0, 10.0].  Empty text -> []."""
    parts = [p for p in str(text).replace(',', ' ').split() if p]
    return [float(p) for p in parts]


def buildSteps(regions, temperatures=None, fields=None, settle=0.0,
               sleepAfterScan=0.0, conditionsOuter=True):
    """The ordered list of steps a measurement plan performs.

    Setting the sample environment comes first, always: nothing should be
    counted before the cryostat is where it is supposed to be.  With no
    temperatures or fields given, the regions are measured once at whatever the
    environment already is.

    conditionsOuter puts the environment loop outside the region loop -- set
    the condition once, measure every region, then move on -- which is what you
    want when changing temperature is slow.  The other order revisits every
    condition once per region.
    """
    temperatures = list(temperatures or [])
    fields = list(fields or [])
    if temperatures and fields:
        conditions = [{'temperature': t, 'field': b}
                      for t in temperatures for b in fields]
    elif temperatures:
        conditions = [{'temperature': t, 'field': None} for t in temperatures]
    elif fields:
        conditions = [{'temperature': None, 'field': b} for b in fields]
    else:
        conditions = [{'temperature': None, 'field': None}]

    def conditionSteps(cond):
        out = []
        described = []
        if cond['temperature'] is not None:
            out.append({'kind': 'setTemperature',
                        'temperature': cond['temperature']})
            described.append('T = %g K' % cond['temperature'])
        if cond['field'] is not None:
            out.append({'kind': 'setField', 'field': cond['field']})
            described.append('B = %g T' % cond['field'])
        if described:
            out.insert(0, {'kind': 'comment', 'text': ', '.join(described)})
            if settle > 0:
                out.append({'kind': 'sleep', 'seconds': float(settle)})
        return out

    def scanSteps(region):
        out = [{'kind': 'scan', 'start': region['a3Start'],
                'stop': region['a3Stop'], 'step': region['a3Step'],
                'preset': region['preset'], 'points': regionPoints(region),
                'label': region.get('label', '')}]
        if sleepAfterScan > 0:
            out.append({'kind': 'sleep', 'seconds': float(sleepAfterScan)})
        return out

    steps = []
    if conditionsOuter:
        for cond in conditions:
            steps.extend(conditionSteps(cond))
            for region in regions:
                steps.extend(scanSteps(region))
    else:
        for region in regions:
            if region.get('label'):
                steps.append({'kind': 'comment', 'text': region['label']})
            for cond in conditions:
                steps.extend(conditionSteps(cond))
                steps.extend(scanSteps(region))
    return steps


def totalTime(steps, rate=DEFAULT_MONITOR_RATE):
    """Estimated seconds for a whole plan.  Ramping time is not included."""
    seconds = 0.0
    for step in steps:
        if step['kind'] == 'scan':
            seconds += regionTime({'a3Start': step['start'],
                                   'a3Stop': step['stop'],
                                   'a3Step': step['step'],
                                   'preset': step['preset']}, rate)
        elif step['kind'] == 'sleep':
            seconds += float(step['seconds'])
    return seconds


def formatDuration(seconds):
    """Seconds as a human-sized string."""
    if not np.isfinite(seconds):
        return 'unknown'
    seconds = float(seconds)
    if seconds < 60:
        return '%.0f s' % seconds
    if seconds < 3600:
        return '%d min' % int(round(seconds / 60.0))
    hours = int(seconds // 3600)
    minutes = int(round((seconds - 3600 * hours) / 60.0))
    if minutes == 60:
        hours, minutes = hours + 1, 0
    if hours < 24:
        return '%d h %02d min' % (hours, minutes)
    return '%d d %d h' % (hours // 24, hours % 24)


def formatScript(steps, templates=None, header=True,
                 rate=DEFAULT_MONITOR_RATE, totalSeconds=None):
    """Render steps into script lines using the command templates.

    totalSeconds overrides the counting-only estimate in the header, so the
    script can quote the same figure as the timeline -- which includes the
    time spent ramping the cryostat.
    """
    tpl = dict(DEFAULT_TEMPLATES)
    tpl.update(templates or {})
    if totalSeconds is None:
        totalSeconds = totalTime(steps, rate)
    lines = []
    if header:
        for text in ('written by the ZEBRA browser',
                     'CHECK THE COMMAND SYNTAX against the instrument before '
                     'running this',
                     'estimated time %s, assuming %g monitor counts per second'
                     % (formatDuration(totalSeconds), rate)):
            lines.append(tpl['comment'].format(text=text))
        lines.append('')
    for step in steps:
        kind = step['kind']
        try:
            lines.append(tpl[kind].format(**step))
        except (KeyError, IndexError, ValueError) as exc:
            lines.append(tpl['comment'].format(
                text='could not render %s: %s' % (kind, exc)))
    return lines


def a3OfPoint(qx, qy, Ki, qz=0.0):
    """The A3 that brings the in-plane point (qx, qy) into reflection.

    The inverse of the relation the swept region is drawn from,
    A3(q, phi) = braggA3(q) - phi, so dragging across the map reads back an
    A3 range directly.  Returns (A3, |Q|).
    """
    if not flatPanel.CYLINDER:
        return _a3OnPanel(qx, qy, Ki, qz)
    q = float(np.hypot(qx, qy))
    phi = float(np.rad2deg(np.arctan2(qy, qx)))
    return float(braggA3(q, Ki)) - phi, q


# --------------------------------------------------------------------------- #
#  Timeline
# --------------------------------------------------------------------------- #
#
# Modelled on a plotting script for CFMS sequences, which draws what a sequence
# will actually do rather than just listing it.  Two ideas are taken from it.
#
# The first is that the plan has to be expanded into timed legs before it can
# be drawn or costed, because a setpoint is not instantaneous: driving the
# cryostat from 1.5 K to 10 K takes real time, and a plan that ignores it
# understates the night by hours.
#
# The second is that a leg carries a kind, so counting can be told apart from
# positioning.  Only the 'count' legs produce data; 'drive' and 'wait' are the
# cost of getting there.  That distinction is what makes the picture worth
# looking at -- it shows at a glance how much of the night is spent measuring.
#
# The ramp rates are nominal, so the total is an estimate and, as in seqplot,
# a lower bound: it does not model the magnet's approach behaviour, the
# cryostat overshooting, or any per-point overhead beyond the monitor preset.

DEFAULT_T_RATE = 1.0        # K per minute, nominal
DEFAULT_B_RATE = 0.5        # T per minute, nominal


def timeline(steps, tStart=None, bStart=0.0, rate=DEFAULT_MONITOR_RATE,
             tRate=DEFAULT_T_RATE, bRate=DEFAULT_B_RATE):
    """Expand a plan into timed legs.

    Returns (legs, totalSeconds).  Each leg is a dict with t0/t1 in seconds,
    the temperature and field at both ends, and a kind:

        'drive'   ramping the cryostat or the magnet to a setpoint
        'wait'    settling, or an explicit sleep
        'count'   an A3 scan -- the only kind that produces data

    tStart defaults to the first temperature the plan asks for, so a plan that
    opens by driving to base does not show a spurious ramp from room
    temperature.
    """
    if tStart is None:
        wanted = [s['temperature'] for s in steps if s['kind'] == 'setTemperature']
        tStart = wanted[0] if wanted else float('nan')

    legs = []
    t = 0.0
    T = float(tStart)
    B = float(bStart)

    def add(kind, seconds, T1=None, B1=None):
        nonlocal t, T, B
        seconds = max(float(seconds), 0.0)
        if seconds <= 0.0:
            return
        T1 = T if T1 is None else float(T1)
        B1 = B if B1 is None else float(B1)
        legs.append({'t0': t, 't1': t + seconds, 'kind': kind,
                     'T0': T, 'T1': T1, 'B0': B, 'B1': B1})
        t += seconds
        T, B = T1, B1

    for step in steps:
        kind = step['kind']
        if kind == 'setTemperature':
            target = float(step['temperature'])
            if np.isfinite(T) and tRate > 0:
                add('drive', abs(target - T) / tRate * 60.0, T1=target)
            else:
                T = target
        elif kind == 'setField':
            target = float(step['field'])
            if np.isfinite(B) and bRate > 0:
                add('drive', abs(target - B) / bRate * 60.0, B1=target)
            else:
                B = target
        elif kind == 'sleep':
            add('wait', float(step['seconds']))
        elif kind == 'scan':
            add('count', regionTime({'a3Start': step['start'],
                                     'a3Stop': step['stop'],
                                     'a3Step': step['step'],
                                     'preset': step['preset']}, rate))
    return legs, t


def countingFraction(legs):
    """Share of the plan actually spent counting, 0 to 1."""
    total = sum(l['t1'] - l['t0'] for l in legs)
    if total <= 0:
        return 0.0
    counting = sum(l['t1'] - l['t0'] for l in legs if l['kind'] == 'count')
    return counting / total


# --------------------------------------------------------------------------- #
#  Peak refinement
# --------------------------------------------------------------------------- #
#
# Refining a peak means cutting through it and finding the centre.  The
# question is which three directions to cut along.
#
# Qx, Qy, Qz are the wrong choice: the resolution of a Bragg peak measured by
# an A3 scan on a 2D detector is strongly anisotropic, and its principal axes
# are not the lab axes.  Radially the width comes from the wavelength spread
# and the two-theta resolution; transverse to Q in the plane it comes from the
# A3 step and the sample mosaic; vertically it comes from the detector's out
# of plane coverage.  Cutting along Qx mixes all three together, so the fitted
# centre in one direction depends on the width in another.
#
# So the triad is: along Q, transverse to Q in the scattering plane, and
# vertical.  Orthonormalised, so the three cuts are independent.


def peakDirections(q):
    """Orthonormal triad at q: (along Q, in-plane transverse, vertical).

    The third is q-cross-transverse rather than plain z, so the three stay
    orthogonal even when the reflection sits a little out of the plane.
    """
    q = np.asarray(q, dtype=float).ravel()[:3]
    n = np.linalg.norm(q)
    if n < 1e-12:
        return (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                np.array([0, 0, 1.0]))
    radial = q / n
    z = np.array([0.0, 0.0, 1.0])
    transverse = np.cross(z, radial)
    if np.linalg.norm(transverse) < 1e-8:
        # q points along z, so any perpendicular will do
        transverse = np.cross(np.array([1.0, 0.0, 0.0]), radial)
    transverse = transverse / np.linalg.norm(transverse)
    vertical = np.cross(radial, transverse)
    return radial, transverse, vertical


DIRECTION_NAMES = ('along Q', 'transverse', 'vertical')


def centreOfCut(offsets, intensity, flatTop=False):
    """Centre of a 1-D peak.

    Returns (centre, halfWidth, height, peakOverMedian, method), or None if
    there is nothing peak-like to measure.  method is 'gauss', 'flatTop' or
    'centroid', so a plot can draw what was actually fitted rather than
    assuming.

    flatTop is for the vertical direction.  The out-of-plane profile is set by
    the detector's finite height rather than by resolution, so it is close to
    a trapezoid -- flat across the top with sloping sides.  A Gaussian has no
    business there: it would fit the plateau badly and put the centre wherever
    the noise on top happens to lean.  Instead the two half-height edges are
    found and the centre is the point midway between them, which is exactly
    right for any symmetric flat-topped shape.
    """
    offsets = np.asarray(offsets, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    good = np.isfinite(offsets) & np.isfinite(intensity)
    x, y = offsets[good], intensity[good]
    if x.size < 4:
        return None
    base = np.median(y)
    peak = np.max(y)
    if not np.isfinite(peak) or peak <= base:
        return None
    ratio = peak / base if base > 0 else np.inf

    if flatTop:
        edges = halfHeightEdges(x, y, base, peak)
        if edges is not None:
            lo, hi = edges
            return (0.5 * (lo + hi), 0.5 * (hi - lo), float(peak - base),
                    float(ratio), 'flatTop')
        # nothing crossed half height; fall through and try the fit

    try:
        H, A, x0, sigma = gauss_fit(x, y)
        sigma = abs(float(sigma))
        # a fit that ran away is worse than no fit
        if (np.isfinite(x0) and np.isfinite(sigma) and sigma > 0
                and x.min() <= x0 <= x.max() and sigma < (x.max() - x.min())):
            return float(x0), sigma, float(A), float(ratio), 'gauss'
    except Exception:
        pass

    # centroid over everything above half height -- immune to a bad fit
    half = base + 0.5 * (peak - base)
    m = y >= half
    if m.sum() < 2 or (y[m] - base).sum() <= 0:
        return None
    w = y[m] - base
    centre = float((x[m] * w).sum() / w.sum())
    spread = float(np.sqrt(((x[m] - centre) ** 2 * w).sum() / w.sum()))
    return centre, spread, float(peak - base), float(ratio), 'centroid'


def halfHeightEdges(x, y, base, peak):
    """The outermost half-height crossings, linearly interpolated.

    Returns (left, right) or None if the profile never crosses on both sides.
    """
    half = base + 0.5 * (peak - base)
    above = np.where(y >= half)[0]
    if above.size == 0:
        return None
    first, last = int(above[0]), int(above[-1])

    def cross(i, j):
        """Where the segment between samples i and j passes half height."""
        if j < 0 or j >= x.size:
            return None
        dy = y[j] - y[i]
        if abs(dy) < 1e-30:
            return float(x[i])
        return float(x[i] + (half - y[i]) * (x[j] - x[i]) / dy)

    left = cross(first, first - 1)
    right = cross(last, last + 1)
    if left is None or right is None or right <= left:
        return None
    return left, right


MIN_PEAK_RATIO = 5.0        # peak over median below which there is no peak


def refinePeak(ds, q0, span=0.15, step=0.005, width=0.10, widthZ=0.10,
               iterations=2, minRatio=MIN_PEAK_RATIO, cutter=None):
    """Walk a rough Q onto the peak by cutting along the three resolution axes.

    q0 is in 1/AA.  Returns a dict with the refined 'q', the 'shift' applied,
    'cuts' describing each direction, and 'used' naming the directions that
    actually contributed.

    A direction whose cut has a peak-to-median below minRatio does not move
    the position at all.  Without that guard the refinement happily fits noise
    and walks away from a perfectly good starting point -- which is what it
    did on (0 0 3) and (1 1 6), both of them extinct in this space group.

    cutter is only for testing; by default DataSet.cut1D is used.
    """
    if cutter is None:
        def cutter(p1, p2):
            # arrays, not lists: with rlu=False cut1D subtracts the two points
            # directly and a list would raise
            return ds.cut1D(np.asarray(p1, dtype=float),
                            np.asarray(p2, dtype=float), rlu=False,
                            stepSize=step, width=width, widthZ=widthZ,
                            optimize=False)

    q = np.asarray(q0, dtype=float).ravel()[:3].copy()
    start = q.copy()
    cuts = {}
    for _ in range(max(int(iterations), 1)):
        directions = peakDirections(q)
        shift = np.zeros(3)
        for name, e in zip(DIRECTION_NAMES, directions):
            try:
                pos, I, err = cutter(q - span * e, q + span * e)
            except Exception as exc:
                cuts[name] = {'error': str(exc)}
                continue
            pos = np.asarray(pos, dtype=float)
            offsets = np.einsum('i,ij->j', e, pos - q.reshape(3, 1))
            found = centreOfCut(offsets, np.asarray(I, dtype=float),
                                flatTop=(name == 'vertical'))
            if found is None:
                cuts[name] = {'error': 'no peak found', 'offsets': offsets,
                              'intensity': np.asarray(I, float),
                              'error_bars': np.asarray(err, float)}
                continue
            centre, sigma, height, ratio, method = found
            weak = ratio < minRatio
            cuts[name] = {'centre': centre, 'sigma': sigma, 'height': height,
                          'ratio': ratio, 'used': not weak, 'method': method,
                          'offsets': offsets, 'intensity': np.asarray(I, float),
                          'error': np.asarray(err, float),
                          'base': float(np.nanmedian(np.asarray(I, float)))}
            if weak:
                cuts[name]['error'] = ('no peak: %.1f times the median, '
                                       'below %.1f' % (ratio, minRatio))
                continue
            shift = shift + centre * e
        q = q + shift
    used = [n for n in DIRECTION_NAMES if cuts.get(n, {}).get('used')]
    return {'q': q, 'start': start, 'shift': q - start, 'cuts': cuts,
            'used': used, 'ok': len(used) > 0,
            'directions': peakDirections(q)}
