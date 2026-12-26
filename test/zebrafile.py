# SPDX-License-Identifier: GPL-3.0-or-later
"""A ZEBRA file made in memory: nothing is written to disk."""
import io

import h5py
import numpy as np

KEEP = object()


def counts(n):
    """Every pixel of every frame has its own number: frame, column, row."""
    f, x, y = np.ogrid[:n, :256, :128]
    return (f * 100000 + x * 200 + y).astype(np.uint32)


def zebraFile(n=8, mode='nb', omega=KEEP, phi=0.0, chi=180.0, drop=(), units=None, scanLink=None, **other):
    """`other` replaces a dataset; its name is the HDF path with __ for /.
    units: {path: unit} of attributes; scanLink: name of the axis the file says is scanned."""
    if omega is KEEP:
        omega = 10.0 + 0.5 * np.arange(n)
    detector = 'entry1/ZEBRA/area_detector2/'
    values = {
        'entry1/zebra_mode': np.array([mode.encode()]),
        'entry1/title': np.array([b'a title']),
        'entry1/start_time': np.array([b'2000-01-01 12:00:00']),
        'entry1/sample/name': np.array([b'crystal']),
        'entry1/sample/rotation_angle': np.atleast_1d(np.float32(omega)),
        'entry1/sample/phi': np.atleast_1d(np.float32(phi)),
        'entry1/sample/chi': np.atleast_1d(np.float32(chi)),
        'entry1/sample/UB': np.float32([1, 2, 3, 4, 5, 6, 7, 8, 10]) / 100,
        'entry1/sample/cell': np.array([7.0, 7.1, 4.0, 90.0, 91.0, 120.0]),
        'entry1/sample/h': np.array([1.0]),
        'entry1/sample/k': np.array([-2.0]),
        'entry1/sample/l': np.array([0.5]),
        'entry1/sample/temperature': np.linspace(1.5, 1.6, n + 11),
        'entry1/control/Monitor': np.float32(1000 + np.arange(n)),
        'entry1/control/time': np.float32(10 + np.arange(n)),
        'entry1/ZEBRA/monochromator/wavelength': np.array([1.178]),
        detector + 'data': counts(n),
        detector + 'distance': np.array([538.0]),
        detector + 'polar_angle': np.float32([24.0]),
        detector + 'tilt_angle': np.float32([13.0]),
        detector + 'x': np.float32(-95 + 0.734 * np.arange(256)),
        detector + 'y': np.float32(-95 + 1.4809 * np.arange(128)),
        detector + 'x_pixel_size': np.array([0.734]),
        detector + 'y_pixel_size': np.array([1.4809]),
        detector + 'x_pixel_offset': np.array([128.0]),
        detector + 'y_pixel_offset': np.array([64.0]),
    }
    values.update({key.replace('__', '/'): value for key, value in other.items()})
    buffer = io.BytesIO()
    with h5py.File(buffer, 'w') as f:
        for key, value in values.items():
            if key not in drop:
                f[key] = value
        usual = {'entry1/ZEBRA/monochromator/wavelength': 'A', detector + 'distance': 'mm', detector + 'polar_angle': 'degree',
                 detector + 'tilt_angle': 'degree', detector + 'x_pixel_size': 'mm', detector + 'y_pixel_size': 'mm',
                 'entry1/sample/rotation_angle': 'deg', 'entry1/sample/phi': 'degree', 'entry1/sample/chi': 'degree'}
        for key, unit in dict(usual, **(units or {})).items():
            if key not in f:
                continue
            f[key].attrs['units'] = unit
        if scanLink:
            f['entry1/area_detector2/' + scanLink] = np.float32([1.0])
    buffer.seek(0)
    return buffer


def changed(change, **arguments):
    """A made-up file with `change(h5py.File)` done to it."""
    buffer = zebraFile(**arguments)
    with h5py.File(buffer, 'r+') as f:
        change(f)
    buffer.seek(0)
    return buffer


def onDisk(path, **arguments):
    """A made-up file on disk with what the data files of the package read beside the header: the link to the counts and the
    class of the instrument."""
    with open(path, 'wb') as f:
        f.write(zebraFile(**arguments).getbuffer())
    with h5py.File(path, 'r+') as f:
        if 'entry1/ZEBRA/area_detector2/data' in f:
            f['entry1/area_detector2/data'] = h5py.SoftLink('/entry1/ZEBRA/area_detector2/data')
        f['entry1/ZEBRA'].attrs['NX_class'] = np.bytes_('NXinstrument')
    return path
