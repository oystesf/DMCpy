# SPDX-License-Identifier: GPL-3.0-or-later
"""The read-only real scans of the local real-data tests, asked for by role.

Which scans these are (their file numbers, what their headers say, their frames, and the cell and spots of the sample)
is in a local file that is never tracked: test/realScans.json, or the file named in ZEBRA_REAL_LIST. Without it every
real test skips, as it does without the read-only copies (the folder named in ZEBRA_BUILD_DATA).

Roles: level (a normal-beam level scan with the UB of the file and many reflections), short (a short level scan),
line1-line3 (short level scans whose reflections lie along one line), lifted1-lifted3 (scans with the arm lifted, no UB),
liftedUB (a lifted scan with the UB of the file and frames at a wrong angle), bisecting1, bisecting2, bisectingNoNu
(bisecting scans; the stored hkl of the last has no nu), ringed (a normal-beam scan with a placeholder UB, frames at a
wrong angle and most peaks on powder rings) and otherZero (in ZEBRA_UB_DATA: the crystal of ringed, its UB stored for
another zero of omega). The section "files" of the list names other files by role (file(role)), the section "ccl" holds values measured on
them (measured(role)).
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.environ.get('ZEBRA_BUILD_DATA', '')
MORE = os.environ.get('ZEBRA_UB_DATA', '')
SHORT_WAVELENGTH = ('level', 'short', 'line1', 'line2', 'line3')
LIFTED = ('lifted1', 'lifted2', 'lifted3', 'liftedUB')
WITH_UB = ('level', 'liftedUB')


def listPath():
    return os.environ.get('ZEBRA_REAL_LIST') or os.path.join(HERE, 'realScans.json')


def read(path=None):
    """The local list, or None when there is none."""
    path = listPath() if path is None else path
    if not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


LIST = read()


def fact(key, role=None):
    """A value of the local list (that of a role if given); the test skips without it."""
    if LIST is None or key not in LIST:
        pytest.skip('no local list of the real scans')
    value = LIST[key]
    return value if role is None else value.get(role)


def file(role):
    """The file name of a role in the section "files" of the local list; the test skips without it."""
    found = fact('files').get(role)
    if found is None:
        pytest.skip('no file of the role %s in the local list' % role)
    return found


def measured(role):
    """A value measured on the data, by role, in the section "ccl" of the local list; the test skips without it."""
    section = (LIST or {}).get('ccl') or {}
    if role not in section:
        pytest.skip('no value of the role %s in the local list' % role)
    return section[role]


def number(role):
    """The file number of the scan of a role."""
    return fact('roles')[role]


def name(role):
    return fact('pattern') % number(role)


def path(role, folder=None):
    """The read-only copy of the scan of a role; the test skips without it."""
    folder = (MORE if role == 'otherZero' else FOLDER) if folder is None else folder
    where = os.path.join(folder, name(role))
    if not folder or not os.path.exists(where):
        pytest.skip('no read-only copy of the %s scan' % role)
    return where


def test_without_the_local_list_a_real_test_skips_and_with_it_a_role_is_its_file(tmp_path, monkeypatch):
    monkeypatch.setenv('ZEBRA_REAL_LIST', str(tmp_path / 'none.json'))
    monkeypatch.setattr(sys.modules[__name__], 'LIST', read())
    assert LIST is None
    for ask in (lambda: number('level'), lambda: name('level'), lambda: path('level', str(tmp_path)), lambda: fact('cell'),
                lambda: file('magnetic')):
        with pytest.raises(pytest.skip.Exception, match='no local list'):
            ask()
    with pytest.raises(pytest.skip.Exception, match='no value of the role reflections in the local list'):
        measured('reflections')
    made = tmp_path / 'made.json'
    made.write_text(json.dumps({'pattern': 'scan%04d.hdf', 'roles': {'level': 7}, 'files': {'magnetic': 'a.ccl'}}), encoding='utf-8')
    monkeypatch.setenv('ZEBRA_REAL_LIST', str(made))
    monkeypatch.setattr(sys.modules[__name__], 'LIST', read())
    (tmp_path / 'scan0007.hdf').write_bytes(b'')
    assert path('level', str(tmp_path)) == os.path.join(str(tmp_path), 'scan0007.hdf')
    with pytest.raises(pytest.skip.Exception, match='no read-only copy of the level scan'):
        path('level', str(tmp_path / 'elsewhere'))
    with pytest.raises(pytest.skip.Exception, match='no local list'):
        fact('cell')
    assert file('magnetic') == 'a.ccl'
    with pytest.raises(pytest.skip.Exception, match='no file of the role nuclear in the local list'):
        file('nuclear')
    with pytest.raises(pytest.skip.Exception, match='no value of the role reflections in the local list'):
        measured('reflections')                                     # no section "ccl"
    made.write_text(json.dumps({'ccl': {'reflections': 0, 'merged': [1, 2]}}), encoding='utf-8')
    monkeypatch.setattr(sys.modules[__name__], 'LIST', read())
    assert measured('reflections') == 0 and measured('merged') == [1, 2]
    with pytest.raises(pytest.skip.Exception, match='no value of the role compared in the local list'):
        measured('compared')
