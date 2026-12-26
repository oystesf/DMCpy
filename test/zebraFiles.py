# SPDX-License-Identifier: GPL-3.0-or-later
"""The Files tab of the GUI on ZEBRA files: which files are found, what is read from their headers, what is said about the
ones that cannot be read, and loading one. Made-up folders."""
import os
import tempfile
import warnings

import h5py
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA.FileStructure import shallowRead
from DMCpyZEBRA.gui import dmccore
from zebrafile import zebraFile

D = 'entry1__ZEBRA__area_detector2__'


def put(folder, name, **arguments):
    path = os.path.join(str(folder), name)
    with open(path, 'wb') as f:
        f.write(zebraFile(**arguments).getbuffer())
    return path


def one(folder, name='zebra2026n000021.hdf', **arguments):
    """The row of a file with its frames checked, as on loading; head() is the row of its header, as a scan lists it."""
    put(folder, name, **arguments)
    entries = dmccore.scanFolder(str(folder), reuse=False, check=True)
    assert len(entries) == 1
    return entries[0]


def head(folder, name='zebra2026n000021.hdf', **arguments):
    put(folder, name, **arguments)
    entries = dmccore.scanFolder(str(folder), reuse=False)
    assert len(entries) == 1
    return entries[0]


def same(a, b):
    return all(a.get(k) == b.get(k) or (isinstance(a.get(k), float) and isinstance(b.get(k), float) and np.isnan(a[k]) and np.isnan(b[k]))
               for k in set(a) | set(b))


# --- which files

@pytest.mark.parametrize('name, expected', [
    ('zebra2026n000021.hdf', (2026, 21)), ('ZEBRA2025N123456.HDF', (2025, 123456)), ('zebra2026n000021.hdf5', (2026, 21)),
    ('zebra2026n000021.h5', (2026, 21)), ('zebra2026n000021.nxs', (2026, 21)), ('dmc2022n012105.hdf', (2022, 12105)),
    ('zebra2026n000021.ccl', (None, None)), ('zebra2026n000021_copy.hdf', (None, None)), ('merged_file.hdf', (None, None))])
def test_a_number_is_read_from_the_name(name, expected):
    assert dmccore.parseNumor(os.path.join('some', 'folder', name)) == expected


def test_zebra_files_of_a_folder_are_found_in_the_order_of_their_numbers(tmp_path):
    for name in ('a copy.hdf', 'zebra2026n000011.hdf', 'zebra2026n000002.hdf', 'zebra2025n000900.h5', 'zebra2026n000100.nxs'):
        put(tmp_path, name)
    for name in ('notes.txt', 'zebra2026n000003.ccl', 'zebra2026n000004.dat'):
        (tmp_path / name).write_text('no')
    (tmp_path / 'zebra2026n000005.hdf').mkdir()             # a folder with the name of a file
    assert [os.path.basename(p) for p in dmccore.findFiles(str(tmp_path))] == [
        'zebra2026n000002.hdf', 'zebra2026n000011.hdf', 'zebra2026n000100.nxs', 'zebra2025n000900.h5', 'a copy.hdf']
    assert [e['name'] for e in dmccore.scanFolder(str(tmp_path), reuse=False)][-1] == 'a copy.hdf'


def test_a_zebra_file_with_another_name_is_found_by_its_content(tmp_path):
    entry = one(tmp_path, 'my copy of a scan.hdf')
    assert entry['numor'] is None and 'error' not in entry and entry['mode'] == 'nb' and entry['name'] == 'my copy of a scan.hdf'


# --- what is read

def test_the_header_of_a_scan_is_listed(tmp_path):
    entry = one(tmp_path, n=8, omega=10.0 + 0.5 * np.arange(8), **{
        D + 'polar_angle': np.float32([24.5]), D + 'tilt_angle': np.float32([-13.25]), D + 'distance': np.array([561.0]),
        'entry1__sample__temperature': np.array([1.5, np.nan, 1.7, 1.6]), 'entry1__sample__magnetic_field': np.array([2.5])})
    assert 'error' not in entry and entry['remark'] == ''
    assert (entry['numor'], entry['year'], entry['mode'], entry['axis'], entry['frames']) == (21, 2026, 'nb', 'omega', 8)
    assert (entry['title'], entry['sampleName'], entry['startTime']) == ('a title', 'crystal', '2000-01-01 12:00:00')
    for key, value in dict(wavelength=1.178, distance=561.0, twoThetaPosition=24.5, nu=-13.25, temperature=1.6, magneticField=2.5,
                           axisFrom=10.0, axisTo=13.5, axisStep=0.5, a3Step=0.5, monitor=1000.0).items():
        assert abs(entry[key] - value) < 1e-5, key
    # A3 is the package's, minus omega
    assert abs(entry['a3Min'] + 13.5) < 1e-5 and abs(entry['a3Max'] + 10.0) < 1e-5 and entry['nA3'] == 8


def test_a_downward_scan_keeps_its_direction(tmp_path):
    entry = one(tmp_path, n=8, omega=10.0 - 0.5 * np.arange(8))
    assert entry['axisFrom'] == 10.0 and entry['axisTo'] == 6.5
    assert abs(entry['axisStep'] + 0.5) < 1e-5 and abs(entry['a3Step'] - 0.5) < 1e-5


@pytest.mark.parametrize('axis', ['phi', 'chi'])
def test_a_bisecting_scan_lists_the_axis_that_moves(tmp_path, axis):
    entry = one(tmp_path, n=8, mode='bi', **dict({'omega': 12.0, 'phi': 3.0, 'chi': 20.0}, **{axis: 30.0 + 0.25 * np.arange(8)}))
    assert (entry['mode'], entry['axis'], entry['frames'], entry['nA3']) == ('bi', axis, 8, 1)
    assert entry['axisFrom'] == 30.0 and entry['axisTo'] == 31.75 and abs(entry['axisStep'] - 0.25) < 1e-5
    assert abs(entry['a3Min'] + 12.0) < 1e-5 and abs(entry['a3Max'] + 12.0) < 1e-5


def test_the_temperature_leaves_out_the_zeros_written_before_the_scan(tmp_path):
    from DMCpyZEBRA import Integration
    from zebraRefusals import made
    df = made(tmp_path, **{'entry1__sample__temperature': np.array([0.0, 0.0, 0.0, 1.5, 1.7])})
    entry, = dmccore.scanFolder(str(tmp_path), reuse=False)
    assert abs(entry['temperature'] - 1.6) < 1e-9 and abs(Integration.parameterOf(df, 'temperature') - 1.6) < 1e-9


def test_without_a_temperature_or_field_the_row_says_nothing_of_them(tmp_path):
    entry = one(tmp_path, drop=('entry1/sample/temperature',))
    assert np.isnan(entry['temperature']) and np.isnan(entry['magneticField']) and 'error' not in entry


def test_the_counts_are_not_read(tmp_path, monkeypatch):
    # a folder of a beamtime is listed from the headers
    from DMCpyZEBRA import zebraLoader
    monkeypatch.setattr(zebraLoader.ZebraScan, 'counts', lambda *a, **k: pytest.fail('the counts were read'))
    one(tmp_path)


# --- what cannot be read, and what is wrong with what can

def test_what_is_wrong_with_the_frames_is_in_the_remark(tmp_path):
    omega = 10.0 + 0.5 * np.arange(12)
    omega[5] = 10.0
    entry = one(tmp_path, n=12, omega=omega)
    assert 'error' not in entry and 'frame 5' in entry['remark']


def test_a_wrong_frame_at_the_end_is_not_the_end_of_the_scan(tmp_path):
    # the last frame is stored with the angle of the first; 15.0 is the last good one
    omega = 10.0 + 0.5 * np.arange(12)
    omega[11] = 10.0
    entry = one(tmp_path, n=12, omega=omega)
    assert 'frame 11' in entry['remark'] and (entry['axisFrom'], entry['axisTo'], entry['a3Min']) == (10.0, 15.0, -15.0)


def test_a_stopped_scan_is_listed_with_a_remark(tmp_path):
    entry = one(tmp_path, n=9, **{D + 'data': np.zeros((8, 256, 128), np.uint32)})
    assert 'error' not in entry and 'stopped' in entry['remark'] and entry['frames'] == 8


@pytest.mark.parametrize('arguments, reason', [
    ({'drop': ('entry1/sample/UB',)}, 'entry1/sample/UB is not in the file'),
    ({'mode': 'xx'}, "the mode is 'xx'"),
    ({D + 'distance': np.array([-1.0])}, 'must be positive'),
    ({D + 'data': np.zeros((8, 256, 64), np.uint32)}, 'has the shape'),
    ({'units': {'entry1/ZEBRA/area_detector2/distance': 'm'}}, "is in 'm'")])
def test_a_file_that_cannot_be_read_is_listed_with_the_reason_and_what_can_be(tmp_path, arguments, reason):
    entry = one(tmp_path, **arguments)
    assert reason in entry['error'] and reason in entry['remark']
    assert str(tmp_path) not in entry['remark']             # the reason, not the path
    assert entry['numor'] == 21 and entry['title'] == 'a title' and abs(entry['wavelength'] - 1.178) < 1e-5
    assert dmccore.applyFilters([entry], wavelength=(1.0, 2.0), search='title') == [entry]


@pytest.mark.parametrize('content', [b'', b'not an hdf file at all'])
def test_a_file_that_is_no_hdf_is_listed_with_the_reason(tmp_path, content):
    (tmp_path / 'zebra2026n000007.hdf').write_bytes(content)
    put(tmp_path, 'zebra2026n000008.hdf')
    bad, good = dmccore.scanFolder(str(tmp_path), reuse=False)
    assert bad['numor'] == 7 and 'not a readable HDF file' in bad['remark'] and 'error' in bad
    assert good['numor'] == 8 and 'error' not in good


def test_an_hdf_of_something_else_is_listed_as_not_zebra(tmp_path):
    with h5py.File(str(tmp_path / 'other.hdf'), 'w') as f:
        f['entry/DMC/detector/data'] = np.zeros((2, 2))
    entry, = dmccore.scanFolder(str(tmp_path), reuse=False)
    assert 'not a ZEBRA file' in entry['remark'] and 'error' in entry


def test_reading_a_header_warns_of_nothing(tmp_path):
    # what is wrong is in the row; a folder must not fill the console
    omega = 10.0 + 0.5 * np.arange(12)
    omega[5] = 10.0
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        entry = one(tmp_path, n=12, omega=omega)
    assert 'error' not in entry and 'frame 5' in entry['remark']


# --- a scan reads the headers only; the frames are checked on loading

GOOD_CASES = [dict(n=8), dict(n=8, omega=10.0 - 0.5 * np.arange(8)), dict(n=1, omega=12.0),
              dict(n=8, mode='bi', omega=12.0, phi=30.0 + 0.25 * np.arange(8)),
              dict(n=8, mode='bi', omega=12.0, chi=20.0 + 0.25 * np.arange(8)),
              dict(n=9, **{D + 'data': np.zeros((8, 256, 128), np.uint32)})]


@pytest.mark.parametrize('arguments', GOOD_CASES)
def test_the_row_of_the_header_is_the_checked_row_but_for_the_remark(tmp_path, arguments):
    listed = head(tmp_path, **arguments)
    checked = dmccore.checkEntry(listed)
    assert listed['remark'] == dmccore.NOT_CHECKED and listed['checked'] is False and checked['checked'] is True
    assert same(dict(listed, remark='', checked=True), dict(checked, remark=''))
    assert same(checked, dmccore.zebraEntry(listed['path']))


@pytest.mark.parametrize('arguments, reason', [
    ({'drop': ('entry1/sample/UB',)}, 'entry1/sample/UB is not in the file'),
    ({'mode': 'xx'}, "the mode is 'xx'"),
    ({D + 'distance': np.array([-1.0])}, 'must be positive'),
    ({D + 'data': np.zeros((8, 256, 64), np.uint32)}, 'has the shape'),
    ({'units': {'entry1/ZEBRA/area_detector2/distance': 'm'}}, "is in 'm'"),
    ({'n': 12, 'omega': np.where(np.arange(12) == 5, 10.0, 10.0 + 0.5 * np.arange(12))}, 'frame 5'),
    ({'phi': 3.0}, 'normal-beam scan with phi at 3.000')])
def test_what_the_check_finds_comes_with_the_check_and_is_what_it_was(tmp_path, arguments, reason):
    listed = head(tmp_path, **arguments)
    assert 'error' not in listed and listed['remark'] == dmccore.NOT_CHECKED
    checked = dmccore.checkEntry(listed)
    assert reason in checked['remark'] and same(checked, dmccore.zebraEntry(listed['path']))


def test_a_scan_opens_each_file_once(tmp_path, monkeypatch):
    for k in range(5):
        put(tmp_path, 'zebra2026n%06d.hdf' % (k + 1), n=8)
    (tmp_path / 'zebra2026n000009.hdf').write_bytes(b'not an hdf file')
    opened = []
    real = h5py.File

    class Counting(real):
        def __init__(self, name, *args, **kwargs):
            opened.append(os.path.basename(str(name)))
            super(Counting, self).__init__(name, *args, **kwargs)
    monkeypatch.setattr(h5py, 'File', Counting)
    entries = dmccore.scanFolder(str(tmp_path), reuse=False)
    assert len(entries) == 6 and sorted(opened) == sorted(e['name'] for e in entries)


def test_the_rows_are_handed_on_in_blocks_as_they_are_read(tmp_path, monkeypatch):
    for k in range(7):
        put(tmp_path, 'zebra2026n%06d.hdf' % (k + 1))
    monkeypatch.setattr(dmccore, 'BLOCK', 3)
    monkeypatch.setattr(dmccore, 'BLOCK_SECONDS', 1e9)
    blocks = []
    entries = dmccore.scanFolder(str(tmp_path), reuse=True, found=lambda rows: blocks.append([e['numor'] for e in rows]))
    assert blocks == [[1, 2, 3], [4, 5, 6], [7]] and [e['numor'] for e in entries] == list(range(1, 8))
    put(tmp_path, 'zebra2026n000008.hdf')
    blocks.clear()
    dmccore.scanFolder(str(tmp_path), reuse=True, found=lambda rows: blocks.append([e['numor'] for e in rows]))
    assert blocks == [list(range(1, 8)), [8]]               # those kept first, at once


# --- the catalogue that is kept

def test_a_checked_row_is_kept_and_comes_back_with_the_next_scan(tmp_path):
    put(tmp_path, 'zebra2026n000001.hdf')
    put(tmp_path, 'zebra2026n000002.hdf', drop=('entry1/sample/UB',))
    first = dmccore.scanFolder(str(tmp_path), reuse=True)
    dmccore.rememberChecked([dmccore.checkEntry(e) for e in first])
    read = []
    again = dmccore.scanFolder(str(tmp_path), reuse=True, progress=lambda done, total, name: read.append(name))
    assert read == [] and [e['checked'] for e in again] == [True, True]
    assert again[0]['remark'] == '' and 'entry1/sample/UB is not in the file' in again[1]['error']
    # a check that is asked for is done for the rows that were only listed
    put(tmp_path, 'zebra2026n000003.hdf')
    dmccore.scanFolder(str(tmp_path), reuse=True)
    read.clear()
    dmccore.scanFolder(str(tmp_path), reuse=True, check=True, progress=lambda done, total, name: read.append(name))
    assert read == ['zebra2026n000003.hdf']


def test_a_catalogue_of_version_2_is_taken_as_checked(tmp_path):
    import json
    path = put(tmp_path, 'zebra2026n000001.hdf')
    other = put(tmp_path, 'zebra2026n000002.hdf')
    rows = {path: dict(dmccore.zebraEntry(path)), other: dict(dmccore.zebraEntry(other), error='in use', remark='in use')}
    for row in rows.values():
        row.pop('checked')
    with open(dmccore.cachePath(str(tmp_path)), 'w') as fh:
        json.dump({'version': 2, 'entries': {p: {'key': dmccore._cacheKey(p), 'entry': row} for p, row in rows.items()}}, fh)
    read = []
    entry, again = dmccore.scanFolder(str(tmp_path), reuse=True, progress=lambda done, total, name: read.append(name))
    assert read == ['zebra2026n000002.hdf'] and entry['checked'] is True and entry['remark'] == ''
    assert 'error' not in again and again['remark'] == dmccore.NOT_CHECKED


def test_the_catalogue_is_reused_for_files_that_have_not_changed(tmp_path):
    put(tmp_path, 'zebra2026n000001.hdf')
    put(tmp_path, 'zebra2026n000002.hdf')
    first = dmccore.scanFolder(str(tmp_path), reuse=True)
    read = []
    second = dmccore.scanFolder(str(tmp_path), reuse=True, progress=lambda done, total, name: read.append(name))
    assert read == [] and [e['frames'] for e in second] == [e['frames'] for e in first] == [8, 8]


def test_a_file_that_could_not_be_read_is_tried_again(tmp_path):
    # it may have been written while the folder was listed, or locked
    (tmp_path / 'zebra2026n000007.hdf').write_bytes(b'x')
    dmccore.scanFolder(str(tmp_path), reuse=True)
    read = []
    dmccore.scanFolder(str(tmp_path), reuse=True, progress=lambda done, total, name: read.append(name))
    assert read == ['zebra2026n000007.hdf']


def test_nothing_is_written_in_the_folder(tmp_path):
    put(tmp_path, 'zebra2026n000001.hdf')
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert len(dmccore.scanFolder(str(tmp_path), reuse=False)) == 1
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


# --- the header reader of the package

def test_shallowRead_knows_every_parameter_the_catalogue_asks_for(tmp_path):
    path = put(tmp_path, 'zebra2026n000001.hdf')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        values = shallowRead([path], dmccore.SCAN_PARAMETERS)[0]
    assert set(dmccore.SCAN_PARAMETERS) <= set(values)


# --- the window

@pytest.fixture
def window(monkeypatch):
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    complaints = []
    monkeypatch.setattr(dmc_gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(dmc_gui, 'noteBox', lambda parent, title, text: None)
    monkeypatch.setattr(dmc_gui, 'reportException', lambda parent, what: complaints.append(what))
    win = dmc_gui.MainWindow('')
    win.complaints = complaints

    def wait(done, seconds=60):
        timer = dmc_gui.QtCore.QElapsedTimer()
        timer.start()
        while not done():
            app.processEvents()
            assert timer.elapsed() < 1000 * seconds, 'nothing happened in time'
        app.processEvents()
    win.wait = wait
    win.role = dmc_gui.PATH_ROLE
    yield win
    win.filesTab.shutdown()
    win.close()


def scan(win, folder):
    win.filesTab.folderEdit.setText(str(folder))
    win.filesTab.scan()
    win.wait(lambda: win.filesTab.thread is None)


def cell(win, row, header):
    table = win.filesTab.table
    headers = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())]
    return table.item(row, headers.index(header)).text()


def rowOf(win, name):
    table = win.filesTab.table
    rows = [i for i in range(table.rowCount()) if os.path.basename(table.item(i, 0).data(win.role)) == name]
    assert len(rows) == 1, name
    return rows[0]


def test_the_tab_shows_the_files_and_the_reasons(window, tmp_path):
    put(tmp_path, 'zebra2026n000021.hdf', n=8)
    put(tmp_path, 'zebra2026n000022.hdf', drop=('entry1/sample/UB',))
    scan(window, tmp_path)
    assert window.filesTab.table.rowCount() == 2 and window.complaints == []
    good, bad = rowOf(window, 'zebra2026n000021.hdf'), rowOf(window, 'zebra2026n000022.hdf')
    assert [cell(window, good, h) for h in ('numor', 'mode', 'axis', 'frames')] == ['21', 'nb', 'omega', '8']
    assert cell(window, good, 'remark') == cell(window, bad, 'remark') == 'not checked yet'
    assert [float(cell(window, good, h)) for h in ('gamma', 'nu', 'distance')] == [24.0, 13.0, 538.0]
    # loading checks the frames: the reason of the one that is refused is in its row, and kept for the next scan
    window.filesTab.table.selectAll()
    window.filesTab.loadSelected()
    window.wait(lambda: window.filesTab.loadThread is None)
    good, bad = rowOf(window, 'zebra2026n000021.hdf'), rowOf(window, 'zebra2026n000022.hdf')
    assert cell(window, good, 'remark') == '' and 'entry1/sample/UB is not in the file' in cell(window, bad, 'remark')
    assert window.filesTab.table.item(bad, 0).foreground().color().name() == '#c62828'
    scan(window, tmp_path)
    assert 'entry1/sample/UB is not in the file' in cell(window, rowOf(window, 'zebra2026n000022.hdf'), 'remark')


def fakeFolder(monkeypatch, folders, gate=None, at=None, read=None):
    """Folders of made-up files, {folder: number of files}; reading the file number `at` of a folder waits for `gate`."""
    calls = read if read is not None else []
    monkeypatch.setattr(dmccore, 'findFiles', lambda folder: [os.path.join(folder, 'zebra2026n%06d.hdf' % (k + 1))
                                                              for k in range(folders[folder])])

    def entry(path):
        calls.append(path)
        year, number = dmccore.parseNumor(path)
        if gate is not None and number == at:
            assert gate.wait(30)
        return dict(dmccore._UNKNOWN, path=path, name=os.path.basename(path), year=year, numor=number, checked=False,
                    remark=dmccore.NOT_CHECKED, mode='nb', frames=8, wavelength=1.178)
    monkeypatch.setattr(dmccore, 'headerEntry', entry)
    monkeypatch.setattr(dmccore, 'BLOCK', 50)
    monkeypatch.setattr(dmccore, 'BLOCK_SECONDS', 1e9)
    return calls


def test_the_table_fills_while_the_files_are_read(window, tmp_path, monkeypatch):
    import threading
    gate = threading.Event()
    fakeFolder(monkeypatch, {str(tmp_path): 200}, gate, at=101)
    window.filesTab.folderEdit.setText(str(tmp_path))
    window.filesTab.scan()
    try:
        window.wait(lambda: window.filesTab.table.rowCount() == 100, 30)
        tab = window.filesTab
        assert tab.thread is not None and tab.thread.isRunning() and '(101/200)' in tab.progress.format()
        assert '100 of 100 shown' in tab.summary.text()
        tab.table.selectRow(rowOf(window, 'zebra2026n000042.hdf'))      # the window can be used meanwhile
        assert [e['numor'] for e in tab.selectedEntries()] == [42]
    finally:
        gate.set()
    window.wait(lambda: window.filesTab.thread is None)
    assert window.filesTab.table.rowCount() == 200 and len(window.filesTab.entries) == 200
    assert [int(cell(window, i, 'numor')) for i in range(200)] == list(range(1, 201))
    assert [e['numor'] for e in window.filesTab.selectedEntries()] == [42]       # what was picked stays picked


def test_a_second_scan_stops_the_first(window, tmp_path, monkeypatch):
    import threading
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    gate = threading.Event()
    read = fakeFolder(monkeypatch, {str(a): 500, str(b): 3}, gate, at=60)
    window.filesTab.folderEdit.setText(str(a))
    window.filesTab.scan()
    window.wait(lambda: window.filesTab.table.rowCount() == 50, 30)
    threading.Timer(0.5, gate.set).start()          # the first stops after the file it reads
    window.filesTab.folderEdit.setText(str(b))
    window.filesTab.scan()
    window.wait(lambda: window.filesTab.thread is None)
    for _ in range(20):
        window.wait(lambda: True)
    tab = window.filesTab
    assert [e['path'] for e in tab.entries] == [str(b / ('zebra2026n%06d.hdf' % k)) for k in (1, 2, 3)]
    assert tab.table.rowCount() == 3 and window.complaints == []
    assert len([p for p in read if p.startswith(str(a))]) <= 62


def test_a_blank_temperature_or_field_says_that_the_file_has_none(window, tmp_path):
    put(tmp_path, 'zebra2026n000021.hdf', **{'entry1__sample__temperature': np.zeros(19)})
    put(tmp_path, 'zebra2026n000022.hdf', drop=('entry1/sample/temperature',))
    scan(window, tmp_path)
    table, headers = window.filesTab.table, [window.filesTab.table.horizontalHeaderItem(j).text() for j in range(window.filesTab.table.columnCount())]
    for name in ('zebra2026n000021.hdf', 'zebra2026n000022.hdf'):
        row = rowOf(window, name)
        assert [cell(window, row, h) for h in ('T (K)', 'B (T)')] == ['', '']
        assert table.item(row, headers.index('T (K)')).toolTip().startswith('No temperature in the file')
        assert table.item(row, headers.index('B (T)')).toolTip().startswith('No field in the file')


def test_a_folder_without_any_hdf_file_says_so_and_where_there_are_some(window, tmp_path):
    (tmp_path / 'sub').mkdir()
    put(tmp_path / 'sub', 'zebra2026n000021.hdf')
    (tmp_path / 'scan.ccl').write_text('x')
    scan(window, tmp_path)
    text = window.filesTab.summary.text()
    assert window.filesTab.table.rowCount() == 0 and 'no .hdf' in text and '1 in the folder sub' in text


def test_the_row_that_is_picked_is_the_one_whose_file_is_taken(window, tmp_path):
    # the same number in two years, and files without a number
    names = ('zebra2025n000021.hdf', 'zebra2026n000021.hdf', 'a copy.hdf', 'b copy.hdf')
    for name in names:
        put(tmp_path, name)
    scan(window, tmp_path)
    for name in names:
        window.filesTab.table.clearSelection()
        window.filesTab.table.selectRow(rowOf(window, name))
        assert [e['name'] for e in window.filesTab.selectedEntries()] == [name]
        assert cell(window, rowOf(window, name), 'numor') == ('21' if name.startswith('zebra') else '')


def test_a_file_that_cannot_be_loaded_is_named(window, tmp_path):
    name = 'zebra2026n000022.hdf'
    put(tmp_path, name, drop=('entry1/sample/UB',))
    scan(window, tmp_path)
    window.filesTab.table.selectRow(rowOf(window, name))
    window.filesTab.loadSelected()
    window.wait(lambda: window.filesTab.loadThread is None)
    assert window.ds is None and len(window.complaints) == 1 and name in window.complaints[0]
