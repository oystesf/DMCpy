# SPDX-License-Identifier: GPL-3.0-or-later
"""The workers of the Files tab (Scan, Load): each signal reaches its slot with the worker that sent it, never through
sender() (a worker may be gone when what it sent arrives, and sender() then points at freed memory: a crash seen once in
the tests), and Qt deletes a worker only when its thread has finished, never Python inside one of the worker's own slots.
Made-up files only. Needs PyQt5 (sip tells whether a Qt object is deleted)."""
import pytest

from zebraRefusals import GOOD, path, scanAndLoad, window  # noqa: F401  (window is a fixture)

sip = pytest.importorskip('PyQt5.sip')


def folderOf(tmp_path):
    path(tmp_path, 'zebra2026n000001.hdf', **GOOD)
    path(tmp_path, 'zebra2026n000002.hdf', **dict(GOOD, n=3))           # cannot be judged: asked, loaded anyway
    path(tmp_path, 'zebra2026n000003.hdf', **GOOD)
    return tmp_path


def watch(win):
    """The workers as they start, and whether each was still there when its last slot ran."""
    tab = win.filesTab
    seen = {'scan': [], 'load': [], 'alive in its slot': []}

    def remember(name, method):
        def wrapped(*args, **kwargs):
            worker = tab.worker if name == 'scan' else tab.loadWorker
            if worker is not None:
                seen['alive in its slot'].append(not sip.isdeleted(worker))
            return method(*args, **kwargs)
        return wrapped
    scan, load = tab.scan, tab._startLoading

    def scanning(*args, **kwargs):
        out = scan(*args, **kwargs)
        seen['scan'].append(tab.worker)
        return out

    def loading(*args, **kwargs):
        out = load(*args, **kwargs)
        seen['load'].append(tab.loadWorker)
        return out
    tab.scan, tab._startLoading = scanning, loading
    tab._finishThread = remember('scan', tab._finishThread)
    tab._finishLoadThread = remember('load', tab._finishLoadThread)
    return seen


def test_no_slot_of_the_files_tab_asks_for_the_sender(window, tmp_path):
    tab = window.filesTab
    asked = []
    tab.sender = lambda: asked.append(1)
    window.answer = True
    scanAndLoad(window, folderOf(tmp_path))
    assert [d.fileName for d in window.ds] == ['zebra2026n000001.hdf', 'zebra2026n000002.hdf', 'zebra2026n000003.hdf']
    assert asked == [] and window.complaints == []


def test_qt_deletes_each_worker_when_its_thread_has_finished_not_python_in_its_own_slot(window, tmp_path):
    seen = watch(window)
    window.answer = True                                    # a second loader is started from the slot of the first
    scanAndLoad(window, folderOf(tmp_path))
    assert len(seen['scan']) == 1 and len(seen['load']) == 2 and window.complaints == []
    assert seen['alive in its slot'] and all(seen['alive in its slot'])
    workers = seen['scan'] + seen['load']
    window.wait(lambda: all(sip.isdeleted(w) for w in workers), 10)     # held here, deleted all the same: by Qt


def test_what_a_stopped_scan_still_sends_is_ignored(window, tmp_path):
    tab = window.filesTab
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    folderOf(a)
    path(b, 'zebra2026n000009.hdf', **GOOD)
    tab.folderEdit.setText(str(a))
    tab.scan()
    old = tab.worker
    tab.folderEdit.setText(str(b))
    tab.scan()                                              # stops the first
    window.wait(lambda: tab.thread is None)
    tab._found([{'path': 'late', 'numor': 99}], worker=old)
    tab._scanFailed('Traceback: late', worker=old)
    tab._scanDone([], worker=old)
    assert sorted(e['numor'] for e in tab.entries) == [9] and window.complaints == []


def test_a_window_closed_after_scan_and_load_is_not_held_by_its_workers(tmp_path, monkeypatch):
    """The connections hold the worker, not the tab: a window closed and let go is freed by one collection, before Qt
    has deleted what its workers left (held there, windows and their data piled up until a full collection)."""
    import gc
    import weakref
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    for name in ('errorBox', 'noteBox', 'reportException'):
        monkeypatch.setattr(dmc_gui, name, lambda *args: None)
    monkeypatch.setattr(dmc_gui, 'confirmBox', lambda *args: True)
    win = dmc_gui.MainWindow('')
    tab = win.filesTab
    tab.folderEdit.setText(str(folderOf(tmp_path)))
    tab.scan()
    while tab.thread is not None:
        app.processEvents()
    tab.table.selectAll()
    tab.loadSelected()
    while tab.loadThread is not None:
        app.processEvents()
    assert win.ds is not None
    tab.shutdown()
    win.close()
    gone = weakref.ref(win)
    del win, tab
    gc.collect()
    assert gone() is None
