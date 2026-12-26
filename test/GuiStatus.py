# SPDX-License-Identifier: GPL-3.0-or-later
"""The status bar of the window: a long message and the fixed line of what the numbers of the panel are not (UNVERIFIED
geometry ...) never share space; each is cut with '...' to the room it has, and says all of itself in its tooltip. Nothing
is read from data. Needs PyQt5 or PySide2."""
import os
import tempfile

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

LONG = ('UB found without a seed: 20 of 40 peaks, 98 % of the intensity of the 22 not flagged (edge, ring), within 0.05 1/AA '
        'or 0.03 of |Q| of a reflection; scattering plane (0 0 1), (1 1 0)')


@pytest.fixture(scope='module')
def window():
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    app = dmc_gui.QtWidgets.QApplication.instance() or dmc_gui.QtWidgets.QApplication([])
    win = dmc_gui.MainWindow()
    win.autosave = False
    win.show()
    win.app = app
    yield win
    win.close()


def settle(win, width):
    """The window at `width`, or at the narrowest it allows (without fonts the offscreen platform makes text wide)."""
    width = max(width, win.minimumSizeHint().width())
    win.resize(width, 900)
    for _ in range(30):
        win.app.processEvents()
    return width


def shown(label):
    """The text the label draws."""
    return type(label).__mro__[1].text(label) if hasattr(label, 'fullText') else label.text()


def apart(win):
    message, fixed = win.status.messageLabel, win.statusLabel
    return message.geometry().right() < fixed.geometry().left()


@pytest.mark.parametrize('width', [1450, 'narrowest'])
def test_a_long_message_and_the_fixed_line_never_share_space(window, width):
    window._status(LONG)
    if width == 'narrowest':                # what the tabs allow (the UB tab); the status bar asks for little
        assert window.status.minimumSizeHint().width() < 400
        width = window.minimumSizeHint().width()
    width = settle(window, width)
    assert window.width() == width, 'the window could not be made %d px wide: %d' % (width, window.width())
    message, fixed = window.status.messageLabel, window.statusLabel
    assert message.isVisible() and fixed.isVisible() and apart(window), (message.geometry(), fixed.geometry())
    assert message.geometry().right() < window.status.width() and fixed.geometry().right() <= window.status.width()
    for label, full in ((message, LONG), (fixed, fixed.text())):
        drawn = shown(label)
        assert label.toolTip() == full and label.text() == full
        assert label.fontMetrics().boundingRect(drawn).width() <= label.width() + 1, (drawn, label.width())
        assert drawn == full or (drawn.endswith('…') and full.startswith(drawn[:-1])), drawn
    if message.fontMetrics().boundingRect(LONG).width() > message.width():
        assert shown(message).endswith('…')                 # too long for the room it has: cut, not drawn over
    assert window.statusBar().currentMessage() == LONG and window.status.currentMessage() == LONG


def test_the_fixed_line_keeps_its_room_first(window):
    window._status(LONG)
    settle(window, 1450)
    fixed = window.statusLabel
    assert shown(fixed) == fixed.text() and fixed.text().startswith('UNVERIFIED geometry')


def test_a_short_message_is_shown_whole_and_goes_after_its_time(window):
    settle(window, 1450)
    window.status.showMessage('loaded', 50)
    window.app.processEvents()
    assert shown(window.status.messageLabel) == 'loaded' and window.status.currentMessage() == 'loaded'
    import time
    end = time.time() + 5
    while window.status.currentMessage() and time.time() < end:
        window.app.processEvents()
    assert window.status.currentMessage() == '' and shown(window.status.messageLabel) == ''
    window.status.showMessage('stays')
    window.status.clearMessage()
    assert window.status.currentMessage() == '' and shown(window.status.messageLabel) == ''


def test_a_new_fixed_line_is_cut_and_said_whole_in_its_tooltip(window):
    saved = window.statusLabel.text()
    try:
        longer = saved + '; distance = file - 20 mm (provisional): 518 mm from 538 mm; gamma zero +0.25 deg' * 2
        window.statusLabel.setText(longer)
        settle(window, 1100)
        fixed = window.statusLabel
        assert fixed.text() == longer and fixed.toolTip() == longer and apart(window)
        if fixed.fontMetrics().boundingRect(longer).width() > fixed.width():
            assert shown(fixed).endswith('…')
    finally:
        window.statusLabel.setText(saved)


@pytest.mark.parametrize('width', [700, 400])
def test_a_narrow_status_bar_cuts_both_and_keeps_them_apart(window, width):
    dmc_gui = pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')
    bar = dmc_gui.StatusBar()
    fixed = dmc_gui.ElidedLabel(dmc_gui.flatPanel.STATUS)
    bar.addPermanentWidget(fixed)
    bar.resize(width, 30)
    bar.show()
    try:
        bar.showMessage(LONG)
        for _ in range(30):
            window.app.processEvents()
        message = bar.messageLabel
        assert message.isVisible() and fixed.isVisible()
        assert message.geometry().right() < fixed.geometry().left() and fixed.geometry().right() <= width
        assert message.width() >= 40 and fixed.width() >= 100, (message.width(), fixed.width())
        for label, full in ((message, LONG), (fixed, dmc_gui.flatPanel.STATUS)):
            assert shown(label).endswith('…') and full.startswith(shown(label)[:-1]) and label.toolTip() == full
    finally:
        bar.close()
