# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two files of one reflection list: the difference export and the Compare page of the Point detector tab,
on made-up scans."""
import os
import tempfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['DMCGUI_CONFIG'] = os.path.join(HERE, 'no_such_dmc_gui_config.json')
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

from DMCpyZEBRA import cclExport, cclRead  # noqa: E402

from cclRead import HEADER, SCANS_NB, write  # noqa: E402

WARM = SCANS_NB.replace('   0.750 ', '   5.750 ').replace('   0.120 ', '   5.120 ')


def test_the_difference_has_the_columns_of_the_scan_subtracted_from():
    folder = tempfile.mkdtemp()
    first = cclRead.readCcl(write(folder, HEADER.format(mode='nb') + SCANS_NB, 'zebra2026n000001.ccl')).scans
    second = cclRead.readCcl(write(folder, HEADER.format(mode='nb') + WARM, 'zebra2026n000002.ccl')).scans
    assert cclExport.difference((10.0, 3.0), (4.0, 4.0)) == (6.0, 5.0)
    texts = cclExport.compareContents([(first[0], (10.0, 3.0), (4.0, 4.0))], 'Jana')
    assert texts == {'.col': '     1  -1   0   0      6.00      5.00    8.25   -61.4   -0.45     512    0.75  100000\n'}
    texts = cclExport.compareContents([(second[0], (4.0, 4.0), (10.0, 3.0))], 'Jana')
    assert texts['.col'].split()[4:6] == ['-6.00', '5.00'] and texts['.col'].split()[10] == '5.75'


# --- the Compare page

def dmc_gui():
    return pytest.importorskip('DMCpyZEBRA.gui.dmc_gui')


@pytest.fixture
def window(monkeypatch):
    gui = dmc_gui()
    app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
    complaints = []
    monkeypatch.setattr(gui, 'errorBox', lambda parent, title, text: complaints.append(text))
    monkeypatch.setattr(gui, 'noteBox', lambda parent, title, text: None)
    win = gui.MainWindow('')
    win.complaints = complaints
    yield win
    win.close()


PEAKS = HEADER.format(mode='nb') + """   0  -1.000   0.000   0.000   30.00  -10.00   10.00       0    0.00
 21  0.1000      1000   {T}     0.000000 2001-02-03 04:05:06 om  0.1000
{counts}
   1   {h}   1.000   0.000   20.00   10.00    0.00       0    0.00
 21  0.1000      1000   {T}     0.000000 2001-02-03 04:08:06 om  0.1000
{counts}
"""


def countLines(area):
    x = 0.1 * (np.arange(21) - 10)
    counts = 12.0 + area / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2)
    return '\n'.join(''.join('%12.5f' % c for c in counts[i:i + 10]) for i in range(0, 21, 10))


def peaks(folder, name, area, T='1.500', h='0.000'):
    return write(folder, PEAKS.format(counts=countLines(area), T=T, h=h), name)


def test_the_compare_page_pairs_fits_and_exports_the_difference(window, tmp_path):
    gui = dmc_gui()
    page = window.pointTab.comparePage
    assert window.pointTab.pages.tabText(1) == 'Compare' and page.findChildren(gui.QtWidgets.QComboBox) == []
    peaks(tmp_path, 'zebra2026n000001.ccl', 30.0, T='1.500')
    peaks(tmp_path, 'zebra2026n000002.ccl', 20.0, T='10.000', h='0.500')        # the second scan: another hkl
    window.filesTab.folderEdit.setText(str(tmp_path))
    window.pointTab.listFolder()
    assert [page.fileList.item(i).text() for i in range(page.fileList.count())] == ['zebra2026n000001.ccl',
                                                                                  'zebra2026n000002.ccl']
    page.openFile(str(tmp_path / 'zebra2026n000001.ccl'), 0)
    page.openFile(str(tmp_path / 'zebra2026n000002.ccl'), 1)
    assert page.table.rowCount() == 1 and page.table.item(0, 4).text() == 'hkl and mode'
    assert page.infoLabel.text() == ('1 pair by hkl and mode; 1 scan of the first file without a partner; 1 scan of the '
                                     'second file without a partner (listed under "without partner")')
    window.pointTab.setOptions(lorentz=False)
    page.functionRadio.setChecked(True)
    page.fitTicked()
    assert abs(float(page.table.item(0, 9).text()) - 1000.0) < 0.1          # (30 - 20) x 100 per monitor 100 000
    assert page.exported() == [0], 'the pair of other hkl is not exported'
    page.janaRadio.setChecked(True)
    line = page.previewText.toPlainText().splitlines()[1].split()
    assert line[1:4] == ['-1', '0', '0'] and abs(float(line[4]) - 1000.0) < 0.1 and line[10] == '1.5'
    page.secondMinusRadio.setChecked(True)
    line = page.previewText.toPlainText().splitlines()[1].split()
    assert abs(float(line[4]) + 1000.0) < 0.1 and line[10] == '10.0'
    paths = page.exportTo(str(tmp_path / 'difference'))
    assert [os.path.basename(p) for p in paths] == ['difference.col', 'difference_export.txt']
    note = open(paths[1]).read()
    assert 'difference: zebra2026n000002.ccl - zebra2026n000001.ccl' in note and 'Function' in note


def test_ticks_merge_and_restore_act_on_both_files(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    page = window.pointTab.comparePage
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    page.openFile(peaks(tmp_path, 'zebra2026n000002.ccl', 20.0), 1)
    page.untickAll()
    assert page.ticked() == [] and not any(s.export for s in page.first.scans + page.second.scans)
    page.tickAll()
    assert page.ticked() == [0, 1]
    page.table.selectAll()
    page.mergeSelected()
    assert page.table.item(0, 2).text() == '0 (+1)' and page.table.item(0, 3).text() == '0 (+1)'
    assert page.table.item(1, 0).checkState() == Qt.Unchecked
    page.table.selectRow(0)
    page.restoreSelected()
    assert page.table.item(0, 2).text() == '0' and page.ticked() == [0, 1]


def test_a_pair_with_a_failed_fit_is_unticked_and_says_why(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    page = window.pointTab.comparePage
    window.pointTab.setOptions(lorentz=False)
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    path = peaks(tmp_path, 'zebra2026n000002.ccl', 20.0, T='10.000')
    text = open(path).read()
    head, tail = text.rsplit(' 21  0.1000', 1)
    tail = ' 3  0.1000' + tail.split('\n', 1)[0] + '\n' + '    20.00000    30.00000    20.00000\n'
    with open(path, 'w') as fh:
        fh.write(head + tail)
    page.openFile(path, 1)
    assert page.table.rowCount() == 2 and page.ticked() == [0, 1]
    page.fitTicked()
    assert page.table.item(1, 0).checkState() == Qt.Unchecked and page.exported() == [0]
    assert page.table.item(1, 9).text() == '' and page.table.item(1, 9).toolTip().startswith(
        'A fit failed, so the pair was unticked') and 'second: 3 points in the fit range' in page.table.item(1, 9).toolTip()


def test_a_merged_pair_restored_is_taken_out_of_the_pair_it_was_in(window, tmp_path):
    Qt = dmc_gui().QtCore.Qt
    page = window.pointTab.comparePage
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    page.openFile(peaks(tmp_path, 'zebra2026n000002.ccl', 20.0), 1)
    page.table.selectAll()
    page.mergeSelected()
    page.table.item(1, 0).setCheckState(Qt.Checked)           # merged into row 1: not ticked on its own
    assert page.table.item(1, 0).checkState() == Qt.Unchecked and page.ticked() == [0]
    page.table.selectRow(1)
    page.restoreSelected()
    assert page.first.scans[0].merged == [] and page.second.scans[0].merged == []
    assert page.table.item(0, 2).text() == '0' and page.ticked() == [0, 1]


def test_a_pair_of_normal_beam_and_bisecting_is_not_written(window, tmp_path):
    page = window.pointTab.comparePage
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    text = open(peaks(tmp_path, 'zebra2026n000002.ccl', 20.0)).read().replace('zebramode              = nb',
                                                                              'zebramode              = bi')
    text = text.replace('   30.00  -10.00   10.00       0    0.00', '   30.00  -10.00  170.00   10.00       0    0.00')
    text = text.replace('   20.00   10.00    0.00       0    0.00', '   20.00   10.00  170.00    0.00       0    0.00')
    page.openFile(write(tmp_path, text, 'zebra2026n000003.ccl'), 1)
    page.fitTicked()
    assert page.table.rowCount() == 0 and page.exported() == []
    assert page.infoLabel.text().startswith('0 pairs by hkl and mode; 2 scans of the first file without a partner')
    unpaired = page.unpairedText.toPlainText()
    assert unpaired.count('the other file has this hkl in mode bi') == 2
    assert unpaired.count('the other file has this hkl in mode nb') == 2


def test_each_file_is_named_with_the_temperature_and_field_of_its_scans(window, tmp_path):
    import types
    from DMCpyZEBRA.gui import pointCompare
    page = window.pointTab.comparePage
    assert page.filesLabel.text() == 'first: -\nsecond: -'
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0, T='1.500'), 0)
    assert page.filesLabel.text() == 'first: zebra2026n000001.ccl (1.178 AA, T 1.5 K, field 0 T)\nsecond: -'
    text = open(peaks(tmp_path, 'zebra2026n000002.ccl', 20.0, T='10.000')).read()
    text = text.replace('   10.000     0.000000 2001-02-03 04:08:06', '   12.000     2.500000 2001-02-03 04:08:06')
    page.openFile(write(tmp_path, text, 'zebra2026n000002.ccl'), 1)
    assert page.filesLabel.text() == ('first: zebra2026n000001.ccl (1.178 AA, T 1.5 K, field 0 T)\n'
                                      'second: zebra2026n000002.ccl (1.178 AA, T 10 to 12 K, field 0 to 2.5 T)')
    unknown = types.SimpleNamespace(scans=[types.SimpleNamespace(temperature=np.nan, field=None)])
    assert pointCompare.conditions(unknown) == 'T not in file, field not in file'


def test_scans_are_paired_by_hkl_and_mode_whatever_their_order():
    """Shuffled, with extra scans, a mode that differs, an hkl measured twice, and one 0.02 off: each scan of the first
    file takes the first scan of the second of the same mode and hkl (to 0.01) that is not taken yet."""
    import types
    from DMCpyZEBRA.gui import pointCompare
    scan = lambda h, k, l, mode='nb': types.SimpleNamespace(hkl=np.array([h, k, l], dtype=float), mode=mode)
    first = [scan(1, 0, 0), scan(0, 1, 0), scan(0, 0, 1), scan(1, 0, 0), scan(2, 0, 0, 'bi')]
    second = [scan(0, 0, 1.004), scan(9, 9, 9), scan(1, 0, 0), scan(0, 1, 0), scan(2, 0, 0), scan(1, 0, 0),
              scan(1, 0, 0), scan(0, 1, 0.02)]
    assert pointCompare.pairScans(first, second) == ([(0, 2), (1, 3), (2, 0), (3, 5)], [4], [1, 4, 6, 7])
    nan = scan(np.nan, np.nan, np.nan)
    assert pointCompare.pairScans([nan, nan], [nan, nan, nan]) == ([(0, 0), (1, 1)], [], [2]), 'no hkl: in order'


SHUFFLED = HEADER.format(mode='nb') + """   7   0.000   1.000   0.000   20.00   10.00    0.00       0    0.00
 21  0.1000      1000   10.000     0.000000 2001-02-03 04:05:06 om  0.1000
{counts}
   8  -1.000   0.000   0.000   30.00  -10.00   10.00       0    0.00
 21  0.1000      1000   10.000     0.000000 2001-02-03 04:08:06 om  0.1000
{counts}
   9  -1.000   0.000   0.000   30.00  -10.00   10.00       0    0.00
 21  0.1000      1000   10.000     0.000000 2001-02-03 04:11:06 om  0.1000
{counts}
  10   3.000   0.000   0.000   40.00  -20.00   10.00       0    0.00
 21  0.1000      1000   10.000     0.000000 2001-02-03 04:14:06 om  0.1000
{counts}
"""


def test_the_page_pairs_shuffled_scans_by_hkl_and_lists_those_without_a_partner(window, tmp_path):
    page = window.pointTab.comparePage
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    page.openFile(write(tmp_path, SHUFFLED.format(counts=countLines(20.0)), 'zebra2026n000002.ccl'), 1)
    table = [[page.table.item(r, c).text() for c in range(1, 5)] for r in range(page.table.rowCount())]
    assert table == [['-1 0 0', '0', '8 (+1)', 'hkl and mode, in file order: first 1 of 1, second 1 of 2'],
                     ['0 1 0', '1', '7', 'hkl and mode']]
    assert page.infoLabel.text() == ('2 pairs by hkl and mode; 2 scans of the second file without a partner (listed under '
                                     '"without partner"); 1 hkl measured more than once, paired in file order')
    assert page.unpairedText.toPlainText() == (
        'second file, scan 9 (-1 0 0, nb): measured 2 times here and 1 time in the other file, paired in file order; '
        'merged into scan 8\n'
        'second file, scan 10 (3 0 0, nb): not in the other file')
    assert page.texts.tabText(2) == 'without partner'


def test_with_the_end_point_background_a_pair_without_a_peak_keeps_its_difference_and_its_tick(window, tmp_path):
    """On Compare: with the background from the end points and Area, a pair whose peak fits are not to be
    trusted (no peak) or fail (a fit range in omega that holds no point of the scans) stays ticked and written, with the
    difference of the hand sums."""
    from cclFit import NO_PEAK, handArea
    pointModel = pytest.importorskip('DMCpyZEBRA.gui.pointModel')
    from DMCpyZEBRA import cclFit
    tab, page = window.pointTab, window.pointTab.comparePage
    x = 0.1 * (np.arange(21) - 10)
    weak = np.array(NO_PEAK[::-1]) + np.round(4.0 / (0.15 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / 0.15) ** 2))
    lines = lambda c: '\n'.join(''.join('%12.5f' % v for v in c[i:i + 10]) for i in range(0, 21, 10))
    for which, (counts, T) in enumerate(((NO_PEAK, '1.500'), (weak, '10.000'))):
        path = write(tmp_path, PEAKS.format(counts=lines(counts), T=T, h='0.000'), 'zebra2026n00000%d.ccl' % (which + 1))
        page.openFile(path, which)
    settings = cclFit.defaults()
    settings.update(pointModel.endsBackground(3))
    tab.setOptions(monitor=1000.0, lorentz=False, areaError='counted', peaks=['Gaussian'], settings=settings)
    first, second = handArea(NO_PEAK, 3), handArea(weak, 3)
    for fitFrom, fitTo in (('', ''), ('-0.1', '0.1')):
        tab.setOptions(fitFrom=fitFrom, fitTo=fitTo)
        page.tickAll()
        page.fitTicked()
        assert page.ticked() == [0, 1] and page.exported() == [0, 1], fitFrom
        for row in (0, 1):
            assert np.allclose(page.intensities[row], (first, second), rtol=1e-9, atol=0)
        assert page.table.item(0, 9).text() == '%.2f' % (first[0] - second[0])
    assert 'minus the mean of the 3 points at each end' in page.areaRadio.toolTip()


def test_scans_at_two_wavelengths_are_not_paired_and_the_page_says_why(window, tmp_path):
    """A file at 1.178 AA and one at 0.778 AA with the same hkl: no pairs (a difference across wavelengths
    means nothing), and the page says how many were left out and why; each file is named with its wavelength, and so
    is each file in the note."""
    page = window.pointTab.comparePage
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    short = write(tmp_path, open(peaks(tmp_path, 'zebra2026n000002.ccl', 20.0)).read().replace(
        'wavelength             = 1.178', 'wavelength             = 0.778'), 'zebra2026n000002.ccl')
    page.openFile(short, 1)
    assert page.pairs() == [] and page.exported() == []
    assert '2 scans not paired across wavelengths (1.178 AA and 0.778 AA)' in page.infoLabel.text()
    assert 'measured at another wavelength in the other file (1.178 AA here, 0.778 AA there)' in \
        page.unpairedText.toPlainText()
    assert '(0.778 AA, T 1.5 K' in page.filesLabel.text()
    page.openFile(peaks(tmp_path, 'zebra2026n000003.ccl', 20.0), 1)
    page.fitTicked()
    note = page.exportNote()
    assert 'zebra2026n000001.ccl (1.178 AA)' in note and 'zebra2026n000003.ccl (1.178 AA)' in note


def test_fit_all_pairs_shows_how_far_it_is_and_cancel_keeps_the_fits_done(window, tmp_path, monkeypatch):
    """On Compare: the pairs are fitted under the same pop-up; cancelled after the first of two pairs, that pair
    keeps its fits and the other has none."""
    from cclTab import noProgressLeft, progressSpy
    page = window.pointTab.comparePage
    page.openFile(peaks(tmp_path, 'zebra2026n000001.ccl', 30.0), 0)
    page.openFile(peaks(tmp_path, 'zebra2026n000002.ccl', 20.0, T='10.000'), 1)
    said = []
    window.pointTab.statusMessage.connect(said.append)
    seen = progressSpy(monkeypatch, cancelAt=1)
    page.fitTicked()
    assert sorted(page.fits[0]) == sorted(page.fits[1]) == [0] and 'cancelled after 1 of 2 pairs' in said[-1]
    assert seen[0][1:3] == (2, True) and noProgressLeft()
