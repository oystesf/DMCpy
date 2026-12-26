# SPDX-License-Identifier: GPL-3.0-or-later
"""The FullProf and Jana files of the Point detector tab, on made-up scans."""
import os

import pytest

from DMCpyZEBRA import cclExport, cclRead

from cclRead import HEADER, SCANS_NB, write  # noqa: E402


def test_the_lines_of_a_made_up_file(tmp_path):
    first, second = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb') + SCANS_NB)).scans
    texts = cclExport.contents([first, second], [(1234.56, 12.934), (-5.0, float('nan'))], 'Jana', 3)
    assert texts == {
        '.col': '     1  -1   0   0   1234.56     12.93    8.25   -61.4   -0.45     512    0.75  100000\n',
        '.incol': '     1   0.500   1.000   0.250     -5.00       nan    12.3   -35.6   -7.25       0    0.12  100000\n'}
    texts = cclExport.contents([first], [(1234.56, 12.934)], 'FullProf', 2, monitor=1000.5)
    assert texts == {'.comm': '     1  -1   0   0   1234.56     12.93    8.25   -61.4   -0.45     512\n'}
    assert cclExport.line(first, 1, 1, 'Jana', monitor=1000.5).endswith('    0.75  1000.5\n')


def test_bisecting_takes_theta_for_jana_and_the_scanned_angle_at_its_middle(tmp_path):
    text = HEADER.format(mode='bi') + """   3   1.000   1.000   2.000   40.00   20.00  170.00   12.50     5   1.0
  3  0.0800     5000   10.000     0.000000 2001-02-03 06:07:08 om  0.0800
     151     143      86
"""
    scan = cclRead.readCcl(write(tmp_path, text)).scans[0]
    assert cclExport.line(scan, 10, 1, 'FullProf') == '     3   1   1   2     10.00      1.00      40      20     170    12.5\n'
    assert cclExport.line(scan, 10, 1, 'Jana').startswith('     3   1   1   2     10.00      1.00      20      20     170')


def test_what_is_not_an_export_is_refused(tmp_path):
    scan = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb') + SCANS_NB)).scans[0]
    with pytest.raises(ValueError):
        cclExport.contents([scan], [(1, 1)], 'GSAS')
    with pytest.raises(ValueError):
        cclExport.contents([scan], [(1, 1)], 'Jana', precision=5)


def test_the_files_and_the_note_are_written(tmp_path):
    scans = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb') + SCANS_NB)).scans
    texts = cclExport.contents(scans, [(1, 0.5), (2, 0.5)], 'FullProf')
    note = cclExport.note(scans, 'FullProf', 2, 100000, 'Area', 'counted', True, 'flat, at least 0', 'the whole scan',
                          ['zebra2026n000001.ccl'], '1.0.4')
    paths = cclExport.write(str(tmp_path / 'out'), texts, note)
    assert [os.path.basename(p) for p in paths] == ['out.comm', 'out.incomm', 'out_export.txt']
    written = open(paths[2]).read()
    for words in ('Area, Simpson sum', 'error: counted', 'Lorentz correction: yes', 'per monitor: 100000',
                  'flat, at least 0', 'zebra2026n000001.ccl', '2 (1 with whole-number hkl, 1 others)'):
        assert words in written, words




def test_the_note_says_what_the_area_above_the_end_points_is(tmp_path):
    """With the background from the end points, Area is a plain sum minus the mean of the end points, not a
    Simpson sum minus a fitted background, and its counted error has the end points in the level too."""
    scans = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb') + SCANS_NB)).scans
    args = (scans, 'FullProf', 2, 100000, 'Area', 'counted', True, None, None, ['zebra2026n000001.ccl'], '1.0.4')
    note = cclExport.note(*args, fits=['a', 'a'], ends=[3, 3])
    assert 'intensity: Area, the plain sum of the counts over the scan (each count times its step) minus the mean of ' \
           'the 3 points at each end' in note and 'Simpson' not in note and 'fitted background' not in note, note
    assert 'error: counted, from the errors of the counts through the sum and the mean of the end points' in note
    mixed = cclExport.note(*args, fits=['a', 'b'], ends=[4, None])
    assert '1 scan: the plain sum of the counts over the scan (each count times its step) minus the mean of the 4 points ' \
           'at each end' in mixed and '1 scan: Simpson sum of the counts over the scan minus the fitted background' in mixed
    assert 'Area, Simpson sum' in cclExport.note(*args, fits=['a', 'a'])
    assert 'Function, the sum of the areas' in cclExport.note(*args[:4] + ('Function',) + args[5:], fits=['a'] * 2,
                                                                ends=[3, 3])
