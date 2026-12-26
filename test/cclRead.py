# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading ZEBRA's point-detector scans (.ccl and .dat), on made-up files."""
import os

import numpy as np
import pytest

from DMCpyZEBRA import cclRead

HEADER = """CCL
instrument             = ZEBRA
zebramode              = {mode}
#sample
UB	                   = (0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2)
a                      = 10.0
b                      = 10.0
c                      = 5.0
alpha                  = 90.0
beta                   = 90.0
gamma                  = 90.0
temperature            = 1.5
magnetic_field         = UNKNOWN
#monochromator
wavelength             = 1.178

#data
"""
SCANS_NB = """   0  -1.000   0.000   0.000    8.25  -61.40   -0.45     512   20.25
  5  0.1000      1000   0.750     0.000000 2001-02-03 04:05:06 om  0.1000
       9       0      12      10      23
   1   0.500   1.000   0.250   12.30  -35.60   -7.25       0    0.00
 12  0.1500     20000   0.120     2.500000 2001-02-03 05:06:07 o2t  0.1500
      88      70      71      75      83      81      90      80      82      72
      84      73
"""


def write(folder, text, name='zebra2026n000001.ccl'):
    path = os.path.join(str(folder), name)
    with open(path, 'w') as fh:
        fh.write(text)
    return path


def test_a_normal_beam_file_is_read(tmp_path):
    ccl = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb') + SCANS_NB))
    assert (ccl.mode, ccl.wavelength, ccl.temperature, ccl.field, ccl.notes) == ('nb', 1.178, 1.5, None, [])
    assert np.allclose(ccl.cell, [10, 10, 5, 90, 90, 90]) and np.allclose(ccl.UB, np.diag([0.1, 0.1, 0.2]))
    assert ccl.ubProblem() == '' and len(ccl.scans) == 2
    first, second = ccl.scans
    assert (first.number, first.integral, first.hklText(), first.motor, first.points) == (0, True, '-1 0 0', 'om', 5)
    assert first.angles == {'gamma': 8.25, 'omega': -61.40, 'nu': -0.45} and first.extra == [512.0, 20.25]
    assert (first.step, first.monitor, first.temperature, first.field, first.time) == (0.1, 1000.0, 0.75, 0.0,
                                                                                      '2001-02-03 04:05:06')
    assert np.allclose(first.omega, -61.40 + 0.1 * np.array([-2, -1, 0, 1, 2]))
    assert np.array_equal(first.counts, [9, 0, 12, 10, 23])
    assert (second.integral, second.hklText(), second.motor, second.points, second.field) == (False, '0.50 1.00 0.25',
                                                                                             'o2t', 12, 2.5)
    assert np.allclose(second.omega, -35.60 + 0.15 * (np.arange(12) - 5.5))


def test_errors_and_the_monitor(tmp_path):
    scan = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb') + SCANS_NB)).scans[0]
    # a point of no counts has the error of one count
    assert np.allclose(scan.errors(), np.sqrt([9, 1, 12, 10, 23]))
    counts, errors = scan.normalised(100000)
    assert np.allclose(counts, 100 * scan.counts) and np.allclose(errors, 100 * scan.errors())
    counts, errors = scan.normalised(500)
    assert np.allclose(counts, scan.counts / 2) and np.allclose(errors, scan.errors() / 2)
    assert np.array_equal(scan.counts, [9, 0, 12, 10, 23]), 'the counts as counted are kept'


def test_a_bisecting_file_and_a_ub_in_three_rows(tmp_path):
    text = HEADER.format(mode='bi').replace('UB	                   = (0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2)',
                                            'ub1j = 0.1 0 0\nub2j = 0 0.1 0\nub3j = 0 0 0.2')
    text += """   3   1.000   1.000   2.000   40.00   20.00  170.00   12.50     5   1.0
  3  0.0800     5000   10.000     0.000000 2001-02-03 06:07:08 om  0.0800
     151     143      86
"""
    ccl = cclRead.readCcl(write(tmp_path, text))
    assert ccl.mode == 'bi' and np.allclose(ccl.UB, np.diag([0.1, 0.1, 0.2]))
    scan = ccl.scans[0]
    assert scan.angles == {'twoTheta': 40.0, 'omega': 20.0, 'chi': 170.0, 'phi': 12.5} and scan.extra == [5.0, 1.0]


def test_a_file_without_a_mode_is_normal_beam(tmp_path):
    ccl = cclRead.readCcl(write(tmp_path, HEADER.format(mode='nb').replace('zebramode              = nb\n', '') + SCANS_NB))
    assert ccl.mode == 'nb' and len(ccl.scans) == 2


@pytest.mark.parametrize('tail, said', [('', 'ends after its first line'),
                                        (' 21  0.1000      1000   0.750     0.000000 2001-02-03 04:05:06 om  0.1000\n'
                                         '      10      12\n', 'ends after 2 of its 21 counts')])
def test_a_scan_the_file_ends_inside_is_left_out_with_a_note(tmp_path, tail, said):
    text = HEADER.format(mode='nb') + SCANS_NB + '   2  -1.000   0.000   0.500    7.35  -38.80   -6.10       0    0.00\n' + tail
    ccl = cclRead.readCcl(write(tmp_path, text + '\n\n'))
    assert len(ccl.scans) == 2 and len(ccl.notes) == 1
    assert 'scan 2 (-1.000 0.000 0.500)' in ccl.notes[0] and said in ccl.notes[0], ccl.notes


@pytest.mark.parametrize('change, said', [
    (('       9       0      12      10      23\n', '       9       0      12\n\n'), 'line 20: scan 0 has 3 of its 5 counts'),
    (('       9       0      12      10      23\n', '       9       0      12      10      23      30\n'), 'has 6 counts for 5'),
    ((' om  0.1000', ' phi  0.1000'), 'line 19: scan 0 moves phi'),
    (('    8.25  -61.40   -0.45     512   20.25', '    8.25'), 'line 18: a scan line needs'),
    (('zebramode              = nb', 'zebramode              = xy'), 'neither nb nor bi'),
    (('#data\n', ''), 'no #data line'),
    (('= (0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2)', '= (0.1, 0.0)'), 'UB has 2 numbers')])
def test_what_cannot_be_read_is_said_with_the_place(tmp_path, change, said):
    text = (HEADER.format(mode='nb') + SCANS_NB).replace(*change)
    with pytest.raises(cclRead.CclError) as caught:
        cclRead.readCcl(write(tmp_path, text))
    assert 'zebra2026n000001.ccl' in str(caught.value) and said in str(caught.value), str(caught.value)


# --- .dat files

DAT = HEADER.replace('CCL\n', '##SICS ASCII DAT at ZEBRA\n').replace('#monochromator', 'omega = 12.0\nnu = 3.5\n'
                                                                    'gamma_angle = 31.4\n#monochromator') + """\
Scanning Variables: om, Steps: 0.2
{planned} Points, Mode: {counting}, Preset 5000.000000
NP  om       Counts     Monitor1   Proton     Time
0   -1.2000 157.000    5000.000   150000.000   1.200
1   -1.0000 0.000    5000.000   150500.000   1.210
2   -0.8000 147.000    5000.000   151000.000   1.220
END-OF-DATA
"""


def test_a_dat_file_is_read(tmp_path):
    dat = cclRead.readPointFile(write(tmp_path, DAT.format(planned=3, mode='nb', counting='Monitor'), 'zebra2026n000002.dat'))
    assert len(dat.scans) == 1 and dat.notes == [] and dat.mode == 'nb' and dat.ubProblem() == ''
    scan = dat.scans[0]
    assert (scan.motor, scan.points, scan.step, scan.monitor, scan.number, scan.hklText()) == ('om', 3, 0.2, 5000.0, 0, '')
    assert np.allclose(scan.x, [-1.2, -1.0, -0.8]) and np.array_equal(scan.counts, [157, 0, 147])
    assert scan.angles == {'gamma': 31.4, 'omega': -1.0, 'nu': 3.5} and scan.temperature == 1.5 and np.isnan(scan.field)
    assert np.allclose(scan.normalised()[1], 20 * np.sqrt([157, 1, 147])) and scan.quantity() == ('omega', 'deg')


def test_a_dat_scan_that_stopped_keeps_its_points_and_another_motor_is_its_x(tmp_path):
    dat = cclRead.readDat(write(tmp_path, DAT.format(planned=43, mode='nb', counting='Monitor'), 'zebra2026n000002.dat'))
    assert dat.notes == ['the scan stopped after 3 of its 43 points'] and dat.scans[0].points == 3
    text = DAT.format(planned=3, mode='nb', counting='Monitor').replace('Scanning Variables: om, Steps: 0.2',
                                                        'Scanning Variables: om, se_mf, Steps: 0.0 -0.04')
    text = text.replace('NP  om ', 'NP  om  se_mf ').replace('-1.2000 ', '-1.2000 1.00 ').replace(
        '-1.0000 ', '-1.0000 0.96 ').replace('-0.8000 ', '-0.8000 0.92 ')
    scan = cclRead.readDat(write(tmp_path, text, 'zebra2026n000003.dat')).scans[0]
    assert scan.motor == 'se_mf' and np.allclose(scan.x, [1.0, 0.96, 0.92]) and scan.field == 0.96
    assert np.allclose(scan.omega, -1.0) and scan.quantity() == ('field', 'T')


@pytest.mark.parametrize('change, said', [(('Mode: Monitor', 'Mode: Timer'), 'counted in mode Timer'),
                                          (('NP  om       Counts', 'NP  om       Cts'), 'columns counts are missing'),
                                          (('Steps: 0.2', 'Steps: x'), 'steps are not numbers')])
def test_what_cannot_be_read_in_a_dat_file_is_said(tmp_path, change, said):
    with pytest.raises(cclRead.CclError) as caught:
        cclRead.readDat(write(tmp_path, DAT.format(planned=3, mode='nb', counting='Monitor').replace(*change), 'zebra2026n000002.dat'))
    assert said in str(caught.value), str(caught.value)




def test_negative_counts_are_noted(tmp_path):
    """A count below zero cannot be counted: read, and said, so that it is seen."""
    text = HEADER.format(mode='nb') + SCANS_NB.replace('       9       0      12      10      23',
                                                       '       9     -50      12      10      23')
    ccl = cclRead.readCcl(write(tmp_path, text))
    assert any('scan 0' in n and 'negative counts' in n for n in ccl.notes), ccl.notes
    text = DAT.format(planned=3, mode='nb', counting='Monitor').replace('0   -1.2000 157.000', '0   -1.2000 -7.000')
    dat = cclRead.readDat(write(tmp_path, text, 'zebra2026n000002.dat'))
    assert any('negative counts' in n for n in dat.notes), dat.notes


def test_a_header_with_letters_beyond_ascii_is_read_and_a_binary_file_is_refused(tmp_path):
    text = HEADER.format(mode='nb').replace('#sample\n', '#sample\nsample_name            = Ålesund Á\n') + SCANS_NB
    path = tmp_path / 'zebra2026n000001.ccl'
    path.write_bytes(text.encode('utf-8'))
    assert len(cclRead.readCcl(str(path)).scans) == 2
    path.write_bytes(b'\x00\x81\xff\xfe not a ccl file\n')
    with pytest.raises(cclRead.CclError):
        cclRead.readCcl(str(path))
    dat = tmp_path / 'zebra2026n000002.dat'
    dat.write_bytes(DAT.format(planned=3, mode='nb', counting='Monitor').replace(
        '#sample\n', '#sample\nsample_name = Á\n').encode('utf-8'))
    assert cclRead.readDat(str(dat)).scans[0].points == 3
