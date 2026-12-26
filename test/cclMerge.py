# SPDX-License-Identifier: GPL-3.0-or-later
"""Merging point-detector scans, on made-up scans."""
import numpy as np
import pytest

from DMCpyZEBRA import cclMerge, cclRead


class _Source(object):
    def __init__(self, UB=None):
        self.mode = 'nb'
        self.UB = np.diag([0.1, 0.1, 0.2]) if UB is None else UB


def scan(centre=0.0, step=0.1, counts=(10, 20, 30, 20, 10), monitor=1000.0, gamma=30.0, nu=5.0, T=1.5, B=0.0,
         motor='om', UB=None, number=0):
    counts = np.asarray(counts, dtype=float)
    return cclRead.PointScan(_Source(UB), number, [1, 0, 0], {'gamma': gamma, 'omega': centre, 'nu': nu}, [1.0],
                             len(counts), step, monitor, T, B, '', motor, counts)


def test_two_scans_of_one_reflection_are_merged_point_by_point():
    a = scan(0.0, counts=(10, 20, 30, 20, 10), monitor=1000.0)             # omega -0.2 .. 0.2
    b = scan(0.1, counts=(40, 60, 40, 20, 40), monitor=2000.0)             # omega -0.1 .. 0.3, twice the monitor
    assert cclMerge.sameReflection(a, b) and cclMerge.merge(a, b)
    assert np.allclose(a.x, [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3]) and a.monitor == cclRead.MONITOR and a.points == 6
    # per monitor 100 000: where both measured, the summed counts over the summed monitors 3000, error sqrt(summed counts)
    counts, errors = a.normalised(100000)
    assert np.allclose(counts, [1000, 2000, 3000, 2000, 1000, 2000])
    assert np.isclose(errors[1], 1e5 * np.sqrt(20 + 40) / 3000) and np.isclose(errors[0], 100 * np.sqrt(10))
    assert not b.export and a.export and a.merged == [b]
    assert not cclMerge.merge(a, b) and not cclMerge.merge(a, a)
    cclMerge.restore(a)
    assert b.export and a.merged == [] and a.original is None and a.monitor == 1000.0
    assert np.allclose(a.x, [-0.2, -0.1, 0.0, 0.1, 0.2]) and np.array_equal(a.counts, [10, 20, 30, 20, 10])


def test_a_merged_point_knows_what_one_count_is_from_the_monitors():
    """One count per monitor 100 000 is 100 of a at monitor 1000 and 50 of b at 2000; a point of both is the summed counts
    over the summed monitors, so one count of it is 100 000 / 3000 = 33.3, and its variance this times its counts per
    monitor. From the monitors, not the counts: a point that counted nothing is no other. Restored, a's own again; a
    merge into a merged scan sums all monitors."""
    a = scan(0.0, counts=(10, 0, 30, 20, 10), monitor=1000.0)               # omega -0.2 .. 0.2
    b = scan(0.1, counts=(0, 60, 40, 20, 40), monitor=2000.0)               # omega -0.1 .. 0.3
    assert np.allclose(a.countScale(100000), 100) and np.allclose(a.countScale(1000), 1)
    cclMerge.merge(a, b)
    assert np.allclose(a.countScale(100000), [100, 1e5 / 3000, 1e5 / 3000, 1e5 / 3000, 1e5 / 3000, 50])
    assert np.allclose(a.countScale(1e6), 10 * a.countScale(100000))
    c = scan(0.0, counts=(5, 5, 5, 5, 5), monitor=4000.0, number=2)         # 25 per count, at -0.2 .. 0.2
    cclMerge.merge(a, c)
    assert np.allclose(a.countScale(100000), [1e5 / 5000, 1e5 / 7000, 1e5 / 7000, 1e5 / 7000, 1e5 / 7000, 50])
    cclMerge.restore(a)
    assert np.allclose(a.countScale(100000), 100) and a.points == 5


def test_merged_points_are_the_summed_counts_over_the_summed_monitors():
    """Three scans of one point at monitors 1000, 3000 and 4000 that counted 10, 90 and 0: (10 + 90 + 0) / 8000 per
    monitor, 1250 per 100 000 (the mean of the three, 1000, 3000 and 0, would be 1333), error sqrt(100) / 8000, 125 per
    100 000. Where none of them counted anything, the error of one count: 100 000 / 8000."""
    a = scan(0.0, step=0.1, counts=(10, 0), monitor=1000.0)                 # omega -0.05, 0.05
    b = scan(0.0, step=0.1, counts=(90, 0), monitor=3000.0, number=1)
    c = scan(0.0, step=0.1, counts=(0, 0), monitor=4000.0, number=2)
    cclMerge.merge(a, b)
    cclMerge.merge(a, c)
    counts, errors = a.normalised(100000)
    assert np.allclose(counts, [1e5 * 100 / 8000, 0]) and np.allclose(errors, [1e5 * 10 / 8000, 1e5 / 8000])
    assert np.allclose(a.countScale(100000), 1e5 / 8000)


def test_a_scan_that_holds_merged_scans_merges_with_all_its_counts():
    """b holds c; b merged into a: a's points are the counts of a, b and c over their three monitors, as if all three had
    been merged into a."""
    a = scan(0.0, counts=(10, 20, 30, 20, 10), monitor=1000.0)
    b = scan(0.0, counts=(40, 50, 70, 30, 30), monitor=2000.0, number=1)
    c = scan(0.0, counts=(3, 9, 11, 2, 0), monitor=500.0, number=2)
    cclMerge.merge(b, c)
    cclMerge.merge(a, b)
    total = np.array([10 + 40 + 3, 20 + 50 + 9, 30 + 70 + 11, 20 + 30 + 2, 10 + 30 + 0], dtype=float)
    counts, errors = a.normalised(100000)
    assert np.allclose(counts, 1e5 * total / 3500) and np.allclose(errors, 1e5 * np.sqrt(total) / 3500)
    assert np.allclose(a.countScale(100000), 1e5 / 3500)


def test_points_closer_than_a_hundredth_are_one():
    a = scan(0.0, counts=(10, 10, 10))
    b = scan(0.005, counts=(30, 30, 30))
    cclMerge.merge(a, b)
    assert a.points == 3 and np.allclose(a.x, [-0.1, 0.0, 0.1]) and np.allclose(a.normalised(1000)[0], 20)


@pytest.mark.parametrize('change, same', [
    (dict(gamma=30.04), True), (dict(gamma=30.06), False), (dict(nu=5.09), True), (dict(nu=5.11), False),
    (dict(centre=0.85), True),                       # omega 0.65 .. 1.05 against -0.2 .. 0.2: 0.45 apart
    (dict(centre=0.95), False),                      # 0.55 apart
    (dict(T=1.57), True), (dict(T=1.59), False),     # 1.5 K: 5 % of the mean, 0.077 K
    (dict(B=0.0009), True), (dict(B=0.002), False),
    (dict(motor='o2t'), True), (dict(motor='phi'), False), (dict(UB=np.diag([0.1, 0.1, 0.22])), False)])
def test_what_is_the_same_reflection(change, same):
    assert cclMerge.sameReflection(scan(), scan(**change)) == same


def test_temperature_and_field_can_be_left_out_as_pyzebra_does():
    assert not cclMerge.sameReflection(scan(T=1.5), scan(T=6.0))
    assert cclMerge.sameReflection(scan(T=1.5), scan(T=6.0), temperatureAndField=False)
    assert cclMerge.sameReflection(scan(T=1.5), scan(T=float('nan'))), 'a temperature not known is not a difference'


@pytest.mark.parametrize('first, second, same', [
    (0.100, 0.139, True), (0.100, 0.141, False),     # below 0.8 K the 0.04 K: 5 % of 0.12 K is 0.006 K
    (0.400, 0.439, True), (0.400, 0.441, False),     # 5 % of the mean 0.42 K is 0.021 K
    (0.800, 0.841, True), (0.800, 0.842, False),     # 5 % of 0.8205 K is 0.041 K, more than 0.04 K; of 0.821 K 0.04105 K
    (10.0, 10.5, True), (10.0, 10.6, False),         # 5 % of 10.25 K is 0.5125 K; of 10.3 K 0.515 K
    (100.0, 105.0, True), (100.0, 105.5, False)])    # 5.125 K; 5.1375 K
def test_the_same_temperature_is_within_5_percent_and_at_least_four_hundredths_of_a_kelvin(first, second, same):
    assert cclMerge.sameReflection(scan(T=first), scan(T=second)) == same
    assert cclMerge.sameReflection(scan(T=second), scan(T=first)) == same


def test_two_scans_of_one_reflection_at_a_low_temperature_0_030_K_apart_are_merged():
    """At low temperature the scans of one condition scatter by a few hundredths of a kelvin (such
    a pair is one measurement and is merged). Made up: 0.200 and 0.230 K, 0.030 K apart; 5 % of 0.215 K is 0.011 K:
    the least difference that counts (0.04 K) decides."""
    a, b = scan(T=0.200, counts=(100,) * 5, number=0), scan(T=0.230, counts=(300,) * 5, number=1)
    assert cclMerge.sameReflection(a, b) and cclMerge.sameReflection(b, a)
    assert cclMerge.mergeDuplicates([a, b]) == [(0, 1)] and a.merged == [b] and not b.export


def test_temperatures_in_small_steps_do_not_chain_into_one_group():
    """Each scan is compared with the first scan of its group, not with its neighbour: 0.100, 0.109, ... 0.181 K (steps
    of 0.009 K) are two groups, 0.100 to 0.136 K and 0.145 to 0.181 K (at most 0.036 K from their first), not one
    0.081 K wide; 10.0, 10.3, 10.6 and 10.9 K are 10.0 + 10.3 and 10.6 + 10.9 (0.6 K is more than 5 % of 10.3 K)."""
    cold = [scan(T=0.1 + 0.009 * i, number=i) for i in range(10)]
    assert cclMerge.mergeDuplicates(cold) == [(0, j) for j in range(1, 5)] + [(5, j) for j in range(6, 10)]
    assert [s.export for s in cold] == [True] + [False] * 4 + [True] + [False] * 4
    warm = [scan(T=T, number=i) for i, T in enumerate((10.0, 10.3, 10.6, 10.9))]
    assert cclMerge.mergeDuplicates(warm) == [(0, 1), (2, 3)]
    late = scan(T=0.115, number=20)              # opened later: into the first group whose first scan it matches
    assert cclMerge.mergeInto(cold, [late]) == [(0, 0)] and late in cold[0].merged


@pytest.mark.parametrize('first, second', [(dict(gamma=np.nan), {}), ({}, dict(nu=np.nan)),
                                           (dict(gamma=np.nan), dict(gamma=np.nan)), (dict(nu=np.nan), dict(nu=np.nan))])
def test_an_angle_not_in_the_file_is_not_the_same_angle(first, second):
    """Gamma or nu not known (nan) in one scan or both: nothing says the detector stood at the same place, so the
    scans are not of the same reflection, however their omega ranges overlap."""
    assert not cclMerge.sameReflection(scan(**first), scan(**second))
    assert not cclMerge.mergeDuplicates([scan(**first), scan(**second)])


def test_scans_at_two_wavelengths_are_not_of_the_same_reflection():
    """At another wavelength the same angles are another reflection: not merged. Wavelengths within 0.001 AA are
    one; not known in both is one, known in one only is not."""
    def at(wavelength):
        s = scan()
        s.source.wavelength = wavelength
        return s
    assert cclMerge.sameReflection(at(1.178), at(1.1785)) and not cclMerge.sameReflection(at(1.178), at(0.778))
    assert cclMerge.sameWavelength(at(None), at(None)) and not cclMerge.sameWavelength(at(None), at(1.178))
    assert not cclMerge.sameWavelength(at(float('nan')), at(1.178)) and cclMerge.sameWavelength(at(1.178), at(1.1789))
    assert cclMerge.wavelengths([at(1.178), at(0.778), at(1.1781), at(None)]) == [1.178, 0.778, None]


def test_scans_of_other_motors_are_not_merged_by_hand():
    with pytest.raises(ValueError):
        cclMerge.merge(scan(), scan(motor='phi'))


def test_each_scan_goes_into_the_first_of_its_reflection():
    first, second, third = scan(number=0), scan(number=1), scan(0.05, number=2)
    assert cclMerge.mergeDuplicates([first, second, third]) == [(0, 1), (0, 2)]
    assert first.merged == [second, third] and not second.export and not third.export
    other, new = scan(number=5, gamma=40.0), scan(number=0, gamma=40.0)
    assert cclMerge.mergeInto([first, other], [new]) == [(1, 0)] and other.merged == [new]




def test_a_scan_merged_into_another_takes_no_scans_itself():
    """Three scans of one reflection 0.09 K apart: 2.00 and 2.09 K are one measurement (5 % of 2.045 K is 0.102 K), 2.09
    and 2.18 K too, 2.00 and 2.18 K not. The 2.18 K scan is not merged into the 2.09 K scan, which is in the 2.00 K scan:
    its counts would be in no exported scan. A scan opened later goes into an exported scan, never into one merged into
    another."""
    a, b, c = (scan(T=T, counts=(n,) * 5, number=i) for i, (T, n) in enumerate(((2.0, 100), (2.09, 200), (2.18, 400))))
    assert cclMerge.mergeDuplicates([a, b, c]) == [(0, 1)]
    assert [s.export for s in (a, b, c)] == [True, False, True] and b.merged == [] and c.merged == []
    assert np.allclose(a.normalised(1000)[0], 150) and np.allclose(c.normalised(1000)[0], 400), 'every count exported once'
    d = scan(T=2.16, counts=(800,) * 5, number=3)                  # the same as b (0.07 K) and c (0.02 K), not a
    assert cclMerge.mergeInto([a, b, c], [d]) == [(2, 0)] and c.merged == [d]


def test_a_scan_is_taken_out_of_the_scan_it_was_merged_into():
    a, b, c = (scan(counts=(n,) * 5, number=i) for i, n in enumerate((10, 20, 40)))
    cclMerge.merge(a, b)
    cclMerge.merge(a, c)
    assert cclMerge.holderOf([a, b, c], b) is a and cclMerge.holderOf([a, b, c], a) is None
    cclMerge.unmerge(a, b)
    assert a.merged == [c] and b.export and not c.export and cclMerge.holderOf([a, b, c], b) is None
    assert np.allclose(a.normalised(1000)[0], (10 + 40) / 2), 'a holds its own counts and those of c, not those of b'
    assert np.array_equal(b.counts, [20] * 5) and b.monitor == 1000.0
    cclMerge.unmerge(a, c)
    assert a.merged == [] and a.original is None and np.array_equal(a.counts, [10] * 5) and a.monitor == 1000.0


def test_the_same_counts_again_are_not_new_scans():
    """A file opened twice, or a copy of it: its scans are the same measurement, not another one to merge."""
    a = scan(counts=(10, 20, 30, 20, 10))
    again, other, warm = scan(counts=(10, 20, 30, 20, 10)), scan(counts=(11, 20, 30, 20, 10)), scan(counts=(10, 20, 30, 20, 10), T=5.0)
    kept, repeated = cclMerge.newScans([a], [again, other, warm])
    assert kept == [other, warm] and repeated == [(again, a)]
    cclMerge.merge(a, other)                         # a merged scan is known by the counts it was read with
    kept, repeated = cclMerge.newScans([a, other], [scan(counts=(10, 20, 30, 20, 10)), scan(counts=(11, 20, 30, 20, 10))])
    assert kept == [] and repeated[0][1] is a and repeated[1][1] is other
    kept, repeated = cclMerge.newScans([], [again, scan(counts=(10, 20, 30, 20, 10))])
    assert kept == [again] and repeated[0][1] is again, 'among the new scans too'
