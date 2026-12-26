# SPDX-License-Identifier: MPL-2.0
"""DMCpyZEBRA.gui.dmccore: the catalogue of a data folder, the experiment planner
and the refinement of a peak position.

Nothing here needs Qt. The catalogue, the planner against measured data and
the swept region need the tutorial scans dmc2022n012105 and 12106 (looked for
as in test/GuiTabs.py) and are skipped without them.
"""
import os
import tempfile
import numpy as np
import pytest

from DMCpyZEBRA import flatPanel


@pytest.fixture(autouse=True)
def detectorOfDMC(monkeypatch):
    monkeypatch.setattr(flatPanel, 'CYLINDER', True)


from DMCpyZEBRA.gui import dmccore
from DMCpyZEBRA import DataSet, DataFile, _tools, TasUBlibDEG

HERE = os.path.dirname(os.path.abspath(__file__))
# the catalogue cache of a test does not go into the configuration folder of whoever runs it
os.environ['DMCGUI_CACHE'] = tempfile.mkdtemp()

CELL = [7.218, 7.218, 18.183, 90.0, 90.0, 120.0]
_cache = {}


def skip(reason):
    try:
        import pytest
    except ImportError:
        return 'skipped'
    pytest.skip(reason)


def folder():
    for candidate in (os.path.join('data', 'SC'), os.environ.get('DMCPY_TEST_DATA', ''),
                      os.path.join(HERE, '..', 'data', 'SC'),
                      os.path.join(HERE, '..', '..', 'DMCpy_tutorial_data', 'SC')):
        if candidate and all(os.path.exists(os.path.join(candidate, 'dmc2022n0%d.hdf' % n)) for n in (12105, 12106)):
            return os.path.abspath(candidate)
    return None


def catalogue():
    """The entries of every file of the data folder, read once; None without
    the data."""
    if 'entries' not in _cache:
        _cache['entries'] = None if folder() is None else dmccore.scanFiles(dmccore.findFiles(folder()))
    return _cache['entries']


def aligned():
    """The two CsCuCl3 scans with their UB, loaded once; None without the
    data."""
    if 'ds' not in _cache:
        _cache['ds'] = None
        if folder() is not None:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                files = _tools.fileListGenerator('12105-12106', folder(), year=2022)
                ds = DataSet.DataSet([DataFile.loadDataFile(p, unitCell=np.array(CELL)) for p in files])
                ds.alignToRefs(q1=[-1.4275, 1.0299, -0.0055], q2=[-1.2240, -1.6901, -0.0175],
                               HKL1=[1, 1, 0], HKL2=[0, 0, 6])
            _cache['ds'] = ds
    return _cache['ds']


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def test_numors_are_parsed_and_formatted():
    assert dmccore.parseNumor('dmc2022n012105.hdf') == (2022, 12105), 'parse a numor'
    assert dmccore.parseNumor('merged_file.hdf') == (None, None), 'reject a non-numor'
    assert dmccore.parseNumor('notes.txt') == (None, None), 'reject a directory-ish name'
    assert dmccore.parseNumor(r'C:\data\SC\dmc2021n000565.hdf') == (2021, 565), 'parse with a full path'

    assert dmccore.numorString([565]) == '565', 'single numor'
    assert dmccore.numorString([201, 202, 203]) == '201-203', 'contiguous run'
    assert dmccore.numorString([201, 202, 203, 207, 210, 211]) == '201-203,207,210-211', 'mixed'
    assert dmccore.numorString([210, 201, 202]) == '201-202,210', 'unsorted input is sorted'
    assert dmccore.numorString([5, 5, 6]) == '5-6', 'duplicates collapse'
    assert dmccore.numorString([]) == '', 'empty'

    # round trip through DMCpy's own parser
    numbers = [12105, 12106, 12153, 12154]
    s = dmccore.numorString(numbers)
    files = _tools.fileListGenerator(s, '/tmp', year=2022)
    back = sorted(dmccore.parseNumor(f)[1] for f in files)
    assert back == sorted(numbers), '%s -> %s -> %s' % (numbers, s, back)


def test_catalogue_has_one_complete_entry_per_file():
    entries = catalogue()
    if entries is None:
        return skip('no tutorial scans')
    paths = dmccore.findFiles(folder())
    assert len(paths) > 0, 'found %d' % len(paths)
    assert len(entries) == len(paths), 'one entry per file'
    assert all('error' not in e for e in entries), str([e.get('error') for e in entries if 'error' in e][:2])

    keys = ['path', 'name', 'numor', 'sampleName', 'wavelength', 'temperature',
            'magneticField', 'nA3', 'a3Min', 'a3Max', 'a3Step']
    assert all(all(k in e for k in keys) for e in entries), 'every entry has every column'
    assert all(0.5 < e['wavelength'] < 10 for e in entries), str(sorted(set(round(e['wavelength'], 3) for e in entries)))
    assert [e['numor'] for e in entries] == sorted(e['numor'] for e in entries), 'numors are sorted'

    scans = [e for e in entries if e['nA3'] > 1]
    assert len(scans) > 0, '%d scans' % len(scans)
    assert all(np.isfinite(e['a3Step']) and e['a3Step'] > 0 for e in scans), 'A3 scans have a finite step'
    assert all(not np.isfinite(e['a3Step']) for e in entries if e['nA3'] == 1), 'single frames have no step'
    assert all(e['a3Min'] <= e['a3Max'] for e in scans), 'A3 min <= max on scans'


def test_scan_cache_is_written_and_reused():
    if folder() is None:
        return skip('no tutorial scans')
    cachePath = dmccore.cachePath(folder())
    existed = os.path.exists(cachePath)
    try:
        first = dmccore.scanFolder(folder(), reuse=False)
        assert os.path.exists(cachePath), 'cache file was written'
        counted = []

        def countingProgress(done, total, name):
            counted.append(name)

        second = dmccore.scanFolder(folder(), reuse=True, progress=countingProgress)
        assert len(counted) == 0, 'still read %d files' % len(counted)
        assert len(first) == len(second), 'cached scan returns the same rows'
        assert all(a['numor'] == b['numor'] and a['nA3'] == b['nA3'] for a, b in zip(first, second)), 'cached values match'
        bad = dmccore.loadCache(folder())
        assert all(isinstance(k, str) for k in bad), 'cache is keyed by path'
    finally:
        if not existed and os.path.exists(cachePath):
            os.remove(cachePath)


def test_filters_select_by_wavelength_step_numor_and_text():
    entries = catalogue()
    if entries is None:
        return skip('no tutorial scans')
    lam = sorted(set(round(e['wavelength'], 3) for e in entries))
    picked = lam[0]
    got = dmccore.applyFilters(entries, wavelength=(picked - 1e-3, picked + 1e-3))
    assert len(got) > 0 and all(close(e['wavelength'], picked, 1e-3) for e in got), 'wavelength filter selects'
    assert len(got) < len(entries) or len(lam) == 1, 'wavelength filter excludes'

    scans = dmccore.applyFilters(entries, minA3Step=0.01)
    assert all(e['nA3'] > 1 for e in scans) and len(scans) > 0, '%d kept' % len(scans)
    assert all(e['nA3'] > 1 for e in scans), 'minA3Step drops single frames'

    huge = dmccore.applyFilters(entries, minA3Step=1e6)
    assert len(huge) == 0, 'impossible step keeps nothing'

    numors = sorted(e['numor'] for e in entries)
    mid = numors[len(numors) // 2]
    assert all(e['numor'] >= mid for e in dmccore.applyFilters(entries, firstNumor=mid)), 'firstNumor filter'
    assert all(e['numor'] <= mid for e in dmccore.applyFilters(entries, lastNumor=mid)), 'lastNumor filter'

    names = [e for e in entries if e['sampleName']]
    if names:
        target = names[0]['sampleName']
        hits = dmccore.applyFilters(entries, search=target.lower())
        assert len(hits) > 0, 'text search matches sample name'
    assert len(dmccore.applyFilters(entries)) == len(entries), 'no filters is a no-op'
    assert all(np.isfinite(e['temperature']) for e in dmccore.applyFilters(entries, temperature=(0, 1000))), \
        'NaN temperature is excluded by a T filter'


def test_angles_wrap_and_segments_merge():
    assert close(dmccore.wrapInto(-182.91, 50.0), 177.09, 1e-6), 'wrap below branch'
    assert close(dmccore.wrapInto(77.65, 50.0), 77.65, 1e-6), 'wrap inside branch'
    assert close(dmccore.wrapInto(dmccore.wrapInto(-182.91, 50.0), 50.0), 177.09, 1e-6), 'wrap is idempotent'
    assert close(dmccore.wrapInto(50.0, 50.0), 50.0, 1e-9), 'wrap at the branch point'
    assert close(dmccore.wrapInto(410.0, 50.0), 50.0, 1e-9), 'wrap a full turn'

    assert dmccore.mergeSegments([(50, 140), (140, 212)]) == [(50, 212)], 'merge touching'
    assert dmccore.mergeSegments([(50, 150), (140, 212)]) == [(50, 212)], 'merge overlapping'
    assert dmccore.mergeSegments([(50, 100), (150, 212)]) == [(50, 100), (150, 212)], 'keep disjoint'
    assert dmccore.mergeSegments([(150, 212), (50, 100)]) == [(50, 100), (150, 212)], 'unsorted input'
    assert dmccore.mergeSegments([]) == [], 'empty'
    assert dmccore.mergeSegments([(np.nan, 5), (50, 100)]) == [(50, 100)], 'NaN dropped'


def test_planner_agrees_with_measured_scans():
    ds = aligned()
    if ds is None:
        return skip('no tutorial scans')
    dfs = list(ds)
    df = dfs[0]

    segments = [(float(d.A3.min()), float(d.A3.max())) for d in dfs]
    branch = min(s[0] for s in segments)
    qMin, qMax = dmccore.qRange(df.twoTheta, df.Ki)
    assert qMin < qMax, '%.4f %.4f' % (qMin, qMax)
    assert qMax <= 2 * df.Ki + 1e-9, '%.4f vs %.4f' % (qMax, 2 * df.Ki)

    refl = dmccore.reachableReflections(df.sample, df.Ki, qMin, qMax,
                                        radius=df.radius, hklMax=(3, 3, 8),
                                        a3Branch=branch)
    assert len(refl) > 0, '%d' % len(refl)
    assert all(qMin - 1e-9 <= r['q'] <= qMax + 1e-9 for r in refl), 'all within the reachable shell'
    assert all(branch <= r['A3'] < branch + 360 + 1e-9 for r in refl), 'all A3 on the branch'
    assert all(np.isfinite(r['A4']) for r in refl), 'all A4 finite'

    covered, missed, gaps = dmccore.coverage(segments, refl)
    assert len(covered) + len(missed) == len(refl), 'coverage splits the whole set'
    assert gaps == [], 'gaps %s' % (gaps,)
    assert len(covered) > 0, '%d covered' % len(covered)

    # The reflections used to fix the UB were necessarily measured.
    byHKL = dict(((r['H'], r['K'], r['L']), r) for r in refl)
    for hkl in [(1, 1, 0), (0, 0, 6)]:
        r = byHKL.get(hkl)
        assert r is not None, '%s is reachable' % (hkl,)
        inScan = any(lo <= r['A3'] <= hi for lo, hi in segments)
        assert inScan, '%s: A3 = %.2f, segments %s' % (hkl, r['A3'], segments)

    # Independent of the planner: the UB itself must put intensity at (1 1 0).
    pos, I, err = ds.cut1D([1.0, 1.0, -0.30], [1.0, 1.0, 0.30], rlu=True,
                           stepSize=0.02, width=0.1, widthZ=0.1, optimize=False)
    good = np.isfinite(I)
    assert good.sum() > 0, 'the cut has intensity'
    L = pos[2]
    peak = L[np.nanargmax(np.where(good, I, np.nan))]
    assert abs(peak) < 0.06, 'peak at L = %+.3f' % peak


def test_swept_region_agrees_with_the_converter():
    """The shaded band must agree with the converter it was derived from."""
    ds = aligned()
    if ds is None:
        return skip('no tutorial scans')
    from matplotlib.path import Path
    df = ds[0]
    Ki, radius = df.Ki, df.radius
    qMin, qMax = dmccore.qRange(df.twoTheta, Ki)

    # the analytic Bragg angle must match the converter
    worst = 0.0
    for q in [0.2, 0.5, 1.0, 1.7, 2.4, 2.55]:
        A3, A4, Z = TasUBlibDEG.converterToA3A4Z(q, 0.0, 0.0, Ki, Ki,
                                                 A4Sign=-1, radius=radius)
        worst = max(worst, abs(float(A3) - float(dmccore.braggA3(q, Ki))))
    # 1e-7 deg is far below any instrument resolution; the residual is
    # float round-off in the converter's matrix inversion
    assert worst < 1e-7, 'max %.2e' % worst

    # the shaded polygon must contain exactly the points the converter says
    lo, hi = 60.0, 110.0
    x, y = dmccore.sweptRegion(qMin, qMax, Ki, lo, hi)
    assert x.size > 100 and y.size == x.size, '%d vertices' % x.size
    path = Path(np.column_stack([x, y]))
    rng = np.random.default_rng(7)
    tested = inside = 0
    disagree = []
    while tested < 600:
        px, py = rng.uniform(-qMax, qMax, 2)
        q = np.hypot(px, py)
        if q < qMin * 1.05 or q > qMax * 0.95:
            continue          # skip the shell edges, where the boundary is
        tested += 1
        A3, A4, Z = TasUBlibDEG.converterToA3A4Z(px, py, 0.0, Ki, Ki,
                                                 A4Sign=-1, radius=radius)
        wrapped = float(dmccore.wrapInto(A3, lo))
        byConverter = lo <= wrapped <= hi
        byPolygon = bool(path.contains_point((px, py)))
        if byConverter:
            inside += 1
        if byConverter != byPolygon:
            disagree.append((px, py, wrapped, byPolygon))
    assert inside > 20, '%d of %d' % (inside, tested)
    assert not disagree, '%d of %d disagree, e.g. %s' % (len(disagree), tested, disagree[:2])

    # a full turn is the whole annulus
    x, y = dmccore.sweptRegion(qMin, qMax, Ki, 0.0, 360.0)
    path = Path(np.column_stack([x, y]))
    mid = 0.5 * (qMin + qMax)
    # offset by half a step: the full-turn polygon's seam is at theta = 0 and
    # contains_point is ambiguous exactly on a boundary
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False) + np.pi / 24
    onRing = [path.contains_point((mid * np.cos(t), mid * np.sin(t))) for t in angles]
    assert all(onRing), '%d of 24 points inside' % sum(onRing)
    assert not path.contains_point((0.0, 0.0)), 'the annulus has a hole'

    # a zero-width range sweeps nothing
    x, y = dmccore.sweptRegion(qMin, qMax, Ki, 90.0, 90.0)
    assert x.size == 0, 'a zero-width range sweeps nothing'

    # widening the range can only add area
    areas = []
    for width in [20.0, 60.0, 150.0]:
        x, y = dmccore.sweptRegion(qMin, qMax, Ki, 40.0, 40.0 + width)
        areas.append(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    assert areas[0] < areas[1] < areas[2], str([round(a, 3) for a in areas])


def test_measurement_plan_points_timing_loops_and_script():
    """The measurement plan: points, timing, loop structure, script text."""
    r = dmccore.newRegion(50, 140, 0.3, 11000, 'A')
    assert dmccore.newRegion(140, 50)['a3Start'] == 50.0, 'region normalises the ends'
    # a real DMC scan: 50..140 in 0.3 deg steps was 301 points
    assert dmccore.regionPoints(r) == 301, '%d' % dmccore.regionPoints(r)
    assert dmccore.regionPoints(dmccore.newRegion(0, 10, 0.0)) == 0, 'a zero step gives no points'
    # 301 points at 11000 monitor and 300/s is close to the 11170 s really taken
    t = dmccore.regionTime(r, 300.0)
    assert abs(t - 11170.0) / 11170.0 < 0.02, '%.0f s vs 11170 s' % t

    assert dmccore.parseValues('1.5, 5, 10') == [1.5, 5.0, 10.0], 'parse a comma list'
    assert dmccore.parseValues('1.5 5 10') == [1.5, 5.0, 10.0], 'parse a space list'
    assert dmccore.parseValues('') == [], 'parse empty'
    try:
        dmccore.parseValues('1, two')
        rejected = False
    except ValueError:
        rejected = True
    assert rejected, 'reject a non-number: was accepted'

    regions = [dmccore.newRegion(50, 140, 0.3, 11000, 'A'),
               dmccore.newRegion(140, 212, 0.3, 11000, 'B')]

    # no conditions: measure once, and set nothing
    steps = dmccore.buildSteps(regions)
    kinds = [x['kind'] for x in steps]
    assert kinds == ['scan', 'scan'], str(kinds)

    # temperatures: environment first, then settle, then the scans
    steps = dmccore.buildSteps(regions, temperatures=[1.5, 5.0], settle=300.0)
    kinds = [x['kind'] for x in steps]
    assert kinds[:4] == ['comment', 'setTemperature', 'sleep', 'scan'], str(kinds[:4])
    assert sum(1 for x in steps if x['kind'] == 'setTemperature') == 2, 'every temperature is visited'
    assert sum(1 for x in steps if x['kind'] == 'scan') == 4, 'every region is scanned at every temperature'
    assert sum(1 for x in steps if x['kind'] == 'sleep') == 2, 'the settle sleep is used'
    assert not any(x['kind'] == 'sleep' for x in dmccore.buildSteps(regions, temperatures=[1.5], settle=0.0)), \
        'no sleep when settle is zero'

    # a scan must never precede the setpoint it belongs to
    firstScan = kinds.index('scan')
    assert 'setTemperature' in kinds[:firstScan], 'nothing is counted before the cryostat is set'

    # both loops: every combination
    steps = dmccore.buildSteps(regions, temperatures=[1.5, 5.0],
                               fields=[0.0, 1.0, 2.0], settle=60.0)
    assert sum(1 for x in steps if x['kind'] == 'scan') == 2 * 3 * 2, '%d' % sum(1 for x in steps if x['kind'] == 'scan')
    assert sum(1 for x in steps if x['kind'] == 'setField') == 6, 'a field setpoint appears per combination'

    # the two orders hold the same scans but in a different sequence
    outer = dmccore.buildSteps(regions, temperatures=[1.5, 5.0], settle=60.0,
                               conditionsOuter=True)
    inner = dmccore.buildSteps(regions, temperatures=[1.5, 5.0], settle=60.0,
                               conditionsOuter=False)
    assert sum(1 for x in outer if x['kind'] == 'scan') == sum(1 for x in inner if x['kind'] == 'scan'), \
        'both orders run the same number of scans'
    assert sum(1 for x in outer if x['kind'] == 'setTemperature') == 2, \
        'condition-outer sets the temperature once per condition'
    assert sum(1 for x in inner if x['kind'] == 'setTemperature') == 4, \
        'region-outer sets it once per region and condition'

    # sleep after each scan
    steps = dmccore.buildSteps(regions, sleepAfterScan=30.0)
    assert sum(1 for x in steps if x['kind'] == 'sleep') == 2, 'sleep after scan is added per scan'
    assert abs(dmccore.totalTime(steps, 300.0)
               - (dmccore.regionTime(regions[0], 300.0)
                  + dmccore.regionTime(regions[1], 300.0) + 60.0)) < 1e-6, 'the sleep total is counted in the estimate'

    # script rendering
    steps = dmccore.buildSteps(regions, temperatures=[1.5], settle=300.0)
    lines = dmccore.formatScript(steps)
    text = '\n'.join(lines)
    assert 'CHECK THE COMMAND SYNTAX' in text, 'the script warns about the syntax'
    assert 'drive te 1.5' in text, text[:200]
    assert 'wait 300' in text, 'the script waits'
    assert 'scan a3 50 140 0.3 11000' in text, text[:300]
    assert len([l for l in lines if l and not l.startswith('#')]) == len(steps) - 1, \
        '%d lines for %d steps' % (len(lines), len(steps))

    custom = dmccore.formatScript(
        steps, {'scan': 'cscan a3 {start:g} {stop:g} {step:g} mn {preset:g}'},
        header=False)
    assert any('cscan a3 50 140 0.3 mn 11000' in l for l in custom), str(custom[:4])
    bad = dmccore.formatScript(steps, {'scan': '{nosuchfield}'}, header=False)
    assert any('could not render' in l for l in bad), str(bad[:4])

    # durations
    assert dmccore.formatDuration(45) == '45 s', 'seconds'
    assert dmccore.formatDuration(600) == '10 min', 'minutes'
    assert dmccore.formatDuration(3600 + 15 * 60) == '1 h 15 min', 'hours'
    assert dmccore.formatDuration(30 * 3600).startswith('1 d'), 'days'
    assert dmccore.formatDuration(float('nan')) == 'unknown', 'not a number'


def test_timeline_accounts_for_ramps_and_counting():
    """The timeline must account for ramping, and separate counting from moving."""
    regions = [dmccore.newRegion(50, 140, 0.3, 11000, 'A')]
    steps = dmccore.buildSteps(regions, temperatures=[1.5, 10.0], settle=600.0)
    legs, total = dmccore.timeline(steps, tRate=1.0)

    assert len(legs) > 0, '%d' % len(legs)
    assert all(abs(legs[i]['t1'] - legs[i + 1]['t0']) < 1e-9 for i in range(len(legs) - 1)), 'legs are contiguous'
    assert abs(legs[0]['t0']) < 1e-9, 'legs start at zero'
    assert abs(total - legs[-1]['t1']) < 1e-9, 'the total is the last leg end'
    assert all(l['t1'] > l['t0'] for l in legs), 'every leg has a positive duration'
    kinds = set(l['kind'] for l in legs)
    assert kinds <= set(['drive', 'wait', 'count']), str(kinds)

    # ramping 1.5 -> 10 K at 1 K/min is 8.5 minutes, and must be in the total
    drives = [l for l in legs if l['kind'] == 'drive']
    assert len(drives) == 1, '%d drive legs' % len(drives)
    assert abs((drives[0]['t1'] - drives[0]['t0']) - 8.5 * 60.0) < 1e-6, '%.1f s' % (drives[0]['t1'] - drives[0]['t0'])
    assert abs(drives[0]['T0'] - 1.5) < 1e-9 and abs(drives[0]['T1'] - 10.0) < 1e-9, 'the ramp moves the temperature'

    # the timeline total must exceed the counting-only estimate by the ramp
    scanOnly = dmccore.totalTime(steps)
    assert total > scanOnly, '%.0f vs %.0f' % (total, scanOnly)
    assert abs((total - scanOnly) - 8.5 * 60.0) < 1e-6, '%.1f s' % (total - scanOnly)

    # a faster ramp costs less
    _, fast = dmccore.timeline(steps, tRate=10.0)
    assert fast < total, '%.0f < %.0f' % (fast, total)

    # the first temperature is the starting point, so there is no ramp to base
    legsA, _ = dmccore.timeline(steps)
    assert legsA[0]['kind'] != 'drive', legsA[0]['kind']

    # counting fraction
    share = dmccore.countingFraction(legs)
    assert 0.0 < share < 1.0, '%.3f' % share
    counting = sum(l['t1'] - l['t0'] for l in legs if l['kind'] == 'count')
    assert abs(share - counting / total) < 1e-12, 'counting fraction matches the legs'
    assert dmccore.countingFraction([]) == 0.0, 'an empty plan counts nothing'

    # fields ramp too
    steps = dmccore.buildSteps(regions, fields=[0.0, 2.0], settle=0.0)
    legs, _ = dmccore.timeline(steps, bStart=0.0, bRate=0.5)
    drives = [l for l in legs if l['kind'] == 'drive']
    assert len(drives) == 1, '%d' % len(drives)
    assert abs((drives[0]['t1'] - drives[0]['t0']) - 4.0 * 60.0) < 1e-6, '%.1f s' % (drives[0]['t1'] - drives[0]['t0'])

    # the script header quotes whatever total it is given
    lines = dmccore.formatScript(steps, totalSeconds=7200.0)
    assert any('2 h 00 min' in l for l in lines), str(lines[:3])


def test_peak_directions_are_an_orthonormal_triad():
    """The refinement triad must be orthonormal, whatever Q it is built at."""
    for q in ([1.0, 0, 0], [1.0, 1.0, 0.2], [-1.4, 1.0, -0.005], [0, 0, 1.0]):
        r, t, v = dmccore.peakDirections(q)
        M = np.array([r, t, v])
        assert np.allclose(M.dot(M.T), np.eye(3), atol=1e-9), str(M.dot(M.T))
        if np.linalg.norm(q[:2]) > 1e-6:
            assert np.allclose(r, np.asarray(q, float) / np.linalg.norm(q)), '%s radial points along Q' % (q,)
            assert abs(t[2]) < 1e-9, '%g' % t[2]
    assert np.allclose(np.array(dmccore.peakDirections([0, 0, 0])), np.eye(3)), 'a zero Q still gives a triad'


def test_centre_of_cut_gaussian_and_flat_top():
    """Gaussian for a peak, edge midpoint for a flat top."""
    x = np.linspace(-0.2, 0.2, 81)

    peak = 1.0 + 20.0 * np.exp(-(x - 0.03) ** 2 / (2 * 0.02 ** 2))
    got = dmccore.centreOfCut(x, peak)
    assert got is not None, 'a Gaussian centre is found'
    assert abs(got[0] - 0.03) < 2e-3, '%.4f' % got[0]
    assert abs(got[1] - 0.02) < 5e-3, '%.4f' % got[1]

    # a trapezoid: flat across the top, sloping sides -- what the vertical
    # direction actually looks like, since the detector height sets it
    top = (np.abs(x - 0.04) < 0.06).astype(float)
    ramp = np.clip((0.10 - np.abs(x - 0.04)) / 0.04, 0, 1)
    flat = 1.0 + 20.0 * np.minimum(1.0, np.maximum(top, ramp))
    got = dmccore.centreOfCut(x, flat, flatTop=True)
    assert got is not None, 'a flat top centre is found'
    assert abs(got[0] - 0.04) < 5e-3, '%.4f' % got[0]
    # the same profile through the Gaussian path is worse, which is the point
    viaGauss = dmccore.centreOfCut(x, flat, flatTop=False)
    if viaGauss:
        assert abs(got[0] - 0.04) <= abs(viaGauss[0] - 0.04) + 1e-9, 'flat %.4f vs gauss %.4f' % (got[0], viaGauss[0])

    assert dmccore.centreOfCut(x, peak)[4] == 'gauss', str(dmccore.centreOfCut(x, peak)[4])
    assert dmccore.centreOfCut(x, flat, flatTop=True)[4] == 'flatTop', str(dmccore.centreOfCut(x, flat, flatTop=True)[4])

    assert dmccore.centreOfCut(x, np.ones_like(x)) is None, 'flat noise gives nothing'
    assert dmccore.centreOfCut(np.array([0.0, 1.0]), np.array([1.0, 2.0])) is None, 'too few points give nothing'
    assert dmccore.centreOfCut(x, np.full_like(x, np.nan)) is None, 'all-NaN gives nothing'


def test_half_height_edges_of_a_box():
    x = np.linspace(-1, 1, 201)
    y = 1.0 + 10.0 * (np.abs(x) < 0.5)
    e = dmccore.halfHeightEdges(x, y, 1.0, 11.0)
    assert e is not None, 'edges found'
    assert abs(e[0] + 0.5) < 0.02, '%.3f' % e[0]
    assert abs(e[1] - 0.5) < 0.02, '%.3f' % e[1]
    assert abs(0.5 * (e[0] + e[1])) < 0.02, 'midpoint is the centre'
    assert dmccore.halfHeightEdges(x, np.ones_like(x), 1.0, 100.0) is None, 'nothing above half height gives none'


def test_refine_peak_on_a_synthetic_peak():
    """refinePeak against a cutter with a known answer -- no data needed."""
    truth = np.array([1.2, 0.7, 0.05])

    def cutter(p1, p2):
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        n = 121
        t = np.linspace(0, 1, n)
        pos = p1.reshape(3, 1) + (p2 - p1).reshape(3, 1) * t.reshape(1, -1)
        d = np.linalg.norm(pos - truth.reshape(3, 1), axis=0)
        I = 1.0 + 50.0 * np.exp(-d ** 2 / (2 * 0.01 ** 2))
        return pos, I, np.sqrt(I)

    out = dmccore.refinePeak(None, truth + np.array([0.03, -0.02, 0.01]),
                             span=0.15, cutter=cutter)
    assert out['ok'], 'it converged'
    assert np.linalg.norm(out['q'] - truth) < 5e-3, 'off by %.4f' % np.linalg.norm(out['q'] - truth)
    assert len(out['used']) == 3, str(out['used'])
    # the profiles have to survive, or they cannot be looked at afterwards
    for name in dmccore.DIRECTION_NAMES:
        cut = out['cuts'][name]
        assert 'offsets' in cut and 'intensity' in cut \
            and len(cut['offsets']) == len(cut['intensity']) \
            and len(cut['offsets']) > 10, str(sorted(cut))
        assert cut.get('method') in ('gauss', 'flatTop', 'centroid'), str(cut.get('method'))
    assert out['cuts']['vertical']['method'] == 'flatTop', out['cuts']['vertical']['method']

    # a cutter with no peak at all must not move anything
    def flat(p1, p2):
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        t = np.linspace(0, 1, 121)
        pos = p1.reshape(3, 1) + (p2 - p1).reshape(3, 1) * t.reshape(1, -1)
        return pos, np.ones(121), np.ones(121)

    start = np.array([1.0, 1.0, 0.0])
    out = dmccore.refinePeak(None, start, cutter=flat)
    assert not out['ok'] and np.allclose(out['q'], start), str(out['q'])
    assert all('error' in c for c in out['cuts'].values()), 'and says so'



class _Plane(object):
    """A stand-in for a Sample: calculateHKLToQxQyQz from a table, every other hkl far out of the plane."""

    def __init__(self, table):
        self.table = table

    def calculateHKLToQxQyQz(self, H, K, L):
        return np.asarray(self.table.get((H, K, L), (0.0, 0.0, 100.0)), dtype=float)


def _scattered(Ki, gamma, z, radius=0.8):
    """Q (A3 = 0) of the beam scattered to the in-plane angle gamma (deg) and to the height z (m) on the cylinder of
    radius `radius`, as seen from the centre: k_f = Ki (sin gamma cos nu, cos gamma cos nu, sin nu), tan nu = z / R."""
    nu, g = np.arctan2(z, radius), np.deg2rad(gamma)
    return np.array([Ki * np.sin(g) * np.cos(nu), Ki * np.cos(g) * np.cos(nu) - Ki, Ki * np.sin(nu)])


def test_the_planner_keeps_what_reaches_the_detector_by_its_in_plane_angle():
    """Ported from DMC to ZEBRA's DMC code: the planner kept a reflection when its |Q| was
    inside the shell of the detector's 2theta range. The detector covers a range of the in-plane angle A4 (cos 2theta =
    cos A4 cos nu): out of the plane a reflection just outside that range has its 2theta inside it, and was listed
    though it misses the detector. Hand-made positions on a detector from 10 to 120 deg, 0.095 m up (nu = 6.8 deg)."""
    Ki, radius = 2.0, 0.8
    qMin, qMax = dmccore.qRange(np.array([-10.0, -120.0]), Ki)
    gammas = {(1, 0, 0): 9.5, (0, 1, 0): 120.15, (1, 1, 0): 60.0, (2, 0, 0): 10.5, (0, 2, 0): 119.5}
    sample = _Plane(dict((hkl, _scattered(Ki, gamma, 0.095, radius)) for hkl, gamma in gammas.items()))
    for hkl in ((1, 0, 0), (0, 1, 0)):          # off the detector, and yet 2theta inside its range
        assert qMin < np.linalg.norm(sample.calculateHKLToQxQyQz(*hkl)) < qMax, hkl
    refl = dmccore.reachableReflections(sample, Ki, qMin, qMax, radius=radius, hklMax=(2, 2, 0))
    assert sorted((r['H'], r['K'], r['L']) for r in refl) == [(0, 2, 0), (1, 1, 0), (2, 0, 0)], refl
    for r in refl:
        assert abs(abs(r['A4']) - gammas[(r['H'], r['K'], r['L'])]) < 1e-6, r       # the converter gives A4 a sign


def test_the_planner_sees_the_detector_from_where_the_sample_is():
    """Ported from DMC to ZEBRA's DMC code: the heights the detector covers were taken as
    +-0.1024 m about the centre, but a sample at the height h sees them from h: from -0.1024 - h to 0.1024 - h.
    Hand-made positions at A4 = 60 deg, 0.095 m up, 0.095 m down and 0.090 m up as seen from the centre (all on the
    detector from there)."""
    Ki, radius = 2.0, 0.8
    qMin, qMax = dmccore.qRange(np.array([-10.0, -120.0]), Ki)
    sample = _Plane(dict((hkl, _scattered(Ki, 60.0, z, radius)) for hkl, z in
                         (((1, 0, 0), 0.095), ((0, 1, 0), -0.095), ((1, 1, 0), 0.090))))

    def kept(height):
        return sorted((r['H'], r['K'], r['L']) for r in dmccore.reachableReflections(
            sample, Ki, qMin, qMax, radius=radius, hklMax=(1, 1, 0), height=height))
    assert kept(0.0) == [(0, 1, 0), (1, 0, 0), (1, 1, 0)]
    assert kept(0.010) == [(0, 1, 0), (1, 1, 0)]        # 0.095 + 0.010 is above the top at 0.1024
    assert kept(-0.010) == [(1, 0, 0), (1, 1, 0)]       # -0.095 - 0.010 is below the bottom
