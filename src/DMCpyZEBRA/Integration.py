# SPDX-License-Identifier: MPL-2.0
"""Integrated intensities of single-crystal reflections, from a UB alone.

With an orientation every number `DataSet.boxIntegration` asks for by hand can
be predicted: the A3 at which a reflection crosses the Ewald sphere, the pixel
it lands in, and how far it extends in both. So integration takes a list of
hkl and nothing else:

    predict  ->  cut the window out of the scan  ->  sum  ->  background  ->  Lorentz

Conventions are those of DMCpy.UB: q = k_f - k_i, the vertical and rotation
axis is z, Q_sample = R(A3) q_lab, Q = UB hkl in 1/AA.

The measured quantity is the same for every method,

    I = sum over steps and pixels of  dA3 * C / (eps * m)   -   background

with C the counts, eps the detector normalization, m the monitor of the step
and dA3 the width of the step in radians; masked pixels, and pixels with no
normalization, are left out. For a reflection of total weight S in Q
(S = integral of the scattering density over d3Q) this is I = S L / k, L being
`lorentzFactor`. The methods differ in the region and in the background:

    box        a window in (A3, 2theta, z); background linear in A3, from the
               two ends of the A3 window
    ellipsoid  an ellipsoid in Q; background from the shell around it
    profile    the rocking curve of the box, fitted with a Gaussian on a line
    intArea    the same fit, used for its background only: the rocking curve
               is integrated numerically and the fitted line is subtracted
               (the 'int_area' of pyzebra; 'profile' is its 'fit_area')
    adaptive   the box, with the A3 window of each reflection as wide as its
               rocking curve is: four times the width that the reflections
               strong enough to be fitted have, about the fitted centre or,
               for a reflection too weak for that, the predicted one. The
               window of the box is sized for the widest peak the radii
               allow, and what it holds beyond the peak is noise. Where no
               reflection of the files integrated together is located, every
               one takes the full box (also where a reference gives a
               window); on ZEBRA the results say so (noneLocated).

The limits are not chosen reflection by reflection from its own counts, as
Lehmann and Larsen (1974) do by minimising sigma(I)/I: on a forward model with
Poisson noise that gave weak reflections 17 % low and absent ones 2.3 sigma
above zero, the limits following the noise.

Where the free fit of 'profile' and 'intArea' finds no peak -- a reflection
that is absent or too weak to locate -- the fit is repeated with the centre at
the predicted A3 and the width of the reflections that did fit, which leaves
a linear problem with an honest error. Such results carry 'constrained'.

The size of the region is given once, in 1/AA, as the three radii of an
ellipsoid round the reflection: `radial` (in the horizontal plane, along Q),
`transverse` (in the plane, across Q: this is the one a mosaic spread fills)
and `vertical`. The box is the box round that ellipsoid.

A result is a dict:

    hkl, file, fileIndex, method
    intensity, sigma      I and its error from counting statistics, including
                          the background; nan if nothing could be measured
    lorentz, F2, sigmaF2  F2 = intensity / lorentz
    a3, gamma, nu         degrees; gamma in the plane from the direct beam,
                          nu the elevation of k_f
    step, row, column     where it was predicted
    count                 pixel-steps in the peak region that were used
    background            per pixel-step, in the units of C / (eps m)
    edgeA3                the region was cut by the range of the scan (for a
                          box: the A3 window with its two background ends)
    edgeDetector          the region was cut by the edge of the detector
    masked                fraction of the peak region masked
    onRing                name of the Al/Cu powder line at this |Q|, or ''
    neighbour             hkl of another reflection inside the region, or None
    badFit                profile, adaptive's fit and gaussian (None otherwise): the counts reject the fit, the chance
                          of a chi2 this high or higher (pValue, for dof degrees of freedom) below badFitP; also a
                          fit that failed. A flag only: the error is that of the counts, not scaled by sqrt(chi2).
                          A 'gaussian' fit with the shape held (shapeFrom neighbours or reference) keeps its pValue
                          but is flagged only where it failed (see HELD_P_FLAG)
                          With centre, width (degrees), chi2 (reduced), dof and pValue of the fit; where no fit
                          gives the number (adaptive's box, shape's sum) chi2, dof and pValue are None; adaptive
                          keeps the dof and pValue of the reflection's own fit that gave it its width as widthDof
                          and widthPValue (None where the width is that of the others or of a reference)

Errors assume C are counts. After a background subtraction on the DataFile
they are not, and sigma is then too small (the cuts, sums and volumes of
DataSet have the errors of what was counted).

(ZEBRA) On the flat panel of ZEBRA, which tilts with the arm (flatPanel, UNVERIFIED), the method is the same; what differs is
where a reflection lands and how far its region reaches on the detector (_flatGeometry, _panelPlace, _panelPredict,
_panelExtent). The windows are cut in two coordinates of the panel that take the places of the in-plane angle and the height
on DMC's cylinder: the arm's gamma plus the angle across the panel, and the height on the panel. The files have no detector
normalisation, so the counts are summed as they are (divided by flatPanel.FLAT_FIELD once there is one) and solidAngle does
nothing. Normal-beam scans only.

(ZEBRA) Two more methods, on the flat panel only, which work in the coordinates of the
scan itself, A3 in degrees, row and column, and take the region from the shape of the spot instead of from the radii:

    shape      the region is the ellipsoid u <= SHAPE_PEAK, u being the distance from the centre of the spot in units of its
               standard deviations, d^T C^-1 d = u^2 with C the covariance of the spot (tilted as the spot is); the
               background is the mean of the shell SHAPE_PEAK < u <= SHAPE_SHELL. Along A3 the region reaches at least
               SHAPE_A3_STEPS scan steps and SHAPE_A3_SIGMAS standard deviations of the spot to each side of the centre
               (`_region`): the tails of real spots reach about 4.5 widths in A3, and those of a spot narrower than the
               step lie on the steps beyond 3. The sum is divided by the share of a Gaussian spot of the covariance C it
               holds, the completeness (0.958 for a whole one within u <= 3), so that it is the whole spot. The default
               on ZEBRA. Where a strong spot sets its own region, the region follows its counting noise, and the error is
               then about 18 % too small (forward model, 200 draws); not corrected.
    gaussian   a Gaussian in the three, tilted, on a flat background, fitted to the pixel-steps with u <= SHAPE_SHELL (of
               the region, as for shape); the intensity is its volume, the error that of the fit (times sqrt(chi2) when
               chi2 > 1)

A reflection with I/sigma above SHAPE_STRONG whose shape settles (`_spotShape`: the moments of what is above the background
of the shell, the region drawn round what they give until they hold still) has its own centre and covariance. Every other
reflection takes the covariance of the strong ones that are whole and unmasked (failing those, of any strong one), and
their shift from where they were predicted, weighted by one over the square of the distance on the panel, as (gamma, nu)
of the beam: its own counts do not choose its region, so that a
weak one is not biased (the 17 % of Lehmann and Larsen above). Without a strong reflection the region is the ellipsoid of
the radii, the sum is not completed, and the result says shapeFrom 'radii'. For every method on ZEBRA a window that leaves
no background inside the scan gives no intensity and the flag noBackground ("no background: the window is wider than the
scan"), never a background of 0. For profile and intArea the line of the fit then carries the background itself, if at
least SIDE_STEPS steps lie beyond SIDE_WIDTHS fitted widths on each side of the fitted peak: the result says backgroundFrom
'fit' and backgroundSteps (left, right). With fewer, no intensity and noBackground as well.

Nothing here depends on Qt.
"""
import copy
import os
import warnings
import numpy as np

from DMCpyZEBRA import flatPanel
from DMCpyZEBRA import UB
from DMCpyZEBRA.FileStructure import checkSteps

#: Radii (1/AA) of the region round a reflection, and the outer edge of the
#: background shell in units of them.
RADIAL = 0.06
TRANSVERSE = 0.06
VERTICAL = 0.08
SHELL = 1.5

#: (ZEBRA) 'shape' and 'gaussian': the peak region and the outer edge of the background shell round it, in standard deviations
#: of the spot (the module docstring), and the I/sigma from which a reflection has a shape of its own. A 3D Gaussian has 97.1 %
#: of its weight within 3 and 99.98 % within 4.5.
SHAPE_PEAK = 3.0
SHAPE_SHELL = 4.5
SHAPE_STRONG = 20.0
#: (ZEBRA) box over shape below this, the median on the reflections strong in shape, is named in the report (`methodGap`)
BOX_SHAPE_GAP = 0.6
#: (box family) a window widened (`_widened`) by more than this on an axis, over that of the radii, is an elongated spot:
#: named in the report (`elongatedSpots`)
ELONGATED = 1.5
#: (ZEBRA) The region of 'shape' and 'gaussian' reaches at least this many A3 steps, and this many standard deviations of the
#: spot in A3, to each side of the centre (the same in DMC). The ZEBRA test files (0.4 deg steps) and two
#: fine-step scans (0.1 and 0.075 deg): I against the A3 half-width flattens at about 4.5 widths on both; DMC tutorial 12153 (0.3 deg steps, 0.17 deg
#: rms): at 2 to 2.5 steps.
SHAPE_A3_STEPS = 2.5
SHAPE_A3_SIGMAS = 4.5
#: (ZEBRA) where the shape comes from when 'gaussian' holds it and fits only intensity and background
HELD = ('neighbours', 'reference')
#: (ZEBRA) the files integrated together whose strong spots lend their shape to one another: the same wavelength within
#: this share, and the same A3 step within this share (a spot's widths in A3, row and column depend on both)
LIBRARY_WAVELENGTH, LIBRARY_STEP = 0.01, 0.1


def defaultMethod():
    """The method of `integrate` when none is given: 'intArea' on DMC, 'shape' on the flat panel of ZEBRA."""
    return 'intArea' if flatPanel.CYLINDER else 'shape'

#: (ZEBRA) the vertical radius by default on the flat panel, 1/AA. The strong spots of the scans tried are 5 to 6.5 rows rms
#: high, about 0.08 1/AA, and three of that hold them; across and along they are as narrow as DMC's radii allow for.
PANEL_VERTICAL = 0.24

#: (ZEBRA) the search for the peak round every prediction: A3 (degrees) and pixels either way, and the I/sigma a peak needs.
#: The window holds tens of regions the size of a spot, and the largest excursion of the noise among them is about 3 sigma:
#: 5 keeps an absent reflection from being integrated on its noise.
SEARCH_A3 = 1.5
SEARCH_PIXELS = 15
SEARCH_SIGNIFICANCE = 5.0
#: (DMC) pixels either way of the search: the strong spots of the tutorial pair sit up to 17 columns off their predictions
SEARCH_PIXELS_DMC = 25

#: Where a reflection is integrated: the UB is not always perfect, so the centre of the peak is integrated, not the
#: prediction (one way on both instruments, `_locate`). The peaks
#: the search finds with I/sigma above LOCATE_STRONG, each nearer its own reflection than any other, refit the UB when there
#: are LOCATE_LEAST of them (else three give their median offset, and fewer leave the prediction); every other reflection is
#: looked for within LOCATE_A3 degrees and LOCATE_PIXELS pixels of where that puts it, and integrated there if not found.
LOCATE_STRONG = 10.0
LOCATE_LEAST = 4
LOCATE_A3 = 0.5
LOCATE_PIXELS = 6
#: A peak found within the region of the radii round where it was looked for is this reflection's also when another
#: predicted one is nearer, by at most this factor (two spots closer than their widths have one maximum between them,
#: about as near the one as the other); further off it is the other's (DMC tutorial 12105: a satellite took the spot of
#: its neighbour 0.17 in l away, 2.2 times as near that one)
LOCATE_SHARED = 1.5
#: The centre found by that second search may lie beyond its window by LOCATE_SCATTER times the rms distance (along A3,
#: rows, columns) of the strong spots from where the rule puts them: how far off the rule is (ZEBRA: the
#: strong spots a width either side of the refit, the weak ones as far); with spots where the rule puts them, within it
#: (DMC tutorial 12105: a centroid allowed a width beyond the window, degrees at low |Q|, drifted 1.5 degrees away)
LOCATE_SCATTER = 2.0

#: The background of the detector (`_detectorBackground`): a pixel takes it only from at least MAP_FRAMES frames free of
#: reflections; with fewer, the local background of each method alone is used there. The map is subtracted in every frame
#: of the pixel alike, so its own error is counted once per pixel (`_Cut.mapVariance`), and it is the scatter of the
#: map's noise from pixel to pixel that the local background then sees: with 20 frames that is at most 1/sqrt(20), a
#: quarter of that of one frame.
MAP_FRAMES = 20
#: Counts with a Poisson probability below MAP_TAIL at the pixel's level are left out of it: peaks that are not predicted.
#: Small enough that on a background of 0.05 counts nothing but such peaks is left out (a count of 4 there), so that the
#: level is not pulled down.
MAP_TAIL = 1e-6
#: Peaks that no window predicts are found as patches the size of a spot whose counts exceed the map beyond chance (the
#: Poisson tail below MAP_CHANCE over the number of patches tested in the scan); they are left out and the map is made
#: again: made once, then again at most MAP_ROUNDS more times, so at most MAP_ROUNDS + 1 makings (on DMC such peaks
#: crossing the pixels of a reflection in other frames raised its map by 5 %).
MAP_ROUNDS = 5
#: the chance, in a scan without such a peak, that a patch is taken for one
MAP_CHANCE = 0.1


def defaultRadii():
    """(radial, transverse, vertical) by default, 1/AA: DMC's, on the flat panel of ZEBRA with the vertical PANEL_VERTICAL."""
    return (RADIAL, TRANSVERSE, VERTICAL if flatPanel.CYLINDER else PANEL_VERTICAL)

#: Width of each of the two background ends of the A3 window of a box, as a
#: fraction of the half width of the peak part.
BACKGROUND = 0.5

#: Reduced chi2 above which a profile fit does not lend its width to the others (`located`): no longer the badFit flag,
#: which is BAD_FIT_P. On a strong reflection the counting errors are so small that a rocking curve which departs from a
#: Gaussian by a few per cent of its height is far above it (chi2 goes as I / sigma).
CHI2_LIMIT = 10.0

#: A fit whose chi2 is this unlikely or less for its degrees of freedom (its pValue) is flagged badFit (Poisson sigma
#: for all); its error is not scaled up. As cclFit.BAD_FIT_P on the point detector.
BAD_FIT_P = 1e-3

#: A 'gaussian' fit with the shape held is not flagged badFit by its pValue (by the limit set before the measurement,
#: 0.3 %): on the nulls of the test sets 2 of 151 held fits had p below 0.001, 1.32 % (95 % interval
#: 0.16 to 4.7 %) against the 0.1 % the counting errors give. They are 2D fits with 10^4 to 4·10^4 degrees of freedom,
#: where p < 0.001 is a reduced chi2 of 1.022 to 1.044: a few per cent of shape or background mismatch. Their pValue is kept.
HELD_P_FLAG = False

#: Two predicted reflections closer than this in Q (1/AA) are the same reflection: an asked satellite with its indices
#: rounded (0.333 for 1/3) and the G + k of the propagation vector, 1e-4 1/AA apart on DMC, were
#: each other's neighbour, and narrow drew the window in against the reflection itself.
SAME_Q = 1e-3

#: The split-peak rule (`splitPeaks`: the second maximum is added, and flagged). A second maximum where another
#: reflection is predicted (the satellites of CsCuCl3) is that reflection, and stays apart. One that no prediction
#: explains, a split spot or a second grain alike, is added to the reflection, flagged (secondMaximum) with its share and
#: offset; but where any reflection is predicted within SPLIT_REACH it is flagged only (a neighbour whose place the UB
#: gives wrong by more than SPLIT_MATCH would otherwise be added). On by default, after the checks on CsCuCl3 and on
#: ZEBRA. Distances are u, in the covariance of a spot from the strong spots of the scan (never the reflection's own: the
#: moments of a split spot are of both parts).
SPLIT_PEAKS = True
#: two maxima at least this far apart: two equal Gaussians closer than 2 widths have one maximum
SPLIT_LEAST = 2.0
#: the counts are smoothed with this share of the widths of a spot before the maxima are looked for. Two equal Gaussians
#: 3 widths apart dip to 0.64 of the maximum between them; smoothed with half the widths, 0.95 (measured on the test scan)
SPLIT_SMOOTH = 0.25
#: how far round the reflection the two maxima are looked for, and the distance within which a predicted reflection is
#: near (secondMaxima['near']) and forbids adding the second maximum
SPLIT_REACH = 8.0
#: the second maximum is a predicted reflection where its displacement from the first is that of the two predictions
#: (either way round) within this many standard deviations of the spot along each axis
SPLIT_MATCH = 2.0
#: between the two the smoothed counts above the background drop below this share of the smaller maximum (two equal
#: Gaussians: 0.88 at 2.5 widths apart, 0.64 at 3, 0.27 at 4, before smoothing), and by SPLIT_DIP_SIGMAS of their
#: counting error at the least
SPLIT_DIP = 0.9
SPLIT_DIP_SIGMAS = 3.0
#: the weaker at least this share of the stronger (to be set from the check tables, down to 0.05)
SPLIT_RATIO = 0.2
#: strong spots needed in the scan for the covariance of a spot; with fewer the rule is not tried (splitTested False)
SPLIT_SPOTS = 3
#: each of the two maxima is a spot only where its smoothed counts at its pixel fall, along A3 to each side within
#: SPLIT_REACH widths of it (as far as the scan goes), by at least this share of its height above the background; a powder
#: line, the same in every frame, never does (in a DMC series a line that the background of the detector did not take
#: away was added to a strong reflection, several times its value)
SPLIT_FALL = 0.5


def _pValue(chi2, dof):
    """The chance of a chi2 this high or higher (chi2 reduced, for dof degrees of freedom); None without a fit."""
    if chi2 is None or not np.isfinite(chi2) or dof < 1:
        return None
    from scipy.stats import chi2 as distribution
    return float(distribution.sf(chi2 * dof, dof))

#: Share of a peak that may fall on masked pixel-steps before the measurement
#: is treated like one cut by the scan or by the detector.
MASKED_LIMIT = 0.02

#: (ZEBRA) 'profile' and 'intArea' with the window wider than the scan: the
#: fitted line carries the background when at least SIDE_STEPS steps lie
#: beyond SIDE_WIDTHS fitted widths on each side of the fitted peak.
SIDE_STEPS = 3
SIDE_WIDTHS = 2.0


def lorentzFactor(gamma, nu):
    """L = 1 / (|sin gamma| cos nu) for a rotation about the vertical axis.

    A point of reciprocal space moves through the Ewald sphere at
    k sin gamma cos nu per radian of A3, so a reflection of weight S in Q
    gives an integrated intensity S L / k.

    Args:

        - gamma (float): angle in the plane from the direct beam, degrees
        - nu (float): elevation of k_f, degrees

    Returns:

        - L (float): the Lorentz factor
    """
    gamma, nu = np.deg2rad(gamma), np.deg2rad(nu)
    return 1.0 / (np.abs(np.sin(gamma)) * np.cos(nu))


# ---------------------------------------------------------------------------
# Where a reflection is
# ---------------------------------------------------------------------------

def _efficiency(df, shape, solidAngle):
    """The detector normalization, per pixel. The vanadium it comes from
    scatters isotropically, so it is the efficiency TIMES the solid angle of
    the pixel, and dividing by it takes the solid angle out as well. A sum
    over pixels wants it back: with solidAngle the pixel's own, cos^3(nu) on a
    cylinder relative to a pixel in the plane, is divided out of the
    normalization here."""
    if not flatPanel.CYLINDER:
        return flatPanel.efficiency(shape)      # (ZEBRA) no normalisation in the files, and so no solid angle to put back
    flatPanel.onlyForCylinder('the integration of reflections')
    efficiency = np.asarray(df.normalization, dtype=float).reshape(shape)
    if not solidAngle:
        return efficiency
    position = np.asarray(df.pixelPosition, dtype=float).reshape((3,) + tuple(shape))
    cosNu = np.hypot(position[0], position[1]) / np.linalg.norm(position, axis=0)
    return efficiency / cosNu ** 3


def _scanData(df, solidAngle):
    """Counts, monitor, efficiency and mask of a scan, as `_Cut` takes them."""
    counts = np.asarray(df.counts)
    checkSteps(df, counts)
    return {'counts': counts, 'monitor': np.asarray(df.monitor, dtype=float).reshape(-1),
            'normalization': _efficiency(df, counts.shape[-2:], solidAngle),
            'mask': np.asarray(df.mask, dtype=bool).reshape(counts.shape)}


def _maskedFrames(df, n):
    """Which of the n frames are masked: frameMask where a DataFile has one, else the frames of which every pixel is
    masked in df.mask (DMCpy)."""
    frames = getattr(df, 'frameMask', None)
    if frames is not None:
        frames = np.asarray(frames, dtype=bool).reshape(-1)
        return frames if len(frames) == n else np.zeros(n, dtype=bool)
    mask = np.asarray(getattr(df, 'mask', False), dtype=bool)
    if mask.ndim == 0 or mask.shape[0] != n:
        return np.zeros(n, dtype=bool)
    return mask.reshape(n, -1).all(axis=1)


#: (ZEBRA) degrees: chi within this of 0 or 180 puts the phi axis on the vertical; a phi or chi that moves less is at rest
BISECTING_TOLERANCE = 0.05


def _cradle(degrees, axis):
    """The rotations of the Eulerian cradle as DataFile.calculateRotationMatrix has them (Busing and Levy, as pyzebra)."""
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    if axis == 'phi':
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


#: (ZEBRA) a scan about the vertical axis takes the path of normal beam; set False only to check the path of a tilted axis
#: against it
_VERTICAL_SHORTCUT = True


def _axisFrame(df, ub):
    """(ZEBRA) A bisecting scan as the normal-beam scan it is. The file's own mapping is UB^-1 Phi(phi) Chi(chi) R(A3) q,
    A3 = -omega (DataFile). The UB_eff, A3_eff of every frame and the frame M returned give the same hkl as
    UB_eff^-1 R(A3_eff) M q, M None standing for the identity.

    - About the vertical axis (bisecting on the 2D detector): an omega-scan at rest
      in chi and phi, UB_eff = (Phi Chi)^T UB and A3_eff = A3; at chi 180 (or 0) the phi axis is the vertical one,
      Phi(phi) Chi(180) = Chi(180) R(phi): UB_eff = Chi(180)^T UB and A3_eff = A3 + phi (A3 - phi at chi 0), omega and phi
      moving or not.
    - About a tilted axis: a phi-scan at another chi, omega at rest. In the
      frame q' = M q, M = Chi(chi) R(A3), the crystal turns about z' as in normal beam: UB_eff = UB, A3_eff = -phi, under a
      beam M k_i that is not horizontal. The axis in the laboratory is M^T z.
    - Refused with the axes named: chi moving, and omega and phi both moving about a tilted axis.

    A normal-beam file is given back as it is (M None).

    Args:

        - df (DataFile): the file
        - ub (array): UB matrix of the crystal (2 pi inside)

    Returns:

        - (UB_eff, A3_eff, M): array (3, 3), array of the frames, array (3, 3) or None
    """
    a3 = np.asarray(df.A3, dtype=float).reshape(-1)
    if getattr(df, 'instrGeometry', 'nb') != 'bi':
        return ub, a3, None
    ub = np.asarray(ub, dtype=float)
    name = os.path.basename(getattr(df, 'fileName', '') or '')
    chi = np.broadcast_to(np.asarray(df.chi, dtype=float).reshape(-1), a3.shape)
    phi = np.broadcast_to(np.asarray(df.phiRaw, dtype=float).reshape(-1), a3.shape)
    if np.ptp(chi) > BISECTING_TOLERANCE:
        raise ValueError('%s: a bisecting scan in which chi moves: the crystal turns about a horizontal axis; integration '
                         'about it is not there yet' % name)
    middle = float(np.median(chi))
    offVertical = abs((middle + 90.0) % 180.0 - 90.0)            # degrees between the phi axis and the vertical
    if offVertical <= BISECTING_TOLERANCE and _VERTICAL_SHORTCUT:
        flip = _cradle(middle, 'chi')
        sign = 1.0 if abs((middle % 360.0) - 180.0) < 90.0 else -1.0
        return flip.T @ ub, a3 + sign * phi, None
    if np.ptp(phi) <= BISECTING_TOLERANCE:
        turn = _cradle(float(np.median(phi)), 'phi') @ _cradle(middle, 'chi')
        return turn.T @ ub, a3, None
    if np.ptp(a3) > BISECTING_TOLERANCE:
        raise ValueError('%s: a bisecting scan in which omega and phi both move at chi %.1f: the crystal turns about two axes; '
                         'integration about them is not there yet' % (name, middle))
    return ub, -phi, _cradle(middle, 'chi') @ UB.rotationA3(float(np.median(a3)))


def _scanA3(df):
    """A3 of every frame (degrees) on one continuous axis, also for a scan that passes through 360 degrees: a step of 0.3
    degrees must not look like one of 359.7. A frame that is masked (`_maskedFrames`) and whose A3 is out of sequence, more than
    half a step off the line the other frames draw (a test file: a frame near its end stored as the start of the scan), takes the A3
    they say it should have, with a warning that names it; else it would set the step and the weights of the frames beside
    it."""
    raw = _axisFrame(df, np.eye(3))[1]
    masked = _maskedFrames(df, len(raw))
    kept = np.flatnonzero(~masked)
    if len(kept) < len(raw) and len(kept) >= 2:
        along = np.rad2deg(np.unwrap(np.deg2rad(raw[kept])))
        step = float(np.median(np.diff(along) / np.diff(kept)))
        index = np.arange(len(raw))
        should = np.interp(index, kept, along)
        should = np.where(index < kept[0], along[0] + step * (index - kept[0]), should)
        should = np.where(index > kept[-1], along[-1] + step * (index - kept[-1]), should)
        off = masked & (np.abs((raw - should + 180.0) % 360.0 - 180.0) > 0.5 * abs(step))
        for i in np.flatnonzero(off):
            warnings.warn('%s: frame %d is masked and its A3 (%.3f) is out of sequence: A3 %.3f is used for it'
                          % (os.path.basename(getattr(df, 'fileName', '') or ''), i, raw[i], should[i]))
        raw = np.where(off, should, raw)
    return np.rad2deg(np.unwrap(np.deg2rad(raw)))


def _geometry(df):
    """What is needed of a DataFile, read once."""
    if not flatPanel.CYLINDER:
        return _flatGeometry(df)                # (ZEBRA)
    flatPanel.onlyForCylinder('the integration of reflections')
    position = np.asarray(df.pixelPosition, dtype=float)
    a3 = _scanA3(df)
    return {'k': float(df.Ki), 'ki': np.asarray(df.ki, dtype=float).reshape(3),
            'side': UB.detectorSide(df), 'a3': a3,
            'weight': np.deg2rad(np.abs(np.gradient(a3))) if len(a3) > 1 else np.ones(1),
            'step': float(np.median(np.abs(np.diff(a3)))) if len(a3) > 1 else 0.0,
            'height': position[2, :, 0], 'angle': np.arctan2(position[0, 0, :], position[1, 0, :]),
            'radius': float(np.hypot(position[0, 0, 0], position[1, 0, 0])),
            'offset': float(df.sampleOffsetZ)}


def _flatGeometry(df):
    """(ZEBRA) _geometry of the flat panel that tilts with the arm (flatPanel, UNVERIFIED), as df.panel() has it (with the
    calibration of the panel when one is set). The windows are cut in two coordinates of the panel, which take the places of
    the in-plane angle and the height on DMC's cylinder: 'angle', the arm's gamma plus the angle across the panel seen from the
    sample (radians, by column), and 'height', the height on the panel from its centre pixel (metres, by row). 'radius' is the
    distance of the panel and 'offset' 0, so that offset + radius tan(nu) is that height for the nu _panelPlace puts in a place."""
    frame = _axisFrame(df, np.eye(3))[2]        # (bisecting) refuses what is not integrated
    panel = df.panel()
    a3 = _scanA3(df)
    rows, columns = panel.shape
    ki = np.asarray(df.ki, dtype=float).reshape(3)
    geo = {'k': float(df.Ki), 'ki': ki if frame is None else frame @ ki, 'side': 1.0 if panel.ahead[0] >= 0 else -1.0,
            'a3': a3, 'weight': np.deg2rad(np.abs(np.gradient(a3))) if len(a3) > 1 else np.ones(1),
            'step': float(np.median(np.abs(np.diff(a3)))) if len(a3) > 1 else 0.0,
            'height': (np.arange(rows) - panel.offset[1]) * panel.size[1],
            'angle': np.deg2rad(panel.gamma) + np.arctan((np.arange(columns) - panel.offset[0]) * panel.size[0] / panel.distance),
            'radius': panel.distance, 'offset': 0.0, 'panel': panel, 'origin': np.array([0.0, 0.0, float(df.sampleOffsetZ)]),
            'edge': np.asarray(df.edgeMask, dtype=bool)}
    if frame is not None:
        # (bisecting, a tilted axis) 'ki' is in the frame of the axis (_axisFrame), 'kiLab' and 'axis' in the laboratory
        geo.update(frame=frame, axis=frame.T @ np.array([0.0, 0.0, 1.0]), kiLab=ki)
    return geo


def _panelPlace(place, geo):
    """(ZEBRA) On the flat panel place['gamma'] and place['nu'] hold the coordinates of the panel the windows are cut in
    (_flatGeometry): the arm's gamma plus the angle across the panel where the beam meets it, and arctan(height on the panel /
    distance). The angles of the beam itself follow from place['direction']. nan where the beam does not meet the plane."""
    panel, n = geo['panel'], place['direction']
    towards = float(n @ panel.ahead)
    if towards <= 1e-9:
        return dict(place, gamma=float('nan'), nu=float('nan'))
    point = geo['origin'] + n * (panel.distance - geo['origin'] @ panel.ahead) / towards
    x, z = float(point @ panel.along), float(point @ panel.up)
    return dict(place, gamma=float(np.deg2rad(panel.gamma) + np.arctan(x / panel.distance)),
                nu=float(np.arctan(z / panel.distance)), point=point)


def _panelPredict(answer, place, geo, nearest, inScan):
    """(ZEBRA) The rest of _predict on the flat panel: the pixel where the beam meets it, on the detector only on its lit part
    (as visibleReflections has it), and the angles of the beam itself."""
    n = place['direction']
    gamma, nu = np.rad2deg(np.arctan2(n[0], n[1])), np.rad2deg(np.arcsin(np.clip(n[2], -1.0, 1.0)))
    pixel, edge = geo['panel'].pixelOf(n, geo['origin']), geo['edge']
    lit = pixel is not None and not edge[tuple(int(np.clip(round(v), 0, s - 1)) for v, s in zip(pixel, edge.shape))]
    answer.update({'a3': place['a3'], 'step': nearest if inScan else None,
                   'row': float(pixel[0]) if lit else None, 'column': float(pixel[1]) if lit else None,
                   'gamma': float(gamma), 'nu': float(nu),
                   'lorentz': float(lorentzFactor(gamma, nu) if geo.get('frame') is None
                                    else 1.0 / abs(geo['axis'] @ np.cross(geo['kiLab'] / geo['k'], n))),
                   'reachable': True, 'inScan': bool(inScan), 'onDetector': bool(lit)})
    return answer


def _panelExtent(place, geo, radii):
    """(ZEBRA) _extent on the flat panel: the A3 part as there, and the two coordinates of the panel (_flatGeometry) from where
    the beam meets its plane. A displacement d moves the beam by M d = d + v dA3, its direction by M d / k, and the point where
    it meets the plane by t (1 - n a^T / (n . a)) M d / k, a being the normal of the panel and t the length of the ray; of that
    point the angle across the panel changes by D dx / (D^2 + x^2) and the height by dz."""
    panel, lab, n, k = geo['panel'], place['lab'], place['direction'], geo['k']
    velocity = place['velocity'] if 'velocity' in place else np.cross([0.0, 0.0, 1.0], lab)
    turn = -n / (n @ velocity)
    towards = float(n @ panel.ahead)
    length = (panel.distance - geo['origin'] @ panel.ahead) / towards
    onPlane = length / k * (np.eye(3) - np.outer(n, panel.ahead) / towards) @ (np.eye(3) + np.outer(velocity, turn))
    x = float(place['point'] @ panel.along)
    functionals = (np.rad2deg(turn), panel.distance / (panel.distance ** 2 + x ** 2) * (panel.along @ onPlane),
                   panel.up @ onPlane)
    if geo.get('frame') is not None:
        # (a tilted axis) of a displacement in the frame of the axis, as `lab` and the radii about the axis are
        functionals = tuple(geo['frame'] @ g for g in functionals)
    semi = _axes(lab) * np.asarray(radii, dtype=float)
    return [float(np.linalg.norm(semi.T @ g)) for g in functionals], functionals


def _panelGeometry(df):
    """What `_onPanel` needs of a normal-beam ZEBRA scan, read once."""
    a3 = np.sort(_axisFrame(df, np.eye(3))[1][~df.frameMask])
    half = 0.5 * float(np.median(np.diff(a3))) if len(a3) > 1 else 0.0
    return {'k': float(df.Ki), 'panel': df.panel(), 'edge': df.edgeMask, 'height': np.array([0.0, 0.0, float(df.sampleOffsetZ)]),
            'first': a3[0] - half, 'width': a3[-1] - a3[0] + 2.0 * half}


def _onPanel(q, geo):
    """Whether a sample-frame position q comes into the Bragg condition on the lit part of the flat panel (flatPanel,
    UNVERIFIED) within the usable A3 of the scan, half a step beyond its ends."""
    k = geo['k']
    qx, qy, qz = [float(v) for v in q]
    rho, target = np.hypot(qx, qy), -(qx * qx + qy * qy + qz * qz) / (2.0 * k)
    if rho < 1e-12 or abs(target) > rho:
        return False
    turn = np.arccos(target / rho)
    for a in (np.arctan2(qx, qy) + turn, np.arctan2(qx, qy) - turn):
        if (np.rad2deg(a) - geo['first']) % 360.0 > geo['width'] + 1e-9:
            continue
        pixel = geo['panel'].pixelOf(np.array([np.cos(a) * qx - np.sin(a) * qy, target + k, qz]), geo['height'])
        if pixel is not None and not geo['edge'][tuple(int(np.clip(round(v), 0, n - 1)) for v, n in zip(pixel, geo['edge'].shape))]:
            return True
    return False


def _braggA3(q, ki, side):
    """UB.braggA3 for an incoming beam that may be tilted out of the plane
    (DataFile.beamFollowsSample): |R^T q + k_i| = k."""
    k = float(np.linalg.norm(ki))
    if abs(ki[2]) < 1e-12 * k:
        return UB.braggA3(q, k, side)
    qx, qy, qz = [float(v) for v in q]
    rho = np.hypot(qx, qy)
    target = -(0.5 * (qx * qx + qy * qy + qz * qz) + ki[2] * qz) / ki[1]
    if rho < 1e-12 or abs(target) > rho:
        return None
    phi = np.arctan2(qx, qy)
    for sign in (1.0, -1.0):
        a3 = phi + sign * np.arccos(target / rho)
        if (np.cos(a3) * qx - np.sin(a3) * qy) * side >= 0:
            return float((np.rad2deg(a3) + 180.0) % 360.0 - 180.0)
    return None


def _fractionalIndex(value, axis):
    """Index, with fraction, at which a monotonic axis takes a value; None
    outside it."""
    order = np.argsort(axis)
    if value < axis[order[0]] or value > axis[order[-1]]:
        return None
    return float(np.interp(value, axis[order], order.astype(float)))


def _tiltedPlace(q, geo):
    """(ZEBRA, bisecting about a tilted axis) _place in the frame of the axis (_axisFrame), where the crystal turns about z'
    under a beam k_i' that is not horizontal: |R(A3)^T q + k_i'| = k is A cos A3 + B sin A3 = C. Of its two roots the one
    on the side of the panel in the laboratory, in the turn nearest the scan, and of those the nearest. 'lab' is in the frame
    of the axis, 'direction' and 'velocity' (d lab / d A3, radians) in the laboratory."""
    frame, ki, k = geo['frame'], geo['ki'], geo['k']
    qx, qy, qz = [float(v) for v in q]
    along, across = ki[0] * qx + ki[1] * qy, ki[1] * qx - ki[0] * qy
    target = -0.5 * (qx * qx + qy * qy + qz * qz) - ki[2] * qz
    size = np.hypot(along, across)
    if size < 1e-12 or abs(target) > size:
        return None
    middle = 0.5 * (geo['a3'].min() + geo['a3'].max())
    best = None
    for sign in (1.0, -1.0):
        a3 = float(np.rad2deg(np.arctan2(across, along) + sign * np.arccos(target / size)))
        a3 += 360.0 * np.round((middle - a3) / 360.0)
        lab = UB.rotationA3(a3).T @ q
        direction = frame.T @ (lab + ki)
        direction = direction / np.linalg.norm(direction)
        if direction[0] * geo['side'] < 0 or (best is not None and abs(a3 - middle) >= abs(best[0] - middle)):
            continue
        best = (a3, lab, direction)
    if best is None:
        return None
    a3, lab, direction = best
    place = {'a3': a3, 'lab': lab, 'direction': direction, 'velocity': frame.T @ np.cross([0.0, 0.0, 1.0], lab),
             'gamma': float(np.arctan2(direction[0], direction[1])),
             'nu': float(np.arcsin(np.clip(direction[2], -1.0, 1.0)))}
    return _panelPlace(place, geo)


def _place(q, geo):
    """A3 and scattered beam of a sample-frame position, or None if it cannot
    be reached. A3 is given in the turn that is nearest to the scan."""
    if geo.get('frame') is not None:
        return _tiltedPlace(q, geo)         # (ZEBRA) bisecting about a tilted axis
    a3 = _braggA3(q, geo['ki'], geo['side'])
    if a3 is None:
        return None
    middle = 0.5 * (geo['a3'].min() + geo['a3'].max())
    a3 += 360.0 * np.round((middle - a3) / 360.0)
    lab = UB.rotationA3(a3).T @ q
    kf = lab + geo['ki']
    direction = kf / np.linalg.norm(kf)
    place = {'a3': float(a3), 'lab': lab, 'direction': direction,
             'gamma': float(np.arctan2(direction[0], direction[1])),
             'nu': float(np.arcsin(np.clip(direction[2], -1.0, 1.0)))}
    return _panelPlace(place, geo) if 'panel' in geo else place        # (ZEBRA)


def predictReflection(df, ub, hkl):
    """Where the reflection hkl is in the scan of one DataFile.

    Args:

        - df (DataFile): the file
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkl (list): (h, k, l)

    Returns:

        - dict:

          hkl, q            q = UB hkl, sample frame, 1/AA
          a3                degrees at which it is on the Ewald sphere, in the turn
                            nearest to the scan (A3 is only defined modulo 360), or
                            None if it cannot be reached at this wavelength
          step              index of the scan step nearest to a3, None if a3 is
                            outside the scan
          row, column       pixel, with fraction, None if it misses the detector
          gamma, nu         degrees: angle in the plane from the direct beam (the
                            sign is that of the detector's side) and elevation
          lorentz
          reachable, inScan, onDetector    flags
    """
    return _predict(df, _axisFrame(df, ub)[0], hkl, _geometry(df))[0]


def _predict(df, ub, hkl, geo):
    """predictReflection, and the scattered beam it was made from."""
    q = np.asarray(ub, dtype=float) @ np.asarray(hkl, dtype=float)
    answer = {'hkl': [float(v) for v in hkl], 'q': q, 'a3': None, 'step': None, 'row': None,
              'column': None, 'gamma': None, 'nu': None, 'lorentz': None,
              'reachable': False, 'inScan': False, 'onDetector': False}
    place = _place(q, geo)
    if place is None:
        return answer, None
    a3 = geo['a3']
    nearest = int(np.argmin(np.abs(a3 - place['a3'])))
    inScan = a3.min() - 0.5 * geo['step'] <= place['a3'] <= a3.max() + 0.5 * geo['step']
    if 'panel' in geo:
        return _panelPredict(answer, place, geo, nearest, inScan), place       # (ZEBRA)
    height = geo['offset'] + geo['radius'] * np.tan(place['nu'])
    row = _fractionalIndex(height, geo['height'])
    column = _fractionalIndex(place['gamma'], geo['angle'])
    onDetector = row is not None and column is not None
    gamma, nu = np.rad2deg(place['gamma']), np.rad2deg(place['nu'])
    answer.update({'a3': place['a3'], 'step': nearest if inScan else None,
                   'row': row if onDetector else None, 'column': column if onDetector else None,
                   'gamma': float(gamma), 'nu': float(nu), 'lorentz': float(lorentzFactor(gamma, nu)),
                   'reachable': True, 'inScan': bool(inScan), 'onDetector': onDetector})
    return answer, place


def visibleReflections(ds, ub, centring='P', propagation=None):
    """hkl of every reflection the lattice allows that crosses the Ewald sphere on the detector within the scan of at least one file.

    Args:

        - ds (DataSet): a DataSet, or any sequence of single-crystal DataFiles
        - ub (array): UB matrix (2 pi inside), sample frame

    Kwargs:

        - centring (str): of the lattice (default 'P')
        - propagation (array): With a propagation vector (r.l.u.) the
          satellites G + k and G - k of every allowed lattice point G are
          looked for as well, and follow the lattice reflections in the list.
          (default None)

    Returns:

        - list of hkl, nearest to the origin first
    """
    # (bisecting) a scan about a tilted axis is looked at through the prediction, not the short way of _onPanel
    files = [(df, _geometry(df) if flatPanel.CYLINDER or _axisFrame(df, np.eye(3))[2] is not None else _panelGeometry(df))
             for df in ds]
    reach = 2.0 * max(geo['k'] for _df, geo in files)

    def seenIn(hkl):
        for df, geo in files:
            ubFile = _axisFrame(df, ub)[0]
            if 'first' in geo:
                if _onPanel(np.asarray(ubFile, dtype=float) @ np.asarray(hkl, dtype=float), geo):
                    return True
                continue
            seen = _predict(df, ubFile, hkl, geo)[0]
            if seen['step'] is not None and seen['onDetector']:
                return True
        return False
    vectors = UB.propagationVectors(propagation)
    # a satellite can be in reach when its lattice point is not
    longest = reach + max([float(np.linalg.norm(np.asarray(ub, dtype=float) @ v)) for v in vectors] + [0.0])
    lattice = [hkl for hkl, _q in UB.allowedReflections(ub, longest, centring, most=10 ** 6)]
    found = [hkl for hkl in lattice if seenIn(hkl)]
    for vector in vectors:
        twice = np.abs(2.0 * vector - np.round(2.0 * vector)).max() < 1e-6    # then G - k is another G + k
        for hkl in [(0, 0, 0)] + lattice:
            for sign in ((1.0,) if twice else (1.0, -1.0)):
                satellite = tuple(float(v) for v in np.asarray(hkl, dtype=float) + sign * vector)
                if seenIn(satellite) and satellite not in found:
                    found.append(satellite)
    return found


# ---------------------------------------------------------------------------
# The region of a reflection in the scan
# ---------------------------------------------------------------------------

def _axes(q):
    """Unit vectors radial and transverse in the horizontal plane, and
    vertical, at a position q; as columns."""
    radial = np.array([q[0], q[1], 0.0]) / np.hypot(q[0], q[1])
    return np.column_stack([radial, np.cross([0.0, 0.0, 1.0], radial), [0.0, 0.0, 1.0]])


def _extent(place, geo, radii):
    """Half widths in A3 (degrees), in the in-plane angle (radians) and in
    height on the detector (metres) of an ellipsoid in Q with the given radii
    as it passes through the Ewald sphere, and the three functionals of a
    displacement in Q (laboratory frame) they are the largest values of.

    To first order a point displaced by d from the reflection is on the sphere
    dA3 = -(kf_hat . d) / (kf_hat . a) later, a = z x q being the velocity of
    the reflection, and is then seen displaced by d + a dA3 on the sphere. The
    largest value of a linear function g . d over an ellipsoid with semi-axes
    E is |E^T g|.
    """
    if 'panel' in geo:
        return _panelExtent(place, geo, radii)          # (ZEBRA)
    lab, direction = place['lab'], place['direction']
    k = geo['k']
    cg, sg = np.cos(place['gamma']), np.sin(place['gamma'])
    cn, sn = np.cos(place['nu']), np.sin(place['nu'])
    velocity = np.cross([0.0, 0.0, 1.0], lab)
    rate = direction @ velocity                         # = k sin gamma cos nu
    alongGamma = np.array([cg, -sg, 0.0])
    alongNu = np.array([-sg * sn, -cg * sn, cn])
    turn = -direction / rate
    inPlane = (alongGamma + turn * (velocity @ alongGamma)) / (k * cn)
    upward = (alongNu + turn * (velocity @ alongNu)) / k * geo['radius'] / cn ** 2
    semi = _axes(lab) * np.asarray(radii, dtype=float)
    functionals = (np.rad2deg(turn), inPlane, upward)
    return [float(np.linalg.norm(semi.T @ g)) for g in functionals], functionals


def _span(axis, centre, half, pad=0):
    """Index range of the axis values within `half` of `centre`, widened by
    `pad` entries, and whether the axis ends before the window does."""
    inside = np.flatnonzero(np.abs(axis - centre) <= half)
    if len(inside) == 0:
        inside = np.array([int(np.argmin(np.abs(axis - centre)))])
    low, high = max(int(inside.min()) - pad, 0), min(int(inside.max()) + 1 + pad, len(axis))
    cut = centre - half < axis.min() or centre + half > axis.max()
    return low, high, bool(cut)


def _detectorWindows(df, ub, geo, hkls, radii, factor, reachA3=0.0, reachPixels=0, widths=(0.0, 0.0, 0.0), stop=None,
                     centres=None, widerOf=None):
    """Index windows (steps, rows, columns) of the scan round every reflection of `hkls` that it sees: `factor` times the
    half widths of the radii (`_extent`), or of `widths` (A3 in degrees, the angle in radians, the height in metres) where
    they are larger, and reachA3 degrees and reachPixels pixels more for the search of the peak, and a step and a pixel;
    and as wide round a centre set by hand (`centres` of `integrate`, {key: (A3, angle in degrees, height)}), so that a
    spot put there is not in its own background either (as found on DMC). widerOf: {key of the
    hkl: half widths as `widths`}, the widened windows of the box family (`_widerWindows`), each for its own reflection.
    None when `stop` says so on the way."""
    row = float(np.mean(np.abs(np.diff(geo['height'])))) if len(geo['height']) > 1 else 0.0
    pixel = float(np.mean(np.abs(np.diff(geo['angle'])))) if len(geo['angle']) > 1 else 0.0
    step = abs(geo['step'])
    hkls = np.asarray(hkls, dtype=float).reshape(-1, 3)
    # |Q| and its component along the axis of A3 do not change as the crystal turns: only the reflections whose two lie
    # within those of the pixels (and the reach of a window in Q) can be seen at all
    lab = np.asarray(df.q_temp, dtype=float).reshape(3, -1)
    if geo.get('frame') is not None:
        lab = geo['frame'] @ lab            # (a tilted axis) the component along it is the one the turn keeps
    length = np.linalg.norm(lab, axis=0)
    apart = max(float(np.max(np.linalg.norm(np.diff(np.asarray(df.q_temp, dtype=float), axis=axis), axis=0)))
                for axis in (1, 2))
    margin = factor * float(np.max(radii)) + (reachPixels + 1) * apart
    Q = hkls @ np.asarray(ub, dtype=float).T
    size = np.linalg.norm(Q, axis=1)
    hkls = hkls[(size >= length.min() - margin) & (size <= length.max() + margin)
                & (Q[:, 2] >= lab[2].min() - margin) & (Q[:, 2] <= lab[2].max() + margin)]
    windows = []
    for hkl in hkls:
        if stop is not None and stop():
            return None
        seen, place = _predict(df, ub, hkl, geo)
        if place is None or not seen['onDetector']:
            continue
        (halfA3, halfGamma, halfZ), _functionals = _extent(place, geo, radii)
        own = (widerOf or {}).get(_key(hkl))
        least = widths if own is None else tuple(max(float(w), float(o)) for w, o in zip(widths, own))
        halfA3 = factor * max(halfA3, least[0]) + reachA3 + step
        if not (geo['a3'].min() - halfA3 <= place['a3'] <= geo['a3'].max() + halfA3):
            continue
        height = geo['offset'] + geo['radius'] * np.tan(place['nu'])
        halves = (halfA3, factor * max(halfZ, least[2]) + (reachPixels + 1) * row,
                  factor * max(halfGamma, least[1]) + (reachPixels + 1) * pixel)
        windows.append(_span(geo['a3'], place['a3'], halves[0])[:2] + _span(geo['height'], height, halves[1])[:2]
                       + _span(geo['angle'], place['gamma'], halves[2])[:2])
        manual = (centres or {}).get(_key(hkl))
        if manual is not None:
            a3, gamma, z = (place['a3'] if manual[0] is None else float(manual[0]),
                            place['gamma'] if manual[1] is None else np.deg2rad(float(manual[1])),
                            height if manual[2] is None else float(manual[2]))
            windows.append(_span(geo['a3'], a3, halves[0])[:2] + _span(geo['height'], z, halves[1])[:2]
                           + _span(geo['angle'], gamma, halves[2])[:2])
    return windows


def _detectorBackground(data, windows, frames=MAP_FRAMES, tail=MAP_TAIL, patch=None, rounds=MAP_ROUNDS):
    """The background of every pixel from the frames of the same scan away from the reflections (the fixed features of the
    detector are subtracted, not hidden in the errors). Per pixel: the counts over the exposure eps m
    of the frames outside every window (`_detectorWindows`), so that no reflection that is asked for is in its own
    background, however weak; of those, the counts with a Poisson probability below `tail` at the level are left out as
    well (peaks that are not predicted), until that changes nothing. Returns, in the units of `_Cut`'s y (counts / (eps m)),
    the level and its variance (level / exposure), and the frames it rests on; level and variance 0 where fewer than
    `frames` are left, so that there the local background of each method alone is used; and the exposure of the frames
    it rests on, for the fits that take the map's counts into their likelihood (`_poissonHeld`).

    With `patch`, the half sizes of a spot in (frames, rows, columns), peaks that no window predicts are found and left out
    (`_unpredicted`), and the map made again until none is found, at most `rounds` times more: fixedRounds is the number
    of times the map was made, fixedPeaks the patches left out, (piece, frame, row, column, z) at the most significant
    patch of each."""
    # one scan, or the scans joined at a joint (`_Joined`): [(data, windows, first frame used)], so that two joined scans
    # take one map from the frames of both, the frame they share once
    pieces = data if isinstance(data, list) else [(data, windows, 0)]
    left = [np.zeros(np.shape(d['counts']), dtype=bool) for d, _w, _f in pieces]
    peaks, made = [], 0
    while True:
        made += 1
        found = _mapPass(pieces, left, frames, tail)
        if patch is None or made > rounds:
            break
        new = _unpredicted(pieces, found, left, patch)
        if not new:
            break
        peaks += new
    found.update(fixedRounds=made, fixedPeaks=peaks)
    return found


def _mapPass(pieces, left, frames, tail):
    """One making of the map of `_detectorBackground`, the pixel-steps in `left` (one array per piece) left out."""
    from scipy.special import pdtrc
    eps = pieces[0][0]['normalization']
    rows, columns = pieces[0][0]['counts'].shape[1:]
    level, variance = np.zeros((rows, columns)), np.zeros((rows, columns))
    kept = np.zeros((rows, columns), dtype=int)
    total, usable = np.zeros((rows, columns)), np.zeros((rows, columns), dtype=bool)
    most = max([float(np.max(d['monitor'])) for d, _w, _f in pieces if len(d['monitor'])] or [0.0])
    for r0 in range(0, rows, 16):
        r1 = min(r0 + 16, rows)
        cs, es, frees = [], [], []
        for (d, w, first), out in zip(pieces, left):
            c = np.asarray(d['counts'][:, r0:r1], dtype=float)
            e = d['monitor'][:, None, None] * d['normalization'][None, r0:r1]
            free = ~d['mask'][:, r0:r1] & (e > 0) & np.isfinite(c) & ~out[:, r0:r1]
            for s0, s1, b0, b1, c0, c1 in w:
                low, high = max(b0, r0), min(b1, r1)
                if low < high:
                    free[s0:s1, low - r0:high - r0, c0:c1] = False
            cs.append(c[first:])
            es.append(e[first:])
            frees.append(free[first:])
        c, e, free = np.concatenate(cs), np.concatenate(es), np.concatenate(frees)
        use = free
        for _round in range(20):
            exposure = np.where(use, e, 0.0).sum(axis=0)
            here = np.where(use, c, 0.0).sum(axis=0) / np.where(exposure > 0, exposure, 1.0)
            mean = here * eps[r0:r1] * most
            # the smallest k with P(count > k) below tail: from above, where it is (5 standard deviations and 5 more)
            highest = np.ceil(mean + 5.0 * np.sqrt(mean) + 5.0)
            for _down in range(64):
                lower = (highest > 0) & (pdtrc(highest - 1, mean) < tail)
                if not lower.any():
                    break
                highest = highest - lower
            again = free & (c <= highest[None])
            if (again == use).all():
                break
            use = again
        exposure = np.where(use, e, 0.0).sum(axis=0)
        here = np.where(use, c, 0.0).sum(axis=0) / np.where(exposure > 0, exposure, 1.0)
        enough = (use.sum(axis=0) >= frames) & (exposure > 0)
        level[r0:r1] = np.where(enough, here, 0.0)
        variance[r0:r1] = np.where(enough, here / np.where(exposure > 0, exposure, 1.0), 0.0)
        kept[r0:r1] = use.sum(axis=0)
        total[r0:r1] = np.where(enough, exposure, 0.0)
        usable[r0:r1] = enough
    return {'fixed': level, 'fixedVariance': variance, 'fixedFrames': kept, 'fixedExposure': total, 'fixedUsable': usable}


def _unpredicted(pieces, found, left, patch):
    """Peaks that no window predicts, in the frames the map rests on: in every frame, the counts of a patch of the size of a
    spot (half sizes `patch`, frames, rows and columns) over the free pixels, against the map there times their exposure,
    the patches centred on a grid of half their size. A patch whose Poisson tail P(X >= counts) is below MAP_CHANCE over
    the number of patches tested in the scan is a peak, so that on counts without one the chance of any is below that; it is
    left out of the map (added to `left`), as far as the patch reaches and `patch[0]` frames to each side. Returns the
    peaks found, (piece, frame, row, column, z), z = (counts - expected) / sqrt(expected) at the most significant patch of
    each."""
    from scipy.ndimage import label, maximum_filter, uniform_filter
    from scipy.special import pdtrc
    level, usable = found['fixed'], found['fixedUsable']
    halfFrames, halfRows, halfColumns = (max(int(v), 0) for v in patch)
    size = (2 * halfRows + 1, 2 * halfColumns + 1)
    rows, columns = level.shape
    grid = np.zeros((rows, columns), dtype=bool)
    grid[::halfRows + 1, ::halfColumns + 1] = True
    tests = sum(len(d['counts']) - first for d, _w, first in pieces) * int(grid.sum())
    limit = MAP_CHANCE / max(tests, 1)
    peaks = []
    for p, ((d, w, first), out) in enumerate(zip(pieces, left)):
        windowed = np.zeros(np.shape(d['counts']), dtype=bool)
        for s0, s1, b0, b1, c0, c1 in w:
            windowed[s0:s1, b0:b1, c0:c1] = True
        flagged = np.zeros(np.shape(d['counts']), dtype=bool)
        for frame in range(first, len(d['counts'])):
            c = np.asarray(d['counts'][frame], dtype=float)
            e = d['monitor'][frame] * d['normalization']
            free = ~d['mask'][frame] & (e > 0) & np.isfinite(c) & ~windowed[frame] & ~out[frame] & usable
            if not free.any():
                continue
            area = float(size[0] * size[1])
            counted = uniform_filter(np.where(free, c, 0.0), size, mode='constant') * area
            expected = uniform_filter(np.where(free, level * e, 0.0), size, mode='constant') * area
            excess = grid & (expected > 0) & (counted > expected + 3.0 * np.sqrt(np.maximum(expected, 0.0)))
            if not excess.any():
                continue
            tail = np.ones_like(counted)
            tail[excess] = pdtrc(np.ceil(counted[excess] - 1e-6) - 1.0, expected[excess])     # P(X >= counts)
            hit = excess & (tail < limit)
            if not hit.any():
                continue
            z = np.where(hit, (counted - expected) / np.sqrt(np.where(expected > 0, expected, 1.0)), 0.0)
            onGrid = z[::halfRows + 1, ::halfColumns + 1]
            regions, n = label(onGrid > 0, np.ones((3, 3)))
            for k in range(1, n + 1):
                best = np.unravel_index(np.argmax(np.where(regions == k, onGrid, -np.inf)), onGrid.shape)
                peaks.append((p, frame, int(best[0] * (halfRows + 1)), int(best[1] * (halfColumns + 1)),
                              float(onGrid[best])))
            reach = maximum_filter(hit, size, mode='constant')
            flagged[max(frame - halfFrames, 0):frame + halfFrames + 1] |= reach[None]
        out |= flagged
    return peaks


class _Cut(object):
    """The part of a scan round one reflection: y = C / (eps m) and its
    variance per pixel-step, zero where `good` is False."""

    def __init__(self, data, geo, steps, rows, columns):
        self.steps, self.rows, self.columns = steps, rows, columns
        window = (slice(*steps), slice(*rows), slice(*columns))
        counts = data['counts'][window]
        efficiency = data['normalization'][window[1:]][None] * data['monitor'][window[0]][:, None, None]
        self.good = ~data['mask'][window] & (efficiency > 0) & np.isfinite(counts)
        efficiency = np.where(self.good, efficiency, 1.0)
        self.y = np.where(self.good, counts / efficiency, 0.0)
        self.variance = np.where(self.good, np.abs(counts) / efficiency ** 2, 0.0)
        # the variance one count has here: the floor of an error, and what
        # turns a model of y into a model of its variance
        self.unit = float(np.mean(1.0 / efficiency[self.good])) if self.good.any() else 0.0
        self.a3 = geo['a3'][window[0]]
        self.frame = geo.get('frame')      # (bisecting about a tilted axis) the frame of the axis
        self.weight = geo['weight'][window[0]]
        # the background of the detector (`_detectorBackground`), subtracted; `fixed` keeps it, for the methods that turn
        # a model of y into a variance, which is that of the counts
        # A cut takes it only where every pixel it uses has one (MAP_FRAMES), so that the local background of a method
        # sees the same thing everywhere; else it is as without it, and `mapped` says so
        self.fixed = np.zeros_like(self.y)
        self.fixedVariance, self.mapped = None, False
        if data.get('fixed') is not None:
            seen = self.good.any(axis=0)
            if seen.any() and data['fixedUsable'][window[1:]][seen].all():
                self.fixed = np.where(self.good, data['fixed'][window[1:]][None], 0.0)
                self.fixedVariance = data['fixedVariance'][window[1:]]
                self.fixedExposure = data['fixedExposure'][window[1:]]
                self.y = self.y - self.fixed
                self.mapped = True

    def mapShare(self, where=None):
        """The background of the detector that was subtracted: its mean per pixel and step over the good pixel-steps of
        `where` (all by default), and its sum per step there; 0 where the cut is not mapped."""
        where = self.good if where is None else (where & self.good)
        if not self.mapped or not where.any():
            return 0.0, np.zeros(len(self.a3))
        return float(self.fixed[where].mean()), np.where(where, self.fixed, 0.0).sum(axis=(1, 2))

    def mapVariance(self, weights):
        """The variance the background of the detector adds to sum(weights y): one number per pixel, subtracted in all
        its frames alike, so that what a pixel's frames enter with is added before it is squared."""
        if self.fixedVariance is None:
            return 0.0
        perPixel = np.where(self.good, np.broadcast_to(weights, self.good.shape), 0.0).sum(axis=0)
        return float((perPixel ** 2 * self.fixedVariance).sum())

    def q(self, df, q0):
        """Displacement from q0 of every pixel-step, along the radial,
        transverse and vertical axes at q0: (3, steps, rows, columns)."""
        lab = np.asarray(df.q_temp)[:, slice(*self.rows), slice(*self.columns)]
        if self.frame is not None:
            lab = np.einsum('ij,jrc->irc', self.frame, lab)
        turn = np.stack([UB.rotationA3(a3) for a3 in self.a3])
        sample = np.einsum('sij,jrc->isrc', turn, lab) - np.asarray(q0).reshape(3, 1, 1, 1)
        return np.einsum('ji,jsrc->isrc', _axes(q0), sample)


# The share of a peak on masked pixel-steps. The count of masked pixel-steps says little: one
# masked A3 step is a few per cent of the window and a quarter of a peak that is one step wide, and masked rows at the edge
# of a region, far from the spot, hold none of it (a spot 4 sigma inside the lit part showed a quarter lost, and was dropped
# from merging). So the spot is modelled, a Gaussian in (step, row, column) along those axes, and its share on the masked
# pixel-steps of the region is the share lost: `_spotRecord` keeps what is needed of each peak, `_spotShares` decides at
# the end of `integrate`, where the widths of the strong whole spots of the same file are known.

#: I/sigma above which a whole spot lends its widths to the masked share of the others of its file
SPOT_WIDTH_STRONG = 10.0
#: the strongest whole spots of a file whose widths are taken (the median)
SPOT_WIDTH_COUNT = 8


def _spotRecord(cut, region, centre, level, strong):
    """What `_spotShares` needs of a peak in `region` (steps, rows, columns of `cut`) centred at `centre` (fractional indices of
    the cut): (spot, covariance). spot: where the region has masked pixel-steps, the counts there; covariance: where it has
    none and the peak is `strong`, the covariance in steps, rows and columns of what is above `level` (per pixel-step: a
    number or per step), from its moments."""
    missing = region & ~cut.good
    weight = np.broadcast_to(cut.weight[:, None, None], cut.y.shape)
    if missing.any():
        where = np.nonzero(region)
        low = [int(a.min()) for a in where]
        box = tuple(slice(a, int(b.max()) + 1) for a, b in zip(low, where))
        return {'region': np.array(region[box]), 'good': np.array(cut.good[box]),
                'y': (weight * cut.y)[box].astype(np.float32),
                'error': np.sqrt(weight ** 2 * np.maximum(cut.variance, cut.unit ** 2))[box].astype(np.float32),
                'centre': np.asarray(centre, dtype=float) - low}, None
    if not strong:
        return None, None
    net = (weight * (cut.y - np.reshape(level, (-1, 1, 1))))[region]
    at = np.array([a.astype(float) for a in np.nonzero(region)])
    total = float(net.sum())
    if not total > 0:
        return None, None
    d = at - (at @ net / total)[:, None]
    covariance = (d * net) @ d.T / total
    return None, (covariance if np.all(np.linalg.eigvalsh(covariance) > 0) else None)


def _fitSpot(spot, covariance):
    """(centre, covariance) of a Gaussian on a constant fitted to the unmasked pixel-steps of a spot's region: with
    `covariance` held and the centre within two of its widths of the spot's centre, or, without it, all free. None where the
    fit fails, or where, beyond three widths of it, a cell of its own size (two widths a side, on two grids half a cell apart)
    holds more above the fit than three times its noise and a tenth of the spot: a second spot in the region, and the share
    then not that of one spot. A cell, not the whole region beyond: a background that is not quite flat adds up over a
    large region as the noise does not, and refused every fit in adaptive's wide windows."""
    from scipy.optimize import least_squares
    region, good = spot['region'], spot['good']
    seen = region & good
    if seen.sum() < 20:
        return None
    y = spot['y'][seen].astype(float)
    error = spot['error'][seen].astype(float)
    at = np.array([a.astype(float) for a in np.nonzero(seen)])
    size = np.array(region.shape, dtype=float)
    level = float(np.median(y))
    centre = np.asarray(spot['centre'], dtype=float)
    free = covariance is None
    if free:
        net = np.clip(y - level, 0.0, None)
        if not net.sum() > 0:
            return None
        d = at - centre[:, None]
        start = np.diag(np.clip(np.sqrt((d ** 2 * net).sum(axis=1) / net.sum()), 0.5, size / 2.0) ** -1.0)
        lower = start[np.tril_indices(3)]
        low = np.concatenate([[0.0], -0.5 * size, [1.0 / n if i == j else -np.inf for (i, j), n in
                                                   zip(zip(*np.tril_indices(3)), size[np.tril_indices(3)[0]])], [-np.inf]])
        high = np.concatenate([[np.inf], 1.5 * size, [np.inf] * 6, [np.inf]])
    else:
        covariance = np.asarray(covariance, dtype=float)
        precision = np.linalg.inv(covariance)
        reach = 2.0 * np.sqrt(np.diag(covariance))
        lower = []
        low = np.concatenate([[0.0], centre - reach, [-np.inf]])
        high = np.concatenate([[np.inf], centre + reach, [np.inf]])

    def unpack(p):
        if free:
            factor = np.zeros((3, 3))
            factor[np.tril_indices(3)] = p[4:10]
            return p[0], p[1:4], factor @ factor.T, p[-1]
        return p[0], p[1:4], precision, p[-1]

    def model(p):
        amplitude, middle, inverse, offset = unpack(p)
        d = at - middle[:, None]
        return amplitude * np.exp(-0.5 * np.einsum('in,ij,jn->n', d, inverse, d)) + offset

    p0 = np.clip(np.concatenate([[max(float((y - level).max()), 1e-12)], centre, lower, [level]]), low + 1e-9, high - 1e-9)
    try:
        fit = least_squares(lambda p: (model(p) - y) / error, p0, bounds=(low, high), x_scale='jac', max_nfev=400)
        amplitude, middle, inverse, offset = unpack(fit.x)
        held = np.linalg.inv(inverse)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not fit.success or not np.all(np.isfinite(fit.x)) or not np.all(np.linalg.eigvalsh(held) > 0):
        return None
    d = at - middle[:, None]
    beyond = np.einsum('in,ij,jn->n', d, inverse, d) > 9.0
    mass = amplitude * (2.0 * np.pi) ** 1.5 * float(np.sqrt(np.linalg.det(held)))
    if beyond.any():
        # the best placed cell holds 24 to 32 % of a second spot as wide as this one: one is caught above about 0.4 of
        # this one's mass; a weaker one is not, and pulls a fit with the covariance held little
        residual, noise = (y - model(fit.x))[beyond], error[beyond] ** 2
        whitened = np.linalg.solve(np.linalg.cholesky(held), d[:, beyond])
        for shift in np.ndindex(2, 2, 2):
            keys = np.floor((whitened + np.reshape(shift, (3, 1))) / 2.0).astype(np.int64)
            keys -= keys.min(axis=1, keepdims=True)
            cell = np.ravel_multi_index(tuple(keys), tuple(keys.max(axis=1) + 1))
            if np.any(np.bincount(cell, residual) > 3.0 * np.sqrt(np.bincount(cell, noise)) + 0.1 * mass):
                return None
    return np.array(middle, dtype=float), held


def _toIndex(geo, seen, place, functionals):
    """The matrix that turns a displacement in Q, in the local frame of the reflection (radial, transverse, vertical,
    `_axes`), into one in steps, rows and columns of its cut, to first order at its place (`_extent`'s functionals,
    `_toPixels`); None off the detector or without steps."""
    a3 = np.asarray(geo['a3'], dtype=float)
    step = float(np.median(np.diff(a3))) if len(a3) > 1 else 0.0
    if not step or seen.get('column') is None or ('panel' not in geo and seen.get('row') is None):
        return None
    toPixels = _toPixels(geo, seen['column'], seen.get('row'))
    return np.diag([1.0 / step, 1.0, 1.0]) @ toPixels @ np.array(functionals, dtype=float) @ _axes(place['lab'])


def _placed(found, local, fallback):
    """The spot covariance of the file at this result's place, in steps, rows and columns: `local` (the local frame of Q)
    through its `_toIndex`; `fallback` (that of the file in steps, rows and columns) where either is missing."""
    toIndex = found.get('_toIndex')
    if local is None or toIndex is None:
        return fallback
    return toIndex @ local @ toIndex.T


def _shareOf(spot, covariance, strong, fraction):
    """The share of a spot's Gaussian on the masked pixel-steps of its region: fitted where the peak is strong, at its centre
    with `covariance` where it is not or where its fit is refused; `fraction` (the count of pixel-steps) only without a
    covariance."""
    region, good = spot['region'], spot['good']
    missing = region & ~good
    if not missing.any():
        return 0.0
    fitted = _fitSpot(spot, covariance) if strong else None
    if fitted is not None:
        centre, covariance = fitted
    elif covariance is None:
        return float(fraction)
    else:
        centre = np.asarray(spot['centre'], dtype=float)
    inverse = np.linalg.inv(covariance)
    d = np.indices(region.shape, dtype=float) - centre.reshape(3, 1, 1, 1)
    density = np.exp(-0.5 * np.einsum('i...,ij,j...->...', d, inverse, d))
    whole = float(density[region].sum())
    if not whole > 0:
        return float(fraction)
    return float(np.clip(density[missing].sum() / whole, 0.0, 1.0))


def _spotShares(results, keptOf=None, localOf=None):
    """`masked` of the results that have masked pixel-steps in their region, per file: see `_spotRecord`. The covariance is
    the mean of those of the strongest whole spots of the file (SPOT_WIDTH_COUNT, I/sigma above SPOT_WIDTH_STRONG). Returns
    {file index: that covariance, or None}. Where a file has none, `keptOf` (a dict, if given) gets the same from the
    strongest spots including those that gave more than MASKED_LIMIT away, from their kept pixel-steps (`_kept`): a little
    narrow along the split, but far nearer the spot than the Gaussian of the region (for 'neighbour' only,
    `_neighbourFlags`)."""
    files, covarianceOf = {}, {}
    for found in results:
        if '_spot' in found:
            files.setdefault(found.get('fileIndex'), []).append(found)
    for index, group in files.items():
        def significance(found):
            return found['intensity'] / found['sigma'] if found['sigma'] and np.isfinite(found['sigma']) else 0.0
        lenders = sorted((found for found in group if found.get('_widths') is not None
                          and significance(found) > SPOT_WIDTH_STRONG), key=significance, reverse=True)
        covariance = np.mean([found['_widths'] for found in lenders[:SPOT_WIDTH_COUNT]], axis=0) if lenders else None
        covarianceOf[index] = covariance
        # the same in the local frame of Q, taken to each place where it is used (`_placed`)
        local = [np.linalg.solve(found['_toIndex'], np.linalg.solve(found['_toIndex'], found['_widths']).T)
                 for found in lenders[:SPOT_WIDTH_COUNT] if found.get('_toIndex') is not None]
        if localOf is not None:
            localOf[index] = np.mean(local, axis=0) if local and len(local) == min(len(lenders), SPOT_WIDTH_COUNT) \
                else None
        if covariance is None and keptOf is not None:
            def widths(found):
                return found['_widths'] if found.get('_widths') is not None else found.get('_kept')
            kept = sorted((found for found in group if widths(found) is not None
                           and significance(found) > SPOT_WIDTH_STRONG), key=significance, reverse=True)
            keptOf[index] = np.mean([widths(found) for found in kept[:SPOT_WIDTH_COUNT]], axis=0) if kept else None
        if any(found['_spot'] is not None for found in group):
            for found in group:
                if found['_spot'] is not None:
                    strong = bool(np.isfinite(found['intensity']) and significance(found) > 3.0)
                    found['masked'] = _shareOf(found['_spot'], _placed(found, (localOf or {}).get(index), covariance),
                                               strong, found['masked'])
        for found in group:
            found.pop('_spot', None)
            found.pop('_widths', None)
            found.pop('_kept', None)
    return covarianceOf


def _trimRecord(region, taken, centre):
    """What `_trimShares` needs of a peak that gave the pixel-steps `taken` of its `region` away: both cut to the region,
    where they begin in the cut, and the centre of the spot (fractional step, row and column of the cut)."""
    where = np.nonzero(region)
    low = np.array([int(a.min()) for a in where])
    box = tuple(slice(a, int(b.max()) + 1) for a, b in zip(low, where))
    return {'region': np.array(region[box]), 'taken': np.array(taken[box]), 'low': low,
            'centre': np.asarray(centre, dtype=float)}


def _trimShares(results, covarianceOf, localOf=None):
    """'trimmed' of the measured spot: the share of the Gaussian of the file's spot covariance
    (see `_spotShares`), at the spot's centre, on the pixel-steps of the region that were given away to a neighbour, as
    'masked' is the share on the masked ones. Where the file has no covariance, the share of the Gaussian of the radii
    stays (it is about three times wider than a real spot on DMC, and so says more)."""
    for found in results:
        record = found.pop('_trim', None)
        covariance = _placed(found, (localOf or {}).get(found.get('fileIndex')), covarianceOf.get(found.get('fileIndex')))
        if record is None or covariance is None:
            continue
        inverse = np.linalg.inv(covariance)
        d = np.indices(record['region'].shape, dtype=float) + np.reshape(record['low'] - record['centre'], (3, 1, 1, 1))
        density = np.exp(-0.5 * np.einsum('i...,ij,j...->...', d, inverse, d))
        whole = float(density[record['region']].sum())
        if whole > 0:
            found['trimmed'] = float(density[record['taken']].sum() / whole)


def _summedOver(result):
    """Whether the intensity of a result is the sum over its region less what was given away to a neighbour, and its 'trimmed'
    the share of its spot given away, so that it is short by that: the ellipsoid and the box. shape sums too (completed
    for masked pixel-steps by `_completeness`, not for those given away), and gaussian where it
    used that sum (sumUsed); but their 'trimmed' is the share of the spot's measured shape, which for two spots within about
    eight rows is the moments of both (centre half-way, rows four to eight times too wide): 0.5 for each, with I correct. They
    wait for a 'trimmed' of the spot itself. Elsewhere gaussian's intensity is the integral of the Gaussian fitted to what is
    left, and 'trimmed' a note. adaptive where no reflection was located took the box's sum and its 'trimmed'."""
    return result.get('method') in ('ellipsoid', 'box') or (result.get('method') == 'adaptive'
                                                            and result.get('trimmed') is not None)


def _trimmedOut(result):
    """The flag 'trimmed', with the consequences of masked: more than MASKED_LIMIT of the spot given away to a neighbour
    where the intensity is a sum over what is left (`_summedOver`)."""
    return _summedOver(result) and (result.get('trimmed') or 0.0) > MASKED_LIMIT


def _canTrim(row):
    """Whether the method of a result or of a row of `merge` gives pixel-steps away to a neighbour and has 'trimmed':
    ellipsoid, box, shape and gaussian; profile, intArea and adaptive do not."""
    return row.get('method') in ('ellipsoid', 'box', 'shape', 'gaussian')


def _regionCovariance(axes, geo, peakSigmas):
    """The covariance in steps, rows and columns of the Gaussian of a region whose unit half axes are the columns of `axes`
    (offsets in A3 in degrees, in the angle in the plane in radians and in height in metres), at peakSigmas of them: the
    radii of the ellipsoid (its `shadow`) or the half widths of the window of the box family. To first order, with the mean
    step of the scan and the mean pixel of the detector, signs included."""
    sizes = [float(np.mean(np.diff(geo[name]))) if len(geo[name]) > 1 else 1.0 for name in ('a3', 'angle', 'height')]
    toIndex = np.array([[1.0 / sizes[0], 0.0, 0.0], [0.0, 0.0, 1.0 / sizes[2]], [0.0, 1.0 / sizes[1], 0.0]])
    half = toIndex @ np.asarray(axes, dtype=float)
    return half @ half.T / float(peakSigmas) ** 2


#: wideSpot: a result of the box family or the ellipsoid whose spot, with the shape of the strong spots of its file, has less
#: than this share in the peak region of its method, net of what the method's background takes of it: a warning. The
#: windows of the box family widen to the spot (`_widened`); this is where they could not (a neighbour drew one in, the
#: scan or the panel ends) and in the ellipsoid, whose radii are fixed.
WIDE_SPOT_SHARE = 0.98

#: (box family) the half windows reach this many standard deviations of the spot where that is wider than the radii
#: (`_widened`); 0 leaves the windows of the radii
WIDEN_SIGMAS = 4.0


def _widthLenders(records):
    """The strong spots of a file that lend their own shapes, for `_neighbourShape`: (gamma, nu, covariance, None) of the
    whole and unmasked ones (strong), failing those of any one strong with its own shape (ownStrong)."""
    def of(which):
        return [(r['gamma'], r['nu'], np.asarray(r['own'][1], dtype=float), None) for r in records
                if r is not None and r['own'] is not None and r[which]]
    return of('strong') or of('ownStrong')


def _spotShapeOf(record, lenders):
    """The covariance (A3 in degrees, row, column) a window of the box family follows: the spot's own where it is strong
    (ownStrong), else that of the strong spots of its file weighted by distance on the panel (`_neighbourShape`); None
    without a record or a shape to take."""
    if record is None or not WIDEN_SIGMAS > 0:
        return None
    if record['ownStrong'] and record['own'] is not None:
        return np.asarray(record['own'][1], dtype=float)
    if lenders:
        return np.asarray(_neighbourShape({'gamma': record['gamma'], 'nu': record['nu'], 'predicted': None},
                                          lenders)[1], dtype=float)
    return None


def _spotHalves(record, lenders):
    """WIDEN_SIGMAS standard deviations of the shape `_spotShapeOf` gives, in A3 (degrees), the angle (radians) and the
    height, through the pixels of a unit there (record['toPixels']); None without one."""
    covariance = _spotShapeOf(record, lenders)
    if covariance is None:
        return None
    toGeo = np.linalg.inv(np.asarray(record['toPixels'], dtype=float))
    return WIDEN_SIGMAS * np.sqrt(np.clip(np.diag(toGeo @ covariance @ toGeo.T), 0.0, None))


def _widerWindows(records, lenders, peak):
    """(box family) The half widths (A3 in degrees, the angle in radians, the height) the map of the detector's background
    leaves out round each reflection whose window widens (`_widened`), so that its spot is not in its own background:
    {key of the hkl: its `_spotHalves`} of the spots of `records` ({key: record}) wider than the radii (WIDEN_SIGMAS of
    their shape beyond `peak` widths of the region of the radii, record['start'], on an axis); empty where none is."""
    wider = {}
    for key, record in records.items():
        covariance = _spotShapeOf(record, lenders)
        if covariance is None:
            continue
        if np.any(WIDEN_SIGMAS * np.sqrt(np.clip(np.diag(covariance), 0.0, None))
                  > peak * np.sqrt(np.diag(np.asarray(record['start'], dtype=float)))):
            wider[key] = _spotHalves(record, lenders)
    return wider


def _widened(record, lenders, halves, geo, place, height, ends, fixed=(False, False, False)):
    """(box family) The half widths of the window (A3 in degrees, angle in radians, height), each the larger of `halves`
    (those of the radii) and WIDEN_SIGMAS standard deviations of the spot: its own shape where it is strong (ownStrong),
    else that of the strong spots of its file weighted by distance on the panel (`lenders`, `_neighbourShape`), through
    the pixels of a unit there (record['toPixels']). Not wider than the scan holds round place['a3'] with the background
    ends (`ends`, as `integrate` adds them), nor than the panel holds round place['gamma'] and `height`; the axes `fixed`
    (set by hand) as given. `halves` where there is no record or no shape to take."""
    halves = np.asarray(halves, dtype=float)
    spot = _spotHalves(record, lenders)
    if spot is None:
        return halves
    step = abs(float(geo['step'] or 0.0))
    room = min(place['a3'] - np.min(geo['a3']), np.max(geo['a3']) - place['a3']) + 0.5 * step
    if ends:
        room = min(room / (1.0 + ends), room - 2.0 * step)
    rooms = np.array([room,
                      min(place['gamma'] - np.min(geo['angle']), np.max(geo['angle']) - place['gamma']),
                      min(height - np.min(geo['height']), np.max(geo['height']) - height)], dtype=float)
    wide = np.maximum(halves, np.minimum(spot, rooms))
    return np.where(np.asarray(fixed, dtype=bool) | ~np.isfinite(wide), halves, wide)


def _rectangleShare(covariance, rows, columns, edges=None, points=48):
    """The share of a Gaussian of `covariance` (A3 in degrees, row, column) about 0 within +-rows and +-columns (pixels),
    and, with `edges` (A3 in degrees, ascending), in each interval between them: midpoints on the rectangle (cut at 8
    standard deviations), the A3 part given the row and the column exactly."""
    from scipy.special import ndtr
    covariance = np.asarray(covariance, dtype=float)
    across = covariance[1:, 1:]
    halves = np.minimum([float(rows), float(columns)], 8.0 * np.sqrt(np.diag(across)))
    if not np.all(halves > 0):
        return 0.0 if edges is None else np.zeros(len(edges) - 1)
    grid = np.meshgrid(*[((np.arange(points) + 0.5) / points * 2.0 - 1.0) * h for h in halves], indexing='ij')
    at = np.stack([g.ravel() for g in grid])
    inverse = np.linalg.inv(across)
    mass = (np.exp(-0.5 * np.einsum('in,ij,jn->n', at, inverse, at)) * float(np.prod(2.0 * halves / points))
            / (2.0 * np.pi * np.sqrt(np.linalg.det(across))))
    if edges is None:
        return float(mass.sum())
    mean = covariance[0, 1:] @ inverse @ at
    spread = np.sqrt(max(covariance[0, 0] - covariance[0, 1:] @ inverse @ covariance[1:, 0], 1e-12 * covariance[0, 0]))
    below = ndtr((np.asarray(edges, dtype=float)[None, :] - mean[:, None]) / spread)
    return mass @ np.diff(below, axis=1)


def _ballShare(covariance, reach2, points=160):
    """P(x^T x <= reach2) for x Gaussian about 0 with this covariance: in its principal axes, midpoints over the two
    narrower ones (as far as the ball reaches, 6 standard deviations at most), the widest exactly."""
    from scipy.special import erf
    variances = np.clip(np.linalg.eigvalsh(np.asarray(covariance, dtype=float)), 1e-300, None)       # ascending
    halves = np.minimum(6.0, np.sqrt(reach2 / variances[:2]))
    z = [((np.arange(points) + 0.5) / points * 2.0 - 1.0) * h for h in halves]
    w = [np.exp(-0.5 * v ** 2) / np.sqrt(2.0 * np.pi) * (2.0 * h / points) for v, h in zip(z, halves)]
    left = reach2 - variances[0] * z[0][:, None] ** 2 - variances[1] * z[1][None, :] ** 2
    return float(w[0] @ erf(np.sqrt(np.clip(left, 0.0, None) / (2.0 * variances[2]))) @ w[1])


def _windowShare(found, covariance, toPixels, spotA3=None):
    """The share of a Gaussian spot of `covariance` (A3 in degrees, row, column), at the centre of the region of a result of
    the box family or the ellipsoid, that its intensity holds: what is in the peak region less what the background takes
    of it. box and adaptive: the steps of the peak window, less the line through the background ends as `_box` draws it
    (every pixel-step taken as good); profile: the rows and columns (its Gaussian holds all of A3); intArea: the rows and
    columns, and A3 from the first to the last step used, about the fitted centre; ellipsoid: u <= 1, less the mean of the
    shell out to its edge times the volume of the peak. toPixels: `_toPixels` at the reflection. None where the result
    does not say its region. spotA3: the A3 (degrees) of the spot's centre where it is not at the centre of the region
    (`_heldShare`); profile takes what a Gaussian of the spot's width fitted d off holds of it, exp(-d^2 / (4 var_A3)),
    d from the centre it was fitted at: the spot's own where the centre is free, the prediction where it is held."""
    method, region = found.get('method'), found.get('region') or {}
    covariance = np.asarray(covariance, dtype=float)

    def off(reference):
        return 0.0 if spotA3 is None else (float(spotA3) - float(reference) + 180.0) % 360.0 - 180.0
    if method == 'ellipsoid':
        if region.get('shadow') is None:
            return None
        shell = float(region.get('shell', SHELL))
        toUnits = np.linalg.inv(toPixels @ np.asarray(region['shadow'], dtype=float))
        inUnits = toUnits @ covariance @ toUnits.T
        d = off(found['a3'])
        if d == 0.0:
            inside, ball = _ballShare(inUnits, 1.0), _ballShare(inUnits, shell ** 2)
        else:
            # the spot off the centre: the shares of fixed Gaussian draws (seed 0), to about 1e-3
            u = (np.random.default_rng(0).multivariate_normal(toUnits @ np.array([d, 0.0, 0.0]), inUnits, 200000)
                 ** 2).sum(axis=1)
            inside, ball = float(np.mean(u <= 1.0)), float(np.mean(u <= shell ** 2))
        return inside - (ball - inside) / (shell ** 3 - 1.0)
    curve, halves = found.get('curve'), region.get('halves')
    if curve is None or halves is None or found.get('lineOrigin') is None:
        return None
    rows, columns = abs(float(toPixels[1, 2])) * halves[2], abs(float(toPixels[2, 1])) * halves[1]
    if method == 'profile':
        d = off(found['a3'] if found.get('centre') is None else found['centre'])
        return _rectangleShare(covariance, rows, columns) * float(np.exp(-d * d / (4.0 * covariance[0, 0])))
    a3 = np.asarray(curve['a3'], dtype=float)
    used = np.asarray(curve['used']) > 0
    if not used.any():
        return None
    if method == 'intArea':
        centre = found.get('centre')
        reference = float(found['lineOrigin'] if centre is None or not np.isfinite(centre) else centre)
        x = a3[used] - reference - off(reference)
        return float(_rectangleShare(covariance, rows, columns, [x.min(), x.max()])[0])
    half = found.get('window') or found.get('a3HalfWidth')
    if half is None:
        return None
    x = a3 - float(found['lineOrigin'])
    width = np.abs(np.gradient(a3)) if len(a3) > 1 else np.ones(1)
    order = np.argsort(x)
    edges = np.concatenate([[x[order[0]] - 0.5 * width[order[0]]], 0.5 * (x[order][1:] + x[order][:-1]),
                            [x[order[-1]] + 0.5 * width[order[-1]]]])
    share = np.empty(len(x))
    share[order] = _rectangleShare(covariance, rows, columns, edges - off(found['lineOrigin']))
    peak, ends = used & (np.abs(x) <= half), used & (np.abs(x) > half)
    total = float(share[peak].sum())
    if ends.any() and peak.any() and found.get('_ends'):
        twoSided = bool((x[ends] < 0).any() and (x[ends] > 0).any())
        design = np.column_stack([np.ones(ends.sum()), x[ends]]) if twoSided else np.ones((ends.sum(), 1))
        atPeak = np.column_stack([np.ones(peak.sum()), x[peak]])[:, :design.shape[1]]
        weight = np.deg2rad(width)
        total -= float((weight[peak] @ atPeak @ np.linalg.pinv(design)) @ (share[ends] / weight[ends]))
    return total


def _wideSpots(results, spotsOf):
    """windowShare and wideSpot of the results of the box family and the ellipsoid. windowShare: `_windowShare` with the
    covariance of the strong spots of the file, their own shapes (`_shapeFirst`; the whole and unmasked ones, failing those
    any strong one) weighted by one over the square of their distance on the panel (`_neighbourShape`: a strong reflection
    has its own); None where the file has no strong spot with a shape of its own, where the result has no intensity or no
    record (splitPeaks off), and for two parts the split-peak rule adds. wideSpot: windowShare below WIDE_SPOT_SHARE.
    spotsOf: {file index: {key of the hkl: (gamma, nu, toPixels, own covariance or None, strong, ownStrong)}}, made in
    `integrate`."""
    lenders = _shareLenders(spotsOf)
    for found in results:
        if found.get('method') not in ('box', 'profile', 'intArea', 'adaptive', 'ellipsoid'):
            continue
        spot = spotsOf.get(found.get('fileIndex'), {}).get(_key(found['hkl']))
        lending = lenders.get(found.get('fileIndex'))
        share = None
        if spot is not None and lending and '_split' not in found and np.isfinite(found['intensity']):
            covariance = _neighbourShape({'gamma': spot[0], 'nu': spot[1], 'predicted': None}, lending)[1]
            try:
                share = _windowShare(found, covariance, np.asarray(spot[2], dtype=float))
            except (ValueError, np.linalg.LinAlgError):
                share = None
        found['windowShare'] = float(share) if share is not None and np.isfinite(share) else None
        found['wideSpot'] = bool(found['windowShare'] is not None and found['windowShare'] < WIDE_SPOT_SHARE)


def _neighbourFlags(results, covarianceOf, keptOf=None, localOf=None):
    """'neighbour' by what of a neighbour is in the peak region: the Gaussian of the file's spot
    covariance at the neighbour's centre, summed over the region, times the neighbour's measured intensity (none below 0),
    against this reflection's sigma; where the neighbour has no measured intensity, 1 % of its mass. The region: the box
    family's peak window (adaptive's last one), the ellipsoid's peak after it gave away the overlap. Without the covariance
    of the file (a file with only a close pair, common on ZEBRA), that of its strong spots that gave pixel-steps away, from
    what they kept (`keptOf`, `_spotShares`); without that, the Gaussian of the method's own region, as for 'trimmed'
    (`_regionCovariance`), which is wider than a real spot: of a neighbour whose centre is outside the region it puts more
    inside, and errs towards 'neighbour', the safe side. Without any, or without a sigma, the
    flag stays that of the centre. A neighbour whose centre was in the peak and that leaves less than this there is
    'neighbourInBackground'."""
    measured = dict(((found.get('fileIndex'), _key(found['hkl'])), found) for found in results)
    for found in results:
        close = found.pop('_close', None)
        covariance = _placed(found, (localOf or {}).get(found.get('fileIndex')), covarianceOf.get(found.get('fileIndex')))
        if covariance is None:
            covariance = (keptOf or {}).get(found.get('fileIndex'))
        if covariance is None and close is not None:
            covariance = close.get('own')
        if close is None or covariance is None or not np.isfinite(found['sigma']):
            continue
        if 'region' in close:
            region, low = close['region'], np.asarray(close['low'], dtype=float)
        else:
            half = found.get('window') or found.get('a3HalfWidth')
            good = np.unpackbits(close['good'], count=int(np.prod(close['shape']))).reshape(close['shape']).astype(bool)
            region, low = good & (np.abs(close['a3'] - found['lineOrigin']) <= half)[:, None, None], np.zeros(3)
        if not region.any():
            continue
        inverse = np.linalg.inv(covariance)
        volume = (2.0 * np.pi) ** 1.5 * float(np.sqrt(np.linalg.det(covariance)))
        at = np.array([a.astype(float) for a in np.nonzero(region)]) + low[:, None]
        inPeak = []
        for hkl, centre in close['others']:
            d = at - np.reshape(centre, (3, 1))
            share = float(np.exp(-0.5 * np.einsum('in,ij,jn->n', d, inverse, d)).sum() / volume)
            other = measured.get((found.get('fileIndex'), _key(hkl)))
            if other is not None and np.isfinite(other['intensity']):
                left, limit = share * max(float(other['intensity']), 0.0), found['sigma']
            else:
                left, limit = share, 0.01
            if left > limit:
                inPeak.append((left / limit, hkl))
        was = found.get('neighbour')
        found['neighbour'] = max(inPeak)[1] if inPeak else None
        if found['neighbour'] is not None and found.get('neighbourInBackground') is not None \
                and np.allclose(found['neighbourInBackground'], found['neighbour']):
            found['neighbourInBackground'] = None
        if found['neighbour'] is None and was is not None and found.get('neighbourInBackground') is None:
            found['neighbourInBackground'] = was


def _closeOthers(chosen, others, othersQ, geo, cut, rows, columns):
    """The other reflections `chosen` (indices of `others`) where they are in `cut`: [(hkl, fractional (step, row, column)
    of the cut)], beyond its ends as its steps and the panel go on."""
    close = []
    for j in chosen:
        there = _place(othersQ[j], geo)
        if there is not None:
            close.append(([float(v) for v in others[j]], np.array([
                _goingOn(cut.a3, there['a3']),
                _goingOn(geo['height'], geo['offset'] + geo['radius'] * np.tan(there['nu'])) - rows[0],
                _goingOn(geo['angle'], there['gamma']) - columns[0]])))
    return close


def _goingOn(values, value):
    """The fractional index at which `values` is `value`, as `_indexOf`, and beyond the ends as the last two go on."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    v, i = values[order], np.arange(len(values), dtype=float)[order]
    inside = float(np.interp(value, v, i))
    if len(v) < 2 or v[0] <= value <= v[-1]:
        return inside
    if value < v[0]:
        return inside + (value - v[0]) * (i[1] - i[0]) / (v[1] - v[0])
    return inside + (value - v[-1]) * (i[-1] - i[-2]) / (v[-1] - v[-2])


def _box(cut, centre, half, background):
    """Sum of a box, with a background linear in A3 fitted to the steps of the
    window further than `half` (degrees) from `centre`."""
    perStep = cut.y.sum(axis=(1, 2))
    variance = cut.variance.sum(axis=(1, 2))
    used = cut.good.sum(axis=(1, 2))
    x = cut.a3 - centre
    peak = (np.abs(x) <= half) & (used > 0)
    ends = (np.abs(x) > half) & (used > 0)
    pixels = cut.good.shape[1] * cut.good.shape[2]
    answer = {'count': int(used[peak].sum()), 'background': 0.0,
              'masked': 1.0 - (used + (0 if getattr(cut, 'taken', None) is None else cut.taken.sum(axis=(1, 2))))[
                  np.abs(x) <= half].sum() / float(max((np.abs(x) <= half).sum() * pixels, 1)),
              'intensity': float('nan'), 'sigma': float('nan'), '_spot': None, '_widths': None}
    if not flatPanel.CYLINDER:
        # (ZEBRA) said every time, so that adaptive's second box, with a window that has a background, clears the flag
        answer['noBackground'] = False
    if not peak.any():
        return answer, None
    if background and not ends.any() and not flatPanel.CYLINDER:
        # (ZEBRA) the window is wider than the scan: no background, and so no intensity (never a background of 0)
        answer.update(background=float('nan'), noBackground=True)
        return answer, None
    # the estimate is linear in the per-step sums, so its variance follows
    # from the coefficients each of them enters with
    coefficient = np.where(peak, cut.weight, 0.0)
    if ends.any() and background:
        twoSided = (x[ends] < 0).any() and (x[ends] > 0).any()
        design = np.column_stack([np.ones(ends.sum()), x[ends]]) if twoSided else np.ones((ends.sum(), 1))
        atPeak = np.column_stack([np.ones(peak.sum()), x[peak]])[:, :design.shape[1]]
        solve = np.linalg.pinv(design)                              # per-pixel background from the ends
        coefficient[ends] = -((cut.weight[peak] * used[peak]) @ atPeak @ solve) / used[ends]
        line = solve @ (perStep[ends] / used[ends])
        answer['background'] = float(line[0])
        answer['slope'] = float(line[1]) if twoSided else 0.0
    answer['intensity'] = float(coefficient @ perStep)
    answer['sigma'] = float(np.sqrt(coefficient ** 2 @ np.maximum(variance, cut.unit ** 2)
                                    + cut.mapVariance(coefficient[:, None, None])))
    order = np.argsort(cut.a3)
    middle = getattr(cut, 'centrePixel', None) or ((cut.good.shape[1] - 1) / 2.0, (cut.good.shape[2] - 1) / 2.0)
    # pixel-steps given away to a neighbour (`_trimBox`) are not masked: out of the region of the spot (a spot with more
    # than MASKED_LIMIT of it given away lends no widths: the branch of `integrate`)
    taken = getattr(cut, 'taken', None)
    window = np.broadcast_to((np.abs(x) <= half)[:, None, None], cut.good.shape)
    answer['_spot'], answer['_widths'] = _spotRecord(
        cut, window if taken is None else window & ~taken,
        (float(np.interp(centre, cut.a3[order], np.arange(len(cut.a3), dtype=float)[order])),) + tuple(middle),
        answer['background'] + answer.get('slope', 0.0) * x,
        bool(ends.any() and background and answer['intensity'] > SPOT_WIDTH_STRONG * answer['sigma']))
    return answer, (x, perStep, variance, used, peak, ends)


def _gaussianOnLine(x, area, centre, width, level, slope):
    return area * np.exp(-0.5 * ((x - centre) / width) ** 2) / (abs(width) * np.sqrt(2.0 * np.pi)) \
        + level + slope * x


def _profile(cut, centre, half, step, badFitP, numerical=False, flat=False):
    """Area of a Gaussian on a linear background fitted to the rocking curve
    of the box. The error of the area is that of the counts; a fit that the counts reject (pValue below badFitP) is
    flagged badFit, and `_rejected` says whether the fit may lend its width (`located`): it ran off, or chi2 > CHI2_LIMIT.

    With `numerical` the fit only supplies the background: the intensity is
    the integral of the rocking curve over the whole A3 window minus that of
    the fitted line, as pyzebra's int_area does. The peak need not be a
    Gaussian for that, so a large chi2 does not make it a bad fit.

    Two things are not pyzebra's. The integral is the trapezoidal one, not
    Simpson's: a rocking curve here is about one A3 step wide, and Simpson's
    alternating weights (4/3, 2/3) then make the result depend on which kind
    of point the maximum falls on -- 8 % low on (1 1 0) of the tutorial
    crystal. And the error is that of the counts summed plus that of the
    line; pyzebra's sqrt(area) depends on the scale of the intensities."""
    from scipy.optimize import curve_fit
    box, curve = _box(cut, centre, half, True)
    noEnds = bool(box.get('noBackground'))
    if noEnds:
        # (ZEBRA) the window is wider than the scan: the line of the fit may carry the background itself (`_sides`)
        box, curve = _box(cut, centre, half, False)
    answer = dict(box, intensity=float('nan'), sigma=float('nan'), badFit=True, _rejected=True,
                  centre=None, width=None, chi2=None, dof=None, pValue=None, noPeak=True)
    if noEnds:
        answer.update(background=float('nan'), noBackground=True, backgroundSteps=(0, 0))
    if curve is None:
        return answer
    x, perStep, variance, used, peak, _ends = curve
    kept = used > 0
    if kept.sum() < 6:
        return answer
    pixels = float(used.max())
    x, y = x[kept], perStep[kept] * pixels / used[kept]
    fixed = cut.fixed.sum(axis=(1, 2))[kept] * pixels / used[kept]
    floor = cut.unit ** 2
    variance = np.maximum(variance[kept] * (pixels / used[kept]) ** 2, floor)
    level = box['background'] * pixels
    above = np.clip(y - level, 0.0, None) * (np.abs(x) <= half)
    start = [np.rad2deg(box['intensity']) if np.isfinite(box['intensity']) else 0.0, 0.0, 0.5 * half, level, 0.0]
    if above.sum() > 0:
        start[1] = float(above @ x / above.sum())
        start[2] = float(np.clip(np.sqrt(above @ (x - start[1]) ** 2 / above.sum()), 0.5 * step, half))
    # With the background on one side only (the other side holds a neighbour)
    # its slope is not determined, and left free it takes up the flank of the
    # neighbour: the level alone is fitted then.
    model = _gaussianOnLine if not flat else (lambda x, a, c, w, level: _gaussianOnLine(x, a, c, w, level, 0.0))
    if flat:
        start = start[:4]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')     # a fit that fails is reported as badFit
            best, _covariance = curve_fit(model, x, y, p0=start, sigma=np.sqrt(variance),
                                          absolute_sigma=True, maxfev=4000)
            # Errors taken from the counts themselves pull a fit down, low
            # points weighing most. Take them from the fitted curve and fit
            # once more.
            variance = np.maximum((model(x, *best) + fixed) * cut.unit * pixels / used[kept], floor)
            best, covariance = curve_fit(model, x, y, p0=best, sigma=np.sqrt(variance),
                                         absolute_sigma=True, maxfev=4000)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return answer
    if flat:
        best = np.append(best, 0.0)
        wider = np.zeros((5, 5))
        wider[:4, :4] = covariance
        covariance = wider
    width = abs(float(best[2]))
    dof = len(x) - (4 if flat else 5)
    chi2 = float(np.sum((y - _gaussianOnLine(x, *best)) ** 2 / variance) / dof)
    pValue = _pValue(chi2, dof)
    sigma = float(np.sqrt(covariance[0, 0])) if np.isfinite(covariance[0, 0]) else float('nan')
    jacobian = np.empty((len(x), 5))
    for index in range(5):
        step_ = 1e-6 * max(abs(best[index]), 1e-6)
        moved = np.array(best, dtype=float)
        moved[index] += step_
        jacobian[:, index] = (_gaussianOnLine(x, *moved) - _gaussianOnLine(x, *best)) / step_
    perStepWeight = np.zeros(len(used))
    if np.all(np.isfinite(covariance)):
        # the fit is linear in the points to first order: the area moves by (C J^T W dy)_0
        perStepWeight[kept] = (covariance @ (jacobian / variance[:, None]).T)[0] * pixels / used[kept]
    mapped = cut.mapVariance(perStepWeight[:, None, None])
    answer.update({
        'intensity': float(np.deg2rad(best[0])),
        'sigma': float(np.deg2rad(np.sqrt(sigma ** 2 + mapped))),
        'centre': float(best[1] + centre), 'width': width, 'chi2': chi2, 'dof': dof, 'pValue': pValue,
        'background': float(best[3] / pixels), 'slope': float(best[4] / pixels), 'count': int(used[kept].sum())})
    ranOff = bool(not np.isfinite(sigma) or abs(best[1]) > half or width > half or width < 0.5 * step)
    answer.update(badFit=bool(ranOff or (pValue is not None and pValue < badFitP)),
                  _rejected=bool(ranOff or chi2 > CHI2_LIMIT))
    # A peak that is not significant cannot say where it is or how wide: the
    # free fit then follows the noise, and its error can be anything. (A peak
    # that is there and is no Gaussian, chi2 large, is another matter.)
    answer['noPeak'] = bool(not np.isfinite(sigma) or abs(best[1]) > half or width > half
                            or width < 0.5 * step or not answer['intensity'] > 3.0 * answer['sigma'])
    if numerical:
        from scipy.integrate import trapezoid
        order = np.argsort(x)
        xr, ys, vs = np.deg2rad(x[order]), y[order], variance[order]
        line = best[3] + best[4] * x[order]
        # trapezoid weights, for the error of the sum
        edges = np.concatenate([[xr[0]], 0.5 * (xr[1:] + xr[:-1]), [xr[-1]]])
        weights = np.diff(edges)
        # The line comes from the same points that are summed, so the two
        # errors are not independent. To first order the fitted parameters
        # move by C J^T W dy, which makes the result linear in the points:
        # I = sum_i c_i y_i with c = w - W J C g, g picking out what the line
        # contributes to the integral.
        ofLine = np.zeros(5)
        ofLine[3], ofLine[4] = trapezoid(np.ones_like(xr), x=xr), trapezoid(x[order], x=xr)
        jacobian = np.empty((len(xr), 5))
        for index in range(5):
            step_ = 1e-6 * max(abs(best[index]), 1e-6)
            moved = np.array(best, dtype=float)
            moved[index] += step_
            jacobian[:, index] = (_gaussianOnLine(x[order], *moved) - _gaussianOnLine(x[order], *best)) / step_
        finite = bool(np.all(np.isfinite(covariance)))
        coefficient = weights - (jacobian @ (covariance @ ofLine)) / vs if finite else weights
        perStepWeight = np.zeros(len(used))
        perStepWeight[np.flatnonzero(kept)[order]] = coefficient * pixels / used[kept][order]
        answer.update({
            'intensity': float(trapezoid(ys - line, x=xr)),
            'sigma': float(np.sqrt(coefficient ** 2 @ vs + cut.mapVariance(perStepWeight[:, None, None]))),
            'badFit': bool(not finite or abs(best[1]) > half), '_rejected': bool(not finite or abs(best[1]) > half)})
    if noEnds:
        _sides(answer, x, best[1], width)
    return answer


def _sides(answer, x, centre, width):
    """(ZEBRA) With the window wider than the scan a fit keeps its number when its line rests on at least SIDE_STEPS steps
    beyond SIDE_WIDTHS fitted widths on each side of the fitted peak (x and centre relative to the same origin); else no
    intensity and noBackground. The answer says which: backgroundFrom 'fit' and backgroundSteps (left, right)."""
    steps = (int(np.sum(x < centre - SIDE_WIDTHS * width)), int(np.sum(x > centre + SIDE_WIDTHS * width)))
    answer['backgroundSteps'] = steps
    if min(steps) >= SIDE_STEPS:
        answer.update(noBackground=False, backgroundFrom='fit')
    else:
        answer.update(intensity=float('nan'), sigma=float('nan'), background=float('nan'), noBackground=True,
                      badFit=True, _rejected=True)


def _fixedProfile(cut, centre, half, width, numerical=False, badFitP=BAD_FIT_P):
    """The fit of `_profile` with the centre at the predicted A3 and the
    width given: area, level and slope are then a linear least-squares problem
    and a reflection that is not there comes out as zero within its error. The error is that of the counts; badFit
    as in `_profile` (not for `numerical`, whose sum needs no Gaussian), `_rejected` where the error is not finite."""
    box, curve = _box(cut, centre, half, True)
    noEnds = bool(box.get('noBackground'))
    if noEnds:
        box, curve = _box(cut, centre, half, False)         # (ZEBRA) as in `_profile`
    answer = dict(box, intensity=float('nan'), sigma=float('nan'), badFit=True, _rejected=True,
                  centre=None, width=None, chi2=None, dof=None, pValue=None)
    if noEnds:
        answer.update(background=float('nan'), noBackground=True, backgroundSteps=(0, 0))
    if curve is None:
        return answer
    x, perStep, variance, used, _peak, _ends = curve
    kept = used > 0
    if kept.sum() < 4:
        return answer
    pixels = float(used.max())
    order = np.argsort(x[kept])
    x = x[kept][order]
    y = (perStep[kept] * pixels / used[kept])[order]
    fixed = (cut.fixed.sum(axis=(1, 2))[kept] * pixels / used[kept])[order]
    floor = cut.unit ** 2
    variance = np.maximum((variance[kept] * (pixels / used[kept]) ** 2)[order], floor)
    design = np.column_stack([np.exp(-0.5 * (x / width) ** 2) / (width * np.sqrt(2.0 * np.pi)),
                              np.ones_like(x), x])
    for _pass in range(2):
        weighted = design / variance[:, None]
        try:
            covariance = np.linalg.inv(design.T @ weighted)
        except np.linalg.LinAlgError:
            return answer
        best = covariance @ (weighted.T @ y)
        # as in the free fit: errors from the fitted curve, then once more
        variance = np.maximum((design @ best + fixed) * cut.unit * pixels / used[kept][order], floor)
        lastWeighted = weighted
    dof = max(len(x) - 3, 1)
    chi2 = float(np.sum((y - design @ best) ** 2 / variance) / dof)
    pValue = _pValue(chi2, dof)
    area, sigma = float(best[0]), float(np.sqrt(covariance[0, 0]))
    if numerical:
        from scipy.integrate import trapezoid
        xr = np.deg2rad(x)
        edges = np.concatenate([[xr[0]], 0.5 * (xr[1:] + xr[:-1]), [xr[-1]]])
        weights = np.diff(edges)
        ofLine = np.array([0.0, trapezoid(np.ones_like(xr), x=xr), trapezoid(x, x=xr)])
        coefficient = weights - (design @ (covariance @ ofLine)) / variance
        perStepWeight = np.zeros(len(used))
        perStepWeight[np.flatnonzero(kept)[order]] = coefficient * pixels / used[kept][order]
        intensity = float(trapezoid(y - best[1] - best[2] * x, x=xr))
        error = float(np.sqrt(coefficient ** 2 @ variance + cut.mapVariance(perStepWeight[:, None, None])))
    else:
        perStepWeight = np.zeros(len(used))
        perStepWeight[np.flatnonzero(kept)[order]] = (covariance @ lastWeighted.T)[0] * pixels / used[kept][order]
        intensity = float(np.deg2rad(area))
        error = float(np.deg2rad(np.sqrt(sigma ** 2 + cut.mapVariance(perStepWeight[:, None, None]))))
    rejected = bool(not np.isfinite(error))
    answer.update({'intensity': intensity, 'sigma': error, 'centre': float(centre), 'width': float(width),
                   'chi2': chi2, 'dof': dof, 'pValue': pValue, 'background': float(best[1] / pixels),
                   'slope': float(best[2] / pixels), 'count': int(used[kept].sum()),
                   'badFit': bool(rejected or (not numerical and pValue is not None and pValue < badFitP)),
                   '_rejected': rejected, 'constrained': True})
    if noEnds:
        _sides(answer, x, 0.0, width)
    return answer


def _ellipsoid(cut, u, shell):
    """Sum of the pixel-steps with u <= 1, minus what the same number of
    pixel-steps holds on average in the shell 1 < u <= shell^2."""
    weight = cut.weight[:, None, None]
    inside = (u <= 1.0)
    ring = (u > 1.0) & (u <= shell ** 2) & cut.good
    used = inside & cut.good
    answer = {'count': int(used.sum()), 'background': 0.0, 'intensity': float('nan'),
              'sigma': float('nan'), 'masked': 1.0 - used.sum() / float(max(inside.sum(), 1))}
    if not used.any():
        return answer
    total = float((weight * cut.y)[used].sum())
    variance = float((weight ** 2 * np.maximum(cut.variance, 0.0))[used].sum())
    width = float(np.broadcast_to(weight, used.shape)[used].sum())
    weights = np.where(used, weight, 0.0)
    if ring.any():
        answer['background'] = float(cut.y[ring].mean())
        variance += width ** 2 * max(float(cut.variance[ring].sum()), cut.unit ** 2) / ring.sum() ** 2
        weights = weights - np.where(ring, width / ring.sum(), 0.0)
    variance += cut.mapVariance(weights)
    answer['intensity'] = total - width * answer['background']
    answer['sigma'] = float(np.sqrt(max(variance, (cut.unit * cut.weight.mean()) ** 2)))
    # where the spot is along A3, for `_ubOffsets`: the centroid of the net counts of each step in the region, and their rms
    net = np.clip((weight * (cut.y - answer['background']) * used).sum(axis=(1, 2)), 0.0, None)
    if net.sum() > 0:
        middle = float(net @ cut.a3 / net.sum())
        answer['_a3Spot'] = (middle, float(np.sqrt(net @ (cut.a3 - middle) ** 2 / net.sum())))
    answer['_spot'], answer['_widths'] = _spotRecord(
        cut, inside, np.array(np.unravel_index(int(np.argmin(u)), u.shape), dtype=float), answer['background'],
        bool(ring.any() and answer['intensity'] > SPOT_WIDTH_STRONG * answer['sigma']))
    return answer


def _reaches(cut, centre, half, level, axis):
    """Whether a peak whose window the scan cuts is itself cut: is the rocking
    curve still above the background where the scan ends?

    The window is generous -- it is sized for the widest peak the radii allow
    -- so a scan ending inside it has usually not touched the peak. The two
    steps next to the end are compared with the top of the curve: below 5 %
    of it the peak is whole. A peak too weak to say (top below five times its
    own error) is taken as cut."""
    used = cut.good.sum(axis=(1, 2))
    have = used > 0
    if have.sum() < 3:
        return True
    perPixel = cut.y.sum(axis=(1, 2))[have] / used[have] - level
    error = np.sqrt(cut.variance.sum(axis=(1, 2))[have]) / used[have]
    x = cut.a3[have] - centre
    top = int(np.argmax(perPixel))
    if not perPixel[top] > 5.0 * max(error[top], cut.unit / used[have][top]):
        return True
    order = np.argsort(x)
    ends = []
    if centre - half < axis.min():
        ends.append(order[:2])
    if centre + half > axis.max():
        ends.append(order[-2:])
    return any(perPixel[end].mean() > 0.05 * perPixel[top] for end in ends)


# ---------------------------------------------------------------------------
# (ZEBRA) The region from the shape of the spot: 'shape' and 'gaussian'
# ---------------------------------------------------------------------------

def _gaussianShare(reach, degrees):
    """P(chi2 with `degrees` degrees of freedom <= reach^2): for degrees 3 the share of a 3D Gaussian within u <= reach."""
    from scipy.stats import chi2
    return float(chi2.cdf(reach ** 2, degrees))


def _toPixels(geo, column, row=None):
    """The matrix that turns a displacement in the coordinates of `_extent` (A3 in degrees, the angle across the panel in
    radians, the height on the panel in metres) into one in (A3 in degrees, row, column), at this column (and on DMC's
    cylinder this row)."""
    slope = float(np.interp(column, np.arange(len(geo['angle'])), np.gradient(geo['angle'])))
    if 'panel' in geo:
        rise = geo['panel'].size[1]
    else:
        rise = float(np.interp(row, np.arange(len(geo['height'])), np.gradient(geo['height'])))
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0 / rise], [0.0, 1.0 / slope, 0.0]])


def _startShape(geo, seen, place, functionals, radii, peak):
    """The predicted (A3, row, column), the matrix of `_toPixels` there, and the covariance in (A3, row, column) that makes
    the ellipsoid of the radii the region u <= peak: where the search and the shape start, and the shape when there is no other."""
    toPixels = _toPixels(geo, seen['column'], seen['row'])
    predicted = np.array([seen['a3'], seen['row'], seen['column']], dtype=float)
    shadow = toPixels @ np.array(functionals) @ (_axes(place['lab']) * radii) / peak
    return predicted, toPixels, shadow @ shadow.T


def _searchPeak(data, geo, predicted, start, reachA3, pixels, significance=SEARCH_SIGNIFICANCE, margin=None, rivals=None):
    """(ZEBRA) The peak round a prediction. The window: A3 within reachA3 degrees and `pixels` rows and columns either way of
    `predicted` (A3, row, column), as far as the scan and the panel go. Widths are those of `start`, the covariance of the region
    of the radii. The counts, smoothed with a Gaussian of half the widths, have their largest value at the peak; its centre is the
    centroid of what is above the background within 2 widths of it, the background the mean from 3 to 3.5 widths, cut out of the
    scan round each centroid again until it holds still (so that the edge of the window does not hold it back). The peak needs
    I/sigma above `significance` within 3 widths (background from 3 to 4.5), and its centre must stay within the window. A
    second peak, 4 widths or more away, as significant and at least a fifth as strong, makes two peaks. Its centre may lie a
    width of the region beyond the window, or with `margin` (A3, rows, columns) that far beyond reachA3 and `pixels`.
    rivals: the other reflections predicted round it (n x 3, A3, row, column); only the pixel-steps nearer `predicted` than
    any of them, in the metric of `start`, are its own (`_nearer`): two spots closer than the region are not averaged into
    one centre between them.

    Returns {'centre': (A3, row, column) or None, 'significance': I/sigma of the first, 'twoPeaks': bool}."""
    from scipy.ndimage import gaussian_filter
    none = {'centre': None, 'significance': float('nan'), 'twoPeaks': False}
    size = data['counts'].shape
    steps = _span(geo['a3'], predicted[0], reachA3)[:2]
    rows = (max(int(round(predicted[1])) - pixels, 0), min(int(round(predicted[1])) + pixels + 1, size[1]))
    columns = (max(int(round(predicted[2])) - pixels, 0), min(int(round(predicted[2])) + pixels + 1, size[2]))
    if rows[0] >= rows[1] or columns[0] >= columns[1]:
        return none
    cut = _Cut(data, geo, steps, rows, columns)
    good = cut.good
    if good.sum() < 30:
        return none
    grid = [cut.a3[:, None, None], np.arange(*rows)[None, :, None], np.arange(*columns)[None, None, :]]
    inverse = np.linalg.inv(start)

    def u2(centre):
        d = [g - c for g, c in zip(grid, centre)]
        return np.broadcast_to(sum(inverse[i, j] * d[i] * d[j] for i in range(3) for j in range(3)), cut.y.shape)

    def at(index):
        return np.array([cut.a3[index[0]], rows[0] + index[1], columns[0] + index[2]], dtype=float)

    widthsOf = np.sqrt(np.diag(start)) if margin is None else np.asarray(margin, dtype=float)
    low = np.array([min(cut.a3.min(), cut.a3.max()), rows[0], columns[0]]) - widthsOf
    high = np.array([max(cut.a3.min(), cut.a3.max()), rows[1] - 1, columns[1] - 1]) + widthsOf
    if margin is not None:
        # the window in A3 is reachA3 either way of the prediction, not its outermost steps (DMC steps 0.3 degree: within
        # 0.5 degree lie three, and a peak 0.3 degree off sat on the last of them)
        low[0] = min(low[0], float(predicted[0]) - reachA3 - widthsOf[0])
        high[0] = max(high[0], float(predicted[0]) + reachA3 + widthsOf[0])

    partition = None if rivals is None or not len(rivals) else (np.asarray(predicted, dtype=float),
                                                                np.asarray(rivals, dtype=float).reshape(-1, 3))

    def refine(centre):
        return _centroid(data, geo, centre, start, low, high, partition)

    def measure(centre):
        return _peakSum(data, geo, centre, start)

    step = abs(geo['step']) or 1.0
    widths = np.sqrt(np.diag(start)) / np.array([step, 1.0, 1.0])
    smooth = gaussian_filter(np.where(good, cut.y, cut.y[good].mean()), 0.5 * widths, mode='nearest')
    smooth = np.where(good, smooth, -np.inf)
    if partition is not None:
        smooth = np.where(_nearer(grid, partition[0], partition[1], inverse), smooth, -np.inf)
        if not np.isfinite(smooth).any():
            return none
    first = refine(at(np.unravel_index(int(np.argmax(smooth)), smooth.shape)))
    one = None if first is None else measure(first)
    if one is None or not one[0] > significance * one[1]:
        return dict(none, significance=float(one[0] / one[1]) if one else float('nan'))
    if partition is not None:
        # the counts (smoothed with a quarter of the widths, which keeps two spots 3 rms apart two maxima) rise from it
        # toward the dividing line with a rival: that rival's flank, not a peak of its own
        fine = np.where(good, gaussian_filter(np.where(good, cut.y, cut.y[good].mean()), 0.25 * widths, mode='nearest'),
                        -np.inf)
        if _risesToRival(fine, first, partition, inverse, cut.a3, rows, columns):
            return dict(none, significance=float(one[0] / one[1]))
    answer = {'centre': tuple(float(v) for v in first), 'significance': float(one[0] / one[1]), 'twoPeaks': False}
    far = u2(first) > 16.0
    if (far & np.isfinite(smooth)).any():
        second = refine(at(np.unravel_index(int(np.argmax(np.where(far, smooth, -np.inf))), smooth.shape)))
        two = None if second is None else measure(second)
        if two is not None and float((second - first) @ inverse @ (second - first)) > 16.0 \
                and two[0] > significance * two[1] and two[0] > 0.2 * one[0]:
            answer.update(centre=None, twoPeaks=True)
    return answer


def _centroid(data, geo, centre, covariance, low, high, partition=None):
    """The centre of a peak from near `centre`: the centroid of what is above the background (the mean from 3 to 3.5
    widths) within 2 widths, cut out round each centroid again until it holds still; None where it leaves low..high.
    partition: (this reflection's prediction, the other ones' (n x 3)); only the pixel-steps nearer the first, in the
    metric of `covariance`, count (`_nearer`)."""
    widthsOf = np.sqrt(np.diag(covariance))
    inverse = np.linalg.inv(covariance)
    for _round in range(15):
        cells = _cells(data, geo, centre, covariance, 3.5)
        if cells is None:
            return None
        near, d, distance = cells
        good = near.good
        if partition is not None:
            good = good & _nearer([x + c for x, c in zip(d, centre)], partition[0], partition[1], inverse)
        ring = good & (distance > 9.0)
        if ring.sum() < 10:
            return None
        above = np.where(good & (distance <= 4.0), np.clip(near.y - near.y[ring].mean(), 0.0, None)
                         * near.weight[:, None, None], 0.0)
        if not above.sum() > 0:
            return None
        shift = np.array([float((above * np.broadcast_to(x, above.shape)).sum() / above.sum()) for x in d])
        centre = centre + shift
        if (np.abs(shift) / widthsOf).max() < 0.02:
            break
    return centre if np.all(centre >= low) and np.all(centre <= high) else None


def _risesToRival(smooth, centre, partition, inverse, a3, rows, columns, points=41):
    """Whether the smoothed counts (`smooth`, on the steps a3, rows and columns of the window) rise from `centre`
    toward the dividing line with the nearest of the other predictions (partition: this reflection's prediction, the
    others'; the metric `inverse`): higher where the line from it to that prediction leaves its part than at it, or
    `centre` not in its part at all."""
    mine, others = (np.asarray(v, dtype=float) for v in partition)
    centre = np.asarray(centre, dtype=float)
    apart = others - centre
    nearest = others[int(np.argmin(np.einsum('ni,ij,nj->n', apart, inverse, apart)))]
    line = centre[None, :] + np.linspace(0.0, 1.0, points)[:, None] * (nearest - centre)[None, :]
    own = _nearer([line[:, 0], line[:, 1], line[:, 2]], mine, others, inverse)
    if not own[0]:
        return True
    line = line[:int(np.argmin(own)) if not own.all() else points]
    from scipy.ndimage import map_coordinates
    a3 = np.asarray(a3, dtype=float)
    order = np.argsort(a3)
    # linear between the pixel-steps (a masked one, -inf, makes the points beside it not finite: left out)
    with np.errstate(invalid='ignore'):
        values = map_coordinates(smooth, [np.interp(line[:, 0], a3[order], np.arange(len(a3), dtype=float)[order]),
                                          line[:, 1] - rows[0], line[:, 2] - columns[0]], order=1, mode='nearest')
    values = values[np.isfinite(values)]
    return bool(len(values) > 1 and values[-1] > values[0])


def _nearer(points, mine, rivals, inverse):
    """Whether each place of `points` ([A3, row, column], broadcastable) is at least as near `mine` as every one of
    `rivals` (n x 3), in the metric `inverse`: the partition of `_trimBox`, between predictions."""
    def u2(c):
        return sum(inverse[i, j] * (points[i] - c[i]) * (points[j] - c[j]) for i in range(3) for j in range(3))
    shape = np.broadcast(*points).shape
    own = u2(mine)
    answer = np.ones(shape, dtype=bool)
    for other in rivals:
        answer &= np.broadcast_to(own <= u2(other), shape)
    return answer


def _peakSum(data, geo, centre, covariance):
    """(I, sigma) within 3 widths of centre, the background from 3 to 4.5; None where there is none."""
    cells = _cells(data, geo, centre, covariance, 4.5)
    if cells is None:
        return None
    part = _shapeSum(cells[0], cells[2], 3.0, 4.5)
    if not (np.isfinite(part['intensity']) and part['sigma'] > 0):
        return None
    return part['intensity'], part['sigma']


def _twoMaxima(data, geo, centre, covariance, own, significance=SEARCH_SIGNIFICANCE):
    """The split-peak rule: the two largest maxima within SPLIT_REACH widths of `centre` (A3, row, column), the widths those
    of `covariance`, the shape of a spot: the largest of the counts smoothed with SPLIT_SMOOTH of them, and the largest
    local maximum of those at least SPLIT_LEAST from it (u), on the grid of steps and pixels (a centroid would pull two
    parts that overlap into one). They are two where both have I/sigma above `significance`, the weaker at least
    SPLIT_RATIO of the stronger, the smoothed counts above the background between them drop below SPLIT_DIP of the
    smaller and by SPLIT_DIP_SIGMAS of their error, and one of them is within `own` widths of centre. Between them: on the
    line in their frame where both are in one; else only in the frames between them, at the pixel the line crosses there,
    and in frames next to each other never (a narrow tilted spot on steps wider than it is a maximum in every frame, at
    another row in each, as on a ZEBRA test file). Each of the two falls back along A3 to both sides
    (SPLIT_FALL): a powder line through every frame is no spot. Returns None or
    {'first', 'second' (A3, row, column), 'separation' (u), 'ratio' (I of the weaker over the stronger), 'dip'}."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    cells = _cells(data, geo, centre, covariance, SPLIT_REACH)
    if cells is None:
        return None
    cut, d, u2 = cells
    good = cut.good
    if good.sum() < 30:
        return None
    inverse = np.linalg.inv(covariance)
    origin = np.array([cut.a3[0], cut.rows[0], cut.columns[0]], dtype=float)
    step = abs(geo['step']) or 1.0
    widths = np.sqrt(np.diag(covariance)) / np.array([step, 1.0, 1.0])
    kernel = SPLIT_SMOOTH * widths
    smooth = gaussian_filter(np.where(good, cut.y, cut.y[good].mean()), kernel, mode='nearest')
    smooth = np.where(good & (u2 <= SPLIT_REACH ** 2), smooth, -np.inf)
    # the variance of the smoothed counts: that of the counts smoothed with a kernel 1/sqrt(2) as wide, times the sum of
    # the squares of the kernel (1 / (2 sqrt(pi) s) along an axis where it is s wide, at most 1)
    spread = gaussian_filter(np.where(good, cut.variance, 0.0), kernel / np.sqrt(2.0), mode='nearest') * \
        float(np.prod(np.minimum(1.0, 1.0 / (2.0 * np.sqrt(np.pi) * np.maximum(kernel, 1e-9)))))
    peaks = np.isfinite(smooth) & (smooth >= maximum_filter(smooth, size=3, mode='nearest'))

    def at(index):
        return np.array([cut.a3[index[0]], cut.rows[0] + index[1], cut.columns[0] + index[2]], dtype=float)

    def index(point):
        a3 = int(np.argmin(np.abs(cut.a3 - point[0])))
        return (a3,) + tuple(int(np.clip(round(point[i] - origin[i]), 0, smooth.shape[i] - 1)) for i in (1, 2))

    def u(a, b):
        return float(np.sqrt(max((a - b) @ inverse @ (a - b), 0.0)))

    first = at(np.unravel_index(int(np.argmax(smooth)), smooth.shape))
    shifted = [x - (f - c) for x, f, c in zip(d, first, centre)]
    fromFirst = np.broadcast_to(sum(inverse[i, j] * shifted[i] * shifted[j] for i in range(3) for j in range(3)),
                                smooth.shape)
    far = np.where(peaks & (fromFirst > SPLIT_LEAST ** 2), smooth, -np.inf)
    if not np.isfinite(far).any():
        return None
    second = at(np.unravel_index(int(np.argmax(far)), far.shape))
    if min(u(first, centre), u(second, centre)) > own:
        return None
    one, two = _peakSum(data, geo, first, covariance), _peakSum(data, geo, second, covariance)
    if one is None or two is None or not (one[0] > significance * one[1] and two[0] > significance * two[1]):
        return None
    ratio = min(one[0], two[0]) / max(one[0], two[0])
    if ratio < SPLIT_RATIO:
        return None
    ring = good & (u2 > 16.0) & (u2 <= SPLIT_REACH ** 2)
    level = float(np.median(np.where(ring, smooth, np.nan)[ring])) if ring.any() else 0.0
    reachA3 = SPLIT_REACH * np.sqrt(covariance[0, 0])
    pad = np.ceil(3.0 * kernel[1:]).astype(int) + 1

    def falls(point):
        # the smoothed counts at the pixel of `point` along A3, from the scan as far as SPLIT_REACH widths each way; the
        # background of the detector added back where the cut took it off (it is the same in every frame), so that only
        # how they change along A3 counts
        low, high = _span(geo['a3'], point[0], reachA3, 1)[:2]
        pixel = [int(round(point[i])) for i in (1, 2)]
        rows = (max(pixel[0] - pad[0], 0), min(pixel[0] + pad[0] + 1, data['counts'].shape[1]))
        columns = (max(pixel[1] - pad[1], 0), min(pixel[1] + pad[1] + 1, data['counts'].shape[2]))
        along = _Cut(data, geo, (low, high), rows, columns)
        if not along.good.any():
            return False
        raw = np.where(along.good, along.y + along.fixed, (along.y + along.fixed)[along.good].mean())
        profile = gaussian_filter(raw, kernel, mode='nearest')[:, pixel[0] - rows[0], pixel[1] - columns[0]]
        k = int(np.argmin(np.abs(along.a3 - point[0])))
        height = smooth[index(point)] - level
        sides = [side for side in (profile[:k], profile[k + 1:]) if len(side)]
        return bool(sides) and height > 0 and all(profile[k] - side.min() >= SPLIT_FALL * height for side in sides)

    if not (falls(first) and falls(second)):
        return None
    frames = sorted((index(first)[0], index(second)[0]))
    if frames[1] - frames[0] == 1:
        return None
    if frames[0] == frames[1]:
        line = [index(first + t * (second - first)) for t in np.linspace(0.2, 0.8, 13)]
    else:
        along = [(cut.a3[k] - first[0]) / (second[0] - first[0]) for k in range(frames[0] + 1, frames[1])]
        line = [(k,) + index(first + t * (second - first))[1:] for k, t in zip(range(frames[0] + 1, frames[1]), along)]
    bottom = line[int(np.argmin([smooth[i] for i in line]))]
    lower = min((index(first), index(second)), key=lambda i: smooth[i])
    top = smooth[lower] - level
    if not top > 0:
        return None
    dip = float((smooth[bottom] - level) / top)
    depth = (smooth[lower] - smooth[bottom]) / np.sqrt(max(spread[lower] + spread[bottom], 1e-300))
    if dip >= SPLIT_DIP or depth < SPLIT_DIP_SIGMAS:
        return None
    return {'first': first, 'second': second, 'separation': u(first, second), 'ratio': float(ratio), 'dip': dip,
            'intensities': (float(one[0]), float(two[0]))}


def _splitSays(splitting, data, geo, peak):
    """The split-peak rule on the results of one file, [(found, record of `_shapeFirst`)]: the covariance of a spot from
    the strong spots of the file other than the reflection itself and those within SPLIT_REACH of it (`_neighbourShape`;
    SPLIT_SPOTS at least, else splitTested False), the two maxima round its peak (the one the search found, else the
    prediction; `_twoMaxima`, one of them within `peak` widths), and what the second one is:
        'neighbour'  a predicted reflection: the displacement between the two maxima is that between the two predictions,
                     either way round, within SPLIT_MATCH widths along each axis; the number is not changed
        'near'       none, but a reflection is predicted within SPLIT_REACH of the reflection or of the maximum away from
                     its centre (a neighbour whose place the UB gives wrong, seen from its own spot): flagged
                     (secondMaximum), not changed
        'notInteger' none near, but the hkl is not integer and no propagation vector was given: a satellite whose other
                     arms are not known; flagged, not changed (as in the DMC check without them)
        'merged'     none near: flagged, and the two are summed at the end (`_splitApply`); share is the intensity of the
                     maximum further from the centre over that of both, offset its place less that of the other
    A result that is merged lends no width to the others (`located`)."""
    strongs = [(id(record), np.asarray(record['own'][0], dtype=float), np.linalg.inv(record['own'][1]),
                (record['gamma'], record['nu'], record['own'][1], None))
               for _found, record in splitting if record['strong']]
    for found, record in splitting:
        centre = record['predicted'] if record['found'] is None else record['found']
        # a strong spot within SPLIT_REACH of the reflection lends no shape: it may be its other part, or a neighbour
        # whose moments take in both (two parts asked as two reflections lend each other the shape of the pair)
        lending = [shape for who, middle, inverse, shape in strongs
                   if who != id(record) and (middle - centre) @ inverse @ (middle - centre) > SPLIT_REACH ** 2]
        found.update(splitTested=len(lending) >= SPLIT_SPOTS, secondMaxima=None, secondMaximum=False)
        if not found['splitTested']:
            continue
        covariance = _neighbourShape(record, lending)[1]
        two = _twoMaxima(data, geo, centre, covariance, peak)
        if two is None:
            continue
        widths = np.sqrt(np.diag(covariance))[:, None]
        delta = (two['second'] - two['first'])[:, None]
        offsets, valid = record['offsets'], record['gap'] > SAME_Q
        reach = np.sqrt(np.maximum(np.einsum('in,ij,jn->n', offsets, np.linalg.inv(covariance), offsets), 0.0))
        match = valid & ((np.abs(delta - offsets) <= SPLIT_MATCH * widths).all(axis=0)
                         | (np.abs(delta + offsets) <= SPLIT_MATCH * widths).all(axis=0))
        near = valid & (reach <= SPLIT_REACH)
        neighbour = record['others'][np.flatnonzero(match)[np.argmin(reach[match])]] if match.any() else None
        closest = record['others'][np.flatnonzero(near)[np.argmin(reach[near])]] if near.any() else None
        if neighbour is None and closest is None:
            # seen from the maximum away from the centre: a reflection predicted within SPLIT_REACH of it is that one's spot
            inverse = np.linalg.inv(covariance)
            far = max((two['first'], two['second']), key=lambda p: float((p - centre) @ inverse @ (p - centre)))
            fromFar = (record['predicted'] - far)[:, None] + offsets
            reachFar = np.sqrt(np.maximum(np.einsum('in,ij,jn->n', fromFar, inverse, fromFar), 0.0))
            nearFar = valid & (reachFar <= SPLIT_REACH)
            if nearFar.any():
                closest = record['others'][np.flatnonzero(nearFar)[np.argmin(reachFar[nearFar])]]
        action = 'neighbour' if neighbour is not None else ('near' if closest is not None else 'merged')
        if action == 'merged' and not record['satellitesKnown'] and \
                np.abs(np.asarray(found['hkl'], dtype=float) - np.round(np.asarray(found['hkl'], dtype=float))).max() > 1e-3:
            action = 'notInteger'
        inverse = np.linalg.inv(covariance)
        own, other = (0, 1) if (two['first'] - centre) @ inverse @ (two['first'] - centre) <= \
            (two['second'] - centre) @ inverse @ (two['second'] - centre) else (1, 0)
        places, sums = (two['first'], two['second']), two['intensities']
        found['secondMaxima'] = {
            'first': tuple(float(v) for v in two['first']), 'second': tuple(float(v) for v in two['second']),
            'separation': two['separation'], 'ratio': two['ratio'], 'dip': two['dip'],
            'neighbour': None if neighbour is None else [float(v) for v in neighbour],
            'near': None if closest is None else [float(v) for v in closest],
            'share': float(sums[other] / (sums[own] + sums[other])),
            'offset': tuple(float(v) for v in places[other] - places[own]), 'action': action}
        found['secondMaximum'] = action != 'neighbour'
        if action == 'merged':
            found['_split'] = (data, geo, two['first'], two['second'], covariance, sums[1] / sums[0])


def _splitApply(found, peak, shell):
    """The two parts of a reflection the split-peak rule merged, summed (`_splitSum`), in place of the method's number;
    chi2, dof, pValue and badFit None (no fit gave it), completeness what the sum was divided by, covariance the shape
    summed with (shapeFrom 'neighbours'). Where the sum cannot be
    made (the region misses the panel, no background) the method's number stays and action is 'notSummed'."""
    data, geo, first, second, covariance, ratio = found.pop('_split')
    made = _splitSum(data, geo, first, second, covariance, ratio, peak, shell)
    if made is None or not made[1] > 0 or not np.isfinite(made[0]['intensity']):
        found['secondMaxima']['action'] = 'notSummed'
        return
    part, share, cut, inside = made
    used = inside & cut.good
    found.update(intensity=float(part['intensity'] / share), sigma=float(part['sigma'] / share),
                 background=float(part['background']), count=int(part['count']), masked=float(part['masked']),
                 chi2=None, dof=None, pValue=None, badFit=None, completeness=float(share),
                 noBackground=bool(part.get('noBackground')),
                 # the shape summed with, of the strong spots round it (never the moments of both parts: not a reference)
                 covariance=np.array(covariance, dtype=float), shapeFrom='neighbours')
    found['_map'] = cut.mapShare(used)
    found['curve'] = {'kind': 'ellipsoid', 'a3': cut.a3.copy(), 'y': np.where(used, cut.y, 0.0).sum(axis=(1, 2)),
                      'sigma': np.sqrt(np.where(used, cut.variance, 0.0).sum(axis=(1, 2))), 'used': used.sum(axis=(1, 2)),
                      'background': float(part['background']), 'model': None, 'predicted': float(found['a3']),
                      'centre': float(0.5 * (first[0] + second[0])),
                      'half': float(peak * np.sqrt(covariance[0, 0]) + 0.5 * abs(second[0] - first[0])), 'blocked': []}
    found['F2'] = found['intensity'] / found['lorentz']
    found['sigmaF2'] = found['sigma'] / found['lorentz']


def _splitSum(data, geo, first, second, covariance, ratio, peak, shell):
    """The two parts of a split reflection summed: the pixel-steps within `peak` widths of either maximum, the background
    the mean of those from `peak` to `shell` widths of the nearer one; divided by the share of the two Gaussians of this
    covariance (the second `ratio` times the first) that this holds, as `_completeness`. Returns the result of `_ellipsoid`
    with that, the share, the cut and the pixel-steps summed; None where they miss the panel."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    middle = 0.5 * (first + second)
    reach = shell + float(np.max(np.abs(second - first) / (2.0 * np.sqrt(np.diag(covariance)))))
    cells = _cells(data, geo, middle, covariance, reach)
    if cells is None:
        return None
    cut, d, _u2 = cells
    inverse = np.linalg.inv(covariance)

    def u2of(point):
        x = [v - (p - m) for v, p, m in zip(d, point, middle)]
        return np.broadcast_to(sum(inverse[i, j] * x[i] * x[j] for i in range(3) for j in range(3)), cut.y.shape)

    one, two = u2of(first), u2of(second)
    nearer = np.minimum(one, two)
    part = _shapeSum(cut, nearer, peak, shell)
    norm = (2.0 * np.pi) ** 1.5 * np.sqrt(np.linalg.det(covariance)) / (180.0 / np.pi)
    density = (np.exp(-0.5 * one) + ratio * np.exp(-0.5 * two)) / (1.0 + ratio) / norm
    weight = np.broadcast_to(cut.weight[:, None, None], nearer.shape)
    inside, ring = nearer <= peak ** 2, (nearer > peak ** 2) & (nearer <= shell ** 2)
    share = float((weight * density)[inside].sum() - weight[inside].sum() * density[ring].mean()) if ring.any() else 0.0
    return part, share, cut, inside


def _fitShape(data, geo, centre, covariance, peak, shell):
    """(ZEBRA) Centre and covariance of a spot from a free 3D Gaussian fitted on the pixel-steps the scan and the panel have
    within u <= shell, twice (the second time in the region of the first fit): for a spot that the scan or the panel cuts,
    whose moments would be those of the part that is there. None where the fit fails."""
    for _round in range(2):
        cells = _cells(data, geo, centre, covariance, shell)
        if cells is None:
            return None
        cut, d, u2 = cells
        part, fitted = _gaussian3d(data, cut, d, u2, covariance, peak, shell, True, BAD_FIT_P)
        # a fit the counts reject by its chi2 (badFit) still gives the shape: at the counts of a strong spot a few per cent
        # of non-Gaussian shape reject any Gaussian, cut or not; sheets are rejected inside `_gaussian3d`
        if fitted is None or part.get('noBackground') or part['_rejected'] or not np.isfinite(part['intensity']):
            return None
        centre, covariance = centre + part['shift'], part['covariance']
    return centre, covariance


def _cells(data, geo, centre, covariance, reach):
    """The block of the scan that holds the ellipsoid u <= reach round centre (A3 in degrees, row, column), the displacement
    of every pixel-step from the centre along the three (broadcastable), and u^2; None if it misses the panel."""
    half = reach * np.sqrt(np.diag(covariance))
    steps = _span(geo['a3'], centre[0], half[0], 1)[:2]
    size = data['counts'].shape
    rows = (max(int(np.floor(centre[1] - half[1])), 0), min(int(np.ceil(centre[1] + half[1])) + 1, size[1]))
    columns = (max(int(np.floor(centre[2] - half[2])), 0), min(int(np.ceil(centre[2] + half[2])) + 1, size[2]))
    if rows[0] >= rows[1] or columns[0] >= columns[1]:
        return None
    cut = _Cut(data, geo, steps, rows, columns)
    d = [(cut.a3 - centre[0])[:, None, None], (np.arange(*rows) - centre[1])[None, :, None],
         (np.arange(*columns) - centre[2])[None, None, :]]
    inverse = np.linalg.inv(covariance)
    u2 = sum(inverse[i, j] * d[i] * d[j] for i in range(3) for j in range(3))
    return cut, d, np.broadcast_to(u2, cut.y.shape)


def _spotShape(data, geo, centre, covariance, peak, shell, limits):
    """Centre and covariance (A3 in degrees, row, column) of a spot from its moments. The background is the mean of the
    shell peak < u <= shell; the first and second moments are those of what is above it within u <= peak, the second
    divided by what they are of the true ones for a Gaussian (`_keep`); and the region is drawn again round what they
    give until they hold still (0.1 %; 2 % after 60 rounds, as far as the noise lets them). limits: (where the search
    started, how far from there the centre may go, the smallest widths, the largest). None where that does not settle,
    or the spot is not as compact as that."""
    start, most, low, high = limits
    keep = _keep(peak, shell)
    for _round in range(61):
        cells = _cells(data, geo, centre, covariance, shell)
        if cells is None:
            return None
        cut, d, u2 = cells
        inside, ring = cut.good & (u2 <= peak ** 2), cut.good & (u2 > peak ** 2) & (u2 <= shell ** 2)
        if inside.sum() < 10 or ring.sum() < 10:
            return None
        w = np.where(inside, (cut.y - cut.y[ring].mean()) * cut.weight[:, None, None], 0.0)
        total = float(w.sum())
        if not total > 0:
            return None
        shift = np.array([float((w * x).sum()) for x in d]) / total
        x = [v - s for v, s in zip(d, shift)]
        found = np.array([[float((w * x[i] * x[j]).sum()) for j in range(3)] for i in range(3)]) / total / keep
        found += np.diag(np.clip(low ** 2 - np.diag(found), 0.0, None))     # not narrower than part of a step or pixel
        if not np.linalg.eigvalsh(found).min() > 0:
            return None
        # nor along any other short direction m of the grid of pixel-steps (A3 steps, rows, columns from -2 to 2):
        # m^T found m >= 1 in units of low. A covariance thin across a plane of the grid (a sheet; its diagonal can be fine)
        # puts its Gaussian on the pixel-steps of that plane only, and its share of a sum there has no bound; one thin in a
        # direction the grid does not follow (a narrow tilted streak) is summed well and keeps its moments
        scaled = found / np.outer(low, low)
        grid = np.array(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing='ij')).reshape(3, -1).T
        for m in sorted(grid[grid.any(axis=1)], key=lambda m: int(m @ m)):
            short = float(m @ scaled @ m)
            if short < 1.0:
                scaled = scaled + (1.0 - short) / float(m @ m) ** 2 * np.outer(m, m)
        found = scaled * np.outer(low, low)
        widths, before = np.sqrt(np.diag(found)), np.sqrt(np.diag(covariance))
        moved, grown = (np.abs(shift) / before).max(), np.abs(widths / before - 1.0).max()
        settled = (moved < 0.005 and grown < 0.001) or (_round == 60 and moved < 0.05 and grown < 0.02)
        centre, covariance = centre + shift, found
        if (np.abs(centre - start) > most).any() or (widths > high).any():
            return None
        if settled:
            return centre, covariance
    return None


def _keep(peak, shell):
    """For a 3D Gaussian, per axis: the second moment of the Gaussian less the mean of the shell peak < u <= shell, within
    u <= peak and over its weight there, in units of the true one. In units of the standard deviations the Gaussian has
    P5(peak) of x^2 and P3(peak) of weight within the ball (P the chi2 distribution), the shell its mean density."""
    level = (_gaussianShare(shell, 3) - _gaussianShare(peak, 3)) / (4.0 / 3.0 * np.pi * (shell ** 3 - peak ** 3))
    return (_gaussianShare(peak, 5) - level * 4.0 * np.pi * peak ** 5 / 15.0) / \
        (_gaussianShare(peak, 3) - level * 4.0 / 3.0 * np.pi * peak ** 3)


def _shapeSum(cut, u2, peak, shell):
    """`_ellipsoid` with u = u2 / peak^2: the sum within u <= peak less the mean of the shell out to `shell` times what was
    summed. No intensity, and noBackground, when the shell has no pixel-step that can be used."""
    found = _ellipsoid(cut, u2 / peak ** 2, shell / peak)
    if not (cut.good & (u2 > peak ** 2) & (u2 <= shell ** 2)).any():
        found.update(intensity=float('nan'), sigma=float('nan'), background=float('nan'), noBackground=True)
    return found


def _completeness(cut, u2, covariance, peak, shell, own=None):
    """What `_shapeSum` gives for a Gaussian of intensity 1 with this covariance at the centre, on the same pixel-steps
    (masked ones counted as if they were not): the share of a spot of this shape that the sum holds. Where the scan or the
    panel cuts the ellipsoid, the part of the Gaussian beyond is left out here too, so that the sum is completed by the
    Gaussian; such a result carries edgeA3 or edgeDetector. own: u^2 of the spot's covariance on the pixel-steps, when the
    region u2 is a wider one (`_region`); the share is then that of the spot in that region. Taken from the wider
    covariance instead it would be too small, as the spot lies more wholly inside than a Gaussian that wide (on ZEBRA's
    0.4 deg scans 4 to 8 % too high a result)."""
    spot = u2 if own is None else own
    density = np.exp(-0.5 * spot) / ((2.0 * np.pi) ** 1.5 * np.sqrt(np.linalg.det(covariance))) * (180.0 / np.pi)
    weight = np.broadcast_to(cut.weight[:, None, None], u2.shape)
    inside, ring = u2 <= peak ** 2, (u2 > peak ** 2) & (u2 <= shell ** 2)
    if not inside.any() or not ring.any():
        return float('nan')
    return float((weight * density)[inside].sum() - weight[inside].sum() * density[ring].mean())


def _gaussian3d(data, cut, d, u2, covariance, peak, shell, free, badFitP):
    """A Gaussian in (A3, row, column) on a flat background, fitted to the pixel-steps with u <= shell; the intensity is its
    volume. With `free` the centre and the covariance are fitted as well, from those given (the centre where d is 0);
    without, they are held, and intensity and background are fitted to the counts by Poisson maximum likelihood
    (`_poissonHeld`). In the free fit, as in `_profile`, the errors of the points are taken from the fitted model and the fit
    made once more. The error of the intensity is that of the counts; a free fit that the counts reject (pValue below
    badFitP) is flagged badFit, a held one only where HELD_P_FLAG says so; `_rejected` where the fit failed (the free one ran
    off or the held one has no finite error), and flagged badFit. Returns
    the answer and, on the pixel-steps fitted, the region and the model (or None)."""
    from scipy.linalg import solve_triangular
    from scipy.optimize import least_squares
    region = cut.good & (u2 <= shell ** 2)
    ring = region & (u2 > peak ** 2)
    answer = {'intensity': float('nan'), 'sigma': float('nan'), 'background': float('nan'), 'chi2': None, 'dof': None,
              'pValue': None, 'badFit': True, '_rejected': True, 'covariance': np.array(covariance, dtype=float),
              'shift': np.zeros(3)}
    if not ring.any():
        answer.update(noBackground=True, badFit=None)
        return answer, None
    y = cut.y[region]
    x = np.stack([np.broadcast_to(v, u2.shape)[region] for v in d])
    window = (slice(*cut.steps), slice(*cut.rows), slice(*cut.columns))
    eps = np.broadcast_to(data['normalization'][window[1:]][None] * data['monitor'][window[0]][:, None, None], u2.shape)[region]
    fixed = cut.fixed[region]
    level = float(cut.y[ring].mean())
    toDensity = (180.0 / np.pi) / (2.0 * np.pi) ** 1.5
    lower = np.linalg.cholesky(covariance)

    def bell(shift, lower):
        z = solve_triangular(lower, x - shift[:, None], lower=True)
        return np.exp(-0.5 * (z * z).sum(axis=0)) * toDensity / np.prod(np.diag(lower))

    def unpack(p):
        return p[1:4], np.array([[np.exp(p[4]), 0.0, 0.0], [p[5], np.exp(p[6]), 0.0], [p[7], p[8], np.exp(p[9])]])

    def model(p):
        return p[10] + p[0] * bell(*unpack(p))

    def varianceOf(values):
        return np.maximum(values + fixed, 1.0 / eps) / eps

    def mapped(perCell):
        weights = np.zeros(u2.shape)
        weights[region] = perCell
        return cut.mapVariance(weights)
    weight = float(np.mean(cut.weight))
    start = float(((y - level) * weight).sum())
    p = np.array([start, 0.0, 0.0, 0.0, np.log(lower[0, 0]), lower[1, 0], np.log(lower[1, 1]), lower[2, 0], lower[2, 1],
                  np.log(lower[2, 2]), level])
    fitted = None
    if free:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                variance = varianceOf(model(p))
                for _pass in range(2):
                    fit = least_squares(lambda q: (y - model(q)) / np.sqrt(variance), p, method='trf', x_scale='jac')
                    p, variance = fit.x, varianceOf(model(fit.x))
                jacobian = fit.jac
                errors = np.linalg.inv(jacobian.T @ jacobian)
            shift, low = unpack(p)
            # the widths 0.3 to 3 times those given in every direction, not only along the axes (the singular values of
            # lower^-1 low): a fit whose diagonal is fine can be a sheet, whose density on the pixel-steps has no bound
            given = np.sqrt(np.diag(covariance))
            ratios = np.linalg.svd(solve_triangular(lower, low, lower=True), compute_uv=False)
            if fit.success and np.all(np.abs(shift) <= peak * given) and np.all(ratios > 0.3) \
                    and np.all(ratios < 3.0) and np.isfinite(errors[0, 0]):
                residual = (y - model(p)) / np.sqrt(variance)
                dof = max(len(y) - 11, 1)
                chi2 = float(residual @ residual / dof)
                pValue = _pValue(chi2, dof)
                # to first order the intensity moves by -(errors J^T)_0 dy / sqrt(variance)
                extra = mapped(-(errors @ jacobian.T)[0] / np.sqrt(variance))
                answer.update({'intensity': float(p[0]), 'sigma': float(np.sqrt(errors[0, 0] + extra)),
                               'background': float(p[10]), 'chi2': chi2, 'dof': dof, 'pValue': pValue,
                               'badFit': bool(pValue is not None and pValue < badFitP), '_rejected': False,
                               'covariance': low @ low.T, 'shift': np.array(shift)})
                fitted = model(p)
        except (ValueError, np.linalg.LinAlgError):
            pass
        if fitted is not None:
            return answer, (region, fitted)
    # held: the shape given (and the fallback of a free fit that ran off)
    design = np.column_stack([bell(np.zeros(3), lower), np.ones_like(y)])
    if cut.mapped:
        held = _poissonHeld((y + fixed) * eps, design * eps[:, None], np.array([start, max(level, 0.0)]),
                            offset=fixed * eps, smooth=float(fixed.mean()) * eps)
    else:
        held = _poissonHeld(y * eps, design * eps[:, None], np.array([start, max(level, 0.0)]))
    if held is None:
        return answer, None
    best, error, chi2, perCount = held
    dof = max(len(y) - 2, 1)
    pValue = _pValue(chi2, dof)
    rejected = bool(free or not np.isfinite(error))
    answer.update({'intensity': float(best[0]),
                   'sigma': float(np.sqrt(error ** 2 + mapped(perCount * eps))),
                   'background': float(best[1]), 'chi2': chi2, 'dof': dof, 'pValue': pValue,
                   'badFit': bool(rejected or (HELD_P_FLAG and pValue is not None and pValue < badFitP)),
                   '_rejected': rejected})
    return answer, (region, design @ best)


def _poissonHeld(counts, design, start, offset=None, smooth=None):
    """(ZEBRA) Intensity and flat background of a spot of known shape: the counts n of the pixel-steps are Poisson with mean
    lambda = design @ (intensity, background), fitted by maximum likelihood (Fisher scoring, lambda kept above 0; the
    intensity may be negative). On ZEBRA's background of about 0.05 counts a pixel-step an error taken as at least one count,
    as a least-squares fit needs, makes the error of a weak spot several times its scatter. The error is that of the Fisher
    information at the fit with the intensity not below 0: where the middle has no counts, the most likely negative intensity
    takes lambda there to 0 and the information to infinity. chi2: Pearson's, sum (n - lambda)^2 / lambda over N - 2, which
    is 1 for Poisson counts at any level.

    With the background of the detector (`_detectorBackground`): `offset`, its counts in each pixel-step, is subtracted, and
    the fit is the least-squares one with the weights 1 / lambda of Fisher scoring, lambda = smooth + design @ theta, smooth
    being the map's mean level (in counts of each pixel-step) rather than the map itself. The estimate is then linear in the
    counts and in the map: the map of a pixel rests on a few counts on ZEBRA's background, and inside lambda that noise pulls
    the fit (by Jensen's inequality: the background by a fifth of its level and the intensity by half its error in a forward
    model; a level per pixel fitted with the map's counts in the likelihood still by a third). Returns ((intensity,
    background), error of the intensity, chi2, what each count enters the intensity with) or None; the map's own error is
    the caller's (`_Cut.mapVariance`)."""
    mapped = offset is not None
    offset = np.zeros(len(counts)) if offset is None else np.asarray(offset, dtype=float)
    smooth = offset if smooth is None else np.asarray(smooth, dtype=float)
    net = counts - offset
    floor = 1e-9 * max(float(design[:, 1].mean()), 1e-300)
    theta = np.array([float(start[0]), max(float(start[1]), float(net.mean() / design[:, 1].mean()), 1e-6)])
    if mapped:
        theta[1] = float(net.mean() / design[:, 1].mean())
    for _round in range(100):
        lam = np.maximum((smooth if mapped else 0.0) + design @ theta, floor)
        information = (design / lam[:, None]).T @ design
        try:
            if mapped:
                step = np.linalg.solve(information, design.T @ (net / lam)) - theta
            else:
                step = np.linalg.solve(information, design.T @ (counts / lam - 1.0))
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while t > 1e-6 and (smooth * mapped + design @ (theta + t * step) <= floor).any():
            t *= 0.5
        theta = theta + t * step
        if np.all(np.abs(t * step) <= 1e-7 * (np.abs(theta) + np.sqrt(np.abs(np.diag(np.linalg.pinv(information)))))):
            break
    lam = np.maximum(offset + design @ theta, floor)
    weight = np.maximum((smooth if mapped else 0.0) + design @ theta, floor)
    at = np.maximum((smooth if mapped else 0.0) + design @ np.maximum(theta, 0.0),
                    floor + 1e-3 * float(design[:, 1].mean()) * max(theta[1] if not mapped else 1.0, 1e-6))
    try:
        error = float(np.sqrt(np.linalg.inv((design / at[:, None]).T @ design)[0, 0]))
        perCount = (np.linalg.inv((design / weight[:, None]).T @ design) @ (design / weight[:, None]).T)[0]
    except np.linalg.LinAlgError:
        return None
    if mapped:
        # the least-squares estimate's own variance: what each count enters with, squared, times its mean (the map where a
        # pixel's is 0 is not below it); chi2 with the smooth lambda below, which the residuals' scatter is about
        error = float(np.sqrt(perCount ** 2 @ np.maximum(offset + design @ np.array([max(theta[0], 0.0), theta[1]]), 0.0)))
        lam = weight
    chi2 = float(((net - design @ theta) ** 2 / lam).sum() / max(len(counts) - 2, 1)) if mapped else         float(((counts - lam) ** 2 / lam).sum() / max(len(counts) - 2, 1))
    return theta, error, chi2, perCount


def _shapeFirst(data, geo, seen, place, functionals, radii, offsets, gap, peak, shell, strong, found=None, tryOwn=True,
                fitFrom=None):
    """The first pass of 'shape' and 'gaussian' for one reflection in one file: the region of the radii as the start (the
    ellipsoid of the radii is u <= peak), the spot's own shape where it settles, whether it is strong enough to keep it
    ('ownStrong': I/sigma above `strong` with it), and whether it is also whole and unmasked enough to give it to others
    ('strong'). fitFrom: where the moments do not settle, the Gaussian is fitted only to a spot with I/sigma at least this
    in the region of the radii (None: always). The split-peak rule of the other methods needs only the strong spots, and
    the fits of the weak ones took most of its time (DMC 12105: 25 fits below 5 sigma, 125 of 167 s, none of them
    strong)."""
    predicted, toPixels, start = _startShape(geo, seen, place, functionals, radii, peak)
    reach = peak * np.sqrt(np.diag(start))
    low = np.array([0.5 * (geo['step'] or 1.0), 0.5, 0.5])
    record = {'predicted': predicted, 'toPixels': toPixels, 'start': start, 'offsets': toPixels @ offsets, 'gap': gap,
              'gamma': float(seen['gamma']), 'nu': float(seen['nu']), 'own': None, 'ownStrong': False, 'strong': False,
              'found': None if found is None else np.asarray(found, dtype=float)}
    # from the peak the search found, where it found one
    origin = predicted if found is None else np.asarray(found, dtype=float)
    if not tryOwn:
        return record                   # the search found no peak: it is not strong, and has no shape of its own
    own = _spotShape(data, geo, origin, start, peak, shell, (origin, reach, low, 2.0 * reach))
    over = peak
    if (own is None or any(_shapeEdges(data, geo, own[0], own[1], peak))) and \
            (fitFrom is None or _significant(data, geo, origin, start, peak, shell, fitFrom)):
        # moments that do not settle, or that are those of the part of a spot the scan or the panel has: a fitted Gaussian
        fitted = _fitShape(data, geo, origin if own is None else own[0], start if own is None else own[1], peak, shell)
        if fitted is not None:
            own, over = fitted, shell
    record['ownShared'] = False
    if own is not None and offsets is not None and np.size(offsets):
        # a centre nearer another reflection's prediction than its own is that reflection's spot: no shape of its own
        others = predicted[:, None] + record['offsets'][:, np.asarray(gap) > SAME_Q]
        if others.shape[1] and not _nearer(list(np.asarray(own[0], dtype=float)), predicted, others.T,
                                           np.linalg.inv(start)):
            own = None
        elif others.shape[1]:
            # another reflection's prediction in the region the shape was taken over (u <= peak of the moments, u <= shell
            # of a fit): the shape is that of both spots, not its own
            apart = others - np.asarray(own[0], dtype=float)[:, None]
            if (np.einsum('in,ij,jn->n', apart, np.linalg.inv(own[1]), apart) <= over ** 2).any():
                own, record['ownShared'] = None, True
    if own is not None:
        record['own'] = own
        cells = _cells(data, geo, own[0], own[1], shell)
        if cells is not None:
            part = _shapeSum(cells[0], cells[2], peak, shell)
            edges = _shapeEdges(data, geo, own[0], own[1], peak)
            record['ownStrong'] = bool(np.isfinite(part['intensity']) and part['intensity'] > strong * part['sigma'])
            record['strong'] = record['ownStrong'] and not any(edges) and part['masked'] <= MASKED_LIMIT
    return record


def _significant(data, geo, centre, covariance, peak, shell, least):
    """Whether the sum in the ellipsoid u <= peak of this centre and covariance has I/sigma at least `least`."""
    cells = _cells(data, geo, centre, covariance, shell)
    if cells is None:
        return False
    part = _shapeSum(cells[0], cells[2], peak, shell)
    return bool(np.isfinite(part['intensity']) and part['intensity'] >= least * part['sigma'])


def _shapeEdges(data, geo, centre, covariance, peak):
    """Whether the ellipsoid u <= peak reaches past the scan (half a step beyond its ends) and past the panel."""
    half = peak * np.sqrt(np.diag(covariance))
    a3, step = geo['a3'], 0.5 * geo['step']
    size = data['counts'].shape
    edgeA3 = centre[0] - half[0] < a3.min() - step or centre[0] + half[0] > a3.max() + step
    edgeDetector = any(centre[i] - half[i] < -0.5 or centre[i] + half[i] > size[i] - 0.5 for i in (1, 2))
    return bool(edgeA3), bool(edgeDetector)


def _neighbourShape(record, strongs):
    """The covariance of the strong spots, and their shift from where they were predicted, weighted by one over the square of
    their distance on the panel ((gamma, nu) of the beam, degrees; 0.01 degree at the least): the centre and covariance
    a reflection takes that has none of its own, and whether it took a shift. A spot whose shift is None (found further than
    its own size from its prediction and from where the shift the strong spots of its file share puts it, `_ownShift`)
    lends its covariance but no shift; where none lends one, the centre is the prediction."""
    distance = np.array([(gamma - record['gamma']) ** 2 + (nu - record['nu']) ** 2 for gamma, nu, _c, _s in strongs])
    w = 1.0 / (distance + 1e-4)
    covariance = sum(wi * np.asarray(c) for wi, (_g, _n, c, _s) in zip(w / w.sum(), strongs))
    lending = [(wi, np.asarray(s, dtype=float)) for wi, (_g, _n, _c, s) in zip(w, strongs) if s is not None]
    if not lending:
        return record['predicted'], covariance, False
    total = sum(wi for wi, _s in lending)
    return record['predicted'] + sum(wi * s for wi, s in lending) / total, covariance, True


def _ownShift(record, peak, common=None):
    """(ZEBRA) The shift of a strong spot from its prediction, (A3, row, column), when it lies within the spot's own size (the
    ellipsoid u <= peak of its own covariance) of its prediction, or of its prediction moved by `common`, the median shift of
    the strong spots of its file (given where there are LOCATE_LEAST of them: a UB a little off moves every spot alike, and
    a degree of A3 puts narrow spots several of their widths from their predictions); else None: a spot found further off
    is not where its reflection is predicted (a coarse-step scan: one 11 rows and 8 columns off, u = 4.6, lent that shift to
    the weak ones round it; the shifts of the strong spots at their reflections were at most u = 2 on the test files and a
    fine-step scan), and it lends no shift. A single spot far off disagrees with the median of the others."""
    centre, covariance = record['own']
    covariance = np.asarray(covariance, dtype=float)
    shift = np.asarray(centre, dtype=float) - record['predicted']

    def u(d):
        return float(np.sqrt(max(d @ np.linalg.solve(covariance, d), 0.0)))
    if u(shift) <= peak or (common is not None and u(shift - np.asarray(common, dtype=float)) <= peak):
        return shift
    return None


def _searchSays(found, shift, start):
    """(ZEBRA) The shift of the centre used from the prediction, (A3, row, column), and whether it moved the region: more than a
    width of the region of the radii (`start`) in one of the three."""
    shift = np.asarray(shift, dtype=float)
    found.update(shift=tuple(float(v) for v in shift), moved=bool((np.abs(shift) > np.sqrt(np.diag(start))).any()))


def _pixelQ(df, geo, centre):
    """The Q (sample frame) of a place (A3, row, column) of the scan, the row and column fractional: the Q of the pixels at A3
    zero, bilinear between the four round it, turned by A3."""
    lab = np.asarray(df.q_temp, dtype=float)
    shape = (len(geo['height']), len(geo['angle']))
    lab = lab.reshape((3,) + shape)
    if geo.get('frame') is not None:
        lab = np.einsum('ij,jrc->irc', geo['frame'], lab)
    row = float(np.clip(centre[1], 0.0, shape[0] - 1.0))
    column = float(np.clip(centre[2], 0.0, shape[1] - 1.0))
    r0, c0 = min(int(row), shape[0] - 2), min(int(column), shape[1] - 2)
    fr, fc = row - r0, column - c0
    v = (lab[:, r0, c0] * (1 - fr) * (1 - fc) + lab[:, r0 + 1, c0] * fr * (1 - fc) + lab[:, r0, c0 + 1] * (1 - fr) * fc
         + lab[:, r0 + 1, c0 + 1] * fr * fc)
    return UB.rotationA3(float(centre[0])) @ v


def _nearestOwn(qFound, q, othersQ, inside=False):
    """Whether a peak found is this reflection's: its Q at least as near the reflection (q) as any other predicted one;
    or, within its own region of the radii round where it was looked for (`inside`), at most LOCATE_SHARED times as far
    (two spots closer than their widths have one maximum between them, which is both of theirs). Else it is another's
    spot (a wide search from an absent reflection took a strong neighbour 5 degrees away)."""
    apart = np.linalg.norm(othersQ - q, axis=1) > SAME_Q
    own = float(np.linalg.norm(qFound - q))
    return not apart.any() or own <= (LOCATE_SHARED if inside else 1.0) * float(np.linalg.norm(othersQ[apart] - qFound,
                                                                                                axis=1).min())


def _within(centre, middle, covariance, peak):
    """Whether centre (A3, row, column) lies in the region of the radii round middle: u <= peak in `covariance`."""
    d = np.asarray(centre, dtype=float) - np.asarray(middle, dtype=float)
    return float(d @ np.linalg.solve(np.asarray(covariance, dtype=float), d)) <= peak ** 2


def _rivals(othersQ, q, place, functionals, toPixels, middle, covariance, window):
    """The other reflections predicted round `middle` (A3, row, column) of the reflection at q, n x 3: to first order (the
    offsets of `integrate`, through `toPixels`), those within `window` (A3, rows, columns) and 4 widths of `covariance`."""
    apart = othersQ - q
    apart = apart[np.linalg.norm(apart, axis=1) > SAME_Q]
    offsets = np.asarray(toPixels) @ np.array([(apart @ UB.rotationA3(place['a3'])) @ g
                                               for g in functionals]).reshape(3, -1)
    near = (np.abs(offsets) <= (np.asarray(window, dtype=float) + 4.0 * np.sqrt(np.diag(covariance)))[:, None]).all(axis=0)
    return np.asarray(middle, dtype=float)[None, :] + offsets[:, near].T


def _locate(df, data, geo, ubFile, items, othersQ, radii, peak, searchA3, searchPixels, stop=None):
    """Where every reflection of `items` [(key, q, seen, place, functionals)] of one scan is integrated (see LOCATE_STRONG):
    {key: (searched, start, centre found or None, centre used (A3, row, column), where it came from)}, where it came from
    'found', 'refitted UB', 'file offset' or 'prediction'; None when `stop` says so on the way.

    First every prediction is searched wide (searchA3, searchPixels); a peak with I/sigma above LOCATE_STRONG that is this
    reflection's (`_nearestOwn`: in its region of the radii, or its Q nearer it than any other of `othersQ`) is found. With LOCATE_LEAST of them, the UB is refitted to them:
    Q found = (1 + D) Q predicted, least squares with a ridge (the spots lie near a plane, and say little out of it), D
    taken to every reflection and to othersQ; with three, their median offset (A3, row, column) is taken; with fewer, the
    prediction. The rest are searched again within LOCATE_A3 and LOCATE_PIXELS of where that puts them (the centre within
    that window, or beyond it by LOCATE_SCATTER times how far the strong spots lie from the rule), and a peak above
    SEARCH_SIGNIFICANCE that is theirs (as above, round where that puts them) is found; else, and where the first search
    saw two peaks, they are integrated where that puts them. Every search takes only the pixel-steps nearer its own
    prediction than any other's (`_rivals`)."""
    first = {}
    for key, q, seen, place, functionals in items:
        if stop is not None and stop():
            return None
        start = _startShape(geo, seen, place, functionals, radii, peak)
        around = _rivals(othersQ, q, place, functionals, start[1], start[0], start[2], (searchA3, searchPixels, searchPixels))
        first[key] = (_searchPeak(data, geo, start[0], start[2], searchA3, searchPixels, rivals=around), start)
    spots = {}
    for key, q, seen, place, functionals in items:
        searched, start = first[key]
        if searched['centre'] is not None and searched['significance'] > LOCATE_STRONG:
            qFound = _pixelQ(df, geo, searched['centre'])
            if _nearestOwn(qFound, q, othersQ, _within(searched['centre'], start[0], start[2], peak)):
                spots[key] = (q, qFound, np.array(searched['centre']) - start[0])
    D, offset, rule = None, None, 'prediction'
    if len(spots) >= LOCATE_LEAST:
        P = np.array([v[0] for v in spots.values()])
        F = np.array([v[1] for v in spots.values()])
        ridge = 1e-2 * float(np.mean(np.sum(P ** 2, axis=1))) * np.eye(3)
        D, rule = ((F - P).T @ P) @ np.linalg.inv(P.T @ P + ridge), 'refitted UB'
    elif len(spots) >= 3:
        # the median offset of the strong spots' own centres (their moments, as `_shapeFirst` takes them), not of the
        # centres of the search, which a tilted spot puts a fraction of a step off
        shifts = []
        for key, (q, qFound, shift) in spots.items():
            searched, start = first[key]
            centre = np.array(searched['centre'], dtype=float)
            reach = peak * np.sqrt(np.diag(start[2]))
            low = np.array([0.5 * (geo['step'] or 1.0), 0.5, 0.5])
            own = _spotShape(data, geo, centre, start[2], peak, SHAPE_SHELL, (centre, reach, low, 2.0 * reach))
            shifts.append(shift if own is None else np.asarray(own[0], dtype=float) - start[0])
            spots[key] = (q, qFound, shifts[-1])
        offset, rule = np.median(shifts, axis=0), 'file offset'
    othersAt = othersQ if D is None else othersQ + othersQ @ D.T
    margin = np.zeros(3)
    if D is not None or offset is not None:
        apart = []
        for key, (q, qFound, shift) in spots.items():
            if offset is not None:
                apart.append(shift - offset)
                continue
            again, _place = _predict(df, ubFile, np.linalg.solve(ubFile, q + D @ q), geo)
            if again['step'] is not None and again['onDetector']:
                apart.append(np.array(first[key][0]['centre']) - [again['a3'], again['row'], again['column']])
        if apart:
            margin = LOCATE_SCATTER * np.sqrt(np.mean(np.square(apart), axis=0))
    located = {}
    for key, q, seen, place, functionals in items:
        if stop is not None and stop():
            return None
        searched, start = first[key]
        if key in spots:
            centre = np.array(searched['centre'])
            located[key] = (searched, start, centre, centre, 'found')
            continue
        at, qAt = start[0], q
        if D is not None:
            qAt = q + D @ q
            again, _place = _predict(df, ubFile, np.linalg.solve(ubFile, qAt), geo)
            if again['step'] is not None and again['onDetector']:
                at = np.array([again['a3'], again['row'], again['column']], dtype=float)
        elif offset is not None:
            at = start[0] + offset
        if searched['twoPeaks']:
            # two peaks in the window of the first search: neither is taken, and the result says so
            located[key] = (searched, start, None, at, rule)
            continue
        around = _rivals(othersAt, qAt, place, functionals, start[1], at, start[2],
                         np.array([LOCATE_A3, LOCATE_PIXELS, LOCATE_PIXELS], dtype=float) + margin)
        near = _searchPeak(data, geo, at, start[2], LOCATE_A3, LOCATE_PIXELS, margin=margin, rivals=around)
        if near['centre'] is not None and near['significance'] > SEARCH_SIGNIFICANCE \
                and _nearestOwn(_pixelQ(df, geo, near['centre']), qAt, othersAt, _within(near['centre'], at, start[2], peak)):
            centre = np.array(near['centre'])
            located[key] = (near, start, centre, centre, 'found')
        else:
            located[key] = (dict(searched, centre=None), start, None, at, rule)
    return located


def _region(covariance, peak, step, steps=SHAPE_A3_STEPS, sigmas=SHAPE_A3_SIGMAS):
    """(ZEBRA) The covariance whose ellipsoid u <= peak is the region that is summed or fitted: the spot's own, widened along
    A3 until it reaches `steps` scan steps to each side of the centre, and `sigmas` standard deviations of the spot in A3
    where that is further. Only the spread in A3 grows: at every A3 the region is centred where the tilt of the spot puts
    it, and is as wide on the panel as the spot is there."""
    covariance = np.array(covariance, dtype=float)
    least = max(float(steps) * float(step or 0.0), float(sigmas) * float(np.sqrt(covariance[0, 0])))
    if not peak * np.sqrt(covariance[0, 0]) < least:
        return covariance
    tilt = covariance[1:, 0] / covariance[0, 0]
    along = (least / peak) ** 2
    region = np.empty((3, 3))
    region[0, 0] = along
    region[1:, 0] = region[0, 1:] = tilt * along
    region[1:, 1:] = covariance[1:, 1:] + np.outer(tilt, tilt) * (along - covariance[0, 0])
    return region


def _shapeLast(found, record, data, geo, method, centre, covariance, source, peak, shell, badFitP,
               steps=SHAPE_A3_STEPS, sigmas=SHAPE_A3_SIGMAS, rivals=()):
    """The second pass of 'shape' and 'gaussian': integrate in the region of this centre and covariance (`_region`: along A3
    at least `steps` steps and `sigmas` widths to each side), and put into the result what it was made from (shapeFrom,
    covariance, spotCentre, completeness, a3Widened), the region for `regionImages` and the rocking curve within the
    ellipsoid for the window.
    rivals: (hkl key, centre, prediction, inverse of the region's covariance over its peak^2) of the other reflections of
    the file. A pixel-step of this region that lies in the region of another, and nearer that one's prediction in its
    measure than this one's in this measure, is that reflection's: it is left out here, from the sum and from the fit, and
    not completed (the other has it). The predictions, not the centres: two spots closer than their widths have one
    maximum and one set of moments, so their centres both lie between them. 'trimmed' is the share of this reflection's
    spot (its Gaussian within the region) that was given away so (on a sample whose spots lie one above the other along
    l, the regions along l held the next reflection, and both counted it)."""
    found['ownShared'] = bool(record.get('ownShared'))
    found['ownStrong'] = bool(record.get('ownStrong'))
    found.update({'shapeFrom': source, 'badFit': None, 'covariance': np.array(covariance, dtype=float),
                  'spotCentre': tuple(float(v) for v in centre), 'centre': float(centre[0]),
                  'width': float(np.sqrt(covariance[0, 0])), 'chi2': None, 'dof': None, 'pValue': None,
                  'completeness': None})
    found['edgeA3'], found['edgeDetector'] = _shapeEdges(data, geo, centre, covariance, peak)
    found['edgeBackground'] = False
    region = _region(covariance, peak, geo['step'], steps, sigmas)
    found['a3Widened'] = bool(region[0, 0] > covariance[0, 0])
    # the shape held by 'gaussian' where the A3 step is as wide as the spot's standard deviation in A3 or wider (fewer than
    # 2.4 steps across its full width at half maximum; the widths found are never below half a step): the width in A3 is
    # then hardly measured, and a fit with the wrong width takes the wrong intensity (a ZEBRA scan at 0.97 deg steps: the
    # held fit gave a fifth of the sum). The fit is for fine steps only: there 'gaussian' gives the
    # sum of 'shape', with its error, and says so (sumUsed)
    found['coarseA3'] = bool(method == 'gaussian' and source in HELD and abs(geo['step']) >= np.sqrt(covariance[0, 0]))
    found['sumUsed'] = found['coarseA3']
    cells = _cells(data, geo, centre, region, shell)
    if cells is None:
        found.update(intensity=float('nan'), sigma=float('nan'))
        return
    cut, d, u2 = cells
    inverse = np.linalg.inv(covariance)
    own = sum(inverse[i, j] * d[i] * d[j] for i in range(3) for j in range(3)) if found['a3Widened'] else None
    taken = np.zeros(u2.shape, dtype=bool)
    theirs = np.zeros(u2.shape, dtype=bool)
    if len(rivals):
        scaledMine = np.linalg.inv(region) / peak ** 2

        def measure(scaled, point):
            apart = np.asarray(centre, dtype=float) - point
            return sum(scaled[i, j] * (d[i] + apart[i]) * (d[j] + apart[j]) for i in range(3) for j in range(3))
        mine = measure(scaledMine, record['predicted'])
        for _hkl, middle, predicted, scaled in rivals:
            inRegion = measure(scaled, middle) <= 1.0
            taken |= inRegion & (measure(scaled, predicted) < mine)
            theirs |= inRegion
        taken &= u2 <= peak ** 2
        # the shell gives away what lies in another reflection's region: its spot, not this one's background, as in the
        # ellipsoid (an absent reflection 6.3 spot rms from a strong one came out at -6.6 sigma)
        theirs &= u2 > peak ** 2
    density = np.exp(-0.5 * (u2 if own is None else own)) * np.broadcast_to(cut.weight[:, None, None], u2.shape)
    whole = float(density[u2 <= peak ** 2].sum())
    found['trimmed'] = float(density[taken].sum() / whole) if taken.any() and whole > 0 else 0.0
    # the full region for the completeness (what was given away is not completed: the other reflection has it); its shell
    # the one summed
    full, u2 = np.where(theirs, np.inf, u2), np.where(taken | theirs, np.inf, u2)
    inside = u2 <= peak ** 2
    # masked: the share of the spot's own ellipsoid, where its intensity is; the wider region adds pixels of the tails only
    spot = inside if own is None else (own <= peak ** 2) & ~taken
    found['masked'] = float(1.0 - (spot & cut.good).sum() / float(max(spot.sum(), 1)))
    found['count'] = int((inside & cut.good).sum())
    model = None
    if method == 'shape' or found['sumUsed']:
        part = _shapeSum(cut, u2, peak, shell)
        share = 1.0 if source == 'radii' else _completeness(cut, full, covariance, peak, shell, own)
        found.update(intensity=part['intensity'] / share, sigma=part['sigma'] / share, background=part['background'],
                     completeness=None if source == 'radii' else share, noBackground=bool(part.get('noBackground')))
        # more than the whole of a Gaussian on the pixel-steps: a shape they cannot hold (a sheet), and a number to distrust
        if share > 1.05:
            found['badFit'] = True
    else:
        part, fitted = _gaussian3d(data, cut, d, u2, covariance, peak, shell, source not in HELD, badFitP)
        found.update(intensity=part['intensity'], sigma=part['sigma'], background=part['background'], chi2=part['chi2'],
                     dof=part['dof'], pValue=part['pValue'], badFit=part['badFit'],
                     noBackground=bool(part.get('noBackground')))
        if source in HELD and _completeness(cut, full, covariance, peak, shell, own) > 1.05:
            found['badFit'] = True          # the shape held is one the pixel-steps cannot hold, as in shape
        if source not in HELD and part['badFit'] is not None:
            # the Gaussian that was fitted: its centre and covariance
            found.update(covariance=part['covariance'], spotCentre=tuple(float(v) for v in centre + part['shift']),
                         centre=float(centre[0] + part['shift'][0]), width=float(np.sqrt(part['covariance'][0, 0])))
        if fitted is not None:
            model = np.zeros(u2.shape)
            model[fitted[0]] = fitted[1]
    if found['noBackground']:
        found['badFit'] = None
    # the region drawn: the ellipsoid of the centre and region it was integrated in, in the coordinates of _extent
    back = np.linalg.inv(record['toPixels'])
    physical = back @ region @ back.T
    found['region'] = {'shape': 'ellipsoid', 'steps': cut.steps, 'rows': cut.rows, 'columns': cut.columns,
                       'centre': (float(centre[0]), float(np.interp(centre[2], np.arange(len(geo['angle'])), geo['angle'])),
                                  float(np.interp(centre[1], np.arange(len(geo['height'])), geo['height']))),
                       'halves': tuple(float(v) for v in peak * np.sqrt(np.diag(physical))), 'blocked': [],
                       'shadow': back @ (peak * np.linalg.cholesky(region)), 'shell': float(shell / peak), 'exact': True}
    used = inside & cut.good
    found['_map'] = cut.mapShare(used)
    found['curve'] = {'kind': 'ellipsoid', 'a3': cut.a3.copy(), 'y': np.where(used, cut.y, 0.0).sum(axis=(1, 2)),
                      'sigma': np.sqrt(np.where(used, cut.variance, 0.0).sum(axis=(1, 2))), 'used': used.sum(axis=(1, 2)),
                      'background': float(found['background']),
                      'model': None if model is None else np.where(used, model, 0.0).sum(axis=(1, 2)),
                      'predicted': float(record['predicted'][0]), 'centre': float(centre[0]),
                      'half': float(peak * np.sqrt(region[0, 0])), 'blocked': []}
    # another reflection predicted within the shell of the region: in the peak region and with no region of its own there
    # (its intensity is in this one), 'neighbour'; else, in the background or having taken its pixels,
    # neighbourInBackground
    offsets = record['offsets'] - (centre - record['predicted'])[:, None]
    inverse = np.linalg.inv(region)
    u2 = np.einsum('in,ij,jn->n', offsets, inverse, offsets)
    near = (u2 <= shell ** 2) & (record['gap'] > SAME_Q)
    handled = set(key for key, middle, predicted, scaled in rivals
                  if float((predicted - middle) @ scaled @ (predicted - middle)) <= 1.0)
    peakNear = near & (u2 <= peak ** 2) & np.array([_key(h) not in handled for h in record['others']], dtype=bool)
    behind = near & ~peakNear

    def nearest(which):
        return [float(v) for v in record['others'][np.flatnonzero(which)[np.argmin(record['gap'][which])]]] \
            if which.any() else None
    found['neighbour'], found['neighbourInBackground'] = nearest(peakNear), nearest(behind)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

def integrate(ds, ub, hkls, method=None, radial=RADIAL, transverse=TRANSVERSE, vertical=None,
              shell=SHELL, background=BACKGROUND, a3Width=None, twoThetaWidth=None, zWidth=None,
              centring='P', ringTolerance=0.05, chi2Limit=None, solidAngle=True, stitch=True,
              reference=None, narrow=True, a3Widths=None, centres=None,
              peakSigmas=SHAPE_PEAK, shellSigmas=SHAPE_SHELL, strong=SHAPE_STRONG, strongShapes=None, referenceShapes=None,
              search=True, searchA3=SEARCH_A3, searchPixels=None, a3Steps=SHAPE_A3_STEPS, a3Sigmas=SHAPE_A3_SIGMAS,
              detectorBackground=True, progress=None, stop=None, badFitP=BAD_FIT_P, propagation=None,
              splitPeaks=SPLIT_PEAKS, byHand=None, ubPositions=False):
    """Integrated intensity of every reflection of `hkls` in every file of `ds` in which it crosses the Ewald sphere on the detector.

    Args:

        - ds (DataSet): a DataSet, or any sequence of single-crystal DataFiles
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkls (list): list of (h, k, l), or of peak dicts as DMCpy.UB makes
          them (the unindexed ones are skipped); fractional indices are fine,
          only Q matters

    Kwargs:

        - method (str): 'box', 'ellipsoid', 'profile', 'intArea' or 'adaptive', and on
          the flat panel of ZEBRA 'shape' and 'gaussian' (see the module docstring)
          (default None: defaultMethod(), 'intArea' on DMC and 'shape' on ZEBRA)
        - radial (float): radius of the region, 1/AA (default RADIAL)
        - transverse (float): radius of the region, 1/AA (default TRANSVERSE)
        - vertical (float): radius of the region, 1/AA (default None: VERTICAL; on ZEBRA PANEL_VERTICAL, see defaultRadii)
        - shell (float): outer edge of the background shell of 'ellipsoid', in
          units of the radii (default SHELL)
        - background (float): width of each background end of the A3 window of
          'box' and 'profile', as a fraction of the half width of the peak
          part (at least two steps); 0 for no background under a box
          (default BACKGROUND)
        - a3Width (float): half width of the box in degrees, instead of that
          which follows from the radii (default None)
        - twoThetaWidth (float): half width of the box in degrees, instead of
          that which follows from the radii (default None)
        - zWidth (float): half width of the box in metres, instead of that
          which follows from the radii (default None)
        - centring (str): of the lattice, for the `neighbour` flag (default 'P')
        - ringTolerance (float): distance in |Q| (1/AA) from an Al/Cu powder line within which `onRing` names it (default 0.05)
        - badFitP (float): a fit whose chi2 has a pValue below this is flagged badFit (default BAD_FIT_P, 0.001); the
          error is not scaled by it
        - chi2Limit: no longer used (badFit is set by badFitP); given, it warns (default None)
        - solidAngle (bool): weight every pixel by its solid angle relative to
          a pixel in the scattering plane, cos^3(nu). On by default: the
          vanadium normalization removes the solid angle together with the
          efficiency, and this puts it back. Nothing in the plane, 2.3 % at
          the edge of the detector. (default True)
        - stitch (bool): a reflection cut by the end of one scan and by the
          start of the next, where the two scans join, is integrated once
          more over the joined scans (the step they share counted once). That
          result carries 'stitched' and both file names, and `merge` takes it
          in place of the two parts. (default True)
        - reference (dict): {hkl: (centre, width)}, the centre (A3, degrees)
          and width of reflections as found elsewhere, e.g. at the lowest
          temperature of a series, for where a reflection cannot say where it
          is; see `series` (default None)
        - narrow (bool): keep the other reflections of `hkls` out of the
          window. Where one would fall inside it (two satellites a few
          hundredths of 1/AA apart), the window is drawn in to 0.45 of the
          distance along the coordinate that separates the two best (A3, the
          angle in the plane or the height on the detector); along A3 the
          background is then taken from the other side only. The result
          carries 'narrowed'. Not for 'ellipsoid'. (default True)
        - a3Widths (dict): {hkl: half-width in degrees} for single
          reflections, instead of the half-width the radii give (default None)
        - centres (dict): {hkl: (A3 in degrees, angle in the plane in degrees,
          height on the detector in m)}, the centre of the region of single
          reflections set by hand, for data that show a reflection where it
          is not predicted; None for a part keeps the predicted one. The
          result carries 'centreByHand'. Not for 'ellipsoid'. (default None)
        - peakSigmas (float): (ZEBRA) 'shape' and 'gaussian': the peak region, u <= this (default SHAPE_PEAK)
        - shellSigmas (float): (ZEBRA) the outer edge of the background shell, and of what 'gaussian' fits (default SHAPE_SHELL)
        - strong (float): (ZEBRA) the I/sigma from which a reflection has a shape of its own (default SHAPE_STRONG)
        - strongShapes (list): (ZEBRA) [(gamma, nu, covariance, shift)] of the strong spots of another call, to take the shape
          from instead of from the strong ones of this one; for a reflection integrated again over two joined scans
          (default None)
        - referenceShapes (dict): (ZEBRA) 'shape' and 'gaussian': {hkl: (shift, covariance)}, the shift of the centre from
          the prediction and the covariance (A3 in degrees, row, column) of the same reflection where it is strong, e.g. at
          the lowest temperature of a series (`series`). A reflection without a strong shape of its own takes these before
          those of its neighbours; the result carries shapeFrom 'reference' and fromReference. (default None)

        - search (bool): look for the peak of every reflection and centre its region there, in every method, on both
          instruments (`_locate`: the peaks found refit the UB, which places the reflections not found); a centre set by
          hand comes first (default True)
        - searchA3 (float): how far in A3, degrees, either way the first search goes; with searchPixels 0 as well no search
          (default SEARCH_A3)
        - searchPixels (int): how many rows and columns either way (default None: SEARCH_PIXELS on ZEBRA,
          SEARCH_PIXELS_DMC on DMC)
        - ubPositions (bool): every region where the UB predicts it, as with search False ('use UB positions' in the
          Settings; default False)
        - detectorBackground (bool): subtract from every pixel its background from the frames of the same scan away from
          every reflection (`_detectorBackground`), before each method takes its own local background: the features of
          the detector that are there in every frame then do not count as intensity (default True). With background=0 (no
          background subtracted) none is: the box is then the sum of the counts
        - a3Steps (float): (ZEBRA) 'shape' and 'gaussian': the region reaches at least this many A3 steps to each side of
          the centre, the share summed staying that of the spot's own shape (default SHAPE_A3_STEPS)
        - a3Sigmas (float): (ZEBRA) 'shape' and 'gaussian': and at least this many standard deviations of the spot in A3
          (default SHAPE_A3_SIGMAS); a3Steps and a3Sigmas both 0 give the ellipsoid of the spot alone
        - progress (callable): progress(n, N) before the n-th of the N = files x reflections, for a progress bar
          (default None)
        - stop (callable): asked before every reflection of every file; when it gives True no more are begun, the
          results of those begun are finished ('shape' and 'gaussian': their second pass, which is fast) and given,
          and nothing is stitched (default None)
        - propagation (array): a propagation vector, or several (r.l.u., as `visibleReflections`): the satellites G + k
          and G - k of every allowed G are predicted reflections as well, for `narrow`, `neighbour`, the background of the
          detector and the split-peak rule, whether they are asked or not (default None: the allowed G and the asked hkls)
        - splitPeaks (bool): the split-peak rule (SPLIT_PEAKS, `_splitSays`). The results then carry splitTested (the
          scan had SPLIT_SPOTS strong spots besides the reflection, which give the covariance of a spot), secondMaxima
          (None, or the two maxima (A3, row, column), their separation, ratio and dip, the predicted reflection the
          second one is (neighbour), the nearest one predicted within SPLIT_REACH (near), share and offset of the part
          away from the centre, and action 'neighbour', 'near', 'notInteger' (a non-integer hkl with no propagation
          given), 'merged' or 'notSummed') and the flag secondMaximum
          (two maxima that no prediction explains). Only 'merged' changes the number: both parts summed, no fit.
          (default SPLIT_PEAKS, True)
        - byHand (dict): {hkl: {...}}, single reflections set by hand (the window's pop-up), every
          entry optional: 'centre' (A3 in degrees, angle in the plane in degrees, height in m; None for a part keeps the
          predicted one), taken by every method (the box family as `centres`; 'shape' and 'gaussian' as the place of the
          spot, with no search; 'ellipsoid' about the Q of that pixel-step); 'a3Half' (degrees, the box family's A3
          half-width, as `a3Widths`); 'background' (the box family's background ends, as `background`); 'peakSigmas' and
          'shellSigmas' ('shape' and 'gaussian': the region of that reflection in standard deviations of its spot). The
          result carries byHand (what was set) and centreByHand. centres= and a3Widths= work as before. (default None)

        With the search the results carry: centreFrom ('found', 'refitted UB', 'file offset' or 'prediction', `_locate`; on ZEBRA
        'shape' and 'gaussian' not found take the offset of their neighbours: 'neighbours'), shift ((A3, row, column) of the
        centre used less those predicted, or None where the prediction was kept), moved (the shift is more than a width of the region of the radii in one of the three),
        peakNotFound (no peak above SEARCH_SIGNIFICANCE: the prediction kept), twoPeaks (two peaks in the window: the
        prediction kept), searchSignificance, noBackground (no background inside the scan, so no intensity) and, for
        'profile' and 'intArea' with the window wider than the scan, backgroundFrom ('fit': the fitted line carried the
        background) and backgroundSteps (the steps beyond SIDE_WIDTHS widths, left and right). Those of 'adaptive' carry
        noneLocated (no reflection located in the files of this call, so every one has the full box; `fullBoxMessage`
        says which files) and, with it, referenceNotUsed (that box replaced the window of the reference).

        The results of 'shape' and 'gaussian' carry as well: shapeFrom ('own', 'reference', 'neighbours' or 'radii'),
        covariance (of A3 in degrees, row and column), spotCentre (A3, row, column), centre and width (A3 and its standard deviation,
        degrees), completeness ('shape': what the sum was divided by), chi2 ('gaussian'), noBackground, and a3Widened (the
        region reaches further along A3 than u <= peakSigmas of the spot: a3Steps steps or a3Sigmas widths), and coarseA3
        ('gaussian' with the shape held: the A3 step is as wide as the spot's standard deviation in A3 or wider, so its
        width in A3 is hardly measured: the fit is not made, and the sum of 'shape' is given with its error, sumUsed).
        The neighbours a reflection takes its shape from are the strong spots of the files of the same wavelength
        (LIBRARY_WAVELENGTH) and A3 step (LIBRARY_STEP) integrated with it; shapeOtherFile says that its file has no strong
        spot of its own, so that the shape is wholly another file's. A strong spot lends its shift from its prediction only
        when it was found within its own size of it (u <= peakSigmas), or where its shift agrees with the median shift
        of the file's strong spots (LOCATE_LEAST of them at least); noOffset says that a reflection took the shape of the
        strong spots round it but none of them lent a shift, so that it is integrated where it is predicted. Without a
        peak of its own found, 'shape' and 'gaussian' take the place the refitted UB gives, as the other methods do.
        heldOffset (positions held, ubPositions or no search): the strong spots lie off their predictions by a common
        offset (ubOffset) and this result sits at its prediction, no shift of its own and none lent, so that its region
        may miss its spot (box family and ellipsoid: where the share of the spot moved by ubOffset that the held region
        holds, heldShare, is below HELD_SHARE); skip flagged drops it. The windows of box, profile, intArea and adaptive
        reach WIDEN_SIGMAS
        standard deviations of the spot where that is wider than the radii (its own shape where it is strong, else that
        of the file's strong spots; not past the scan or the panel, nor on an axis set by hand); widened says so. Nothing
        is divided by a share. windowShare: the share of the spot, of that shape, that the method's region holds net of
        its background (None where the file has no strong spot with a shape of its own); wideSpot where it is below
        WIDE_SPOT_SHARE, a warning that the region could not hold the spot (a neighbour drew it in, the scan or the panel
        ends; the ellipsoid, whose radii are fixed) and the intensity is low by about that share.

    Returns:

        - list of result dicts (module docstring), one per reflection and
          file, in the order of the files and then of hkls. A reflection that
          is in two files is integrated in each: see `merge`.
    """
    if chi2Limit is not None:
        warnings.warn('chi2Limit is no longer used: badFit now means that the chi2 of a fit has a pValue below badFitP '
                      '(default %g), and the error is not scaled by sqrt(chi2); give badFitP instead' % BAD_FIT_P,
                      DeprecationWarning, stacklevel=2)
    method = defaultMethod() if method is None else method
    if method in ('shape', 'gaussian') and flatPanel.CYLINDER:
        raise ValueError("method %r is for the flat panel of ZEBRA: it is not tried on DMC" % (method,))
    if method not in ('box', 'ellipsoid', 'profile', 'intArea', 'adaptive', 'shape', 'gaussian'):
        raise ValueError(("method is 'box', 'ellipsoid', 'profile', 'intArea' or 'adaptive', not %r" if flatPanel.CYLINDER else
                          "method is 'box', 'ellipsoid', 'profile', 'intArea', 'adaptive', 'shape' or 'gaussian', not %r")
                         % (method,))
    if method in ('shape', 'gaussian') and not shellSigmas > peakSigmas > 0:
        raise ValueError('the shell of the shape (%g standard deviations) must reach beyond its peak (%g), and the peak be above 0'
                         % (shellSigmas, peakSigmas))
    vertical = defaultRadii()[2] if vertical is None else vertical
    searchPixels = (SEARCH_PIXELS_DMC if flatPanel.CYLINDER else SEARCH_PIXELS) if searchPixels is None else searchPixels
    search = bool(search) and not ubPositions and (searchA3 > 0 or searchPixels > 0)
    fitted, shaped = [], []
    ub = np.asarray(ub, dtype=float)
    radii = np.array([radial, transverse, vertical], dtype=float)
    hkls = [hkl.get('hkl') if isinstance(hkl, dict) else hkl for hkl in hkls]
    hkls = [tuple(float(v) for v in hkl) for hkl in hkls if hkl is not None]
    # single reflections set by hand: the centre and the A3 half-width go where centres and a3Widths
    # go, so that every method and the background map of the detector take them
    handSet = dict((_key(h), dict(v)) for h, v in (byHand or {}).items() if v)
    if handSet:
        centres, a3Widths = dict(centres or {}), dict(a3Widths or {})
        for h, v in (byHand or {}).items():
            if v and v.get('centre') is not None:
                centres[tuple(float(x) for x in h)] = tuple(v['centre'])
            if v and v.get('a3Half') is not None:
                a3Widths[tuple(float(x) for x in h)] = float(v['a3Half'])
        for key, v in handSet.items():
            if method in ('shape', 'gaussian') and not v.get('shellSigmas', shellSigmas) > v.get('peakSigmas', peakSigmas) > 0:
                raise ValueError('set by hand for %s: the shell of the shape must reach beyond its peak, and the peak be '
                                 'above 0' % (key,))
    lattice = {}
    spotsOf = {}
    results = []
    total, begun, stopped = len(ds) * len(hkls), 0, False
    for index, df in enumerate(ds):
        if stopped:
            break
        checkSteps(df, df.counts)
        geo = _geometry(df)
        # (ZEBRA) a bisecting scan about the vertical axis: the normal-beam scan it is, with the UB of the file
        ubFile = np.asarray(_axisFrame(df, ub)[0], dtype=float)
        if (geo['k'], ubFile.tobytes()) not in lattice:
            others = _others(ub, geo['k'], centring, propagation, hkls)
            lattice[(geo['k'], ubFile.tobytes())] = (others, others @ ubFile.T, UB.powderRings(maxQ=2.0 * geo['k']))
        others, othersQ, rings = lattice[(geo['k'], ubFile.tobytes())]
        data, preparedAt = None, None
        splitting = []

        def prepare(place, wider=None):
            """The counts of the scan, less the background of the detector (detectorBackground); None when `stop` says so
            on the way. `place` is that of the first reflection seen: the size of its spot is that of the peaks no window
            predicts. wider: {key of the hkl: half widths (A3 in degrees, the angle in radians, the height)}, the widened
            windows of the box family (`_widerWindows`), which the map leaves out round those reflections."""
            data = _scanData(df, solidAngle)
            if detectorBackground and background != 0:
                reach = (searchA3, int(searchPixels)) if search else (0.0, 0)
                widths = (max([a3Width or 0.0] + [float(w) for w in (a3Widths or {}).values()]),
                          np.deg2rad(twoThetaWidth or 0.0), zWidth or 0.0)
                factor = max([shellSigmas / peakSigmas, 1.0 + background, 1.1 * shell if method == 'ellipsoid' else 0.0]
                             + [v.get('shellSigmas', shellSigmas) / v.get('peakSigmas', peakSigmas) for v in handSet.values()]
                             + [1.0 + float(v['background']) for v in handSet.values() if v.get('background') is not None])
                hand = dict((_key(h), c) for h, c in (centres or {}).items())
                windows = _detectorWindows(df, ubFile, geo, np.vstack([others] + [np.asarray(h, dtype=float).reshape(1, 3)
                                                                            for h in (centres or {})]) if centres else others,
                                           radii, factor, *reach, widths=widths, stop=stop, centres=hand,
                                           widerOf=wider)
                if windows is None:
                    return None
                # the size of a spot, for the peaks no window predicts: the half widths of the radii here, in frames,
                # rows and columns
                (spanA3, spanGamma, spanZ), _f = _extent(place, geo, radii)
                patch = (np.ceil(spanA3 / max(abs(geo['step']), 1e-9)),
                         np.ceil(spanZ / max(float(np.mean(np.abs(np.diff(geo['height'])))), 1e-12)),
                         np.ceil(spanGamma / max(float(np.mean(np.abs(np.diff(geo['angle'])))), 1e-12)))
                joined = getattr(df, 'parts', None)
                if joined:
                    # two scans joined at a joint: one map from the frames of both, each with its own windows
                    pieces = []
                    for part, first in joined:
                        partWindows = _detectorWindows(part, ubFile, _geometry(part), np.vstack(
                            [others] + [np.asarray(h, dtype=float).reshape(1, 3) for h in (centres or {})])
                            if centres else others, radii, factor, *reach, widths=widths, stop=stop, centres=hand,
                                           widerOf=wider)
                        if partWindows is None:
                            break
                        pieces.append((_scanData(part, solidAngle), partWindows, first))
                    if len(pieces) < len(joined):
                        return None
                    data.update(_detectorBackground(pieces, None, patch=patch))
                else:
                    data.update(_detectorBackground(data, windows, patch=patch))
            return data

        # where every reflection is integrated: at its peak, found, or where the UB refitted to the peaks found puts it
        # on both instruments, first of all, from the counts less the background of the detector
        locatedAt, firstPlace, items = {}, None, []
        if search:
            byHandAt = set(_key(h) for h in (centres or {}))
            for hkl in hkls:
                seen, place = _predict(df, ubFile, hkl, geo)
                if seen['step'] is None or not seen['onDetector']:
                    continue
                firstPlace = place if firstPlace is None else firstPlace
                if _key(hkl) not in byHandAt:
                    items.append((_key(hkl), seen['q'], seen, place, _extent(place, geo, radii)[1]))
            if firstPlace is not None:
                data, preparedAt = prepare(firstPlace), firstPlace
                locatedAt = None if data is None else _locate(df, data, geo, ubFile, items, othersQ, radii, peakSigmas,
                                                              searchA3, int(searchPixels), stop)
                if locatedAt is None:
                    stopped = True
                    break
        # (box family) a survey first: the shape of every spot of the file (`_shapeFirst`), so that every window can be as
        # wide as the strong spots are (`_widened`); the reflections then take their records from it
        widening = method in ('box', 'profile', 'intArea', 'adaptive') and WIDEN_SIGMAS > 0
        surveyed, widthLenders = {}, None
        for surveying, hkl in [(True, h) for h in (hkls if widening else [])] + [(False, h) for h in hkls]:
            if stop is not None and stop():
                stopped = True
                break
            if not surveying:
                begun += 1
                if progress is not None:
                    progress(begun, total)
            seen, place = _predict(df, ubFile, hkl, geo)
            if seen['step'] is None or not seen['onDetector']:
                continue
            if data is None:
                data, preparedAt = prepare(place), place
                if data is None:
                    stopped = True
                    break
            q = seen['q']
            (halfA3, halfGamma, halfZ), functionals = _extent(place, geo, radii)
            height = geo['offset'] + geo['radius'] * np.tan(place['nu'])
            apart = othersQ - q
            # where every other reflection is, seen from this one: in A3
            # (degrees), in the angle in the plane (radians) and in height (m)
            offsets = np.array([(apart @ UB.rotationA3(place['a3'])) @ g for g in functionals])
            extent = np.array([halfA3, halfGamma, halfZ])
            # (ZEBRA) integrate at the peak, not at the prediction: where the search finds one peak, the region is centred on it
            searched, start, use, automatic, centreAt, here = None, None, None, None, None, None
            manual = dict((_key(h), c) for h, c in (centres or {}).items()).get(_key(hkl))
            mine = handSet.get(_key(hkl), {})
            ends = float(mine['background']) if mine.get('background') is not None else background
            if search and manual is None:
                here = locatedAt.get(_key(hkl))
            if here is not None:
                # the peak found (use), or where the refitted UB puts it (centreAt); 'shape' and 'gaussian' take only the
                # peak found, and else the offset of the strong spots round it
                searched, start, use, centreAt, _source = here
                if _source != 'prediction':
                    angle = float(np.interp(centreAt[2], np.arange(len(geo['angle'])), geo['angle']))
                    up = float(np.interp(centreAt[1], np.arange(len(geo['height'])), geo['height']))
                    automatic = (float(centreAt[0]), float(np.rad2deg(angle)), up)
            elif 'panel' in geo:
                start = _startShape(geo, seen, place, functionals, radii, peakSigmas)
            if manual is not None and method in ('shape', 'gaussian', 'ellipsoid'):
                # the centre set by hand is where the spot is: (A3, row, column) of it, the parts not
                # set those of the prediction
                automatic = (float(place['a3'] if manual[0] is None else manual[0]),
                             float(np.rad2deg(place['gamma']) if manual[1] is None else manual[1]),
                             float(height if manual[2] is None else manual[2]))
                use = np.array([automatic[0],
                                seen['row'] if manual[2] is None else _indexOf(geo['height'], automatic[2]),
                                seen['column'] if manual[1] is None else _indexOf(geo['angle'], np.deg2rad(automatic[1]))],
                               dtype=float)
                centreAt = use
            elif manual is not None and widening:
                # (box family) the survey takes the spot's shape at the centre set by hand, where the spot is, so that the
                # window widens to it as at a prediction; the parts not set those of the prediction
                use = np.array([float(place['a3'] if manual[0] is None else manual[0]),
                                seen['row'] if manual[2] is None else _indexOf(geo['height'], float(manual[2])),
                                seen['column'] if manual[1] is None
                                else _indexOf(geo['angle'], np.deg2rad(float(manual[1])))], dtype=float)
            splitRecord = None if surveying else surveyed.get(_key(hkl))
            if splitRecord is None and (splitPeaks or method in ('shape', 'gaussian') or surveying):
                # the spot's own shape, and whether it is strong: the shape of the strong ones is that of a spot
                splitRecord = _shapeFirst(data, geo, seen, place, functionals, radii, offsets,
                                          np.linalg.norm(apart, axis=1), peakSigmas, shellSigmas, strong, use,
                                          tryOwn=use is not None or searched is None,
                                          fitFrom=None if method in ('shape', 'gaussian') else SEARCH_SIGNIFICANCE)
                splitRecord['others'] = others
                splitRecord['satellitesKnown'] = propagation is not None
            if surveying:
                surveyed[_key(hkl)] = splitRecord
                continue
            if widening and widthLenders is None:
                widthLenders = _widthLenders(list(surveyed.values()))
                wider = _widerWindows(surveyed, widthLenders, peakSigmas)
                if wider and detectorBackground and background != 0 and preparedAt is not None:
                    # the map again, leaving out the widened windows: a broad spot's tails are not in its own background
                    data = prepare(preparedAt, wider)
                    if data is None:
                        stopped = True
                        break
            if splitRecord is not None:
                # where the spot is on the panel, the pixels of a unit there and its own shape, for wideSpot (`_wideSpots`)
                spotsOf.setdefault(index, {})[_key(hkl)] = (
                    splitRecord['gamma'], splitRecord['nu'], splitRecord['toPixels'],
                    None if splitRecord['own'] is None else np.asarray(splitRecord['own'][1], dtype=float),
                    bool(splitRecord['strong']), bool(splitRecord['ownStrong']))
            if method in ('shape', 'gaussian'):
                # (ZEBRA) the first pass; the region and the number come in the second, from the shapes of the strong ones
                record = splitRecord
                record['locatedAt'] = None if here is None or here[4] == 'prediction' else np.asarray(here[3], dtype=float)
                found = {'intensity': float('nan'), 'sigma': float('nan'), 'background': float('nan'), 'count': 0,
                         'masked': 0.0, 'badFit': None, 'centreByHand': manual is not None,
                         '_sigmas': (float(mine.get('peakSigmas', peakSigmas)), float(mine.get('shellSigmas', shellSigmas)))}
                shaped.append((found, record, data, geo))
                edgeA3, edgeBackground, edgeDetector = False, False, False
                near = peakNear = np.zeros(len(others), dtype=bool)
            elif method == 'ellipsoid':
                qRegion = q
                if automatic is not None:       # (ZEBRA) about the Q of the pixel-step of the peak
                    place = dict(place, a3=automatic[0], gamma=np.deg2rad(automatic[1]))
                    height = automatic[2]
                    pixel = tuple(int(np.clip(round(v), 0, n - 1)) for v, n in zip(centreAt[1:], data['counts'].shape[1:]))
                    lab = np.asarray(df.q_temp)
                    if lab.size == 3 * int(np.prod(data['counts'].shape[1:])):
                        lab = lab.reshape((3,) + tuple(data['counts'].shape[1:]))
                    qRegion = UB.rotationA3(automatic[0]) @ (lab[(slice(None),) + pixel] if geo.get('frame') is None
                                                             else geo['frame'] @ lab[(slice(None),) + pixel])
                # the linear extent is not exact, so the cut is taken wider
                # than the shell and the region decided pixel by pixel in Q
                steps = _span(geo['a3'], place['a3'], 1.1 * shell * halfA3, 1)
                rows = _span(geo['height'], height, 1.1 * shell * halfZ, 1)
                columns = _span(geo['angle'], place['gamma'], 1.1 * shell * halfGamma, 1)
                cut = _Cut(data, geo, steps[:2], rows[:2], columns[:2])
                u = ((cut.q(df, qRegion) / radii.reshape(3, 1, 1, 1)) ** 2).sum(axis=0)
                # the shell holds no pixel-step of another reflection's ellipsoid: that is its spot, not background
                touching = (((apart @ _axes(q)) / radii) ** 2).sum(axis=1) <= (shell + 1.0) ** 2
                # and the peak gives away what lies in another reflection's ellipsoid and nearer that one: its spot, not this
                # one's (an absent reflection 6.3 spot rms from a strong one took 45 % of it); this
                # one's share there, of its Gaussian of the radii, is 'trimmed', as in shape
                taken = np.zeros(u.shape, dtype=bool)
                touched = np.flatnonzero(touching & (np.linalg.norm(apart, axis=1) > SAME_Q))
                for j in touched:
                    theirs = ((cut.q(df, othersQ[j]) / radii.reshape(3, 1, 1, 1)) ** 2).sum(axis=0)
                    taken |= (u <= 1.0) & (theirs <= 1.0) & (theirs < u)
                    u = np.where((u > 1.0) & (theirs <= 1.0), np.inf, u)
                # (the share of the Gaussian of the radii, where the file has no measured spot: `_trimShares`)
                density = np.where(u <= 1.0, np.exp(-0.5 * peakSigmas ** 2 * np.minimum(u, 1.0)), 0.0)
                trimmed = float(density[taken].sum() / density.sum()) if taken.any() and density.sum() > 0 else 0.0
                whole = u <= 1.0
                u = np.where(taken, np.inf, u)
                found = _ellipsoid(cut, u, shell)
                found['trimmed'] = trimmed
                if taken.any():
                    if trimmed > MASKED_LIMIT:
                        # a spot with more than that given away lends no widths to the file's covariance, only to that
                        # of the files without one, for 'neighbour' (`_spotShares`)
                        found['_kept'], found['_widths'] = found.get('_widths'), None
                    found['_trim'] = _trimRecord(whole, taken & whole & cut.good, (
                        _goingOn(cut.a3, place['a3']), _goingOn(geo['height'], height) - rows[0],
                        _goingOn(geo['angle'], place['gamma']) - columns[0]))
                close = _closeOthers(touched, others, othersQ, geo, cut, rows, columns)
                peakRegion = (u <= 1.0) & cut.good
                if close and peakRegion.any():
                    where = np.nonzero(peakRegion)
                    low = np.array([int(a.min()) for a in where])
                    box = tuple(slice(a, int(b.max()) + 1) for a, b in zip(low, where))
                    found['_close'] = {'region': np.array(peakRegion[box]), 'low': low, 'others': close,
                                       'own': _regionCovariance(np.array(functionals) @ (_axes(place['lab']) * radii), geo,
                                                                peakSigmas)}
                found['badFit'] = None
                found['centreByHand'] = manual is not None
                found['_map'] = cut.mapShare()
                # the flags are those of the ellipsoid; a shell that is cut
                # still gives a background
                edgeA3 = _span(geo['a3'], place['a3'], halfA3)[2]
                edgeBackground = False
                edgeDetector = _span(geo['height'], height, halfZ)[2] or                     _span(geo['angle'], place['gamma'], halfGamma)[2]
                near = (((apart @ _axes(q)) / radii) ** 2).sum(axis=1) <= shell ** 2
                peakNear = (((apart @ _axes(q)) / radii) ** 2).sum(axis=1) <= 1.0
                # the region is decided in Q; on the detector and in A3 it is,
                # to first order, the image of the ellipsoid under the three
                # functionals: `shadow` times a unit vector
                found['region'] = {'shape': 'ellipsoid', 'steps': steps[:2], 'rows': rows[:2],
                                   'columns': columns[:2], 'centre': (float(place['a3']), float(place['gamma']),
                                                                      float(height)),
                                   'halves': (float(halfA3), float(halfGamma), float(halfZ)), 'blocked': [],
                                   'shadow': np.array(functionals) @ (_axes(place['lab']) * radii),
                                   'shell': float(shell)}
            else:
                halfA3 = halfA3 if a3Width is None else float(a3Width)
                halfGamma = halfGamma if twoThetaWidth is None else np.deg2rad(float(twoThetaWidth))
                halfZ = halfZ if zWidth is None else float(zWidth)
                own = dict((_key(h), w) for h, w in (a3Widths or {}).items()).get(_key(hkl))
                if own is not None:
                    halfA3 = float(own)
                hand = manual if manual is not None else automatic      # (ZEBRA) the peak found
                if hand is not None:
                    before = np.array([place['a3'], place['gamma'], height])
                    place = dict(place, **dict((name, float(v) if name == 'a3' else np.deg2rad(float(v)))
                                               for name, v in zip(('a3', 'gamma'), hand[:2]) if v is not None))
                    height = height if hand[2] is None else float(hand[2])
                    offsets = offsets - (np.array([place['a3'], place['gamma'], height]) - before)[:, None]
                wasWidened, widenedBy = False, None
                if widening:
                    radiiHalves = np.array([halfA3, halfGamma, halfZ], dtype=float)
                    halfA3, halfGamma, halfZ = (float(v) for v in _widened(
                        splitRecord, widthLenders, radiiHalves, geo, place, height, ends,
                        (a3Width is not None or own is not None, twoThetaWidth is not None, zWidth is not None)))
                    wasWidened = bool(np.any(np.array([halfA3, halfGamma, halfZ]) > radiiHalves))
                    with np.errstate(divide='ignore', invalid='ignore'):
                        widenedBy = [float(v) for v in np.array([halfA3, halfGamma, halfZ]) / radiiHalves]
                distance = np.linalg.norm(apart, axis=1)
                blocked, narrowed = set(), False
                wide = np.array([halfA3, halfGamma, halfZ], dtype=float)
                if narrow:
                    least, spotShape = None, None
                    if splitRecord is not None:
                        # not drawn in below the spot: peakSigmas widths of its shape, in A3, angle and height; its own
                        # where it is strong, else that of the strong spots of its file (`_spotShapeOf`), for every
                        # reflection
                        spotShape = _spotShapeOf(splitRecord, widthLenders) if widening else None
                        if spotShape is None and splitRecord['own'] is not None and splitRecord['ownStrong']:
                            spotShape = np.asarray(splitRecord['own'][1], dtype=float)
                    if spotShape is not None:
                        toGeo = np.linalg.inv(splitRecord['toPixels'])
                        least = float(mine.get('peakSigmas', peakSigmas)) * np.sqrt(np.clip(np.diag(
                            toGeo @ spotShape @ toGeo.T), 0.0, None))
                    (halfA3, halfGamma, halfZ), blocked, narrowed = _narrowed(geo, offsets, distance,
                                                                              (halfA3, halfGamma, halfZ), ends, own,
                                                                              least=least)
                wholeA3 = halfA3 + max(ends * halfA3, 2.0 * geo['step']) if ends else halfA3
                steps = _span(geo['a3'], place['a3'], wholeA3)
                rows = _span(geo['height'], height, halfZ)
                columns = _span(geo['angle'], place['gamma'], halfGamma)
                cut = _Cut(data, geo, steps[:2], rows[:2], columns[:2])
                # where the spot is on the panel, in the cut: the centre of its masked share (`_spotRecord`)
                cut.centrePixel = (_indexOf(geo['height'], height) - rows[0], _indexOf(geo['angle'], place['gamma']) - columns[0])
                _block(cut, place['a3'], halfA3, blocked)
                _leaveOutOthers(cut, geo, place, height, offsets, distance, (halfA3, halfGamma, halfZ), wholeA3)
                if method == 'box':
                    # the peak window gives away what lies in another reflection's window and nearer that one: its spot,
                    # not this one's (an absent reflection just outside a strong one's window took
                    # a third of it); profile, intArea and adaptive fit a curve summed over the window and are only flagged
                    trimmed = _trimBox(cut, place, height, geo, offsets, distance, (halfA3, halfGamma, halfZ), peakSigmas)
                    found, _curve = _box(cut, place['a3'], halfA3, ends)
                    found['badFit'] = None
                    found['trimmed'] = trimmed
                    if trimmed > MASKED_LIMIT:
                        # a spot with more than that given away lends no widths to the file's covariance, only to that
                        # of the files without one, for 'neighbour' (`_spotShares`)
                        found['_kept'], found['_widths'] = found.get('_widths'), None
                    if cut.taken.any():
                        found['_trim'] = _trimRecord(cut.window, cut.taken, (
                            _goingOn(cut.a3, place['a3']), _goingOn(geo['height'], height) - rows[0],
                            _goingOn(geo['angle'], place['gamma']) - columns[0]))
                else:
                    found = _profile(cut, place['a3'], halfA3, geo['step'], badFitP,
                                     numerical=method == 'intArea', flat=bool(blocked))
                    if method == 'adaptive':
                        # the box's sum, for where no reflection is located and adaptive is the box as it is: on a copy
                        # of the cut that gives away what the box gives away (`_trimBox`)
                        asBox = copy.copy(cut)
                        for name in ('good', 'y', 'variance', 'fixed'):
                            setattr(asBox, name, np.array(getattr(cut, name)))
                        boxTrimmed = _trimBox(asBox, place, height, geo, offsets, distance, (halfA3, halfGamma, halfZ),
                                              peakSigmas)
                        found['_asBox'] = (_box(asBox, place['a3'], halfA3, ends)[0], boxTrimmed, _trimRecord(
                            asBox.window, asBox.taken, (_goingOn(asBox.a3, place['a3']),
                                                        _goingOn(geo['height'], height) - rows[0],
                                                        _goingOn(geo['angle'], place['gamma']) - columns[0]))
                            if asBox.taken.any() else None)
                    fitted.append((found, cut, place['a3'], halfA3, geo['step'], found.pop('noPeak')))
                if found.get('noBackground'):
                    found['badFit'] = None          # (ZEBRA) nothing was fitted: no background inside the scan
                # cut is a peak that reaches past the scan. A window that does
                # is a lesser thing: the other end still gives a background,
                # and the reflection is whole
                edgeA3 = _span(geo['a3'], place['a3'], halfA3)[2] and                     _reaches(cut, place['a3'], halfA3, found['background'], geo['a3'])
                edgeBackground = bool(steps[2]) and not edgeA3
                edgeDetector = rows[2] or columns[2]
                # another reflection is in the box if it crosses the sphere
                # within the A3 window and is then seen within the detector
                # window: the same three functionals that gave the extent
                inPeak = np.abs(offsets[0]) <= halfA3
                inBackground = (np.abs(offsets[0]) <= wholeA3) & ~np.isin(np.sign(offsets[0]), list(blocked))
                near = (inPeak | inBackground) & (np.abs(offsets[1]) <= halfGamma) & (np.abs(offsets[2]) <= halfZ)
                peakNear = inPeak & (np.abs(offsets[1]) <= halfGamma) & (np.abs(offsets[2]) <= halfZ)
                found['narrowed'] = bool(narrowed)
                found['ownShared'] = bool(splitRecord is not None and splitRecord.get('ownShared'))
                found['ownStrong'] = bool(splitRecord is not None and splitRecord['ownStrong'])
                found['widened'] = wasWidened
                found['widenedBy'] = widenedBy
                found['_ends'] = ends
                found['centreByHand'] = manual is not None
                found['a3HalfWidth'] = float(halfA3)
                # What the number was made from, so that it can be looked at:
                # the rocking curve of exactly the pixels and steps used, and
                # where the background line (found['background'] and
                # found['slope'], per pixel) has its origin in A3.
                found['_map'] = cut.mapShare()
                found['curve'] = {'a3': cut.a3.copy(), 'y': cut.y.sum(axis=(1, 2)),
                                  'sigma': np.sqrt(cut.variance.sum(axis=(1, 2))),
                                  'used': cut.good.sum(axis=(1, 2)), 'predicted': float(place['a3']),
                                  'half': float(halfA3), 'blocked': sorted(blocked)}
                found['lineOrigin'] = float(place['a3'])
                found.setdefault('slope', 0.0)
                # and the region itself: the steps, rows and columns that were cut out
                found['region'] = {'shape': 'box', 'steps': steps[:2], 'rows': rows[:2], 'columns': columns[:2],
                                   'centre': (float(place['a3']), float(place['gamma']), float(height)),
                                   'halves': (float(halfA3), float(halfGamma), float(halfZ)),
                                   'blocked': sorted(blocked)}
                # the other reflections whose spots may reach into the peak window, where they are in the cut: 'neighbour'
                # goes by what of them is in it (`_neighbourFlags`, at the end, when the window and the widths are known)
                # by the window before it was drawn in, so that the neighbour that drew it in is one of them
                reach = (np.abs(offsets) <= 2.0 * wide[:, None]).all(axis=0)
                close = _closeOthers(np.flatnonzero(reach & (np.linalg.norm(apart, axis=1) > SAME_Q)), others, othersQ, geo,
                                     cut, rows, columns)
                if close:
                    found['_close'] = {'good': np.packbits(cut.good), 'shape': cut.good.shape, 'a3': cut.a3.copy(),
                                       'others': close,
                                       'own': _regionCovariance(np.diag([halfA3, halfGamma, halfZ]), geo, peakSigmas)}
            gap = np.linalg.norm(apart, axis=1)
            near &= gap > SAME_Q
            # in the peak region its intensity is in this one ('neighbour'); in the background only, the background
            # (neighbourInBackground, not dropped by skip flagged)
            peakNear = peakNear & near
            behind = near & ~peakNear
            # the other reflections round this one, to be drawn with the region
            around = np.flatnonzero((gap > SAME_Q) & (np.abs(offsets) <= 6.0 * extent[:, None]).all(axis=0))
            found['nearby'] = []
            for j in around[np.argsort(gap[around])][:12]:
                # found with the first-order offsets, placed exactly
                there = _place(othersQ[j], geo)
                if there is not None:
                    found['nearby'].append({'hkl': [float(v) for v in others[j]], 'a3': there['a3'],
                                            'gamma': there['gamma'],
                                            'height': float(geo['offset'] + geo['radius'] * np.tan(there['nu']))})
            neighbour = [float(v) for v in others[np.flatnonzero(peakNear)[np.argmin(gap[peakNear])]]] \
                if peakNear.any() else None
            inBackground = [float(v) for v in others[np.flatnonzero(behind)[np.argmin(gap[behind])]]] \
                if behind.any() else None
            if 'panel' in geo or here is not None:          # what the search did
                found.update(shift=None, moved=False, peakNotFound=False, twoPeaks=False,
                             searchSignificance=float('nan') if searched is None else searched['significance'])
                if searched is not None:
                    found.update(peakNotFound=searched['centre'] is None and not searched['twoPeaks'], twoPeaks=searched['twoPeaks'])
                if here is not None:
                    found['centreFrom'] = here[4] if use is not None or method not in ('shape', 'gaussian') else 'neighbours'
                    if here[4] != 'prediction' and method not in ('shape', 'gaussian'):
                        _searchSays(found, centreAt - start[0], start[2])
                elif use is not None and method not in ('shape', 'gaussian'):
                    _searchSays(found, use - start[0], start[2])
            lorentz = seen['lorentz']
            found['_toIndex'] = _toIndex(geo, seen, place, functionals)
            found.update({
                'hkl': list(hkl), 'file': getattr(df, 'fileName', ''), 'fileIndex': index, 'method': method,
                'lorentz': lorentz, 'F2': found['intensity'] / lorentz, 'sigmaF2': found['sigma'] / lorentz,
                'a3': seen['a3'], 'gamma': seen['gamma'], 'nu': seen['nu'], 'step': seen['step'],
                'row': seen['row'], 'column': seen['column'], 'q': q,
                'edgeA3': bool(edgeA3), 'edgeBackground': bool(edgeBackground),
                'edgeDetector': bool(edgeDetector), 'masked': float(found['masked']),
                'onRing': UB.ringAt(float(np.linalg.norm(q)), rings, ringTolerance),
                'neighbour': neighbour, 'neighbourInBackground': inBackground})
            results.append(found)
            if splitPeaks:
                splitting.append((found, splitRecord))
        if splitting:
            _splitSays(splitting, data, geo, peakSigmas)
    # Where a reflection cannot say where it is, `reference` can: its centre
    # (A3, degrees) and width as found elsewhere, e.g. at the lowest
    # temperature of a series. {hkl: (centre, width)}, see `series`.
    known = dict((_key(hkl), value) for hkl, value in (reference or {}).items())
    located = [f[0] for f in fitted if not f[5] and not f[0].get('_rejected', f[0]['badFit'])
               and f[0]['intensity'] > 10.0 * f[0]['sigma'] and '_split' not in f[0]]
    if method in ('profile', 'intArea', 'adaptive') and known:
        for found, cut, centre, half, step, noPeak in fitted:
            if any(found is r for r in located) or _key(found['hkl']) not in known:
                continue
            middle, width = known[_key(found['hkl'])]
            width = float(np.clip(width, 0.5 * step, max(half, 0.5 * step)))
            if method == 'adaptive':
                window = min(half, 4.0 * width + 0.5 * step)
                found.update(_box(cut, middle, window, found.get('_ends', background))[0], window=float(window),
                             centre=float(middle), width=width, chi2=None, dof=None, pValue=None, widthDof=None,
                             widthPValue=None, badFit=None, fromReference=True, lineOrigin=float(middle))
            elif noPeak:
                again = _fixedProfile(cut, middle, half, width, numerical=method == 'intArea', badFitP=badFitP)
                if not again['_rejected']:
                    found.update(again, fromReference=True, lineOrigin=float(middle))
    if method == 'adaptive':
        asBoxOf = {}
        for found, cut, centre, half, step, noPeak in fitted:
            asBoxOf[id(found)] = found.pop('_asBox', None)
            found['badFit'] = None
            # (ZEBRA) the number is that of the box: its background is not the line of the fit
            found.pop('backgroundFrom', None)
            found.pop('backgroundSteps', None)
            if not flatPanel.CYLINDER:
                found['noneLocated'] = not located          # (ZEBRA) said with the files: fullBoxMessage
        if not located:
            # no reflection says how wide a rocking curve is: the box as it is
            for found, cut, centre, half, step, noPeak in fitted:
                asBox = asBoxOf.get(id(found))
                found.update(_box(cut, centre, half, found.get('_ends', background))[0] if asBox is None else asBox[0],
                             window=float(half), centre=None, width=None,
                             chi2=None, dof=None, pValue=None, widthDof=None, widthPValue=None)
                if asBox is not None:
                    # what the box gave away, as the box says it (`_trimShares` takes the record as for the box)
                    found['trimmed'] = asBox[1]
                    if asBox[1] > MASKED_LIMIT:
                        found['_kept'], found['_widths'] = found.get('_widths'), None
                    if asBox[2] is not None:
                        found['_trim'] = asBox[2]
                if not flatPanel.CYLINDER:
                    # (ZEBRA) also where a reference gave a window: that window is not used, and the line is the box's
                    found.update(referenceNotUsed=bool(found.pop('fromReference', False)), lineOrigin=float(centre))
    if located:
        if True:
            # the width of a rocking curve: a part that is an angle (mosaic)
            # and a part that is a thickness in Q, which the crystal crosses
            # at a rate set by the Lorentz factor
            widths = np.array([r['width'] for r in located])
            factors = np.array([r['lorentz'] for r in located])
            parts = None
            if len(located) >= 4 and np.ptp(factors) > 0.2 * factors.mean():
                from scipy.optimize import nnls
                parts = nnls(np.column_stack([np.ones_like(factors), factors ** 2]), widths ** 2)[0]
            for found, cut, centre, half, step, noPeak in fitted:
                if found.get('fromReference'):
                    continue
                width = float(np.median(widths)) if parts is None else \
                    float(np.sqrt(parts[0] + parts[1] * found['lorentz'] ** 2))
                width = float(np.clip(width, 0.5 * step, max(half, 0.5 * step)))
                if method == 'adaptive':
                    # the reflection's own width where it has one worth the
                    # name, and its own centre; else those of the others. A strong spot that is no Gaussian (chi2 above
                    # CHI2_LIMIT) lends no width but keeps its own (DMC's strong spots, 0.5 to 1
                    # degree off their prediction, were cut by the others' window there)
                    own = any(found is r for r in located) or (not noPeak and found['intensity'] > 10.0 * found['sigma']
                                                               and '_split' not in found)
                    middle = found['centre'] if own else centre
                    window = min(half, 4.0 * (max(width, found['width']) if own else width) + 0.5 * step)
                    found.update(_box(cut, middle, window, found.get('_ends', background))[0], window=float(window),
                                 centre=float(middle), width=found['width'] if own else width, chi2=None,
                                 widthDof=found['dof'] if own else None,
                                 widthPValue=found['pValue'] if own else None, dof=None, pValue=None,
                                 lineOrigin=float(middle))
                elif noPeak:
                    again = _fixedProfile(cut, centre, half, width, numerical=method == 'intArea', badFitP=badFitP)
                    if again['_rejected']:
                        continue
                    found.update(again)
    for found, cut, centre, half, step, noPeak in fitted:
        found['F2'] = found['intensity'] / found['lorentz']
        found['sigmaF2'] = found['sigma'] / found['lorentz']
    # (ZEBRA) the second pass of 'shape' and 'gaussian': the strong ones keep their own shape, the others take that of the
    # strong ones round them on the panel (the whole and unmasked ones; failing those, any strong one) in the files of the
    # same wavelength and A3 step integrated with them, and without a strong one the region is the ellipsoid of the radii
    def alike(geo, other):
        return abs(geo['k'] - other['k']) <= LIBRARY_WAVELENGTH * max(geo['k'], other['k']) and \
            abs(abs(geo['step']) - abs(other['step'])) <= LIBRARY_STEP * max(abs(geo['step']), abs(other['step']))

    # the shift the strong spots of a file share (their median), where there are LOCATE_LEAST of them
    shiftsOf = {}
    for _found, record, _data, other in shaped:
        if record['ownStrong']:
            shiftsOf.setdefault(id(other), []).append(np.asarray(record['own'][0], dtype=float) - record['predicted'])
    sharedShift = dict((where, np.median(shifts, axis=0)) for where, shifts in shiftsOf.items() if len(shifts) >= LOCATE_LEAST)

    def giving(which, like=None):
        return [(record['gamma'], record['nu'], record['own'][1], _ownShift(record, peakSigmas, sharedShift.get(id(other))))
                for _found, record, _data, other in shaped if record[which] and (like is None or alike(like, other))]
    strongs = list(strongShapes or []) + (giving('strong') or giving('ownStrong'))
    libraries = {}
    shapesKnown = dict((_key(hkl), value) for hkl, value in (referenceShapes or {}).items())
    lending = {}
    chosen = []
    for found, record, data, geo in shaped:
        if id(geo) not in libraries:
            libraries[id(geo)] = list(strongShapes or []) + (giving('strong', geo) or giving('ownStrong', geo))
            # whether the file has a strong spot of its own: without one, every shape it takes is another file's
            lending[id(geo)] = any(other['ownStrong'] for _f, other, _d, where in shaped if where is geo)
        offset = True
        if record['ownStrong']:
            (centre, covariance), source = record['own'], 'own'
        elif _key(found['hkl']) in shapesKnown:
            shift, covariance = (np.asarray(v, dtype=float) for v in shapesKnown[_key(found['hkl'])])
            centre, source = record['predicted'] + shift, 'reference'
            found['fromReference'] = True
        elif libraries[id(geo)]:
            (centre, covariance, offset), source = _neighbourShape(record, libraries[id(geo)]), 'neighbours'
        else:
            centre, covariance, source = record['predicted'], record['start'], 'radii'
        if not record['ownStrong'] and record['found'] is not None:
            centre, offset = record['found'], True          # its peak was found: there
        elif not record['ownStrong'] and source != 'reference' and record.get('locatedAt') is not None:
            # not found: where the UB refitted to the strong spots found, or their median offset, puts it (as box and
            # ellipsoid take it)
            centre, offset = np.asarray(record['locatedAt'], dtype=float), True
        peakOf, shellOf = found.pop('_sigmas', (peakSigmas, shellSigmas))
        chosen.append((np.asarray(centre, dtype=float), covariance, source, offset, peakOf, shellOf,
                       _region(covariance, peakOf, geo['step'], a3Steps, a3Sigmas)))
    # every reflection's region in its file, so that a pixel-step is counted for one of them only
    regions = [(id(geo), _key(found['hkl']), c[0], np.asarray(record['predicted'], dtype=float),
                np.linalg.inv(c[6]) / c[4] ** 2, c[4] * np.sqrt(np.diag(c[6])))
               for (found, record, _d, geo), c in zip(shaped, chosen)]
    for (found, record, data, geo), (centre, covariance, source, offset, peakOf, shellOf, _own) in zip(shaped, chosen):
        # a rival: its region reaches this one's shell, where its pixel-steps are not background either
        rivals = [(key, middle, predicted, scaled) for where, key, middle, predicted, scaled, reach in regions
                  if where == id(geo) and key != _key(found['hkl'])
                  and np.all(np.abs(middle - centre) <= reach + shellOf * np.sqrt(np.diag(_own)))]
        _shapeLast(found, record, data, geo, method, centre, covariance, source, peakOf, shellOf, badFitP,
                   a3Steps, a3Sigmas, rivals)
        found['shapeOtherFile'] = bool(source == 'neighbours' and not lending[id(geo)])
        # no strong spot round it was found within its own size of its prediction: it is where it is predicted
        found['noOffset'] = not offset
        if record['found'] is not None:
            _searchSays(found, np.asarray(found['spotCentre']) - record['predicted'], record['start'])
        found['F2'] = found['intensity'] / found['lorentz']
        found['sigmaF2'] = found['sigma'] / found['lorentz']
    keptOf, localOf = {}, {}
    covarianceOf = _spotShares(results, keptOf, localOf)
    _trimShares(results, covarianceOf, localOf)
    _neighbourFlags(results, covarianceOf, keptOf, localOf)
    for found in results:
        found.pop('_toIndex', None)
    _wideSpots(results, spotsOf)
    _ubOffsets(results)
    _heldOffsetFlags(results, not search, spotsOf)
    # the background of each result and its rocking curve on the scale of the counts, which is what is drawn under them
    # (on DMC); the map it holds in detectorBackground
    for found in results:
        if '_split' in found:
            # the split-peak rule: the two parts summed, in the region of that reflection where it was set by hand
            mine = handSet.get(_key(found['hkl']), {})
            _splitApply(found, float(mine.get('peakSigmas', peakSigmas)), float(mine.get('shellSigmas', shellSigmas)))
        _countScale(found)
        found.pop('_rejected', None)
        found.pop('_ends', None)
        if _key(found['hkl']) in handSet:
            found['byHand'] = dict(handSet[_key(found['hkl'])])
    if stitch and len(ds) > 1 and not stopped:
        settings = dict(method=method, radial=radial, transverse=transverse, vertical=vertical, shell=shell,
                        background=background, a3Width=a3Width, twoThetaWidth=twoThetaWidth, zWidth=zWidth,
                        centring=centring, ringTolerance=ringTolerance, badFitP=badFitP, solidAngle=solidAngle,
                        reference=reference, narrow=narrow, a3Widths=a3Widths, centres=centres, stop=stop)
        settings.update(search=search, searchA3=searchA3, searchPixels=searchPixels, propagation=propagation,
                        splitPeaks=splitPeaks, byHand=byHand)
        if method in ('shape', 'gaussian'):
            settings.update(peakSigmas=peakSigmas, shellSigmas=shellSigmas, strong=strong, strongShapes=strongs,
                            a3Steps=a3Steps, a3Sigmas=a3Sigmas)
        results += _stitched(ds, ub, results, settings)
    return results


def _countScale(found):
    """The background of the detector added back to what is shown of a result: `background` (per pixel and step), and its
    rocking curve, 'y', 'background' and 'model', so that they are on the scale of the counts; the mean of the map over
    the pixels used in detectorBackground (0 where none was subtracted). The intensity and its error are not changed."""
    level, steps = found.pop('_map', (0.0, None))
    found['detectorBackground'] = float(level)
    if level == 0.0:
        return
    if found.get('background') is not None and np.isfinite(found['background']):
        found['background'] = float(found['background'] + level)
    curve = found.get('curve')
    if curve is None:
        return
    if steps is not None and len(steps) == len(curve['y']):
        curve['y'] = np.asarray(curve['y']) + steps
        if curve.get('model') is not None:
            curve['model'] = np.asarray(curve['model']) + steps
    if curve.get('background') is not None and np.isfinite(curve['background']):
        curve['background'] = float(curve['background'] + level)


def fullBoxMessage(results):
    """(ZEBRA) What to say about the results of 'adaptive' that took the full box because no reflection was located in the
    files integrated together: those files and why.

    Args:

        - results (list): results of `integrate`

    Returns:

        - the message (str); '' where no result took the full box
    """
    files = []
    for result in results:
        name = os.path.basename(str(result.get('file', ''))) or '?'
        if result.get('noneLocated') and name not in files:
            files.append(name)
    if not files:
        return ''
    reference = any(result.get('referenceNotUsed') for result in results)
    return ('adaptive: no reflection located in %s (no peak fitted with I/sigma above 10), so no width to set the window by: '
            'the full box of the radii%s' % (', '.join(files), ', and not the window of the reference' if reference else ''))


#: heldOffset of the box family and the ellipsoid: the held region holds less than this share of the spot moved by the
#: common offset of its file (heldShare)
HELD_SHARE = 0.98


def _shareLenders(spotsOf):
    """{file index: the strong spots that lend their shapes, for `_neighbourShape`}: (gamma, nu, covariance, None) of
    the whole and unmasked ones, failing those of any strong one with its own shape. spotsOf as for `_wideSpots`."""
    lenders = {}
    for index, spots in spotsOf.items():
        lenders[index] = ([(g, n, c, None) for g, n, _p, c, whole, _s in spots.values() if c is not None and whole]
                          or [(g, n, c, None) for g, n, _p, c, _w, strong in spots.values() if c is not None and strong])
    return lenders


def _heldShare(found, spotsOf, lenders):
    """The share of its spot that a held result of the box family or the ellipsoid holds (`_windowShare`), with the
    spot at its prediction moved by ubOffset along A3: the spot's own shape where it is strong, else that of the strong
    spots of its file (`_neighbourShape`). None where there is no record of the spot or no shape to take."""
    spot = spotsOf.get(found.get('fileIndex'), {}).get(_key(found['hkl']))
    if spot is None or not np.isfinite(found.get('intensity', np.nan)):
        return None
    if spot[5] and spot[3] is not None:
        covariance = spot[3]
    elif lenders.get(found.get('fileIndex')):
        covariance = _neighbourShape({'gamma': spot[0], 'nu': spot[1], 'predicted': None},
                                     lenders[found['fileIndex']])[1]
    else:
        return None
    try:
        share = _windowShare(found, covariance, np.asarray(spot[2], dtype=float),
                             spotA3=float(found['a3']) + float(found['ubOffset']))
    except (ValueError, np.linalg.LinAlgError):
        return None
    return float(share) if share is not None and np.isfinite(share) else None


def _heldOffsetFlags(results, held, spotsOf=None):
    """heldOffset: the regions are held where the UB puts them (`held`: ubPositions, or the search off), the strong spots
    of the file sit off their predictions (ubOffset, `_ubOffsets`), and this result may miss its spot. shape and
    gaussian: it sits at its prediction, no shift lent by the strong spots round it (noOffset) and none of its own (nor
    its region from the radii, which take none); a result that took a shift is placed and kept. The box family and the
    ellipsoid take no shift where they are held: heldShare is the share of the spot their region holds with the spot
    moved by ubOffset (`_heldShare`), and heldOffset is where it is below HELD_SHARE or not known. A centre set by hand
    is kept. skip flagged drops heldOffset. Every result gets both keys (heldShare None where it is not reckoned);
    nothing else changes. spotsOf as for `_wideSpots`."""
    spotsOf = spotsOf or {}
    lenders = _shareLenders(spotsOf)
    for found in results:
        found['heldShare'] = None
        offset = bool(held and found.get('ubOffset') is not None and '_split' not in found
                      and not found.get('centreByHand'))
        if found.get('method') in ('shape', 'gaussian'):
            found['heldOffset'] = offset and bool(found.get('noOffset') or found.get('shapeFrom') == 'radii')
            continue
        if offset:
            found['heldShare'] = _heldShare(found, spotsOf, lenders)
        found['heldOffset'] = offset and not (found['heldShare'] is not None and found['heldShare'] >= HELD_SHARE)


def _ubOffsets(results, strong=10.0, least=3):
    """Where the strong spots of a file are along A3 against their predictions (on DMC's
    tutorial pair they sit 0.5 to 1 degree before them, and narrowing against a neighbour then puts a spot's own peak into
    its background). Each result gets 'ubOffset': the median offset (degrees, spot less prediction) of the results of its
    file with I/sigma above `strong`, where that is larger than their median width along A3 and there are `least` of them
    at least; else None. Where a spot is: the centre of its own shape (shape, gaussian), the centroid of its rocking
    curve less the background in the window (the box family), or the centroid along A3 of the net counts in its region
    (the ellipsoid). Nothing else changes."""
    byFile = {}
    for found in results:
        a3Spot = found.pop('_a3Spot', None)
        intensity, sigma = found.get('intensity', np.nan), found.get('sigma', np.nan)
        if '_split' in found or not (np.isfinite(intensity) and np.isfinite(sigma) and intensity > strong * sigma):
            continue
        if found.get('spotCentre') is not None and found.get('covariance') is not None:
            centre, width = float(found['spotCentre'][0]), float(np.sqrt(np.asarray(found['covariance'])[0, 0]))
        elif found.get('curve') is not None:
            curve = found['curve']
            x, used = np.asarray(curve['a3'], dtype=float), np.asarray(curve['used'], dtype=float)
            level = found['background'] + found.get('slope', 0.0) * (x - found.get('lineOrigin', curve['predicted']))
            inside = (np.abs(x - curve['predicted']) <= curve['half']) & (used > 0)
            net = np.clip((np.asarray(curve['y'], dtype=float) - level * used)[inside], 0.0, None)
            if not net.sum() > 0:
                continue
            centre = float(net @ x[inside] / net.sum())
            width = float(np.sqrt(net @ (x[inside] - centre) ** 2 / net.sum()))
        elif a3Spot is not None:
            centre, width = a3Spot
        else:
            continue
        byFile.setdefault(found['fileIndex'], []).append(((centre - found['a3'] + 180.0) % 360.0 - 180.0, width))
    said = {}
    for index, spots in byFile.items():
        offsets, widths = np.array(spots).T
        if len(spots) >= least and abs(np.median(offsets)) > np.median(widths):
            said[index] = float(np.median(offsets))
    for found in results:
        found['ubOffset'] = said.get(found['fileIndex'])


def elongatedSpots(results, factor=ELONGATED):
    """(box family) The reflections whose window widened (`_widened`) by more than `factor` on an axis over that of the
    radii: elongated spots (streaks, stacking faults). [(hkl, axis 'A3', 'angle' or 'height', the factor)], largest first.

    Args:

        - results (list): results of `integrate`

    Returns:

        - list
    """
    named = []
    for result in results:
        for axis, by in zip(('A3', 'angle', 'height'), result.get('widenedBy') or ()):
            if np.isfinite(by) and by > factor:
                named.append(([float(v) for v in result['hkl']], axis, float(by)))
    return sorted(named, key=lambda item: -item[2])


def elongatedMessage(results, factor=ELONGATED, most=8):
    """What the report says of `elongatedSpots`: how many, and the first `most` with the axis and the factor; '' for none."""
    named = elongatedSpots(results, factor)
    if not named:
        return ''
    listed = ', '.join('%s %s x%.1f' % (' '.join('%g' % v for v in hkl), axis, by) for hkl, axis, by in named[:most])
    return '%d (the window widened more than x%g on an axis: streaks or stacking faults?) %s%s' \
        % (len(named), factor, listed, ', ...' if len(named) > most else '')


def ubOffsetMessage(results):
    """What to say where the strong spots of a file sit off their predictions (`_ubOffsets`): the files, the median offset
    along A3, and that the UB is to be refined; '' where none do.

    Args:

        - results (list): results of `integrate`

    Returns:

        - the message (str)
    """
    files = {}
    for result in results:
        if result.get('ubOffset') is not None:
            files.setdefault(os.path.basename(str(result.get('file', ''))) or '?', result['ubOffset'])
    return '; '.join('the strong spots of %s sit %.2f degrees of A3 from their predictions (median): refine the UB'
                     % (name, offset) for name, offset in files.items())


# ---------------------------------------------------------------------------
# A series: the same reflections at many temperatures or fields
# ---------------------------------------------------------------------------

#: what a series can run along, and where a DataFile keeps it
PARAMETERS = {'temperature': 'temperature', 'field': 'magneticField', 'electric field': 'electricField'}


def _key(hkl):
    return tuple(float(np.round(v, 4)) + 0.0 for v in hkl)


def _indexOf(values, value):
    """The fractional index at which `values` (the heights of the rows, or the angles of the columns) is `value`."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    return float(np.interp(value, values[order], np.arange(len(values), dtype=float)[order]))


def parameterOf(df, parameter='temperature'):
    """The temperature (K), field (T) or electric field of a file.

    Args:

        - df (DataFile): the file

    Kwargs:

        - parameter (str): 'temperature', 'field', 'electric field', 'file number' or 'file' (default 'temperature')

    Returns:

        - the mean of what the file holds (float), or nan. 'file number' is
          the scan number in the file name (dmc2022n012105.hdf: 12105). 'file'
          gives nan: the series then runs along the order of the files.
    """
    if parameter == 'file number':
        try:
            return float(int(os.path.splitext(os.path.basename(str(df.fileName)))[0].split('n')[-1]))
        except (AttributeError, ValueError):
            return float('nan')
    value = getattr(df, PARAMETERS.get(parameter, ''), None)
    try:
        value = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return float('nan')
    value = value[np.isfinite(value)]
    return float(value.mean()) if value.size else float('nan')


def series(ds, ub, hkls, parameter='temperature', method=None, reference=None, values=None, **settings):
    """Integrate the same reflections in every file of `ds`, each file on its own, and say for every result at which temperature (or field) it was measured.

    An order parameter, a rocking curve followed through a transition. Files
    are never merged or stitched.

    Args:

        - ds (DataSet): a DataSet, or any sequence of single-crystal DataFiles
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkls (list): as for `integrate`

    Kwargs:

        - parameter (str): 'temperature', 'field', 'electric field', 'file
          number', or 'file' for the order of the files; with `values` the
          name of what they are (default 'temperature')
        - method (str): any method of `integrate` (default None: as there)
        - reference (str or int): None, 'lowest', 'highest', or the index of a
          file. With a reference the methods that fit ('profile', 'intArea',
          'adaptive') take centre and width of a reflection they cannot
          locate from the same reflection in that file, where it could be
          located, instead of the predicted centre and the width of other
          reflections. Above a transition this integrates where the peak was.
          (ZEBRA) 'shape' and 'gaussian' take the shape and place of a
          reflection that is not strong from the same reflection in that
          file, where it is strong and whole there, before the shape of its
          neighbours ('referenceShapes' of `integrate`): the same spot on the
          same part of the detector, so no shape borrowed from elsewhere.
          'box' and 'ellipsoid' use a fixed region and do not need it.
          (default None)
        - values (list): one value per file, typed by hand (nan: none), instead
          of what the files hold (default None)
        - settings: passed on to `integrate` (radial, transverse, ..., progress and stop: with a reference the
          progress runs twice, over the reference file and over all)

    Returns:

        - the rows of `integrate`, each with 'x' (the parameter), 'parameter',
          'temperature', 'field' and 'referenceFile', sorted by reflection and
          then by x.
    """
    settings = dict(settings, method=method, stitch=False)
    files = list(ds)
    if values is not None:
        if len(values) != len(files):
            raise ValueError('%d values typed for %d files' % (len(values), len(files)))
        values = [float(v) for v in values]
    elif parameter == 'file':
        values = [float(i) for i in range(len(files))]
    elif parameter in PARAMETERS or parameter == 'file number':
        values = [parameterOf(df, parameter) for df in files]
    else:
        raise ValueError("a series runs along %s, 'file number' or 'file', not %r" % (', '.join(repr(p) for p in PARAMETERS), parameter))
    chosen = None
    if reference is not None and (method in ('profile', 'intArea', 'adaptive') or
                                  (method or defaultMethod()) in ('shape', 'gaussian')):
        finite = [i for i, v in enumerate(values) if np.isfinite(v)]
        if reference == 'lowest':
            chosen = min(finite, key=lambda i: values[i]) if finite else None
        elif reference == 'highest':
            chosen = max(finite, key=lambda i: values[i]) if finite else None
        else:
            chosen = int(reference)
            if not 0 <= chosen < len(files):
                raise ValueError('the reference is file %d, and there are %d files' % (chosen, len(files)))
    known, shapes = {}, {}
    shaping = (method or defaultMethod()) in ('shape', 'gaussian')
    if chosen is not None:
        for row in integrate([files[chosen]], ub, hkls, **settings):
            if shaping:
                # the reflection's own shape where it is strong and whole: its place and shape in the other files
                if row.get('shapeFrom') == 'own' and row['intensity'] > settings.get('strong', SHAPE_STRONG) * row['sigma'] \
                        and not row['edgeA3'] and not row['edgeDetector'] and row['masked'] <= MASKED_LIMIT:
                    shapes[_key(row['hkl'])] = (np.asarray(row['spotCentre'], dtype=float)
                                                - np.array([row['a3'], row['row'], row['column']], dtype=float),
                                                np.asarray(row['covariance'], dtype=float))
            elif row.get('width') and row.get('centre') is not None and not row.get('badFit') \
                    and not row.get('constrained') and row['intensity'] > 10.0 * row['sigma']:
                known[_key(row['hkl'])] = (float(row['centre']), float(row['width']))
    if shaping:
        rows = integrate(files, ub, hkls, referenceShapes=shapes or None, **settings)
    else:
        rows = integrate(files, ub, hkls, reference=known or None, **settings)
    for row in rows:
        df = files[row['fileIndex']]
        row.update({'x': values[row['fileIndex']], 'parameter': parameter,
                    'temperature': parameterOf(df, 'temperature'), 'field': parameterOf(df, 'field'),
                    'referenceFile': None if chosen is None else getattr(files[chosen], 'fileName', ''),
                    'fromReference': bool(row.get('fromReference'))})
    rows.sort(key=lambda row: (_key(row['hkl']), row['x'] if np.isfinite(row['x']) else np.inf, row['fileIndex']))
    return rows


def seriesCurves(rows):
    """The rows of `series` reflection by reflection.

    Args:

        - rows (list): the rows of `series`

    Returns:

        - {hkl: {'x', 'intensity', 'sigma', 'F2', 'sigmaF2', 'centre',
          'width', 'file', 'flags'}}, each a list along the series. Centre
          (A3, degrees) and width (degrees) are nan where the method does not
          give them.
    """
    curves = {}
    for row in rows:
        curve = curves.setdefault(_key(row['hkl']), dict((name, []) for name in (
            'x', 'intensity', 'sigma', 'F2', 'sigmaF2', 'centre', 'width', 'file', 'flags')))
        for name in ('x', 'intensity', 'sigma', 'F2', 'sigmaF2', 'centre', 'width'):
            value = row.get(name)
            curve[name].append(float('nan') if value is None else float(value))
        curve['file'].append(row.get('file', ''))
        curve['flags'].append(flags(row))
    return curves


def _name(hkl):
    return '(%s)' % ' '.join('%d' % round(v) if abs(v - round(v)) < 1e-6 else '%.4g' % v for v in hkl)


def writeSeries(path, rows, wide=False, quantity='intensity', header=''):
    """Write the rows of `series` as a text table.

    Args:

        - path (str): a file name
        - rows (list): the rows of `series`

    Kwargs:

        - wide (bool): Long (the default): one line per reflection and file,
          with h k l, the file, x, temperature, field, I, sigma(I), F2,
          sigma(F2), centre, width and flags. Wide: one line per file, x
          first, then `quantity` and its sigma for every reflection: the shape
          a plotting program wants. (default False)
        - quantity (str): 'intensity' or 'F2' (default 'intensity')
        - header (str): `header` is written first, every line of it as a comment (default '')

    Returns:

        - the number of lines of data written (int)
    """
    lines = ['# ' + line for line in str(header).splitlines()]
    parameter = rows[0].get('parameter', 'x') if rows else 'x'
    if not wide:
        lines.append('# h k l file %s temperature field I sigma(I) F2 sigma(F2) centre width flags' % parameter.replace(' ', '_'))
        for row in rows:
            hkl = ['%d' % round(v) if _whole(row['hkl']) else '%.4f' % v for v in row['hkl']]
            numbers = [row.get(name) for name in ('x', 'temperature', 'field', 'intensity', 'sigma', 'F2', 'sigmaF2',
                                                  'centre', 'width')]
            lines.append(' '.join(hkl + [os.path.basename(str(row.get('file', '-'))) or '-'] +
                                  ['%.6g' % (float('nan') if v is None else v) for v in numbers] +
                                  [','.join(flags(row)) or '-']))
        count = len(rows)
    else:
        error = {'intensity': 'sigma', 'F2': 'sigmaF2'}[quantity]
        curves = seriesCurves(rows)
        files = []
        for row in rows:
            if (row['fileIndex'], row.get('file', ''), row['x']) not in files:
                files.append((row['fileIndex'], row.get('file', ''), row['x']))
        files.sort(key=lambda f: (f[2] if np.isfinite(f[2]) else np.inf, f[0]))
        lines.append('# %s file ' % parameter.replace(' ', '_') + ' '.join(
            '%s%s sigma%s' % ('I' if quantity == 'intensity' else 'F2', _name(hkl).replace(' ', ','),
                              _name(hkl).replace(' ', ',')) for hkl in curves))
        table = dict(((_key(row['hkl']), row['fileIndex']), row) for row in rows)
        for index, name, x in files:
            cells = ['%.6g' % x, os.path.basename(str(name)) or '-']
            for hkl in curves:
                row = table.get((hkl, index))
                cells += ['nan', 'nan'] if row is None else ['%.6g' % row[quantity], '%.6g' % row[error]]
            lines.append(' '.join(cells))
        count = len(files)
    with _opened(path) as handle:
        handle.write('\n'.join(lines) + '\n')
    return count


class _Joined(object):
    """The end of one scan and the start of the next as one scan: what
    `integrate` reads of a DataFile, for the steps round the joint."""

    def __init__(self, first, second, steps=80):
        a3First = np.asarray(first.A3, dtype=float).reshape(-1)
        a3Second = np.asarray(second.A3, dtype=float).reshape(-1)
        step = float(np.median(np.abs(np.diff(a3First))))
        rising = a3First[-1] >= a3First[0]
        # the step the scans share is measured twice; it is taken once
        new = (a3Second - a3First[-1]) * (1.0 if rising else -1.0) > 0.5 * step
        start = int(np.argmax(new)) if new.any() else len(a3Second)
        low, high = max(len(a3First) - steps, 0), min(start + steps, len(a3Second))
        self.A3 = np.concatenate([a3First[low:], a3Second[start:high]])
        self.counts = np.concatenate([np.asarray(first.counts)[low:], np.asarray(second.counts)[start:high]])
        self.monitor = np.concatenate([np.asarray(first.monitor, dtype=float).reshape(-1)[low:],
                                       np.asarray(second.monitor, dtype=float).reshape(-1)[start:high]])
        self.mask = np.concatenate([np.asarray(first.mask, dtype=bool)[low:],
                                    np.asarray(second.mask, dtype=bool)[start:high]])
        # the frames masked in each (`_maskedFrames`: frameMask where a DataFile has one, else every pixel masked in
        # df.mask), so that _scanA3 puts such a frame where it should be (the same in DMCpy)
        frames = [_maskedFrames(f, len(a3)) for f, a3 in ((first, a3First), (second, a3Second))]
        self.frameMask = np.concatenate([frames[0][low:], frames[1][start:high]])
        for name in ('normalization', 'pixelPosition', 'Ki', 'ki', 'q_temp', 'sampleOffsetZ'):
            setattr(self, name, getattr(first, name))
        for name in ('panel', 'instrGeometry', 'edgeMask'):        # (ZEBRA) the flat panel of the first: _join asks the same
            if hasattr(first, name):
                setattr(self, name, getattr(first, name))
        self.fileName = '%s + %s' % (getattr(first, 'fileName', ''), getattr(second, 'fileName', ''))
        # the two scans whole, and the first frame of each that is new: the background of the detector is taken from them
        self.parts = ((first, 0), (second, start))


def _join(first, second):
    """Whether `second` starts where `first` ends, with the same geometry."""
    a, b = np.asarray(first.A3, dtype=float).reshape(-1), np.asarray(second.A3, dtype=float).reshape(-1)
    if len(a) < 2 or len(b) < 2:
        return False
    step = float(np.median(np.abs(np.diff(a))))
    same = abs(float(first.Ki) - float(second.Ki)) < 1e-6 * float(first.Ki) \
        and np.shape(first.pixelPosition) == np.shape(second.pixelPosition) \
        and np.allclose(first.pixelPosition, second.pixelPosition) \
        and abs(float(first.sampleOffsetZ) - float(second.sampleOffsetZ)) < 1e-9 \
        and np.sign(a[-1] - a[0]) == np.sign(b[-1] - b[0])
    gap = ((b[0] - a[-1] + 180.0) % 360.0 - 180.0) * np.sign(a[-1] - a[0])
    return bool(same and -0.5 * step <= gap <= 1.5 * step)


def _stitched(ds, ub, results, settings):
    """Results over joined scans for the reflections two adjacent scans each
    cut."""
    extra = []
    for i, first in enumerate(ds):
        for j, second in enumerate(ds):
            # scans joined are normal-beam ones (a bisecting scan's A3 is not the angle it turns by)
            if i == j or 'bi' in (getattr(first, 'instrGeometry', 'nb'), getattr(second, 'instrGeometry', 'nb')) \
                    or not _join(first, second):
                continue
            cutFirst = set(tuple(np.round(r['hkl'], 4)) for r in results if r['fileIndex'] == i and r['edgeA3'])
            both = [r['hkl'] for r in results if r['fileIndex'] == j and r['edgeA3']
                    and tuple(np.round(r['hkl'], 4)) in cutFirst]
            if not both:
                continue
            joined = _Joined(first, second)
            for result in integrate([joined], ub, both, stitch=False, **settings):
                if result['edgeA3']:
                    continue
                result.update({'stitched': True, 'fileIndex': None, 'source': joined})
                extra.append(result)
    return extra


def merge(results):
    """One row per reflection and method from the per-file results: the mean weighted by 1/sigma^2, and how well the files agree.

    A measurement cut by the scan range or by the detector, or with more than
    MASKED_LIMIT of the peak masked, is not a measurement of the same thing as
    a complete one, so such ones are left out whenever a complete one exists;
    if all are cut the row is marked `incomplete`. A reflection cut by the
    scan in every one of several files is `split` between them -- the end of
    one scan and the start of the next -- and gets no number at all: the mean
    of two halves is not the reflection, and their sum counts the step the
    scans share twice. Results that are nan, and bad profile fits when a good
    one exists, are left out as well.

    Args:

        - results (list): the per-file results of `integrate`

    Returns:

        - list of rows. Each row: hkl, method, intensity, sigma, F2, sigmaF2,
          lorentz, files (the file names used), count (how many), scatter (the
          standard deviation of F2 between the files, None for one file), chi2
          (scatter against the errors, per degree of freedom; about 1 when the
          files agree), incomplete.
    """
    groups = {}
    for result in results:
        key = (result['method'],) + tuple(np.round(result['hkl'], 4))
        groups.setdefault(key, []).append(result)
    rows = []
    for key, group in groups.items():
        group = [r for r in group if np.isfinite(r['intensity']) and np.isfinite(r['sigma']) and r['sigma'] > 0]
        if not group:
            continue
        cut = lambda r: r['edgeA3'] or r['edgeDetector'] or r.get('masked', 0.0) > MASKED_LIMIT or _trimmedOut(r)
        for bad in (cut, lambda r: bool(r.get('badFit'))):
            if any(not bad(r) for r in group):
                group = [r for r in group if not bad(r)]
        split = len(group) > 1 and all(r['edgeA3'] for r in group)
        weight = np.array([1.0 / r['sigmaF2'] ** 2 for r in group])
        f2 = np.array([r['F2'] for r in group])
        mean = float(weight @ f2 / weight.sum())
        row = {'hkl': list(group[0]['hkl']), 'method': key[0],
               'F2': mean, 'sigmaF2': float(1.0 / np.sqrt(weight.sum())),
               'files': [r['file'] for r in group], 'count': len(group), 'scatter': None, 'chi2': None,
               'incomplete': bool(any(cut(r) for r in group)), 'split': bool(split)}
        if _canTrim(row):
            row['trimmed'] = float(max((r.get('trimmed') or 0.0) for r in group))
        weight = np.array([1.0 / r['sigma'] ** 2 for r in group])
        row['intensity'] = float(weight @ np.array([r['intensity'] for r in group]) / weight.sum())
        row['sigma'] = float(1.0 / np.sqrt(weight.sum()))
        row['lorentz'] = float(np.mean([r['lorentz'] for r in group]))
        if len(group) > 1:
            row['scatter'] = float(np.std(f2, ddof=1))
            row['chi2'] = float(np.sum((f2 - mean) ** 2 / np.array([r['sigmaF2'] ** 2 for r in group]))
                                / (len(group) - 1))
        if split:
            row.update({'F2': float('nan'), 'sigmaF2': float('nan'), 'intensity': float('nan'),
                        'sigma': float('nan')})
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# The rocking curve of a reflection
# ---------------------------------------------------------------------------

def rockingCurve(df, ub, hkl, radial=RADIAL, transverse=TRANSVERSE, vertical=None,
                 background=BACKGROUND, a3Width=None, twoThetaWidth=None, zWidth=None, details=False,
                 solidAngle=True, centring='P', propagation=None, narrow=True, trim=False, others=None, region=None):
    """The rocking curve of one reflection in one DataFile: C / (eps m) summed over the detector window of the box, at every step of its A3 window.

    The arguments are those of `integrate`, and the window is the one that
    method='box' cuts with them.

    Args:

        - df (DataFile): the file
        - ub (array): UB matrix (2 pi inside), sample frame
        - hkl (list): (h, k, l)

    Kwargs:

        - radial (float): as for `integrate` (default as there)
        - transverse (float): as for `integrate` (default as there)
        - vertical (float): as for `integrate` (default as there)
        - background (float): as for `integrate` (default BACKGROUND)
        - a3Width (float): as for `integrate` (default None)
        - twoThetaWidth (float): as for `integrate` (default None)
        - zWidth (float): as for `integrate` (default None)
        - details (bool): return the dict below as well (default False)
        - solidAngle (bool): as for `integrate` (default True)
        - centring (str): as for `integrate` (default 'P')
        - propagation: as for `integrate` (default None)
        - narrow (bool): as for `integrate` (default True)
        - trim (bool): without the pixel-steps the box gives away to its neighbours (`_trimBox`), as method='box' does;
          profile, intArea and adaptive do not (default False)
        - others (list): the other reflections asked for with it (hkl), neighbours as in `integrate`; those of the lattice
          and their satellites are always (default None)
        - region (dict): the region of a box result of `integrate` (its 'region'): the window takes its halves and blocked
          sides, as the box drew it in (no further than its spot), instead of drawing it in again; what is drawn is what
          was used (default None)

    Returns:

        - (a3, profile, sigma), a3 in degrees and sigma from counting
          statistics, or None if the reflection does not cross the Ewald
          sphere on the detector within the scan. With details=True a dict
          follows:

          a3        degrees at which the reflection is predicted
          half      half width of the peak part of the window, degrees; the steps
                    further from a3 than this are the two background ends
          weight    width of every step, radians
          used      pixels summed at every step
    """
    vertical = defaultRadii()[2] if vertical is None else vertical         # (ZEBRA) taller
    geo = _geometry(df)
    seen, place = _predict(df, _axisFrame(df, ub)[0], hkl, geo)
    if seen['step'] is None or not seen['onDetector']:
        return None
    data = _scanData(df, solidAngle)
    radii = np.array([radial, transverse, vertical], dtype=float)
    (halfA3, halfGamma, halfZ), functionals = _extent(place, geo, radii)
    halfA3 = halfA3 if a3Width is None else float(a3Width)
    halfGamma = halfGamma if twoThetaWidth is None else np.deg2rad(float(twoThetaWidth))
    halfZ = halfZ if zWidth is None else float(zWidth)
    ubFile = np.asarray(_axisFrame(df, ub)[0], dtype=float)
    height = geo['offset'] + geo['radius'] * np.tan(place['nu'])
    # the other reflections, as the box sees them: its window is drawn in at a neighbour and the side it is on blocked, and
    # their windows are left out of the background ends (what is drawn is what was used)
    apart = _others(ub, geo['k'], centring, propagation, [hkl] + [list(h) for h in (others or [])]) @ ubFile.T - seen['q']
    offsets = np.array([(apart @ UB.rotationA3(place['a3'])) @ g for g in functionals])
    distance = np.linalg.norm(apart, axis=1)
    blocked = set()
    if region is not None and region.get('shape') == 'box':
        (halfA3, halfGamma, halfZ) = (float(v) for v in region['halves'])
        blocked = set(float(side) for side in region['blocked'])
    elif narrow:
        (halfA3, halfGamma, halfZ), blocked, _drawnIn = _narrowed(geo, offsets, distance, (halfA3, halfGamma, halfZ),
                                                                  background)
    wholeA3 = halfA3 + max(background * halfA3, 2.0 * geo['step']) if background else halfA3
    steps = _span(geo['a3'], place['a3'], wholeA3)
    rows = _span(geo['height'], height, halfZ)
    columns = _span(geo['angle'], place['gamma'], halfGamma)
    cut = _Cut(data, geo, steps[:2], rows[:2], columns[:2])
    _block(cut, place['a3'], halfA3, blocked)
    _leaveOutOthers(cut, geo, place, height, offsets, distance, (halfA3, halfGamma, halfZ), wholeA3)
    if trim:
        _trimBox(cut, place, height, geo, offsets, distance, (halfA3, halfGamma, halfZ), SHAPE_PEAK)
    curve = (cut.a3.copy(), cut.y.sum(axis=(1, 2)), np.sqrt(cut.variance.sum(axis=(1, 2))))
    if not details:
        return curve
    return curve + ({'a3': place['a3'], 'half': float(halfA3), 'weight': cut.weight.copy(),
                     'used': cut.good.sum(axis=(1, 2))},)


def _others(ub, k, centring, propagation, hkls):
    """Every reflection that may lie near another (hkl, n x 3): the allowed ones of the lattice up to 2k, their satellites and
    `hkls`."""
    allowed = [hkl for hkl, _q in UB.allowedReflections(ub, 2.0 * k, centring, most=10 ** 6)]
    satellites = [tuple(np.asarray(g, dtype=float) + sign * vector) for vector in UB.propagationVectors(propagation)
                  for sign in (1.0, -1.0) for g in allowed]
    return np.array(allowed + satellites + [tuple(h) for h in hkls], dtype=float).reshape(-1, 3)


def _narrowed(geo, offsets, distance, halves, ends, own=None, least=None):
    """The window of the box drawn in at the neighbours within it (offsets and distance as for `_leaveOutOthers`), nearest
    first: along the axis it is furthest out on, to 0.45 of its offset, but not below `least` (A3, angle, height: the
    spot's own size); one along A3 blocks the background end on its side (and leaves the A3 width alone where it was given,
    `own`). Returns the halves, the blocked sides and whether any was drawn in."""
    halfA3, halfGamma, halfZ = halves
    least = np.zeros(3) if least is None else np.asarray(least, dtype=float)
    blocked, narrowed = set(), False
    whole = halfA3 + max(ends * halfA3, 2.0 * geo['step']) if ends else halfA3
    inside = (distance > SAME_Q) & (np.abs(offsets[0]) <= whole) \
        & (np.abs(offsets[1]) <= halfGamma) & (np.abs(offsets[2]) <= halfZ)
    pixel = float(np.mean(np.abs(np.diff(geo['angle'])))) if len(geo['angle']) > 1 else 0.0
    row = float(np.mean(np.abs(np.diff(geo['height'])))) if len(geo['height']) > 1 else 0.0
    for j in np.flatnonzero(inside)[np.argsort(distance[inside])]:
        d = np.abs(offsets[:, j])
        if d[1] > halfGamma or d[2] > halfZ:
            continue                   # an earlier neighbour already drew the window in
        best = int(np.argmax(d / np.array([halfA3, halfGamma, halfZ])))
        if best == 0:
            if own is None:
                halfA3 = min(halfA3, max(0.45 * d[0], 1.5 * geo['step'], least[0]))
            blocked.add(float(np.sign(offsets[0, j])))
        elif best == 1:
            halfGamma = min(halfGamma, max(0.45 * d[1], 2.0 * pixel, least[1]))
        else:
            halfZ = min(halfZ, max(0.45 * d[2], 2.0 * row, least[2]))
        narrowed = True
    return (halfA3, halfGamma, halfZ), blocked, narrowed


def _block(cut, centre, halfA3, blocked):
    """No background from the side a neighbour is on: the steps of `cut` beyond `halfA3` of `centre` on each blocked side
    are left out."""
    x = cut.a3 - centre
    for side in blocked:
        gone = side * x > halfA3
        cut.good[gone] = False
        cut.y[gone] = 0.0
        cut.variance[gone] = 0.0
        cut.fixed[gone] = 0.0


def _trimBox(cut, place, height, geo, offsets, distance, halves, peakSigmas):
    """(box) The pixel-steps of the peak window of `cut` that lie in another reflection's window, of the same `halves`
    (A3, angle, height), and nearer that one than this, in the metric of the halves, are given away: left out as
    `_leaveOutOthers` leaves out, and kept in `cut.taken`, the peak window in `cut.window`.
    Returns this one's share there of the Gaussian of the window, exp(-peakSigmas^2 u / 2) with u = 1 at the halves (what
    stays where the file has no spot covariance: `_trimShares`)."""
    halfA3, halfGamma, halfZ = halves
    x = (cut.a3 - place['a3'])[:, None, None]
    heights = (geo['height'][slice(*cut.rows)] - height)[None, :, None]
    angles = (geo['angle'][slice(*cut.columns)] - place['gamma'])[None, None, :]
    own = (x / halfA3) ** 2 + (heights / halfZ) ** 2 + (angles / halfGamma) ** 2
    cut.window = np.broadcast_to(np.abs(x) <= halfA3, cut.good.shape).copy()
    peak = cut.window & cut.good
    cut.taken = np.zeros(cut.good.shape, dtype=bool)
    for j in np.flatnonzero((distance > SAME_Q) & (np.abs(offsets[0]) <= 2.0 * halfA3) & (np.abs(offsets[1]) <= 2.0 * halfGamma)
                            & (np.abs(offsets[2]) <= 2.0 * halfZ)):
        theirs = ((x - offsets[0, j]) / halfA3) ** 2 + ((heights - offsets[2, j]) / halfZ) ** 2 \
            + ((angles - offsets[1, j]) / halfGamma) ** 2
        inside = (np.abs(x - offsets[0, j]) <= halfA3) & (np.abs(heights - offsets[2, j]) <= halfZ) \
            & (np.abs(angles - offsets[1, j]) <= halfGamma)
        cut.taken |= peak & inside & (theirs < own)
    if not cut.taken.any():
        return 0.0
    density = np.exp(-0.5 * peakSigmas ** 2 * np.broadcast_to(own, cut.good.shape))
    trimmed = float(density[cut.taken].sum() / density[peak].sum())
    cut.good[cut.taken] = False
    cut.y[cut.taken] = 0.0
    cut.variance[cut.taken] = 0.0
    cut.fixed[cut.taken] = 0.0
    return trimmed


def _leaveOutOthers(cut, geo, place, height, offsets, distance, windowOf, wholeA3):
    """The background ends of `cut` hold no pixel-step of another reflection's window, of the halves `windowOf` (A3,
    angle, height) as this one: that is its spot, not background. `offsets` are where the others
    are, seen from this one, and `distance` how far in Q."""
    halfA3, halfGamma, halfZ = windowOf
    x = cut.a3 - place['a3']
    angles = geo['angle'][slice(*cut.columns)] - place['gamma']
    heights = geo['height'][slice(*cut.rows)] - height
    for j in np.flatnonzero((distance > SAME_Q) & (np.abs(offsets[0]) <= wholeA3 + windowOf[0])
                            & (np.abs(offsets[1]) <= halfGamma + windowOf[1])
                            & (np.abs(offsets[2]) <= halfZ + windowOf[2])):
        gone = ((np.abs(x - offsets[0, j]) <= windowOf[0]) & (np.abs(x) > halfA3))[:, None, None] \
            & (np.abs(heights - offsets[2, j]) <= windowOf[2])[None, :, None] \
            & (np.abs(angles - offsets[1, j]) <= windowOf[1])[None, None, :]
        cut.good[gone] = False
        cut.y[gone] = 0.0
        cut.variance[gone] = 0.0
        cut.fixed[gone] = 0.0


def _edges(axis, low, high):
    """Outer edges of the entries low..high-1 of an evenly spaced axis."""
    step = float(np.median(np.diff(axis))) if len(axis) > 1 else 0.0
    return sorted([float(axis[low] - 0.5 * step), float(axis[high - 1] + 0.5 * step)])


def _rectangle(x, y):
    return (np.array([x[0], x[1], x[1], x[0], x[0]]), np.array([y[0], y[0], y[1], y[1], y[0]]))


def regionImages(df, result, margin=0.5, solidAngle=True):
    """The data round one integrated reflection, with the region it was integrated over.

    Three views of the scan round the reflection, each wider than the region
    by `margin` times its size on either side (3 to 25 steps, rows or
    columns; the time taken goes with the volume): the detector summed over
    the A3 steps of the peak, and the scan against A3 summed over the rows and
    over the columns of the region. With them the outline of the region in
    each view, and where the other reflections of the list are predicted.

    Args:

        - df (DataFile): the file the result is from (for a result over two joined scans, result['source'])
        - result (dict): one result of `integrate`

    Kwargs:

        - margin (float): how much wider than the region the views are, in units of its size (default 0.5)
        - solidAngle (bool): as it was for `integrate` (default True)

    Returns:

        - dict, or None for a result without a region:

          a3, twoTheta, height   axes of the views: degrees, degrees (absolute), mm on the detector (up positive)
          detector               (height, twoTheta) C / (eps m) summed over the A3 steps of the peak; NaN where masked
          a3TwoTheta             (a3, twoTheta) summed over the rows of the region
          a3Height               (a3, height) summed over the columns of the region
          outlines               {view: [(x, y, 'peak' or 'background'), ...]}, closed lines in the units of the axes
          nearby                 [{'hkl', 'a3', 'twoTheta', 'height', 'inside': {view: bool}}]: the other
                                 reflections; 'inside' says whether one is within the region along the direction
                                 a view is summed over
          window                 (centre, half width) of the peak in A3, degrees
          exact                  False for the ellipsoid, whose outline is its image to first order

    For the box methods the outline is that of the pixels and steps used;
    'profile' and 'intArea' fit every step of the window, which is then one
    outline of the kind 'peak'. The
    ellipsoid is decided pixel by pixel in Q; its outline here is the shadow
    of the ellipsoid (solid) and of the outside of its background shell.
    """
    region = result.get('region')
    if region is None:
        return None
    geo = _geometry(df)
    data = _scanData(df, solidAngle)
    box = region['shape'] == 'box'
    a0, g0, z0 = region['centre']
    halfA3, halfGamma, halfZ = region['halves']
    middle = result['centre'] if result.get('method') == 'adaptive' and result.get('centre') is not None else a0
    half = result.get('window') or result.get('a3HalfWidth') or halfA3

    def wider(span, size):
        pad = int(np.clip(np.ceil(margin * (span[1] - span[0])), 3, 25))
        return max(span[0] - pad, 0), min(span[1] + pad, size)

    shape = data['counts'].shape
    steps, rows, columns = [wider(region[name], size) for name, size in zip(('steps', 'rows', 'columns'), shape)]
    cut = _Cut(data, geo, steps, rows, columns)
    side = 1.0 if g0 >= 0 else -1.0
    scale = np.array([1.0, side * 180.0 / np.pi, 1000.0])       # to degrees, degrees of |2 theta|, mm
    angle, high = geo['angle'][slice(*columns)], geo['height'][slice(*rows)]
    inA3 = np.abs(cut.a3 - middle) <= half
    if not inA3.any():
        inA3[int(np.argmin(np.abs(cut.a3 - middle)))] = True
    if box:
        inRows = (np.arange(*rows) >= region['rows'][0]) & (np.arange(*rows) < region['rows'][1])
        inColumns = (np.arange(*columns) >= region['columns'][0]) & (np.arange(*columns) < region['columns'][1])
    else:
        inRows, inColumns = np.abs(high - z0) <= halfZ, np.abs(angle - g0) <= halfGamma
    detector = cut.y[inA3].sum(axis=0)
    detector[~cut.good[inA3].any(axis=0)] = np.nan
    views = {'a3': cut.a3.copy(), 'twoTheta': angle * scale[1], 'height': high * scale[2],
             'detector': detector, 'a3TwoTheta': cut.y[:, inRows, :].sum(axis=1),
             'a3Height': cut.y[:, :, inColumns].sum(axis=2), 'window': (float(middle), float(half)),
             'exact': bool(region.get('exact', box))}
    planes = {'detector': (1, 2), 'a3TwoTheta': (0, 1), 'a3Height': (0, 2)}
    outlines = dict((name, []) for name in planes)
    if box:
        whole = _edges(geo['a3'], *region['steps'])
        for blocked in region['blocked']:               # no background from the side a neighbour is on
            whole[1 if blocked > 0 else 0] = a0 + blocked * halfA3
        spans = {'peak': [(middle - half, middle + half), None, None], 'background': [tuple(whole), None, None]}
        if not flatPanel.CYLINDER:      # (ZEBRA) the window as far as the scan goes
            spans['peak'][0] = (max(middle - half, whole[0]), min(middle + half, whole[1]))
        if result.get('method') in ('profile', 'intArea'):
            # a fit to every step of the window: there is no part of it that
            # is peak and another that is background
            spans = {'peak': [tuple(whole), None, None]}
        for kind in spans:
            spans[kind][1] = tuple(sorted(v * scale[1] for v in _edges(geo['angle'], *region['columns'])))
            spans[kind][2] = tuple(v * scale[2] for v in _edges(geo['height'], *region['rows']))
        for name, (i, j) in planes.items():
            for kind in (('peak',) if name == 'detector' else [k for k in ('background', 'peak') if k in spans]):
                outlines[name].append(_rectangle(spans[kind][i], spans[kind][j]) + (kind,))
    else:
        turn = np.linspace(0.0, 2.0 * np.pi, 121)
        circle = np.array([np.cos(turn), np.sin(turn)])
        shadow = np.asarray(region['shadow']) * scale[:, None]
        centre = np.array([a0, g0, z0]) * scale
        for name, (i, j) in planes.items():
            part = shadow[[i, j]]
            lower = np.linalg.cholesky(part @ part.T + 1e-30 * np.eye(2))
            for kind, factor in (('background', region['shell']), ('peak', 1.0)):
                x, y = centre[[i, j]][:, None] + factor * (lower @ circle)
                outlines[name].append((x, y, kind))
    views['outlines'] = outlines
    limits = np.array(region['halves']) * (1.0 if box else region['shell'])
    limits[0] = max(limits[0], half) if box else limits[0]
    nearby = []
    for other in result.get('nearby') or []:
        offset = np.array([other['a3'] - (middle if box else a0), other['gamma'] - g0, other['height'] - z0])
        within = np.abs(offset) <= limits
        nearby.append({'hkl': other['hkl'], 'a3': other['a3'], 'twoTheta': other['gamma'] * scale[1],
                       'height': other['height'] * scale[2],
                       'inside': {'detector': bool(within[0]), 'a3TwoTheta': bool(within[2]),
                                  'a3Height': bool(within[1])}})
    views['nearby'] = nearby
    return views


# ---------------------------------------------------------------------------
# Writing results to a file
# ---------------------------------------------------------------------------

def flags(result):
    """Names of the flags that are set in a result of `integrate` or in a row of `merge`.

    Args:

        - result (dict): a result of `integrate` or a row of `merge`

    Returns:

        - list of the names (str)
    """
    # masked and trimmed (the share of the spot masked, or given away to a neighbour) are flags above MASKED_LIMIT;
    # trimmed only where the intensity is the sum over what is left (`_summedOver`)
    return [name for name in ('edgeA3', 'edgeBackground', 'edgeDetector', 'masked', 'trimmed', 'onRing', 'neighbour',
                              'neighbourInBackground',
                              'badFit', 'incomplete', 'split', 'noBackground', 'moved', 'twoPeaks', 'peakNotFound',
                              'coarseA3', 'sumUsed', 'shapeOtherFile', 'noOffset', 'secondMaximum', 'heldOffset',
                              'wideSpot')
            if (_trimmedOut(result) if name == 'trimmed' else
                (result.get(name) or 0.0) > MASKED_LIMIT if name == 'masked' else result.get(name))]


def methodGap(byMethod, strong=10.0, limit=BOX_SHAPE_GAP, least=3):
    """The box against shape on the reflections strong in shape (I/sigma above `strong`), from a run of every method:
    {'ratio': the median of box over shape, 'count', 'gaussian': the median of gaussian over shape or None, 'large':
    ratio below `limit`}; None without both methods or with fewer than `least` such reflections. A large gap is spots
    that reach well beyond the box (streaks, stacking faults, or predictions off the spots): the box counts the core of
    each, shape its whole region (most samples have no stacking faults; the method stays, and the report names the
    gap).

    Args:

        - byMethod (dict): {method: results of `integrate`}

    Returns:

        - dict, or None
    """
    if 'box' not in byMethod or 'shape' not in byMethod:
        return None

    def keyed(rows):
        return dict(((tuple(np.round(r['hkl'], 4)), r.get('fileIndex')), r) for r in rows)
    shape, box = keyed(byMethod['shape']), keyed(byMethod['box'])
    gaussian = keyed(byMethod['gaussian']) if 'gaussian' in byMethod else {}
    keys = [k for k, r in shape.items() if k in box and np.isfinite(r['intensity']) and r['sigma'] > 0
            and r['intensity'] > strong * r['sigma'] and np.isfinite(box[k]['intensity'])]
    if len(keys) < least:
        return None
    ratio = float(np.median([box[k]['intensity'] / shape[k]['intensity'] for k in keys]))
    inGaussian = [gaussian[k]['intensity'] / shape[k]['intensity'] for k in keys
                  if k in gaussian and np.isfinite(gaussian[k]['intensity'])]
    return {'ratio': ratio, 'count': len(keys), 'gaussian': float(np.median(inGaussian)) if inGaussian else None,
            'large': ratio < limit}


def _measured(rows, skipFlagged):
    """The rows that hold a measurement; with skipFlagged without those cut by
    the scan or by the detector, those with a neighbour in the region and
    those with more than MASKED_LIMIT of the peak masked or given away to a neighbour (trimmed), and those integrated
    at held positions that the file's common offset from the UB leaves unplaced (heldOffset). A background end cut
    by the scan (edgeBackground) or a spot wider than the region (wideSpot, a warning) does not disqualify."""
    rows = [row for row in rows if np.isfinite(row['F2']) and np.isfinite(row['sigmaF2'])]
    if skipFlagged:
        rows = [row for row in rows if not {'edgeA3', 'edgeDetector', 'neighbour', 'incomplete', 'heldOffset'}
                & set(flags(row))
                and not row.get('masked', 0.0) > MASKED_LIMIT and not _trimmedOut(row)]
    return rows


def _whole(hkl):
    return bool(np.abs(np.asarray(hkl, dtype=float) - np.round(hkl)).max() < 1e-4)


def _opened(path):
    """A file name opened for writing; an open file as it is."""
    return _Open(path) if hasattr(path, 'write') else open(path, 'w')


class _Open(object):
    """A file that is already open, for a `with`: left open at the end, it is
    the caller's. (contextlib.nullcontext, which is Python 3.7.)"""

    def __init__(self, handle):
        self.handle = handle

    def __enter__(self):
        return self.handle

    def __exit__(self, *_exc):
        return False


def writeTable(path, rows, skipFlagged=False, header=''):
    """Write results of `integrate`, or rows of `merge`, as a text table.

    A header line starting with '#', then h k l F2 sigma(F2) I sigma(I) A3
    gamma nu flags, one reflection per line; where the method of a row can
    trim (ellipsoid, box, shape, gaussian: `_canTrim`), a column trimmed
    before flags, the share of its spot given to an overlapping neighbour, 0
    where none was (the columns depend on the method, not on the run).
    What a row does not have (the angles of a
    merged one, trimmed for profile, intArea, adaptive) is written as nan, no
    flag as '-'.

    Args:

        - path (str): a file name or an open file
        - rows (list): results of `integrate`, or rows of `merge`

    Kwargs:

        - skipFlagged (bool): Rows without a measurement are left out, and
          with skipFlagged those cut by the scan or by the detector and those
          with a neighbour in the region. (default False)
        - header (str): (ZEBRA) lines put first, each after '# ' (default '')

    Returns:

        - the number of reflections written (int)
    """
    rows = _measured(rows, skipFlagged)
    with _opened(path) as handle:
        for line in header.splitlines():
            handle.write('# ' + line + '\n')
        trimmed = any(_canTrim(row) for row in rows)
        handle.write('# h k l F2 sigma(F2) I sigma(I) A3 gamma nu %sflags\n' % ('trimmed ' if trimmed else ''))
        for row in rows:
            hkl = ['%d' % round(v) if _whole(row['hkl']) else '%.4f' % v for v in row['hkl']]
            numbers = [row['F2'], row['sigmaF2'], row['intensity'], row['sigma']]
            numbers += [float('nan') if row.get(key) is None else row[key] for key in ('a3', 'gamma', 'nu')]
            if trimmed:
                numbers.append((row.get('trimmed') or 0.0) if _canTrim(row) else float('nan'))
            handle.write(' '.join(hkl + ['%.6g' % v for v in numbers] + [','.join(flags(row)) or '-']) + '\n')
    return len(rows)


def writeFullProf(path, rows, wavelength, title='', propagation=None, ub=None, scale=None, skipFlagged=False):
    """Write F2 and its error as a FullProf single-crystal .int file.

    In the layout of the files DataRed makes: a title, the format, the
    wavelength, and then h k l F2 sigma code 2theta and three angles that
    stay at zero.

    Args:

        - path (str): a file name, or an open file
        - rows (list): results of `integrate` or rows of `merge`
        - wavelength (float): AA

    Kwargs:

        - title (str): the title line of the file (default '')
        - propagation (array): None for the reflections with integer hkl,
          which is all this layout can hold. With a propagation vector k
          (r.l.u.) the file is the one for satellites instead: k is in the
          header as vector 1, and a reflection G + k is written as G with the
          number 1. A satellite G - k is written as G with the number 2, and
          -k is then listed as a second vector -- which is how FullProf places
          it (checked by running it: "h k l 2" lands at |G - k|). The PCR file
          must list the same two vectors. (default None)
        - ub (array): for 2theta of rows that carry neither q nor gamma and nu (default None)
        - scale (float): F2 and sigma are multiplied by this, since F14.4
          keeps four decimals; None takes the power of ten that puts the
          largest F2 between 1e4 and 1e5. It is noted in the title.
          (default None)
        - skipFlagged (bool): as for `writeTable` (default False)

    Returns:

        - dict: written, leftOut (measured rows this file cannot hold) and
          scale.
    """
    rows = _measured(rows, skipFlagged)
    # the vectors FullProf is given, in order: k1, -k1, k2, -k2, ... of which
    # only those that carry a reflection are written, numbered as they come
    arms = [sign * v for v in UB.propagationVectors(propagation) for sign in (1.0, -1.0)]
    if propagation is not None and not arms:
        arms = [np.zeros(3)]
    which = {}
    for index, row in enumerate(rows):
        hkl = np.asarray(row['hkl'], dtype=float)
        if propagation is None:
            if _whole(hkl):
                which[index] = None
            continue
        for arm, shift in enumerate(arms):
            if _whole(hkl - shift):
                which[index] = arm
                break
    used = sorted(set(arm for arm in which.values() if arm is not None))
    numberOf = dict((arm, number) for number, arm in enumerate(used, start=1))
    kept = [row for index, row in enumerate(rows) if index in which]
    armsOf = [which[index] for index in sorted(which)]
    numbersOf = [numberOf.get(arm, 1) for arm in armsOf]
    if scale is None:
        largest = max([abs(row['F2']) for row in kept] + [0.0])
        scale = 10.0 ** (4 - int(np.floor(np.log10(largest)))) if largest > 0 else 1.0
    lines = ['TITLE   %s (F2 and sigma multiplied by %g)' % (title, scale),
             '(3i4,2F14.4,i5,4f8.2)' if propagation is None else '(3i4,i5,2F14.4,i5,4f8.2)',
             '%9.5f%4d%4d' % (wavelength, 0, 0)]
    if propagation is not None:
        listed = used if used else [0]
        lines.append('%6d  ! Number of Propagation vectors' % len(listed))
        for number, arm in enumerate(listed, start=1):
            lines.append('%4d%10.4f%10.4f%10.4f' % ((number,) + tuple(arms[arm] + 0.0)))
    for row, number, arm in zip(kept, numbersOf, armsOf):
        if row.get('q') is not None or ub is not None:
            q = row['q'] if row.get('q') is not None else np.asarray(ub, dtype=float) @ np.asarray(row['hkl'], dtype=float)
            twoTheta = 2.0 * np.arcsin(np.linalg.norm(q) * wavelength / (4.0 * np.pi))
        elif row.get('gamma') is not None and row.get('nu') is not None:
            twoTheta = np.arccos(np.cos(np.deg2rad(row['gamma'])) * np.cos(np.deg2rad(row['nu'])))
        else:
            raise ValueError('2theta of %s needs q, gamma and nu, or the ub' % (row['hkl'],))
        hkl = tuple(int(v) for v in np.round(np.asarray(row['hkl'], dtype=float)
                                              - (arms[arm] if arm is not None else 0.0)))
        numbers = (scale * row['F2'], scale * row['sigmaF2'], 1, np.rad2deg(twoTheta), 0.0, 0.0, 0.0)
        if propagation is None:
            lines.append('%4d%4d%4d%14.4f%14.4f%5d%8.2f%8.2f%8.2f%8.2f' % (hkl + numbers))
        else:
            # the two columns after the format are copied from a file
            # FullProf has read; what they hold is not known here
            lines.append('%4d%4d%4d%5d%14.4f%14.4f%5d%8.2f%8.2f%8.2f%8.2f%13.2f%5d'
                         % (hkl + (number,) + numbers + (0.0, 1)))
    with _opened(path) as handle:
        handle.write('\n'.join(lines) + '\n')
    return {'written': len(kept), 'leftOut': len(rows) - len(kept), 'scale': scale,
            'vectors': len(used) if propagation is not None else 0,
            'listed': [[float(x) + 0.0 for x in arms[arm]] for arm in used] if propagation is not None else []}
