# SPDX-License-Identifier: MPL-2.0
"""Calibration of the detector geometry from a powder measurement.

A powder line is a cone of constant 2theta. On the cylindrical detector of DMC
it is seen at the in-plane angle gamma with

    cos(gamma) = cos(2theta) / cos(nu),      nu = atan((z - z0) / R)

so away from the scattering plane it bends towards smaller gamma (for
2theta < 90 degrees). How much it bends depends only on where the rows of the
detector are, seen from where the neutrons were scattered. Fitting the bend of
the lines of any powder (the calibrant measured for the wavelength will do)
therefore gives

  z0     the height of the scattering centre above the middle of the detector:
         what a single-crystal experiment needs as its sample height, with no
         crystal and no UB;
  scale  the factor between the true row heights and those the data file was
         loaded with: 1 if the rows are where DMCpy has them.

Measured on the tutorial powder files (DMC, July 2022, six files, six lines each): z0 = +4.6(1) mm,
scale 1.004(2) with the rows 1.6 mm apart.

A height of a few millimetres does not change a powder pattern visibly (the
top row is off by cot(2theta) tan(nu) z0 / R, 0.09 degrees at 2theta = 24
degrees); it shifts every vertical Q of a single crystal by k z0 / R.
"""
import numpy as np

from DMCpyZEBRA import flatPanel


def _gaussian(x, a, c, w, b, m):
    return a * np.exp(-0.5 * ((x - c) / w) ** 2) + b + m * (x - c)


def detectorImage(df):
    """The detector of a file as one image, the counts summed over its steps.

    Args:

        - df (DataFile): the file

    Returns:

        - (counts, normalization, good, gamma of every column in degrees,
          height of every row in metres, radius). gamma is the unsigned
          in-plane angle from the direct beam.
    """
    flatPanel.onlyForCylinder('the calibration of the detector')
    shape = tuple(df.countShape[1:])
    counts = np.asarray(df.counts, dtype=float).reshape((-1,) + shape).sum(axis=0)
    normalization = np.asarray(df.normalization, dtype=float).reshape(shape)
    good = (normalization > 0) & ~np.asarray(df.mask, dtype=bool).reshape((-1,) + shape).any(axis=0)
    position = np.asarray(df.pixelPosition, dtype=float).reshape((3,) + shape)
    gamma = np.abs(np.degrees(np.arctan2(position[0], position[1])))[shape[0] // 2]
    # The heights the reduction uses for Q: pixelPosition, in which z is up
    # (it is minus `verticalPosition`: row 0 of a file is the top row) and
    # which a sample height set on the file does not move.
    z = position[2][:, 0]
    radius = float(np.hypot(position[0], position[1]).mean())
    return counts, normalization, good, gamma, z, radius


def findLines(df, most=12, above=3.0, low=12.0, high=125.0):
    """In-plane angles (degrees) of the powder lines of a file.

    The maxima of the pattern of the whole detector that stand `above` times
    over its median, strongest first, at most `most`.

    Args:

        - df (DataFile): a powder measurement

    Kwargs:

        - most (int): at most this many lines (default 12)
        - above (float): how many times over the median a maximum has to stand (default 3.0)
        - low (float): lines below this in-plane angle (degrees) are not taken (default 12.0)
        - high (float): lines above this in-plane angle (degrees) are not taken (default 125.0)

    Returns:

        - lines (list): the in-plane angles, degrees
        - pattern (tuple): (in-plane angle in degrees, pattern of the whole detector)
    """
    counts, normalization, good, gamma, _z, _radius = detectorImage(df)
    order = np.argsort(gamma)
    x = gamma[order]
    pattern = np.where(good, counts / np.where(normalization > 0, normalization, 1.0), 0.0).sum(axis=0)[order]
    smooth = np.convolve(pattern, np.ones(5) / 5.0, mode='same')
    level = float(np.median(smooth))
    tops = [i for i in range(20, len(x) - 20)
            if smooth[i] == smooth[i - 12:i + 13].max() and smooth[i] > above * level and low < x[i] < high]
    tops.sort(key=lambda i: -smooth[i])
    return sorted(float(x[i]) for i in tops[:most]), (x, pattern)


def _linePositions(df, lines, band=8, window=22):
    """Where every line is in every band of `band` rows: a list of
    (line number, height of the band in m, gamma in degrees, its error).
    A band in which a line cannot be fitted is left out."""
    from scipy.optimize import curve_fit
    counts, normalization, good, gamma, z, _radius = detectorImage(df)
    order = np.argsort(gamma)
    x = gamma[order]
    found = []
    for number, line in enumerate(lines):
        top = int(np.argmin(np.abs(x - line)))
        if top < window or top > len(x) - window - 1:
            continue
        for start in range(0, counts.shape[0] - band + 1, band):
            rows = slice(start, start + band)
            summed = np.where(good[rows], counts[rows], 0.0).sum(axis=0)[order][top - window:top + window + 1]
            weight = np.where(good[rows], normalization[rows], 0.0).sum(axis=0)[order][top - window:top + window + 1]
            xs = x[top - window:top + window + 1]
            keep = weight > 0
            if keep.sum() < 1.3 * window:
                continue
            y = summed[keep] / weight[keep]
            error = np.sqrt(np.maximum(summed[keep], 1.0)) / weight[keep]
            try:
                p, covariance = curve_fit(_gaussian, xs[keep], y, sigma=error, absolute_sigma=True,
                                          p0=[y.max() - np.median(y), line, 0.3, np.median(y), 0.0])
            except (RuntimeError, ValueError):
                continue
            if abs(p[1] - line) < 1.0 and 0.05 < abs(p[2]) < 1.0 and np.isfinite(covariance[1, 1]) \
                    and p[0] > 5.0 * error.mean():
                found.append((number, float(z[rows].mean()), float(p[1]), float(np.sqrt(covariance[1, 1]))))
    return found


def coneAngle(twoTheta, z, height=0.0, scale=1.0, radius=0.8):
    """gamma (degrees) at which a line of the given 2theta (degrees) crosses the rows at z (m).

    Args:

        - twoTheta (float): 2theta of the line, degrees
        - z (array): heights of the rows, m

    Kwargs:

        - height (float): the scattering centre is `height` above the middle of the detector, m (default 0.0)
        - scale (float): the rows are `scale` times further out than z says (default 1.0)
        - radius (float): radius of the detector, m (default 0.8)

    Returns:

        - gamma (array): degrees
    """
    flatPanel.onlyForCylinder('coneAngle')
    nu = np.arctan(scale * (np.asarray(z, dtype=float) - height) / radius)
    return np.degrees(np.arccos(np.clip(np.cos(np.radians(twoTheta)) / np.cos(nu), -1.0, 1.0)))


def verticalCentre(df, band=8, fitScale=True, most=12, lines=None):
    """Height of the scattering centre above the middle of the detector, from the bend of the powder lines of one file.

    Args:

        - df (DataFile): a powder measurement

    Kwargs:

        - band (int): rows of the detector summed into one profile (default 8)
        - fitScale (bool): fit also the factor between the true row heights
          and those of the file (a check of the detector geometry). False
          holds it at 1, which gives the height a smaller error. (default True)
        - most (int): at most this many lines are looked for (default 12)
        - lines (list): in-plane angles of the lines to use; found if None (default None)

    Returns:

        - dict: 'height' and 'heightSigma' (m), 'scale' and 'scaleSigma',
          'twoTheta' (degrees, one per line), 'points' (line number, z, gamma,
          sigma, model), 'lines', 'chi2', 'count', 'ok' and 'message'. The
          errors are scaled by sqrt(chi2) when chi2 > 1. Not ok when there are
          fewer than two lines or twelve positions, or when no line is below
          70 degrees (a line near 90 degrees does not bend).
    """
    from scipy.optimize import least_squares
    answer = {'height': None, 'heightSigma': None, 'scale': 1.0, 'scaleSigma': None, 'twoTheta': [],
              'points': [], 'lines': [], 'chi2': None, 'count': 0, 'ok': False, 'message': ''}
    if lines is None:
        lines, _pattern = findLines(df, most=most)
    answer['lines'] = list(lines)
    if len(lines) < 2:
        answer['message'] = ('%d powder line(s) found; the fit needs at least two. Is this a powder measurement?'
                             % len(lines))
        return answer
    radius = detectorImage(df)[5]
    found = _linePositions(df, lines, band=band)
    used = sorted(set(f[0] for f in found))
    if len(found) < 12 or len(used) < 2:
        answer['message'] = ('the lines could be located in %d bands only; too few to fit their bend' % len(found))
        return answer
    if min(lines[i] for i in used) > 70.0:
        answer['message'] = 'no line below 70 degrees: lines near 90 degrees do not bend, and say nothing'
        return answer
    number = np.array([f[0] for f in found])
    z = np.array([f[1] for f in found])
    gamma = np.array([f[2] for f in found])
    sigma = np.array([f[3] for f in found])
    index = dict((line, i) for i, line in enumerate(used))
    which = np.array([index[n] for n in number])
    start = [0.0] + [float(np.max(gamma[which == i])) for i in range(len(used))] + ([1.0] if fitScale else [])

    def model(p):
        scale = p[-1] if fitScale else 1.0
        return coneAngle(np.asarray(p[1:1 + len(used)])[which], z, p[0], scale, radius)

    result = least_squares(lambda p: (model(p) - gamma) / sigma, start, x_scale=[0.001] + [1.0] * (len(start) - 1))
    dof = max(len(gamma) - len(start), 1)
    chi2 = float(np.sum(result.fun ** 2) / dof)
    covariance = np.linalg.pinv(result.jac.T @ result.jac) * max(chi2, 1.0)
    errors = np.sqrt(np.diag(covariance))
    fitted = model(result.x)
    answer.update({
        'height': float(result.x[0]), 'heightSigma': float(errors[0]),
        'scale': float(result.x[-1]) if fitScale else 1.0, 'scaleSigma': float(errors[-1]) if fitScale else None,
        'twoTheta': [float(v) for v in result.x[1:1 + len(used)]],
        'usedLines': [float(lines[i]) for i in used],
        'points': [(int(index[n]), float(a), float(b), float(c), float(d))
                   for n, a, b, c, d in zip(number, z, gamma, sigma, fitted)],
        'chi2': chi2, 'count': int(len(gamma)), 'radius': radius, 'ok': True})
    answer['message'] = ('scattering centre %+.2f +- %.2f mm from the middle of the detector, from %d lines in %d bands'
                         % (1e3 * answer['height'], 1e3 * answer['heightSigma'], len(used), len(gamma)))
    if fitScale:
        answer['message'] += '; rows at %.4f +- %.4f of their nominal heights' % (answer['scale'], answer['scaleSigma'])
        if abs(answer['scale'] - 1.0) > max(3.0 * answer['scaleSigma'], 0.01):
            answer['message'] += ' (NOT 1: the row spacing of the file is not that of the detector)'
    return answer


def verticalCentres(ds, **settings):
    """`verticalCentre` for every file of a DataSet, and their weighted mean.

    Args:

        - ds (DataSet): powder measurements

    Kwargs:

        - settings: passed on to `verticalCentre`

    Returns:

        - (list of results, {'height', 'heightSigma', 'scale', 'scaleSigma',
          'scatter', 'count'}). The error of the mean is the larger of the
          propagated one and the scatter of the files over sqrt(n).
    """
    results = [verticalCentre(df, **settings) for df in ds]
    good = [r for r in results if r['ok']]
    mean = {'height': None, 'heightSigma': None, 'scale': None, 'scaleSigma': None, 'scatter': None, 'count': len(good)}
    if good:
        for name in ('height', 'scale'):
            values = np.array([r[name] for r in good])
            sigmas = np.array([r[name + 'Sigma'] if r[name + 'Sigma'] else np.nan for r in good])
            if not np.isfinite(sigmas).all():
                mean[name], mean[name + 'Sigma'] = float(values.mean()), None
                continue
            weight = 1.0 / sigmas ** 2
            scatter = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            mean[name] = float((values * weight).sum() / weight.sum())
            mean[name + 'Sigma'] = float(max(1.0 / np.sqrt(weight.sum()), scatter / np.sqrt(len(values))))
            if name == 'height':
                mean['scatter'] = scatter
    return results, mean
