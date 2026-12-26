# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether the UB that a ZEBRA file carries can be used for hkl."""
import numpy as np

#: how far a UB may be from the cell: lengths (relative) and angles (degrees)
LENGTH, ANGLE = 0.05, 3.0
#: UB of different files are the same to this part
SAME = 1e-4


def _lengthsAndAngles(metric):
    l = np.sqrt(np.diag(metric))
    cosines = [metric[1, 2] / l[1] / l[2], metric[0, 2] / l[0] / l[2], metric[0, 1] / l[0] / l[1]]
    return l, np.degrees(np.arccos(np.clip(cosines, -1, 1)))


def problem(UB, cell, placeholder=True):
    """Why a UB (without 2 pi) cannot be used for hkl, or ''. placeholder: a multiple of the identity is none, as files have
    it that know no UB (a cubic crystal that is mounted straight has such a UB too)."""
    UB = np.asarray(UB, dtype=float)
    size = np.abs(UB).max()
    if not np.isfinite(UB).all() or size == 0 or abs(np.linalg.det(UB / size)) < 1e-6:
        return 'the UB is zero or singular'
    if placeholder and np.allclose(UB, UB[0, 0] * np.eye(3), atol=1e-4 * size):
        return 'the UB is a multiple of the identity, a placeholder'
    a, b, c, alpha, beta, gamma = [float(v) for v in cell]
    ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
    G = np.array([[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca], [a * c * cb, b * c * ca, c * c]])
    if not np.isfinite(G).all() or min(a, b, c) <= 0 or np.linalg.det(G) < 1e-9:
        return 'the UB cannot be compared with the cell, which is impossible'
    (l1, w1), (l2, w2) = _lengthsAndAngles(UB.T @ UB), _lengthsAndAngles(np.linalg.inv(G))
    if np.abs(l1 / l2 - 1).max() > LENGTH or np.abs(w1 - w2).max() > ANGLE:
        return 'the UB does not belong to the cell (reciprocal lengths {} against {}, angles {} against {})'.format(
            np.round(l1, 4), np.round(l2, 4), np.round(w1, 1), np.round(w2, 1))
    if np.linalg.det(UB / size) < 0:        # UB^T UB, compared above, is the same for the mirror image
        return 'the UB is left-handed (det < 0)'
    return ''


def same(first, second):
    """Whether two UB are the same."""
    return np.abs(np.asarray(first) - second).max() <= SAME * np.abs(first).max()
