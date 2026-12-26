# SPDX-License-Identifier: MPL-2.0
"""Orientation of a crystal from one reflection, and the angles of a reflection out of the plane."""
import types
import numpy as np
import pytest
from DMCpyZEBRA import DataSet, Sample, TasUBlibDEG, UB


def align(cell, p1, p2, tilt, turn=30.0):
    """alignToRef with the reflection p1 at a tilt out of the plane (degrees): (UB, position of the reflection)."""
    B = UB.bMatrix(list(cell))
    p1, p2 = np.array(p1, float), np.array(p2, float)
    t, a = np.radians([tilt, turn])
    q = np.linalg.norm(B @ p1) * np.array([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t)])
    df = types.SimpleNamespace(sample=types.SimpleNamespace(B=B))
    DataSet.DataSet.alignToRef([df], q, p1, p2)
    return df.sample.UB, B, q


@pytest.mark.parametrize('tilt', [5.0, -5.0, 0.0])
@pytest.mark.parametrize('p1,p2', [([1, 0, 0], [0, 1, 0]), ([1, 1, 0], [0, 0, 1]), ([1, -1, 0], [1, 1, -2])])
def test_alignToRef_takes_out_the_whole_tilt(p1, p2, tilt):
    ub, B, q = align([6.0, 6.0, 6.0, 90.0, 90.0, 90.0], p1, p2, tilt)
    assert np.allclose(ub @ np.array(p1, float), q, atol=1e-9)
    assert np.allclose(np.linalg.norm(ub @ np.array(p2, float)), np.linalg.norm(B @ np.array(p2, float)), rtol=1e-9)


@pytest.mark.parametrize('cell,p1,p2', [([7.218, 7.218, 18.183, 90.0, 90.0, 120.0], [1, 0, 0], [-1, 2, 0]),
                                        ([5.0, 6.0, 7.0, 90.0, 90.0, 90.0], [1, 1, 0], [0, 0, 1])])
def test_alignToRef_gives_the_plane_vectors_their_lengths(cell, p1, p2):
    ub, B, _q = align(cell, p1, p2, 0.0)
    for v in (np.array(p1, float), np.array(p2, float)):
        assert np.isclose(np.linalg.norm(ub @ v), np.linalg.norm(B @ v), rtol=1e-9)


def test_defineUB_gives_the_plane_vectors_their_lengths():
    s = Sample.Sample(7.218, 7.218, 18.183, 90.0, 90.0, 120.0, projectionVector1=[1, 0, 0], projectionVector2=[0, 1, 0])
    s.defineUB([1, 0, 0], [0, 1, 0], np.array([1.0, 0.2, 0.0]), np.array([-0.3, 1.0, 0.1]))
    for v in (s.P1, s.P2, s.P3):
        assert np.isclose(np.linalg.norm(s.UB @ v), np.linalg.norm(s.B @ v), rtol=1e-9)


@pytest.mark.parametrize('qz', [0.0, 0.177, -0.35])
@pytest.mark.parametrize('rho', [0.3, 1.2, 3.0])
def test_the_angles_of_a_reflection_bring_it_to_the_Ewald_sphere(rho, qz):
    k, radius = 2 * np.pi / 2.45, 0.8
    q = np.array([rho * np.cos(0.4), rho * np.sin(0.4), qz])
    a3, a4, z = [float(np.squeeze(x)) for x in TasUBlibDEG.converterToA3A4Z(*q, Ki=k, Kf=k, A4Sign=-1, radius=radius)]
    a = np.radians(a3)
    ki, turned = np.array([0.0, k, 0.0]), np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ q
    kf = ki + turned
    assert np.isclose(np.linalg.norm(kf), k, rtol=1e-9)
    assert np.isclose(np.degrees(np.arccos(kf[1] / np.hypot(kf[0], kf[1]))), abs(a4), atol=1e-6)
    assert np.isclose(z, radius * kf[2] / np.hypot(kf[0], kf[1]), atol=1e-9)
