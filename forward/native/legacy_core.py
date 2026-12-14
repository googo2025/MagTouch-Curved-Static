"""Exterior field of finite cylinders in mm and microtesla per tesla."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.special import ellipk, ellipe


CROSS_ATOL_UT_PER_T = 1e-3
CROSS_RTOL = 1e-6
INTERNAL_ATOL_UT_PER_T = 1e-4
INTERNAL_RTOL = 1e-8


def _fp64(value: Any, name: str) -> np.ndarray:
    """Convert finite real coordinates/rotations to FP64; reject complex data."""
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


@lru_cache(maxsize=16)
def _gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached FP64 Gauss--Legendre nodes and weights; no physical units."""
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError("Axial quadrature order must be an integer >= 2")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _dimensions(radius_mm: float, height_mm: float) -> tuple[float, float]:
    radius, height = float(radius_mm), float(height_mm)
    if not math.isfinite(radius) or not math.isfinite(height) or radius <= 0 or height <= 0:
        raise ValueError("Finite positive cylinder radius and height in mm required")
    return radius, height


def _exterior(points_mm: np.ndarray, radius_mm: float, height_mm: float) -> None:
    """Reject locations inside or on the finite magnetic source, in local mm."""
    radial = np.linalg.norm(points_mm[..., :2], axis=-1)
    if np.any((radial <= radius_mm) & (np.abs(points_mm[..., 2]) <= height_mm / 2)):
        raise ValueError("Exterior magnetic field only: sensor inside/on source")


def cylinder_local_uT_np(
    local_mm: Any,
    radius_mm: float = 2.5,
    height_mm: float = 1.0,
    order: int = 24,
) -> np.ndarray:
    """Return exterior local B (...,3), in microtesla per J=1 tesla.

    Input (...,3) is relative to the cylinder center, in millimetres.  The
    source has uniform axial polarization along local +Z.  The formula uses
    analytic complete elliptic loop integrals and axial Gauss--Legendre
    quadrature, matching ``finite_cylinder_field_r393.cylinder_local_uT``.
    It is not a point dipole.  FP64 is mandatory internally.  Inside/on-source
    coordinates are rejected; the near-axis limit matches the original code.
    """
    points = _fp64(local_mm, "local_mm")
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("Expected coordinates (...,3), millimetres")
    radius, height = _dimensions(radius_mm, height_mm)
    _exterior(points, radius, height)
    original_shape = points.shape
    p = points.reshape(-1, 3)
    rho = np.linalg.norm(p[:, :2], axis=-1)
    half_height = height / 2
    nodes, weights = _gauss(order)
    weights_mm = weights * half_height
    axial = p[:, 2, None] - half_height * nodes[None, :]
    radial = rho[:, None]
    denominator = np.sqrt((radius + radial) ** 2 + axial**2)
    distance_squared = (radius - radial) ** 2 + axial**2
    parameter = np.clip(4 * radius * radial / denominator**2, 0.0, 1.0 - 1e-16)
    k, e = ellipk(parameter), ellipe(parameter)
    bz = (
        (k + (radius**2 - radial**2 - axial**2) / distance_squared * e)
        / denominator
    ) @ weights_mm / (2 * math.pi)
    br = (
        axial / np.maximum(radial, 1e-30)
        * (-k + (radius**2 + radial**2 + axial**2) / distance_squared * e)
        / denominator
    ) @ weights_mm / (2 * math.pi)
    bx_by = br[:, None] * p[:, :2] / np.maximum(rho[:, None], 1e-30)
    zp, zm = p[:, 2] + half_height, p[:, 2] - half_height
    axial_bz = 0.5 * (
        zp / np.sqrt(zp**2 + radius**2) - zm / np.sqrt(zm**2 + radius**2)
    )
    axial_derivative = 0.5 * radius**2 * (
        (zp**2 + radius**2) ** -1.5 - (zm**2 + radius**2) ** -1.5
    )
    axial_bx_by = -0.5 * p[:, :2] * axial_derivative[:, None]
    on_axis = rho < radius * 1e-5
    bx_by = np.where(on_axis[:, None], axial_bx_by, bx_by)
    bz = np.where(on_axis, axial_bz, bz)
    result = np.concatenate((bx_by, bz[:, None]), axis=-1).reshape(original_shape) * 1e6
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite finite-cylinder output; no clipping/substitution")
    return result


def contributions(
    centers: Any,
    rotations: Any,
    sensors: Any,
    order: int = 24,
    *,
    radius_mm: float = 2.5,
    height_mm: float = 1.0,
) -> np.ndarray:
    """Return individual world-axis fields (M,S,3), microtesla per J=1 tesla.

    ``centers`` (M,3) and ``sensors`` (S,3) share one world frame, in mm.
    ``rotations`` (M,3,3) map magnet-local column vectors into world axes.
    Sources share the explicitly supplied radius/height.  Fields are neither
    summed nor projected into Hall-chip axes here.  For a Hall local-to-world
    matrix Q_s, its chip-axis vector is Q_s.T @ B_world.  Signed J values,
    baseline subtraction, saturation and sensor noise belong to the caller.
    """
    centers_np = _fp64(centers, "centers")
    rotations_np = _fp64(rotations, "rotations")
    sensors_np = _fp64(sensors, "sensors")
    if centers_np.ndim != 2 or centers_np.shape[-1] != 3 or len(centers_np) == 0:
        raise ValueError("centers must have shape (M,3), M >= 1")
    if rotations_np.shape != (len(centers_np), 3, 3):
        raise ValueError("rotations must have shape (M,3,3)")
    if sensors_np.ndim != 2 or sensors_np.shape[-1] != 3 or len(sensors_np) == 0:
        raise ValueError("sensors must have shape (S,3), S >= 1")
    gram = np.swapaxes(rotations_np, -1, -2) @ rotations_np
    if (
        np.max(np.abs(gram - np.eye(3, dtype=np.float64))) > 2e-5
        or np.max(np.abs(np.linalg.det(rotations_np) - 1.0)) > 2e-5
    ):
        raise ValueError("Each source rotation must be proper rigid: R.T R=I, det R=+1")
    offsets = sensors_np[None, :, :] - centers_np[:, None, :]
    local = np.einsum("msi,mij->msj", offsets, rotations_np)
    local_field = cylinder_local_uT_np(local, radius_mm, height_mm, order)
    return np.einsum("msj,mij->msi", local_field, rotations_np)


def _disk_charge_uT_per_T(
    local_mm: Any,
    radius_mm: float,
    height_mm: float,
    radial_order: int,
    angular_order: int,
) -> np.ndarray:
    """Independent top/bottom magnetic-charge surface integral, µT per J=1 T.

    Uniform axial polarization is represented by opposite surface charges on
    the two circular faces.  Direct Coulomb-vector integration uses radial
    Gauss--Legendre and periodic midpoint azimuth quadrature.  It uses neither
    elliptic integrals nor the axial-loop expression.  Exterior points only;
    validate() deliberately chooses moderate separation from source surfaces.
    """
    points = _fp64(local_mm, "charge-kernel points")
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("Charge-kernel coordinates must have shape (N,3), mm")
    radius, height = _dimensions(radius_mm, height_mm)
    _exterior(points, radius, height)
    if isinstance(angular_order, bool) or not isinstance(angular_order, int) or angular_order < 8:
        raise ValueError("Angular quadrature order must be integer >= 8")
    gn, gw = _gauss(radial_order)
    rr = (gn + 1) * radius / 2
    radial_weights = gw * radius / 2 * rr
    theta = (np.arange(angular_order, dtype=np.float64) + 0.5) * (2 * math.pi / angular_order)
    xx = (rr[:, None] * np.cos(theta)[None, :]).ravel()
    yy = (rr[:, None] * np.sin(theta)[None, :]).ravel()
    area_weights = np.repeat(radial_weights, angular_order) * (2 * math.pi / angular_order)
    total = np.zeros((len(points), 3), dtype=np.float64)
    for sign in (1.0, -1.0):
        source = np.column_stack((xx, yy, np.full_like(xx, sign * height / 2)))
        delta = points[:, None, :] - source[None, :, :]
        norm_squared = np.sum(delta**2, axis=-1)
        if np.any(norm_squared == 0):
            raise ValueError("Singular magnetic-charge integration coordinate")
        total += sign * np.sum(
            delta * (area_weights[None, :] / norm_squared**1.5)[..., None], axis=1
        )
    return total * (1e6 / (4 * math.pi))


def _comparison(name: str, actual: Any, reference: Any, atol: float, rtol: float) -> dict:
    """Return a JSON-safe fixed-tolerance comparison; never relax tolerances."""
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    result = {"name": name, "atol_uT_per_T": atol, "rtol": rtol, "passed": False}
    if a.shape != b.shape:
        return {**result, "shape_actual": list(a.shape), "shape_reference": list(b.shape)}
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    result.update(shape=list(a.shape), finite=finite)
    if not finite:
        return result
    error = np.abs(a - b)
    allowed = atol + rtol * np.abs(b)
    result.update(
        passed=bool(np.all(error <= allowed)),
        max_absolute_error_uT_per_T=float(np.max(error)),
        max_allowed_ratio=float(np.max(error / allowed)),
        failing_components=int(np.count_nonzero(error > allowed)),
    )
    return result


def _rotation_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    """Create a proper local-to-world Rz@Ry@Rx rotation from radians (fixtures)."""
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx
