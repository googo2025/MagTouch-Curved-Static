"""Locate the discrete outer boundary along a registered nominal normal ray.

The nominal CAD contact and traction are unchanged. This utility only defines
where the displacement of the actual curved finite-element boundary is read.
"""

import numpy as np
import ngsolve as ng


def outer_surface_probe(mesh, center, normal, outside_mm=-.2, inside_mm=2.,
                        bracket_tolerance_mm=1e-9, inward_epsilon_mm=1e-6):
    center = np.asarray(center, dtype=float)
    normal = np.asarray(normal, dtype=float)
    if (center.shape != (3,) or normal.shape != (3,)
            or not np.isfinite(center).all() or not np.isfinite(normal).all()
            or abs(np.linalg.norm(normal)-1.) > 1e-10
            or not (outside_mm < inside_mm and bracket_tolerance_mm > 0
                    and inward_epsilon_mm > bracket_tolerance_mm)):
        raise ValueError("Invalid frozen surface-ray specification")
    coordinates = ng.CoefficientFunction((ng.x, ng.y, ng.z))

    def query(offset):
        xyz = center-offset*normal
        try:
            point = mesh(*xyz)
            actual = np.asarray(coordinates(point), dtype=float)
        except Exception as error:
            if "meshpoint not in mesh" in str(error).lower():
                return None
            raise
        if not np.isfinite(actual).all() or np.max(abs(actual-xyz)) > 1e-7:
            raise RuntimeError("Surface-ray coordinate evaluation differs")
        return point, actual

    if query(outside_mm) is not None or query(inside_mm) is None:
        raise RuntimeError("Frozen outer-surface bracket is not outside/inside")
    low, high = outside_mm, inside_mm
    for _ in range(64):
        if high-low <= bracket_tolerance_mm:
            break
        middle = .5*(low+high)
        if query(middle) is None:
            low = middle
        else:
            high = middle
    if high-low > bracket_tolerance_mm:
        raise RuntimeError("Outer-surface ray bisection did not converge")
    evaluated = query(high+inward_epsilon_mm)
    if evaluated is None:
        raise RuntimeError("Surface trace inward query is not in the mesh")
    point, actual = evaluated
    record = {"rule": "nominal_normal_ray_discrete_outer_surface_trace",
              "nominal_CAD_contact_mm": center.tolist(),
              "nominal_outward_normal": normal.tolist(),
              "frozen_bracket_mm": [outside_mm, inside_mm],
              "boundary_offset_bracket_mm": [low, high],
              "bracket_tolerance_mm": bracket_tolerance_mm,
              "inward_epsilon_mm": inward_epsilon_mm,
              "query_offset_mm": high+inward_epsilon_mm,
              "query_coordinates_mm": actual.tolist(),
              "scope": "Displacement readout only; no mesh, contact or load modification."}
    return point, record
