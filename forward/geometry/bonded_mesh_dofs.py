"""Qualify inner-wall and basal displacement constraints on a corrected quadratic mesh."""

import numpy as np


def bonded_nodes(formulation, data, origin):
    faces, labels = formulation["boundary_faces"](data, origin, 4.)
    vertex_count = int(data["tetrahedra"].max()) + 1
    inner_faces = faces[labels == 2]
    base_faces = faces[labels == 3]
    if not len(inner_faces) or not len(base_faces):
        raise ValueError("Both the inner wall and basal surface must be present")

    def face_nodes(corners):
        high_order = formulation["midpoints"](corners, data, vertex_count)
        return np.unique(np.concatenate((corners.ravel(), high_order.ravel())))

    inner = face_nodes(inner_faces)
    basal = face_nodes(base_faces)
    fixed = np.union1d(inner, basal)
    if not np.all(data["body_owner"][fixed] == -1):
        raise ValueError("Wall fixation cannot prescribe an embedded magnet degree of freedom")
    if len(np.setdiff1d(fixed, data["free_scalar"])) != 0:
        raise ValueError("A prescribed wall node does not occur in the archived elastic degrees of freedom")
    outside = face_nodes(faces[np.isin(labels, (1, 4))])
    if np.intersect1d(inner, outside).size:
        raise ValueError("An outer pressure-surface node was incorrectly fixed")
    wall = data["nodes_mm"][inner].copy()
    wall[:, 2] = np.maximum(wall[:, 2] - 100., 0.)
    radii = np.linalg.norm(wall, axis=1)
    if radii.min() < 13 or radii.max() > 15:
        raise ValueError("Inner-wall fixation diverges from the nominal 14 mm boundary")
    metadata = {
        "fixed_scalar_nodes": len(fixed), "inner_scalar_nodes": len(inner), "basal_scalar_nodes": len(basal),
        "inner_surface_faces": len(inner_faces), "basal_surface_faces": len(base_faces),
        "shared_inner_basal_nodes": len(np.intersect1d(inner, basal)),
        "fixed_outer_non_base_nodes": len(np.setdiff1d(np.intersect1d(fixed, outside), basal)),
        "inner_radius_min_max_mm": [float(radii.min()), float(radii.max())],
        "mesh_cells": len(data["tetrahedra"]),
    }
    return fixed, metadata
