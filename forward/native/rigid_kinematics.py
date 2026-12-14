"""Exact rigid inclusion kinematics for finite-deformation contact mechanics."""

import numpy as np
from scipy.spatial.transform import Rotation


def rotated_offsets(reference_offsets, owner, matrices):
    """Return world offsets for each owned node at the current rigid-body pose."""
    return np.einsum("nij,nj->ni", matrices[owner], reference_offsets)


def node_displacements(reference_offsets, owner, translations, matrices):
    return translations[owner] + rotated_offsets(reference_offsets, owner, matrices) - reference_offsets


def update_attitudes(matrices, spatial_rotation_increment):
    """Apply increments in the same world frame as nodal translations."""
    return Rotation.from_rotvec(spatial_rotation_increment).as_matrix() @ matrices


def angular_jacobian(offsets):
    """Columns of the Jacobian of Exp(omega)*offset at omega=0."""
    return np.cross(np.eye(3)[None, :, :], offsets[:, None, :]).transpose(0, 2, 1)


def rotational_hessian(offsets, residual, owner, count):
    """Contract node residuals against the Hessian of the exact rotation map."""
    block = np.einsum("ni,nj->nij", residual, offsets)
    values = (block + block.transpose(0, 2, 1)) / 2
    values -= np.einsum("ni,ni->n", residual, offsets)[:, None, None] * np.eye(3)
    assembled = np.zeros((count, 3, 3))
    np.add.at(assembled, owner, values)
    return assembled


def sphere_signed_gap(points, center, radius):
    return np.linalg.norm(points - center, axis=-1) - radius


def rounded_flat_signed_gap(local_points, radius, fillet):
    """Gap of a cylindrical punch with a rounded rim and its flat face at z=0."""
    if not 0 < fillet < radius:
        raise ValueError("The radial edge fillet must be smaller than the punch radius")
    meridian = np.stack((np.linalg.norm(local_points[..., :2], axis=-1) - (radius - fillet),
                         fillet - local_points[..., 2]), axis=-1)
    return np.linalg.norm(np.maximum(meridian, 0), axis=-1) + np.minimum(meridian.max(axis=-1), 0) - fillet
