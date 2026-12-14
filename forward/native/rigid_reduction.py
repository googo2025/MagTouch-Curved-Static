"""Embed exact rigid-magnet states in the mixed finite-element coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, vstack

from rigid_kinematics import angular_jacobian, node_displacements, rotated_offsets, rotational_hessian, update_attitudes


@dataclass(frozen=True)
class DeviceState:
    displacement: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    pressure: np.ndarray


class RigidReduction:
    def __init__(self, data, nodal_transfer, basal, mixed_pressure_dofs, pressure_space_size):
        self.transfer = nodal_transfer
        node_owner = data["body_owner"]
        self.fixed = np.asarray(basal)
        self.unconstrained = np.setdiff1d(data["free_scalar"], self.fixed, assume_unique=True)
        self.nodes = np.flatnonzero(node_owner >= 0)
        self.owners = node_owner[self.nodes]
        self.body_count = len(data["nominal_centers_mm"])
        self.offsets = data["nodes_mm"][self.nodes] - data["nominal_centers_mm"][self.owners]
        self.pressure_dofs = np.asarray(mixed_pressure_dofs)[data["pressure_vertices"]]
        self.pressure_space_size = pressure_space_size
        self.nodal_count = len(node_owner)
        self.n_free_scalar = len(self.unconstrained)
        self.body_start = 3 * self.n_free_scalar
        self.pressure_start = self.body_start + 6 * self.body_count
        self.ndof = self.pressure_start + len(self.pressure_dofs)
        self.body_columns = (self.body_start + 6 * self.owners)[:, None] + np.arange(6)
        self.angle_index = (self.body_start + 6 * np.arange(self.body_count))[:, None] + np.arange(3, 6)
        if np.intersect1d(self.nodes, self.fixed).size or self.transfer.shape != (self.nodal_count, self.nodal_count):
            raise RuntimeError("Basal or finite-element constraint geometry is inconsistent")

    def zeros(self):
        return DeviceState(np.zeros((3, self.n_free_scalar)), np.zeros((self.body_count, 3)),
                           np.broadcast_to(np.eye(3), (self.body_count, 3, 3)).copy(),
                           np.zeros(len(self.pressure_dofs)))

    def increment(self, state, correction):
        elastic = correction[:self.body_start].reshape(3, self.n_free_scalar)
        rigid = correction[self.body_start:self.pressure_start].reshape(self.body_count, 6)
        return DeviceState(state.displacement + elastic, state.translation + rigid[:, :3],
                           update_attitudes(state.rotation, rigid[:, 3:]),
                           state.pressure + correction[self.pressure_start:])

    def components(self, state):
        displacement = np.zeros((3, self.nodal_count))
        displacement[:, self.unconstrained] = state.displacement
        displacement[:, self.nodes] = node_displacements(self.offsets, self.owners,
                                                          state.translation, state.rotation).T
        pressure = np.zeros(self.pressure_space_size)
        pressure[self.pressure_dofs] = state.pressure
        return [self.transfer @ component for component in displacement] + [pressure]

    def jacobian(self, state):
        arms = rotated_offsets(self.offsets, self.owners, state.rotation)
        cross = angular_jacobian(arms)
        sections = []
        for component in range(3):
            rows = np.concatenate((self.unconstrained, self.nodes, self.nodes.repeat(3)))
            columns = np.concatenate((component * self.n_free_scalar + np.arange(self.n_free_scalar),
                                      self.body_columns[:, component], self.body_columns[:, 3:].ravel()))
            entries = np.concatenate((np.ones(len(self.unconstrained) + len(self.nodes)), cross[:, component].ravel()))
            nodal = coo_matrix((entries, (rows, columns)), shape=(self.nodal_count, self.ndof)).tocsr()
            sections.append(self.transfer @ nodal)
        p = coo_matrix((np.ones(len(self.pressure_dofs)), (self.pressure_dofs, self.pressure_start
                        + np.arange(len(self.pressure_dofs)))), shape=(self.pressure_space_size, self.ndof))
        return vstack([*sections, p], format="csr"), arms

    def curvature(self, full_residual, arms):
        h1_components = full_residual[:3 * self.nodal_count].reshape(3, self.nodal_count)
        constraint_force = np.column_stack([(self.transfer.T @ f)[self.nodes] for f in h1_components])
        blocks = rotational_hessian(arms, constraint_force, self.owners, self.body_count)
        rows = np.broadcast_to(self.angle_index[:, :, None], blocks.shape).ravel()
        columns = np.broadcast_to(self.angle_index[:, None, :], blocks.shape).ravel()
        return coo_matrix((blocks.ravel(), (rows, columns)), shape=(self.ndof, self.ndof)).tocsr()
