"""Convert archival P2 nodal values into NGSolve's hierarchical H1 P2 basis."""

import itertools

import ngsolve as ng
import numpy as np
from scipy.sparse import coo_matrix


EDGE_ORDER = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))


def edge_key(edges, vertex_count):
    return np.min(edges, axis=-1).astype(np.int64) * vertex_count + np.max(edges, axis=-1)


def edge_midpoints(mesh, tetra, nodal_dofs):
    local = np.concatenate([edge_key(tetra[:, [a, b]], mesh.nv) for a, b in EDGE_ORDER])
    original_dofs = nodal_dofs[4:].reshape(-1)
    order = local.argsort()
    keys = local[order]
    given = np.array([[vertex.nr for vertex in edge.vertices] for edge in mesh.edges], dtype=np.int32)
    requested = edge_key(given, mesh.nv)
    indices = np.searchsorted(keys, requested)
    if np.any(indices >= len(keys)) or not np.array_equal(keys[indices], requested):
        raise RuntimeError("NGSolve edges no longer match the archived mesh")
    return given, original_dofs[order[indices]]


def nodal_to_h1(mesh, tetra, nodal_dofs, node_count, space):
    ends, midpoints = edge_midpoints(mesh, tetra, nodal_dofs)
    vertices = np.fromiter((space.GetDofNrs(ng.NodeId(ng.VERTEX, i))[0] for i in range(mesh.nv)), dtype=np.int64)
    edges = np.fromiter((space.GetDofNrs(edge)[0] for edge in mesh.edges), dtype=np.int64)
    rows = np.concatenate((vertices, edges, edges, edges))
    cols = np.concatenate((np.arange(mesh.nv), ends[:, 0], ends[:, 1], midpoints))
    # An edge mode takes the value -1/8 at its midpoint in NGSolve's order-2 H1 basis.
    values = np.concatenate((np.ones(mesh.nv), np.array([4, 4, -8]).repeat(len(edges))))
    if (space.ndof != node_count or len(vertices) + len(edges) != node_count
            or len(np.unique(np.concatenate((vertices, edges)))) != node_count
            or len(np.unique(midpoints)) != len(edges)):
        raise RuntimeError("Transfer assumes one independent P2 degree of freedom per vertex and edge")
    return coo_matrix((values, (rows, cols)), shape=(space.ndof, node_count)).tocsr()
