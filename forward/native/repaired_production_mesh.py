"""Build a Netgen tetrahedral mesh with exact archived quadratic node ownership."""

import itertools
from pathlib import Path

import ngsolve as ng
from netgen.meshing import Element2D, Element3D, FaceDescriptor, Mesh, MeshPoint, Pnt
import numpy as np


SCIKIT_EDGE_ORDER = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
NETGEN_EDGE_ORDER = tuple(itertools.combinations(range(4), 2))
NODE_ORDER = [*range(4), *(SCIKIT_EDGE_ORDER.index(edge) + 4 for edge in NETGEN_EDGE_ORDER)]


def load_quadratic_archive(path):
    keys = ("nodes_mm", "tetrahedra", "magnet_source_index", "scalar_P2_element_dofs", "body_owner",
            "free_scalar", "pressure_vertices", "nominal_centers_mm", "nominal_frames")
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in keys}
    tetra = data["tetrahedra"]
    dofs = data["scalar_P2_element_dofs"]
    owner = data["body_owner"]
    if (dofs.shape != (10, len(tetra)) or not np.array_equal(dofs[:4].T, tetra)
            or not np.array_equal(np.flatnonzero(owner == -1), data["free_scalar"])):
        raise RuntimeError("Inconsistent archived P2 numbering or body ownership")
    if len(data["nominal_centers_mm"]) != 155 or not np.array_equal(np.unique(owner[owner >= 0]), np.arange(155)):
        raise RuntimeError("Unexpected spatial magnet identities")
    return data


def boundary_faces(data, center, patch_radius):
    tetra = data["tetrahedra"]
    nodes = data["nodes_mm"]
    corners = tuple(range(4))
    faces = np.concatenate([tetra[:, [j for j in corners if j != opposite]] for opposite in corners])
    unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2):
        raise RuntimeError("Quadratic mesh contains a nonmanifold exterior map")
    triangles = unique[counts == 1]
    xyz = nodes[triangles]
    centroid = xyz.mean(axis=1)
    normals = centroid.copy()
    normals[:, 2] = np.maximum(centroid[:, 2] - 100, 0)
    axial_base = np.all(np.abs(xyz[:, :, 2]) < 1e-8, axis=1)
    surface = np.linalg.norm(normals, axis=1)
    outer = (surface > 17) & ~axial_base
    inner = (surface < 17) & ~axial_base
    boundary_codes = np.where(outer, 1, 2)
    boundary_codes[axial_base] = 3
    candidate = np.min(np.linalg.norm(xyz - center, axis=-1), axis=-1) < patch_radius
    contact = outer & candidate
    boundary_codes[contact] = 4
    normals[inner] *= -1
    normals[axial_base] = (0, 0, -1)
    face_normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    reversed_faces = np.einsum("ij,ij->i", normals, face_normal) < 0
    triangles[reversed_faces] = triangles[reversed_faces][:, (0, 2, 1)]
    return triangles, boundary_codes


def encode_edge(left, right, vertex_count):
    return np.minimum(left, right).astype(np.int64) * vertex_count + np.maximum(left, right)


def midpoints(faces, data, vertex_count):
    tetra = data["tetrahedra"]
    dofs = data["scalar_P2_element_dofs"]
    key = np.concatenate([encode_edge(tetra[:, i], tetra[:, j], vertex_count) for i, j in SCIKIT_EDGE_ORDER])
    value = dofs[4:].reshape(-1)
    sort = key.argsort()
    sorted_keys = key[sort]
    same = sorted_keys[1:] == sorted_keys[:-1]
    if not np.array_equal(value[sort[1:][same]], value[sort[:-1][same]]):
        raise RuntimeError("Shared quadratic edge has conflicting nodes")
    queries = np.column_stack([encode_edge(faces[:, i], faces[:, j], vertex_count)
                               for i, j in ((1, 2), (0, 2), (0, 1))])
    indices = np.searchsorted(sorted_keys, queries)
    if not np.array_equal(sorted_keys[indices], queries):
        raise RuntimeError("Contact surface does not match the volume numbering")
    return value[sort[indices]]


def build_netgen(data, center, patch_radius, cache=None):
    tetra = data["tetrahedra"]
    domains = data["magnet_source_index"]
    nodes = data["nodes_mm"]
    vertices = int(tetra.max()) + 1
    corners, codes = boundary_faces(data, np.asarray(center), patch_radius)
    surface = np.column_stack((corners, midpoints(corners, data, vertices)))
    ngmesh = Mesh(dim=3)
    ngmesh.SetMaterial(1, "silicone")
    for index in range(155):
        ngmesh.SetMaterial(index + 2, f"magnet{index:03d}")
    names = ("outer", "inner", "base", "contact")
    for boundary, name in enumerate(names, 1):
        ngmesh.Add(FaceDescriptor(surfnr=boundary, domin=1, domout=0, bc=boundary))
        ngmesh.SetBCName(boundary - 1, name)
    ids = [ngmesh.Add(MeshPoint(Pnt(*coordinates))) for coordinates in nodes]
    expected_order = data["scalar_P2_element_dofs"][NODE_ORDER].T
    for domain, element in zip(domains, expected_order):
        ngmesh.Add(Element3D(int(domain) + 2, [ids[node] for node in element]))
    for code, element in zip(codes, surface):
        ngmesh.Add(Element2D(int(code), [ids[node] for node in element]))
    if cache is not None:
        ngmesh.Save(str(Path(cache)))
    mesh = ng.Mesh(ngmesh)
    u = ng.NodalFESpace(mesh, order=2)
    p = ng.H1(mesh, order=1)
    if mesh.ne != len(tetra) or u.ndof != len(nodes) or p.ndof != vertices:
        raise RuntimeError("Imported device changed the archive discretization")
    for cell in np.unique(np.linspace(0, len(tetra) - 1, 257, dtype=int)):
        if not np.array_equal(u.GetDofNrs(ng.ElementId(ng.VOL, int(cell))), expected_order[cell]):
            raise RuntimeError("Imported device changed quadratic numbering")
    return mesh, dict(zip(names, (int(np.sum(codes == k)) for k in range(1, 5)))), np.unique(surface[codes == 3])
