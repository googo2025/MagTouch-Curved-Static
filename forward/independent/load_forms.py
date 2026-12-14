import numpy as np
from skfem import FacetBasis,ElementTetP2,LinearForm,asm

def duffy(n):
    q, w = np.polynomial.legendre.leggauss(n)
    q = (q + 1) / 2
    w = w / 2
    a, b = np.meshgrid(q, q, indexing='ij')
    wa, wb = np.meshgrid(w, w, indexing='ij')
    return (np.asarray([a.ravel(), ((1 - a) * b).ravel()]), (wa * wb * (1 - a)).ravel())

def surface_load(mesh, facets, center, normal, sigma, N, nv, nquad):
    raw = np.zeros((3, N))
    X, W = duffy(nquad)
    for start in range(0, len(facets), 512):
        b = FacetBasis(mesh, ElementTetP2(), facets=facets[start:start + 512], quadrature=(X, W))
        for axis in range(3):

            def traction(v, w, axis=axis):
                distance = np.sum((w.x - center[:, None, None]) ** 2, axis=0)
                return -w.n[axis] * np.exp(-distance / (2 * sigma * sigma)) * v
            raw[axis] += asm(LinearForm(traction), b)
    resultant = -float(normal @ raw.sum(axis=1))
    if not np.isfinite(resultant) or resultant <= 0:
        raise RuntimeError('Independent inward resultant invalid')
    return (np.concatenate([raw.ravel(), np.zeros(nv)]), resultant)
