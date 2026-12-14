"""Reduced mixed solver for the bonded geometry."""

import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ngsolve as ng
import numpy as np
from scipy.sparse import csr_matrix, load_npz

ROOT = Path(__file__).resolve().parent

from mixed_form import add_obstacle, current_fields, elastic_form, mixed_space, signed_gap
from parallel_pardiso import Pardiso
from repaired_production_mesh import build_netgen, load_quadratic_archive
from rigid_reduction import RigidReduction


def assign(mixed_state, reduction, reduced):
    for target, values in zip(mixed_state.components, reduction.components(reduced)):
        target.vec.FV().NumPy()[:] = values

def solve_step(form, mixed, model, starting, mesh, settings, log):
    vector = mixed.vec.CreateVector()
    g = vector.FV().NumPy()
    remnant = starting
    _, J, _ = current_fields(mixed.components[:3])
    material = mesh.Materials("silicone")

    def evaluate(candidate):
        assign(mixed, model, candidate)
        inversion = ng.Integrate(ng.IfPos(J, 0, 1), mesh, definedon=material, order=5)
        if inversion > 0:
            return math.inf, None, None, None
        form.Apply(mixed.vec, vector)
        derivative, arms = model.jacobian(candidate)
        load = derivative.T @ g
        return float(np.linalg.norm(load)), load, derivative, arms

    norm, load, derivative, arms = evaluate(remnant)
    if not math.isfinite(norm):
        raise RuntimeError("Previously committed state is inadmissible")
    for i in range(settings["maximum_newton_iterations"]):
        log("residual", iteration=i, reduced_residual=norm)
        if norm <= settings["absolute_residual_N"]:
            return remnant, i, norm
        log("assembling_tangent", iteration=i, reduced_dofs=model.ndof)
        form.AssembleLinearization(mixed.vec)
        entries, indices, row_pointer = form.mat.CSR()
        full = csr_matrix((np.asarray(entries), np.asarray(indices), np.asarray(row_pointer)),
                          shape=(mixed.space.ndof, mixed.space.ndof))
        tangent = (derivative.T @ (full @ derivative)).tocsr() + model.curvature(g, arms)
        del full
        diagonal = tangent.diagonal()
        if not np.isfinite(diagonal).all() or not np.isfinite(tangent.data).all():
            raise RuntimeError("Non-finite material or rigid tangent")
        log("factoring_tangent", iteration=i, nonzeros=tangent.nnz)
        factor = Pardiso(tangent, threads=settings["threads"])
        try:
            step = factor.solve(-load)
        finally:
            factor.close()
        algebraic = float(np.linalg.norm(tangent @ step + load) / max(norm, 1e-30))
        if algebraic > settings["maximum_relative_linear_residual"]:
            raise RuntimeError(f"Tangent solve error {algebraic:g}")
        del tangent
        for exponent in range(11):
            candidate = model.increment(remnant, (0.5**exponent) * step)
            next_norm, next_load, next_derivative, next_arms = evaluate(candidate)
            if next_norm < norm:
                remnant, norm, load, derivative, arms = candidate, next_norm, next_load, next_derivative, next_arms
                break
        else:
            assign(mixed, model, starting)
            raise RuntimeError(f"Curved residual line search stalled at {norm:g}")
    assign(mixed, model, starting)
    raise RuntimeError(f"Curved Newton exceeded its finite iteration budget at {norm:g}")

def output_motion(path, solution, geometrical):
    centers = geometrical["nominal_centers_mm"]
    frames = geometrical["nominal_frames"]
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, source_centers_mm=centers, nominal_frames=frames,
                        moved_centers_mm=centers + solution.translation, moved_frames=solution.rotation @ frames,
                        displacement_free_mm=solution.displacement, pressure_MPa=solution.pressure)
    temporary.replace(path)
