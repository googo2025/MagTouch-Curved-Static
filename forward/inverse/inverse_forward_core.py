"""Finite-state tangent and physical magnetic readout on the qualified device.

The state-local adjoint is a linear approximation around a saved nonlinear
equilibrium. It is not a globally reusable stiffness or a new equilibrium.
"""
from dataclasses import replace
import ast
import os
from pathlib import Path
import sys
import time

import ngsolve as ng
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

import grid_audit_core as core


class MagneticReadout:
    def __init__(self, project, physics, data, maximum_calls):
        self.project = Path(project)
        directory=self.project/'native'
        sys.path.insert(0, str(directory))
        from magnetic_core import contributions
        self.contributions = contributions
        config = core.read(self.project/'inputs/magnetic_plan.json')
        layout = config['layouts']['original17']
        with np.load(self.project/'inputs/magnetic_geometry.npz', allow_pickle=False) as a:
            self.centers, self.frames = a['centers_mm'].copy(), a['frames'].copy()
            self.sensors, self.axes = a['sensors_mm'][layout].copy(), a['sensor_frames'][layout].copy()
            self.signs = a['polarities'][config['polarity_names'].index('checker')].copy()
        if (not np.array_equal(self.centers, data['nominal_centers_mm'])
                or not np.array_equal(self.frames, data['nominal_frames'])):
            raise RuntimeError('Mechanics and magnetic rigid-body layouts differ')
        self.calls, self.rest, self.maximum = {}, {}, maximum_calls

    def contribution(self, centers, frames, order, category):
        if sum(self.calls.values()) >= self.maximum:
            raise RuntimeError('Finite registered magnetic-call budget exhausted')
        self.calls[category] = self.calls.get(category, 0)+1
        return self.contributions(centers, frames, self.sensors, order=order)

    def local(self, contributions):
        world = np.einsum('m,msi->si', self.signs, contributions)
        return np.einsum('sij,si->sj', self.axes, world).ravel()

    def field(self, state, order, category):
        if order not in self.rest:
            self.rest[order] = self.contribution(self.centers, self.frames, order, 'rest')
        value = self.contribution(self.centers+state.translation, state.rotation @ self.frames, order, category)
        return self.local(value-self.rest[order])

    def pair(self, state, category):
        lo, hi = (self.field(state, k, category) for k in (48, 96))
        ratio = float(np.max(abs(lo-hi)/(1e-8+1e-4*np.maximum(abs(lo), abs(hi)))))
        if not np.isfinite([lo, hi]).all() or ratio > 1:
            raise RuntimeError('Original51 signed-channel48/96 integration gate failed')
        return lo, hi, ratio

    def derivative(self, state):
        centers, frames = self.centers+state.translation, state.rotation @ self.frames
        h = np.empty((51, 930)); changes = []
        for dimension in range(6):
            axis = np.eye(3)[dimension % 3]
            estimates = []
            for step in (1e-4, 5e-5):
                if dimension < 3:
                    plus = self.contribution(centers+step*axis, frames, 96, 'pose_derivative')
                    minus = self.contribution(centers-step*axis, frames, 96, 'pose_derivative')
                else:
                    plus = self.contribution(centers, Rotation.from_rotvec(step*axis).as_matrix() @ frames, 96, 'pose_derivative')
                    minus = self.contribution(centers, Rotation.from_rotvec(-step*axis).as_matrix() @ frames, 96, 'pose_derivative')
                difference = (plus-minus)/(2*step)
                local = np.einsum('sij,msi->msj', self.axes, difference)*self.signs[:, None, None]
                estimates.append(local.reshape(155, 51).T)
            relative = float(np.linalg.norm(estimates[1]-estimates[0])/max(np.linalg.norm(estimates[1]), 1e-30))
            if relative > 1e-5:
                raise RuntimeError('Finite-state magnetic derivative disagrees across original step sizes')
            changes.append(relative); h[:, dimension::6] = estimates[1]
        # Independent simultaneous, unequal perturbations check all body columns
        # and the left-rotation chart, not just six shared coordinate axes.
        direction = np.random.default_rng(20261212).normal(size=(155, 6))
        direction[:, :3] *= .01; direction[:, 3:] *= .001
        expected = h @ direction.ravel(); errors = []
        for epsilon in (1e-3, 5e-4):
            plus = self.contribution(centers+epsilon*direction[:, :3],
                Rotation.from_rotvec(epsilon*direction[:, 3:]).as_matrix() @ frames, 96, 'derivative_validation')
            minus = self.contribution(centers-epsilon*direction[:, :3],
                Rotation.from_rotvec(-epsilon*direction[:, 3:]).as_matrix() @ frames, 96, 'derivative_validation')
            observed = self.local(plus-minus)/(2*epsilon)
            relative = float(np.linalg.norm(observed-expected)/max(np.linalg.norm(expected), 1e-30))
            errors.append(relative)
        if max(errors) > 1e-5:
            raise RuntimeError('Full magnetic derivative/rotation-chain validation failed')
        return h, {'component_two_step_relative': changes, 'full_direction_two_step_relative': errors}


class StateLocalForward:
    def __init__(self, project, physics, cpus, temporary, progress, *, context_factory=None):
        self.project, self.physics, self.progress = Path(project), physics, progress
        self.cpus = cpus
        ng.SetNumThreads(len(cpus))
        os.environ['PATH'] = str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH', '')
        os.environ['TMPDIR'] = str(temporary); Path(temporary).mkdir()
        before = time.perf_counter()
        options = {'mesh_level': 'point030', 'mesh_pair_report_sha256': physics['mesh_pair_report_sha256'],
                   'integration_orders': [6]}
        with ng.TaskManager():
            context = (context_factory(self.project, physics, options) if context_factory is not None
                       else __import__('query_mesh_context').prepare_query_context(self.project,physics,options))
        self.context = context
        self.direct, self.mesh, self.data, self.model, self.mixed, _, self.vector, self.domain, _, self.points = context
        self.settings = {**core.read(self.project/'forward_manifest.json')['solver'], 'threads': len(cpus)}
        self.prepare_seconds = time.perf_counter()-before
        law = self.project/physics['native_energy_source']
        if core.sha(law) != physics['native_energy_source_sha256']:
            raise RuntimeError('Native material energy source changed')
        source = law.read_text()
        definition = next(ast.get_source_segment(source, n) for n in ast.parse(source).body
                          if isinstance(n, ast.FunctionDef) and n.name == 'elastic_form')
        if definition.count('mixed_energy.Compile()') != 1:
            raise RuntimeError('Native compilation anchor differs')
        definition = definition.replace('def elastic_form(', 'def native_form(', 1).replace(
            'mixed_energy.Compile()', 'mixed_energy.Compile(realcompile=True, maxderiv=2, wait=True)')
        namespace = dict(self.direct['elastic_form'].__globals__)
        exec(compile(definition, 'unchanged-finite-state-native-energy', 'exec'), namespace)
        material = physics['adopted_material']
        before = time.perf_counter()
        self.form = namespace['native_form'](self.mixed.space, material['young_MPa'], material['poisson'], self.domain)
        self.compile_seconds = time.perf_counter()-before
        self.interpreted = self.direct['elastic_form'](self.mixed.space, material['young_MPa'], material['poisson'], self.domain)
        self.center = [ng.Parameter(0.) for _ in range(3)]
        self.normal = [ng.Parameter(0.) for _ in range(3)]
        self.width, self.coefficient = ng.Parameter(1.), ng.Parameter(0.)
        difference = ng.CoefficientFunction((ng.x, ng.y, ng.z))-ng.CoefficientFunction(tuple(self.center))
        self.shape = ng.exp(-ng.InnerProduct(difference, difference)/(2*self.width**2))
        self.nd = ng.specialcf.normal(3)
        self.surface = self.mesh.Boundaries('outer|contact')
        u = self.mixed.space.TrialFunction()
        work = self.coefficient*self.shape*ng.InnerProduct(self.nd, ng.CoefficientFunction(tuple(u[:3])))
        for form in (self.form, self.interpreted):
            form += ng.Variation(work.Compile()*ng.ds('outer|contact', bonus_intorder=14))
        v = self.mixed.space.TestFunction()
        load = self.coefficient*self.shape*ng.InnerProduct(self.nd, ng.CoefficientFunction(tuple(v[:3])))
        self.load_form = ng.LinearForm(self.mixed.space)
        self.load_form += load.Compile()*ng.ds('outer|contact', bonus_intorder=14)
        self.J = self.direct['current_fields'](self.mixed.components[:3])[1]

    def set_load(self, center, force, sigma):
        q = np.asarray(center, float)
        n = q-[0., 0., min(float(q[2]), 100.)]
        if (q.shape != (3,) or abs(np.linalg.norm(n)-20.) > 1e-8 or q[2] < 0
                or not np.isfinite([*q, force, sigma]).all() or force <= 0 or sigma <= 0):
            raise ValueError('Invalid original-surface force/width')
        n /= np.linalg.norm(n)
        for a, b in zip(self.center, q, strict=True): a.Set(float(b))
        for a, b in zip(self.normal, n, strict=True): a.Set(float(b))
        self.width.Set(float(sigma))
        with ng.TaskManager():
            projection = ng.Integrate(self.shape*ng.InnerProduct(self.nd, ng.CoefficientFunction(tuple(n))),
                                     self.mesh, definedon=self.surface, order=20)
        if projection <= 0:
            raise RuntimeError('Non-positive normal force integral')
        self.coefficient.Set(float(force/projection))
        with ng.TaskManager():
            self.load_form.Assemble()
            applied = -self.coefficient.Get()*np.asarray(list(ng.Integrate(self.shape*self.nd,
                self.mesh, definedon=self.surface, order=20)))
        if abs(float(-applied@n)-force) > 1e-8:
            raise RuntimeError('Original integrated force component differs')
        self.current_load = {'xyz_mm': q.tolist(), 'force_N': force, 'sigma_mm': sigma,
                             'outward_normal': n.tolist(), 'applied_vector_N': applied.tolist(),
                             'applied_norm_N': float(np.linalg.norm(applied)), 'projection_mm2': float(projection)}
        return self.load_form.vec.FV().NumPy().copy()

    def restore(self, reference):
        p = self.project/reference['pose']
        if core.sha(p) != reference['row']['pose_sha256']:
            raise RuntimeError('Saved baseline pose changed')
        with np.load(p, allow_pickle=False) as a:
            if (not np.array_equal(a['source_centers_mm'], self.data['nominal_centers_mm'])
                    or not np.array_equal(a['nominal_frames'], self.data['nominal_frames'])):
                raise RuntimeError('Saved baseline rigid layout changed')
            state = replace(self.model.zeros(), displacement=a['displacement_free_mm'].copy(),
                translation=a['moved_centers_mm']-a['source_centers_mm'],
                rotation=a['moved_frames'] @ a['nominal_frames'].transpose(0, 2, 1), pressure=a['pressure_MPa'].copy())
        for name in ('displacement', 'translation', 'rotation', 'pressure'):
            if getattr(state, name).shape != getattr(self.model.zeros(), name).shape or not np.isfinite(getattr(state, name)).all():
                raise RuntimeError('Restored baseline state shape or values differ')
        return state

    def residual(self, state, *, interpreted=False):
        self.direct['assign'](self.mixed, self.model, state)
        form = self.interpreted if interpreted else self.form
        with ng.TaskManager(): form.Apply(self.mixed.vec, self.vector)
        full = self.vector.FV().NumPy().copy()
        mapping, arms = self.model.jacobian(state)
        reduced = mapping.T @ full
        return full, reduced, mapping, arms

    def validate(self, state):
        native, g, mapping, arms = self.residual(state)
        interpreted, original, _, _ = self.residual(state, interpreted=True)
        if not all(np.isfinite(a).all() for a in (native, g, interpreted, original)):
            raise RuntimeError('Nonfinite original equilibrium residual')
        if max(np.linalg.norm(original), np.linalg.norm(g)) > self.settings['absolute_residual_N']:
            raise RuntimeError('Original interpreted equilibrium residual failed')
        nodal = self.model.transfer.T @ original_displacement_blocks(interpreted, self.model.nodal_count).T
        balance = np.linalg.norm(nodal[self.model.fixed].sum(axis=0)+self.current_load['applied_vector_N'])/self.current_load['force_N']
        with ng.TaskManager():
            minimum_j = float(np.min(np.asarray(self.J(self.points))))
            inverted = float(ng.Integrate(ng.IfPos(self.J, 0, 1), self.mesh, definedon=self.domain, order=5))
        if (not np.isfinite([minimum_j, inverted, balance]).all()
                or minimum_j <= 0 or inverted > 0 or balance > self.physics['maximum_force_balance_relative']):
            raise RuntimeError('Original positivity/reaction gate failed')
        return native, mapping, arms, {'interpreted_residual_norm': float(np.linalg.norm(original)),
            'native_residual_norm': float(np.linalg.norm(g)), 'native_interpreted_max_abs': float(np.max(abs(native-interpreted))),
            'minimum_J_at_Q4': minimum_j, 'force_balance_relative': float(balance)}

    def tangent(self, state, full, mapping, arms):
        self.direct['assign'](self.mixed, self.model, state)
        before = time.perf_counter()
        with ng.TaskManager(): self.form.AssembleLinearization(self.mixed.vec)
        values, columns, pointers = self.form.mat.CSR()
        a = csr_matrix((np.asarray(values), np.asarray(columns), np.asarray(pointers)), shape=(self.mixed.space.ndof,)*2)
        reduced = (mapping.T @ (a @ mapping)).tocsr()+self.model.curvature(full, arms)
        elapsed = time.perf_counter()-before
        if not np.isfinite(reduced.data).all():
            raise RuntimeError('Nonfinite finite-state tangent')
        direction = np.random.default_rng(20261212).normal(size=self.model.ndof)
        symmetry = float(np.linalg.norm((reduced-reduced.T)@direction)/max(np.linalg.norm(reduced@direction), 1e-30))
        if symmetry > 1e-12:
            raise RuntimeError('Energy tangent symmetry cannot justify symmetric transpose solves')
        return reduced, {'assembly_seconds': elapsed, 'symmetry_relative_action': symmetry,
                         'reduced_dofs': self.model.ndof, 'nonzeros': reduced.nnz}


def original_displacement_blocks(full, nodal_count):
    return full[:3*nodal_count].reshape(3, nodal_count)
