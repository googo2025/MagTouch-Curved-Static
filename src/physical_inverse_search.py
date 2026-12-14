"""Bounded local inverse driven only by fields, a fixed initializer and oracle.

The oracle must validate every physical state itself. This module never reads
reference coordinates, test labels or meshes; it cannot certify an oracle.
"""
from dataclasses import dataclass
import numpy as np

from intrinsic_surface import MAX_MERIDIAN, xyz_from_chart


class PhysicalEvaluationFailure(RuntimeError):
    """A recorded, bounded physical solve failed; do not mask source/I/O faults."""


@dataclass(frozen=True)
class SearchOptions:
    maximum_evaluations: int = 12
    maximum_gradients: int = 3
    backtracking_trials: int = 4
    local_radius_mm: float = 1.
    maximum_step_mm: float = .5
    minimum_step_mm: float = 1e-4
    relative_objective_tolerance: float = 1e-10
    gradient_tolerance: float = 1e-8
    initial_damping: float = 1e-3


def _validate_options(options):
    integers = [options.maximum_evaluations, options.maximum_gradients, options.backtracking_trials]
    positive = [options.local_radius_mm, options.maximum_step_mm, options.minimum_step_mm,
                options.relative_objective_tolerance, options.gradient_tolerance, options.initial_damping]
    if (any(type(x) is not int or x <= 0 for x in integers) or not np.isfinite(positive).all()
            or min(positive) <= 0 or options.minimum_step_mm > options.maximum_step_mm
            or options.maximum_step_mm > options.local_radius_mm):
        raise ValueError('Invalid finite local-search budget or tolerances')


def solve_local_inverse(target_field, initial_chart, channel_scale, oracle, conditions,
                        *, options=SearchOptions()):
    """Search four conditions at the initial point, refine the best branch.

    Every attempted oracle evaluation, including a recorded physical failure,
    consumes the total budget. Cached points do not silently consume solves.
    The result is a limited local inverse, not a globally exact FEM minimum.
    """
    _validate_options(options)
    target, initial, scale = (np.asarray(v, dtype=float) for v in
                              [target_field, initial_chart, channel_scale])
    if (target.shape != (51,) or initial.shape != (2,) or scale.shape != (51,)
            or not all(np.isfinite(a).all() for a in [target, initial, scale])
            or np.any(scale <= 0) or not 0 <= initial[1] <= MAX_MERIDIAN):
        raise ValueError('Expected51finite fields/scales and a valid two-coordinate initializer')
    conditions = tuple(tuple(map(float, c)) for c in conditions)
    if (len(conditions) != 4 or len(set(conditions)) != 4 or
            any(len(c) != 2 or not np.isfinite(c).all() or min(c) <= 0 for c in conditions)
            or options.maximum_evaluations < len(conditions)):
        raise ValueError('Four distinct adopted conditions and sufficient initial budget required')
    cache, ledger, gradient_ledger = {}, [], []
    best = None

    def candidate(coordinates):
        delta = np.asarray(coordinates, float)-initial
        length = np.linalg.norm(delta)
        if length > options.local_radius_mm:
            delta *= options.local_radius_mm/length
        a = initial+delta
        a[1] = np.clip(a[1], 0., MAX_MERIDIAN)
        return a

    def evaluate(a, condition_index):
        nonlocal best
        key = condition_index, tuple(float(x) for x in a)
        if key in cache:
            return cache[key]
        if len(ledger) >= options.maximum_evaluations:
            return None
        entry = {'evaluation': len(ledger)+1, 'condition_index': condition_index,
                 'force_N': conditions[condition_index][0], 'sigma_mm': conditions[condition_index][1],
                 'chart_mm': a.tolist(), 'surface_xyz_mm': xyz_from_chart(a).tolist()}
        ledger.append(entry)
        try:
            value = oracle.evaluate(a.copy(), conditions[condition_index])
        except PhysicalEvaluationFailure as error:
            entry.update(disposition='physical_failure_preserved', error=str(error))
            cache[key] = None
            return None
        field = np.asarray(value['field'], float)
        depth = float(value['actual_depth_mm'])
        if field.shape != (51,) or not np.isfinite(field).all() or not np.isfinite(depth):
            raise ValueError('Oracle returned an invalid physical field or depth')
        residual = (field-target)/scale
        cost = .5*float(residual@residual)
        entry.update(disposition='valid_physical_evaluation', weighted_half_squared_residual=cost,
                     actual_depth_mm=depth)
        result = {'chart': a.copy(), 'condition_index': condition_index, 'residual': residual,
                  'objective': cost, 'oracle_value': value, 'evaluation': entry['evaluation']}
        cache[key] = result
        if best is None or cost < best['objective']:
            best = result
        return result

    for condition_index in range(len(conditions)):
        evaluate(initial, condition_index)
    termination = 'no_valid_physical_prediction' if best is None else 'gradient_budget_exhausted'
    if best is not None:
        current = best
        for iteration in range(options.maximum_gradients):
            # The oracle receives only its own previously validated token/state.
            jacobian = np.asarray(oracle.jacobian(current['oracle_value']), float)/scale[:, None]
            if jacobian.shape != (51, 2) or not np.isfinite(jacobian).all():
                raise ValueError('Oracle must return51x2finite intrinsic field derivatives')
            g = jacobian.T@current['residual']
            gradient_ledger.append({'iteration': iteration, 'at_evaluation': current['evaluation'],
                'gradient_infinity_norm': float(np.max(abs(g)))})
            if np.max(abs(g)) <= options.gradient_tolerance:
                termination = 'weighted_gradient_small'; break
            normal = jacobian.T@jacobian
            diagonal = np.maximum(np.diag(normal), 1e-12)
            step = np.linalg.solve(normal+options.initial_damping*np.diag(diagonal), -g)
            length = np.linalg.norm(step)
            if length > options.maximum_step_mm:
                step *= options.maximum_step_mm/length
            accepted = None
            for backtrack in range(options.backtracking_trials):
                proposal = candidate(current['chart']+step*2.**(-backtrack))
                distance = np.linalg.norm(proposal-current['chart'])
                if distance <= options.minimum_step_mm:
                    termination = ('local_radius_or_surface_boundary' if
                        np.linalg.norm(current['chart']-initial) >= options.local_radius_mm-options.minimum_step_mm
                        or current['chart'][1] in [0., MAX_MERIDIAN] else 'step_small')
                    break
                if len(ledger) >= options.maximum_evaluations:
                    termination = 'evaluation_budget_exhausted'; break
                trial = evaluate(proposal, current['condition_index'])
                if trial is not None and trial['objective'] < current['objective']:
                    accepted = trial; break
            if accepted is None:
                if termination not in ['evaluation_budget_exhausted', 'local_radius_or_surface_boundary', 'step_small']:
                    termination = 'local_line_search_stalled'
                break
            reduction = current['objective']-accepted['objective']
            previous_objective = current['objective']
            current = accepted
            if reduction <= options.relative_objective_tolerance*max(previous_objective, 1.):
                termination = 'weighted_objective_change_small'; break
    prediction = None
    if best is not None:
        q = xyz_from_chart(best['chart'])
        normal = q-np.array([0., 0., min(float(q[2]), 100.)])
        normal /= np.linalg.norm(normal)
        prediction = {'surface_xyz_mm': q.tolist(), 'actual_depth_mm': float(best['oracle_value']['actual_depth_mm']),
            'normal_indentation_xyz_mm': (q-best['oracle_value']['actual_depth_mm']*normal).tolist(),
            'chart_mm': best['chart'].tolist(), 'condition_index': best['condition_index'],
            'force_N': conditions[best['condition_index']][0], 'sigma_mm': conditions[best['condition_index']][1],
            'weighted_half_squared_residual': best['objective'], 'physical_evaluation': best['evaluation']}
    return {'termination': termination, 'prediction': prediction, 'evaluations': ledger,
            'gradients': gradient_ledger, 'actual_evaluation_attempts': len(ledger),
            'actual_gradient_requests': len(gradient_ledger),
            'condition_search': 'All4conditions at Hall-only initial coordinate, then finite local refinement of best initial branch.',
            'scope': 'Limited local physical inverse. Numerical stopping is not independent accuracy or physical mesh certification.'}
