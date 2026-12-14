"""Two intrinsic outer-surface coordinates, in millimetres."""
import numpy as np

RADIUS = 20.
MAX_MERIDIAN = 100.+10.*np.pi


def xyz_from_chart(coordinates):
    a = np.asarray(coordinates, float)
    if a.shape != (2,) or not np.isfinite(a).all() or not 0 <= a[1] <= MAX_MERIDIAN:
        raise ValueError('Invalid original outer-surface chart')
    phi, v = a[0]/RADIUS, a[1]
    beta = max(0., (v-100.)/RADIUS)
    rho = RADIUS*np.cos(beta)
    return np.array([rho*np.cos(phi), rho*np.sin(phi), v if v <= 100 else 100.+RADIUS*np.sin(beta)])


def chart_from_xyz(point):
    q = np.asarray(point, float)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError('Invalid original surface point')
    radius = np.linalg.norm(q[:2])
    normal = q-[0., 0., min(float(q[2]), 100.)]
    if abs(np.linalg.norm(normal)-RADIUS) > 1e-8 or q[2] < 0:
        raise ValueError('Point is not on original outer surface')
    v = q[2] if q[2] <= 100 else 100.+RADIUS*np.arctan2(q[2]-100., radius)
    return np.array([RADIUS*np.arctan2(q[1], q[0]), v])


def surface_field_sensitivity(engine, state, magnetic_rigid_jacobian, factor, tangent,
                              *, steps=(.002, .001), relative_bound=1e-4):
    """Exact implicit mechanical action with central load derivatives.

    For each step, K dx/da = -T^T df/da. The finite-state tangent includes
    rigid-chart curvature. H dx/da is in the actual local Hall channels.
    """
    load = dict(engine.current_load)
    chart = chart_from_xyz(load['xyz_mm'])
    _, _, mapping, _ = engine.residual(state)
    estimates, linear_errors, rhs_arrays, increments = [], [], [], []
    for h in steps:
        columns = []
        for direction in np.eye(2):
            plus = engine.set_load(xyz_from_chart(chart+h*direction), load['force_N'], load['sigma_mm'])
            minus = engine.set_load(xyz_from_chart(chart-h*direction), load['force_N'], load['sigma_mm'])
            rhs = mapping.T@((plus-minus)/(2*h))
            dx = factor.solve(-rhs)
            relative = float(np.linalg.norm(tangent@dx+rhs)/max(np.linalg.norm(rhs), 1e-30))
            if (not np.isfinite(rhs).all() or not np.isfinite(dx).all() or not np.isfinite(relative)
                    or relative > engine.settings['maximum_relative_linear_residual']):
                raise RuntimeError('Original linear residual bound failed for surface sensitivity')
            linear_errors.append(relative)
            columns.append(magnetic_rigid_jacobian@dx[engine.model.body_start:engine.model.pressure_start])
            rhs_arrays.append(rhs); increments.append(dx)
        estimates.append(np.column_stack(columns))
    engine.set_load(load['xyz_mm'], load['force_N'], load['sigma_mm'])
    errors = [float(np.linalg.norm(estimates[1][:, j]-estimates[0][:, j])/
                    max(np.linalg.norm(estimates[1][:, j]), 1e-30)) for j in range(2)]
    if not np.isfinite(estimates).all() or not np.isfinite(errors).all() or max(errors) > relative_bound:
        raise RuntimeError('Two-step intrinsic load derivative exceeds registered bound: '+str(errors))
    return estimates[1], {'steps_mm': list(steps), 'two_step_relative_difference': errors,
        'maximum_relative_linear_residual': max(linear_errors), 'linear_solves': 4,
        'scope': 'Implicit surface-position derivative at one finite equilibrium, not a new equilibrium or independent localization test.'}, {
        'field_derivative_coarse': estimates[0], 'field_derivative_fine': estimates[1],
        'reduced_load_derivatives': np.stack(rhs_arrays), 'reduced_direct_increments': np.stack(increments)}
