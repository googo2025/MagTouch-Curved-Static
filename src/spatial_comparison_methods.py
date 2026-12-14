"""Finite, deterministic TRAIN-only spatial baselines for the four-load study.

Periodic linear field maps are approximate forward models, not FEM solvers.
Anchor discovery uses the complete qualified TRAIN pool; retained size is not
the total cost of obtaining that pool. No TEST access belongs in this module.
"""
from itertools import combinations
import json

import numpy as np
from scipy.spatial import Delaunay

RADIUS = 20.
PERIOD = 2*np.pi*RADIUS
REGIONS = ('lower_sidewall', 'middle_sidewall', 'seam_sidewall', 'seam_cap', 'cap_interior')


def chart(points):
    q = np.asarray(points, dtype=float)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError('Expected finite surface XYZ rows')
    radial = np.linalg.norm(q[:, :2], axis=1)
    cap = q[:, 2] > 100.
    radius = np.where(cap, np.hypot(radial, q[:, 2]-100.), radial)
    if np.any(abs(radius-RADIUS) > 1e-6) or np.any(q[:, 2] < 0) or np.any(q[:, 2] > 120.+1e-8):
        raise ValueError('Reference points differ from the original R20 cylinder/hemisphere')
    uv = np.column_stack((np.mod(RADIUS*np.arctan2(q[:, 1], q[:, 0]), PERIOD),
                          np.where(cap, 100.+RADIUS*np.arctan2(q[:, 2]-100., radial), q[:, 2])))
    return uv, radial > 1e-7


def surface(uv):
    q = np.asarray(uv, dtype=float)
    phi, beta = q[..., 0]/RADIUS, np.maximum(q[..., 1]-100., 0.)/RADIUS
    radial = RADIUS*np.cos(beta)
    return np.stack((radial*np.cos(phi), radial*np.sin(phi),
                     np.minimum(q[..., 1], 100.)+RADIUS*np.sin(beta)), axis=-1)


def normals(q):
    v = np.asarray(q, dtype=float).copy()
    cap = v[:, 2] > 100.
    v[cap, 2] -= 100.; v[~cap, 2] = 0.
    return v/np.linalg.norm(v, axis=1, keepdims=True)


def _clip(vertices, bound, positive):
    result = []
    for a, b in zip(vertices[-1:]+vertices[:-1], vertices, strict=True):
        x, y = a[0]-bound, b[0]-bound
        inside_a, inside_b = (x >= 0, y >= 0) if positive else (x <= 0, y <= 0)
        if inside_a != inside_b:
            crossing = a+(b-a)*(x/(x-y)); crossing[0] = bound
            result.append(crossing)
        if inside_b:
            result.append(b)
    return result


class PeriodicSurfaceMap:
    """One shared periodic chart triangulation for any finite native values.

    The apex and points outside the intrinsic support are reported uncovered.
    There is no nearest-neighbor extrapolation or output-dependent exclusion.
    """
    def __init__(self, xyz, values):
        self.xyz, self.values = np.asarray(xyz, float), np.asarray(values, float)
        uv, valid = chart(self.xyz)
        if (len(xyz) < 3 or not valid.all() or len(np.unique(self.xyz, axis=0)) != len(xyz)
                or self.values.ndim != 2 or self.values.shape[0] != len(xyz)
                or not np.isfinite(self.values).all()):
            raise ValueError('Distinct off-apex anchors and finite matching value rows required')
        self.uv = np.concatenate([uv+[k*PERIOD, 0.] for k in (-1, 0, 1)])
        self.tiled = np.tile(self.values, (3, 1))
        self.mesh = Delaunay(self.uv, qhull_options='Qbb Qc Qz Q12')
        if set((self.mesh.simplices % len(xyz)).ravel()) != set(range(len(xyz))):
            raise ValueError('Triangulation omitted a retained anchor')

    def interpolate(self, xyz):
        uv, valid = chart(np.asarray(xyz, float))
        cells = self.mesh.find_simplex(uv)
        valid &= cells >= 0
        output = np.full((len(uv), self.values.shape[1]), np.nan)
        span = np.full(len(uv), np.nan)
        idx = np.flatnonzero(valid)
        if len(idx):
            vertices = self.mesh.simplices[cells[idx]]
            distinct = np.all(np.diff(np.sort(vertices % len(self.xyz), axis=1), axis=1) > 0, axis=1)
            transform = self.mesh.transform[cells[idx]]
            w = np.einsum('nij,nj->ni', transform[:, :2], uv[idx]-transform[:, 2])
            w = np.column_stack((w, 1-w.sum(axis=1)))
            good = distinct & np.isfinite(w).all(axis=1) & (w.min(axis=1) >= -1e-9)
            valid[idx[~good]] = False
            idx, vertices, w = idx[good], vertices[good], w[good]
            output[idx] = np.einsum('ni,nij->nj', w, self.tiled[vertices])
            p = self.xyz[vertices % len(self.xyz)]
            span[idx] = np.linalg.norm(p[:, :, None]-p[:, None, :], axis=-1).max(axis=(1, 2))
        return output, valid, span

    def inverse_cells(self):
        cells = self.mesh.simplices
        vertices = self.uv[cells]
        unique = np.sort(cells % len(self.xyz), axis=1)
        use = ((vertices[:, :, 0].max(axis=1) >= 0)
               & (vertices[:, :, 0].min(axis=1) <= PERIOD)
               & np.all(np.diff(unique, axis=1) > 0, axis=1))
        result = []
        for cell in cells[use]:
            polygon = list(np.column_stack((self.uv[cell], self.tiled[cell])))
            polygon = _clip(_clip(polygon, 0., True), PERIOD, False)
            for j in range(1, len(polygon)-1):
                triangle = np.array([polygon[0], polygon[j], polygon[j+1]])
                if abs(np.linalg.det(triangle[1:, :2]-triangle[0, :2])) > 1e-12:
                    result.append(triangle)
        if not result:
            raise ValueError('No valid simplex in the central period')
        data = np.stack(result)
        return data[:, :, :2], data[:, :, 2:]


class ContinuousMapInverse:
    """Global minimum of a fixed, piecewise-linear approximate forward map.

    Enumerates all triangle interiors, edges and vertices. Depth is the same
    barycentric interpolation of solved TRAIN depth, never proportional to F.
    """
    def __init__(self, field_map, channel_scale):
        self.uv, values = field_map.inverse_cells()
        scale = np.asarray(channel_scale, float)
        if values.shape[2] != 52 or scale.shape != (51,) or np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError('Inverse needs51 field channels, solved depth and positive TRAIN scales')
        self.depths = values[:, :, 51]
        self.scale, self.bases = scale, values[:, :, :51]/scale
        self.faces = []
        for size in (1, 2, 3):
            for face in combinations(range(3), size):
                basis = self.bases[:, face, :]
                edges = basis[:, 1:, :]-basis[:, :1, :]
                factor = np.linalg.pinv(np.swapaxes(edges, 1, 2), rcond=1e-11) if size > 1 else None
                self.faces.append((face, basis, factor))

    def solve(self, field):
        target = np.asarray(field, float)/self.scale
        if target.shape != (51,) or not np.isfinite(target).all():
            raise ValueError('Inverse input must contain51 finite magnetic channels')
        best = None
        for face, basis, factor in self.faces:
            if len(face) == 1:
                weights = np.ones((len(basis), 1))
            else:
                other = np.einsum('tbc,tc->tb', factor, target-basis[:, 0])
                weights = np.column_stack((1-other.sum(axis=1), other))
            residual = np.einsum('tb,tbc->tc', weights, basis)-target
            errors = np.where((weights >= -1e-9).all(axis=1), np.sum(residual**2, axis=1), np.inf)
            i = int(np.argmin(errors))
            if np.isfinite(errors[i]) and (best is None or errors[i] < best['squared_weighted_residual']):
                uv = weights[i] @ self.uv[i, face, :]
                depth = float(weights[i] @ self.depths[i, face])
                q = surface(uv)
                best = {'surface_xyz_mm': q, 'actual_depth_interpolant_mm': depth,
                        'normal_indentation_xyz_mm': q-depth*normals(q[None])[0],
                        'squared_weighted_residual': float(errors[i]),
                        'simplex_index': i, 'active_face': list(face), 'barycentric_weights': weights[i]}
        if best is None:
            raise RuntimeError('No feasible inverse face')
        return best


def template_match(fields, target, scales):
    values = np.asarray(fields, float)
    residual = (values-np.asarray(target))/np.asarray(scales)
    if values.ndim != 2 or values.shape[1] != 51 or not np.isfinite(residual).all():
        raise ValueError('Template matching requires finite TRAIN vectors and input')
    distance = np.sum(residual**2, axis=1)
    return int(np.argmin(distance)), float(np.min(distance))


def read_decoder(path, context, *, synthetic=False):
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a['model_metadata_json'].item()))
        if (meta['context_sha256'] != context or meta['target_family'] != 'surface_xyz'
                or meta['purpose'] != ('synthetic_preflight' if synthetic else 'formal')
                or meta['input'] != {'channels': 51, 'ordering': 'site_major_local_xyz', 'field_units': 'uT/T'}):
            raise ValueError('Sensitivity must use the frozen surface decoder and correct physics context')
        arrays = [a[f'arr_{i}'].copy() for i in range(2*(len(meta['widths'])-1))]
        center, spread = a['center'].copy(), a['spread'].copy()
    if (center.shape != (51,) or spread.shape != (51,) or np.any(spread <= 0)
            or not all(np.isfinite(v).all() for v in [*arrays, center, spread])):
        raise ValueError('Invalid finite saved decoder parameters')
    return {'metadata': meta, 'parameters': arrays, 'center': center, 'spread': spread}


def surface_projection_jvp(points, tangent):
    """Derivative of the selected projection branch, matching frozen inference.

    At ties the cylinder branch is used, as in the original predictor. Singular
    axis states are refused instead of silently inventing a derivative.
    """
    p, dp = np.asarray(points, float), np.asarray(tangent, float)
    r = np.linalg.norm(p[:, :2], axis=1)
    if np.any(r == 0):
        raise ValueError('Surface projection derivative undefined on the axis')
    d = p[:, :2]/r[:, None]
    side = np.column_stack((20*d, np.clip(p[:, 2], 0, 100)))
    dside = np.column_stack((20/r[:, None]*(dp[:, :2]-d*np.sum(d*dp[:, :2], axis=1, keepdims=True)),
                            dp[:, 2]*((p[:, 2] > 0) & (p[:, 2] < 100))))
    v = np.column_stack((p[:, :2], np.maximum(p[:, 2]-100, 0)))
    dv = np.column_stack((dp[:, :2], dp[:, 2]*(p[:, 2] > 100)))
    norm = np.linalg.norm(v, axis=1)
    unit = v/norm[:, None]
    cap = [0., 0., 100.] + 20*unit
    dcap = 20/norm[:, None]*(dv-unit*np.sum(unit*dv, axis=1, keepdims=True))
    choose = np.linalg.norm(cap-p, axis=1) < np.linalg.norm(side-p, axis=1)
    return np.where(choose[:, None], cap, side), np.where(choose[:, None], dcap, dside)


def decoder_jvp(decoder, fields, perturbation):
    b, db = np.asarray(fields, float), np.asarray(perturbation, float)
    if b.shape != db.shape or b.ndim != 2 or b.shape[1] != 51 or not np.isfinite([b, db]).all():
        raise ValueError('Sensitivity requires matched finite51-channel arrays')
    variant = decoder['metadata']['preprocessing']
    if variant == 'unit_norm':
        norm = np.linalg.norm(b, axis=1, keepdims=True)
        if np.any(norm == 0):
            raise ValueError('A zero field has no normalized-input derivative')
        db = db/norm - b*np.sum(b*db, axis=1, keepdims=True)/norm**3
        b = b/norm
    elif variant != 'raw':
        raise ValueError('Unregistered preprocessing')
    value = (b-decoder['center'])/decoder['spread']
    tangent = db/decoder['spread']
    p = decoder['parameters']
    for i in range(len(p)//2):
        value = value @ p[2*i]+p[2*i+1]
        tangent = tangent @ p[2*i]
        if i < len(p)//2-1:
            value = np.tanh(value); tangent *= 1-value**2
    return surface_projection_jvp(value*[20., 20., 60.]+[0., 0., 60.], tangent*[20., 20., 60.])


def geometric_sequence(xyz, regions, count):
    """Five region seeds, then deterministic chord-distance farthest sampling."""
    q = np.asarray(xyz, float)
    if count > len(q) or count < len(REGIONS):
        raise ValueError('Insufficient complete TRAIN positions for the common anchor budget')
    selected = []
    for region in REGIONS:
        group = [i for i, r in enumerate(regions) if r == region]
        if not group:
            raise ValueError('No complete TRAIN anchor in region '+region)
        selected.append(group[0])  # Caller sorts by position ID.
    distances = np.linalg.norm(q[:, None]-q[None, :], axis=2)
    nearest = distances[:, selected].min(axis=1)
    while len(selected) < count:
        nearest[selected] = -np.inf
        index = int(np.argmax(nearest))
        selected.append(index); nearest = np.minimum(nearest, distances[:, index])
    return selected


def select_layout(xyz, regions, fields, depths, scales, method, *, decoders=(), budget=147, initial=49):
    """Select only from complete four-condition TRAIN positions.

    fields[N,4,51], depths[N,4]. The full truth pool is used for both greedy
    methods and must be charged to discovery cost. No DEV or TEST truth enters.
    """
    q, b, depth = np.asarray(xyz, float), np.asarray(fields, float), np.asarray(depths, float)
    if (b.shape != (len(q), 4, 51) or depth.shape != (len(q), 4)
            or not np.isfinite(b).all() or not np.isfinite(depth).all()
            or budget != 147 or initial != 49):
        raise ValueError('Frozen four-condition anchor shape or finite budget differs')
    if method not in ('geometric', 'field_error', 'decoder_sensitivity'):
        raise ValueError('Unknown fixed-budget anchor method')
    if method == 'decoder_sensitivity' and len(decoders) != 3:
        raise ValueError('Sensitivity requires all three selected surface decoder seeds')
    sequence = geometric_sequence(q, regions, budget if method == 'geometric' else initial)
    if method == 'geometric':
        return sequence, []
    values = np.concatenate((b, depth[:, :, None]), axis=2).reshape(len(q), -1)
    distances = np.linalg.norm(q[:, None]-q[None, :], axis=2)
    trace = []
    while len(sequence) < budget:
        reconstruction, covered, _ = PeriodicSurfaceMap(q[sequence], values[sequence]).interpolate(q)
        reconstructed = reconstruction.reshape(len(q), 4, 52)[:, :, :51]
        usable = covered & np.isfinite(reconstructed).all(axis=(1, 2))
        if method == 'decoder_sensitivity':
            usable &= np.all(np.linalg.norm(reconstructed, axis=2) > 0, axis=1)
        scores = np.full(len(q), np.nan)
        if method == 'field_error':
            scores[usable] = np.mean(((b[usable]-reconstructed[usable])/scales)**2, axis=(1, 2))
        else:
            valid_indices = np.flatnonzero(usable)
            accum = np.zeros(len(valid_indices))
            for decoder in decoders:
                _, tangent = decoder_jvp(decoder, reconstructed[usable].reshape(-1, 51),
                                         (b[usable]-reconstructed[usable]).reshape(-1, 51))
                accum += np.sum(tangent**2, axis=1).reshape(-1, 4).mean(axis=1)/3
            scores[valid_indices] = accum
        unselected = np.ones(len(q), dtype=bool); unselected[sequence] = False
        uncovered = unselected & ~usable
        if uncovered.any():
            candidate = np.flatnonzero(uncovered)
            nearest = distances[candidate][:, sequence].min(axis=1)
            index, reason = int(candidate[np.argmax(nearest)]), 'uncovered_intrinsic_support_first'
            value = None
        else:
            scores[~unselected] = -np.inf
            if not np.isfinite(scores[unselected]).all():
                raise ValueError('Nonfinite anchor ranking; no silent fallback')
            index, reason = int(np.argmax(scores)), method
            value = float(scores[index])
        trace.append({'count_before': len(sequence), 'selected_index': index, 'reason': reason, 'score': value})
        sequence.append(index)
    return sequence, trace


def bank_from_training(cohort, adopted_conditions):
    """Preserve all qualified templates; use complete positions for anchors.

    A role guard runs before any magnetic/geometry array is touched. The caller
    must have loaded the cohort through the qualified provenance reader.
    """
    if cohort.role != 'training':
        raise ValueError('Only TRAIN may define forward maps or anchor choices')
    conditions = [(v['force_N'], v['sigma_mm']) for v in adopted_conditions]
    if conditions != [(.1, .5), (.4, 1.5), (1., 3.), (3., 3.)]:
        raise ValueError('Adopted four-condition order changed')
    rows = cohort.qualified_rows
    b = np.asarray(cohort.fields_uT_per_T, float)
    if b.shape != (len(rows), 51) or not np.isfinite(b).all():
        raise ValueError('Qualified TRAIN vectors and rows do not match')
    groups = {}
    for i, row in enumerate(rows):
        key = row['force_N'], row['sigma_mm']
        if row['role'] != 'training' or key not in conditions:
            raise ValueError('Wrong-role or unregistered load in TRAIN bank')
        group = groups.setdefault(row['position_id'], {})
        if key in group:
            raise ValueError('Duplicate position/load in the TRAIN bank')
        group[key] = i
    complete = [name for name in sorted(groups) if len(groups[name]) == 4]
    if len(complete) < 147:
        raise ValueError('Fewer than147 complete TRAIN positions; preserve the unavailable comparison')
    xyz, fields, depths, regions = [], [], [], []
    for name in complete:
        indices = [groups[name][condition] for condition in conditions]
        records = [rows[i] for i in indices]
        if any(v['xyz_mm'] != records[0]['xyz_mm'] or v['region'] != records[0]['region'] for v in records):
            raise ValueError('A position changed geometry or region across conditions')
        depth = np.array([v['actual_surface_deflection_mm'] for v in records])
        if not np.isfinite(depth).all() or np.any(depth < 0) or np.any(depth > 2):
            raise ValueError('Actual solved depth is missing or outside the frozen domain')
        xyz.append(records[0]['xyz_mm']); fields.append(b[indices]); depths.append(depth)
        regions.append(records[0]['region'])
    scales = b.std(axis=0)
    if scales.max() <= 0:
        raise ValueError('Degenerate TRAIN magnetic scales')
    scales = np.maximum(scales, scales.max()*1e-6)
    return {'position_ids': complete, 'xyz_mm': np.asarray(xyz), 'regions': regions,
            'fields': np.asarray(fields), 'depths': np.asarray(depths), 'channel_scale': scales,
            'complete_anchor_positions': len(complete),
            'incomplete_anchor_positions': sorted(set(groups)-set(complete)),
            'qualified_template_conditions': len(rows),
            'discovery_field_conditions': len(rows),
            'planned_conditions': len(cohort.ledger),
            'retained_anchor_positions_per_method': 147, 'retained_native_fields_per_method': 588}


def infer_unknown_condition(inverses, field, *, oracle_condition=None):
    """Main inference searches four maps using Hall input alone.

    oracle_condition is an explicitly separate known-load diagnostic, never a
    default or a hidden true-force input to the main comparison.
    """
    if len(inverses) != 4:
        raise ValueError('Four frozen nuisance-condition maps required')
    choices = range(4) if oracle_condition is None else [oracle_condition]
    if oracle_condition is not None and oracle_condition not in range(4):
        raise ValueError('Invalid known-load diagnostic')
    results = [(inverses[i].solve(field), i) for i in choices]
    answer, condition = min(results, key=lambda v: (v[0]['squared_weighted_residual'], v[1]))
    return {**answer, 'selected_discrete_condition': condition,
            'true_condition_given': oracle_condition is not None,
            'method': 'approximate_periodic_piecewise_linear_forward_map_inverse'}
