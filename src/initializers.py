"""TRAIN-only initializer construction and label-free query serialization."""
import numpy as np
from spatial_comparison_methods import (PeriodicSurfaceMap,ContinuousMapInverse,
    infer_unknown_condition,normals,REGIONS)

CONDITIONS=((.1,.5),(.4,1.5),(1.,3.),(3.,3.))


def select_positions(points):
    if len({p['id'] for p in points})!=len(points) or set(p['region'] for p in points)!=set(REGIONS):
        raise ValueError('Unique positions in all five regions required')
    return [min((p['id'] for p in points if p['region']==region)) for region in REGIONS]


def build_initializers(train):
    if train.role!='training':raise ValueError('Only TRAIN may define the initializer')
    fields=np.asarray(train.fields_uT_per_T,float);rows=train.qualified_rows
    if fields.shape!=(len(rows),51) or not np.isfinite(fields).all():raise ValueError('Invalid TRAIN fields')
    if any(r['role']!='training' or (r['force_N'],r['sigma_mm']) not in CONDITIONS for r in rows):
        raise ValueError('Wrong TRAIN role or load condition')
    scale=fields.std(axis=0)
    if not len(rows) or not np.isfinite(scale).all() or scale.max()<=0:raise ValueError('Degenerate TRAIN scale')
    scale=np.maximum(scale,scale.max()*1e-6)
    maps=[];counts=[]
    for condition in CONDITIONS:
        idx=[i for i,r in enumerate(rows) if (r['force_N'],r['sigma_mm'])==condition]
        if len(idx)<3:raise ValueError('At least three TRAIN points per condition required')
        xyz=np.asarray([rows[i]['xyz_mm'] for i in idx])
        depth=np.asarray([rows[i]['actual_surface_deflection_mm'] for i in idx])
        if not np.isfinite(depth).all() or min(depth)<0 or max(depth)>2:raise ValueError('Solved TRAIN depth missing/outside domain')
        maps.append(ContinuousMapInverse(PeriodicSurfaceMap(xyz,np.column_stack((fields[idx],depth))),scale))
        counts.append(len(idx))
    return maps,scale,counts


def anonymous_query(query_id,field,maps):
    target=np.asarray(field,float)
    if target.shape!=(51,) or not np.isfinite(target).all():raise ValueError('Exactly51 finite Hall components required')
    answer=infer_unknown_condition(maps,target)
    if answer['true_condition_given']:raise RuntimeError('Oracle force cannot enter initialization')
    q=np.asarray(answer['surface_xyz_mm'])
    return {'query_id':str(query_id),'initial_surface_xyz_mm':q.tolist(),
        'outward_normal':normals(q[None])[0].tolist(),
        'initial_condition_index_from_field':answer['selected_discrete_condition'],
        'initializer_weighted_squared_residual':answer['squared_weighted_residual'],
        'true_position_given_to_initializer':False,'true_condition_given_to_initializer':False,
        'target_reference_xyz_in_query_recipe':False}
