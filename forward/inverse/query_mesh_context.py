"""Unchanged mixed physics on one qualified Hall-initialized candidate mesh."""
import runpy
import sys
import ngsolve as ng
import numpy as np
from scipy.sparse import load_npz
import grid_audit_core as core


def prepare_query_context(project, physics, options):
    folder=physics['folder']
    record={'candidate_xyz_mm':physics['center']['xyz_mm']}
    if core.read(folder/'plan.json')['center']['xyz_mm']!=record['candidate_xyz_mm']:
        raise ValueError('Mesh and initial estimate differ')
    basis=core.read(folder/'grid/basis.json')
    paths={n:folder/'grid'/(n+'.npz') for n in ('mesh','transfer','fixed_nodes')}
    contact=project/'native'
    sys.path.insert(0,str(contact))
    direct=runpy.run_path(str(contact/'solve.py'))
    data=direct['load_quadratic_archive'](paths['mesh'])
    mesh,_,basal=direct['build_netgen'](data,np.asarray(record['candidate_xyz_mm']),4)
    with np.load(paths['fixed_nodes'],allow_pickle=False) as a:fixed=a['fixed_scalar_nodes'].copy()
    if len(fixed)!=basis['bonded_support']['fixed_scalar_nodes'] or np.setdiff1d(basal,fixed).size:
        raise RuntimeError('Candidate mesh lost full inner/basal bond')
    space=direct['mixed_space'](mesh);pressure=space.components[3]
    maps=np.fromiter((pressure.GetDofNrs(ng.NodeId(ng.VERTEX,i))[0] for i in range(mesh.nv)),dtype=np.int64)
    model=direct['RigidReduction'](data,load_npz(paths['transfer']),fixed,maps,pressure.ndof)
    mixed=ng.GridFunction(space);material=physics['adopted_material'];domain=mesh.Materials('silicone')
    form=direct['elastic_form'](space,material['young_MPa'],material['poisson'],domain)
    vector=mixed.vec.CreateVector()
    volume={order:float(ng.Integrate(1,mesh,definedon=domain,order=order)) for order in options['integration_orders']}
    points=mesh.MapToAllElements(ng.IntegrationRule(ng.TET,4),domain)
    return direct,mesh,data,model,mixed,form,vector,domain,volume,points
