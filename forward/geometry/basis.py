"""Construct the nodal transfer and the bonded constraint mask for a generated mesh."""
from pathlib import Path
import sys,json,runpy,os,argparse
import numpy as np
import ngsolve as ng
from scipy.sparse import save_npz
from transfer import nodal_to_h1
from bonded_mesh_dofs import bonded_nodes

def prepare(dst):
    native=Path(__file__).resolve().parents[1]/'native'
    sys.path.insert(0,str(native))
    direct=runpy.run_path(str(native/'solve.py'))
    plan=json.loads((dst/'plan.json').read_text())
    center=plan['center']['xyz_mm']
    raw=dst/'grid'
    data=direct['load_quadratic_archive'](raw/'mesh.npz')
    mesh,_,basal=direct['build_netgen'](data,center,4.)
    space=ng.H1(mesh,order=2)
    T=nodal_to_h1(mesh,data['tetrahedra'],data['scalar_P2_element_dofs'],len(data['nodes_mm']),space)
    v=ng.GridFunction(space)
    errors=[]
    for i,x in enumerate((ng.x,ng.y,ng.z)):
        v.Set(x)
        errors.append(float(np.max(np.abs(v.vec.FV().NumPy()-T@data['nodes_mm'][:,i]))))
    fixed,support=bonded_nodes(direct['build_netgen'].__globals__,data,center)
    if max(errors)>1e-7 or np.setdiff1d(basal,fixed).size:
        raise RuntimeError('Invalid basis transform or incomplete clamp')
    save_npz(raw/'transfer.npz',T)
    np.savez_compressed(raw/'fixed_nodes.npz',fixed_scalar_nodes=fixed)
    (raw/'basis.json').write_text(json.dumps(dict(coordinate_error_mm=errors,bonded_support=support),indent=2))
    print(mesh.ne,len(fixed),max(errors))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    ng.SetNumThreads(1)
    prepare(p.parse_args().folder)
