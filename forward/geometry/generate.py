"""Generate one locally refined full-device quadratic mesh from the supplied CAD."""
import argparse
from pathlib import Path
import hashlib,json,os
import numpy as np
from mesh_generator import main as generate

SRC=Path(__file__).resolve().parent
BASE=SRC.parent.parent
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--site')
    group.add_argument('--xyz',type=float,nargs=3)
    p.add_argument('--size',type=float,default=.30)
    p.add_argument('--workers',type=int,default=1)
    opts=p.parse_args()
    if opts.site:
        ix=json.loads((BASE/'data/finite_state_index.json').read_text())
        rec,=[d for d in ix if opts.site in d['sites']]
        with np.load(BASE/'data'/(rec['split']+'.npz')) as z:
            q=z['surface_mm'][z['site']==opts.site][0]
    else:q=np.array(opts.xyz)
    n=q-[0.,0.,min(100.,q[2])]
    if q[2]<0 or not np.isclose(np.linalg.norm(n),20,rtol=0,atol=1e-6):
        p.error('Expected a surface point on the radius-20 cylinder or hemispherical cap')
    geom=SRC/'body.brep'
    origins=BASE/'data/geometry.npz'
    cpus=sorted(os.sched_getaffinity(0))[:opts.workers]
    if not 1<=opts.workers<=8 or not .1<=opts.size<=1:p.error('Invalid worker count or local size')
    dst=opts.output.resolve()
    dst.mkdir(parents=True,exist_ok=False)
    plan=dict(cpus=cpus,geometry_brep=str(geom),geometry_brep_sha256=sha(geom),
              inputs=dict(mesh=str(origins)),input_sha256=dict(mesh=sha(origins)),
              contact_centers_mm=[q.tolist()],levels=[['grid',opts.size]],
              center=dict(xyz_mm=q.tolist(),outward_normal=(n/20.).tolist()),
              mesh_census_max_cells=900000,mesh_census_max_DOF=2400000)
    (dst/'plan.json').write_text(json.dumps(plan,indent=2))
    generate(dst)
if __name__=='__main__':main()
