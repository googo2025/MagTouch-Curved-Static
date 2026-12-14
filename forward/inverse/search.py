"""Run a bounded nonlinear search from a Hall-only initial estimate."""
from pathlib import Path
import os,sys,gc,json,argparse,subprocess
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FORWARD=ROOT/'forward'
sys.path[:0]=[str(FORWARD/'native'),str(ROOT/'src')]
from intrinsic_surface import chart_from_xyz
from physical_inverse_search import solve_local_inverse
from physical_inverse_oracle import NonlinearOracle
from grid_audit_core import read,write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query',type=int,choices=range(1,21))
    p.add_argument('output',type=Path)
    p.add_argument('--mesh-python',default=sys.executable)
    p.add_argument('--workers',type=int,choices=range(1,9),default=2)
    p.add_argument('--mkl-library',default='libmkl_rt.so.2')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    folder=args.output.resolve()
    folder.mkdir(exist_ok=False,parents=True)
    cpus=sorted(os.sched_getaffinity(0))[:args.workers]
    os.sched_setaffinity(0,cpus)
    os.environ['MAGTOUCH_MKL_LIBRARY']=args.mkl_library
    inputs=ROOT/'benchmarks/physical'
    query_id=f'TEST_inverse_{args.query:03d}'
    rec,=[r for r in read(inputs/'starts.json') if r['query_id']==query_id]
    if any(rec[k] for k in ['true_position_given_to_initializer','true_condition_given_to_initializer','target_reference_xyz_in_query_recipe']):
        raise ValueError('Invalid prior')
    q=rec['initial_surface_xyz_mm']
    initial=chart_from_xyz(q)
    with np.load(inputs/'signals.npz') as saved:
        target=saved[query_id+'_target'].copy()
        scale=saved[query_id+'_TRAIN_scale'].copy()
    m=read(FORWARD/'forward_manifest.json')
    law=FORWARD/'native/mixed_form.py'
    physics=dict(center=dict(xyz_mm=q),mesh_pair_report_sha256=None,native_energy_source='native/mixed_form.py',
                 native_energy_source_sha256=sha(law),adopted_material=m['material'],
                 maximum_force_balance_relative=m['maximum_force_balance_relative'])
    def context(level,h):
        out=folder/(level+'_mesh')
        subprocess.run([args.mesh_python,'-B',FORWARD/'geometry/generate.py',out,'--xyz',*map(str,q),
                        '--size',str(h),'--workers',str(len(cpus))],check=True)
        subprocess.run([sys.executable,'-B',FORWARD/'geometry/basis.py',out],check=True)
        return dict(physics,folder=out)
    def status(stage,**kw):
        print(stage,kw,flush=True)
    coarse=context('coarse',.30)
    if args.prepare_only:return
    oracle=NonlinearOracle(FORWARD,coarse,cpus,folder/'coarse',initial,status,
                           maximum_evaluations=12,maximum_gradients=3,maximum_magnetic_calls=110)
    try:
        result=solve_local_inverse(target,initial,scale,oracle,[(.1,.5),(.4,1.5),(1.,3.),(3.,3.)])
        write(folder/'search_result.json',result)
        best=result['prediction']
        if best is None:return
        old=next(v for v in oracle.warm if v['evaluation']==best['physical_evaluation'])['field'].copy()
    finally:
        oracle.close()
    del oracle
    gc.collect()
    fine=context('fine',.15)
    oracle=NonlinearOracle(FORWARD,fine,cpus,folder/'fine',initial,status,
                           maximum_evaluations=2,maximum_gradients=0,maximum_magnetic_calls=6)
    try:
        q1=np.asarray(best['chart_mm'])
        load=best['force_N'],best['sigma_mm']
        if load==(3.,3.):oracle.evaluate(q1,(1.,3.))
        value=oracle.evaluate(q1,load)
        np.savez(folder/'refinement.npz',coarse=old,fine=value['field'],target=target,scale=scale)
    finally:
        oracle.close()
if __name__=='__main__':main()
