"""Reproduce the finite-cylinder field verification from prescribed rigid poses."""
from pathlib import Path
import argparse, json, sys, hashlib, csv, os, math, time
ROOT = Path(__file__).resolve().parent
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import scipy

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compare(a, b):
    require(a.shape == b.shape == (51,) and np.isfinite([a, b]).all(), 'Expected finite 51-vectors')
    d = abs(a-b)
    scale = np.linalg.norm(b)
    require(scale > 0, 'Zero reference field')
    relative = float(np.linalg.norm(d) / scale)
    ratio = float(max(d / (1e-8 + 1e-4*np.maximum(abs(a),abs(b)))))
    return dict(relative_l2=relative, max_abs_uT_per_T=float(d.max()),
                component_ratio=ratio, passed=bool(relative <= 1e-8 and ratio <= 1))

def load_inputs():
    m = json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))
    require(m['schema']=='bonded-magnetic-check-1' and m['states']==20, 'Unrecognized component')
    expected = {'reproduce.py','poses.npz','reference.npz','states.csv','magnetic_core.py',
                'legacy_core.py','poles.py','requirements.txt','expected.csv'}
    require(set(m['files'])==expected, 'Manifest coverage')
    for name, pin in m['files'].items():
        p = ROOT/name
        require(not p.is_symlink() and sha(p)==pin, 'Changed input '+name)
    with (ROOT/'states.csv').open(encoding='utf8', newline='') as h:
        rows = list(csv.DictReader(h))
    wanted = {(s,f,w) for s in ('middle_sidewall','lower_sidewall','seam_sidewall','seam_cap','cap_interior')
              for f,w in ((.1,.5),(.4,1.5),(1.,3.),(3.,3.))}
    require(len(rows)==20 and {(r['region'],float(r['force_N']),float(r['sigma_mm'])) for r in rows}==wanted, 'Cohort')
    with np.load(ROOT/'poses.npz', allow_pickle=False) as z:
        state = {k:z[k] for k in z.files}
    with np.load(ROOT/'reference.npz', allow_pickle=False) as z:
        saved = {k:z[k] for k in z.files}
    for k,shape in dict(centres=(21,155,3),frames=(21,155,3,3),locations=(17,3),axes=(17,3,3),polarity=(155,)).items():
        require(state[k].shape==shape and np.isfinite(state[k]).all(), k)
    for k in ('axes','frames'):
        a = state[k]
        require(np.max(abs(a.swapaxes(-2,-1) @ a - np.eye(3))) < 1e-9 and np.min(np.linalg.det(a))>.999999999, k)
    require(set(state['polarity'])=={-1,1}, 'Polarity')
    require(all(r['pose_index']==str(i+1) for i,r in enumerate(rows)), 'Pose order')
    require(all(saved[k].shape==(20,51) for k in ('order48','order96','low','high')), 'Field dimensions')
    return rows, state, saved

def evaluate(rows, state, ref, mode):
    sys.path.insert(0,str(ROOT))
    import magnetic_core as mc
    import poles
    output = {k:[] for k in ('order48','order96','low','high')}
    counts = dict(elliptic=0,disc=0,analytic_axis_points=0)
    if mode=='saved':
        return ref, counts, None
    nodes = [poles.disc_nodes(*size) for size in [(32,128),(64,256)]]
    axial_error = None
    if mode=='full':
        z = np.array([-10.,-5.,-2.5,2.5,5.,10.])
        points = np.c_[0*z,0*z,z]
        u = lambda x: x/np.hypot(x,2.5)
        exact = np.c_[0*z,0*z,5e5*(u(z+.5)-u(z-.5))]
        axial_error = max(float(abs(poles.disc_field(points,a)-exact).max()) for a in nodes)
        require(axial_error < 1e-8, 'Axial reference')
        counts['analytic_axis_points'] = len(z)
    sensors, axes, signs = state['locations'], state['axes'], state['polarity']
    initial = {}
    for i,(c,f) in enumerate(zip(state['centres'],state['frames'],strict=True)):
        for name,order in [('order48',48),('order96',96)]:
            b = mc.contributions(c,f,sensors,order=order)
            counts['elliptic'] += 1
            if i==0:
                initial[name]=b
            else:
                world = np.einsum('m,msi->si',signs,b-initial[name])
                output[name].append(np.einsum('sij,si->sj',axes,world).ravel())
        if mode=='full':
            for name,rule in zip(('low','high'),nodes,strict=True):
                b,clearance = poles.independent_world(c,f,sensors,signs,rule)
                counts['disc'] += 1
                require(clearance>0, 'Observation point inside a magnet')
                local = np.einsum('si,sij->sj',b,axes).ravel()
                if i==0:
                    initial[name]=local
                else:
                    output[name].append(local-initial[name])
    for key in output:
        output[key] = np.array(output[key]) if output[key] else ref[key]
    return output,counts,axial_error

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['full','saved','elliptic'],default='full')
    parser.add_argument('--output',type=Path,required=True,help='New output directory, outside the package.')
    args=parser.parse_args()
    start=time.monotonic()
    cpu=time.process_time()
    target=args.output.resolve()
    require(not target.is_relative_to(ROOT), 'Use a result directory outside the input package')
    rows,state,ref=load_inputs()
    target.mkdir(exist_ok=False,parents=True)
    values,counts,axis=evaluate(rows,state,ref,args.mode)
    results=[]
    for i,x in enumerate(rows):
        for label,key1,key2 in [('production_order','order48','order96'),('disc_refinement','low','high'),('elliptic_vs_disc','order96','high')]:
            m=compare(values[key1][i],values[key2][i])
            if label=='production_order':
                # The original production rule is a mixed component test only.
                m['passed']=m['component_ratio']<=1
            results.append(dict(**x,comparison=label,**m))
        fresh={'full':('low','high','order48','order96'),'elliptic':('order48','order96'),'saved':()}[args.mode]
        for key in fresh:
            results.append(dict(**x,comparison='replay_'+key,**compare(values[key][i],ref[key][i])))
    with (target/'comparison.csv').open('x',encoding='utf8',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    np.savez_compressed(target/'signed_fields.npz',**values)
    summary={}
    for label in sorted({r['comparison'] for r in results}):
        group=[r for r in results if r['comparison']==label]
        summary[label]=dict(passed=sum(r['passed'] for r in group),total=len(group),
                            **{k:max(r[k] for r in group) for k in ('relative_l2','max_abs_uT_per_T','component_ratio')})
    report=dict(mode=args.mode,counts=counts,states=len(rows),summary=summary,axis_max_abs=axis,
                all_passed=all(r['passed'] for r in results),wall_s=time.monotonic()-start,
                cpu_s=time.process_time()-cpu,python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                manifest_sha256=sha(ROOT/'manifest.json'),
                files={name:sha(target/name) for name in ['comparison.csv','signed_fields.npz']})
    (target/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report,allow_nan=False))
    if not report['all_passed']:
        sys.exit(1)
if __name__=='__main__':
    main()
