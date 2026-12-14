"""Run a contact query or replay the released evaluation without labels as model inputs."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from receiver import load, values, ROOT
from static_windows import fixed, restore, windows
from neural import predict

def compare(actual, expected, label):
    if set(actual) != set(expected):
        raise ValueError(label+' key mismatch')
    for k in sorted(actual):
        a,b=actual[k],expected[k]
        if a.shape!=b.shape:
            raise ValueError(label+' shape mismatch in '+k)
        if a.dtype.kind in 'bui':
            np.testing.assert_array_equal(a,b,err_msg=label+' '+k)
        else:
            np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-9,equal_nan=True,err_msg=label+' '+k)

def regressions(x):
    predictions=values(ROOT/'results/comparisons.npz')
    np.testing.assert_array_equal(x,predictions['TEST_direct_fields'])
    ctx=json.loads((ROOT/'data/readout.json').read_text())['context_sha256']
    count=0
    for f in sorted((ROOT/'models/networks').glob('*.npz')):
        with np.load(f,allow_pickle=False) as m:
            info=json.loads(str(m['model_metadata_json']))
        key='ablation_'+'__'.join(str(info[k]) for k in ['target_family','architecture','preprocessing','seed'])+'_prediction'
        np.testing.assert_allclose(predict(f,x,ctx),predictions[key],atol=1e-10,rtol=0)
        count+=1
    assert count==48
    print('Neural control predictions checked',count*len(x),flush=True)

def replay(full=False, folder=None):
    data=values(ROOT/'data/test.npz')
    x=data['field96']
    assert x.shape==(600,51)
    regressions(x)
    model,sd,threshold=load(folder) if folder else load()
    y=fixed(model,x[None],0.)
    compare(y,values(ROOT/'results/ideal.npz'),'ideal')
    err=np.linalg.norm(y['surface'][0]-data['surface_mm'],axis=1)
    print('Ideal, 600 states. Mean surface error (mm)',err.mean(),flush=True)
    if full:
        adc=json.loads((ROOT/'data/readout.json').read_text())
        obs=values(ROOT/'data/readout.npz')
        rest=values(ROOT/'data/geometry.npz')['baseline_uT_per_T']
        baseline,readings=restore(rest,adc,obs['differential_uT'],obs['valid'])
        out=windows(model,sd,threshold,baseline,readings)
        compare(out,values(ROOT/'results/adaptive.npz'),'adaptive')
        m=out['detected']&out['localized']
        e=np.linalg.norm(out['surface']-data['surface_mm'],axis=-1)
        print('Adaptive replay. Planned, detected, joint below 2 mm, conditional mean (mm)',m.size,int(m.sum()),int((m&(e<2)).sum()),float(e[m].mean()),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Also rerun all 19,200 simulated adaptive readout windows')
    parser.add_argument('--inverse',type=Path,help='Directory produced by fit_inverse.py')
    parser.add_argument('--fields',type=Path,help='Finite Nx51 nonzero differential uT/T as NPY. Known contact, ideal field.')
    parser.add_argument('--output',type=Path,help='New NPZ for --fields')
    a=parser.parse_args()
    if a.fields:
        if not a.output or a.full:
            parser.error('Use --fields with --output only')
        x=np.load(a.fields,allow_pickle=False)
        if x.ndim!=2 or x.shape[1]!=51 or not x.shape[0] or not np.isfinite(x).all() or (np.linalg.norm(x,axis=-1)==0).any():
            parser.error('Expected nonzero rows, 51 signed channels, uT/T')
        rec=load(a.inverse)[0] if a.inverse else load()[0]
        ans=fixed(rec,x[None].astype(float),0.)
        with a.output.open('xb') as file:
            np.savez(file,**{k:v[0] for k,v in ans.items()})
    else:
        replay(a.full,a.inverse)
if __name__=='__main__':
    t=time.monotonic()
    main()
    print('Wall seconds',round(time.monotonic()-t,2))
