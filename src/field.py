"""Reintegrate signed local XYZ from rigid poses at both quadrature orders."""
import argparse, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'forward/native'))
from magnetic_core import contributions

def magnetic_field(g,centers,frames,order):
    c=contributions(centers,frames,g['sensors_mm'],order)
    return np.einsum('msi,m,sij->sj',c,g['polarities'],g['sensor_frames'])

def verify(split, workers, limit):
    with np.load(ROOT/'data/geometry.npz') as a:
        g=dict(a)
    with np.load(ROOT/'data/motion'/(split+'.npz')) as a:
        pose=dict(a)
    with np.load(ROOT/'data'/(split+'.npz')) as a:
        data=dict(a)
    np.testing.assert_array_equal(data['ids'],pose['ids'])
    count=len(data['ids']) if not limit else min(len(data['ids']),limit)
    for order in (48,96):
        rest=magnetic_field(g,g['centers_mm'],g['frames'],order)
        if order==96:
            np.testing.assert_allclose(rest,g['baseline_uT_per_T'],atol=1e-8,rtol=0)
        def evaluate(i):
            m=magnetic_field(g,pose['centers_mm'][i],pose['frames'][i],order)
            return (m-rest).ravel()
        with ThreadPoolExecutor(workers) as pool:
            field=np.array(list(pool.map(evaluate,range(count))))
        ref=data['field'+str(order)][:count]
        print(split,order,count,'max absolute difference (uT/T)',np.max(np.abs(field-ref)),flush=True)
        np.testing.assert_allclose(field,ref,rtol=0,atol=1e-7)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--limit',type=int)
    p.add_argument('--split',choices=['training','development','test','all'],default='test')
    a=p.parse_args()
    if a.limit is not None and a.limit<1:
        p.error('positive limit required')
    for s in (['test','development','training'] if a.split=='all' else [a.split]):
        verify(s,a.workers,a.limit)
