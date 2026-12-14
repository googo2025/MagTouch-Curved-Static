"""Simulate the ADC sessions from absolute fields and check fixed and adaptive outputs."""
from pathlib import Path
import json,argparse
import numpy as np
from readout_scenarios import Readout, analogue_equivalent_sigma, conditional_acquisition
from receiver import ROOT,values,load
from static_windows import restore,evaluate
from run import compare

def regenerate():
    cfg=json.loads((ROOT/'data/readout.json').read_text())
    rest=values(ROOT/'data/geometry.npz')['baseline_uT_per_T']
    fields=values(ROOT/'data/test.npz')['field96']
    adc=Readout(tuple(cfg['quantum_uT']),cfg['polarization_T'],cfg['analog_onset_uT'])
    sigma=analogue_equivalent_sigma(cfg['transferred_axis_sigma_uT'],cfg['legacy_quantum_uT'])
    n=16
    observed=[]
    for session in range(cfg['sessions']):
        rng=np.random.default_rng(np.random.SeedSequence([20261212,n,session]))
        zb=rng.normal(size=(n,17,3))
        zl=rng.normal(size=(n,len(fields),17,3))
        observed.append(conditional_acquisition(rest,fields,sigma,zb,zl,adc))
    obs,valid=map(np.stack,zip(*observed))
    compare(dict(differential_uT=obs,valid=valid),values(ROOT/'data/readout.npz'),'sessions')
    b,a=restore(rest,cfg,obs,valid)
    print('Verified simulated acquisition windows',valid.size,flush=True)
    return fields,obs,valid,b,a

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predict',action='store_true')
    args=p.parse_args()
    arrays=regenerate()
    if args.predict:
        def check(name,out):
            compare(out,values(ROOT/'results'/(name+'.npz')),name)
            print('Verified',name,out['depth'].size,flush=True)
        evaluate(*load(),*arrays,check)
