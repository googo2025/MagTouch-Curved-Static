"""Regenerate five sensor scenarios, including the conditional N16 baseline diagnostic."""
import argparse,json
import numpy as np
from receiver import ROOT,values
from neural import predict
from readout_scenarios import (Readout,analogue_equivalent_sigma,quantized_difference,
    legacy_difference_jitter,conditional_acquisition)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--networks',action='store_true')
    args=p.parse_args()
    m=json.loads((ROOT/'data/readout.json').read_text())
    g=values(ROOT/'data/geometry.npz')
    b=values(ROOT/'data/test.npz')['field96']
    rest=g['baseline_uT_per_T']
    reader=Readout(tuple(m['quantum_uT']),m['polarization_T'],m['analog_onset_uT'])
    raw=m['transferred_axis_sigma_uT']
    sd=analogue_equivalent_sigma(raw,m['legacy_quantum_uT'])
    quant,ok=quantized_difference(rest,b,reader)
    control=json.loads((ROOT/'models/selection.json').read_text())
    for f in sorted((ROOT/'benchmarks/acquisition').glob('*.npz')):
        ref=values(f)
        name=f.stem
        for j in range(1 if name=='quantization_only' else m['sessions']):
            if name=='quantization_only':
                y,mask=quant,ok
            elif name=='legacy_difference_once':
                rng=np.random.default_rng(np.random.SeedSequence([20261213,j]))
                y=legacy_difference_jitter(b,raw,rng.normal(size=b.shape),reader)
                mask=ok
            else:
                n=1 if name=='conditional_acquisition_N1' else 16
                rng=np.random.default_rng(np.random.SeedSequence([20261212,n,j]))
                y,mask=conditional_acquisition(rest,b,sd,rng.normal(size=(n,17,3)),
                    rng.normal(size=(n,len(b),17,3)),reader,exact_baseline=name=='conditional_N16_exact_baseline_diagnostic')
            np.testing.assert_array_equal(mask,ref['range_valid'][j])
            np.testing.assert_allclose(y,ref['input_fields_uT_per_T'][j],rtol=1e-11,atol=1e-9)
            if args.networks:
                for t,c in control.items():
                    for seed in range(20261211,20261214):
                        model=ROOT/'models/networks'/f"{t}__{c['architecture']}_{c['preprocessing']}_{seed}.npz"
                        expected=ref[f'{t}_{seed}_prediction'][j]
                        use=mask&np.isfinite(expected).all(-1)
                        np.testing.assert_allclose(predict(model,y[use],m['context_sha256']),expected[use],atol=1e-8,rtol=0)
        print('Verified',name,j+1,'sessions',flush=True)
if __name__=='__main__':main()
