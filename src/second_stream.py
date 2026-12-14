"""Fresh conditional MLX observations. Development and original test streams are untouched."""
import numpy as np
from readout_scenarios import Readout, analogue_equivalent_sigma, acquire_absolute_samples
from static_metrics import compact

DOMAIN=(20261213,540,51)
def stream(tag,session,arm):
    if tag not in [1,2] or not 0<=session<32 or arm not in [0,1]:
        raise ValueError('Invalid experiment, session or channel')
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([*DOMAIN,tag,session,arm])))

def observations(rest,fields,cfg,synthetic=False):
    assert cfg['sessions']==32 and cfg['polarization_T']==1.
    assert rest.shape==(17,3) and np.isfinite(rest).all()
    n=len(fields)
    assert fields.shape==(n,51) and 0<n<=600 and np.isfinite(fields).all()
    adc=Readout(tuple(cfg['quantum_uT']),1.,cfg['analog_onset_uT'])
    sig=analogue_equivalent_sigma(cfg['transferred_axis_sigma_uT'],cfg['legacy_quantum_uT'])
    mu=rest+fields.reshape(n,17,3)
    base=np.full((32,1,51),np.nan)
    absolute=np.full((32,n,51),np.nan)
    good=np.zeros((32,n),bool)
    code=1 if synthetic else 2
    for j in range(32):
        zb=stream(code,j,0).standard_normal((16,17,3))
        zl=stream(code,j,1).standard_normal((16,n,17,3))
        z,ok=acquire_absolute_samples(rest+sig*zb,adc)
        l,m=acquire_absolute_samples(mu+sig*zl,adc)
        good[j]=m&ok
        if np.any(good[j]):
            base[j,0]=z.ravel()
            absolute[j,good[j]]=l[good[j]].reshape(-1,51)
    x=absolute-base
    assert np.array_equal(np.isfinite(x).all(-1),good)
    assert np.isnan(x[~good]).all()
    return base,absolute,x,good

if __name__=='__main__':
    import argparse,json
    from receiver import ROOT,values,load
    from static_windows import windows
    from run import compare
    p=argparse.ArgumentParser(description='Independent conditional random stream')
    p.add_argument('--predict',action='store_true')
    cfg=json.loads((ROOT/'data/readout.json').read_text())
    rest=values(ROOT/'data/geometry.npz')['baseline_uT_per_T']
    data=values(ROOT/'data/test.npz')
    base,absolute,fields,ok=observations(rest,data['field96'],cfg)
    v=values(ROOT/'benchmarks/repeat_noise/measurements.npz')
    compare(dict(base=base,absolute=absolute,input_fields=fields,range_valid=ok),
            {k:v[k]for k in ('base','absolute','input_fields','range_valid')},'second stream')
    print('Verified second stream',int(ok.sum()),'of',ok.size,flush=True)
    if p.parse_args().predict:
        compare(windows(*load(),base,absolute),values(ROOT/'results/second_noise.npz'),'repeat predictions')
        print('Verified second stream predictions',flush=True)
