"""Static four-load study. Input is a field matrix, paired N16 readouts and the ADC protocol.
Windows in each block overlap and are never treated as independent sites.
"""
import numpy as np
from joint_receiver import incoming, measured
from readout_scenarios import Readout, analogue_equivalent_sigma, acquire_absolute_samples

BRANCHES={'ideal':1,'N16':32,'L32':32,'L64':8,'adaptive':32}

def restore(rest,protocol,obs,good):
    """Reconstruct the shared zero readings only. Never draw new loaded samples."""
    n=obs.shape[1]
    assert 0<n<=600 and obs.shape==(32,n,51) and good.shape==(32,n) and good.dtype==bool
    assert rest.shape==(17,3) and np.isfinite(rest).all() and np.isfinite(obs[good]).all()
    p=protocol
    assert p['sessions']==32 and p['polarization_T']==1.
    adc=Readout(tuple(p['quantum_uT']),1.,p['analog_onset_uT'])
    sd=analogue_equivalent_sigma(p['transferred_axis_sigma_uT'],p['legacy_quantum_uT'])
    base=np.empty((32,1,51))
    for j in range(32):
        rng=np.random.default_rng(np.random.SeedSequence([20261212,16,j]))
        z,ok=acquire_absolute_samples(rest+sd*rng.normal(size=(16,17,3)),adc)
        assert ok or not good[j].any()
        base[j,0]=z.reshape(-1) if ok and good[j].any() else np.nan
    absolute=np.where(good[...,None],obs+base,np.nan)
    return base,absolute

def fixed(model,fields,ratio):
    m,n,c=fields.shape
    assert c==51
    flat=fields.reshape(-1,51)
    ix=np.flatnonzero(measured(flat))
    out={k:np.full((m*n,*shape),np.nan) for k,shape in
         [('surface',(3,)),('depth',()),('indented',(3,)),('condition',())]}
    for start in range(0,len(ix),64):
        ids=ix[start:start+64]
        a=model.direct(flat[ids],ratio)
        for k,v in out.items():
            assert v[ids].shape==a[k].shape and np.isfinite(a[k]).all()
            v[ids]=a[k]
    return {k:v.reshape((m,n)+v.shape[1:]) for k,v in out.items()}

def windows(model,sd,cutoff,base,absolute):
    """The estimator sees only each initial reading, its own zero history, and requested extensions."""
    n=absolute.shape[1]
    assert absolute.shape==(32,n,51) and base.shape==(32,1,51)
    out={}
    for j in range(32):
        calls=[]
        def more(ids):
            calls.extend(ids.tolist())
            return absolute[4*(j//4)+(j+np.arange(1,4))%4,ids[:,None]]
        zero=np.broadcast_to(base.reshape(2,16,51)[j//16],(n,16,51))
        a=incoming(zero,absolute[j],np.full(n,j%16),more,model,sd,cutoff)
        assert calls==np.flatnonzero(a['triggered']).tolist()
        for key,v in a.items():out.setdefault(key,[]).append(v)
    return {k:np.stack(v) for k,v in out.items()}

def evaluate(model,sd,cutoff,clean,obs,good,base,absolute,save):
    n=len(clean)
    assert clean.shape==(n,51) and obs.shape==(32,n,51)
    assert np.array_equal(np.isfinite(absolute).all(-1),good)
    assert np.allclose((absolute-base)[good],obs[good],rtol=1.e-13,atol=1.e-10)
    # Write the adaptive outputs first. No choice can use later fixed-window outputs.
    save('adaptive',windows(model,sd,cutoff,base,absolute))
    u=absolute-base.reshape(2,16,1,51).mean(1).repeat(16,axis=0)
    u[~measured(u)]=np.nan
    nxt=4*(np.arange(32)//4)+(np.arange(32)+1)%4
    save('ideal',fixed(model,clean[None],0.))
    save('N16',fixed(model,np.where(good[...,None],obs,np.nan),1.))
    save('L32',fixed(model,.5*(u+u[nxt]),9/32))
    save('L64',fixed(model,u.reshape(8,4,n,51).mean(1),5/32))

