"""Train the separate fixed-width transfer controls on 200 of 250 training sites."""
import math,numpy as np
from pathlib import Path
STEPS=1500
def check(c,msg):
    if not c:raise RuntimeError(msg)

def forward(x,p):
    h=np.tanh(x@p[0]+p[1]);z=np.tanh(h@p[2]+p[3])
    return h,z,z@p[4]+p[5]

def fit(x,y,offset,scale,steps,seed):
    rng=np.random.default_rng(seed)
    p=[]
    for i,j in ((x.shape[1],64),(64,64),(64,y.shape[1])):
        p.extend([rng.normal(0.,math.sqrt(2/(i+j)),(i,j)),np.zeros(j)])
    m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p]
    target=(y-offset)/scale
    trace=[]
    for step in range(1,steps+1):
        h,z,out=forward(x,p);e=out-target
        if step in (1,50,250,500,1000,steps):trace.append([step,float(np.mean(e*e))])
        rate=.003*(.55+.45*math.cos(math.pi*max(0.,2*step/steps-1)))
        g=2*e/e.size;gz=(g@p[4].T)*(1-z*z);gh=(gz@p[2].T)*(1-h*h)
        grads=[x.T@gh,gh.sum(0),h.T@gz,gz.sum(0),z.T@g,g.sum(0)]
        for k,grad in enumerate(grads):
            m[k]*=.9;m[k]+=.1*grad;v[k]*=.999;v[k]+=.001*grad*grad
            p[k]-=rate*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    check(all(np.isfinite(a).all() for a in p),'Nonfinite parameters')
    return p,trace
def features(data,name):
 if name=='raw':return data
 unit=data/np.linalg.norm(data,axis=1,keepdims=True)
 if name=='unit':return unit
 assert name=='combined'
 l=np.log(np.maximum(np.linalg.norm(unit.reshape(-1,17,3),axis=2),1e-8))
 return np.column_stack([l-l.mean(1,keepdims=True),unit*2])

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    dest=p.parse_args().output
    dest.mkdir(exist_ok=False,parents=True)
    root=Path(__file__).resolve().parents[1]
    with np.load(root/'benchmarks/transfer/subset.npz') as z:
        b,q,qi=z['b'],z['q'],z['equivalent']
    assert b.shape==(1000,51) and len(np.unique(q,axis=0))==250
    for seed in [20261211,20261212,20261213]:
        for j in range(2):
            ix=np.arange(2+j,800,4)
            for m in ('raw','unit','combined'):
                x=features(b[ix],m)
                mu=x.mean(0)
                sd=x.std(0)
                sd=np.maximum(sd,sd.max()*1.e-6)
                offset=np.array([0.,0.,60.])
                scale=np.array([20.,20.,60.])
                for t in ('surface','indented'):
                    y=(q if t=='surface' else qi)[ix]
                    params,trace=fit((x-mu)/sd,y,offset,scale,STEPS,seed)
                    tag=f'{m}{j}_{t}_{seed}.npz'
                    np.savez(dest/tag,*params,mu=mu,sd=sd,offset=offset,scale=scale,fit_ix=ix)
                    print(tag,trace[-1],flush=True)
if __name__=='__main__':main()
