"""Batch evaluation of independent static contacts after range checking and ADC.
No state labels or geometry per observation. A missing/invalid block must contain NaN.
All outputs retain their row even if detection fails or coordinates are unavailable.
"""
import numpy as np
from contact_presence import statistic,detect

def measured(x):
    return np.isfinite(x).all(-1) & (np.linalg.norm(x,axis=-1)>0)

def receive(receiver,sigma,cutoff,zero,first,index,more):
    """A zero row contains sixteen 16-read unloaded means. Index selects the matched group.
    The callback takes only the selected row numbers and returns three 16-read blocks in order.
    It is called once at most. Requested counts do not imply complete digitization.
    """
    if not np.isfinite(cutoff) or cutoff<=0:raise ValueError("Invalid contact threshold")
    start=np.asarray(first,float)
    if start.ndim!=2 or start.shape[1]!=51 or not 1<=len(start)<=64:
        raise ValueError('Expected 1 to 64 rows of 51 measurements')
    n=len(start)
    z=np.asarray(zero,float)
    idx=np.asarray(index)
    if z.shape!=(n,16,51) or idx.shape!=(n,) or idx.dtype.kind not in 'iu' or np.any((idx<0)|(idx>=16)):
        raise ValueError('Missing baseline or out of bounds index')
    sd=np.asarray(sigma,float)
    if sd.shape!=(3,) or not np.isfinite(sd).all() or not (sd>0).all() or not np.allclose(sd*sd/8,receiver.v,atol=1e-12,rtol=0):
        raise ValueError('Detector and receiver noise scales disagree')
    z=np.where(np.isfinite(z),z,np.nan)
    start=np.where(np.isfinite(start),start,np.nan)
    base=z.mean(1)
    short=z.reshape(n,4,4,51).mean(2)[np.arange(n),idx//4]
    x=start-short
    v=start-base
    first_ok=np.isfinite(start).all(1)
    idle_ok=np.isfinite(z).all((1,2))
    ok=first_ok & idle_ok & measured(v)
    risk_ok=first_ok & idle_ok & measured(x)
    def blank(*shape):return np.full((n,*shape),np.nan)
    r=blank();t16=blank();t64=blank()
    if risk_ok.any():
        receiver.initial['noise2']=receiver.v*(5/8)
        prelim=receiver.initial['predict'](x[risk_ok])[0]
        r[risk_ok]=receiver.risk(x[risk_ok],prelim,receiver.initial)
        assert np.isfinite(r[risk_ok]).all()
    if ok.any():t16[ok]=statistic(v[ok],sd,16)
    ask=r>2.
    rows=np.flatnonzero(ask)
    late=np.zeros(n,bool)
    complete=np.zeros(n,bool)
    requested=np.where(ask,64,16)
    received=first_ok.astype(int)*16
    used=np.zeros(n,int);choice=np.full(n,-1,int)
    surface=blank(3);depth=blank();indented=blank(3);condition=np.full(n,-1,int)
    def put(ix,values,dose,branch):
        surface[ix]=values['surface'];depth[ix]=np.asarray(values['depth']).reshape(-1)
        indented[ix]=values['indented'];condition[ix]=values['condition']
        used[ix]=dose;choice[ix]=branch
    if len(rows):
        extra=np.asarray(more(rows.copy()),float)
        if extra.shape!=(len(rows),3,51):raise ValueError('Invalid extension dimensions')
        extra=np.where(np.isfinite(extra),extra,np.nan)
        received[rows]+=16*np.isfinite(extra).all(2).sum(1)
        obs=np.concatenate((start[rows,None,:],extra),axis=1)-base[rows,None,:]
        usable=ok[rows]&measured(obs).all(1)
        ix=rows[usable];bundle=obs[usable]
        if len(ix):
            full=bundle.mean(1)
            halves=bundle.reshape(len(ix),2,2,51).mean(2)
            t64[ix]=statistic(full,sd,64);late[ix]=True
            valid=measured(full)&measured(halves).all(1)
            take=ix[valid];u=full[valid];pair=halves[valid]
            if len(take):
                candidates=np.stack([receiver._surface(u,5/32),receiver._surface(pair[:,0],9/32),receiver._surface(pair[:,1],9/32)],axis=1)
                which=np.linalg.norm(candidates[:,:,None,:]-candidates[:,None,:,:],axis=-1).sum(2).argmin(1)
                for j,arr in enumerate([u,pair[:,0],pair[:,1]]):
                    mask=which==j
                    if mask.any():
                        result=receiver._finish(arr[mask],candidates[mask,j],5/32 if j==0 else 9/32)
                        put(take[mask],result,64 if j==0 else 32,j)
    accept=ok & ~ask & risk_ok
    if accept.any():put(accept,receiver.direct(v[accept],17/32),16,0)
    # Preserve initial positives even if the additional measurements failed.
    available=ok & ((t16>cutoff)|(~ask & risk_ok)|late)
    positive=detect(t16,t64,late,available,cutoff)
    complete[:]=np.isfinite(surface).all(1)&np.isfinite(depth)&np.isfinite(indented).all(1)
    assert np.array_equal(complete,used>0) and np.all(received<=requested)
    assert not (positive & ~available).any()
    return dict(surface=surface,depth=depth,indented=indented,condition=condition,risk=r,initial_ok=ok,risk_ok=risk_ok,
                triggered=ask,used=used,choice=choice,requested=requested,received=received,
                t16=t16,t64=t64,available=available,detected=positive,localized=complete)

def incoming(zero,first,index,more,model,sd,cutoff):
    """Split a batch into bounded chunks, preserving global row numbers for the callback."""
    n=len(first)
    if not n or len(zero)!=n or len(index)!=n:raise ValueError('Input row counts differ')
    chunks=[]
    for i in range(0,n,64):
        sl=slice(i,i+64)
        chunks.append(receive(model,sd,cutoff,zero[sl],first[sl],index[sl],lambda ids:more(i+ids)))
    return {k:np.concatenate([row[k] for row in chunks]) for k in chunks[0]}

