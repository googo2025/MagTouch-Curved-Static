"""Contact-present diagnostic for fixed static receiver inputs. No location labels."""
import numpy as np
def statistic(diff,sd,n):
    """Whiten the 17 three-axis observations and sum two largest squared energies."""
    diff=np.asarray(diff,float);sd=np.asarray(sd,float)
    if not (diff.shape[-1]==51 and sd.shape==(3,) and np.isfinite(diff).all() and (sd>0).all() and n in (16,64)):
        raise ValueError('Expected complete 17 by 3 observation and axis noise scale')
    normalized=diff.reshape(*diff.shape[:-1],17,3)/(sd*np.sqrt(1/n+1/256))
    weights=(normalized*normalized).sum(-1)
    return np.partition(weights,-2,axis=-1)[...,-2:].sum(-1)

def detect(t16,t64,trigger,available,threshold):
    """A valid initial positive is retained. Later confirmation only on triggered acquisitions."""
    if not t16.shape==t64.shape==trigger.shape==available.shape:raise ValueError('Scope differs')
    if np.any(available&(~np.isfinite(t16)|(trigger&~np.isfinite(t64)))):raise ValueError('Missing active score')
    if not np.isfinite(threshold) or threshold<=0:raise ValueError('Unregistered cutoff')
    return available&((t16>threshold)|(trigger&(t64>threshold)))

def operating_point(cal16,cal64):
    scores=np.maximum(cal16,cal64)
    if scores.ndim!=1 or not np.isfinite(scores).all() or len(scores)!=19996:raise ValueError('Incomplete calibration')
    k=(99*(len(scores)+1)+99)//100
    return int(k),float(np.partition(scores,k-1)[k-1])

def simulate_null(rng,count,base,sigma,reader,read):
    """Each synthetic decision gets a fresh 256-reading baseline and 64 unloaded readings."""
    for offset in range(0,count,40):
        size=min(40,count-offset)
        raw=base+rng.standard_normal((320,size,17,3))*sigma
        zero,ok0=read(raw[:256],reader)
        # The receiver's short risk uses the first 64 of the 256 unloaded samples.
        short_zero,ok1=read(raw[:64],reader)
        first,ok2=read(raw[256:272],reader)
        full,ok3=read(raw[256:],reader)
        if not (ok0&ok1&ok2&ok3).all():raise ValueError('Null simulation outside declared range; preserve')
        yield tuple(u.reshape(size,51) for u in (first-zero,full-zero,first-short_zero))

