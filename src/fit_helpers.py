import numpy as np
from scipy.spatial.distance import cdist,pdist
def features(y,mag):
 m=np.sort(np.partition(cdist(y,mag),3,axis=1)[:,:4],axis=1)
 z=y[:,2]
 return np.column_stack([m/2.5,np.exp(-z/6),np.tanh((z-100)/6)])

def kernel(d,ell):
 t=np.sqrt(3.)*d/ell
 return (1+t)*np.exp(-t)
def train(q,d,ld,mag):
 pars={}
 for j in range(4):
  rows=np.flatnonzero(ld==j)
  assert len(rows)>=2
  H=features(q[rows],mag);ell=np.median(pdist(H));assert ell>0
  y=d[rows];med=np.median(y)
  gram=kernel(cdist(H,H),ell)+.001*np.eye(len(rows))
  coef=np.linalg.solve(gram,y-med)
  assert np.max(np.abs(gram@coef-(y-med)))<1e-9
  for k,v in zip(['H','ell','med','coef','rows'],[H,ell,med,coef,rows]):pars[k+str(j)]=v
 return pars
def calibration(approx,ref,ld):
 assert np.array_equal(np.unique(ld),np.arange(4)) and approx.shape==ref.shape==(len(ld),17,3)
 centers=np.empty((4,20));scale=np.empty((4,20))
 for l in range(4):
  ix=ld==l
  amp=np.linalg.norm(approx[ix],axis=2).ravel()
  miss=np.linalg.norm(approx[ix]-ref[ix],axis=2).ravel()/np.sqrt(3.)
  edges=np.quantile(amp,np.linspace(0.,1.,21))
  group=np.searchsorted(edges[1:-1],amp)
  centers[l]=[np.median(amp[group==i]) for i in range(20)]
  scale[l]=np.maximum.accumulate([np.quantile(miss[group==i],.7) for i in range(20)])
  assert np.all(np.diff(centers[l])>0) and (scale[l]>0).all()
 return centers,scale
