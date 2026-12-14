"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def rank(h,obs,previous,best,low,old,clean):
 cand=np.concatenate([np.repeat(previous[:,None],4,axis=1),best],axis=1)
 cost=np.concatenate([old,low],axis=1)
 sd=np.exp(np.interp(np.log(np.maximum(h['amp'](obs),1e-9)),np.log(h['xx']),np.log(h['yy'])))
 var=(sd[:,:,None]**2+(0 if clean else 1)*h['noise2']).reshape(-1,51)
 def loc(y,l):
  u=np.clip(np.minimum(100,y[:,2])-5+20*np.arcsin(np.clip((y[:,2]-100)/20,0,1)),0,126)
  v=np.arctan2(y[:,1],y[:,0])*72/np.pi
  return h['interp'](l,u,v)[0]
 load=np.r_[np.arange(4),np.arange(8)//2]
 diff=np.stack([loc(cand[:,j],l)-obs for j,l in enumerate(load)],axis=1)
 assert np.allclose(2.5*np.log1p(diff**2/var[:,None]/4).sum(2),cost,rtol=1e-7,atol=1e-7)
 power=(diff**2).sum(2)/var.sum(1)[:,None]
 joint=cost/51+2.5*np.log1p(power/4)
 assert np.isfinite(joint).all()
 ids=np.arange(len(obs))
 return cand[ids,joint.argmin(1)],cand,cost,power

def rerank(h,obs,previous,clean):
 assert np.isfinite(obs).all() and np.isfinite(previous).all() and (np.linalg.norm(obs,axis=1)>0).all()
 a=[]
 for k in range(0,len(obs),128):
  j=slice(k,k+128)
  best,low,old=h['invert'](obs[j],clean,previous[j])
  a.append(rank(h,obs[j],previous[j],best,low,old,clean))
 return tuple(np.concatenate(batch) for batch in zip(*a))
