"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def interp(bank,l,u,v):
 i=np.minimum(np.floor(u).astype(int),125);j=np.floor(v).astype(int)
 x=(u-i)[:,None];y=(v-j)[:,None];j%=144;k=(j+1)%144
 a=bank[l,i,j];h=bank[l,i+1,j]-a;t=bank[l,i,k]-a;z=bank[l,i+1,k]-a-h-t
 return a+h*x+t*y+z*x*y,h+z*y,t+z*x

def proj(u,v):
 h=u+5.;a=v*np.pi/72;beta=np.maximum(h-100,0)/20
 return np.stack((20*np.cos(beta)*np.cos(a),20*np.cos(beta)*np.sin(a),np.minimum(h,100)+20*np.sin(beta)),axis=-1)

def refine(obs,y,candidates,scores,clean):
 win=scores.argmin(1);idx=np.arange(len(obs));l=np.r_[np.arange(4),np.arange(8)//2][win]
 assert np.array_equal(candidates[idx,win],y)
 u=np.clip(np.minimum(100,y[:,2])-5+20*np.arcsin(np.clip((y[:,2]-100)/20,0,1)),0,126)
 v=np.arctan2(y[:,1],y[:,0])*72/np.pi
 amp=np.linalg.norm(obs.reshape(-1,17,3),axis=2)
 sd=np.exp(np.interp(np.log(np.maximum(amp,1e-9)),np.log(xx),np.log(yy)))
 var=(sd[:,:,None]**2+(0 if clean else 1)*noise).reshape(len(obs),51)
 def terms(u,v):
  a,x,z=interp(local,l,u,v)
  b,xx1,zz=interp(bank,l,u,v)
  r=obs-a;t=obs-b
  rr=r*r/(4*var);tt=(t*t).sum(1,keepdims=True)/(4*var.sum(1,keepdims=True))
  cost=2.5*(np.log1p(rr).mean(1)+np.log1p(tt[:,0]))
  return cost,[(r,x,z,1/(51*var*(1+rr))),(t,xx1,zz,1/(var.sum(1,keepdims=True)*(1+tt)))]
 prev,src=terms(u,v)
 assert np.allclose(prev,scores[idx,win],rtol=1e-7,atol=1e-7)
 M=np.zeros((len(obs),2,2));rhs=np.zeros((len(obs),2))
 for res,x,z,w in src:
  J=np.stack((x,z),2)
  M+=np.swapaxes(J,1,2)@(J*w[:,:,None])
  rhs+=np.sum(J*(res*w)[:,:,None],axis=1)
 step=(np.linalg.pinv(M,hermitian=True)@rhs[:,:,None])[:,:,0]
 step/=np.maximum(1,np.abs(step).max(1,keepdims=True))
 un=np.clip(u+step[:,0],0,126);vn=v+step[:,1]
 proposal=proj(un,vn);post,_=terms(un,vn)
 assert np.isfinite(post).all() and np.isfinite(proposal).all()
 keep=post<prev
 return np.where(keep[:,None],proposal,y),np.stack([prev,post],axis=1)

def single(obs,cand,cost,clean):
 if len(obs)==0:return np.empty((0,3)),np.empty((0,12)),np.empty((0,2))
 amp=np.linalg.norm(obs.reshape(-1,17,3),axis=2)
 sd=np.exp(np.interp(np.log(np.maximum(amp,1e-9)),np.log(xx),np.log(yy)))
 var=(sd[:,:,None]**2+(0 if clean else 1)*noise).reshape(len(obs),51)
 power=np.empty_like(cost)
 for j,l in enumerate(np.r_[np.arange(4),np.arange(8)//2]):
  y=cand[:,j]
  u=np.clip(np.minimum(100,y[:,2])-5+20*np.arcsin(np.clip((y[:,2]-100)/20,0,1)),0,126)
  v=np.arctan2(y[:,1],y[:,0])*72/np.pi
  r=interp(bank,l,u,v)[0]-obs
  power[:,j]=(r*r).sum(1)/var.sum(1)
 scores=cost/51+2.5*np.log1p(power/4)
 y=cand[np.arange(len(obs)),scores.argmin(1)]
 final,loss=refine(obs,y,cand,scores,clean)
 return final,power,loss
