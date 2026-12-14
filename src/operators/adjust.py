"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def proj(u,v):
 h=u+5.;a=v*np.pi/72;beta=np.maximum(h-100,0)/20
 return np.stack((20*np.cos(beta)*np.cos(a),20*np.cos(beta)*np.sin(a),np.minimum(h,100)+20*np.sin(beta)),axis=-1)

def interp(l,u,v):
 i=np.minimum(np.floor(u).astype(int),125);j=np.floor(v).astype(int)
 x=(u-i)[:,None];y=(v-j)[:,None];j%=144;k=(j+1)%144
 a=bank[l,i,j];h=bank[l,i+1,j]-a;t=bank[l,i,k]-a;z=bank[l,i+1,k]-a-h-t
 return a+h*x+t*y+z*x*y,h+z*y,t+z*x

def invert(obs,clean):
 sd=np.exp(np.interp(np.log(np.maximum(amp(obs),1e-9)),np.log(xx),np.log(yy)))
 var=(sd[:,:,None]**2+(0*noise2 if clean else noise2)).reshape(-1,51)
 w=1/var
 # Two spatially separated starts per load, with a 4 mm exclusion radius.
 candidates=[]
 for l in range(4):
  a=bank[l].reshape(-1,51)
  score=w@(a*a).T-2*(w*obs)@a.T
  i=score.argmin(axis=1)
  idx=np.arange(len(obs))
  m=np.sum(g*g,1)[None,:]+np.sum(g[i]**2,1)[:,None]-2*g[i]@g.T<16
  score[m]=np.inf
  candidates.extend([i,score.argmin(axis=1)])
 ix=np.stack(candidates,1);raw=ix[:,::2]
 l=np.broadcast_to(np.arange(8)//2,ix.shape).ravel()
 idx=np.repeat(np.arange(len(obs)),8)
 u=ix.ravel()//144;v=ix.ravel()%144
 target=obs[idx];wt=w[idx]
 def dot(a,b):return np.sum(a*b,axis=1)
 def objective(diff):
  return np.sum(np.log1p((diff**2*wt)/4),axis=1)*2.5
 low=np.full(len(u),np.inf);best=np.zeros((len(u),3))
 for k in range(7):
  f,x,y=interp(l,u,v)
  r=target-f;cost=objective(r);better=cost<low
  low[better]=cost[better];best[better]=proj(u,v)[better]
  if k==6:break
  z=wt/(1+wt*r*r/4)
  a=dot(x,x*z)+.01;d=dot(y,y*z)+.01;h=dot(x,y*z);e=dot(r,x*z);t=dot(r,y*z);det=a*d-h*h
  u=np.clip(u+np.clip((e*d-h*t)/det,-1,1),0,126)
  v=(v+np.clip((a*t-h*e)/det,-2,2))%144
 low=low.reshape(-1,8);best=best.reshape(-1,8,3)

 row=np.arange(len(obs));j=np.argmin(low,1)
 return best[row,j],best,low

def estimate(obs):
 logp=obs@linear.T-.5*(obs**2)@w.T+const
 prob=np.exp(logp-logp.max(1,keepdims=True)).reshape(len(obs),4,-1).sum(1)
 prob/=prob.sum(1,keepdims=True)
 # Select an on-surface action approximating minimum expected Euclidean distance.
 # Use a posterior-weighted geometric median and project via the nearest grid point.
 pos=prob@g
 norm=np.sum(g*g,axis=1)[None]
 for _ in range(12):
  d2=np.maximum(.01,norm+np.sum(pos*pos,axis=1)[:,None]-2*pos@g.T)
  h=prob/np.sqrt(d2)
  pos=(h@g)/h.sum(1,keepdims=True)
 i=(norm-2*pos@g.T).argmin(1)
 return g[i]

def predict(obs,clean=False):
 assert obs.ndim==2 and obs.shape[1]==51 and np.isfinite(obs).all()
 mask=np.zeros(len(obs),bool) if clean else np.sum(obs**2,axis=1)<=34*noise2.sum()
 new=np.empty((len(obs),3))
 if mask.any():
  sel=obs[mask]
  new[mask]=np.concatenate([estimate(sel[j:j+64]) for j in range(0,len(sel),64)])
 if (~mask).any():
  sel=obs[~mask]
  new[~mask]=np.concatenate([invert(sel[j:j+200],clean)[0] for j in range(0,len(sel),200)])
 assert np.isfinite(new).all()
 return new,mask
