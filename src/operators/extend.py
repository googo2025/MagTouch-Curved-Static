"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def proj(u,v):
 h=u+5.;a=v*np.pi/72;beta=np.maximum(h-100,0)/20
 return np.stack((20*np.cos(beta)*np.cos(a),20*np.cos(beta)*np.sin(a),np.minimum(h,100)+20*np.sin(beta)),axis=-1)

def interp(l,u,v):
 i=np.minimum(np.floor(u).astype(int),125);j=np.floor(v).astype(int)
 x=(u-i)[:,None];y=(v-j)[:,None];j%=144;k=(j+1)%144
 a=bank[l,i,j];h=bank[l,i+1,j]-a;t=bank[l,i,k]-a;z=bank[l,i+1,k]-a-h-t
 return a+h*x+t*y+z*x*y,h+z*y,t+z*x

def features(y):
 amp=np.linalg.norm(y,axis=1,keepdims=True)
 u=y/amp
 local=np.linalg.norm(y.reshape(-1,17,3),axis=-1)
 g=np.log(np.hypot(local,L)/amp)
 return np.column_stack([g-g.mean(1,keepdims=True),2*u]),np.column_stack([u,np.log(amp),g])

def two(score):
 i=score.argmin(axis=1)
 m=np.sum(g*g,1)[None,:]+np.sum(g[i]**2,1)[:,None]-2*g[i]@g.T<16
 score[m]=np.inf
 return [i,score.argmin(axis=1)]

def invert(obs,clean,previous):
 sd=np.exp(np.interp(np.log(np.maximum(amp(obs),1e-9)),np.log(xx),np.log(yy)))
 var=(sd[:,:,None]**2+(0*noise2 if clean else noise2)).reshape(-1,51)
 w=1/var
 candidates=[]
 features0=features(obs)[0]
 for l in range(4):
  a=bank[l].reshape(-1,51)
  if cached[l] is None:cached[l]=features(a)[0]
  f=cached[l]
  candidates.extend(two(np.sum(f*f,1)[None,:]-2*features0@f.T))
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


 h=previous
 u=np.clip(np.minimum(100,h[:,2])-5+20*np.arcsin(np.clip((h[:,2]-100)/20,0,1)),0,126)
 v=np.arctan2(h[:,1],h[:,0])*72/np.pi
 costs=np.stack([2.5*np.log1p((obs-interp(l,u,v)[0])**2*w/4).sum(1) for l in range(4)],1)
 return best,low,costs
