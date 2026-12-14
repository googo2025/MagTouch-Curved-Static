"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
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
