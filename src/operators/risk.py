"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def risk(x,y,h):
 g=h['g'];gn=np.sum(g*g,axis=1)[None,:]
 logp=x@h['linear'].T-.5*(x**2)@h['w'].T+h['const']
 prob=np.exp(logp-logp.max(1,keepdims=True)).reshape(len(x),4,-1).sum(1)
 prob/=prob.sum(1,keepdims=True)
 distance=np.sqrt(np.maximum(0,gn+np.sum(y*y,1)[:,None]-2*y@g.T))
 return (distance*prob).sum(1)
