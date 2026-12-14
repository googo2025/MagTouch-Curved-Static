"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def predict(x,y,r,mag,local,far,xx,yy,noise):
 # Reuse the original four-condition ranking. Condition support sizes may differ.
 h=features(y,mag)
 values=[]
 for j in range(4):
  k=str(j)
  values.append(r['med'+k]+kernel(cdist(h,r['H'+k]),r['ell'+k])@r['coef'+k])
 values=np.column_stack(values)
 med=np.array([r['med'+str(i)] for i in range(4)])
 u=np.clip(np.minimum(100,y[:,2])-5+20*np.arcsin(np.clip((y[:,2]-100)/20,0,1)),0,126)
 v=np.arctan2(y[:,1],y[:,0])*72/np.pi
 amp=np.linalg.norm(x.reshape(-1,17,3),axis=2)
 std=np.exp(np.interp(np.log(np.maximum(amp,1e-9)),np.log(xx),np.log(yy)))
 var=(std[:,:,None]**2+noise[None,None,:]).reshape(len(x),51)
 cost=[]
 for j in range(4):
  a=x-interp(local,j,u,v);b=x-interp(far,j,u,v)
  cost.append(2.5*(np.log1p(a*a/(4*var)).mean(1)+np.log1p((b*b).sum(1)/(4*var.sum(1)))))
 c=np.column_stack(cost);sel=c.argmin(1)
 dep=values[np.arange(len(y)),sel]
 return dep,med[sel],y-normal(y)*dep[:,None],sel,c,values
