"""Numerical functions bound by StaticReceiver with the corresponding calibration."""
def features(y,mag):
 m=np.sort(np.partition(cdist(y,mag),3,axis=1)[:,:4],axis=1)
 z=y[:,2]
 return np.column_stack([m/2.5,np.exp(-z/6),np.tanh((z-100)/6)])

def kernel(d,ell):
 t=np.sqrt(3.)*d/ell
 return (1+t)*np.exp(-t)

def normal(y):
 n=y.copy();n[:,2]=np.maximum(n[:,2]-100.,0.)
 assert np.allclose(np.linalg.norm(n,axis=1),20,rtol=0,atol=1e-6)
 return n/20

def interp(bank,l,u,v):
 i=np.minimum(np.floor(u).astype(int),125);j=np.floor(v).astype(int)
 x=(u-i)[:,None];y=(v-j)[:,None];j%=144;k=(j+1)%144
 a=bank[l,i,j];h=bank[l,i+1,j]-a;t=bank[l,i,k]-a;z=bank[l,i+1,k]-a-h-t
 return a+h*x+t*y+z*x*y
