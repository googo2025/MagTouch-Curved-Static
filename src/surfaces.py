"""Both pose-to-field surrogates. Each condition uses all qualified TRAIN states."""
import numpy as np
from scipy.interpolate import RBFInterpolator
import os,shutil,psutil
def budget():
 if psutil.virtual_memory().available<8*2**30 or shutil.disk_usage('.').free<20*2**30:
  raise RuntimeError('memory/disk headroom insufficient')

arc=np.arange(5.,132.)
angle=np.arange(144)*np.pi/72
def positions(arc,angle):
 z=np.maximum(0.,arc-100)/20
 rad=20*np.cos(z)
 return np.stack(np.broadcast_arrays(rad*np.cos(angle),rad*np.sin(angle),np.minimum(100,arc)+20*np.sin(z)),axis=-1)
grid=positions(arc[:,None],angle[None,:]).reshape(-1,3)

def original(qfit,pose,grid,c,tr,J,H,cols):
 normal=tr[:,:,2]
 width=pose.shape[1]
 full=np.zeros((width,len(grid),51))
 def encode(pts,m,group):
  d=pts[:,None]-c[m]-normal[m]*3
  inside=np.sum(d*d,axis=2)<27.**2
  a,j=np.nonzero(inside)
  local=np.einsum('ki,kij->kj',d[a,j],tr[m[j]])
  # Mid-cylinder transfer, meridional reflection within cylindrical rings.
  sx=np.where(local[:,0]<0,-1.,1.)
  sy=np.where(local[:,1]<0,-1.,1.) if group==0 else np.ones(len(j))
  sign=np.c_[sx,sy,np.ones(len(sx)),sy,sx]
  coord=np.c_[local[:,0]*sx,local[:,1]*sy,local[:,2]]
  return a,j,coord,sign
 groups=np.where(c[:,2]<100,0,np.round(c[:,2]).astype(int))
 for group in np.unique(groups):
  budget()
  m=np.flatnonzero(groups==group)
  a,j,x,sign=encode(qfit,m,group)
  val=pose[a,:,m[j],:]*sign[:,None,:]
  # Normal coordinate separates branches on a curved patch.
  if group==117:
   # For the polar magnet assume local radial symmetry.
   def polar(x,sign):
    e=x.copy();r=np.hypot(x[:,0],x[:,1]);e[:,0]=r;e[:,1]=0
    return e,np.arctan2(x[:,1],x[:,0])
   x,u=polar(x,sign)
   val[:,:,0]=val[:,:,0]*np.cos(u[:,None])+val[:,:,1]*np.sin(u[:,None])
   val[:,:,4]=val[:,:,4]*np.cos(u[:,None])-val[:,:,3]*np.sin(u[:,None])
   val[:,:,[1,3]]=0
  interp=RBFInterpolator(x,val.reshape(len(x),-1),kernel='thin_plate_spline',degree=0,neighbors=min(42,len(x)),smoothing=.03)
  a,j,x,sign=encode(grid,m,group)
  if group==117:x,u=polar(x,sign)
  unique,ind=np.unique(np.round(x,7),return_inverse=True,axis=0)
  y=interp(unique).reshape(-1,width,5);ind=ind.ravel()
  for l in range(width):
   motion=y[ind,l,:].copy()
   if group==117:
    motion[:,1]=motion[:,0]*np.sin(u);motion[:,0]*=np.cos(u)
    motion[:,3]=-motion[:,4]*np.sin(u);motion[:,4]*=np.cos(u)
   motion*=sign
   for k,magnet in enumerate(m):
    which=j==k;w=motion[which]
    full[l,a[which]]+=w@J[magnet]+np.column_stack([w[:,i]*w[:,t] for i,t in cols])@H[magnet]
 
 assert np.isfinite(full).all()
 return full

def reflected(qfit,pose,grid,c,tr,J,H,cols):
 normal=tr[:,:,2]
 width=pose.shape[1]
 full=np.zeros((width,len(grid),51))
 def encode(pts,m,group):
  d=pts[:,None]-c[m]-normal[m]*3
  inside=np.sum(d*d,axis=2)<27.**2
  a,j=np.nonzero(inside)
  local=np.einsum('ki,kij->kj',d[a,j],tr[m[j]])
  # Mid-cylinder transfer, meridional reflection within cylindrical rings.
  sx=np.where(local[:,0]<0,-1.,1.)
  sy=np.where(local[:,1]<0,-1.,1.) if group==0 else np.ones(len(j))
  sign=np.c_[sx,sy,np.ones(len(sx)),sy,sx]
  coord=np.c_[local[:,0]*sx,local[:,1]*sy,local[:,2]]
  # Preserve geodesic angular separation for the side wall, tangent direction on cap.
  r=np.linalg.norm(coord[:,:2],axis=1)
  ang=np.arctan2(r,20+coord[:,2])
  if group==0:coord[:,0]=20*np.arctan2(coord[:,0],20+coord[:,2])
  else:coord[:,:2]*=(20*ang/np.maximum(r,1e-10))[:,None]
  return a,j,coord[:,:2],sign
 groups=np.where(c[:,2]<100,0,np.round(c[:,2]).astype(int))
 for group in np.unique(groups):
  budget()
  m=np.flatnonzero(groups==group)
  a,j,x,sign=encode(qfit,m,group)
  val=pose[a,:,m[j],:]*sign[:,None,:]
  # Normal coordinate separates branches on a curved patch.
  if group==117:
   # For the polar magnet assume local radial symmetry.
   def polar(x,sign):
    e=x.copy();r=np.hypot(x[:,0],x[:,1]);e[:,0]=r;e[:,1]=0
    return e,np.arctan2(x[:,1],x[:,0])
   x,u=polar(x,sign)
   val[:,:,0]=val[:,:,0]*np.cos(u[:,None])+val[:,:,1]*np.sin(u[:,None])
   val[:,:,4]=val[:,:,4]*np.cos(u[:,None])-val[:,:,3]*np.sin(u[:,None])
   val[:,:,[1,3]]=0
   x=x[:,:1]
  # Add reflected training points with the known parity of local translation and tilt.
  reflected=x.copy();reflected[:,0]*=-1
  x=np.vstack((x,reflected));val=np.concatenate([val,val*np.array([-1,1,1,1,-1])])
  if group==0:
   reflected=x.copy();reflected[:,1]*=-1
   x=np.vstack((x,reflected));val=np.concatenate([val,val*np.array([1,-1,1,-1,1])])
  interp=RBFInterpolator(x,val.reshape(len(x),-1),kernel='thin_plate_spline',degree=1,neighbors=min(42,len(x)),smoothing=.03)
  a,j,x,sign=encode(grid,m,group)
  if group==117:x,u=polar(x,sign);x=x[:,:1]
  unique,ind=np.unique(np.round(x,7),return_inverse=True,axis=0)
  y=interp(unique).reshape(-1,width,5);ind=ind.ravel()
  for l in range(width):
   motion=y[ind,l,:].copy()
   if group==117:
    motion[:,1]=motion[:,0]*np.sin(u);motion[:,0]*=np.cos(u)
    motion[:,3]=-motion[:,4]*np.sin(u);motion[:,4]*=np.cos(u)
   motion*=sign
   for k,magnet in enumerate(m):
    which=j==k;w=motion[which]
    full[l,a[which]]+=w@J[magnet]+np.column_stack([w[:,i]*w[:,t] for i,t in cols])@H[magnet]
 
 assert np.isfinite(full).all()
 return full

def assemble(method,q,pose,load,pids,c,tr,J,H,cols,grid=grid):
    assert method in ('original','reflected')
    assert len(pids)==len(q)==len(load)==len(pose)
    paths={}
    for i in range(4):
        rows=np.flatnonzero(load==i)
        ids=tuple(pids[rows])
        assert len(ids)==len(set(ids)) and len(ids)>0
        paths.setdefault(ids,[]).append((i,rows))
    full=np.empty((4,len(grid),51))
    for ids,entries in paths.items():
        ind=np.column_stack([rows for i,rows in entries])
        assert np.array_equal(q[ind],np.broadcast_to(q[ind[:,0],None],q[ind].shape))
        bank=(original if method=='original' else reflected)(q[ind[:,0]],pose[ind],grid,c,tr,J,H,cols)
        full[[i for i,rows in entries]]=bank
    assert np.isfinite(full).all()
    return full

def calibrate(full,q,b,load,cfg):
 train=np.arange(len(b))
 bank=full.reshape(4,127,144,51)
 def proj(u,v):
  h=u+5.;a=v*np.pi/72;beta=np.maximum(h-100,0)/20
  return np.stack((20*np.cos(beta)*np.cos(a),20*np.cos(beta)*np.sin(a),np.minimum(h,100)+20*np.sin(beta)),axis=-1)
 def interp(l,u,v):
  i=np.minimum(np.floor(u).astype(int),125);j=np.floor(v).astype(int)
  x=(u-i)[:,None];y=(v-j)[:,None];j%=144;k=(j+1)%144
  a=bank[l,i,j];h=bank[l,i+1,j]-a;t=bank[l,i,k]-a;z=bank[l,i+1,k]-a-h-t
  return a+h*x+t*y+z*x*y,h+z*y,t+z*x
 y=q[train];u=np.minimum(126,np.minimum(100,y[:,2])-5+20*np.arcsin(np.maximum(0,y[:,2]-100)/20));v=np.arctan2(y[:,1],y[:,0])*72/np.pi
 estimate=interp(load,u,v)[0]
 amp=lambda y:np.linalg.norm(y.reshape(-1,17,3),axis=2)
 mag=amp(b[train]).ravel();res=amp(estimate-b[train]).ravel()/np.sqrt(3)
 edges=np.quantile(mag,np.linspace(0,1,21));groups=np.searchsorted(edges[1:-1],mag)
 xx=np.array([np.median(mag[groups==i]) for i in range(20)])
 yy=np.array([np.quantile(res[groups==i],.7) for i in range(20)])
 yy=np.maximum.accumulate(yy)
 
 noise2=(np.array(cfg['transferred_axis_sigma_uT'])**2+((np.array(cfg['quantum_uT'])**2-np.array(cfg['legacy_quantum_uT'])**2)/12))*2/16
 assert np.all(np.diff(xx)>0) and np.all(yy>0) and np.isfinite(yy).all()
 return dict(train=train,load=load,xx=xx,yy=yy,noise2=noise2,estimate=estimate)

