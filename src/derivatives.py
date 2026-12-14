"""Compute first and second order field coefficients for each magnet."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from field import ROOT, contributions
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('output',type=Path)
args=p.parse_args()
with np.load(ROOT/'data/geometry.npz') as g:
 c,frames,sensors,axes,signs=[g[k]for k in ('centers_mm','frames','sensors_mm','sensor_frames','polarities')]
normal=frames[:,:,2]
phi=np.arctan2(c[:,1],c[:,0])
east=np.c_[-np.sin(phi),np.cos(phi),np.zeros(len(phi))]
tr=np.stack([east,np.cross(normal,east),normal],axis=2)
def response(v):
 rot=Rotation.from_rotvec(tr[:,:,:2]@v[3:]).as_matrix()
 h=contributions(c+tr@v[:3],rot@frames,sensors,order=96)
 return (signs[:,None,None]*np.einsum('msi,sij->msj',h,axes)).reshape(155,51)
base=response(np.zeros(5))
J=[];H=[];cols=[]
eye=np.diag([.002]*3+[.0004]*2)
for i,a in enumerate(eye):
 pos,neg=response(a),response(-a)
 J.append((pos-neg)/(2*a[i]))
 H.append((pos+neg-2*base)/(2*a[i]**2));cols.append((i,i))
 for j in range(i):
  x=eye[j]
  H.append((response(a+x)-response(a-x)-response(-a+x)+response(-a-x))/(4*a[i]*x[j]))
  cols.append((i,j))
J=np.stack(J,axis=1);H=np.stack(H,axis=1)

with args.output.open('xb') as out:
 np.savez_compressed(out,J=J,H=H,cols=cols)
with np.load(ROOT/'data/derivatives.npz') as z:
 for k,a in [('J',J),('H',H),('cols',cols)]:
  print(k,np.max(np.abs(a-z[k])),flush=True)
  np.testing.assert_allclose(a,z[k],atol=1e-8,rtol=1e-7)
