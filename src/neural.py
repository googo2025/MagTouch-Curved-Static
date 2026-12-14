"""Standalone NumPy-only reader for the two registered XYZ decoder targets.

No training, dataset reader, Torch, NGSolve, optimizer or device service imports.
The explicit contraction and scalar geometry projection provide a second
implementation of the published decoder equations, not an accuracy estimator.
"""
import json
import math
from pathlib import Path
import numpy as np

WIDTHS={'compact':(51,16,3),'width_matched':(51,64,3),
    'parameter_matched':(51,140,3),'double_hidden':(51,64,64,3)}
TARGETS=('surface_xyz','normal_indentation_xyz')


def nearest_reference_surface(coordinates):
    points=np.asarray(coordinates,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Expected finite Nx3 coordinates in millimeters')
    out=np.empty_like(points)
    for i,(x,y,z) in enumerate(points):
        radial=math.hypot(x,y)
        if radial==0:side=(20.,0.,max(0.,min(100.,z)))
        else:side=(20.*x/radial,20.*y/radial,max(0.,min(100.,z)))
        top=max(0.,z-100.);length=math.hypot(x,y,top)
        cap=side if length==0 else (20.*x/length,20.*y/length,100.+20.*top/length)
        ds=sum((a-b)**2 for a,b in zip(side,(x,y,z),strict=True))
        dc=sum((a-b)**2 for a,b in zip(cap,(x,y,z),strict=True))
        out[i]=cap if dc<ds else side
    return out


def predict(model_path,fields,expected_context,*,allow_synthetic=False):
    with np.load(Path(model_path),allow_pickle=False) as a:
        meta=json.loads(str(a['model_metadata_json'].item()))
        if meta['context_sha256']!=expected_context:raise ValueError('Model/input physical context differs')
        if meta['purpose']!='formal' and not allow_synthetic:raise ValueError('Software model is not a formal decoder')
        if meta['architecture'] not in WIDTHS or tuple(meta['widths'])!=WIDTHS[meta['architecture']]:
            raise ValueError('Unregistered architecture or widths')
        if (meta['input']!={'channels':51,'ordering':'site_major_local_xyz','field_units':'uT/T'}
                or meta['target_offset_mm']!=[0.,0.,60.] or meta['target_scale_mm']!=[20.,20.,60.]
                or meta['target_family'] not in TARGETS or meta['preprocessing'] not in ['raw','unit_norm']):
            raise ValueError('Model units, target or preprocessing differs')
        center=np.asarray(a['center'],dtype=np.float64);spread=np.asarray(a['spread'],dtype=np.float64)
        if (center.shape!=(51,) or spread.shape!=(51,) or not np.isfinite([center,spread]).all()
                or np.any(spread<=0)):raise ValueError('Invalid saved TRAIN normalization')
        layers=[]
        for i,(nin,nout) in enumerate(zip(meta['widths'][:-1],meta['widths'][1:],strict=True)):
            weight=np.asarray(a[f'arr_{2*i}'],dtype=np.float64);bias=np.asarray(a[f'arr_{2*i+1}'],dtype=np.float64)
            if (weight.shape!=(nin,nout) or bias.shape!=(nout,) or not np.isfinite(weight).all()
                    or not np.isfinite(bias).all()):raise ValueError('Invalid finite model parameters')
            layers.append((weight.copy(),bias.copy()))
    x=np.asarray(fields,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=51 or not np.isfinite(x).all():raise ValueError('Only finite Nx51 signed Hall fields are inputs')
    if meta['preprocessing']=='unit_norm':
        norms=np.sqrt(np.einsum('ij,ij->i',x,x,optimize=False))
        if np.any(norms==0):raise ValueError('A zero field has no unit-vector representation')
        x=x/norms[:,None]
    x=(x-center)/spread
    for i,(weight,bias) in enumerate(layers):
        x=np.einsum('nj,ji->ni',x,weight,optimize=False)+bias
        if i+1<len(layers):x=np.tanh(x)
    coordinates=x*np.array([20.,20.,60.])+np.array([0.,0.,60.])
    if not np.isfinite(coordinates).all():raise ValueError('Nonfinite decoder output')
    return nearest_reference_surface(coordinates) if meta['target_family']=='surface_xyz' else coordinates
