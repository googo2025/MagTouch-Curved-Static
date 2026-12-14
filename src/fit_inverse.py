"""Rebuild the inverse from TRAIN motions only. Derivative tensors are fixed geometry inputs."""
import numpy as np
import json, argparse
from pathlib import Path
import surfaces, smooth
from receiver import ROOT, values
from fit_helpers import train, calibration

def fit(dest):
    data=values(ROOT/'data/training.npz')
    mag=values(ROOT/'data/geometry.npz')
    state=values(ROOT/'data/motion/training.npz')
    np.testing.assert_array_equal(data['ids'],state['ids'])
    c,frames=mag['centers_mm'],mag['frames']
    normal=frames[:,:,2]
    phi=np.arctan2(c[:,1],c[:,0])
    east=np.c_[-np.sin(phi),np.cos(phi),np.zeros(len(phi))]
    tr=np.stack([east,np.cross(normal,east),normal],axis=2)
    disp=state['centers_mm']-c
    tilt=state['frames'][:,:,:,2]
    theta=np.cross(normal,tilt)
    assert np.min(np.sum(normal*tilt,axis=-1))>.95
    theta*=np.sinc(np.arcsin(np.linalg.norm(theta,axis=-1))/np.pi)[...,None]**-1
    pose=np.concatenate([np.einsum('nmi,mij->nmj',disp,tr),np.einsum('nmi,mij->nmj',theta,tr)[:,:,:2]],axis=2)
    q=data['surface_mm']
    load=np.tile(np.arange(4),820)
    np.testing.assert_array_equal(data['force_N'],np.array([.1,.4,1.,3.])[load])
    z=values(ROOT/'data/derivatives.npz')
    cfg=json.loads((ROOT/'data/readout.json').read_text())
    dest.mkdir(parents=True,exist_ok=False)
    for name,module in [('near',surfaces),('far',smooth)]:
        fields=module.assemble('reflected',q,pose,load,data['site'],c,tr,z['J'],z['H'],z['cols'])
        np.savez(dest/(name+'.npz'),grid=module.grid,fields=fields)
        if name=='near':
            f=surfaces.calibrate(fields,q,data['field96'],load,cfg)
            np.savez(dest/'calibration.npz',**f)
            centers,scale=calibration(f['estimate'].reshape(-1,17,3),data['field96'].reshape(-1,17,3),load)
            np.savez(dest/'conditional.npz',centers=centers,scale=scale,noise=f['noise2'].reshape(3))
    np.savez(dest/'depth.npz',**train(q,data['depth_mm'],load,c))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compare',action='store_true')
    args=parser.parse_args()
    fit(args.output)
    if args.compare:
        for p in sorted(args.output.glob('*.npz')):
            ref=values(ROOT/'models/inverse'/p.name)
            out=values(p)
            assert ref.keys()==out.keys()
            for k,v in out.items():
                np.testing.assert_allclose(v,ref[k],rtol=5e-8,atol=1e-8,err_msg=p.name+' '+k)
            print(p.name,'OK')
