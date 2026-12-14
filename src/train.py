"""Train the neural controls on the training split. Model selection uses development only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from neural import WIDTHS,TARGETS,predict
ROOT=Path(__file__).resolve().parents[1]
SEEDS=(20261211,20261212,20261213)

def rows(split,target):
    with np.load(ROOT/'data'/(split+'.npz')) as d:
        y=d['surface_mm' if target=='surface_xyz' else 'indented_mm']
        return [(dict(site=str(site),region=str(area),xyz_mm=q.tolist()),x)
                for site,area,q,x in zip(d['site'],d['region'],y,d['field96'],strict=True)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--target',choices=TARGETS,default=TARGETS[0])
    p.add_argument('--architecture',choices=WIDTHS,default='compact')
    p.add_argument('--preprocessing',choices=('raw','unit_norm'),default='raw')
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--all',action='store_true',help='Run the full 2 x 4 x 2 x 3 grid')
    p.add_argument('--cuda',action='store_true',help='Expose one GPU via CUDA_VISIBLE_DEVICES=0 or 1')
    a=p.parse_args()
    if a.cuda:
        import cuda_training_kernel as kernel
    else:
        import cpu_reference_kernel as kernel
    project=kernel.project
    todo=itertools.product(TARGETS,WIDTHS,['raw','unit_norm'],SEEDS) if a.all else [(a.target,a.architecture,a.preprocessing,a.seed)]
    a.output.mkdir(exist_ok=False,parents=True)
    context=json.loads((ROOT/'data/readout.json').read_text())['context_sha256']
    for target,arch,variant,seed in todo:
        dest=a.output/target
        dest.mkdir(exist_ok=True)
        kernel.ROOT=dest
        kernel.project=project if target=='surface_xyz' else lambda x: np.asarray(x,dtype=float)
        widths=list(WIDTHS[arch])
        training,dev=rows('training',target),rows('development',target)
        assert (len(training),len(dev))==(3280,400)
        info=kernel.train((arch,variant,seed,widths,12000,.003,training,dev))
        path=dest/f'{arch}_{variant}_{seed}.npz'
        meta=dict(architecture=arch,widths=widths,target_family=target,preprocessing=variant,seed=seed,
                  input=dict(channels=51,ordering='site_major_local_xyz',field_units='uT/T'),
                  context_sha256=context,purpose='formal',target_offset_mm=[0.,0.,60.],
                  target_scale_mm=[20.,20.,60.],updates=12000,backend='cuda' if a.cuda else 'cpu')
        packed=a.output/(target+'__'+path.name)
        with np.load(path) as z:
            np.savez_compressed(packed,**dict(z),model_metadata_json=json.dumps(meta,sort_keys=True))
        y=predict(packed,np.stack([x for row,x in dev]),context)
        err=np.linalg.norm(y-np.array([row['xyz_mm'] for row,x in dev]),axis=-1)
        print(packed.name,'DEV target error (mm)',float(err.mean()),'best',info['best'],flush=True)

if __name__=='__main__':
    main()
