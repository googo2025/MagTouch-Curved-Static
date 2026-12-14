"""Bind a verified site and load index to the forward solver using relative files only."""
import argparse
from pathlib import Path
import hashlib,json,shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare(folder,site,k,dest):
    source=ROOT/'forward'
    index=json.loads((ROOT/'data/finite_state_index.json').read_text())
    entry,=[r for r in index if site in r['sites']]
    a=folder/'states'/site
    with np.load(ROOT/'data'/(entry['split']+'.npz')) as z:
        ids=np.flatnonzero(z['site']==site)
        assert len(ids)==4
        i=ids[k]
        m=json.loads((source/'forward_manifest.json').read_text())
        for rel,h in m['files'].items():
            if digest(source/rel)!=h:raise ValueError(rel)
        m.update(scope='site_condition',scientific_role='Four-profile dataset forward verification',
                 center_mm=z['surface_mm'][i].tolist(),normal=z['normal'][i].tolist(),
                 force_N=float(z['force_N'][i]),sigma_mm=float(z['sigma_mm'][i]),
                 initial_force_N=1. if k==3 else 0.,initial_sigma_mm=float(z['sigma_mm'][i]),
                 reference_depth_mm=float(z['depth_mm'][i]))
        for key in ('reference_receipt_sha256','reference_pose_original_sha256','reference_fields_original_sha256'):
            m.pop(key,None)
        dest.mkdir(exist_ok=False,parents=True)
        b=dest/'inputs'
        b.mkdir()
        for f in ('magnetic_plan.json','magnetic_geometry.npz'):
            shutil.copyfile(source/'inputs'/f,b/f)
        for src,dst in [('mesh','mesh'),('transfer','nodal_to_h1'),('fixed_nodes','fixed_nodes'),
                        ('load_'+str(k),'reference_pose')]:
            shutil.copyfile(a/(src+'.npz'),b/(dst+'.npz'))
        if k==3:
            shutil.copyfile(a/'load_2.npz',b/'initial_pose.npz')
        else:
            with np.load(b/'reference_pose.npz') as r:
                np.savez_compressed(b/'initial_pose.npz',source_centers_mm=r['source_centers_mm'],
                    nominal_frames=r['nominal_frames'],moved_centers_mm=r['source_centers_mm'],
                    moved_frames=r['nominal_frames'],displacement_free_mm=np.zeros_like(r['displacement_free_mm']),
                    pressure_MPa=np.zeros_like(r['pressure_MPa']))
        np.savez(b/'reference_fields.npz',order48=z['field48'][i],order96=z['field96'][i])
    for f in m['files']:
        if not f.startswith('inputs/'):
            (dest/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(source/f,dest/f)
    m['files']={f:digest(dest/f) for f in m['files']}
    (dest/'forward_manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    print(site,k,'F (N)',m['force_N'],'sigma (mm)',m['sigma_mm'],'bundle',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('site')
    p.add_argument('profile',type=int,choices=range(4))
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    prepare(a.raw,a.site,a.profile,a.destination)
