"""Check published files, split disjointness, tensor shapes and reference targets."""
import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def require(ok,msg):
    if not ok:raise ValueError(msg)

def main():
    paths=set()
    for row in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        h,name=row.split('  ',1)
        p=ROOT/name
        require(name not in paths and p.is_file() and not p.is_symlink() and
                p.resolve().is_relative_to(ROOT),name)
        paths.add(name)
        with p.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==h,name)
    print('Verified',len(paths),'SHA-256 checksums')
    catalog=json.loads((ROOT/'data/finite_state_index.json').read_text())
    require(len(catalog)==135 and len({r['file'] for r in catalog})==135,'Volume index')
    coords=set()
    all_keys=set()
    profiles=np.array([[.1,.5],[.4,1.5],[1.,3.],[3.,3.]])
    for split,n in [('training',820),('development',100),('test',150)]:
        with np.load(ROOT/'data'/(split+'.npz')) as d,np.load(ROOT/'data/motion'/(split+'.npz')) as m:
            sites=d['site']
            xyz=d['surface_mm']
            keys=d['ids']
            normals=d['normal']
            require(len(set(keys))==4*n and not set(keys).intersection(all_keys),'Duplicate row')
            all_keys.update(keys)
            require(len(set(sites))==n and set(sites)=={s for f in catalog if f['split']==split for s in f['sites']},'Site index')
            np.testing.assert_array_equal(sites,np.repeat(sites[::4],4))
            np.testing.assert_array_equal(xyz,xyz[::4].repeat(4,axis=0))
            np.testing.assert_array_equal(np.c_[d['force_N'],d['sigma_mm']],np.tile(profiles,(n,1)))
            pos=set(map(tuple,xyz[::4]))
            require(len(pos)==n and not coords.intersection(pos),'Repeated spatial coordinate')
            coords.update(pos)
            np.testing.assert_allclose(np.linalg.norm(normals,axis=1),1,rtol=0,atol=1e-10)
            np.testing.assert_allclose(d['indented_mm'],xyz-normals*d['depth_mm'][:,None],rtol=0,atol=1e-10)
            for k in ('field48','field96'):
                a=d[k]
                require(a.shape==(4*n,51) and np.isfinite(a).all(),k)
            np.testing.assert_array_equal(m['ids'],keys)
            require(m['centers_mm'].shape==(4*n,155,3) and m['frames'].shape==(4*n,155,3,3),'Pose shape')
            print(split,n,'sites',len(keys),'rows')
    require(len(all_keys)==4280 and len(coords)==1070,'Site census')
    for name,n in [('networks',48),('transfer',36),('inverse',5)]:
        require(len(list((ROOT/'models'/name).glob('*.npz')))==n,name)
    print('Checked geometry roles, profile order, identities and targets')
if __name__=='__main__':main()
