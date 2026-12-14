"""Recompute split-level, regional and force-stratified error tables from saved outputs."""
import argparse,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def summary():
    with np.load(ROOT/'data/test.npz') as z:
        d=dict(z)
    assert len(set(d['site']))==150 and len(d['ids'])==600
    for name in ('ideal','N16','L32','L64','adaptive','second_noise'):
        with np.load(ROOT/'results'/(name+'.npz')) as z:
            pred=dict(z)
        e=np.linalg.norm(pred['surface']-d['surface_mm'],axis=-1)
        di=np.linalg.norm(pred['indented']-d['indented_mm'],axis=-1)
        h=np.abs(pred['depth']-d['depth_mm'])
        m=np.ones_like(e,dtype=bool)
        det=pred.get('detected',m)
        mask=det&pred.get('localized',m)
        assert e.shape==mask.shape and np.all(np.isfinite(e[mask]))
        for area in ['all']+sorted(set(d['region'])):
            for force in ['all']+sorted(set(d['force_N'])):
                loc=np.ones(600,bool) if area=='all' else d['region']==area
                if force!='all':
                    loc&=d['force_N']==force
                planned=loc&m
                valid=mask&loc
                if not planned.any(): continue
                a=e[valid]
                yield dict(protocol=name,region=area,force_N=force,sites=len(set(d['site'][loc])),
                    total=int(planned.sum()),detected=int((planned&det).sum()),localized=int(valid.sum()),
                    joint_below_2mm=int((a<2).sum()),above_5mm=int((a>5).sum()),
                    mean_mm=float(a.mean()) if len(a) else None,
                    p95_mm=float(np.percentile(a,95)) if len(a) else None,
                    depth_mae_mm=float(h[valid].mean()) if len(a) else None,
                    depth_p95_mm=float(np.percentile(h[valid],95)) if len(a) else None,
                    indented_mean_mm=float(di[valid].mean()) if len(a) else None,
                    requested_mean=float(pred['requested'][planned].mean()) if 'requested' in pred else None,
                    used_mean=float(pred['used'][planned].mean()) if 'used' in pred else None)

def controls():
    with np.load(ROOT/'data/test.npz') as d,np.load(ROOT/'results/comparisons.npz') as z:
        for key in sorted(z.files):
            if not key.endswith('_prediction'): continue
            y=z[key]
            target='indented_mm' if 'normal_indentation_xyz' in key else 'surface_mm'
            err=np.linalg.norm(y-d[target],axis=-1)
            mask=np.isfinite(err)
            for scope in ['own','common_anchor'] if key.startswith(('geometric_','field_error_','decoder_sensitivity_','direct_')) else ['own']:
                keep=mask if scope=='own' else (mask&z['common_covered'])
                v=err[keep]
                yield dict(prediction=key,target=target,scope=scope,planned=err.size,scored=len(v),
                           mean_mm=float(v.mean()) if len(v) else None,p95_mm=float(np.percentile(v,95)) if len(v) else None)

def write(dest,rows):
    rows=list(rows)
    with dest.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    dest=p.parse_args().output
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/'scores.csv',summary())
    write(dest/'controls.csv',controls())
    with (dest/'scores.csv').open() as file:
        for r in csv.DictReader(file):
            if r['region']==r['force_N']=='all':
                print(r['protocol'],r['localized']+'/'+r['total'],r['mean_mm'],r['p95_mm'],r['depth_mae_mm'],r['joint_below_2mm'],r['above_5mm'],r['used_mean'])
