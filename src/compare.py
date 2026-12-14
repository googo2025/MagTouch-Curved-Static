"""Regenerate the two blind baselines and evaluate three known-query interpolation layouts."""
import argparse,json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from spatial_comparison_methods import (bank_from_training,infer_unknown_condition,template_match,
    PeriodicSurfaceMap,select_layout,read_decoder,normals)
from initializers import CONDITIONS,build_initializers,anonymous_query
from neural import predict,TARGETS
ROOT=Path(__file__).resolve().parents[1]

def values(path):
    with np.load(ROOT/path,allow_pickle=False) as a:return dict(a)

def training():
    data=values('data/training.npz')
    rows=[dict(role='training',position_id=str(site),case_id=str(key),region=str(area),xyz_mm=q.tolist(),
               actual_surface_deflection_mm=float(depth),force_N=float(f),sigma_mm=float(w))
          for site,key,area,q,depth,f,w in zip(*(data[t] for t in
             ('site','ids','region','surface_mm','depth_mm','force_N','sigma_mm')),strict=True)]
    return SimpleNamespace(role='training',qualified_rows=rows,ledger=rows,fields_uT_per_T=data['field96'])

def compare(select=False):
    train=training()
    maps,scale,_=build_initializers(train)
    bank=bank_from_training(train,[dict(force_N=f,sigma_mm=w) for f,w in CONDITIONS])
    ctx=json.loads((ROOT/'data/readout.json').read_text())['context_sha256']
    configs=json.loads((ROOT/'models/selection.json').read_text())
    def model(target,seed):
        c=configs[target]
        return ROOT/'models/networks'/f"{target}__{c['architecture']}_{c['preprocessing']}_{seed}.npz"
    seeds=range(20261211,20261214)
    decoders=[read_decoder(model(TARGETS[0],i),ctx) for i in seeds]
    layouts={}
    for method in ('geometric','field_error','decoder_sensitivity'):
        item=json.loads((ROOT/'data/anchors'/(method+'.json')).read_text())
        ix=item['selected_indices']
        assert len(set(ix))==147 and [bank['position_ids'][i] for i in ix]==item['selected_position_ids']
        if select:
            fresh,_=select_layout(bank['xyz_mm'],bank['regions'],bank['fields'],bank['depths'],scale,method,decoders=decoders)
            np.testing.assert_array_equal(fresh,ix)
        values0=np.concatenate((bank['fields'][ix],bank['depths'][ix,:,None]),axis=2).reshape(147,-1)
        layouts[method]=PeriodicSurfaceMap(bank['xyz_mm'][ix],values0)
    signals=values('benchmarks/physical/signals.npz')
    for row in json.loads((ROOT/'benchmarks/physical/starts.json').read_text()):
        name=row['query_id']
        out=anonymous_query(name,signals[name+'_target'],maps)
        np.testing.assert_allclose(out['initial_surface_xyz_mm'],row['initial_surface_xyz_mm'],atol=1e-9,rtol=0)
        np.testing.assert_allclose(scale,signals[name+'_TRAIN_scale'],atol=1e-11,rtol=0)
    print('Verified 20 field-only initializers',flush=True)
    data=values('data/test.npz')
    ref=values('results/comparisons.npz')
    for j,b in enumerate(data['field96']):
        i,_=template_match(train.fields_uT_per_T,b,scale)
        r=train.qualified_rows[i]
        q=np.asarray(r['xyz_mm'])
        ans=infer_unknown_condition(maps,b)
        for target,label in zip(TARGETS,(q,q-r['actual_surface_deflection_mm']*normals(q[None])[0]),strict=True):
            np.testing.assert_allclose(ref['all_TRAIN_template_'+target+'_prediction'][j],label,atol=1e-9,rtol=0)
            np.testing.assert_allclose(ref['approximate_map_inverse_unknown_condition_'+target+'_prediction'][j],
                                       ans[target+'_mm'],atol=1e-8,rtol=0)
    print('Verified 600 blind queries for both targets',flush=True)
    # These interpolation diagnostics require the known location and profile.
    condition=[CONDITIONS.index((f,w)) for f,w in zip(data['force_N'],data['sigma_mm'],strict=True)]
    for method,mapping in layouts.items():
        interp,ok,span=mapping.interpolate(data['surface_mm'])
        y=interp.reshape(len(ok),4,52)[np.arange(len(ok)),condition,:51]
        np.testing.assert_array_equal(ok,ref[method+'_covered'])
        np.testing.assert_allclose(y[ok],ref[method+'_reconstructed_fields'][ok],rtol=1e-10,atol=1e-9)
        for target in TARGETS:
            for seed in seeds:
                pred=predict(model(target,seed),y[ok],ctx)
                np.testing.assert_allclose(pred,ref[f'{method}_{target}_{seed}_prediction'][ok],atol=1e-8,rtol=0)
        print(method,int(ok.sum()),'of',len(ok),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--select',action='store_true',help='Also repeat the three training-only anchor searches')
    compare(p.parse_args().select)
