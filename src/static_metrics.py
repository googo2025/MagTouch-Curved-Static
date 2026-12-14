"""Read only saved predictions and matched truth. Report full, available, and joint denominators."""
import numpy as np
BRANCHES={'ideal':1,'N16':32,'L32':32,'L64':8,'adaptive':32}

def metadata(ledger,rows,regions,loads):
    assert len(ledger)==600 and len(regions)==5 and len(loads)==4
    assert len({r['case_id'] for r in ledger})==600
    assert len({(r['position_id'],r['force_N'],r['sigma_mm']) for r in ledger})==600
    assert [r for r in ledger if r['disposition']=='qualified']==list(rows) and len(rows)>0
    def classify(rows):
        return (np.array([regions.index(r['region']) for r in rows]),
                np.array([loads.index([r['force_N'],r['sigma_mm']]) for r in rows]))
    reg,ld=classify(ledger)
    assert np.all(np.bincount(4*reg+ld,minlength=20)==30)
    sites={}
    for r in ledger:
        assert r['disposition'] in ('qualified','out_of_scope','failed','not_started')
        p=(r['region'],r['xyz_mm'])
        assert sites.setdefault(r['position_id'],p)==p
    assert len(sites)==150
    reg,ld=classify(rows)
    q=np.array([r['xyz_mm'] for r in rows],float)
    d=np.array([r['actual_surface_deflection_mm'] for r in rows],float)
    normal=q.copy();normal[:,2]=np.maximum(0,normal[:,2]-100.)
    norm=np.linalg.norm(normal,axis=-1)
    assert q.shape==(len(rows),3) and np.allclose(norm,20,atol=1.e-6,rtol=0) and ((d>=0)&(d<=2)).all()
    truth=dict(surface=q,depth=d,indented=q-d[:,None]*normal/norm[:,None])
    masks={'all':(np.ones(len(q),bool),600)}
    for i,z in enumerate(regions):
        masks[z]=(reg==i,120)
        for j in range(4):masks[z+'/L'+str(j)]=((reg==i)&(ld==j),30)
    for j in range(4):masks['L'+str(j)]=(ld==j,150)
    return truth,masks

def compact(a):
    return dict(n=int(a.size),mean=float(a.mean()) if a.size else None,
                p95=float(np.quantile(a,.95)) if a.size else None,
                rmse=float(np.sqrt(np.mean(a*a))) if a.size else None)

def errors(a,truth,mode,cutoff):
    shape=(BRANCHES[mode],len(truth['depth']))
    e={}
    for k,b in truth.items():
        x=a[k]
        assert x.shape==(shape[0],)+b.shape and not np.isinf(x).any()
        if k=='depth':e[k]=abs(x-b)
        else:
            assert np.array_equal(np.isfinite(x).any(-1),np.isfinite(x).all(-1))
            e[k]=np.linalg.norm(x-b,axis=-1)
    ok=np.isfinite(e['surface'])
    assert all(np.array_equal(ok,np.isfinite(x)) for x in e.values())
    assert a['condition'].shape==shape and np.isin(a['condition'][ok],range(4)).all()
    if mode=='adaptive':
        for k in ('initial_ok','risk_ok','available','detected','localized','triggered'):
            assert a[k].shape==shape and a[k].dtype==bool
        assert np.array_equal(ok,a['localized'])
        assert np.array_equal(a['triggered'],a['risk']>2.)
        assert np.array_equal(a['requested'],np.where(a['triggered'],64,16))
        assert np.all((a['received']<=a['requested'])&(a['received']>=0)&(a['received']%16==0))
        assert np.all(a['received'][ok]==a['requested'][ok])
        assert np.array_equal(ok,a['used']>0)
        assert np.array_equal(a['detected'],(a['t16']>cutoff)|(a['t64']>cutoff))
        assert not ((a['detected']|ok)&~a['available']).any()
    return e

def group(e,a,mask,planned,sl=slice(None)):
    err={k:v[sl][:,mask] for k,v in e.items()}
    s=err['surface'];nwin,n=s.shape;total=nwin*planned
    coord=np.isfinite(s)
    def stats(ok):
        complete=ok.all(0)
        return dict(windows=int(ok.sum()),states_complete=int(complete.sum()),
            lt1=int((ok&(s<1)).sum()),lt2=int((ok&(s<2)).sum()),gt5=int((ok&(s>5)).sum()),gt20=int((ok&(s>20)).sum()),
            window={k:compact(v[ok]) for k,v in err.items()},
            state={k:compact(v[:,complete].mean(0)) for k,v in err.items()})
    r=dict(planned=total,qualified=n*nwin,unqualified=total-n*nwin,no_coordinates=n*nwin-int(coord.sum()),regression=stats(coord))
    if 'detected' in a:
        def part(k):return a[k][sl][:,mask]
        yes=part('detected');avail=part('available')
        r.update(no_decision=int((~avail).sum()),miss=int((avail&~yes).sum()),detected=int(yes.sum()),
            detected_no_xyz=int((yes&~coord).sum()),joint=stats(yes&coord),extensions=int(part('triggered').sum()),
            requested=compact(part('requested')),received=compact(part('received')))
        assert r['miss']+r['detected']+r['no_decision']+r['unqualified']==total
        assert r['joint']['windows']+r['detected_no_xyz']==r['detected']
    return r

def summarize(a,e,masks):
    g={k:group(e,a,*pair) for k,pair in masks.items()}
    if len(a['surface'])>1:
        m=len(a['surface'])
        for i in range(2):
            g['idle'+str(i)]=group(e,a,*masks['all'],slice(i*m//2,(i+1)*m//2))
        for i in range(8):
            g['block'+str(i)]=group(e,a,*masks['all'],slice(i*m//8,(i+1)*m//8))
    for names in [[k for k in masks if '/' in k],['L'+str(j) for j in range(4)]]:
        for key in ('planned','qualified','unqualified','no_coordinates','miss','detected','no_decision'):
            if key in g['all']:assert sum(g[k][key] for k in names)==g['all'][key]
    return g

