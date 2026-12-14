"""Streaming static receiver. Inputs are 51 quantized channel averages per block of 16.
Source functions are bound only from pre-registered model/estimator code. No data loading.
"""
from pathlib import Path
import ast
import numpy as np
from scipy.spatial.distance import cdist

def pick(path,names,**values):
    # No module entry point, setup, target lookup or scorer. Whitelist only numerical functions.
    root=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    root.body=[s for s in root.body if type(s)==ast.FunctionDef and s.name in names]
    if len(names)!=len(root.body) or set(names)!={s.name for s in root.body}:raise ValueError(names)
    env=dict(np=np,cdist=cdist,**values)
    exec(compile(root,str(path),'exec'),env)
    return env

def _pool_model(bank,g,noise,centers,scale,conditional):
    flat=bank.reshape(-1,51)
    # Same likelihood as calibrated weak-signal posterior, cached rather than rebuilt per readout.
    mag=np.linalg.norm(flat.reshape(4,-1,17,3),axis=3)
    w=[];offset=[]
    logarea=np.log(np.maximum(1.e-9,np.linalg.norm(g[:,:2],axis=1)/20))
    for l in range(4):
        field=bank[l].reshape(-1,51)
        xx=centers[l] if conditional else centers
        yy=scale[l] if conditional else scale
        sd=np.exp(np.interp(np.log(np.maximum(mag[l],1e-9)),np.log(xx),np.log(yy)))
        var=(sd[:,:,None]**2+noise).reshape(-1,51)
        weight=1/var
        val=field**2/var if conditional else field**2*weight
        offset.append(-.5*(val.sum(1)+np.log(var).sum(1))+logarea)
        w.append(weight)
    w=np.concatenate(w)
    return dict(w=w,linear=flat*w,const=np.concatenate(offset))

class StaticReceiver:
    """Simulation only. One receiver per fitted bank. No surface, force or depth arguments."""
    def __init__(self,src,near,far,grid,xx,yy,noise,centers,scale,depth,mag):
        self.fit=depth;self.mag=mag;self.near=near;self.far=far;self.grid=grid
        self.v=np.asarray(noise).reshape(3);self.xx=xx;self.yy=yy
        assert self.near.shape==self.far.shape==(4,127,144,51)
        assert grid.shape==(127*144,3) and mag.shape==(155,3)
        assert np.isfinite(self.v).all() and (self.v>0).all()
        common=dict(bank=near,g=grid,xx=xx,yy=yy,noise2=self.v.copy(),
                    amp=lambda y:np.linalg.norm(y.reshape(-1,17,3),axis=2))
        self.initial=pick(src['adjust'],['interp','proj','invert','estimate','predict'],**common)
        self.initial.update(_pool_model(near,grid,self.v*(5/8),xx,yy,False))
        self.initial['noise2']=self.v*(5/8)
        self.risk=pick(src['risk'],['risk'])['risk']
        self.local=pick(src['extend'],['interp','proj','features','two','invert'],
                        cached=[None]*4,L=float(np.sqrt(self.v.sum())),**common)
        self.rerank=pick(src['joint'],['rank','rerank'])['rerank']
        self.step=pick(src['step'],['interp','proj','refine','single'],local=near,bank=far,xx=xx,yy=yy,noise=self.v)
        aux=pick(src['depth_features'],['features','kernel','interp','normal'])
        self.to_depth=pick(src['depth'],['predict'],**{k:aux[k] for k in ['features','kernel','interp','normal']})['predict']
        self.posterior={}
        for ratio in [1.,17/32,9/32,5/32]:
            self.posterior[ratio]=pick(src['posterior'],['estimate'],g=grid,bank=near,
                **_pool_model(near,grid,self.v*ratio,centers,scale,True))['estimate']
        # Cache distance-start features before timing individual contacts.
        for k in range(4):self.local['cached'][k]=self.local['features'](near[k].reshape(-1,51))[0]

    def _surface(self,x,ratio):
        if x.ndim!=2 or x.shape[1]!=51 or not np.isfinite(x).all() or not (np.linalg.norm(x,axis=1)>0).all():
            raise ValueError('Incomplete static observation')
        clean=ratio==0
        noise=self.v*ratio
        weak=(x*x).sum(1)<=34*noise.sum()
        y=np.empty((len(x),3))
        if weak.any():y[weak]=self.posterior[ratio](x[weak])
        if (~weak).any():
            strong=x[~weak]
            self.initial['noise2']=noise
            self.local['noise2']=noise
            self.step['noise']=noise
            init,check=self.initial['predict'](strong,clean)
            assert not check.any()
            _,cand,cost,_=self.rerank(self.local,strong,init,clean)
            y[~weak]=self.step['single'](strong,cand,cost,clean)[0]
        assert np.isfinite(y).all()
        return y

    def _finish(self,x,y,ratio):
        d,_,q,l,_,_=self.to_depth(x,y,self.fit,self.mag,self.near,self.far,self.xx,self.yy,self.v*ratio)
        return dict(surface=y,depth=d,indented=q,condition=l)

    def direct(self,x,ratio=0.):
        if ratio not in (0.,1.,17/32,9/32,5/32):raise ValueError('Unregistered observation regime')
        return self._finish(x,self._surface(x,ratio),ratio)

    @staticmethod
    def _block(x,shape):
        x=np.asarray(x,dtype=float)
        if x.shape!=shape or not np.isfinite(x).all():raise ValueError('Missing, invalid or out-of-range block')
        return x

    def adaptive(self,zero,first,index,more):
        """16 idle blocks, current 16-read block and associated idle index. Only call more on a trigger.
        All blocks are accepted absolute averages in the same units. Invalid blocks must arrive masked.
        """
        z=self._block(zero,(16,51))
        if not isinstance(index,(int,np.integer)) or not 0<=index<16:raise ValueError('Bad idle group')
        start=self._block(first,(51,))
        x=start-z.reshape(4,4,51)[index//4].mean(0)
        if np.linalg.norm(x)==0:raise ValueError('Zero differential at risk stage')
        self.initial['noise2']=self.v*(5/8)
        short=self.initial['predict'](x[None])[0]
        r=float(self.risk(x[None],short,self.initial)[0])
        if not np.isfinite(r):raise ValueError('Risk not finite')
        base=z.mean(0)
        if r<=2.:
            result=self.direct((start-base)[None],17/32)
            return dict(**result,risk=r,acquired=16,used=16,choice=0)
        rest=self._block(more(),(3,51))
        v=np.vstack((start,rest))-base
        full=v.mean(0,keepdims=True)
        halves=v.reshape(2,2,51).mean(1)
        vertices=np.vstack((self._surface(full,5/32),self._surface(halves,9/32)))
        choice=int(np.linalg.norm(vertices[:,None]-vertices[None,:],axis=2).sum(1).argmin())
        y=vertices[choice:choice+1]
        selected=full if choice==0 else halves[choice-1:choice]
        result=self._finish(selected,y,5/32 if choice==0 else 9/32)
        return dict(**result,risk=r,acquired=64,used=64 if choice==0 else 32,choice=choice)

