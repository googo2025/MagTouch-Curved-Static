"""Independent nodal-P2/P1 linear-limit assembly and rigid-inclusion map.

This module never imports the original NGSolve energy, reduction or tangent.
Coordinates use mm, stress/moduli MPa, nodal displacement mm, force N.
"""
from dataclasses import replace
import numpy as np
from scipy.sparse import bmat,coo_matrix
from skfem import MeshTet1,MeshTet2,Basis,ElementTetP2,ElementTetP1,BilinearForm,asm


def curved_mesh(data):
    """Reconstruct the exact archived ten-node map, not straight-edge geometry."""
    nodes=data['nodes_mm'];tetra=data['tetrahedra'];raw=data['scalar_P2_element_dofs']
    if raw.shape!=(10,len(tetra)) or not np.array_equal(raw[:4].T,tetra):
        raise ValueError('Archived P2 local ordering differs')
    vertices=np.unique(tetra);inverse=np.full(len(nodes),-1,dtype=np.int64)
    inverse[vertices]=np.arange(len(vertices));t=inverse[tetra].T
    linear=MeshTet1(nodes[vertices].T,t,sort_t=False)
    mesh=MeshTet2.from_mesh(linear);element=mesh.dofs.element_dofs
    expected=np.asarray([[0,0,0],[1,0,0],[0,1,0],[0,0,1],
        [.5,0,0],[.5,.5,0],[0,.5,0],[0,0,.5],[.5,0,.5],[0,.5,.5]])
    if not np.array_equal(ElementTetP2().doflocs,expected) or element.shape!=raw.shape:
        raise ValueError('Independent P2 reference-node convention differs')
    sk_to_raw=np.full(mesh.dofs.N,-1,dtype=np.int64)
    for i in range(10):sk_to_raw[element[i]]=raw[i]
    if (np.any(sk_to_raw<0) or len(sk_to_raw)!=len(nodes)
            or len(np.unique(sk_to_raw))!=len(nodes) or not np.array_equal(sk_to_raw[element],raw)):
        raise ValueError('Shared quadratic nodes cannot be mapped bijectively')
    mesh=replace(mesh,doflocs=nodes[sk_to_raw].T)
    if not np.array_equal(sk_to_raw[mesh.dofs.element_dofs],raw):
        raise ValueError('Curved reconstruction changed element/node identities')
    raw_to_sk=np.empty_like(sk_to_raw);raw_to_sk[sk_to_raw]=np.arange(len(sk_to_raw))
    return mesh,sk_to_raw,raw_to_sk,vertices


def constraint_map(data,mesh,sk_to_raw,raw_to_sk,vertices,fixed_raw):
    """Encode u=t+theta cross (X-c) directly in nodal coordinates."""
    count=len(sk_to_raw);nv=len(vertices);owner=data['body_owner'][sk_to_raw]
    fixed=raw_to_sk[fixed_raw];free=np.flatnonzero((owner<0)&~np.isin(np.arange(count),fixed))
    if (np.any(owner[fixed]>=0) or len(data['nominal_centers_mm'])!=155
            or not np.array_equal(np.unique(owner[owner>=0]),np.arange(155))):
        raise ValueError('Rigid bodies or bonded-mask ownership differs')
    pvertices=data['pressure_vertices'];raw_to_vertex=np.full(len(sk_to_raw),-1,dtype=np.int64)
    raw_to_vertex[vertices]=np.arange(nv);pactive=raw_to_vertex[pvertices]
    if np.any(pactive<0):raise ValueError('Pressure node is not a mesh corner')
    body_start=3*len(free);pressure_start=body_start+6*155;ndof=pressure_start+len(pactive)
    rows=[];cols=[];values=[]
    def add(r,c,v):rows.append(np.asarray(r));cols.append(np.asarray(c));values.append(np.broadcast_to(v,np.asarray(r).shape))
    for i in range(3):add(i*count+free,i*len(free)+np.arange(len(free)),1.)
    selected=np.flatnonzero(owner>=0);body=owner[selected]
    r=mesh.doflocs[:,selected].T-data['nominal_centers_mm'][body]
    for i in range(3):add(i*count+selected,body_start+6*body+i,1.)
    for i,j,k,sign in [(0,1,2,1),(0,2,1,-1),(1,0,2,-1),(1,2,0,1),(2,0,1,1),(2,1,0,-1)]:
        add(i*count+selected,body_start+6*body+3+j,sign*r[:,k])
    add(3*count+pactive,pressure_start+np.arange(len(pactive)),1.)
    matrix=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                     shape=(3*count+nv,ndof)).tocsr();matrix.eliminate_zeros()
    return matrix,{'free':free,'fixed':fixed,'owner':owner,'body_start':body_start,
                   'pressure_start':pressure_start,'pressure_active':pactive,'ndof':ndof}


def assemble_blocks(mesh,mu,bulk,*,elements=None,order=9,threads=0):
    """Assemble the analytical dev-strain/pressure form in scalar blocks."""
    b2=Basis(mesh,ElementTetP2(),elements=elements,intorder=order)
    b1=Basis(mesh,ElementTetP1(),elements=elements,quadrature=(b2.X,b2.W))
    blocks=[[None]*4 for _ in range(4)]
    for i in range(3):
        for j in range(i,3):
            def component(u,v,w,i=i,j=j):
                diagonal=np.sum(u.grad*v.grad,axis=0) if i==j else 0.
                return mu*(diagonal+u.grad[i]*v.grad[j]-(2/3)*u.grad[j]*v.grad[i])
            value=asm(BilinearForm(component,nthreads=threads),b2)
            blocks[i][j]=value;blocks[j][i]=value.T if j!=i else value
        def pressure_displacement(p,v,w,i=i):return p*v.grad[i]
        value=asm(BilinearForm(pressure_displacement,nthreads=threads),b1,b2)
        blocks[i][3]=value;blocks[3][i]=value.T
    def pressure_mass(p,q,w):return -p*q/bulk
    blocks[3][3]=asm(BilinearForm(pressure_mass,nthreads=threads),b1)
    return bmat(blocks,format='csr'),b2,b1


def quadratic_energy(b2,b1,u,p,mu,bulk):
    gradient=np.asarray([b2.interpolate(v).grad for v in u])
    trace=np.trace(gradient,axis1=0,axis2=1)
    strain=.5*(gradient+gradient.swapaxes(0,1))
    deviator=strain-np.eye(3)[:,:,None,None]*trace[None,None]/3
    pressure=np.asarray(b1.interpolate(p))
    density=2*mu*np.sum(deviator*deviator,axis=(0,1))+2*pressure*trace-pressure*pressure/bulk
    return float(np.sum(density*b2.dx))


def tensor_patch_qualification(progress=None):
    mu=.079;bulk=394.9736666667102;rng=np.random.default_rng(20261212)
    linear=MeshTet1(np.array([[0,1,0,0],[0,0,1,0],[0,0,0,1]],dtype=float),np.arange(4)[:,None],sort_t=False)
    plain=MeshTet2.from_mesh(linear);points=plain.doflocs.copy();points[:,4]+=[.01,.015,.02]
    curved=replace(plain,doflocs=points)
    axis=np.array([1.,2.,3.]);axis/=np.linalg.norm(axis)
    cross=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0.]])
    rotation=np.eye(3)+np.sin(.3)*cross+(1-np.cos(.3))*(cross@cross)
    rotated=replace(curved,doflocs=rotation@points+np.array([4.,-2.,7.])[:,None])
    maximum=0.;invariance=0.;nullmax=0.;energies=[];last_u=last_p=None
    # Use identical nodal fields for curved/rotated isotropy checks.
    fields=[(rng.normal(size=(3,10))*.01,rng.normal(size=4)*.01) for _ in range(20)]
    for index,mesh in enumerate([plain,curved,rotated]):
        matrix,b2,b1=assemble_blocks(mesh,mu,bulk,order=9)
        if progress:progress(index+1,20*index)
        observed=[]
        for u,p in fields:
            if index==2:u=rotation@u
            x=np.concatenate([u.ravel(),p]);a=float(x@(matrix@x));b=quadratic_energy(b2,b1,u,p,mu,bulk)
            maximum=max(maximum,abs(a-b)/max(abs(a),abs(b),1e-20));observed.append(a)
        if progress:progress(index+1,20*(index+1))
        if index==2:invariance=max(abs(np.asarray(observed)-np.asarray(energies[1]))/np.maximum(abs(np.asarray(energies[1])),1e-20))
        energies.append(observed)
        for shift,theta in [(np.array([1.,-2.,.5]),np.zeros(3)),(np.zeros(3),np.array([.1,-.2,.3]))]:
            u=shift[:,None]+np.cross(theta,mesh.doflocs.T).T
            x=np.concatenate([u.ravel(),np.zeros(b1.N)])
            nullmax=max(nullmax,float(np.linalg.norm(matrix@x)/(max(np.linalg.norm(matrix.data)*np.linalg.norm(x),1e-30))))
    if maximum>1e-11 or invariance>1e-11 or nullmax>1e-11:
        raise ValueError('Independent tensor energy, isotropy or rigid-null patch failed')
    return {'synthetic_mixed_operator_assemblies':3,'tensor_energy_checks':60,
        'maximum_quadratic_energy_relative_difference':maximum,'rotation_invariance_relative_difference':float(invariance),
        'maximum_rigid_null_relative_residual':nullmax}
