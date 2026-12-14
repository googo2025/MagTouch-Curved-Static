"""Two nonnested full-device quadratic Gmsh meshes around production resolution."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,time,hashlib,resource,traceback,sys,math,itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(ROOT):
 import gmsh,psutil
 from scipy.spatial import cKDTree
 from skfem import MeshTet1,ElementTetP2
 from skfem.assembly.dofs import Dofs
 p=json.loads((ROOT/'plan.json').read_text());os.sched_setaffinity(0,set(p['cpus'][:8]));st=time.perf_counter();ct=time.process_time()
 def state(stage,**kw):
  rss=psutil.Process().memory_info().rss
  if psutil.virtual_memory().available<8*2**30:raise RuntimeError('Insufficient memory')
  save(ROOT/'state.json',{'stage':stage,'at_unix':time.time(),'wall_seconds':time.perf_counter()-st,'CPU_seconds':time.process_time()-ct,'RSS_GiB':rss/2**30,**kw})
 for n,path in p['inputs'].items():assert sha(path)==p['input_sha256'][n],n
 with np.load(p['inputs']['mesh']) as z:centers=z['centers_mm'];frames=z['frames']
 assert centers.shape==(155,3)
 # Cubic Bernstein basis represents the determinant of a quadratic tet map.
 elem=ElementTetP2();ix=np.array([v for v in itertools.product(range(4),repeat=4) if sum(v)==3]);X=ix[:,1:].T/3
 L=np.vstack((1-X.sum(0),X));V=np.stack([math.factorial(3)/math.prod(math.factorial(int(j)) for j in v)*np.prod(L**v[:,None],axis=0) for v in ix],axis=1);invV=np.linalg.inv(V);D=np.stack([elem.lbasis(X,i)[1] for i in range(10)])
 iy=np.array([v for v in itertools.product(range(5),repeat=4) if sum(v)==4]);Y=iy[:,1:].T/4;Ly=np.vstack((1-Y.sum(0),Y));Vy=np.stack([math.factorial(3)/math.prod(math.factorial(int(j)) for j in v)*np.prod(Ly**v[:,None],axis=0) for v in ix],axis=1);Dy=np.stack([elem.lbasis(Y,i)[1] for i in range(10)])
 gmsh.initialize(['-nopopup'],readConfigFiles=False);gmsh.option.setNumber('General.Terminal',0);gmsh.logger.start();records=[]
 try:
  gmsh.model.add('paper1_local_contact_refinement');occ=gmsh.model.occ
  assert sha(p['geometry_brep'])==p['geometry_brep_sha256'];occ.importShapes(p['geometry_brep']);occ.synchronize();vols=gmsh.model.getEntities(3);assert len(vols)==156
  labels={};magnets=[];target=math.pi*2.5**2
  for _,tag in vols:
   volume=occ.getMass(3,tag)
   if abs(volume-target)/target<1e-9:
    center=np.asarray(occ.getCenterOfMass(3,tag));i=int(np.argmin(np.linalg.norm(centers-center,axis=1)));assert np.linalg.norm(centers[i]-center)<1e-7 and i not in labels.values();labels[tag]=i;magnets.append(tag)
  assert len(magnets)==155
  contact_points=[]
  for xyz in p['contact_centers_mm']:contact_points.append(occ.addPoint(*xyz))
  occ.synchronize();distance=gmsh.model.mesh.field.add('Distance');gmsh.model.mesh.field.setNumbers(distance,'PointsList',contact_points)
  threshold=gmsh.model.mesh.field.add('Threshold');gmsh.model.mesh.field.setNumber(threshold,'InField',distance);gmsh.model.mesh.field.setNumber(threshold,'SizeMax',3.84);gmsh.model.mesh.field.setNumber(threshold,'DistMin',2.5);gmsh.model.mesh.field.setNumber(threshold,'DistMax',6.5);gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
  for variant,local_h in p['levels']:
   scale=.8;gmsh.model.mesh.field.setNumber(threshold,'SizeMin',local_h)
   out=ROOT/variant;out.mkdir(exist_ok=False);gmsh.model.mesh.clear()
   for key in ('General.NumThreads','Mesh.MaxNumThreads1D','Mesh.MaxNumThreads2D','Mesh.MaxNumThreads3D'):gmsh.option.setNumber(key,len(p['cpus']))
   gmsh.option.setNumber('Mesh.Algorithm3D',10);gmsh.option.setNumber('Mesh.ElementOrder',1);gmsh.option.setNumber('Mesh.MeshSizeMin',min(local_h,.48*scale));gmsh.option.setNumber('Mesh.MeshSizeMax',4.8*scale);gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',max(12,round(15/scale)))
   points=gmsh.model.getBoundary([(3,t) for t in magnets],combined=False,oriented=False,recursive=True);gmsh.model.mesh.setSize(list(set((d,t) for d,t in points if d==0)),.8*scale)
   state('generating_full_device_mesh',variant=variant,scale=scale);gmsh.model.mesh.generate(3);state('linear_mesh_generated',variant=variant);gmsh.option.setNumber('Mesh.SecondOrderLinear',0);state('creating_quadratic_geometry',variant=variant);gmsh.model.mesh.setOrder(2)
   # A single, predeclared high-order elastic + optimization pass; no retry loop.
   state('high_order_elastic',variant=variant);gmsh.model.mesh.optimize('HighOrderElastic');state('high_order_optimization',variant=variant);gmsh.model.mesh.optimize('HighOrder');state('high_order_optimization_complete',variant=variant)
   gmsh.write(str(out/'full_device_p2.msh'));tags,coords,_=gmsh.model.mesh.getNodes();xyz=np.asarray(coords).reshape(-1,3);order=np.argsort(tags);tags=np.asarray(tags)[order];xyz=xyz[order]
   allconn=[];domains=[]
   for d,t in vols:
    types,ets,conns=gmsh.model.mesh.getElements(3,t);assert list(types)==[11]
    a=np.asarray(conns[0],dtype=np.int64).reshape(-1,10);allconn.append(a);domains.extend([labels.get(t,-1)]*len(a))
   conn=np.concatenate(allconn);domain=np.asarray(domains,dtype=np.int32);N=len(conn)
   if N>p['mesh_census_max_cells']:raise RuntimeError(f'Finite nonnested mesh census exceeded {N}')
   corners=np.unique(conn[:,:4]);vertices=xyz[np.searchsorted(tags,corners)];tets=np.searchsorted(corners,conn[:,:4]);mesh=MeshTet1(vertices.T,tets.T);e=Dofs(mesh,ElementTetP2()).element_dofs
   nodepos=np.full((e.max()+1,3),np.nan);nodepos[:len(vertices)]=vertices
   # Match reference corner/edge ownership, never nearest curved-node distance.
   props=gmsh.model.mesh.getElementProperties(11);ref=np.asarray(props[4]).reshape(10,3);pairs=[]
   for j in range(4,10):
    candidates=[(a,b) for a,b in itertools.combinations(range(4),2) if np.linalg.norm(ref[j]-(ref[a]+ref[b])/2)<1e-12];assert len(candidates)==1;pairs.append(candidates[0])
   edgekeys=[];edgetags=[]
   for j,(a,b) in enumerate(pairs):edgekeys.append(np.sort(np.column_stack((tets[:,a],tets[:,b])),axis=1));edgetags.append(conn[:,j+4])
   keys=np.concatenate(edgekeys);midtags=np.concatenate(edgetags);dtype=np.dtype([('a',np.int64),('b',np.int64)]);kv=np.ascontiguousarray(keys.astype(np.int64)).view(dtype).ravel();sort=np.argsort(kv);same=kv[sort][1:]==kv[sort][:-1];assert np.all(midtags[sort][1:][same]==midtags[sort][:-1][same]);first=np.r_[True,~same];unique=sort[first]
   edgeview=np.ascontiguousarray(mesh.edges.T.astype(np.int64)).view(dtype).ravel();at=np.searchsorted(kv[unique],edgeview);assert np.array_equal(kv[unique][at],edgeview)
   nodepos[len(vertices):]=xyz[np.searchsorted(tags,midtags[unique][at])];assert np.isfinite(nodepos).all()
   # If MeshTet1 changes local corner order, element_dofs is its authoritative numbering.
   assert np.array_equal(mesh.t,tets.T),'Unexpected corner renumbering'
   coefficients_min=float('inf');recon_max=0.
   for start in range(0,N,512):
    nodes=nodepos[e[:,start:start+512].T];j=np.einsum('caj,aiq->cqji',nodes-nodes[:,:1],D);det=np.linalg.det(j);co=det@invV.T;check=np.linalg.det(np.einsum('caj,aiq->cqji',nodes-nodes[:,:1],Dy));recon=float((np.abs(co@Vy.T-check).max(axis=1)/np.maximum(np.abs(check).max(axis=1),1e-300)).max());recon_max=max(recon_max,recon);coefficients_min=min(coefficients_min,float(co.min()))
    if coefficients_min<=1e-12 or recon_max>1e-10:raise RuntimeError(f'Full quadratic mesh Jacobian certificate failed: {variant} {coefficients_min} {recon_max}')
    if start%8192==0:state('certifying_every_quadratic_tet',variant=variant,cells_complete=min(start+512,N),cells=N)
   owner=np.full(len(nodepos),-1,dtype=np.int32)
   for body in range(155):
    ids=np.unique(e[:,domain==body]);assert len(ids)>0 and np.all(owner[ids]<0);owner[ids]=body
   free=np.flatnonzero(owner<0);pressure=np.unique(tets[domain==-1]);dofs=3*len(free)+930+len(pressure)
   np.savez_compressed(out/'mesh.npz',nodes_mm=nodepos,tetrahedra=tets,magnet_source_index=domain,scalar_P2_element_dofs=e,body_owner=owner,free_scalar=free,pressure_vertices=pressure,nominal_centers_mm=centers,nominal_frames=frames)
   rec={'variant':variant,'size_scale':scale,'local_target_mm':local_h,'tetrahedra':N,'matrix_cells':int((domain==-1).sum()),'scalar_P2_nodes':len(nodepos),'constrained_mixed_DOF_before_clamp':dofs,'minimum_Jacobian_Bernstein_coefficient':coefficients_min,'Jacobian_reconstruction_relative_max':recon_max,'geometry_SHA256':sha(out/'mesh.npz'),'same_exact_CAD_geometry':True,'nonnested':True};save(out/'qualification.json',rec);records.append(rec);state('mesh_qualified',**rec)
   if dofs>p['mesh_census_max_DOF']:raise RuntimeError(f'Mixed DOF finite census exceeded {dofs}')
  save(ROOT/'qualification_report.json',{'status':'LOCAL_CONTACT_QUADRATIC_MESHES_QUALIFIED','meshes':records,'new_FEM_solves':0,'new_field_calls':0,'wall_seconds':time.perf_counter()-st,'CPU_seconds':time.process_time()-ct,'peak_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024});state('qualification_complete',new_meshes=len(records))
 finally:
  (ROOT/'gmsh.log').write_text('\n'.join(gmsh.logger.get()));gmsh.logger.stop();gmsh.finalize()
