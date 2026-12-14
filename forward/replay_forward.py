"""Portable, bounded reproduction of one opened fully bonded finite-FEM case.

Run from any working directory. The bundle carries the native scientific source,
mesh, P2 mapping, bonded mask, initial state and independently verified reference.
The example is not a new independent test or a measured sensor validation.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time

for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path)
    parser.add_argument('--mode',choices=['check','replay','solve'],default='replay')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--cpus',default='',help='Linux logical CPU numbers supplied by the caller')
    parser.add_argument('--mkl-library',default='libmkl_rt.so.2')
    args=parser.parse_args();root=args.bundle.resolve(strict=True)
    manifest=json.loads((root/'forward_manifest.json').read_text())
    if manifest.get('scope') not in ('opened_Ecoflex5_bonded_F3N_sigma3_finite_example','site_condition'):
        raise ValueError('Wrong portable forward scope')
    for rel,pin in manifest['files'].items():
        path=(root/rel).resolve(strict=True)
        if not path.is_relative_to(root) or sha(path)!=pin:
            raise ValueError('Portable input differs: '+rel)
    if args.mode=='check':
        print(json.dumps({'stage':'portable_forward_inputs_verified','files':len(manifest['files']),
                          'new_equilibria':0,'new_B_calls':0}));return
    if args.output is None:parser.error('--output is required for a numerical reproduction')
    output=args.output.resolve();output.mkdir(exist_ok=False)
    ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
    (output/'identity.json').write_text(json.dumps({'pid':os.getpid(),'ticks':ticks,
        'entry_sha256':sha(__file__),'forward_manifest_sha256':sha(root/'forward_manifest.json')})+'\n')
    cpus=[int(v) for v in args.cpus.split(',')] if args.cpus else sorted(os.sched_getaffinity(0))[:1]
    if not cpus or not set(cpus)<=os.sched_getaffinity(0):raise ValueError('Invalid CPU affinity')
    os.sched_setaffinity(0,set(cpus));os.environ['MAGTOUCH_MKL_LIBRARY']=args.mkl_library
    sys.path.insert(0,str(root/'native'))
    import ngsolve as ng
    import numpy as np
    from scipy.sparse import load_npz
    from scipy.spatial.transform import Rotation
    from surface_trace import outer_surface_probe
    from magnetic_core import contributions
    ng.SetNumThreads(len(cpus));before=time.monotonic();cpu_before=time.process_time()
    actual={'new_equilibria':0,'Newton_calls':0,'Newton_iterations':0,'new_B_calls':0}
    settings=manifest['solver']|{'threads':len(cpus)}
    def status(stage,**values):
        item={'stage':stage,'mode':args.mode,'counts':actual.copy(),**values}
        temporary=output/'status.pending.json';temporary.write_text(json.dumps(item)+'\n')
        temporary.replace(output/'status.json')
        with (output/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(item|{'elapsed_s':time.monotonic()-before})+'\n')
    try:
        status('building_portable_finite_context')
        direct=runpy.run_path(str(root/'native/solve.py'))
        data=direct['load_quadratic_archive'](root/'inputs/mesh.npz')
        center=np.asarray(manifest['center_mm']);normal=np.asarray(manifest['normal'])
        mesh,_,basal=direct['build_netgen'](data,center,4)
        with np.load(root/'inputs/fixed_nodes.npz',allow_pickle=False) as a:fixed=a['fixed_scalar_nodes'].copy()
        if not len(fixed) or np.setdiff1d(basal,fixed).size:raise ValueError('Bonded/basal mask differs')
        space=direct['mixed_space'](mesh);transfer=load_npz(root/'inputs/nodal_to_h1.npz')
        pressure=space.components[3]
        maps=np.fromiter((pressure.GetDofNrs(ng.NodeId(ng.VERTEX,i))[0] for i in range(mesh.nv)),dtype=np.int64)
        model=direct['RigidReduction'](data,transfer,fixed,maps,pressure.ndof);mixed=ng.GridFunction(space)
        statefile='initial_pose.npz' if args.mode=='solve' else 'reference_pose.npz'
        with np.load(root/'inputs'/statefile,allow_pickle=False) as a:
            if (not np.array_equal(a['source_centers_mm'],data['nominal_centers_mm'])
                    or not np.array_equal(a['nominal_frames'],data['nominal_frames'])):
                raise ValueError('Saved pose/mesh magnet identity differs')
            state=replace(model.zeros(),displacement=a['displacement_free_mm'].copy(),
                translation=a['moved_centers_mm']-a['source_centers_mm'],
                rotation=a['moved_frames']@a['nominal_frames'].transpose(0,2,1),pressure=a['pressure_MPa'].copy())
        target,trace=outer_surface_probe(mesh,center,normal,**manifest['surface_readout_rule'])
        material=manifest['material'];domain=mesh.Materials('silicone');surface=mesh.Boundaries('outer|contact')
        # The unchanged native elastic-form function is compiled, with the same
        # native compilation used by the original A159 producer.
        import ast
        source=(root/'native/mixed_form.py').read_text()
        definition=next(ast.get_source_segment(source,n) for n in ast.parse(source).body
                        if isinstance(n,ast.FunctionDef) and n.name=='elastic_form')
        if definition.count('mixed_energy.Compile()')!=1:raise ValueError('Native compile anchor differs')
        namespace=dict(direct['elastic_form'].__globals__)
        definition=definition.replace('def elastic_form(','def native_form(',1).replace(
            'mixed_energy.Compile()','mixed_energy.Compile(realcompile=True,maxderiv=2,wait=True)')
        os.environ['TMPDIR']=str(output/'compiler_temporary');Path(os.environ['TMPDIR']).mkdir()
        os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
        exec(compile(definition,'portable-unchanged-native-energy','exec'),namespace)
        status('compiling_portable_material')
        form=namespace['native_form'](space,material['young_MPa'],material['poisson'],domain)
        coefficient=ng.Parameter(0.);nd=ng.specialcf.normal(3);axis=ng.CoefficientFunction(tuple(normal))
        distance=ng.CoefficientFunction((ng.x,ng.y,ng.z))-ng.CoefficientFunction(tuple(center))
        shape=ng.exp(-ng.InnerProduct(distance,distance)/(2*manifest['sigma_mm']**2))
        ux,uy,uz,_=space.TrialFunction();work=coefficient*shape*ng.InnerProduct(nd,ng.CoefficientFunction((ux,uy,uz)))
        form+=ng.Variation(work.Compile()*ng.ds('outer|contact',bonus_intorder=14))
        projection=ng.Integrate(shape*ng.InnerProduct(nd,axis),mesh,definedon=surface,order=20)
        if projection<=0:raise ValueError('Nonpositive force normalization')
        if args.mode=='solve':
            fraction,jump,attempts=0.,1.,0
            while fraction<1:
                attempts+=1
                if attempts>24:raise RuntimeError('Original finite continuation budget exhausted')
                step=min(1.,fraction+jump)
                coefficient.Set((manifest['initial_force_N']+step*(manifest['force_N']-manifest['initial_force_N']))/projection)
                actual['Newton_calls']+=1
                def log(stage,**detail):
                    if stage=='assembling_tangent':actual['Newton_iterations']+=1
                    status(stage,force_fraction=step,**detail)
                try:
                    with ng.TaskManager():
                        state,_,_=direct['solve_step'](form,mixed,model,state,mesh,settings,log)
                except RuntimeError as error:
                    status('continuation_attempt_failed',force_fraction=step,error=str(error));jump*=.5
                    if jump<.015625:raise
                    continue
                fraction=step;jump=min(1-fraction,jump*1.5)
            actual['new_equilibria']=1
        coefficient.Set(manifest['force_N']/projection);direct['assign'](mixed,model,state)
        # Recheck against the interpreted material residual, as the producer did.
        interpreted=direct['elastic_form'](space,material['young_MPa'],material['poisson'],domain)
        interpreted+=ng.Variation(work.Compile()*ng.ds('outer|contact',bonus_intorder=14))
        residual=mixed.vec.CreateVector();interpreted.Apply(mixed.vec,residual)
        reduced=float(np.linalg.norm(model.jacobian(state)[0].T@residual.FV().NumPy()))
        if reduced>settings['absolute_residual_N']:raise ValueError('Original interpreted equilibrium gate failed')
        nodal=transfer.T@residual.FV().NumPy()[:3*transfer.shape[0]].reshape(3,transfer.shape[0]).T
        applied=-coefficient.Get()*np.asarray(list(ng.Integrate(shape*nd,mesh,definedon=surface,order=20)))
        balance=float(np.linalg.norm(nodal[fixed].sum(0)+applied)/manifest['force_N'])
        if balance>manifest['maximum_force_balance_relative']:raise ValueError('Original force-balance gate failed')
        F,J,_=direct['current_fields'](mixed.components[:3]);points=mesh.MapToAllElements(ng.IntegrationRule(ng.TET,4),domain)
        minimum_j=float(np.min(np.asarray(J(points))))
        if minimum_j<=0:raise ValueError('Nonpositive sampled Jacobian')
        depth=-float(np.asarray([v(target) for v in mixed.components[:3]])@normal)
        with np.load(root/'inputs/reference_pose.npz',allow_pickle=False) as a:
            center_difference=float(np.max(abs(data['nominal_centers_mm']+state.translation-a['moved_centers_mm'])))
            frame_difference=float(np.max(abs(state.rotation@data['nominal_frames']-a['moved_frames'])))
        tolerance=manifest['roundtrip_tolerances']
        if (abs(depth-manifest['reference_depth_mm'])>tolerance['position_absolute_mm']
            or center_difference>tolerance['position_absolute_mm'] or frame_difference>tolerance['frame_absolute']):
            raise ValueError('Portable finite solution differs from accepted reference')
        status('portable_state_verified',normal_deflection_mm=depth,reduced_mixed_residual=reduced)
        geometry=json.loads((root/'inputs/magnetic_plan.json').read_text());layout=geometry['layouts']['original17']
        with np.load(root/'inputs/magnetic_geometry.npz',allow_pickle=False) as a:
            centers=a['centers_mm'];frames=a['frames'];sensors=a['sensors_mm'][layout];axes=a['sensor_frames'][layout]
            signs=a['polarities'][geometry['polarity_names'].index('checker')]
        if not np.array_equal(centers,data['nominal_centers_mm']) or not np.array_equal(frames,data['nominal_frames']):
            raise ValueError('Mechanical/magnetic geometry differs')
        fields={}
        for order in [48,96]:
            rest=contributions(centers,frames,sensors,order=order);actual['new_B_calls']+=1
            loaded=contributions(centers+state.translation,state.rotation@frames,sensors,order=order);actual['new_B_calls']+=1
            fields['order'+str(order)]=np.einsum('sij,si->sj',axes,np.einsum('m,msi->si',signs,loaded-rest)).ravel()
        lo,hi=fields['order48'],fields['order96']
        ratio=float(np.max(abs(lo-hi)/(1e-8+1e-4*np.maximum(abs(lo),abs(hi)))))
        with np.load(root/'inputs/reference_fields.npz',allow_pickle=False) as a:
            difference=max(float(np.max(abs(fields[k]-a[k]))) for k in fields)
            roundtrip=max(float(np.max(abs(fields[k]-a[k])/(tolerance['field_absolute_uT_per_T']
                +tolerance['relative']*np.maximum(abs(fields[k]),abs(a[k]))))) for k in fields)
        if ratio>1 or roundtrip>1:
            raise ValueError('Native 48/96 gate or reference-field roundtrip failed')
        direct['output_motion'](output/'reproduced_pose.npz',state,data)
        np.savez_compressed(output/'reproduced_fields.npz',**fields)
        report={'stage':'portable_finite_forward_reproduction_complete','mode':args.mode,'counts':actual,
            'mesh_elements':mesh.ne,'reduced_dofs':model.ndof,'normal_deflection_mm':depth,
            'minimum_J_at_Q4':minimum_j,'force_balance_relative':balance,'interpreted_mixed_residual':reduced,
            'maximum_magnet_center_difference_mm':center_difference,'maximum_magnet_frame_difference':frame_difference,
            'maximum_field_difference_uT_per_T':difference,'field_quadrature_gate_ratio':ratio,'surface_trace':trace,
            'field_roundtrip_tolerance_ratio':roundtrip,
            'wall_seconds':time.monotonic()-before,'CPU_seconds':time.process_time()-cpu_before,
            'peak_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,'actual_cpus':cpus,
            'TEST_fields_read':0,'training_updates':0,'independent_localization_test':False,
            'scope':'Opened method example and portable solver/readout reproduction, not additional scientific sample or independent physical validation.'}
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n');status(report['stage'])
        print(json.dumps(report))
    except Exception as error:
        status('failed_preserved',error=type(error).__name__+': '+str(error));raise


if __name__=='__main__':main()
