"""Finite nonlinear equilibrium oracle for the bounded local inverse."""
from pathlib import Path
import time
import ngsolve as ng
import numpy as np
import grid_audit_core as core
from inverse_forward_core import StateLocalForward, MagneticReadout
from intrinsic_surface import xyz_from_chart, surface_field_sensitivity
from physical_inverse_search import PhysicalEvaluationFailure
from query_mesh_context import prepare_query_context
from surface_trace import outer_surface_probe


class NonlinearOracle:
    def __init__(self, project, physics, cpus, directory, initial_chart, progress,
                 *, maximum_evaluations, maximum_gradients, maximum_magnetic_calls):
        self.directory=Path(directory);self.directory.mkdir()
        self.progress=progress;self.initial=np.asarray(initial_chart,float)
        self.maximum_evaluations=maximum_evaluations;self.maximum_gradients=maximum_gradients
        self.rows=[];self.attempts=[];self.gradients=[];self.warm=[]
        self.counts={'evaluation_attempts':0,'nonlinear_invocations':0,'accepted_equilibria':0,
                     'Newton_factorizations':0,'Newton_linear_solves':0,'gradient_factorizations':0,'gradient_linear_solves':0}
        self.times={'Newton_factorization_seconds':0.,'Newton_linear_solve_seconds':0.}
        self.engine=StateLocalForward(project,physics,cpus,self.directory/'compiler',progress,context_factory=prepare_query_context)
        self.magnetic=MagneticReadout(project,physics,self.engine.data,maximum_magnetic_calls)
        self.original_solve=self.engine.direct['solve_step']
        self.original_factor=self.original_solve.__globals__['Pardiso']
        owner=self
        class TimedFactor:
            def __init__(self,*args,**kwargs):
                t=time.perf_counter();self.factor=owner.original_factor(*args,**kwargs)
                owner.times['Newton_factorization_seconds']+=time.perf_counter()-t
                owner.counts['Newton_factorizations']+=1
            def solve(self,rhs):
                t=time.perf_counter();result=self.factor.solve(rhs)
                owner.times['Newton_linear_solve_seconds']+=time.perf_counter()-t
                owner.counts['Newton_linear_solves']+=1
                return result
            def close(self):self.factor.close()
        self.original_solve.__globals__['Pardiso']=TimedFactor

    def record(self):
        core.write(self.directory/'actual_dose.json',{'counts':self.counts,'timed_backend':self.times,
            'magnetic_calls':self.magnetic.calls,'evaluations':self.rows,'attempts':self.attempts,'gradients':self.gradients})

    def evaluate(self, chart, condition):
        a=np.asarray(chart,float);force,sigma=condition
        if np.linalg.norm(a-self.initial)>1.+1e-9:raise ValueError('Query exceeded registered candidate-mesh radius')
        if self.counts['evaluation_attempts']>=self.maximum_evaluations:
            raise RuntimeError('Physical oracle total evaluation budget exhausted')
        self.counts['evaluation_attempts']+=1;number=self.counts['evaluation_attempts']
        folder=self.directory/('evaluation_%02d'%number);folder.mkdir()
        # Warm only from an actual qualified state on this exact mesh and sigma.
        choices=[v for v in self.warm if v['sigma_mm']==sigma]
        warm=min(choices,key=lambda v:(np.linalg.norm(v['chart']-a),abs(v['force_N']-force),v['evaluation'])) if choices else None
        state=warm['state'] if warm else self.engine.model.zeros()
        start=warm['chart'] if warm else a
        starting_force=warm['force_N'] if warm else 0.
        fraction,jump=0.,1.;began=time.perf_counter();before=len(self.attempts)
        try:
            for attempt in range(1,25):
                step=min(1.,fraction+jump);position=start+(a-start)*step
                load_force=starting_force+(force-starting_force)*step
                self.engine.set_load(xyz_from_chart(position),load_force,sigma)
                self.counts['nonlinear_invocations']+=1
                def event(stage,**detail):
                    self.progress(stage,physical_evaluation=number,continuation_fraction=step,
                        actual_load=self.engine.current_load,latest=detail,counts=dict(self.counts))
                try:
                    with ng.TaskManager():
                        trial,iterations,residual=self.original_solve(self.engine.form,self.engine.mixed,
                            self.engine.model,state,self.engine.mesh,self.engine.settings,event)
                    _,_,_,gates=self.engine.validate(trial)
                except RuntimeError as error:
                    self.attempts.append({'evaluation':number,'attempt':attempt,'fraction':step,
                        'load':dict(self.engine.current_load),'failure':repr(error)})
                    self.record();jump*=.5
                    if jump<1/64:raise PhysicalEvaluationFailure('Original continuation failed: '+str(error)) from error
                    continue
                state=trial;fraction=step;self.counts['accepted_equilibria']+=1
                pose=folder/('accepted_%02d_pose.npz'%attempt)
                self.engine.direct['output_motion'](pose,state,self.engine.data)
                self.attempts.append({'evaluation':number,'attempt':attempt,'fraction':fraction,
                    'load':dict(self.engine.current_load),'iterations':iterations,'residual':residual,
                    'physical_checks':gates,'pose_path':str(pose.relative_to(self.directory)), 'pose_sha256':core.sha(pose)})
                self.record()
                if fraction==1.:break
                jump=min(1-fraction,1.5*jump)
            else:raise PhysicalEvaluationFailure('Original24attempt target budget exhausted')
            # Check full equilibrium again only through the original validator;
            # a source/IO error outside the solve is never a search backtrack.
            self.engine.set_load(xyz_from_chart(a),force,sigma)
            self.engine.validate(state)
            try:lo,hi,ratio=self.magnetic.pair(state,'physical_inverse_evaluation')
            except RuntimeError as error:
                raise PhysicalEvaluationFailure('Original magnetic quadrature failed: '+str(error)) from error
            point,trace=outer_surface_probe(self.engine.mesh,self.engine.current_load['xyz_mm'],
                                            self.engine.current_load['outward_normal'])
            normal=np.asarray(self.engine.current_load['outward_normal'])
            depth=-float(np.asarray([u(point) for u in self.engine.mixed.components[:3]])@normal)
            if not np.isfinite(depth):raise RuntimeError('Nonfinite actual surface trace')
            fieldfile=folder/'fields.npz';np.savez_compressed(fieldfile,order48=lo,order96=hi)
            record={'evaluation':number,'disposition':'qualified_physical_evaluation','chart_mm':a.tolist(),
                'load':dict(self.engine.current_load),'actual_depth_mm':depth,'outside_depth_scope':not 0<=depth<=2,
                'field_gate_ratio':ratio,'surface_trace':trace,'physical_checks':gates,
                'field_path':str(fieldfile.relative_to(self.directory)),'field_sha256':core.sha(fieldfile),
                'wall_seconds':time.perf_counter()-began,'original_Newton_attempts':len(self.attempts)-before,
                'final_pose_path':self.attempts[-1]['pose_path'],'final_pose_sha256':self.attempts[-1]['pose_sha256']}
            value={'field':hi,'actual_depth_mm':depth,'state':state,'chart':a.copy(),'force_N':force,'sigma_mm':sigma,
                   'evaluation':number,'record':record}
            self.warm.append(value);self.rows.append(record);self.record()
            return value
        except PhysicalEvaluationFailure as error:
            self.rows.append({'evaluation':number,'disposition':'physical_failure_preserved','error':str(error),
                              'chart_mm':a.tolist(),'force_N':force,'sigma_mm':sigma,'wall_seconds':time.perf_counter()-began})
            self.record();raise

    def jacobian(self,value):
        if len(self.gradients)>=self.maximum_gradients:raise RuntimeError('Physical gradient budget exhausted')
        engine=self.engine;engine.set_load(xyz_from_chart(value['chart']),value['force_N'],value['sigma_mm'])
        full,mapping,arms,gates=engine.validate(value['state'])
        matrix,info=engine.tangent(value['state'],full,mapping,arms)
        h,hcheck=self.magnetic.derivative(value['state']);factor=None
        owner=self
        try:
            factor=self.original_factor(matrix,threads=len(engine.cpus));self.counts['gradient_factorizations']+=1
            class Counter:
                def solve(self,rhs):
                    owner.counts['gradient_linear_solves']+=1
                    return factor.solve(rhs)
            jacobian,checks,arrays=surface_field_sensitivity(engine,value['state'],h,Counter(),matrix)
        finally:
            if factor is not None:factor.close()
        file=self.directory/('gradient_%02d.npz'%(len(self.gradients)+1))
        np.savez_compressed(file,magnetic_rigid_jacobian=h,intrinsic_field_jacobian=jacobian,**arrays)
        self.gradients.append({'at_evaluation':value['evaluation'],'tangent':info,'magnetic_derivative_checks':hcheck,
            'implicit_sensitivity':checks,'arrays_path':str(file.relative_to(self.directory)),'arrays_sha256':core.sha(file)})
        self.record();return jacobian

    def close(self):
        self.original_solve.__globals__['Pardiso']=self.original_factor
        self.record()
