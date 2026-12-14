"""Analytical mixed Piola stress and finite-rotation variation, no NGSolve."""
import numpy as np
from scipy.spatial.transform import Rotation


def energy(F,p,mu,bulk):
    J=np.linalg.det(F);I1=np.sum(F*F,axis=(-2,-1))
    return .5*mu*(J**(-2/3)*I1-3)+p*(J-1)-p*p/(2*bulk)


def stress(F,p,mu,bulk):
    J=np.linalg.det(F);I1=np.sum(F*F,axis=(-2,-1));inverse_T=np.linalg.inv(F).swapaxes(-1,-2)
    P=mu*J[...,None,None]**(-2/3)*(F-I1[...,None,None]*inverse_T/3)+p[...,None,None]*J[...,None,None]*inverse_T
    return P,J-1-p/bulk,J


def left_jacobian(theta):
    theta=np.asarray(theta);a=float(np.linalg.norm(theta));x,y,z=theta
    S=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    if a<1e-6:
        first=.5-a*a/24+a**4/720;second=1/6-a*a/120+a**4/5040
    else:first=(1-np.cos(a))/a**2;second=(a-np.sin(a))/a**3
    return np.eye(3)+first*S+second*(S@S)


def constitutive_and_rotation_patch():
    mu=.079;bulk=394.9736666667102;h=1e-25;maximum=0.
    states=[(np.eye(3),0.),(np.diag([.95,1.02,1.01]),.015),
        (np.eye(3)+np.array([[0,.04,0],[0,0,0],[0,0,0]]),-.01),
        (Rotation.from_rotvec([.1,.05,-.08]).as_matrix(),0.)]
    for F,p in states:
        P,g,J=stress(F,np.asarray(p),mu,bulk)
        for i in range(3):
            for j in range(3):
                perturbed=F.astype(complex);perturbed[i,j]+=1j*h
                derivative=float(np.imag(energy(perturbed,p,mu,bulk))/h)
                maximum=max(maximum,abs(derivative-P[i,j]))
        maximum=max(maximum,abs(float(np.imag(energy(F,p+1j*h,mu,bulk))/h)-g))
    rotation_max=0.;r=np.array([1.2,-.8,.4]);step=2.5e-6
    for theta in [np.zeros(3),np.array([.02,-.01,.015]),np.array([.15,.1,-.08])]:
        rotated=Rotation.from_rotvec(theta).apply(r);x,y,z=rotated
        S=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        analytic=-S@left_jacobian(theta)
        for axis in range(3):
            increment=np.eye(3)[axis]*step
            derivative=(Rotation.from_rotvec(theta+increment).apply(r)-Rotation.from_rotvec(theta-increment).apply(r))/(2*step)
            rotation_max=max(rotation_max,float(np.max(abs(derivative-analytic[:,axis]))))
    if maximum>1e-11 or rotation_max>1e-8:raise RuntimeError('Independent finite-stress or finite-rotation derivative patch failed')
    return {'uniform_software_states':4,'complex_step_energy_derivatives':40,
        'maximum_stress_or_pressure_derivative_absolute_difference':float(maximum),
        'finite_rotation_derivative_directions':9,'maximum_rotation_derivative_absolute_mm':rotation_max}
