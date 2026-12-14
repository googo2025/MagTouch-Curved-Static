"""Three-dimensional mixed Neo-Hookean elasticity and rigid obstacle forms."""

import ngsolve as ng


def mixed_space(mesh, displacement_constraints=("", "", "")):
    # Separate scalar spaces keep archived quadratic nodal numbering explicit.
    displacement = [ng.H1(mesh, order=2, dirichlet=boundary)
                    for boundary in displacement_constraints]
    return ng.FESpace([*displacement, ng.H1(mesh, order=1)])


def current_fields(displacement):
    gradient = ng.CoefficientFunction(tuple(ng.grad(value)[j] for value in displacement for j in range(3)),
                                      dims=(3, 3))
    F = ng.Id(3) + gradient
    J = ng.Det(F)
    current = ng.CoefficientFunction(tuple(position + increment for position, increment
                                           in zip((ng.x, ng.y, ng.z), displacement)))
    return F, J, current


def elastic_form(space, young, poisson, silicone=None, volume_order=3):
    ux, uy, uz, p = space.TrialFunction()
    F, J, _ = current_fields((ux, uy, uz))
    shear = young / (2 * (1 + poisson))
    bulk = young / (3 * (1 - 2 * poisson))
    shape_energy = shear / 2 * (J**(-2 / 3) * ng.InnerProduct(F, F) - 3)
    mixed_energy = shape_energy + p * (J - 1) - p**2 / (2 * bulk)
    form = ng.BilinearForm(space, symmetric=True, check_unused=False)
    region = {"definedon": silicone} if silicone is not None else {}
    form += ng.Variation(mixed_energy.Compile() * ng.dx(bonus_intorder=volume_order, **region))
    return form


def signed_gap(current, center, normal, depth, tip):
    point = current - ng.CoefficientFunction(tuple(center))
    axis = ng.CoefficientFunction(tuple(normal))
    axial = point * axis + depth
    r = point - (point * axis) * axis
    if tip["kind"] == "sphere":
        return ng.sqrt(ng.InnerProduct(r, r) + (axial - tip["radius_mm"])**2) - tip["radius_mm"]
    fillet = tip["fillet_mm"]
    radial = ng.sqrt(ng.InnerProduct(r, r) + 1e-24) - (tip["radius_mm"] - fillet)
    upper = fillet - axial
    maximum = ng.IfPos(radial - upper, radial, upper)
    r_positive = ng.IfPos(radial, radial, 0)
    z_positive = ng.IfPos(upper, upper, 0)
    outside = ng.IfPos(maximum, ng.sqrt(r_positive**2 + z_positive**2 + 1e-24), maximum)
    return outside - fillet


def add_obstacle(form, space, center, normal, depth, tip, penalty, boundary="contact", order=9):
    ux, uy, uz, _ = space.TrialFunction()
    _, _, current = current_fields((ux, uy, uz))
    gap = signed_gap(current, center, normal, depth, tip)
    potential = ng.IfPos(-gap, penalty / 2 * gap**2, 0)
    form += ng.Variation(potential.Compile() * ng.ds(boundary, bonus_intorder=order))
