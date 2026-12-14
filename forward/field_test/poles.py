import numpy as np

def disc_nodes(n_radial, n_azimuth):
    radius = 2.5
    nodes, weights = np.polynomial.legendre.leggauss(n_radial)
    r = radius * (nodes + 1) / 2
    theta = 2 * np.pi * np.arange(n_azimuth) / n_azimuth
    points = np.stack(np.broadcast_arrays(r[:, None] * np.cos(theta), r[:, None] * np.sin(theta)), axis=-1)
    area = np.broadcast_to(radius * np.pi / n_azimuth * (weights * r)[:, None], points.shape[:-1])
    return (points.reshape(-1, 2), area.ravel() * 1000000.0 / (4 * np.pi))

def disc_field(points, rule):
    xy, area = rule
    dx = points[:, 0, None] - xy[None, :, 0]
    dy = points[:, 1, None] - xy[None, :, 1]
    rho2 = dx ** 2 + dy ** 2
    field = np.zeros_like(points)
    for face, sign in ((0.5, 1), (-0.5, -1)):
        dz = points[:, 2, None] - face
        weighted = sign * area / (rho2 + dz ** 2) ** 1.5
        field += np.column_stack(((dx * weighted).sum(axis=1), (dy * weighted).sum(axis=1), (dz * weighted).sum(axis=1)))
    return field

def independent_world(centers, frames, sensors, signs, rule):
    total = np.zeros_like(sensors)
    minimum_clearance = np.inf
    for center, frame, sign in zip(centers, frames, signs):
        points = (sensors - center) @ frame
        radial = np.hypot(points[:, 0], points[:, 1])
        clearance = np.hypot(np.maximum(radial - 2.5, 0), np.maximum(abs(points[:, 2]) - 0.5, 0))
        minimum_clearance = min(minimum_clearance, float(min(clearance)))
        if min(clearance) <= 0:
            raise ValueError('Hall coordinate inside a magnet')
        total += sign * (disc_field(points, rule) @ frame.T)
    return (total, minimum_clearance)
