"""Step 7 - Thin-film deposition: PVD, CVD and ALD filling a trench.

Method: a growing 2D level set whose local speed comes from ray casting.
speed = (1 - conformality) * (line-of-sight flux) + conformality.
PVD arrives in straight lines, so corners shadow the trench and it can pinch off
into a void. ALD is self-limiting and coats every exposed surface equally.
"""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from .levelset import grad_norm, signed_distance

CONFORMALITY = {"PVD": 0.0, "CVD": 0.7, "ALD": 1.0}


def make_trench(width=0.3, depth=0.6, pitch=0.8, dx=0.01, gas_h=0.4, base=0.1):
    """Return phi for a rectangular trench [um]."""
    nx, nz = int(round(pitch / dx)), int(round((gas_h + depth + base) / dx))
    X, Z = np.meshgrid((np.arange(nx) + 0.5) * dx - pitch / 2, (np.arange(nz) + 0.5) * dx)
    solid = (Z > gas_h) & ~((np.abs(X) < width / 2) & (Z < gas_h + depth))
    return signed_distance(solid, dx)


def line_of_sight_flux(phi, dx, n_angles=41):
    """Cosine-distributed flux on the local surface; 1 on an open flat field."""
    gas = phi <= 0
    nz, nx = phi.shape
    gz, gx = np.gradient(phi, dx)
    norm = np.hypot(gx, gz) + 1e-12
    gx, gz = gx / norm, gz / norm                      # points into the solid
    angles = (np.arange(n_angles) + 0.5) / n_angles * np.pi - np.pi / 2
    weights = np.cos(angles)
    x = np.arange(nx, dtype=float)
    flux = np.zeros_like(phi)
    for angle, w in zip(angles, weights):
        shift = np.tan(angle)
        # Sub-step shallow rays so that they cannot jump over thin walls.
        sub = int(np.ceil(abs(shift))) or 1
        visible = np.ones(nx)
        cosine = np.maximum(gx * np.sin(angle) + gz * np.cos(angle), 0)
        for row in range(nz):
            if row:
                for _ in range(sub):
                    visible = np.interp((x - shift / sub) % nx, np.arange(nx + 1),
                                        np.append(visible, visible[0]))
                    visible = visible * gas[row]
            flux[row] += w * visible * cosine[row]
    return flux / np.sum(weights * np.cos(angles))


def deposit(phi, thickness, dx=0.01, conformality=1.0):
    """Grow a film that is `thickness` [um] thick on the open field."""
    phi = phi.copy()
    steps = max(1, int(np.ceil(thickness / (0.4 * dx))))
    dt = thickness / steps
    for _ in range(steps):
        regions, _ = label(phi <= 0)
        connected = (regions == regions[0, 0]) & (regions > 0)  # sealed voids stop
        speed = conformality * connected.astype(float)
        if conformality < 1:
            speed += (1 - conformality) * line_of_sight_flux(phi, dx) * connected
        # Speed is only physical on the surface: extend it from the first gas layer
        # to the whole grid so that phi stays close to a distance function.
        surface = (phi <= 0) & binary_dilation(phi > 0)
        nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
        speed = speed[tuple(nearest)]
        phi += dt * speed * grad_norm(phi, dx, shrink=False)
    return phi


def void_area(phi, dx=0.01):
    """Area [um^2] of gas pockets sealed off from the chamber."""
    regions, _ = label(phi <= 0)
    return np.count_nonzero((regions > 0) & (regions != regions[0, 0])) * dx * dx


def field_thickness(phi, dx=0.01, gas_h=0.4):
    """Film thickness [um] on the flat field at the edge of the cell."""
    return gas_h - np.count_nonzero(phi[:, 0] <= 0) * dx


def step_coverage(phi, dx=0.01, gas_h=0.4, depth=0.6):
    """Film on the trench floor divided by film on the field."""
    gas = phi <= 0
    centre = phi.shape[1] // 2
    field = field_thickness(phi, dx, gas_h)
    floor = int(round((gas_h + depth) / dx))
    film = 0
    while film < floor and not gas[floor - 1 - film, centre]:
        film += 1
    return film * dx / field
