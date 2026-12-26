"""Step 6 - Annealing: dopant diffusion and junction formation.

Method: an implicit finite-volume solver for dC/dt = d/dz (D(C) dC/dz), solved as
a tridiagonal system. D rises with doping (extrinsic diffusion), which gives
heavily doped junctions their box-like shape. Transient-enhanced diffusion, dopant
clustering and segregation into oxide are not modelled.
"""
import numpy as np
from scipy.linalg import solve_banded
from .constants import K_B, kelvin

# D = D0 exp(-E0/kT) + D1 exp(-E1/kT) * (n/ni)   [cm^2/s, eV]
DIFFUSIVITY = {
    "B": ((0.037, 3.46), (0.72, 3.46)),
    "P": ((3.85, 3.66), (4.44, 4.00)),
    "As": ((0.066, 3.44), (12.0, 4.05)),
}


def intrinsic_carriers(temp_c):
    t = kelvin(temp_c)
    return 3.9e16 * t ** 1.5 * np.exp(-0.605 / (K_B * t))


def diffusivity(species, temp_c, conc=0.0):
    """Diffusivity [cm^2/s]; pass a concentration for the extrinsic enhancement."""
    (d0, e0), (d1, e1) = DIFFUSIVITY[species]
    kt = K_B * kelvin(temp_c)
    ni = intrinsic_carriers(temp_c)
    half = 0.5 * np.asarray(conc, float) / ni
    return d0 * np.exp(-e0 / kt) + d1 * np.exp(-e1 / kt) * (half + np.sqrt(half ** 2 + 1))


def anneal(conc, dz_nm, seconds, temp_c, species="B", steps=100, extrinsic=True):
    """Diffuse a profile with sealed (zero-flux) boundaries, so dose is conserved."""
    c = np.array(conc, float)
    dt = seconds / steps
    r = dt / (dz_nm * 1e-7) ** 2
    for _ in range(steps):
        d = np.broadcast_to(diffusivity(species, temp_c, c if extrinsic else 0.0), c.shape)
        face = r * 0.5 * (d[1:] + d[:-1])
        band = np.zeros((3, len(c)))
        band[0, 1:] = -face
        band[2, :-1] = -face
        band[1] = 1.0
        band[1, :-1] += face
        band[1, 1:] += face
        c = solve_banded((1, 1), band, c)
    return c


def junction_depth(z_nm, conc, background):
    """Deepest crossing of the background doping [nm], log-interpolated."""
    above = np.flatnonzero(conc > background)
    if not len(above) or above[-1] + 1 >= len(conc):
        return np.nan
    i = above[-1]
    lo, hi = np.log(conc[i]), np.log(max(conc[i + 1], 1e-30))
    return z_nm[i] + (z_nm[i + 1] - z_nm[i]) * (lo - np.log(background)) / (lo - hi)
