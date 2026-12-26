"""Step 4 - Etching: wet, reactive-ion (RIE) and Bosch deep etching.

Method: a 2D level set, d(phi)/dt + R_iso |grad phi| + R_ion * max(dphi/dz, 0) = 0.
The isotropic term models neutral chemistry and undercuts the mask. The
directional term models vertical ions and only acts where the surface sees the sky.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from .levelset import grad_norm, lit_from_above, one_sided, signed_distance


def make_masked_wafer(width=1.0, depth=1.4, opening=0.3, dx=0.01,
                      mask_h=0.1, gas_h=0.1):
    """Return (phi, is_mask) for a wafer whose hard mask has a central opening [um]."""
    nx, nz = int(round(width / dx)), int(round((gas_h + mask_h + depth) / dx))
    x = (np.arange(nx) + 0.5) * dx - width / 2
    z = (np.arange(nz) + 0.5) * dx
    X, Z = np.meshgrid(x, z)
    is_mask = (Z > gas_h) & (Z < gas_h + mask_h) & (np.abs(X) > opening / 2)
    solid = is_mask | (Z > gas_h + mask_h)
    return signed_distance(solid, dx), is_mask


def etch(phi, is_mask, minutes, dx=0.01, iso=0.0, ion=0.0, selectivity=50.0,
         polymer=None):
    """Advance the etch front. Rates in um/min; the mask etches `selectivity`x slower.

    `polymer` marks passivated cells, which resist neutrals but not ions.
    """
    phi = phi.copy()
    speed = np.where(is_mask, 1.0 / selectivity, 1.0)
    iso_rate, ion_rate = iso * speed, ion * speed
    if polymer is not None:
        iso_rate = np.where(polymer, iso_rate / selectivity, iso_rate)
    vmax = 2 * iso + ion
    steps = max(1, int(np.ceil(minutes * vmax / (0.8 * dx))))
    dt = minutes / steps
    for _ in range(steps):
        rate = iso_rate * grad_norm(phi, dx, shrink=True) if iso else 0.0
        if ion:
            zm = one_sided(phi, dx)[2]
            rate = rate + ion_rate * lit_from_above(phi > 0) * np.maximum(zm, 0)
        phi -= dt * rate
    return phi


def bosch_cycle(phi, is_mask, dx=0.01, film=0.02, iso=0.5, ion=0.4, minutes=0.12):
    """One Bosch cycle: coat with polymer, clear the floor with ions, then etch."""
    solid = phi > 0
    # Rates jump by 50x at the polymer edge, which distorts phi, so rebuild it.
    phi = signed_distance(solid, dx)
    coated = solid & (distance_transform_edt(solid) * dx <= film) & ~is_mask
    # Directional ions strip the polymer only where the floor sees the sky.
    top = np.argmax(solid, axis=0)
    open_column = ~is_mask[top, np.arange(phi.shape[1])]
    coated &= ~(lit_from_above(solid) & open_column[None, :])
    return etch(phi, is_mask, minutes, dx, iso=iso, ion=ion, polymer=coated)


def profile_metrics(phi, is_mask, dx=0.01, opening=0.3):
    """Return (depth below the mask [um], widest undercut per side [um])."""
    first_si = np.flatnonzero(is_mask.any(axis=1))[-1] + 1
    gas = phi[first_si:] <= 0
    if not gas.any():
        return 0.0, 0.0
    depth = gas.any(axis=1).sum() * dx
    return depth, (gas.sum(axis=1).max() * dx - opening) / 2
