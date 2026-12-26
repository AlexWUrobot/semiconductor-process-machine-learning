"""Level-set helpers shared by etch and deposition.

phi > 0 inside solid, phi < 0 in gas; row 0 is the top, z grows downward.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def signed_distance(solid, dx):
    """phi from a boolean solid map, with the zero level on the cell faces."""
    phi = (distance_transform_edt(solid) - distance_transform_edt(~solid)) * dx
    return phi - 0.5 * dx * np.sign(phi)


def one_sided(phi, dx):
    """Backward/forward differences with zero-gradient walls: (xm, xp, zm, zp)."""
    p = np.pad(phi, 1, mode="edge")
    c = p[1:-1, 1:-1]
    return ((c - p[1:-1, :-2]) / dx, (p[1:-1, 2:] - c) / dx,
            (c - p[:-2, 1:-1]) / dx, (p[2:, 1:-1] - c) / dx)


def grad_norm(phi, dx, shrink):
    """Godunov upwind |grad phi| for a front that shrinks (or grows) the solid."""
    xm, xp, zm, zp = one_sided(phi, dx)
    s = 1.0 if shrink else -1.0
    gx = np.maximum(np.maximum(s * xm, 0) ** 2, np.minimum(s * xp, 0) ** 2)
    gz = np.maximum(np.maximum(s * zm, 0) ** 2, np.minimum(s * zp, 0) ** 2)
    return np.sqrt(gx + gz)


def lit_from_above(solid):
    """True where a vertical ray from the top reaches a cell or the solid under it.

    Cells lying below any overhang (gas with solid above it) are shadowed.
    """
    covered = np.cumsum(solid, axis=0) - solid > 0
    overhang_gas = covered & ~solid
    return np.cumsum(overhang_gas, axis=0) == 0
