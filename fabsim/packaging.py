"""Step 10 - Packaging: heat flow from a hot spot through the package stack.

Method: a 2D finite-volume heat equation with implicit (backward Euler) time steps
and one sparse LU factorisation reused for every step. Layer interfaces use
harmonic-mean conductances. The sides and the underside of the die are insulated.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

# name: (thermal conductivity [W/m/K], volumetric heat capacity [J/m^3/K])
MATERIALS = {
    "silicon": (120.0, 1.65e6),
    "TIM": (4.0, 2.0e6),
    "copper": (390.0, 3.45e6),
}
# From the active face of the flip-chip die upward: (material, thickness [mm])
STACK = [("silicon", 0.7), ("TIM", 0.1), ("copper", 2.0)]


class PackageThermal:
    """Temperature rise above ambient in a slice through die, TIM and heat spreader."""

    def __init__(self, width_mm=20.0, dx_mm=0.1, h=5000.0, stack=STACK):
        self.dx = dx_mm * 1e-3
        layers = [m for m, t in stack for _ in range(int(round(t / dx_mm)))]
        self.nz, self.nx = len(layers), int(round(width_mm / dx_mm))
        self.layers = layers
        k = np.repeat([[MATERIALS[m][0]] for m in layers], self.nx, axis=1)
        self.heat_cap = np.repeat([[MATERIALS[m][1]] for m in layers], self.nx, axis=1)
        idx = np.arange(self.nz * self.nx).reshape(self.nz, self.nx)
        # Conductance between neighbours per metre of depth: k * area / distance = k
        gx = 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1])
        gz = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1])
        a = np.concatenate([idx[:, :-1].ravel(), idx[:-1].ravel()])
        b = np.concatenate([idx[:, 1:].ravel(), idx[1:].ravel()])
        g = np.concatenate([gx.ravel(), gz.ravel()])
        n = idx.size
        off = coo_matrix((np.r_[g, g], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
        diag = np.asarray(off.sum(axis=1)).ravel()
        # Coolant at the top: half a cell of copper in series with the film coefficient
        self.g_top = self.dx / (1 / h + 0.5 * self.dx / k[-1, 0])
        diag[idx[-1]] += self.g_top
        self.matrix = (diags(diag) - off).tocsc()

    def power_map(self, watts_per_cm2, x0_mm=0.0, x1_mm=None):
        """Heat entering the active face between x0 and x1, as W per metre of depth."""
        x = (np.arange(self.nx) + 0.5) * self.dx * 1e3
        x1_mm = self.nx * self.dx * 1e3 if x1_mm is None else x1_mm
        q = np.zeros((self.nz, self.nx))
        q[0, (x >= x0_mm) & (x < x1_mm)] = watts_per_cm2 * 1e4 * self.dx
        return q

    def steady(self, q):
        return splu(self.matrix).solve(q.ravel()).reshape(q.shape)

    def transient(self, q_of_t, dt, steps):
        """Yield the temperature-rise field after each step."""
        c = self.heat_cap.ravel() * self.dx ** 2 / dt
        lu = splu((self.matrix + diags(c)).tocsc())
        t = np.zeros(self.nz * self.nx)
        for i in range(steps):
            t = lu.solve(c * t + q_of_t((i + 1) * dt).ravel())
            yield t.reshape(self.nz, self.nx).copy()
