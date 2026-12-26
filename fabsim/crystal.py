"""Step 1 - Czochralski crystal growth: dopant segregation along the ingot.

Method: a mass-balance ODE, marched as the melt freezes.
A dopant with segregation coefficient k < 1 prefers the liquid, so the melt gets
richer as the crystal is pulled and the tail of the ingot is doped more heavily.
Assumes a perfectly stirred melt and no diffusion in the solid (Scheil).
"""
import numpy as np

# Equilibrium segregation coefficients in silicon
SEGREGATION = {"B": 0.8, "P": 0.35, "As": 0.3}


def scheil(g, c0, k):
    """Closed form: solid concentration after a fraction g of the melt has frozen."""
    return k * c0 * (1.0 - np.asarray(g, float)) ** (k - 1.0)


def pull_ingot(c0, k, g_end=0.9, steps=9000):
    """March the melt mass balance. Returns (g, c_solid, c_melt)."""
    dg = g_end / steps
    g = np.linspace(0.0, g_end, steps + 1)
    melt = np.empty(steps + 1)
    melt[0] = c0
    for i in range(steps):
        # midpoint rule on d(C_l)/dg = (1 - k) C_l / (1 - g)
        half = melt[i] + 0.5 * dg * (1 - k) * melt[i] / (1 - g[i])
        melt[i + 1] = melt[i] + dg * (1 - k) * half / (1 - g[i] - 0.5 * dg)
    return g, k * melt, melt
