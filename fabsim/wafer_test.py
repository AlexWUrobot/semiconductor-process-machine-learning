"""Step 9 - Wafer probe and yield.

Method: geometry plus Monte Carlo statistics. Defects cluster, so the mean defect
density varies from wafer to wafer following a gamma distribution. Averaged over
wafers this gives the negative-binomial yield model used in industry.
"""
import numpy as np


def die_centers(die_w, die_h, wafer_diameter=300.0, edge=3.0):
    """Centres [mm] of all whole dies inside the usable radius."""
    r = wafer_diameter / 2 - edge
    nx, ny = int(r // die_w) + 1, int(r // die_h) + 1
    x, y = np.meshgrid((np.arange(-nx, nx) + 0.5) * die_w, (np.arange(-ny, ny) + 0.5) * die_h)
    fits = np.hypot(np.abs(x) + die_w / 2, np.abs(y) + die_h / 2) <= r
    return np.column_stack([x[fits], y[fits]])


def poisson_yield(area_cm2, d0):
    return np.exp(-area_cm2 * d0)


def negative_binomial_yield(area_cm2, d0, alpha=2.0):
    return (1 + area_cm2 * d0 / alpha) ** (-alpha)


def simulate_wafer(die_w, die_h, d0=0.1, alpha=2.0, wafer_diameter=300.0, rng=None):
    """Scatter defects on one wafer. Returns (centres, good, defects_xy)."""
    rng = np.random.default_rng(rng)
    centers = die_centers(die_w, die_h, wafer_diameter)
    density = d0 if np.isinf(alpha) else rng.gamma(alpha, d0 / alpha)
    radius = wafer_diameter / 2
    n = rng.poisson(density * np.pi * (radius / 10) ** 2)
    r, a = radius * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    defects = np.column_stack([r * np.cos(a), r * np.sin(a)])
    hit = ((np.abs(centers[:, None, 0] - defects[None, :, 0]) < die_w / 2)
           & (np.abs(centers[:, None, 1] - defects[None, :, 1]) < die_h / 2)).any(axis=1)
    return centers, ~hit, defects
