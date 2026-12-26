"""Step 8 - Chemical-mechanical polishing (CMP).

Method: Preston's law plus the pattern-density model (Stine/Boning). The pad is
stiff, so it presses on raised areas only: sparse regions carry more pressure per
unit area and planarise first, leaving a die-scale thickness map that follows
layout density. Dummy fill evens that density out.
"""
import numpy as np


def effective_density(layout, planarization_length_px):
    """Average layout density over the pad's (Gaussian) planarization length."""
    ny, nx = layout.shape
    fx, fy = np.fft.fftfreq(nx)[None, :], np.fft.fftfreq(ny)[:, None]
    kernel = np.exp(-2 * (np.pi * planarization_length_px) ** 2 * (fx ** 2 + fy ** 2))
    return np.clip(np.real(np.fft.ifft2(np.fft.fft2(layout) * kernel)), 0.02, 1.0)


def polish(density, seconds, step_nm=500.0, rate_nm_s=5.0, steps=400):
    """Return (removed from raised areas, remaining step height), both in nm."""
    dt = seconds / steps
    removed = np.zeros_like(density)
    step = np.full_like(density, step_nm)
    for _ in range(steps):
        cut = rate_nm_s / density * dt            # Preston's law on the raised area
        overshoot = np.maximum(cut - step, 0.0)   # time left once the step is gone...
        cut = np.minimum(cut, step) + overshoot * density      # ...polishes at rate K
        step = np.maximum(step - cut, 0.0)
        removed += cut
    return removed, step


def add_dummy_fill(layout, target=0.5):
    """Raise sparse regions to a target density with non-functional shapes."""
    return np.maximum(layout, target)


def example_die(n=96):
    """A synthetic layout density map: SRAM, logic, analog and I/O blocks."""
    die = np.full((n, n), 0.15)
    s = n / 96
    r = lambda a: slice(int(a[0] * s), int(a[1] * s))
    die[r((8, 44)), r((8, 40))] = 0.75       # SRAM
    die[r((8, 60)), r((48, 88))] = 0.50      # logic
    die[r((66, 88)), r((8, 88))] = 0.30      # analog and I/O
    return die
