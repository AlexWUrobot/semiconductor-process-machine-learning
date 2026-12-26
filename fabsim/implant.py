"""Step 5 - Ion implantation: a Monte Carlo ion-transport code.

Method: a compact TRIM-style binary collision approximation (BCA). Each ion flies
one atomic spacing, scatters off a silicon atom through the ZBL universal potential
(Biersack's "magic formula"), and loses energy to electrons (Lindhard-Scharff).
The target is amorphous, so there is no channelling, and no damage is tracked.
"""
import numpy as np

IONS = {"B": (5, 11.009), "P": (15, 30.974), "As": (33, 74.922)}
Z_SI, M_SI = 14, 28.086
# Lindhard-Scharff underestimates electronic stopping for boron in silicon. This
# empirical factor brings the 100 keV range close to the published ~300 nm.
ELECTRONIC_SCALE = {"B": 1.59, "P": 1.0, "As": 1.0}
N_A3 = 0.04994                       # silicon atoms per cubic angstrom
_C = np.array([0.18175, 0.50986, 0.28022, 0.028171])
_D = np.array([3.1998, 0.94229, 0.4029, 0.20162])


def _screened(r):
    """Reduced ZBL potential V(r) = Phi(r)/r and its derivative."""
    terms = _C * np.exp(-_D * r[..., None])
    v = terms.sum(-1) / r
    return v, -(v + (terms * _D).sum(-1)) / r


def scattering_sin2(eps, b):
    """sin^2(theta/2) in the centre-of-mass frame (Biersack-Haggmark magic formula)."""
    eps, b = np.broadcast_arrays(np.asarray(eps, float), np.asarray(b, float))
    # Newton iteration for the distance of closest approach. Starting outside the
    # root and never letting r go below b/10 keeps it stable.
    r = np.maximum(b, 1e-3) + 1.0 / eps
    for _ in range(40):
        v, dv = _screened(r)
        f = r - v * r / eps - b * b / r
        df = 1 - (v + r * dv) / eps + b * b / r ** 2
        r = np.maximum(r - f / df, 0.1 * r)
    v, dv = _screened(r)
    rho = -2 * (eps - v) / dv                       # radius of curvature
    root = np.sqrt(eps)
    beta = (0.011615 + root) / (0.0071222 + root)
    a = 2 * eps * (1 + 0.99229 / root) * b ** beta
    g = (np.sqrt(1 + a * a) - a) * (9.3066 + eps) / (14.813 + eps)
    delta = a * (r - b) * g / (1 + g)
    return np.clip(1 - ((b + rho + delta) / (r + rho)) ** 2, 0.0, 1.0)


def implant(ion="B", energy_kev=50.0, n_ions=2000, tilt_deg=0.0, seed=0,
            n_tracks=0, electronic_scale=None):
    """Implant ions at x = 0. Returns dict(x, z, backscattered, tracks); lengths in nm."""
    rng = np.random.default_rng(seed)
    z1, m1 = IONS[ion]
    if electronic_scale is None:
        electronic_scale = ELECTRONIC_SCALE[ion]
    zs = z1 ** 0.23 + Z_SI ** 0.23
    a_u = 0.8854 * 0.529177 / zs                                   # screening [A]
    eps_per_ev = 32.53e-3 * M_SI / (z1 * Z_SI * (m1 + M_SI) * zs)
    gamma = 4 * m1 * M_SI / (m1 + M_SI) ** 2
    k_e = (electronic_scale * 1.212 * z1 ** (7 / 6) * Z_SI
           / ((z1 ** (2 / 3) + Z_SI ** (2 / 3)) ** 1.5 * np.sqrt(m1)))
    path = N_A3 ** (-1 / 3)
    p_max = path / np.sqrt(np.pi)

    energy = np.full(n_ions, energy_kev * 1e3)
    pos = np.zeros((n_ions, 3))
    tilt = np.radians(tilt_deg)
    u = np.tile([np.sin(tilt), 0.0, np.cos(tilt)], (n_ions, 1))
    alive = np.ones(n_ions, bool)
    escaped = np.zeros(n_ions, bool)
    tracks = [pos[:n_tracks, [0, 2]].copy()]

    while alive.any():
        i = np.flatnonzero(alive)
        pos[i] += path * u[i]
        out = pos[i, 2] < 0
        escaped[i[out]] = True
        alive[i[out]] = False
        i = i[~out]
        if n_tracks:
            tracks.append(pos[:n_tracks, [0, 2]].copy())
        if not len(i):
            continue
        e = energy[i]
        s2 = scattering_sin2(e * eps_per_ev, p_max * np.sqrt(rng.random(len(i))) / a_u)
        energy[i] = e - gamma * e * s2 - path * N_A3 * k_e * np.sqrt(e)
        # Rotate the direction by the lab-frame scattering angle, random azimuth.
        cos_cm = 1 - 2 * s2
        sin_cm = np.sqrt(np.maximum(1 - cos_cm ** 2, 0))
        psi = np.arctan2(sin_cm, cos_cm + m1 / M_SI)
        phi = 2 * np.pi * rng.random(len(i))
        d = u[i]
        helper = np.where(np.abs(d[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
        e1 = np.cross(d, helper)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(d, e1)
        u[i] = (np.cos(psi)[:, None] * d + np.sin(psi)[:, None]
                * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
        alive[i[energy[i] < 15.0]] = False           # stopped (displacement energy)
    return {"x": pos[:, 0] / 10, "z": pos[:, 2] / 10, "backscattered": escaped,
            "tracks": np.array(tracks) / 10}


def concentration(depth_nm, dose_cm2, n_ions, edges_nm):
    """Histogram stopped ions into a concentration profile [cm^-3]."""
    counts, _ = np.histogram(depth_nm, edges_nm)
    return dose_cm2 * counts / n_ions / (np.diff(edges_nm) * 1e-7)
