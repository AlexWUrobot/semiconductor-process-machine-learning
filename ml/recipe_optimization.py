"""Recipe optimisation: Bayesian optimisation of a plasma etch.

Every trial costs a wafer, so we want a good recipe in few trials. A Gaussian process
learns the score from past trials and picks the next one by expected improvement.
Trials run the level-set etcher. How the knobs map to etch rates is made up, but has
the usual trade-offs: pressure adds undercut, and bias power wears out the mask.
"""
import warnings
import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from fabsim import etch

KNOBS = ("bias [W]", "pressure [mTorr]", "time [min]")
LOW, HIGH = np.array([50.0, 5.0, 0.5]), np.array([500.0, 80.0, 5.0])
TARGET = 0.80                                          # trench depth [um]
_START, _MASK = etch.make_masked_wafer(width=0.8, depth=1.6)


def run_recipe(knobs):
    """Etch one wafer. Returns (phi, depth, undercut, mask_loss); lengths in um."""
    bias, pressure, minutes = knobs
    ion = 0.35 * np.sqrt(bias / 200) * (pressure / 20) ** 0.3
    iso = 0.04 * (pressure / 20)
    selectivity = 30 * (200 / bias)
    if minutes * (ion + iso) > 1.55:                   # would punch through the domain
        minutes = 1.55 / (ion + iso)
    phi = etch.etch(_START, _MASK, minutes, iso=iso, ion=ion, selectivity=selectivity)
    depth, undercut = etch.profile_metrics(phi, _MASK)
    return phi, depth, undercut, minutes * (ion + iso) / selectivity


def score(knobs):
    """Lower is better: depth error, undercut, mask loss and tool time combined."""
    _, depth, undercut, mask_loss = run_recipe(knobs)
    return (abs(depth - TARGET) / 0.05 + max(undercut, 0) / 0.05 + mask_loss / 0.05
            + knobs[2] / 5.0)


def random_search(trials, seed):
    rng = np.random.default_rng(seed)
    x = LOW + (HIGH - LOW) * rng.random((trials, 3))
    return x, np.array([score(k) for k in x])


def bayesian_optimization(trials, seed, n_init=5):
    """The first n_init trials are random and match random_search with the same seed."""
    x, y = random_search(n_init, seed)
    rng = np.random.default_rng([seed, 1])
    unit = (x - LOW) / (HIGH - LOW)
    for _ in range(trials - n_init):
        kernel = ConstantKernel(1.0) * RBF([0.3] * 3, (0.05, 10)) + WhiteKernel(1e-3, (1e-6, 0.1))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0)
        target = np.log(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(unit, target)
        # Candidates: everywhere, plus small steps around the best recipe so far
        best = unit[np.argmin(y)]
        cand = np.vstack([rng.random((1500, 3)),
                          np.clip(best + rng.normal(0, 0.05, (500, 3)), 0, 1)])
        mean, std = gp.predict(cand, return_std=True)
        z = (target.min() - mean) / np.maximum(std, 1e-9)
        improvement = std * (z * norm.cdf(z) + norm.pdf(z))
        unit = np.vstack([unit, cand[np.argmax(improvement)]])
        y = np.append(y, score(LOW + (HIGH - LOW) * unit[-1]))
    return LOW + (HIGH - LOW) * unit, y
