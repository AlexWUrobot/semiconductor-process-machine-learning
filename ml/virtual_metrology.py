"""Virtual metrology: predict oxide thickness on wafers nobody measured.

Fabs measure only some wafers. Here a steam furnace runs 400 wafers, one in ten is
measured, and each model predicts the others from sensor readings. The thermocouple
slowly drifts, so the physics model alone goes wrong and has to be corrected by data.
The sensor noise and drift are made up; the thickness comes from Deal-Grove.
"""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from fabsim.oxidation import oxide_thickness

EVERY = 10                                             # measure one wafer in ten
MODELS = ("last same-recipe wafer", "machine learning only", "physics only", "physics + ML")


def physics(sensors):
    """Deal-Grove thickness [nm]. Steam rates scale with pressure, like extra time."""
    temp, pressure, minutes = sensors.T
    return np.array([1e3 * oxide_thickness(m / 60 * p, t, "wet")
                     for t, p, m in zip(temp, pressure, minutes)])


def run_furnace(n=400, seed=0):
    """Returns (recipe [n], sensors [n, 3], true thickness [nm], metrology reading [nm])."""
    rng = np.random.default_rng(seed)
    product = rng.integers(0, 3, n)                    # three recipes, mixed at random
    temp = np.array([950.0, 1000.0, 1000.0])[product] + rng.normal(0, 3, n)
    minutes = np.array([40.0, 30.0, 50.0])[product] + rng.normal(0, 0.3, n)
    pressure = 1 + rng.normal(0, 0.02, n)
    wafer = np.arange(n)
    drift = 12 * wafer / n + 3 * np.sin(2 * np.pi * wafer / 250)       # reads too low
    true = physics(np.column_stack([temp, pressure, minutes]))
    sensors = np.column_stack([temp - drift + rng.normal(0, 0.5, n),
                               pressure + rng.normal(0, 0.003, n), minutes])
    return product, sensors, true, true + rng.normal(0, 1.0, n)


def _fit(x, y):
    """GP with one length scale per input; an input it ignores hits the upper bound."""
    n_features = x.shape[1]
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(np.ones(n_features), (1e-1, 1e2)) \
        + WhiteKernel(1e-2, (1e-5, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianProcessRegressor(kernel, normalize_y=True, random_state=0).fit(x, y)


def predict_online(recipe, sensors, metrology, every=EVERY, warmup=5):
    """Predict each wafer using only measurements taken BEFORE it.

    Returns {model: predictions [nm]}, NaN during warm-up.
    """
    n = len(sensors)
    base = physics(sensors)
    x = np.column_stack([sensors, np.arange(n)])       # wafer count tracks the drift
    out = {m: np.full(n, np.nan) for m in MODELS}
    for start in range(warmup * every, n, every):
        past = np.arange(0, start, every)              # measured wafers so far
        block = np.arange(start, min(start + every, n))
        scale = StandardScaler().fit(x[past])
        a, b = scale.transform(x[past]), scale.transform(x[block])
        for i in block:
            same = past[recipe[past] == recipe[i]]
            if len(same):
                out["last same-recipe wafer"][i] = metrology[same[-1]]
        out["physics only"][block] = base[block]
        out["machine learning only"][block] = _fit(a, metrology[past]).predict(b)
        residual = metrology[past] - base[past]
        out["physics + ML"][block] = base[block] + _fit(a, residual).predict(b)
    return out


def rmse(pred, true, every=EVERY):
    """Error [nm] on the unmeasured wafers after warm-up."""
    keep = np.isfinite(pred) & (np.arange(len(true)) % every != 0)
    return float(np.sqrt(np.mean((pred[keep] - true[keep]) ** 2)))
