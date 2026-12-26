"""Wafer-map classification: name the defect pattern on a tested wafer.

The pattern tells engineers which tool misbehaved (an edge ring suggests an etch or
deposition edge problem, a scratch suggests handling or CMP). The same random forest is
trained twice: on the raw pass/fail map, and on features that ignore wafer rotation.
All wafers are synthetic: a spatial defect density sets each die's failure odds.
"""
import numpy as np
from scipy.ndimage import label
from sklearn.ensemble import RandomForestClassifier
from fabsim.wafer_test import die_centers, poisson_yield

CLASSES = ["random", "centre", "donut", "edge ring", "cluster", "scratch"]
DIE = 10.0                                             # die side [mm]
CENTERS = die_centers(DIE, DIE)
_IJ = np.round(CENTERS / DIE - 0.5).astype(int)
COL, ROW = (_IJ - _IJ.min(axis=0)).T
SHAPE = (ROW.max() + 1, COL.max() + 1)
_X, _Y = CENTERS.T / 150.0                             # wafer radius = 1
_R, _A = np.hypot(_X, _Y), np.arctan2(_Y, _X)


def make_wafer(kind, rng):
    """Boolean fail flag per die for one wafer with the given pattern."""
    density = np.full(len(CENTERS), rng.uniform(0.02, 0.15))        # background, /cm^2
    peak = rng.uniform(0.5, 2.0)
    angle = rng.uniform(-np.pi, np.pi)
    if kind == "centre":
        cx, cy = rng.normal(0, 0.06, 2)
        density += peak * np.exp(-((_X - cx) ** 2 + (_Y - cy) ** 2) / rng.uniform(0.15, 0.35) ** 2)
    elif kind == "donut":
        density += peak * np.exp(-((_R - rng.uniform(0.4, 0.6)) / rng.uniform(0.07, 0.12)) ** 2)
    elif kind == "edge ring":
        arc = np.abs(np.angle(np.exp(1j * (_A - angle)))) < rng.uniform(0.5, 1.0) * np.pi
        density += peak * arc * (_R > rng.uniform(0.8, 0.88))
    elif kind == "cluster":
        r = rng.uniform(0.4, 0.75)
        d2 = (_X - r * np.cos(angle)) ** 2 + (_Y - r * np.sin(angle)) ** 2
        density += peak * np.exp(-d2 / rng.uniform(0.12, 0.25) ** 2)
    elif kind == "scratch":
        cx, cy = rng.uniform(-0.4, 0.4, 2)
        dx, dy = _X - cx, _Y - cy
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = -dx * np.sin(angle) + dy * np.cos(angle) - rng.uniform(-0.3, 0.3) * along ** 2
        density += 1.5 * peak * (np.abs(along) < rng.uniform(0.3, 0.6)) * (np.abs(across) < 0.04)
    return rng.random(len(CENTERS)) > poisson_yield((DIE / 10) ** 2, density)


def make_dataset(n, seed):
    """Balanced, shuffled dataset: (fails [n, dies], labels [n])."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n) % len(CLASSES))
    return np.array([make_wafer(CLASSES[k], rng) for k in y]), y


def to_image(fails):
    image = np.zeros(SHAPE, bool)
    image[ROW, COL] = fails
    return image


def features(fails):
    """Descriptors that do not change when the wafer is rotated."""
    rings = np.digitize(_R, np.linspace(0, 1, 7)[1:-1])
    radial = [fails[rings == k].mean() for k in range(6)]
    n = max(fails.sum(), 1)
    x, y = _X[fails], _Y[fails]
    harmonics = [np.abs(np.exp(1j * m * _A[fails]).sum()) / n for m in (1, 2, 3)]
    # Shape of the largest connected blob of failing dies
    blobs, count = label(to_image(fails), np.ones((3, 3)))
    blob = [0.0, 0.0, 0.0, 0.0]
    if count:
        ids = blobs[ROW, COL]
        inside = ids == 1 + np.argmax(np.bincount(ids)[1:])
        size = inside.sum()
        if size > 2:
            minor, major = np.sqrt(np.maximum(np.linalg.eigvalsh(
                np.cov(_X[inside], _Y[inside])), 0))
            blob = [size / n, major, minor, np.hypot(_X[inside].mean(), _Y[inside].mean())]
    return np.array([fails.mean(), *radial, *harmonics, *blob])


def classifier(seed=0):
    return RandomForestClassifier(200, random_state=seed)
