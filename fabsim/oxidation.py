"""Step 2 - Thermal oxidation: the Deal-Grove model.

Method: an analytic linear-parabolic law, x^2 + A x = B (t + tau).
Thin oxide is limited by the reaction at the Si/SiO2 interface (linear in t);
thick oxide is limited by oxidant diffusing through the oxide (sqrt(t)).
"""
import numpy as np
from .constants import K_B, kelvin

# (B0 [um^2/h], Ea [eV]) and (B/A0 [um/h], Ea [eV]) for (111) silicon.
# (100) silicon has a linear rate 1.68x smaller.
RATES = {
    "dry": ((772.0, 1.23), (6.23e6, 2.00)),
    "wet": ((386.0, 0.78), (1.63e8, 2.05)),
}
# Deal-Grove misses the fast initial dry regime; the usual fix is a fictitious 25 nm.
INITIAL_OXIDE = {"dry": 0.025, "wet": 0.0}
SI_CONSUMED = 0.44     # um of Si consumed per um of SiO2 grown


def rate_constants(temp_c, ambient="dry", orientation="100"):
    """Return (B [um^2/h], B/A [um/h])."""
    (b0, eb), (l0, el) = RATES[ambient]
    kt = K_B * kelvin(temp_c)
    linear = l0 * np.exp(-el / kt)
    if orientation == "100":
        linear /= 1.68
    return b0 * np.exp(-eb / kt), linear


def oxide_thickness(hours, temp_c, ambient="dry", x0=None, orientation="100"):
    """Oxide thickness [um] after `hours`, starting from x0 [um]."""
    if x0 is None:
        x0 = INITIAL_OXIDE[ambient]
    b, linear = rate_constants(temp_c, ambient, orientation)
    a = b / linear
    tau = (x0 ** 2 + a * x0) / b
    return 0.5 * (-a + np.sqrt(a * a + 4 * b * (np.asarray(hours, float) + tau)))
