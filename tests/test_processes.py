"""Check every simulator against a closed form, conservation law or published value."""
import numpy as np
import pytest
from fabsim import (cmp, crystal, deposition, diffusion, etch, flow, implant,
                    lithography, oxidation, packaging, wafer_test)


def test_crystal_matches_scheil():
    g, solid, _ = crystal.pull_ingot(1e15, 0.35)
    np.testing.assert_allclose(solid, crystal.scheil(g, 1e15, 0.35), rtol=1e-4)


def test_crystal_conserves_dopant():
    g, solid, melt = crystal.pull_ingot(1.0, 0.35)
    frozen = np.sum(0.5 * (solid[1:] + solid[:-1]) * np.diff(g))
    assert frozen + melt[-1] * (1 - g[-1]) == pytest.approx(1.0, rel=1e-4)


def test_oxidation_solves_deal_grove_ode():
    b, linear = oxidation.rate_constants(1000, "wet")
    x, n = 0.0, 20000
    for _ in range(n):
        x += (2.0 / n) * b / (2 * x + b / linear)
    assert oxidation.oxide_thickness(2.0, 1000, "wet") == pytest.approx(x, rel=1e-3)


def test_wet_oxide_grows_faster_than_dry():
    assert oxidation.oxide_thickness(1, 1000, "wet") > 4 * oxidation.oxide_thickness(1, 1000, "dry")


def test_litho_open_frame_is_unity():
    np.testing.assert_allclose(lithography.aerial_image(np.ones((32, 32)), 5.0), 1.0)


@pytest.mark.parametrize("half_pitch, resolved", [(24, False), (60, True)])
def test_litho_diffraction_limit(half_pitch, resolved):
    # A grating is lost when pitch < lambda / (NA (1 + sigma)); 84 nm for sigma = 0.7.
    grating = np.tile((np.arange(240) // half_pitch) % 2, (8, 1)).astype(float)
    c = lithography.contrast(lithography.aerial_image(grating, 1.0))
    assert c > 0.4 if resolved else c < 1e-9


def test_etch_rates_and_undercut():
    phi, mask = etch.make_masked_wafer()
    depth, undercut = etch.profile_metrics(etch.etch(phi, mask, 2.0, iso=0.1), mask)
    assert depth == pytest.approx(0.2, abs=0.02)
    assert undercut == pytest.approx(0.2, abs=0.03)
    depth, undercut = etch.profile_metrics(etch.etch(phi, mask, 2.0, ion=0.25), mask)
    assert depth == pytest.approx(0.5, abs=0.02)
    assert undercut == pytest.approx(0.0, abs=0.01)


def test_bosch_is_deep_and_narrow():
    phi, mask = etch.make_masked_wafer()
    for _ in range(8):
        phi = etch.bosch_cycle(phi, mask)
    depth, undercut = etch.profile_metrics(phi, mask)
    assert depth > 0.6 and undercut < 0.12


def test_scattering_matches_numerical_integral():
    """Magic formula versus direct Gauss-Mehler quadrature of the scattering integral."""
    from scipy.optimize import brentq
    phi = lambda r: float(np.sum(implant._C * np.exp(-implant._D * r)))
    for eps, b in [(0.1, 1.0), (1.0, 0.5), (5.0, 0.2), (1.0, 3.0)]:
        r0 = brentq(lambda r: 1 - phi(r) / (r * eps) - (b / r) ** 2, 1e-4, 100)
        # theta = pi - 2b * int_0^1 du / (r0 sqrt(1 - phi u/(r0 eps) - (b u/r0)^2)), u = cos(t)
        t = (np.arange(4000) + 0.5) / 4000 * np.pi / 2
        u = np.cos(t)
        g = np.array([1 - phi(r0 / v) * v / (r0 * eps) - (b * v / r0) ** 2 for v in u])
        theta = np.pi - 2 * b / r0 * np.sum(np.sin(t) / np.sqrt(g)) * (np.pi / 2 / 4000)
        assert implant.scattering_sin2(eps, b) == pytest.approx(np.sin(theta / 2) ** 2, rel=0.1)


@pytest.mark.parametrize("ion, range_nm", [("B", 300), ("P", 124), ("As", 58)])
def test_projected_range_near_textbook(ion, range_nm):
    """Approximate textbook projected ranges at 100 keV; the BCA model is good to ~25%."""
    assert implant.implant(ion, 100, 400)["z"].mean() == pytest.approx(range_nm, rel=0.25)


def test_anneal_matches_gaussian_broadening():
    z = np.arange(0, 2000, 2.0)
    c = 1e17 * np.exp(-((z - 1000) / 50) ** 2 / 2)
    out = diffusion.anneal(c, 2.0, 1800, 1000, "B", steps=400, extrinsic=False)
    sigma = np.sqrt(np.sum(out * (z - 1000) ** 2) / out.sum())
    expected = np.sqrt(50 ** 2 + 2 * diffusion.diffusivity("B", 1000) * 1800 * 1e14)
    assert sigma == pytest.approx(expected, rel=0.01)
    assert out.sum() == pytest.approx(c.sum(), rel=1e-9)


def test_deposition_coverage():
    trench = deposition.make_trench()
    ald = deposition.deposit(trench, 0.1, conformality=1.0)
    pvd = deposition.deposit(trench, 0.1, conformality=0.0)
    # Absolute thickness on the open field, within one or two 10 nm cells
    assert deposition.field_thickness(ald) == pytest.approx(0.1, abs=0.011)
    assert deposition.field_thickness(pvd) == pytest.approx(0.1, abs=0.021)
    assert deposition.step_coverage(ald) == pytest.approx(1.0, abs=0.11)
    assert deposition.step_coverage(pvd) < 0.7


def test_pvd_pinches_off_but_ald_fills():
    trench = deposition.make_trench(width=0.12)
    pvd = deposition.deposit(trench, 0.34, conformality=0.0)
    ald = deposition.deposit(trench, 0.10, conformality=1.0)
    assert deposition.void_area(pvd) > 0.03       # most of the trench is still empty
    assert deposition.void_area(ald) == 0.0
    assert (ald[45:] > 0).all()                   # solid all the way across the mouth


def test_cmp_matches_closed_form():
    rho = np.array([[0.2, 0.5, 0.9]])
    removed, _ = cmp.polish(rho, 60.0)
    cleared = rho * 500 / 5.0
    expected = np.where(cleared < 60, 500 + 5.0 * (60 - cleared), 5.0 / rho * 60)
    np.testing.assert_allclose(removed, expected, rtol=1e-6)


def test_yield_monte_carlo_matches_negative_binomial():
    rng = np.random.default_rng(1)
    y = [wafer_test.simulate_wafer(20, 20, 0.1, rng=rng)[1].mean() for _ in range(1500)]
    assert np.mean(y) == pytest.approx(wafer_test.negative_binomial_yield(4.0, 0.1), abs=0.02)


def test_package_matches_series_resistance():
    p = packaging.PackageThermal(width_mm=2.0)
    rise = p.steady(p.power_map(50.0))[0].mean()
    # The first cell centre sits half a cell above the heated face.
    r = (0.65e-3 / 120 + 0.1e-3 / 4 + 2e-3 / 390 + 1 / 5000)
    assert rise == pytest.approx(50e4 * r, rel=1e-3)


def test_flow_builds_a_transistor():
    frames = flow.build_mosfet()
    final = frames[-1].grid
    for name in ("poly", "gate_ox", "n_plus", "sti", "tungsten", "copper", "spacer"):
        assert (final == flow.CODE[name]).any(), name
    # The gate blocks the implant: source and drain are separate n+ regions.
    row = np.flatnonzero((final == flow.CODE["n_plus"]).any(axis=1))[0]
    cols = np.flatnonzero(final[row] == flow.CODE["n_plus"])
    assert np.diff(cols).max() > 10
