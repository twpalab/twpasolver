"""Nonlinear dipoles: Taylor coefficients, forms and series/parallel reduction."""

import numpy as np
import pytest

from twpasolver.models import (
    RFSQUID,
    SNAIL,
    TWPA,
    Capacitance,
    Inductance,
    JosephsonJunction,
    KineticInductance,
    NonlinearInductance,
    OnePortArray,
    TwoPortArray,
    compose,
    dipole_cpr,
    dipole_taylor,
)
from twpasolver.models.nonlinear import (
    PHI0,
    pump_warning,
    to_current_form,
    to_flux_form,
)

K = 2 * np.pi / PHI0


def test_forms_are_inverse():
    t = (55e-12, 0.3e3, 2e5)
    np.testing.assert_allclose(to_current_form(*to_flux_form(*t)), t, rtol=1e-12)


@pytest.mark.parametrize("Istar2", [None, 4e-3])
def test_kinetic_inductance_is_the_taylor_expansion_of_L(Istar2):
    """eps = L'/L and xi = L''/(2L) of L(I) = L0 (1 + I^2/Istar^2 + I^4/Istar2^4) at Idc."""
    Is, I = 2e-3, 0.2e-3
    q = 0.0 if Istar2 is None else 1 / Istar2**4
    L, d1, d2 = (
        1 + I**2 / Is**2 + q * I**4,
        2 * I / Is**2 + 4 * q * I**3,
        2 / Is**2 + 12 * q * I**2,
    )
    ki = KineticInductance(L=55e-12, Istar=Is, Istar2=Istar2, Idc=I)
    np.testing.assert_allclose(ki.taylor()[1:], (d1 / L, d2 / (2 * L)), rtol=1e-13)


def test_junction_coefficients():
    Ic, Idc = 2e-6, 0.6e-6
    L, eps, _ = JosephsonJunction(Ic=Ic, Idc=Idc).taylor()
    pb = np.arcsin(Idc / Ic)
    np.testing.assert_allclose(L, 1 / (K * Ic * np.cos(pb)), rtol=1e-12)
    np.testing.assert_allclose(eps, np.sin(pb) / (Ic * np.cos(pb) ** 2), rtol=1e-12)


def _snail_c(s):
    """``c2, c3, c4`` of a SNAIL (``U/E_J`` derivatives in the phase) from its flux form."""
    U2, U3, U4 = to_flux_form(*s.taylor())
    return U2 / (s.Ic * K), U3 / (s.Ic * K**2), U4 / (s.Ic * K**3)


def test_snail_matches_finite_differences_of_its_potential():
    s = SNAIL(Ic=1e-6, alpha=0.29, n=3, flux=0.4)
    a, n, pe = s.alpha, s.n, 2 * np.pi * s.flux
    u = lambda p: -a * np.cos(p) - n * np.cos((p - pe) / n)
    g = np.linspace(0, 2 * np.pi * n, 200001)
    p0, h = g[np.argmin(u(g))], 1e-2
    d = [u(p0 + k * h) for k in range(-3, 4)]
    c1 = (d[4] - d[2]) / (2 * h)
    c2 = (d[4] - 2 * d[3] + d[2]) / h**2
    c3 = (d[5] - 2 * d[4] + 2 * d[2] - d[1]) / (2 * h**3)
    c4 = (d[5] - 4 * d[4] + 6 * d[3] - 4 * d[2] + d[1]) / h**4
    assert abs(c1) < 1e-3
    np.testing.assert_allclose(_snail_c(s), (c2, c3, c4), rtol=1e-3, atol=1e-3)


def test_snails_in_series_with_inductance_match_frattini():
    """Frattini, PhD thesis (2021), eqs. 2.28-2.30: M SNAILs in series with L."""
    s, M, L = SNAIL(Ic=1e-6, alpha=0.29, n=3, flux=0.4), 4, 0.3e-9
    c2, c3, c4 = _snail_c(s)
    xJ = 1 / (K * s.Ic * L)  # L_J / L
    p = M * xJ / (c2 + M * xJ)
    dip = compose(*[s] * M, Inductance(L=L))
    U2, U3, U4 = to_flux_form(*dipole_taylor(dip))
    got = (U2 / (s.Ic * K), U3 / (s.Ic * K**2), U4 / (s.Ic * K**3))
    expect = (
        p / M * c2,
        p**3 / M**2 * c3,
        p**4 / M**3 * (c4 - 3 * c3**2 / c2 * (1 - p)),
    )
    np.testing.assert_allclose(got, expect, rtol=1e-10)


def test_parallel_adds_flux_form():
    s, L = SNAIL(Ic=1e-6, alpha=0.29, flux=0.4), 1e-9
    dip = compose(s, Inductance(L=L), parallel=True)
    Us = np.array(to_flux_form(*s.taylor()))
    np.testing.assert_allclose(
        to_flux_form(*dipole_taylor(dip)), Us + [1 / L, 0, 0], rtol=1e-12
    )


def test_nested_dipole_from_dict_and_capacitance_raises():
    inner = {"name": "SNAIL", "Ic": 1e-6, "alpha": 0.29, "flux": 0.4}
    dip = OnePortArray(cells=[[inner, {"name": "Inductance", "L": 1e-10}]])
    assert dipole_taylor(dip) == dipole_taylor(
        compose(SNAIL(**inner), Inductance(L=1e-10))
    )
    with pytest.raises(ValueError, match="Capacitance"):
        dipole_taylor(compose(SNAIL(**inner), Capacitance(C=1e-13), parallel=True))


def test_linear_part_is_the_taylor_inductance():
    f = np.array([1e9, 5e9])
    nl = NonlinearInductance(L=2e-10, epsilon=1.0, xi=2.0)
    np.testing.assert_allclose(nl.Z(f), 2j * np.pi * f * 2e-10)


# Solver: series and shunt elements


def _ladder(series=None, shunt_nl=None, N=400, Z0=50.0):
    """Ladder ``[series][C || L_shunt]`` with optional nonlinear series or shunt inductance."""
    from twpasolver.models import TwoPortArray

    shunt = OnePortArray(
        cells=[Capacitance(C=20e-15), shunt_nl or Inductance(L=50e-9)],
        parallel=True,
        twoport_parallel=True,
    )
    cell = TwoPortArray(cells=[series or Inductance(L=50e-12), shunt])
    return TWPA(cells=[cell], N=N, Z0_ref=Z0)


def _matched(twpa, fp):
    """Analysis with the ports matched to the Bloch impedance at ``fp`` (GHz)."""
    from twpasolver import TWPAnalysis
    from twpasolver.analysis import Ports

    grid = (0.05, 30, 1e-2)
    Zb = np.interp(
        fp,
        *(lambda l: (l.freqs, l.Zb[0].real))(TWPAnalysis(twpa=twpa, freqs=grid).linear),
    )
    tw = twpa.model_copy(update={"Z0_ref": float(Zb)})
    return TWPAnalysis(twpa=tw, freqs=grid, ports=Ports(Z_ext=float(Zb))), float(Zb)


def _s21_phase(twpa, f_ghz, Z):
    T = np.asarray(twpa.get_abcd(np.array([f_ghz * 1e9])))[0]
    A, B, C, D = T.ravel()
    return np.angle(2 / (A + B / Z + C * Z + D))


@pytest.mark.parametrize("placement", ["series", "shunt"])
def test_self_phase_matches_linear_inductance_shift(placement):
    """
    A strong tone shifts its own phase as the linear line with the element's
    inductance at that amplitude: L(1 + xi I^2/4) in series, 1/L -> (1 - xi u^2/4)/L
    in shunt (u = Phi/L). Checks sign and normalisation of both projections.
    """
    fp, small = 8.0, 1e-9
    if placement == "series":
        L, xi, Ip = 50e-12, 2.5e4, 1e-3
        an, Z = _matched(_ladder(series=NonlinearInductance(L=L, xi=xi)), fp)
        amp = Ip
        lin = _ladder(series=Inductance(L=L * (1 + xi * amp**2 / 4)), Z0=Z)
    else:
        L, xi, Ip = 50e-9, 9e7, 1e-3
        an, Z = _matched(_ladder(shunt_nl=NonlinearInductance(L=L, xi=xi)), fp)
        amp = Z * Ip / (2 * np.pi * fp * 1e9 * L)  # u = |V| / (w L) at the node
        lin = _ladder(shunt_nl=Inductance(L=L / (1 - xi * amp**2 / 4)), Z0=Z)
    phase = {}
    for I in (small, Ip):
        r = an.gain(
            [fp - 0.5], pump=fp, Ip0=I, Is0=1e-12, model="bloch", modes="basic_4wm"
        )
        phase[I] = np.angle(r.b_out[0, r.mode("p")] / I)
    shift = np.angle(np.exp(1j * (phase[Ip] - phase[small])))
    expect = _s21_phase(lin, fp, Z) - _s21_phase(an.twpa, fp, Z)
    assert abs(expect) > 1e-2
    np.testing.assert_allclose(shift, expect, rtol=0.05)


def _mixed_analysis():
    """3WM ladder with a series and a shunt nonlinear inductance."""
    from twpasolver import TWPAnalysis

    tw = _ladder(
        series=NonlinearInductance(L=50e-12, epsilon=40.0, xi=1e3),
        shunt_nl=NonlinearInductance(L=50e-9, epsilon=2e3, xi=1e7),
        N=300,
    )
    return TWPAnalysis(twpa=tw, freqs=(0.05, 30, 1e-2))


def test_mixed_series_and_shunt_keep_commutators():
    from twpasolver.quantum import quantum_response

    an = _mixed_analysis()
    q = {
        Ip: quantum_response(
            an, np.array([6.0, 7.0]), 16.0, inputs_fwd={"p": Ip}, check_commutators=True
        )
        for Ip in (0.0, 2e-3)
    }
    assert np.all(np.abs(q[2e-3]["gain_db"] - q[0.0]["gain_db"]) > 1e-3)
    assert np.all(q[2e-3]["commutator_defect"] < 1e-10)


def test_simple_and_phase_matching_need_series_elements():
    an = _mixed_analysis()
    assert np.isnan(an.linear.seg_epsilon).all()
    with pytest.raises(ValueError, match="in series"):
        an.gain([6.0], pump=16.0, model="simple")
    with pytest.raises(ValueError, match="in series"):
        an.phase_matching([6.0], [16.0])


def test_lossless_copy_neutralises_resistors_and_qp_loss():
    from twpasolver.cmes.bloch import lossless_copy
    from twpasolver.models import LCLfBaseCell, Resistance, TwoPortArray

    shunt = OnePortArray(
        cells=[Capacitance(C=1e-14, delta=1e-3), Resistance(R=1e4)],
        parallel=True,
        twoport_parallel=True,
    )
    cell = TwoPortArray(cells=[Resistance(R=0.1), shunt])
    tw = TWPA(
        cells=[cell, LCLfBaseCell(L=5e-11, C=1e-14, Lf=0, qp_loss=1e-12, delta=1e-4)]
    )
    ll = lossless_copy(tw)
    series_r, (c, shunt_r) = ll.cells[0].cells[0], ll.cells[0].cells[1].cells
    assert (series_r.R, shunt_r.R, c.delta) == (0.0, np.inf, 0.0)
    ki = ll.cells[1].cells[1]
    assert (ki.qp_loss, ll.cells[1].cells[0].cells[0].delta) == (0.0, 0.0)
    T = np.asarray(ll.get_abcd(np.array([3e9])))[0]
    assert abs(np.linalg.det(T) - 1) < 1e-12 and np.allclose(T.imag.diagonal(), 0)


@pytest.mark.parametrize("L_junction", [0.0, 8.9e-12])
def test_rf_squid_matches_its_loop_equations(L_junction):
    """Derivatives of I(Phi) = Phi/L + Ic sin(delta), delta/k + L_j Ic sin(delta) = Phi + Phi_x."""
    from scipy.optimize import brentq

    from twpasolver.models import RFSQUID

    Ic, L, flux = 0.93e-6, 58.6e-12, 0.33
    sq = RFSQUID(Ic=Ic, L=L, flux=flux, L_junction=L_junction)
    beta = K * Ic * (L + L_junction)
    d0 = brentq(lambda x: x + beta * np.sin(x) - 2 * np.pi * flux, -10, 10)
    Phi0 = -Ic * np.sin(d0) * L  # dc flux across L, no dc current through the dipole
    Phix = d0 / K + L_junction * Ic * np.sin(d0) - Phi0

    def current(Phi):
        d = brentq(
            lambda x: x / K + L_junction * Ic * np.sin(x) - Phi - Phix,
            -10,
            10,
            xtol=1e-15,
        )
        return Phi / L + Ic * np.sin(d)

    h = 2e-18
    I = [current(Phi0 + j * h) for j in range(-3, 4)]
    U2 = (I[4] - I[2]) / (2 * h)
    U3 = (I[4] - 2 * I[3] + I[2]) / h**2
    U4 = (I[5] - 2 * I[4] + 2 * I[2] - I[1]) / (2 * h**3)
    assert abs(I[3]) < 1e-15
    np.testing.assert_allclose(to_flux_form(*sq.taylor()), (U2, U3, U4), rtol=1e-4)
    if (
        L_junction == 0
    ):  # Gaydamachenko et al. eqs. (2)-(4): i = (phi0/L_SQ)[phi - b phi^2 - g phi^3]
        bL = K * Ic * L
        L_sq = L / (1 + bL * np.cos(d0))
        b = bL / 2 * np.sin(d0) / (1 + bL * np.cos(d0))
        g = bL / 6 * np.cos(d0) / (1 + bL * np.cos(d0))
        np.testing.assert_allclose(
            to_flux_form(*sq.taylor()),
            (1 / L_sq, -2 * b * K / L_sq, -6 * g * K**2 / L_sq),
            rtol=1e-12,
        )


def test_current_scale_and_pump_warning():
    """Ic for a junction, Istar for kinetic inductance, phi0/L for a SNAIL; warning above half."""
    assert JosephsonJunction(Ic=2e-6).current_scale() == pytest.approx(2e-6)
    assert KineticInductance(L=1e-10, Istar=1e-4).current_scale() == 1e-4
    assert KineticInductance(L=1e-10).current_scale() == np.inf
    snail = SNAIL(Ic=2.19e-6, alpha=0.07, n=3, flux=0.5)
    assert snail.current_scale() == pytest.approx(
        PHI0 / (2 * np.pi * snail.taylor()[0])
    )
    assert NonlinearInductance(L=1e-9, xi=4.0).current_scale() == pytest.approx(0.5)
    twpa = TWPA(
        cells=[
            TwoPortArray(
                cells=[
                    JosephsonJunction(Ic=1e-6),
                    KineticInductance(L=1e-10, Istar=1e-4),
                ]
            )
        ]
    )
    assert pump_warning(twpa, 0.6e-6) and not pump_warning(twpa, 0.4e-6)
    assert not pump_warning(TWPA(cells=[Inductance(L=1e-9)]), 1.0)


def _current(cpr, phi):
    """I(phi) from a CPR series, phi the reduced flux."""
    return PHI0 / (2 * np.pi * cpr.L) * np.polynomial.polynomial.polyval(phi, cpr.c)


def test_series_algebra():
    """Reverting sin gives arcsin; composing a series with its inverse is the identity."""
    from math import factorial

    from twpasolver.models.nonlinear import _compose, _revert

    sin = np.array([0.0] + [np.sin(k * np.pi / 2) / factorial(k) for k in range(1, 8)])
    np.testing.assert_allclose(
        _revert(sin)[:6], [0, 1, 0, 1 / 6, 0, 3 / 40], atol=1e-15
    )
    np.testing.assert_allclose(
        _compose(sin, _revert(sin)), np.eye(1, 8, 1)[0], atol=1e-15
    )


def test_exact_cpr_junction_and_ki():
    """Junction: Taylor series of sin about the bias; KI: the series of the JosephsonCircuits docs."""
    from math import factorial

    pb = 0.4
    c = JosephsonJunction(Ic=1e-6, Idc=1e-6 * np.sin(pb)).cpr(7).c
    k = np.arange(8)
    np.testing.assert_allclose(
        c[1:],
        (
            np.sin(pb + k * np.pi / 2)
            / (np.array([factorial(i) for i in k]) * np.cos(pb))
        )[1:],
    )
    assert c[2] == pytest.approx(-np.tan(pb) / 2)
    ki = KineticInductance(L=1e-10, Istar=1e-4).cpr(7)
    r = (PHI0 / (2 * np.pi * 1e-10 * 1e-4)) ** 2
    np.testing.assert_allclose(
        ki.c[1:], [1, 0, -r / 3, 0, r**2 / 3, 0, -4 * r**3 / 9], rtol=1e-12, atol=1e-30
    )


@pytest.mark.parametrize("phi", [-0.2, 0.05, 0.15])
def test_exact_cpr_snail_rfsquid(phi):
    """Series to order 11 against the exact relations solved pointwise."""
    from scipy.optimize import brentq

    s = SNAIL(Ic=2.19e-6, alpha=0.07, n=3, flux=0.5)
    a, n, pe = s.alpha, s.n, np.pi
    g = np.linspace(0, 2 * np.pi * n, 4096, endpoint=False)
    j = int(np.argmin(-a * np.cos(g) - n * np.cos((g - pe) / n)))
    p0 = brentq(
        lambda p: a * np.sin(p) + np.sin((p - pe) / n), g[j] - 0.01, g[j] + 0.01
    )
    exact = s.Ic * (
        a * (np.sin(p0 + phi) - np.sin(p0))
        + np.sin((p0 + phi - pe) / n)
        - np.sin((p0 - pe) / n)
    )
    assert _current(s.cpr(11), phi) == pytest.approx(exact, rel=1e-8)

    sq = RFSQUID(Ic=0.93e-6, L=58.6e-12, flux=0.33, L_junction=8.9e-12)
    k = 2 * np.pi / PHI0
    beta, aj = k * sq.Ic * (sq.L + sq.L_junction), k * sq.L_junction * sq.Ic
    d0 = brentq(lambda x: x + beta * np.sin(x) - 2 * np.pi * sq.flux, 0, 4)
    d = brentq(lambda x: x - d0 + aj * (np.sin(x) - np.sin(d0)) - phi, d0 - 1, d0 + 1)
    exact = phi / (k * sq.L) + sq.Ic * (np.sin(d) - np.sin(d0))
    assert _current(sq.cpr(11), phi) == pytest.approx(exact, rel=1e-8)


def test_series_composition_high_order():
    """SNAIL in series with an inductance at order 9 against a static solve of the flux division."""
    from scipy.optimize import brentq

    s, Ls = SNAIL(Ic=2e-6, alpha=0.29, n=3, flux=0.4), 100e-12
    dip = compose(s, Inductance(L=Ls))
    tot, sn = dipole_cpr(dip, 9), s.cpr(9)
    k = 2 * np.pi / PHI0
    for I in (-0.2e-6, 0.1e-6, 0.3e-6):
        phi_s = brentq(
            lambda x: _current(sn, x) - I, -2, 2
        )  # flux on the SNAIL carrying I
        phi = phi_s + k * Ls * I
        assert _current(tot, phi) == pytest.approx(I, rel=1e-7)
