"""
Nonlinear inductive one-ports (dipoles): exact current-phase relations and Taylor coefficients.

Every dipole has, about its bias, an exact current-phase relation (CPR) as a power series
in the reduced flux ``phi = 2 pi Phi / Phi0`` (:class:`CPR`, from :meth:`NonlinearOnePort.cpr`),
``I = (phi0 / L) (phi + c2 phi^2 + c3 phi^3 + ...)``, to any order. The CMEs use its first
three terms in either of two equivalent forms (see the docs page "Nonlinear Elements"):

* current form, the thesis convention ``L(I_b + i) = dPhi/dI = L (1 + eps i + xi i^2)``;
* flux form, ``i = U2 phi + U3/2 phi^2 + U4/6 phi^3`` with ``Uk = d^k U/dPhi^k``.

Dipoles are composed with ``compose`` like any one-port. :func:`dipole_cpr` reduces a
purely inductive composition to one effective dipole at dc, to any order: in parallel
the flux-form series add, in series the current-form series add.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Any, Iterator, Literal

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from scipy.constants import physical_constants
from scipy.optimize import brentq

from twpasolver.logger import log
from twpasolver.models.oneport import Inductance, OnePortArray, OnePortModel
from twpasolver.models.rf_functions import inductance

PHI0 = physical_constants["mag. flux quantum"][0]

Taylor = tuple[float, float, float]


def to_flux_form(L: float, eps: float, xi: float) -> Taylor:
    """``(U2, U3, U4)`` from the current form ``(L, eps, xi)``."""
    return 1 / L, -eps / L**2, (3 * eps**2 - 2 * xi) / L**3


def to_current_form(U2: float, U3: float, U4: float) -> Taylor:
    """``(L, eps, xi)`` from the flux form ``(U2, U3, U4)``."""
    return 1 / U2, -U3 / U2**2, (3 * U3**2 - U2 * U4) / (2 * U2**4)


def _compose(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Coefficients of ``f(g(x))`` (index = power) to the length of ``f``; ``g[0] = 0``."""
    r: np.ndarray = np.zeros(len(f))
    for fk in f[:0:-1]:
        r = np.convolve(r, g)[: len(f)]
        r[0] += fk
    return np.convolve(r, g)[: len(f)] + np.eye(1, len(f))[0] * f[0]


def _revert(f: np.ndarray) -> np.ndarray:
    """Series inverse ``g`` of ``f`` (``f(g(y)) = y``), with ``f[0] = 0``, ``f[1] != 0``."""
    g = np.zeros(len(f))
    g[1] = 1 / f[1]
    for n in range(2, len(f)):
        g[n] -= _compose(f[: n + 1], g[: n + 1])[n] / f[1]
    return g


def _sin_series(p: float, order: int) -> np.ndarray:
    """``sin(p + x) - sin(p)`` as coefficients of ``x^k``."""
    return np.array(
        [0.0] + [np.sin(p + k * np.pi / 2) / factorial(k) for k in range(1, order + 1)]
    )


@dataclass(frozen=True)
class CPR:
    """
    Current-phase relation about the bias, ``I = (phi0 / L) sum_k c[k] phi^k``.

    ``phi = 2 pi Phi / Phi0`` is the reduced flux across the dipole, ``phi0 = Phi0 / (2 pi)``;
    ``c[0] = 0`` and ``c[1] = 1`` (``L`` is the small-signal inductance), the convention of
    JosephsonCircuits' ``PolynomialCPR``. ``order = len(c) - 1``.
    """

    L: float
    c: np.ndarray

    @classmethod
    def from_series(cls, a: np.ndarray) -> CPR:
        """From ``I = sum_k a[k] phi^k`` in A."""
        return cls(PHI0 / (2 * np.pi * a[1]), a / a[1])

    @classmethod
    def from_current_form(cls, L: float, b: np.ndarray) -> CPR:
        """From ``Phi(I_b + i) - Phi(I_b) = sum_k b[k] i^k`` (``b[1] = L``)."""
        x = PHI0 / (2 * np.pi * L)  # current per unit reduced phase
        d = b * x ** np.arange(len(b)) / (L * x)  # phi in powers of i / x, d[1] = 1
        return cls(L, _revert(d))

    def current_form(self) -> np.ndarray:
        """``d`` with ``phi = sum_k d[k] (I L / phi0)^k``."""
        return _revert(self.c)

    def taylor(self) -> Taylor:
        """``(L, eps, xi)`` from the first three terms."""
        c = np.pad(self.c, (0, max(0, 4 - len(self.c))))
        k = 2 * np.pi / PHI0
        return to_current_form(
            1 / self.L, 2 * c[2] * k / self.L, 6 * c[3] * k**2 / self.L
        )

    @staticmethod
    def parallel(parts: list[CPR]) -> CPR:
        """Dipoles in parallel: the currents add at equal flux."""
        L = 1 / sum(1 / p.L for p in parts)
        return CPR(L, L * np.sum([p.c / p.L for p in parts], axis=0))

    @staticmethod
    def series(parts: list[CPR]) -> CPR:
        """Dipoles in series: the fluxes add at equal current."""
        L = sum(p.L for p in parts)
        powers = np.arange(len(parts[0].c))
        d = np.sum([p.current_form() * (p.L / L) ** powers for p in parts], axis=0)
        return CPR(L, _revert(d))


class NonlinearOnePort(OnePortModel):
    """
    Base class of nonlinear inductive dipoles; the linear part is ``L`` of :meth:`taylor`.

    Subclasses implement :meth:`cpr` (the exact relation, to any order) or only
    :meth:`taylor` (then taken as an exact cubic in the current form).
    """

    def cpr(self, order: int = 3) -> CPR:
        """Current-phase relation about the bias to ``phi^order``."""
        if type(self).taylor is NonlinearOnePort.taylor:
            raise NotImplementedError(
                f"{type(self).__name__} must implement cpr() or taylor()."
            )
        L, eps, xi = self.taylor()
        b = np.zeros(order + 1)  # reverting the truncated series is exact to this order
        b[1:4] = (L, L * eps / 2, L * xi / 3)[:order]
        return CPR.from_current_form(L, b)

    def taylor(self) -> Taylor:
        """``(L, eps, xi)`` about the bias, in H, 1/A and 1/A^2."""
        return self.cpr(3).taylor()

    def Z(self, freqs: np.ndarray) -> np.ndarray:
        """Impedance of the linear inductance at the bias."""
        return inductance(freqs, self.taylor()[0])

    def current_scale(self) -> float:
        """
        Current scale of the nonlinearity (A): the cubic expansion holds well below it.

        ``phi0 / L`` at the bias for Josephson elements (``Ic`` for an unbiased junction);
        the flux across them swings by about one reduced radian at this current.
        """
        return PHI0 / (2 * np.pi * self.taylor()[0])


class NonlinearInductance(NonlinearOnePort):
    """Generic nonlinear inductance given directly by its coefficients."""

    name: Literal["NonlinearInductance"] = "NonlinearInductance"
    L: PositiveFloat
    epsilon: float = 0.0
    xi: float = 0.0

    def taylor(self) -> Taylor:
        """The given ``(L, epsilon, xi)``."""
        return self.L, self.epsilon, self.xi

    def current_scale(self) -> float:
        """``1/sqrt(|xi|)``, or ``1/|epsilon|`` without ``xi`` (``inf`` if linear)."""
        if self.xi:
            return 1 / np.sqrt(abs(self.xi))
        return 1 / abs(self.epsilon) if self.epsilon else np.inf


class KineticInductance(NonlinearOnePort):
    """
    Kinetic inductance ``L(I) = L0 (1 + (I/Istar)^2 + (I/Istar2)^4)`` at dc bias ``Idc``.

    ``L`` is the inductance at the bias, ``L0 (1 + Idc^2/Istar^2 + ...)``;
    ``qp_loss`` adds the quasiparticle loss ``Z = j w L (1 - j qp_loss f)``.
    Without ``Istar`` the inductance is linear.
    """

    name: Literal["KineticInductance"] = "KineticInductance"
    L: PositiveFloat
    Istar: PositiveFloat | None = None
    Istar2: PositiveFloat | None = None
    Idc: NonNegativeFloat = 0.0
    qp_loss: NonNegativeFloat = Field(
        0.0, description="Quasiparticle-loss coefficient."
    )

    def cpr(self, order: int = 3) -> CPR:
        """Exact: ``Phi(I) = L0 (I + I^3/(3 Istar^2) + I^5/(5 Istar2^4))`` about ``Idc``."""
        Is, Is2, I = self.Istar, self.Istar2, self.Idc
        inv2 = 0.0 if Is is None else 1 / Is**2
        inv4 = 0.0 if Is2 is None else 1 / Is2**4
        L0 = self.L / (1 + I**2 * inv2 + I**4 * inv4)
        phi = np.polynomial.Polynomial([0, L0, 0, L0 * inv2 / 3, 0, L0 * inv4 / 5])
        coef = phi(np.polynomial.Polynomial([I, 1])).coef  # powers of i = I - Idc
        b = np.pad(coef, (0, max(0, order + 1 - len(coef))))[: order + 1]
        b[0] = 0.0
        return CPR.from_current_form(self.L, b)

    def Z(self, freqs: np.ndarray) -> np.ndarray:
        """Impedance with quasiparticle loss."""
        return inductance(freqs, self.L) * (1 - 1j * self.qp_loss * freqs)

    def current_scale(self) -> float:
        """``Istar`` (``inf`` if linear)."""
        return np.inf if self.Istar is None else self.Istar


class JosephsonJunction(NonlinearOnePort):
    """Josephson junction ``I = Ic sin(phi)`` carrying the dc current ``Idc < Ic``."""

    name: Literal["JosephsonJunction"] = "JosephsonJunction"
    Ic: PositiveFloat
    Idc: float = 0.0

    def cpr(self, order: int = 3) -> CPR:
        """Exact: ``Ic (sin(phi_b + phi) - sin(phi_b))`` with ``phi_b = arcsin(Idc/Ic)``."""
        if abs(self.Idc) >= self.Ic:
            raise ValueError(f"Idc = {self.Idc} must be below Ic = {self.Ic}.")
        return CPR.from_series(
            self.Ic * _sin_series(np.arcsin(self.Idc / self.Ic), order)
        )


class SNAIL(NonlinearOnePort):
    """
    SNAIL: one junction ``alpha Ic`` in a loop with ``n`` junctions ``Ic``, flux ``flux`` (in Phi0).

    ``U/E_J = -alpha cos(phi) - n cos((phi - phi_ext)/n)``, expanded about its minimum
    without dc current (Frattini, PhD thesis 2021, Sec. 2.1).
    """

    name: Literal["SNAIL"] = "SNAIL"
    Ic: PositiveFloat
    alpha: PositiveFloat
    n: PositiveInt = 3
    flux: float = 0.0

    def cpr(self, order: int = 3) -> CPR:
        """Exact derivatives of the potential at its global minimum (dipole phase = SNAIL phase)."""
        a, n, pe = self.alpha, self.n, 2 * np.pi * self.flux

        def c1(p):
            return a * np.sin(p) + np.sin((p - pe) / n)

        # One period of U is 2 pi n; locate the global minimum on a grid, refine the root of c1.
        g = np.linspace(0, 2 * np.pi * n, 4096, endpoint=False)
        U = -a * np.cos(g) - n * np.cos((g - pe) / n)
        j, h = int(np.argmin(U)), g[1] - g[0]
        p = brentq(c1, g[j] - h, g[j] + h)
        # I / Ic = alpha sin(p + x) + sin((p - pe + x) / n), x the dipole phase about p
        inner = _sin_series((p - pe) / n, order) * float(n) ** -np.arange(order + 1)
        return CPR.from_series(self.Ic * (a * _sin_series(p, order) + inner))


class RFSQUID(NonlinearOnePort):
    """
    rf-SQUID: a linear inductance ``L`` shunted by a junction ``Ic``, loop flux ``flux`` (in Phi0).

    ``L_junction`` is a linear inductance in series with the junction inside the loop
    (parasitic or a large junction, as in Gaydamachenko et al., PRApplied 23, 064053
    (2025)). Without a dc current through the dipole, the junction phase obeys
    ``delta + beta sin(delta) = 2 pi flux`` with ``beta = 2 pi Ic (L + L_junction) / Phi0 < 1``.
    The dipole flux is the flux across ``L``.
    """

    name: Literal["RFSQUID"] = "RFSQUID"
    Ic: PositiveFloat
    L: PositiveFloat
    flux: float = 0.0
    L_junction: NonNegativeFloat = 0.0

    def cpr(self, order: int = 3) -> CPR:
        """
        Exact: ``I = Phi/L + Ic (sin(delta) - sin(delta_0))``, with the junction phase from
        ``(delta - delta_0) + a (sin(delta) - sin(delta_0)) = phi`` reverted as a power series,
        ``a = 2 pi L_junction Ic / Phi0``.
        """
        k = 2 * np.pi / PHI0
        beta, pe = k * self.Ic * (self.L + self.L_junction), 2 * np.pi * self.flux
        if beta >= 1:
            raise ValueError(f"beta = {beta:.3g} >= 1: hysteretic rf-SQUID.")
        d0 = brentq(lambda x: x + beta * np.sin(x) - pe, pe - 1, pe + 1)
        s_junction = _sin_series(d0, order)
        phi_of_delta = k * self.L_junction * self.Ic * s_junction
        phi_of_delta[1] += 1
        a = self.Ic * _compose(s_junction, _revert(phi_of_delta))
        a[1] += 1 / (k * self.L)
        return CPR.from_series(a)


def dipole_cpr(model: OnePortModel, order: int = 3) -> CPR:
    """
    Current-phase relation of a purely inductive dipole at dc, exact to ``phi^order``.

    ``model`` is a nonlinear dipole, a linear ``Inductance`` or a ``OnePortArray`` of
    them, nested at will. Every element keeps its own bias. Capacitive or resistive
    parts make the dipole dynamic and raise ``ValueError``.
    """
    if isinstance(model, NonlinearOnePort):
        return model.cpr(order)
    if isinstance(model, Inductance):
        return CPR(model.L, np.eye(1, order + 1, 1)[0])
    if not isinstance(model, OnePortArray):
        raise ValueError(f"{type(model).__name__} is not an inductive element.")
    # Like OnePortArray.Z, repetitions N belong to the two-port placement, not the dipole.
    parts = [dipole_cpr(c, order) for c in model.cells]
    return CPR.parallel(parts) if model.parallel else CPR.series(parts)


def dipole_taylor(model: OnePortModel) -> Taylor:
    """``(L, eps, xi)`` of a purely inductive dipole (:func:`dipole_cpr` to cubic order)."""
    return dipole_cpr(model, 3).taylor()


def _dipoles(model: Any) -> Iterator[NonlinearOnePort]:
    """Every nonlinear dipole in a model, nested arrays included."""
    if isinstance(model, NonlinearOnePort):
        yield model
    for cell in getattr(model, "cells", None) or []:
        yield from _dipoles(cell)


def pump_warning(model: Any, current: float, fraction: float = 0.5) -> bool:
    """
    Log a warning when an input current exceeds ``fraction`` of a nonlinear element's
    :meth:`~NonlinearOnePort.current_scale`, where the cubic expansion becomes
    unreliable. Compares the incident current; the current through an element also
    depends on where it sits in the cell. Returns whether it warned.
    """
    scale, element = min(
        ((d.current_scale(), type(d).__name__) for d in _dipoles(model)),
        default=(np.inf, ""),
    )
    if current <= fraction * scale:
        return False
    log.warning(
        "Input current %.3g A is %.2f of the current scale %.3g A of %s: higher-order "
        "terms beyond the cubic expansion can change the gain by several dB.",
        current,
        current / scale,
        scale,
        element,
    )
    return True
