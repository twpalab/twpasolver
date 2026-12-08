"""
Quantum observables from the device block ``(S, D, C)``.

Port vectors are ``[left external port; right external port]``, each
``(a_1..a_M, a_1^dag..a_M^dag)`` over the active weak modes. All covariances
are symmetrised, ``<{v, v^dag}>/2``, so vacuum is ``1/2``.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

HBAR = 1.054571817e-34
KB = 1.380649e-23


def bose(omega: np.ndarray, temperature: float) -> np.ndarray:
    """Thermal occupation at angular frequency ``omega``."""
    if temperature <= 0:
        return np.zeros_like(omega, dtype=np.float64)
    return 1.0 / np.expm1(HBAR * omega / (KB * temperature))


def full_J(M: int) -> np.ndarray:
    """Commutator of free fields on ``[left port; right port]``: ``diag(I, -I, I, -I)``."""
    j = np.r_[np.ones(M), -np.ones(M)]
    return np.diag(np.r_[j, j]).astype(np.complex128)


def port_index(M: int, port: int, mode: int, dagger: bool = False) -> int:
    """Index of ``a_mode`` (or its adjoint) of external port 0 (input) or 1 (output)."""
    return port * 2 * M + (M if dagger else 0) + mode


def quadrature_covariance(V: np.ndarray) -> np.ndarray:
    """
    Real covariance of ``(q_1..q_m, p_1..p_m)`` from the complex one of
    ``(b_1..b_m, b_1^dag..b_m^dag)``; ``q = (b + b^dag)/sqrt2``, vacuum ``1/2``.
    """
    m = V.shape[0] // 2
    I = np.eye(m)
    U = np.block([[I, I], [-1j * I, 1j * I]]) / np.sqrt(2)
    Vx = U @ V @ U.conj().T
    return 0.5 * (Vx + Vx.T).real


def log_negativity(Vx: np.ndarray) -> float:
    """Logarithmic negativity of a two-mode Gaussian state, ordering ``(q1, q2, p1, p2)``."""
    P = np.diag([1, 1, 1, -1])
    Vpt = P @ Vx @ P
    Om = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    nu = np.sort(np.abs(np.linalg.eigvals(1j * Om @ Vpt)))
    return float(max(0.0, -np.log2(2 * nu[0])))


def epr_variance(Vx: np.ndarray) -> float:
    """
    ``min Var[(X_1(t1) - X_2(t2))/sqrt2]`` over both LO phases, relative to vacuum.

    ``X(t) = q cos t + p sin t``; ordering ``(q1, q2, p1, p2)``. Below 1 means
    two-mode squeezing. A grid over the two angles picks the basin, which
    ``scipy.optimize.minimize`` refines.
    """

    def var(a, b):
        w = np.stack([np.cos(a), -np.cos(b), np.sin(a), -np.sin(b)])
        return np.einsum("i...,ij,j...->...", w, Vx, w)

    # var is pi-periodic in (t1, t2) jointly
    g = np.linspace(0, np.pi, 256, endpoint=False)
    A, B = np.meshgrid(g, 2 * g, indexing="ij")
    k = np.unravel_index(np.argmin(var(A, B)), A.shape)
    return float(minimize(lambda t: var(*t), [A[k], B[k]], method="BFGS").fun)


def observables(
    S: np.ndarray,
    D: np.ndarray | None,
    C: np.ndarray,
    labels: list[str],
    n_in: np.ndarray,
    signal: int = 0,
    idler: int | None = None,
) -> dict[str, object]:
    """
    Observables of one frequency point.

    Parameters
    ----------
    S, D, C : (4M, 4M) device block (``D`` may be None: no commutator check)
    labels : names of the M active weak modes
    n_in : (M,) thermal occupation of the inputs (both external ports)
    signal, idler : positions of signal and idler among the active modes
    """
    M = len(labels)
    J = full_J(M)
    nn = np.r_[n_in, n_in, n_in, n_in]
    Sig_in = np.diag(nn + 0.5)
    Sig_out = S @ Sig_in @ S.conj().T + C
    Sig_out = 0.5 * (Sig_out + Sig_out.conj().T)
    comm = S @ J @ S.conj().T + D if D is not None else None

    i_in = port_index(M, 0, signal)
    o_s = port_index(M, 1, signal)
    G = abs(S[o_s, i_in]) ** 2
    N_out = Sig_out[o_s, o_s].real
    N_sig = G * (n_in[signal] + 0.5)
    added = (N_out - N_sig) / G
    eta = 0.5 * G / N_out
    eta_ideal = G / (2 * G - 1) if G > 1 else 1.0

    out = {
        "gain_db": 10 * np.log10(G),
        "S21": S[o_s, i_in],
        "S11": S[port_index(M, 0, signal), i_in],
        "S22": S[o_s, port_index(M, 1, signal)],
        "S12": S[port_index(M, 0, signal), port_index(M, 1, signal)],
        "added_noise": added,
        "caves_bound": 0.5 * (1 - 1 / G) if G > 1 else 0.0,
        "quantum_efficiency": eta,
        "qe_ideal": eta_ideal,
        "qe_normalized": eta / eta_ideal,
        "commutator_signal": comm[o_s, o_s].real if comm is not None else np.nan,
        "commutator_defect": (
            float(np.abs(comm - J).max()) if comm is not None else np.nan
        ),
    }
    if idler is not None:
        o_i = port_index(M, 1, idler)
        rows = [o_s, o_i, o_s + M, o_i + M]
        Vx = quadrature_covariance(Sig_out[np.ix_(rows, rows)])
        lam = np.linalg.eigvalsh(Vx)
        out.update(
            {
                "idler_gain_db": 20
                * np.log10(abs(S[o_i, port_index(M, 0, signal, True)]) + 1e-300),
                "squeezing_db": 10 * np.log10(2 * lam[0]),
                "antisqueezing_db": 10 * np.log10(2 * lam[-1]),
                "epr_variance_db": 10 * np.log10(epr_variance(Vx)),
                "log_negativity": log_negativity(Vx),
            }
        )
    return out


def output_noise(result: dict, n_in: np.ndarray, n_out: np.ndarray) -> np.ndarray:
    """
    Output noise of every weak mode at the output port, in quanta, (F, M).

    Symmetrised (vacuum 1/2) diagonal of ``S V_in S^dag + C`` for inputs in thermal
    states with occupations ``n_in`` at the input port and ``n_out`` at the output
    port, each broadcastable to (F, M) over ``result["weak_modes"]`` (signal
    first; frequencies in ``result["weak_freqs_hz"]``). The loss baths keep the
    ``temperature`` of the run, through ``C``. Useful for inputs at different
    temperatures, e.g. a Y-factor measurement with a hot source at the input.
    """
    S, C = result["S"], result["C"]
    F, n, _ = S.shape
    n_in, n_out = (np.broadcast_to(x, (F, n // 4)) for x in (n_in, n_out))
    nn = np.concatenate([n_in, n_in, n_out, n_out], axis=1) + 0.5
    V = np.einsum("fik,fk->fi", np.abs(S) ** 2, nn) + np.einsum("fii->fi", C).real
    return V[:, n // 2 : 3 * n // 4]
