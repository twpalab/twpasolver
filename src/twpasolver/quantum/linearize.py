"""
Linearised Bloch CMEs around a classical pump, in canonical flux variables.

A kept term of weak mode ``n`` in direction ``sigma = +-1`` (physical x, unit
cells) reads

    dA_n^sigma/dx += c_q e^{j r_q x} prod_{pumps} A_p^{tau_p (*)} A_w^{tau_w (*)}

Terms and coefficients come from the classical ``bloch_fb._segment_rows``:
forward-solve rows give ``sigma = +1``, backward-solve rows (solved in
``s = L - x``) give ``sigma = -1`` with ``-c_b`` and ``G -> -G``. With
small-signal terms every weak row has exactly one weak input. The flux variables
``a = A sqrt(W / 4 hbar omega)`` (lossless ``W``) make the generator ``K``
Hamiltonian, ``K^dag Sigma + Sigma K = 0`` with ``Sigma = diag(+1, -1, -1, +1)``
on ``v = (a^+, a^-, a^{+*}, a^{-*})``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from twpasolver.cmes.bloch_fb import _segment_rows
from twpasolver.quantum.background import Background


@dataclass
class LinearTerms:
    """Kept linear terms of one frequency point (current basis)."""

    active: list[int]  # mode-array indices of the active weak modes
    tgt: np.ndarray  # (T,) row in the 2M non-conjugated block (a^+, a^-)
    src: np.ndarray  # (T,) column in the 4M vector (a^+, a^-, a^+*, a^-*)
    coeff: np.ndarray  # (T,) complex
    phase: np.ndarray  # (T,) residual phase r_q (term ~ e^{j r_q x})
    slots: np.ndarray  # (T, 3) indices into the pump-field vector (padding -> 1)
    scale: np.ndarray  # (M,) sqrt(W / omega) of the active modes


def active_weak_modes(bg: Background, i: int, w_tol: float = 1e-6) -> list[int]:
    """Weak modes that are canonical travelling waves at frequency point ``i``."""
    W = bg.tables["W"][i, 0]
    weights = bg.tables.get("edge_weights")
    out = []
    for n in bg.weak:
        ok = (
            (weights is None or weights[i, 0, n] > 0)
            and bg.problem.freqs[i, n] > 0
            and np.isfinite(W[n])
            and W[n].real > 0
            and abs(W[n].imag) <= w_tol * abs(W[n])
        )
        if ok:
            out.append(n)
    return out


def linear_terms(
    bg: Background, i: int, active: list[int] | None = None
) -> LinearTerms:
    """Collect the kept linear terms of frequency point ``i``."""
    if active is None:
        active = active_weak_modes(bg, i)
    pr, t = bg.problem, bg.tables
    n_modes, M, Np = pr.n_modes, len(active), len(bg.pump)
    wpos = {n: j for j, n in enumerate(active)}
    ppos = {p: j for j, p in enumerate(bg.pump)}
    kappas = np.ascontiguousarray(pr.gammas[i].imag.T)  # (n_seg, n_modes): -k
    k = -kappas[0]
    r3, r4, _, _, g3, g4, c3f, c3b, c4f, c4b = _segment_rows(
        kappas,
        pr.relations_3wm,
        pr.relations_4wm,
        t["base_3wm"],
        t["base_4wm"],
        t["prefac"][i],
        t["phi_plus"][i],
        t["phi_minus"][i],
        t["L_nl"],
        t["positions"],
        t["n_cells"],
        t["pw3"][i],
        t["pw4"][i],
        bg.config.kappa_cutoff,
        t["m_max"][i],
    )

    tgt, src, coeff, phase, slots = [], [], [], [], []
    for rows, gs, cfs, cbs in ((r3, g3, c3f, c3b), (r4, g4, c4f, c4b)):
        n_in = rows.shape[1] - 3
        for row, G, c_f, c_b in zip(rows, gs, cfs, cbs):
            n = int(row[0])
            if n not in wpos:
                continue  # pump row (background) or inactive weak target
            for sigma, c in ((1, c_f), (-1, -c_b)):
                if c == 0:
                    continue
                # Field blocks: own, conj own, counter, conj counter.
                Phi, col, sl = sigma * k[n], -1, []
                for idx in row[1 : 1 + n_in]:
                    block, m = divmod(int(idx), n_modes)
                    tau, cj = (sigma if block < 2 else -sigma), block % 2
                    Phi -= (-1 if cj else 1) * tau * k[m]
                    off = (0 if tau > 0 else 1) + 2 * cj
                    if m in ppos:
                        sl.append(ppos[m] + off * Np)
                    elif m in wpos:
                        col = wpos[m] + off * M
                if col < 0:
                    continue  # inactive weak input: its processes are dropped
                tgt.append(wpos[n] + (0 if sigma > 0 else M))
                src.append(col)
                coeff.append(c)
                phase.append(Phi + sigma * G)
                slots.append(sl + [4 * Np] * (3 - len(sl)))
    W = t["W"][i, 0, active].real
    return LinearTerms(
        active=list(active),
        tgt=np.asarray(tgt, dtype=np.int64),
        src=np.asarray(src, dtype=np.int64),
        coeff=np.asarray(coeff, dtype=np.complex128),
        phase=np.asarray(phase, dtype=np.float64),
        slots=np.asarray(slots, dtype=np.int64).reshape(-1, 3),
        scale=np.sqrt(W / (2 * np.pi * pr.freqs_hz[i, active])),
    )


def pump_field(bg: Background, x: np.ndarray) -> np.ndarray:
    """Pump field vector ``[A^+, A^-, A^+*, A^-*, 1]`` at positions ``x``: (n_x, 4Np+1)."""
    P = bg.pump
    data = np.concatenate([bg.pump_fwd[P], bg.pump_bwd[P]], axis=0)
    A = CubicSpline(bg.x, data, axis=1)(np.atleast_1d(x)).T  # (n_x, 2Np)
    return np.concatenate([A, np.conj(A), np.ones((len(A), 1))], axis=1)


def generator(terms: LinearTerms, pf: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Flux-basis generator ``K(x)`` on ``v = (a^+, a^-, a^{+*}, a^{-*})``.

    Parameters
    ----------
    terms : LinearTerms
    pf : (n_x, 4Np+1) pump-field vectors at ``x``
    x : (n_x,) positions

    Returns
    -------
    (n_x, 4M, 4M) complex
    """
    M = len(terms.active)
    nx = len(x)
    top: np.ndarray = np.zeros((nx, 2 * M * 4 * M), dtype=np.complex128)
    if len(terms.coeff):
        vals = (
            terms.coeff[None, :]
            * np.exp(1j * np.outer(x, terms.phase))
            * pf[:, terms.slots[:, 0]]
            * pf[:, terms.slots[:, 1]]
            * pf[:, terms.slots[:, 2]]
        )
        flat = terms.tgt * (4 * M) + terms.src
        scatter = np.zeros((len(flat), 8 * M * M))
        scatter[np.arange(len(flat)), flat] = 1.0
        top = vals @ scatter
    top = top.reshape(nx, 2 * M, 4 * M)
    s = terms.scale
    s_row = np.r_[s, s]
    s_col = np.r_[s, s, s, s]
    top = top * s_row[None, :, None] / s_col[None, None, :]
    K1 = top[:, :, : 2 * M]
    K2 = top[:, :, 2 * M :]
    return np.concatenate(
        [
            np.concatenate([K1, K2], axis=2),
            np.concatenate([K2.conj(), K1.conj()], axis=2),
        ],
        axis=1,
    )


def sigma_metric(M: int) -> np.ndarray:
    """``Sigma = diag(+1, -1, -1, +1)`` (blocks of M) on ``(a^+, a^-, a^{+*}, a^{-*})``."""
    return np.diag(np.r_[np.ones(M), -np.ones(M), -np.ones(M), np.ones(M)])


def hamiltonian_defect(K: np.ndarray) -> float:
    """``max ||K^dag Sigma + Sigma K|| / max ||K||`` over the stack (0 if K = 0)."""
    M = K.shape[-1] // 4
    S = sigma_metric(M)
    R = np.swapaxes(K.conj(), -1, -2) @ S + S @ K
    scale = np.abs(K).max()
    return float(np.abs(R).max() / scale) if scale > 0 else 0.0
