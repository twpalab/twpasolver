"""
Linearised Bloch CMEs around a classical pump, in canonical flux variables.

A kept term of weak mode ``n`` in direction ``sigma = +-1`` (physical x, unit
cells) reads

    dA_n^sigma/dx += c_q e^{j r_q x} prod_{pumps} A_p^{tau_p (*)} A_w^{tau_w (*)}

Terms and coefficients come from the classical ``bloch_fb._segment_rows``:
forward-solve rows give ``sigma = +1``, backward-solve rows (solved in
``s = L - x``) give ``sigma = -1`` with ``-c_b`` and ``G -> -G``. With
small-signal terms every weak row has exactly one weak input. The
flux-conserving part ``K_c`` of the loss generator enters as terms without pump
factors; its dissipative part becomes the loss blocks of the solver. The flux variables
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
    """Kept linear terms of one frequency point, over all weak modes (current basis)."""

    seg: np.ndarray  # (T,) segment of the term
    tgt: np.ndarray  # (T,) row in the 2M non-conjugated block (a^+, a^-)
    src: np.ndarray  # (T,) column in the 4M vector (a^+, a^-, a^+*, a^-*)
    coeff: np.ndarray  # (T,) complex
    phase: np.ndarray  # (T,) residual phase r_q (term ~ e^{j r_q x}, x segment-local)
    slots: np.ndarray  # (T, 3) indices into the pump-field vector (padding -> 1)
    scale: np.ndarray  # (n_seg, M) sqrt(W / omega) of the weak modes (1 if inactive)


def canonical_modes(bg: Background, i: int, w_tol: float = 1e-6) -> np.ndarray:
    """
    Weak modes that are canonical travelling waves, per segment: (n_seg, M) bool.

    A mode outside (in a stopband, or switched off by the stopband guard) has no
    mixing there and crosses the segment as a passive linear wave.
    """
    W = bg.tables["W"][i][:, bg.weak]
    ok = np.isfinite(W) & (W.real > 0) & (np.abs(W.imag) <= w_tol * np.abs(W))
    weights = bg.tables.get("edge_weights")
    if weights is not None:
        ok &= weights[i][:, bg.weak] > 0
    return ok


def linear_terms(bg: Background, i: int, on: np.ndarray | None = None) -> LinearTerms:
    """
    Collect the kept linear terms of frequency point ``i``, segment by segment.

    ``on`` (n_seg, M): weak modes taking part in each segment (default
    :func:`canonical_modes`).
    """
    if on is None:
        on = canonical_modes(bg, i)
    pr, t = bg.problem, bg.tables
    n_modes, M, Np = pr.n_modes, len(bg.weak), len(bg.pump)
    ppos = {p: j for j, p in enumerate(bg.pump)}
    pad = [4 * Np] * 3
    kappas = np.ascontiguousarray(pr.gammas[i].imag.T)  # (n_seg, n_modes): -k
    r3, r4, off3, off4, g3, g4, c3f, c3b, c4f, c4b = _segment_rows(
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

    seg, tgt, src, coeff, phase, slots = [], [], [], [], [], []
    for s in range(len(kappas)):
        k = -kappas[s]
        wpos = {n: j for j, n in enumerate(bg.weak) if on[s, j]}
        for rows, gs, cfs, cbs, off in (
            (r3, g3, c3f, c3b, off3),
            (r4, g4, c4f, c4b, off4),
        ):
            n_in = rows.shape[1] - 3
            for q in range(off[s], off[s + 1]):
                n = int(rows[q, 0])
                if n not in wpos:
                    continue  # pump row (background) or weak target not taking part
                for sigma, c in ((1, cfs[q]), (-1, -cbs[q])):
                    if c == 0:
                        continue
                    # Field blocks: own, conj own, counter, conj counter.
                    Phi, col, sl = sigma * k[n], -1, []
                    for idx in rows[q, 1 : 1 + n_in]:
                        block, m = divmod(int(idx), n_modes)
                        tau, cj = (sigma if block < 2 else -sigma), block % 2
                        Phi -= (-1 if cj else 1) * tau * k[m]
                        off_ = (0 if tau > 0 else 1) + 2 * cj
                        if m in ppos:
                            sl.append(ppos[m] + off_ * Np)
                        elif m in wpos:
                            col = wpos[m] + off_ * M
                    if col < 0:
                        continue  # weak input not taking part: process dropped
                    seg.append(s)
                    tgt.append(wpos[n] + (0 if sigma > 0 else M))
                    src.append(col)
                    coeff.append(c)
                    phase.append(Phi + sigma * gs[q])
                    slots.append(sl + pad[len(sl) :])
        # Flux-conserving part of the loss generator: no pump factor.
        for j in wpos.values():
            Kc, r = t["K_c"][i, s, j], t["r_loss"][i, s, j]
            for a in (0, 1):
                for b in (0, 1):
                    if Kc[a, b] != 0:
                        seg.append(s)
                        tgt.append(j + a * M)
                        src.append(j + b * M)
                        coeff.append(Kc[a, b])
                        phase.append((b - a) * r)
                        slots.append(pad)
    W = np.abs(t["W"][i][:, bg.weak])
    scale = np.where(on, np.sqrt(W / (2 * np.pi * pr.freqs_hz[i, bg.weak])), 1.0)
    return LinearTerms(
        seg=np.asarray(seg, dtype=np.int64),
        tgt=np.asarray(tgt, dtype=np.int64),
        src=np.asarray(src, dtype=np.int64),
        coeff=np.asarray(coeff, dtype=np.complex128),
        phase=np.asarray(phase, dtype=np.float64),
        slots=np.asarray(slots, dtype=np.int64).reshape(-1, 3),
        scale=scale,
    )


def pump_field(bg: Background, x: np.ndarray) -> np.ndarray:
    """Pump field vector ``[A^+, A^-, A^+*, A^-*, 1]`` at positions ``x``: (n_x, 4Np+1)."""
    x = np.atleast_1d(x)
    b, P = bg.problem.seg_bounds, bg.pump
    data = np.concatenate([bg.pump_fwd[P], bg.pump_bwd[P]], axis=0)
    seg = np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(b) - 2)
    # Envelopes are segment-local: interpolate each segment on its own points.
    on_junction = np.isin(bg.x, b[1:-1])
    A = np.empty((len(x), data.shape[0]), dtype=np.complex128)
    for s in np.unique(seg):
        on = (bg.x >= b[s]) & (bg.x <= b[s + 1]) & ~on_junction
        A[seg == s] = CubicSpline(bg.x[on], data[:, on], axis=1)(x[seg == s]).T
    return np.concatenate([A, np.conj(A), np.ones((len(x), 1))], axis=1)
