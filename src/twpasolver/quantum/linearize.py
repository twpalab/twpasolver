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
``a = A sqrt(W / 2 hbar omega)`` (lossless ``W``) make the generator ``K``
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
    pad = 4 * Np  # pump-field entry equal to 1
    kappas = np.ascontiguousarray(t["gammas"][i].imag.T)  # (n_seg, n_modes): -k
    # Rows driving a pump belong to the background: skip their coefficients.
    w3 = np.isin(pr.relations_3wm[:, 0], bg.weak)
    w4 = np.isin(pr.relations_4wm[:, 0], bg.weak)
    r3, r4, off3, off4, g3, g4, c3f, c3b, c4f, c4b = _segment_rows(
        kappas,
        np.ascontiguousarray(pr.relations_3wm[w3]),
        np.ascontiguousarray(pr.relations_4wm[w4]),
        np.ascontiguousarray(t["base_3wm"][:, w3]),
        np.ascontiguousarray(t["base_4wm"][:, w4]),
        t["prefac"][i],
        t["phi_plus"][i],
        t["phi_minus"][i],
        t["L_nl"],
        t["positions"],
        t["n_cells"],
        np.ascontiguousarray(t["pw3"][i][:, w3]),
        np.ascontiguousarray(t["pw4"][i][:, w4]),
        bg.config.kappa_cutoff,
        t["m_max"][i],
    )

    n_seg = len(kappas)
    # Position of every mode among the weak modes taking part in each segment
    # (-1 otherwise) and among the pump modes.
    wpos = np.full((n_seg, n_modes), -1)
    wpos[:, bg.weak] = np.where(on, np.arange(M), -1)
    ppos = np.full(n_modes, -1)
    ppos[bg.pump] = np.arange(Np)
    parts = []
    for rows, gs, cfs, cbs, off in ((r3, g3, c3f, c3b, off3), (r4, g4, c4f, c4b, off4)):
        seg = np.repeat(np.arange(n_seg), np.diff(off))
        n = rows[:, 0]
        # Field blocks of the inputs: own, conj own, counter, conj counter.
        block, m = np.divmod(rows[:, 1:-2], n_modes)
        cj = block % 2
        wt, wi = wpos[seg, n], wpos[seg[:, None], m]
        weak_in = wi >= 0
        # Weak target and one weak input taking part; pump rows and processes
        # with a weak mode not taking part are dropped.
        keep = (wt >= 0) & (weak_in.sum(1) == 1) & ((ppos[m] >= 0) | weak_in).all(1)
        k = -kappas[seg]
        kn, km = k[np.arange(len(n)), n], np.take_along_axis(k, m, 1)
        for sigma, c in ((1, cfs), (-1, -cbs)):
            tau = np.where(block < 2, sigma, -sigma)
            offs = (tau < 0) + 2 * cj
            sel = keep & (c != 0)
            sl = np.where(weak_in, pad, ppos[m] + offs * Np)
            sl = np.concatenate([sl, np.full((len(sl), 3 - sl.shape[1]), pad)], 1)
            parts.append(
                (
                    seg[sel],
                    wt[sel] + (0 if sigma > 0 else M),
                    np.where(weak_in, wi + offs * M, -1).max(1)[sel],
                    c[sel],
                    (sigma * kn - ((1 - 2 * cj) * tau * km).sum(1) + sigma * gs)[sel],
                    sl[sel],
                )
            )
    # Flux-conserving part of the loss generator: no pump factor.
    s_on, j_on = np.nonzero(on)
    Kc, r = t["K_c"][i][s_on, j_on], t["r_loss"][i][s_on, j_on]
    for a in (0, 1):
        for b in (0, 1):
            sel = Kc[:, a, b] != 0
            parts.append(
                (
                    s_on[sel],
                    j_on[sel] + a * M,
                    j_on[sel] + b * M,
                    Kc[sel, a, b],
                    (b - a) * r[sel],
                    np.full((sel.sum(), 3), pad),
                )
            )
    seg, tgt, src, coeff, phase, slots = (np.concatenate(x) for x in zip(*parts))
    W = np.abs(t["W"][i][:, bg.weak])
    scale = np.where(on, np.sqrt(W / (2 * np.pi * pr.freqs_hz[i, bg.weak])), 1.0)
    return LinearTerms(
        seg=seg.astype(np.int64),
        tgt=tgt.astype(np.int64),
        src=src.astype(np.int64),
        coeff=coeff.astype(np.complex128),
        phase=phase.astype(np.float64),
        slots=slots.astype(np.int64),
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
