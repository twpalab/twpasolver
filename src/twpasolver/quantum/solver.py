"""
Linearised quantum input-output model of a TWPA in the Bloch-mode basis.

1. classical background: pump, loss generators and lossless Bloch tables of
   every segment (:mod:`twpasolver.quantum.background`);
2. kept linear terms of every segment (:mod:`twpasolver.quantum.linearize`);
3. the device as a cascade of Gaussian blocks: device ends and segment
   junctions, and in every segment ``L(h/2) P L(h) ... P L(h/2)``, joined with
   the Redheffer star product, all frequency points in parallel
   (:mod:`twpasolver.quantum.kernels`);
4. observables (:mod:`twpasolver.quantum.observables`).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from twpasolver.analysis.linear import segments_of
from twpasolver.cmes.bloch import supercell_matrix
from twpasolver.cmes.solver_config import BlochSolverConfig, RKSolverConfig
from twpasolver.logger import log
from twpasolver.modes_rwa import ModeSet
from twpasolver.quantum.background import Background, build_background
from twpasolver.quantum.kernels import (
    _generator,
    collocation_weights,
    device_gain_nb,
    device_nb,
)
from twpasolver.quantum.linearize import canonical_modes, linear_terms_all, pump_field
from twpasolver.quantum.observables import bose, observables


def _junction(left, T, right, omega):
    """
    Per-mode scattering across a two-port ``T``: (A^-_l, A^+_r) from (A^+_l, A^-_r).

    ``left``/``right`` are ``(Zb+, Zb-, W, ph)``: Bloch vectors ``(Zb+, 1)``,
    ``(-Zb-, 1)``, flux normalisation ``sqrt(W / 2 omega)`` and the phase
    ``e^{-jkL}`` of the left envelopes at the boundary (1 for a start).
    ``(V, I)`` on the left equals ``T`` times ``(V, I)`` on the right.
    """
    (Zpl, Zml, Wl, ph), (Zpr, Zmr, Wr, _) = left, right
    one = np.ones(omega.shape)
    Tp = np.einsum("...ij,...j->...i", T, np.stack([Zpr, one], -1))
    Tm = np.einsum("...ij,...j->...i", T, np.stack([-Zmr, one], -1))
    lhs = np.stack([np.stack([-Zml, one], -1), -Tp], -1)
    rhs = np.stack([-np.stack([Zpl, one], -1), Tm], -1)
    with np.errstate(all="ignore"):
        s = np.linalg.solve(lhs, rhs)
        nrm = np.stack(
            [np.sqrt(np.abs(Wl) / (2 * omega)), np.sqrt(np.abs(Wr) / (2 * omega))], -1
        )
    s = s * nrm[..., :, None] / nrm[..., None, :]
    s[..., 0, 0] *= ph * ph
    s[..., 0, 1] *= ph
    s[..., 1, 0] *= ph
    return s


def _star2(a, b):
    """Redheffer star product of per-mode 2x2 scatterers (``a`` on the left)."""
    den = 1 - a[..., 1, 1] * b[..., 0, 0]
    out = np.empty_like(a)
    out[..., 0, 0] = a[..., 0, 0] + a[..., 0, 1] * b[..., 0, 0] * a[..., 1, 0] / den
    out[..., 0, 1] = a[..., 0, 1] * b[..., 0, 1] / den
    out[..., 1, 0] = b[..., 1, 0] * a[..., 1, 0] / den
    out[..., 1, 1] = b[..., 1, 1] + b[..., 1, 0] * a[..., 1, 1] * b[..., 0, 1] / den
    return out


def _segment_scattering(seg, f_hz, Zr):
    """Per-mode scattering of a whole lossy segment between lines of impedance ``Zr``."""
    T = supercell_matrix(seg, f_hz.ravel()).reshape(*f_hz.shape, 2, 2)
    A, B, C, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]
    den = A + B / Zr + C * Zr + D
    # Current amplitudes with currents referenced to +x: reflections change sign.
    cell = np.stack(
        [
            np.stack([-(A + B / Zr - C * Zr - D) / den, 2 * (A * D - B * C) / den], -1),
            np.stack([2 / den, -(-A + B / Zr - C * Zr + D) / den], -1),
        ],
        -2,
    )
    out, n = np.broadcast_to(_EYE, cell.shape).copy(), seg.N
    while n:  # repeated squaring keeps every entry bounded, even deep in a stopband
        if n & 1:
            out = _star2(out, cell)
        cell, n = _star2(cell, cell), n >> 1
    return out


_EYE = np.array([[0, 1], [1, 0]], dtype=np.complex128)  # perfect transmission


def boundary_scatterers(bg: Background, analysis, on: np.ndarray) -> np.ndarray:
    """
    Flux-normalised scattering of the device ends and segment junctions.

    Returns (F, n_seg + 1, M, 2, 2): per weak mode, (left out, right out) =
    ``(A^-_left, A^+_right)`` from (left in, right in) = ``(A^+_left,
    A^-_right)`` (:func:`_junction`), with the input connector at x=0, the
    output connector seen from the device (port 2 faces the device) at x=L and
    the identity at junctions; the external lines are bases with ``Zb+- = W = Ze``.
    A mode that is not canonical in a segment (``on`` (F, n_seg, M) False)
    crosses it, and any following such segments, as a passive linear wave: the
    lossy segments' scattering is placed at the boundary where the mode
    re-enters a canonical basis, and the boundaries in between transmit it.
    """
    pr, t, w = bg.problem, bg.tables, bg.weak
    n_seg = len(pr.segments)
    f_hz = pr.freqs_hz[:, w]
    omega = 2 * np.pi * f_hz
    Ze = complex(analysis.ports.Z_ext)
    _, _, abcd_in, abcd_out = analysis.ports.tables(f_hz)
    A, B, C, D = np.moveaxis(abcd_in, -1, 0)
    T_in = np.stack([np.stack([A, B], -1), np.stack([C, D], -1)], -2)
    A, B, C, D = np.moveaxis(abcd_out, -1, 0)
    T_out = np.stack([np.stack([D, B], -1), np.stack([C, A], -1)], -2)
    eye2 = np.broadcast_to(np.eye(2, dtype=np.complex128), T_in.shape)
    ext = (
        np.full(f_hz.shape, Ze),
        np.full(f_hz.shape, Ze),
        np.full(f_hz.shape, Ze),
        1.0,
    )
    lossy = segments_of(analysis.twpa)

    left: tuple[Any, ...] = ext
    run = np.zeros(f_hz.shape, dtype=bool)  # crossing passive segments
    pre = np.broadcast_to(_EYE, (*f_hz.shape, 2, 2)).copy()  # left basis -> Ze line
    acc = pre.copy()  # passive segments so far, between Ze lines
    out = np.empty((pr.n_freq, n_seg + 1, len(w), 2, 2), dtype=np.complex128)
    for b in range(n_seg + 1):
        T = T_in if b == 0 else T_out if b == n_seg else eye2
        if b < n_seg:
            go = on[:, b]
            right = (*(t[k][:, b][:, w] for k in ("Zb_plus", "Zb_minus", "W")), 1.0)
        else:
            go, right = np.ones(f_hz.shape, dtype=bool), ext
        g = go[..., None, None]
        direct = _junction(left, T, right, omega)
        rejoin = _star2(_star2(pre, acc), _junction(ext, T, right, omega))
        out[:, b] = np.where(g, np.where(run[..., None, None], rejoin, direct), _EYE)
        if b == n_seg:
            break
        # Entering a passive segment: from the left basis onto a Ze line.
        start = ~go & ~run
        pre = np.where(start[..., None, None], _junction(left, T, ext, omega), pre)
        S_seg = _segment_scattering(lossy[b], f_hz, Ze)
        acc = np.where(
            g, _EYE, np.where(start[..., None, None], S_seg, _star2(acc, S_seg))
        )
        run = ~go
        L = pr.seg_bounds[b + 1] - pr.seg_bounds[b]
        ph_b = np.exp(1j * t["gammas"][:, w, b].imag * L)
        left = tuple(
            np.where(go, new, old) for new, old in zip((*right[:3], ph_b), left)
        )
    return out


# step_cells="auto": a first estimate, AUTO_STEP_THETA over the fastest generator rate, checked
# on a subset of the signals against twice as many steps.
AUTO_STEP_THETA = 2.0
AUTO_STEP_SAMPLES = 16
AUTO_STEP_POINTS = 24  # signals of the step check
AUTO_STEP_TOL = 0.003  # dB, gain change when the steps are doubled (subset: margin for the points between)


def _auto_steps(bg, seg_len, coeff, phase, slots, tgt, src, n_terms, scale, Kd):
    """
    Steps per segment (``step_cells="auto"``): ``AUTO_STEP_THETA`` over the fastest rate
    of the generator, the largest of its off-diagonal row-sum norm (sampled along the
    segment with the pump field there, loss included) and of the residual phase rates of
    its terms.
    """
    M = scale.shape[2]
    bounds = bg.problem.seg_bounds
    steps = np.ones(len(seg_len), dtype=np.int64)
    for s in range(len(seg_len)):
        xl = np.linspace(0.0, seg_len[s], AUTO_STEP_SAMPLES)
        pf = pump_field(bg, bounds[s] + xl)
        rate = 0.0
        for i in range(coeff.shape[0]):
            n = n_terms[i, s]
            K = _generator(
                xl,
                pf,
                coeff[i, s],
                phase[i, s],
                slots[i, s],
                tgt[i, s],
                src[i, s],
                n,
                scale[i, s],
                M,
            )
            off = np.abs(K)
            for r in range(off.shape[1]):
                off[:, r, r] = (
                    0.0  # the diagonal (self terms) is integrated exactly by the exponential
                )
            norm = off.sum(axis=2).max() + 2 * np.abs(Kd[i, s]).sum(axis=2).max()
            rate = max(rate, norm, np.abs(phase[i, s, :n]).max() if n else 0.0)
        steps[s] = max(1, int(np.ceil(seg_len[s] * rate / AUTO_STEP_THETA)))
    return steps


def quantum_response(
    analysis,
    signal_freqs,
    pump: float,
    modes: str | ModeSet = "basic_3wm",
    signal_mode: str = "s",
    pump_mode: str = "p",
    idler_mode: str | None = "i",
    tones: Mapping[str, float] | None = None,
    inputs_fwd: Mapping[str, complex] | None = None,
    inputs_bwd: Mapping[str, complex] | None = None,
    thin: float | None = None,
    bloch_config: BlochSolverConfig | None = None,
    rk_config: RKSolverConfig | None = None,
    step_cells: float | str = 2.0,
    n_nodes: int = 4,
    temperature: float = 0.0,
    loss: bool = True,
    background: Background | None = None,
    check_commutators: bool = False,
    gain_only: bool = False,
) -> dict[str, Any]:
    """
    Linearised quantum response (gain, noise, efficiency, correlations).

    Parameters
    ----------
    analysis : TWPAnalysis
        Uniform or segmented device whose cells carry their loss as ``delta``.
    signal_freqs : array
        Signal frequencies (analysis unit).
    pump, modes, signal_mode, pump_mode, tones, inputs_fwd, inputs_bwd, thin, bloch_config, rk_config :
        Classical background, see :func:`build_background`.
    idler_mode : str, optional
        Mode whose correlations with the signal are reported (None: none).
    step_cells : float or "auto"
        Step length (supercells) of the Magnus integrator (``Omega_1 +
        Omega_2``, error ~ step^2). 2 supercells with 4 nodes is within ~2e-3 dB
        of a converged reference on the holotype with 9 modes; to check a device,
        halve it and compare. ``"auto"``: a first estimate per segment from the fastest
        rate of the generator, then the largest step whose gain on ``AUTO_STEP_POINTS``
        signals changes by at most ``AUTO_STEP_TOL`` dB when the steps are doubled.
    n_nodes : int
        Gauss collocation nodes per step.
    temperature : float
        Temperature (K) of the input ports and of the loss baths.
    loss : bool
        Include the dissipative part of the loss (the pump keeps its loss).
    background : Background, optional
        Reuse a precomputed classical background.
    check_commutators : bool
        Propagate the noise commutator and report ``commutator_defect``
        ``max |S J S^dag + D - J|`` (otherwise NaN).
    gain_only : bool
        Only the scattering matrix: no noise matrices, the loss added to the
        generator instead of separate loss blocks, and only ``gain_db``,
        ``S21`` among the observables.

    Returns
    -------
    dict of arrays over the signal frequencies (NaN where the signal is not a
    canonical travelling wave, or at the degenerate point), with the device
    matrices ``S``, ``C``, ``D`` over all weak modes (``weak_modes``, signal
    first; frequencies ``weak_freqs_hz``), and the mask ``canonical``
    (F, n_seg, M) of the weak modes that mix in each segment.
    """
    bg = background or build_background(
        analysis,
        signal_freqs,
        pump,
        modes=modes,
        signal_mode=signal_mode,
        pump_mode=pump_mode,
        tones=tones,
        inputs_fwd=inputs_fwd,
        inputs_bwd=inputs_bwd,
        thin=thin,
        bloch_config=bloch_config,
        rk_config=rk_config,
    )
    pr, t, weak = bg.problem, bg.tables, bg.weak
    F, M, n_seg = pr.n_freq, len(weak), len(pr.segments)
    on = canonical_modes(bg, None)  # (F, n_seg, M)
    # Weak modes are kept if their frequency is positive (a negative one would
    # need its conjugate): elsewhere they cross segments passively.
    use = pr.freqs[:, weak] > 0
    on &= use[:, None, :]
    labels = pr.mode_labels
    if not use.all():
        log.warning(
            "Quantum model: weak mode(s) %s have a negative frequency at some points "
            "and are left out there (their conjugate is not handled).",
            sorted({labels[weak[j]] for j in np.flatnonzero(~use.all(axis=0))}),
        )

    seg_len = np.diff(pr.seg_bounds)
    c, w, Q = collocation_weights(n_nodes)

    n_terms, coeff, phase, slots, tgt, src, scale = linear_terms_all(bg, on)
    Kd = t["K_d"] * on[..., None, None] * loss
    nth = bose(2 * np.pi * pr.freqs_hz[:, weak], temperature)

    sig = labels.index(signal_mode)
    idl_g = labels.index(idler_mode) if idler_mode in labels else None
    bnd_all = boundary_scatterers(bg, analysis, on)

    def nodes(steps):
        return np.concatenate(
            [
                pr.seg_bounds[s] + (np.arange(N)[:, None] + c[None, :]) * seg_len[s] / N
                for s, N in enumerate(steps)
            ]
        ).ravel()

    def gain_at(steps, idx):
        """Gain-only device of the points ``idx`` with ``steps`` per segment."""
        S, fb = device_gain_nb(
            steps,
            seg_len,
            c,
            w,
            Q,
            pump_field(bg, nodes(steps)),
            coeff[idx],
            phase[idx],
            slots[idx],
            tgt[idx],
            src[idx],
            n_terms[idx],
            scale[idx],
            np.ascontiguousarray(Kd[idx]),
            np.ascontiguousarray(t["r_loss"][idx]),
            bnd_all[idx],
        )
        gain = np.full(len(idx), np.nan)
        s21 = np.full(len(idx), np.nan, dtype=np.complex128)
        for k, i in enumerate(idx):
            p = np.flatnonzero(use[i])
            degenerate = idl_g is not None and np.isclose(
                pr.freqs_hz[i, sig], pr.freqs_hz[i, idl_g], rtol=1e-9
            )
            if sig not in [weak[j] for j in p] or degenerate:
                continue
            rows = np.concatenate([p + q * M for q in range(4)])
            js = list(p).index(list(weak).index(sig))
            s21[k] = S[k][np.ix_(rows, rows)][2 * len(p) + js, js]
            gain[k] = 20 * np.log10(abs(s21[k]))
        return S, fb, gain, s21

    if step_cells == "auto":
        # Rate-based estimate, then the largest step whose gain on a subset of points
        # agrees with twice as many steps within AUTO_STEP_TOL.
        steps = _auto_steps(
            bg, seg_len, coeff, phase, slots, tgt, src, n_terms, scale, Kd
        )
        idx = np.unique(np.linspace(0, F - 1, min(F, AUTO_STEP_POINTS)).astype(int))
        cache: dict[tuple, np.ndarray] = {}

        def gain_cached(st):
            key = tuple(st)
            if key not in cache:
                cache[key] = gain_at(st, idx)[2]
            return cache[key]

        def agrees(st):
            a, b = gain_cached(st), gain_cached(2 * st)
            ok = np.isfinite(a) & np.isfinite(b)
            return not ok.any() or np.max(np.abs(a - b)[ok]) <= AUTO_STEP_TOL

        # Halved first: the estimate is usually safe, and then twice its steps (the
        # dearest check) is never needed.
        half = np.maximum(1, steps // 2)
        if (half < steps).any() and agrees(half):
            steps = half
            while steps.max() > 1 and agrees(np.maximum(1, steps // 2)):
                steps = np.maximum(1, steps // 2)
        elif not agrees(steps):
            for _ in range(4):
                steps = 2 * steps
                if agrees(steps):
                    break
        seg_steps = steps
    else:
        seg_steps = np.maximum(
            1, np.round(seg_len / (t["n_cells"] * float(step_cells))).astype(np.int64)
        )
    x_nodes = np.concatenate(
        [
            pr.seg_bounds[s] + (np.arange(N)[:, None] + c[None, :]) * seg_len[s] / N
            for s, N in enumerate(seg_steps)
        ]
    ).ravel()
    if gain_only:
        S, fb, gain, s21 = gain_at(seg_steps, np.arange(F))
        return {
            "gain_db": gain,
            "S21": s21,
            "signal_freqs": pr.freqs[:, sig],
            "max_feedback": fb,
            "S": S,
        }
    S, C, D, fb = device_nb(
        seg_steps,
        seg_len,
        c,
        w,
        Q,
        pump_field(bg, x_nodes),
        coeff,
        phase,
        slots,
        tgt,
        src,
        n_terms,
        scale,
        np.ascontiguousarray(Kd),
        np.ascontiguousarray(t["r_loss"]),
        boundary_scatterers(bg, analysis, on),
        nth,
        check_commutators,
    )

    keys = [
        "gain_db",
        "added_noise",
        "caves_bound",
        "quantum_efficiency",
        "qe_ideal",
        "qe_normalized",
        "commutator_signal",
        "commutator_defect",
        "squeezing_db",
        "antisqueezing_db",
        "epr_variance_db",
        "log_negativity",
        "idler_gain_db",
    ]
    res: dict[str, Any] = {k: np.full(F, np.nan) for k in keys}
    for k in ("S21", "S11", "S22", "S12"):
        res[k] = np.full(F, np.nan, dtype=np.complex128)
    sig = labels.index(signal_mode)
    idl = labels.index(idler_mode) if idler_mode in labels else None
    for i in range(F):
        p = np.flatnonzero(use[i])
        act = [weak[j] for j in p]
        degenerate = idl is not None and np.isclose(
            pr.freqs_hz[i, sig], pr.freqs_hz[i, idl], rtol=1e-9
        )
        if sig not in act or degenerate:
            continue
        rows = np.concatenate([p + q * M for q in range(4)])
        sub = np.ix_(rows, rows)
        obs = observables(
            S[i][sub],
            D[i][sub] if check_commutators else None,
            C[i][sub],
            [labels[n] for n in act],
            nth[i, p],
            signal=act.index(sig),
            idler=act.index(idl) if idl in act else None,
        )
        for k in keys + ["S21", "S11", "S22", "S12"]:
            if k in obs:
                res[k][i] = obs[k]
    if (fb > 10).any():
        log.warning(
            "Quantum model: round-trip gain up to %.1f (signals %s): close to "
            "self-oscillation, the linear response is not reliable there.",
            fb.max(),
            pr.freqs[fb > 10, sig],
        )
    res.update(
        {
            "signal_freqs": pr.freqs[:, sig],
            "weak_modes": [labels[n] for n in weak],
            "weak_freqs_hz": pr.freqs_hz[:, weak],
            "canonical": on,
            "max_feedback": fb,
            "S": S,
            "C": C,
            "D": D if check_commutators else None,
            "background": bg,
        }
    )
    return res
