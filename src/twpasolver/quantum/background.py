"""
Classical background of the linearised quantum model.

Everything the quantum layers need from the classical Bloch framework, built
for a fixed pump and a sweep of signal frequencies:

* the split of the mode set by order in the signal (the absolute coefficient
  of ``signal_mode`` in the mode frequency): *weak* modes of order 1 (signal,
  idler, conversion terms) and classical *pump* modes of order 0 (every other
  independent mode and its harmonics). Sidebands (order 2 or more) vanish in
  the small-signal limit and are left out;
* the CME problem with the mixing terms of lowest order in the signal
  (``ModeSet.rwa_terms(power, small_signal=signal_mode)``): rows driving a pump
  have pump factors only, rows driving a weak mode have exactly one weak factor;
* Bloch tables of the **lossless** supercell of every segment (``delta`` set
  to zero in every cell): real ``W`` in every passband, ``phi^- = (phi^+)^*``,
  so that the flux variables ``a = A sqrt(W / 2 hbar omega)`` are canonical;
  wavenumbers are those of the lossy device;
* the loss of every weak mode: the 2x2 generator of ``(A^+, A^-)`` over one
  lossy supercell in that lossless basis, split with ``Sigma = diag(1, -1)``
  into a flux-conserving part ``K_c`` (phase corrections, conservative
  backscatter) and a dissipative part ``K_d``. Backscatter between the two
  directions oscillates as ``e^{j r x}``, ``r = 2 k - G_m``; it is kept only
  when quasi-phase-matched, with the cutoff of the mixing terms;
* the stopband treatment and per-mode harmonic limits of the classical solver:
  with ``simulate_stopband_modes`` (default) a mode close to a stopband edge or
  inside a stopband (up to a splitting of 1; deeper, its processes are off) is expanded on the fixed edge basis, a lossless Bloch pair
  of the passband side, so its flux variables stay canonical and it keeps
  mixing; its Bragg coupling and loss are in its 2x2 generator ``edge_K``.
  Otherwise the stopband guard switches its processes off;
* the pump background: the classical ``bloch`` solve of this problem with the
  signal set to zero, which leaves every weak mode at zero (pump reflections,
  harmonics and depletion included), once per sweep on the first frequency
  point, since the pump does not depend on the signal frequency.

Envelopes are segment-local Bloch amplitudes: the forward current of a mode in
segment ``s`` is ``A^+(x) e^{-j k_s (x - x_s)}`` (backward ``A^- e^{+j k_s (x -
x_s)}``), ``x_s`` the start of the segment; loss is kept in the envelope.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np

from twpasolver.analysis.core import DEFAULT_IP0
from twpasolver.analysis.gain import solve_bloch
from twpasolver.cmes.bloch import edge_basis_tables, lossless_copy
from twpasolver.cmes.prep import CMEProblem, fb_stopbands, prepare_bloch_segmented
from twpasolver.cmes.solver_config import BlochSolverConfig, RKSolverConfig
from twpasolver.logger import log
from twpasolver.models.nonlinear import pump_warning
from twpasolver.modes_rwa import ModeSet, as_mode_set


@dataclass
class Background:
    """Classical data shared by all quantum layers."""

    problem: CMEProblem  # small-signal relations, lossless segments
    # prepare_bloch_segmented + fb_stopbands, (n_freq, n_seg, ...); loss
    # generators K_c, K_d (n_freq, n_seg, n_weak, 2, 2) and r_loss
    tables: dict[str, Any]
    weak: list[int]  # mode indices of the order-1 modes; weak[0] is the signal
    pump: list[int]  # mode indices of the order-0 (classical) modes
    x: np.ndarray  # (n_x,) grid of the pump envelopes, unit cells
    pump_fwd: np.ndarray  # (n_modes, n_x) A^+(x), zero for non-pump modes
    pump_bwd: np.ndarray  # (n_modes, n_x) A^-(x)
    config: BlochSolverConfig


def build_background(
    analysis,
    signal_freqs,
    pump: float,
    modes: str | ModeSet = "basic_3wm",
    signal_mode: str = "s",
    pump_mode: str = "p",
    tones: Mapping[str, float] | None = None,
    inputs_fwd: Mapping[str, complex] | None = None,
    inputs_bwd: Mapping[str, complex] | None = None,
    thin: float | None = None,
    bloch_config: BlochSolverConfig | None = None,
    rk_config: RKSolverConfig | None = None,
) -> Background:
    """
    Classical background for the linearised quantum model.

    Parameters
    ----------
    analysis : TWPAnalysis
        Uniform or segmented device; cells must carry their loss as ``delta``.
        Its ``ports`` set the external lines and connectors.
    signal_freqs : array
        Signal frequencies, in the analysis unit.
    pump : float
        Pump frequency, in the analysis unit.
    modes, signal_mode, pump_mode, tones :
        As in ``TWPAnalysis.gain``. ``signal_mode`` is the small signal; every
        other independent mode is a classical pump.
    inputs_fwd, inputs_bwd : dict, optional
        Classical inputs ``{label: current}`` at x=0 / x=L, pump modes only;
        default ``{pump_mode: DEFAULT_IP0}`` at x=0 when neither is given.
    thin : float, optional
        Grid spacing (unit cells) of the pump envelopes; default one supercell.
    bloch_config : BlochSolverConfig, optional
        Settings of the pump solve and of the term selection. The default
        converges the pump to 1e-8 (the pump-only problem has no weak-mode noise
        floor, and reflected pumps of mismatched devices otherwise carry ~1%
        errors into the gain). ``small_signal`` is always True.
    rk_config : RKSolverConfig, optional
        Integrator settings of the pump solve.
    """
    cfg = (
        bloch_config or BlochSolverConfig(passes=60, convergence_threshold=1e-8)
    ).model_copy(update={"small_signal": True})
    ms = as_mode_set(modes)
    signal_freqs = np.atleast_1d(np.asarray(signal_freqs, dtype=np.float64))
    pr = analysis.problem(
        ms, {**(tones or {}), pump_mode: pump, signal_mode: signal_freqs}, signal_mode
    )
    lossy = pr.segments
    # Lossless tables define the canonical basis; gammas keep the device loss.
    pr = replace(pr, segments=[lossless_copy(s) for s in lossy])
    labels, n_freq, n_modes = pr.mode_labels, pr.n_freq, pr.n_modes

    order = np.abs(ms.matrix[:, ms.independent.index(signal_mode)])
    s = labels.index(signal_mode)
    weak = [s] + [j for j in np.flatnonzero(order == 1).tolist() if j != s]

    y0_fwd = np.zeros(n_modes, dtype=np.complex128)
    y0_bwd = np.zeros(n_modes, dtype=np.complex128)
    for y0, given in (
        # the default pump only when no input is given (a backward pump alone stays alone)
        (
            y0_fwd,
            (
                {pump_mode: DEFAULT_IP0}
                if inputs_fwd is None and not inputs_bwd
                else inputs_fwd or {}
            ),
        ),
        (y0_bwd, inputs_bwd or {}),
    ):
        for label, value in given.items():
            y0[labels.index(label)] = value
    if np.any(y0_fwd[order > 0] != 0) or np.any(y0_bwd[order > 0] != 0):
        raise ValueError("Classical inputs must drive pump modes only.")
    pump_warning(analysis.twpa, float(max(np.abs(y0_fwd).max(), np.abs(y0_bwd).max())))

    # Stopband guard and harmonic limits as in the classical solve, as full
    # (n_freq, n_seg, ...) tables for the term builder.
    tables = prepare_bloch_segmented(pr)
    sb = fb_stopbands(tables, pr, pr.gammas, (y0_fwd != 0) | (y0_bwd != 0), cfg)
    n_seg = len(pr.segments)
    for key, rel in (("pw3", pr.relations_3wm), ("pw4", pr.relations_4wm)):
        w = sb[key]
        tables[key] = np.ones((n_freq, n_seg, len(rel))) if w is None else w
    tables["m_max"] = np.array(
        np.broadcast_to(sb["m_max"], (n_freq, n_seg, n_modes)), dtype=np.int64
    )
    tables["gammas"] = sb["gammas"]  # kernel carriers: kappa_e on the edge basis
    tables.update(
        _loss_generators(lossy, pr, tables, weak, cfg.kappa_cutoff, sb["edge"])
    )

    # The pump-only problem does not depend on the signal frequency: solve row 0.
    # Grid of every segment with its ends, so that segment-local envelopes can be
    # interpolated without crossing a junction.
    bounds = pr.seg_bounds
    spacing = thin or float(tables["n_cells"].max())
    x = np.unique(
        np.concatenate(
            [
                np.linspace(a, b, max(int(round((b - a) / spacing)), 4) + 1)
                for a, b in zip(bounds[:-1], bounds[1:])
            ]
        )
    )
    row0 = replace(
        pr,
        freqs=pr.freqs[:1],
        freqs_hz=pr.freqs_hz[:1],
        gammas=pr.gammas[:1],
        reflections=pr.reflections[:1],
    )
    r = solve_bloch(
        row0,
        y0_fwd[None],
        y0_bwd[None],
        x,
        analysis.ports,
        cfg,
        rk_config or RKSolverConfig(),
        unit=analysis.unit,
        signal_freqs=signal_freqs[:1],
        pump_freq=pump,
        signal_mode=signal_mode,
        pump_mode=pump_mode,
    )
    if not r.converged.all():
        log.warning("Quantum background: the pump solve did not converge.")
    # Bloch amplitudes: the kernel currents carry e^{-jkx} forward, e^{+jkx}
    # backward, with segment-local phases.
    seg = np.clip(np.searchsorted(bounds, x, side="right") - 1, 0, n_seg - 1)
    ph = np.exp(-1j * tables["gammas"][0][:, seg].imag * (x - bounds[seg])[None, :])
    return Background(
        problem=pr,
        tables=tables,
        weak=weak,
        pump=np.flatnonzero(order == 0).tolist(),
        x=x,
        pump_fwd=r.I_fwd[0] * ph,
        pump_bwd=r.I_bwd[0] / ph,
        config=cfg,
    )


def _loss_generators(lossy, pr, tables, weak, cutoff, edge):
    """
    Linear generator of the weak modes beyond propagation, per segment.

    ``edge_basis_tables`` anchored at the mode frequency gives the per-cell
    generator of the lossy supercell on the lossless pair, relative to the
    carrier ``e^{-+j kappa_e x}``, ``kappa_e = m pi / d`` the nearest zone point;
    it is moved to the kernel carrier ``e^{-+j k x}``, which leaves the
    backscatter with the residual ``r = 2 (k - kappa_e)``. A mode on the fixed
    edge basis takes the generator on that basis instead, from the lossy
    supercell (Bragg coupling and loss); its carrier is already ``kappa_e``.
    """
    n_freq, n_seg, M = pr.n_freq, len(lossy), len(weak)
    K = np.zeros((n_freq, n_seg, M, 2, 2), dtype=np.complex128)
    r = np.zeros((n_freq, n_seg, M))
    f = pr.freqs_hz[:, weak].ravel()
    for s, seg in enumerate(lossy):
        d = int(tables["n_cells"][s])
        k = -tables["gammas"][:, weak, s].imag
        m = np.round(k * d / np.pi).astype(np.int64)
        with np.errstate(all="ignore"):
            Ks = edge_basis_tables(seg, pr.segments[s], f, f, m.ravel())["K"]
        Ks = np.nan_to_num(Ks.reshape(n_freq, M, 2, 2))
        if edge is not None and edge["edge_flag"][:, s][:, weak].any():
            # Same fixed basis as the classical edge tables, built from the lossy
            # supercell (the classical ones come from the lossless problem).
            on_edge = edge["edge_flag"][:, s][:, weak]
            with np.errstate(all="ignore"):
                Ks[on_edge] = edge_basis_tables(
                    seg,
                    pr.segments[s],
                    pr.freqs_hz[:, weak][on_edge],
                    tables["edge_f_ref"][:, s][:, weak][on_edge],
                    m[on_edge],
                )["K"]
        dk = k - m * np.pi / d
        Ks[..., 0, 0] += 1j * dk
        Ks[..., 1, 1] -= 1j * dk
        k_edge = np.pi / d
        qpm = np.abs(2 * dk) < np.minimum(
            cutoff * np.minimum(np.abs(k), k_edge), k_edge
        )
        Ks[..., 0, 1] *= qpm
        Ks[..., 1, 0] *= qpm
        K[:, s], r[:, s] = Ks, 2 * dk
    sig = np.array([1.0, -1.0])
    Kh = sig[:, None] * np.conj(np.swapaxes(K, -1, -2)) * sig[None, :]
    return {"K_c": (K - Kh) / 2, "K_d": (K + Kh) / 2, "r_loss": r}
