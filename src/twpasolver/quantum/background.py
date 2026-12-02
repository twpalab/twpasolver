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
* Bloch tables of the **lossless** supercell (``delta`` set to zero in every
  cell): real ``W`` in every passband, ``phi^- = (phi^+)^*``, so that the flux
  variables ``a = A sqrt(W / 4 hbar omega)`` are canonical; wavenumbers and
  attenuation are those of the lossy device;
* the stopband guard weights and per-mode harmonic limits of the classical
  solver (``simulate_stopband_modes=False``: the quantum model needs canonical
  travelling waves, so the fixed edge basis is not used);
* the pump background: the classical ``bloch`` solve of this problem with the
  signal set to zero, which leaves every weak mode at zero (pump reflections,
  harmonics and depletion included), once per sweep on the first frequency
  point, since the pump does not depend on the signal frequency.

Pump envelopes are the Bloch amplitudes ``A^+(x)``, ``A^-(x)`` (boundary
currents with the propagation phase factored out, loss kept in the envelope).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np

from twpasolver.analysis.gain import solve_bloch
from twpasolver.cmes.bloch import lossless_copy
from twpasolver.cmes.prep import CMEProblem, fb_stopbands, prepare_bloch_segmented
from twpasolver.cmes.solver_config import BlochSolverConfig, RKSolverConfig
from twpasolver.logger import log
from twpasolver.modes_rwa import ModeSet, as_mode_set


@dataclass
class Background:
    """Classical data shared by all quantum layers."""

    problem: CMEProblem  # small-signal relations, lossless segments
    tables: dict[
        str, Any
    ]  # prepare_bloch_segmented + fb_stopbands, (n_freq, n_seg, ...)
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
        Uniform (non-segmented) device; cells must carry their loss as
        ``delta``. Its ``ports`` set the external lines and connectors.
    signal_freqs : array
        Signal frequencies, in the analysis unit.
    pump : float
        Pump frequency, in the analysis unit.
    modes, signal_mode, pump_mode, tones :
        As in ``TWPAnalysis.gain``. ``signal_mode`` is the small signal; every
        other independent mode is a classical pump.
    inputs_fwd, inputs_bwd : dict, optional
        Classical inputs ``{label: current}`` at x=0 / x=L, pump modes only;
        default ``{pump_mode: twpa.Ip0}`` at x=0.
    thin : float, optional
        Grid spacing (unit cells) of the pump envelopes; default one supercell.
    bloch_config : BlochSolverConfig, optional
        Settings of the pump solve and of the term selection. The default
        converges the pump to 1e-8 (the pump-only problem has no weak-mode noise
        floor, and reflected pumps of mismatched devices otherwise carry ~1%
        errors into the gain). ``simulate_stopband_modes`` and ``small_signal``
        are ignored (always False and True).
    rk_config : RKSolverConfig, optional
        Integrator settings of the pump solve.
    """
    cfg = (
        bloch_config or BlochSolverConfig(passes=60, convergence_threshold=1e-8)
    ).model_copy(update={"simulate_stopband_modes": False, "small_signal": True})
    ms = as_mode_set(modes)
    signal_freqs = np.atleast_1d(np.asarray(signal_freqs, dtype=np.float64))
    pr = analysis.problem(
        ms, {**(tones or {}), pump_mode: pump, signal_mode: signal_freqs}, signal_mode
    )
    if len(pr.segments) > 1:
        raise NotImplementedError("Quantum Bloch model: uniform devices only.")
    # Lossless tables define the canonical basis; gammas keep the device loss.
    pr = replace(pr, segments=[lossless_copy(s) for s in pr.segments])
    labels, n_freq, n_modes = pr.mode_labels, pr.n_freq, pr.n_modes

    order = np.abs(ms.matrix[:, ms.independent.index(signal_mode)])
    s = labels.index(signal_mode)
    weak = [s] + [j for j in np.flatnonzero(order == 1).tolist() if j != s]

    y0_fwd = np.zeros(n_modes, dtype=np.complex128)
    y0_bwd = np.zeros(n_modes, dtype=np.complex128)
    for y0, given in (
        (y0_fwd, {pump_mode: analysis.twpa.Ip0} if inputs_fwd is None else inputs_fwd),
        (y0_bwd, inputs_bwd or {}),
    ):
        for label, value in given.items():
            y0[labels.index(label)] = value
    if np.any(y0_fwd[order > 0] != 0) or np.any(y0_bwd[order > 0] != 0):
        raise ValueError("Classical inputs must drive pump modes only.")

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

    # The pump-only problem does not depend on the signal frequency: solve row 0.
    L = float(pr.seg_bounds[-1])
    x = np.linspace(0, L, max(int(round(L / (thin or tables["n_cells"][0]))), 8) + 1)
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
    # Bloch amplitudes: the kernel currents carry e^{-jkx} forward, e^{+jkx} backward.
    ph = np.exp(-1j * pr.gammas[0, :, 0].imag[:, None] * x[None, :])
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
