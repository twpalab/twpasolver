"""
Classical background of the linearised quantum model.

Everything the quantum layers need from the classical Bloch framework, built
for a fixed pump and a sweep of signal frequencies:

* the split of the mode set into *weak* modes (the signal and every mode
  that depends on it: idler, sidebands, signal harmonics) and *pump* modes
  (the pump and its harmonics, treated classically);
* Bloch tables of the **lossless** supercell (``delta`` set to zero in every
  cell): real ``W`` in every passband, ``phi^- = (phi^+)^*``, so that the flux
  variables ``a = A sqrt(W / 4 hbar omega)`` are canonical;
* the attenuation ``alpha`` of every mode from the **lossy** cell, used only by
  the loss channels of :mod:`twpasolver.quantum.gaussian`;
* the stopband guard weights and per-mode harmonic limits of the classical
  solver (``simulate_stopband_modes=False``: the quantum model needs canonical
  travelling waves, so the fixed edge basis is not used);
* the pump background: a forward-backward Bloch solve with the signal set to
  zero, run with the *same* lossless tables and the lossy ``alpha`` that the
  quantum model uses (pump reflections, harmonics and depletion included),
  once per sweep (the pump does not depend on the signal frequency).

Pump envelopes are returned in the physical coordinate as the Bloch amplitudes
``A^+(x)``, ``A^-(x)`` (boundary currents with the lossless propagation factored
out, loss kept in the envelope).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from twpasolver.cmes.bloch import bloch_mode_tables, lossless_copy
from twpasolver.cmes.bloch_fb import bloch_fb_segmented_cmes_solve
from twpasolver.cmes.prep import fb_stopbands, prepare_bloch_segmented
from twpasolver.cmes.solver_config import BlochSolverConfig, RKSolverConfig
from twpasolver.logger import log
from twpasolver.modes_rwa import ModeSet, as_mode_set


@dataclass
class Background:
    """Classical data shared by all quantum layers (arrays over signal frequencies)."""

    signal_freqs: np.ndarray
    pump_freq: float
    mode_labels: list[str]
    weak: list[int]  # mode indices of the weak modes; weak[0] is the signal
    pump: list[int]  # mode indices of the classical modes
    signal_mode: str
    idler_mode: str | None
    omegas: np.ndarray  # (F, n_modes) rad/s, |omega|
    freqs_signed: np.ndarray  # (F, n_modes) analysis unit, as given by the mode set
    k: np.ndarray  # (F, n_modes) lossless Bloch wavenumber per unit cell
    alpha: np.ndarray  # (F, n_modes) lossy attenuation per unit cell
    W: np.ndarray  # (F, n_modes) lossless reciprocity invariant
    W_lossy: np.ndarray  # (F, n_modes)
    Zb_plus: np.ndarray  # (F, n_modes) lossless
    Zb_minus: np.ndarray  # (F, n_modes) lossless
    phi_plus: np.ndarray  # (F, n_modes, n_nl) lossless
    phi_minus: np.ndarray  # (F, n_modes, n_nl) lossless
    L_nl: np.ndarray
    positions: np.ndarray
    n_cells: int
    L: float  # device length in unit cells
    relations_3wm: np.ndarray
    relations_4wm: np.ndarray
    base_3wm: np.ndarray  # RWA multiplicity/4 * epsilon
    base_4wm: np.ndarray  # RWA multiplicity/4 * xi
    pw3: np.ndarray  # (F, n_rel3) process weights (stopband guard)
    pw4: np.ndarray  # (F, n_rel4)
    mode_weights: np.ndarray  # (F, n_modes)
    m_lim: np.ndarray  # (F, n_modes) harmonic limit of every mode
    x_pump: np.ndarray  # (n_x,) grid of the pump solve
    pump_fwd: np.ndarray  # (F, n_modes, n_x) A^+(x) (zero for weak modes)
    pump_bwd: np.ndarray  # (F, n_modes, n_x) A^-(x)
    abcd_in: np.ndarray  # (F, n_modes, 4)
    abcd_out: np.ndarray  # (F, n_modes, 4)
    Ze: float
    bloch_config: BlochSolverConfig
    extra: dict[str, Any] = field(default_factory=dict)


def build_background(
    analysis,
    signal_freqs,
    pump: float,
    Ip0: float | None = None,
    modes: str | ModeSet = "basic_3wm",
    signal_mode: str = "s",
    pump_mode: str = "p",
    idler_mode: str | None = "i",
    tones: Mapping[str, float] | None = None,
    thin: float | None = None,
    pump_tol: float = 1e-8,
    pump_passes: int = 60,
    bloch_config: BlochSolverConfig | None = None,
    rk_config: RKSolverConfig | None = None,
    pump_inputs_fwd: dict[str, complex] | None = None,
    pump_inputs_bwd: dict[str, complex] | None = None,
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
    Ip0 : float, optional
        Pump current at x=0; defaults to ``twpa.Ip0``.
    modes, signal_mode, pump_mode, tones :
        As in ``TWPAnalysis.gain``.
    idler_mode : str, optional
        Mode reported as the idler (None: no idler observables).
    thin : float, optional
        Grid spacing (unit cells) of the pump solve; default one supercell.
    pump_tol, pump_passes : float, int
        Fixed-point tolerance and pass limit of the pump forward-backward solve.
        The pump-only problem has no weak-mode noise floor, so it is converged
        far below the classical default (reflected pumps of mismatched devices
        otherwise carry ~1% errors into the gain).
    bloch_config : BlochSolverConfig, optional
        ``kappa_cutoff``, ``m_max`` and the pump-solve settings;
        ``edge_threshold`` sets the stopband guard (None: off).
        ``simulate_stopband_modes`` is ignored (always False).
    rk_config : RKSolverConfig, optional
        Integrator settings of the pump solve.
    pump_inputs_fwd, pump_inputs_bwd : dict, optional
        Extra classical inputs ``{label: current}`` at x=0 / x=L (e.g. a second
        pump); the pump mode gets ``Ip0`` at x=0 unless overridden.
    """
    cfg = (bloch_config or BlochSolverConfig()).model_copy(
        update={"simulate_stopband_modes": False}
    )
    ms = as_mode_set(modes)
    signal_freqs = np.atleast_1d(np.asarray(signal_freqs, dtype=np.float64))
    pr = analysis.problem(
        ms, {**(tones or {}), pump_mode: pump, signal_mode: signal_freqs}
    )
    if len(pr.segments) > 1:
        raise NotImplementedError("Quantum Bloch model: uniform devices only.")
    seg = pr.segments[0]
    labels = pr.mode_labels
    n_freq, n_modes = pr.n_freq, pr.n_modes
    shp = (n_freq, n_modes)

    weak_labels = ms.dependents(signal_mode) | {signal_mode}
    weak = [labels.index(signal_mode)] + [
        j for j, l in enumerate(labels) if l in weak_labels and l != signal_mode
    ]
    pump_idx = [j for j, l in enumerate(labels) if l not in weak_labels]

    freqs_hz = pr.freqs_hz
    omegas = 2 * np.pi * freqs_hz
    alpha = -pr.gammas[..., 0].real
    gamma_ref = -pr.gammas[..., 0].ravel()  # alpha + j k

    # Lossless tables define the canonical basis; the lossy ones only feed the guard.
    tab = bloch_mode_tables(lossless_copy(seg), freqs_hz.ravel(), gamma_ref)
    n_nl = tab["L_nl"].size
    W = tab["W"].reshape(shp)
    k = tab["gamma_exact"].imag.reshape(shp)
    phi_plus = tab["phi_plus"].reshape(n_freq, n_modes, n_nl)
    phi_minus = tab["phi_minus"].reshape(n_freq, n_modes, n_nl)
    Zb_plus = tab["Zb_plus"].reshape(shp)
    Zb_minus = tab["Zb_minus"].reshape(shp)
    base_3wm = pr.coeffs_3wm[:, 0]
    base_4wm = pr.coeffs_4wm[:, 0]

    # Classical inputs (pump only).
    y0_fwd = np.zeros(n_modes, dtype=np.complex128)
    y0_bwd = np.zeros(n_modes, dtype=np.complex128)
    y0_fwd[labels.index(pump_mode)] = analysis.twpa.Ip0 if Ip0 is None else Ip0
    for lab, val in (pump_inputs_fwd or {}).items():
        y0_fwd[labels.index(lab)] = val
    for lab, val in (pump_inputs_bwd or {}).items():
        y0_bwd[labels.index(lab)] = val
    if np.any(y0_fwd[weak] != 0) or np.any(y0_bwd[weak] != 0):
        raise ValueError("Classical inputs must not drive weak modes.")

    # Stopband guard and harmonic limits, as in the classical bloch model.
    lossy = prepare_bloch_segmented(pr)
    injected = (np.abs(y0_fwd) > 0) | (np.abs(y0_bwd) > 0)
    sb = fb_stopbands(lossy, pr, pr.gammas, injected, cfg)
    mode_weights = lossy.get("edge_weights", np.ones((n_freq, 1, n_modes)))[:, 0]
    pw3, pw4 = (
        np.ones((n_freq, len(b))) if w is None else w[:, 0]
        for w, b in ((sb["pw3"], base_3wm), (sb["pw4"], base_4wm))
    )
    m_lim = np.broadcast_to(np.asarray(sb["m_max"]), (n_freq, 1, n_modes))[:, 0]

    Zout_in, Zout_out, abcd_in, abcd_out = analysis.ports.tables(freqs_hz)
    Ze = float(analysis.ports.Z_ext)

    # Pump background with the quantum model's tables: k lossless, alpha lossy.
    # The pump-only problem does not depend on the signal frequency (weak
    # modes are zero), so it is solved once on the first row and broadcast.
    L = float(seg.N_tot)
    spacing = float(tab["n_cells"] if thin is None else thin)
    x = np.linspace(0, L, max(int(round(L / spacing)), 8) + 1, dtype=np.float64)
    r0 = slice(0, 1)
    out = bloch_fb_segmented_cmes_solve(
        x,
        pr.seg_bounds,
        y0_fwd[None],
        y0_bwd[None],
        (-alpha - 1j * k)[r0, None],
        pr.relations_3wm,
        pr.relations_4wm,
        base_3wm[None],
        base_4wm[None],
        (-2j * omegas / W)[r0, None],
        phi_plus[r0, None],
        phi_minus[r0, None],
        tab["L_nl"][None],
        tab["positions"][None],
        np.array([tab["n_cells"]]),
        Zb_plus[r0, None],
        Zb_minus[r0, None],
        passes=max(cfg.passes, pump_passes),
        kappa_cutoff=cfg.kappa_cutoff,
        m_max=m_lim[r0, None],
        convergence_threshold=min(cfg.convergence_threshold, pump_tol),
        anderson_depth=cfg.anderson_depth,
        process_weights_3wm=pw3[r0, None],
        process_weights_4wm=pw4[r0, None],
        Ze=Ze,
        Zout_in=Zout_in[r0],
        Zout_out=Zout_out[r0],
        abcd_in=abcd_in[r0],
        abcd_out=abcd_out[r0],
        rk_config=rk_config,
    )
    # Bloch amplitudes: the kernel currents carry the propagation phase,
    # e^{-jkx} forward and e^{+jkx} backward.
    ph = np.exp(1j * k[0][:, None] * x[None, :])
    pump_fwd = np.repeat((out["I_fwd"][0, 0] * ph)[None], n_freq, axis=0)
    pump_bwd = np.repeat((out["I_bwd"][0, 0] / ph)[None], n_freq, axis=0)
    pump_fwd[:, weak, :] = 0.0
    pump_bwd[:, weak, :] = 0.0

    if idler_mode is not None and idler_mode not in labels:
        log.warning("Idler mode %s not in the mode set; ignored.", idler_mode)
        idler_mode = None

    return Background(
        signal_freqs=signal_freqs,
        pump_freq=float(pump),
        mode_labels=labels,
        weak=weak,
        pump=pump_idx,
        signal_mode=signal_mode,
        idler_mode=idler_mode,
        omegas=omegas,
        freqs_signed=pr.freqs,
        k=k,
        alpha=alpha,
        W=W,
        W_lossy=lossy["W"][:, 0],
        Zb_plus=Zb_plus,
        Zb_minus=Zb_minus,
        phi_plus=phi_plus,
        phi_minus=phi_minus,
        L_nl=tab["L_nl"],
        positions=tab["positions"],
        n_cells=int(tab["n_cells"]),
        L=L,
        relations_3wm=pr.relations_3wm,
        relations_4wm=pr.relations_4wm,
        base_3wm=base_3wm,
        base_4wm=base_4wm,
        pw3=pw3,
        pw4=pw4,
        mode_weights=mode_weights,
        m_lim=m_lim,
        x_pump=x,
        pump_fwd=pump_fwd,
        pump_bwd=pump_bwd,
        abcd_in=abcd_in,
        abcd_out=abcd_out,
        Ze=Ze,
        bloch_config=cfg,
        extra={"Zout_in": Zout_in, "Zout_out": Zout_out, "y0_fwd": y0_fwd},
    )
