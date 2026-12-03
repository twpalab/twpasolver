"""Tests for the linearised quantum model in the Bloch basis."""

import numpy as np
import pytest
from test_bloch import CELL_L, CELL_U, HOLOTYPE, _connector, _mismatched_analysis

from twpasolver.analysis import Ports, TWPAnalysis
from twpasolver.cmes.solver_config import BlochSolverConfig, RKSolverConfig
from twpasolver.models import TWPA
from twpasolver.modes_rwa import ModeSet
from twpasolver.quantum import build_background, quantum_response
from twpasolver.quantum.kernels import _generator
from twpasolver.quantum.linearize import linear_terms, pump_field
from twpasolver.quantum.observables import HBAR, KB

SIGNALS = np.array([2.0, 5.0])
PUMP = 14.3
# 3WM with the signal sidebands s2 = 2s and i2 = p - 2s (order 2 in s).
MODES = ModeSet(
    ("p", "s", "i", "s2", "i2"), (("i", "p-s"), ("s2", "s+s"), ("i2", "p-s-s"))
)


def test_background_is_the_small_signal_pump_solve():
    analysis = _mismatched_analysis(Ip0=2.5e-4, Z_ext=70.0)
    bg = build_background(analysis, SIGNALS, PUMP, modes=MODES)
    labels = bg.problem.mode_labels
    assert [labels[j] for j in bg.weak] == ["s", "i"]
    assert [labels[j] for j in bg.pump] == ["p"]
    assert not bg.pump_fwd[1:].any() and not bg.pump_bwd[1:].any()

    # Lossless device: the background is the classical small-signal solve with no
    # signal, up to the propagation phase factored out of the Bloch amplitudes.
    cfg = BlochSolverConfig(
        simulate_stopband_modes=False,
        small_signal=True,
        passes=60,
        convergence_threshold=1e-8,
    )
    r = analysis.gain(
        SIGNALS, PUMP, Is0=0.0, model="bloch", modes=MODES, bloch_config=cfg, thin=5
    )
    np.testing.assert_allclose(np.abs(bg.pump_fwd[0, -1]), np.abs(r.I_fwd[:, 0, -1]))
    np.testing.assert_allclose(np.abs(bg.pump_bwd[0, 0]), np.abs(r.I_bwd[:, 0, 0]))


def test_generator_is_hamiltonian():
    analysis = _mismatched_analysis(Ip0=2.5e-4, Z_ext=70.0)
    bg = build_background(analysis, SIGNALS, PUMP, modes=MODES)
    x = np.linspace(0, bg.x[-1], 7)
    pf = pump_field(bg, x)
    M = len(bg.weak)
    sigma = np.diag(np.r_[np.ones(M), -np.ones(M), -np.ones(M), np.ones(M)])
    for i in range(len(SIGNALS)):
        t = linear_terms(bg, i)
        assert len(t.coeff) > 0
        K = _generator(
            x, pf, t.coeff, t.phase, t.slots, t.tgt, t.src, len(t.coeff), t.scale[0], M
        )
        R = np.swapaxes(K.conj(), -1, -2) @ sigma + sigma @ K
        assert np.abs(R).max() < 1e-12 * np.abs(K).max()


def _holotype(segmented, Ip0):
    base = TWPA.from_file(str(HOLOTYPE))
    if not segmented:
        return base.model_copy(update={"Ip0": Ip0})
    segs = []
    for g in (1.0, 1.01, 0.99, 1.02):
        seg = base.model_copy(deep=True, update={"N": base.N // 4})
        for cell in seg.cells:
            cell.L, cell.Lf = cell.L * g, cell.Lf * g
        segs.append(seg)
    return TWPA(cells=segs, Z0_ref=base.Z0_ref, Ip0=Ip0)


@pytest.mark.parametrize("segmented", [False, True])
def test_pump_off_is_the_exact_lossy_cascade(segmented):
    """
    Without pump: all four S-parameters of connector-device-connector (loss,
    reflections and junctions), commutators, and thermal equilibrium at every
    output, also close to a stopband edge where loss backscatters.
    """
    Ze, temperature = 50.0, 0.05
    conn_in = _connector(45.0, 3e-3, 0.4e-9, 60e-15, 1.5)
    conn_out = _connector(58.0, 5e-3, 0.2e-9, 120e-15, 0.5)
    analysis = TWPAnalysis(
        twpa=_holotype(segmented, 1e-12),
        freqs=(0.2, 40, 1e-3),
        ports=Ports(input=conn_in, output=conn_out, Z_ext=Ze),
    )
    idx = np.searchsorted(analysis.linear.freqs, [2.0, 5.0, 11.0, 12.5, 13.2, 13.28])
    f = analysis.linear.freqs[idx]
    T_out = np.asarray(conn_out.get_abcd(f * 1e9))[:, ::-1, ::-1].copy()
    T_out[:, 0, 1], T_out[:, 1, 0] = T_out[:, 1, 0].copy(), T_out[:, 0, 1].copy()
    T = (
        np.asarray(conn_in.get_abcd(f * 1e9))
        @ np.asarray(analysis.linear.abcd)[idx]
        @ T_out
    )
    A, B, C, D = T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1]
    den = A + B / Ze + C * Ze + D
    ref = {
        "S21": 2 / den,
        "S11": (A + B / Ze - C * Ze - D) / den,
        "S12": 2 * (A * D - B * C) / den,
        "S22": (-A + B / Ze - C * Ze + D) / den,
    }
    q = quantum_response(
        analysis,
        f,
        16.0,
        inputs_fwd={"p": 0.0},
        temperature=temperature,
        check_commutators=True,
    )
    # Deep in a stopband the cascaded reference ABCD loses det = 1: check there
    # only reciprocity.
    ok = np.abs(A * D - B * C - 1) < 1e-6
    for key, val in ref.items():
        np.testing.assert_allclose(np.abs(q[key])[ok], np.abs(val)[ok], atol=2e-4)
    np.testing.assert_allclose(np.abs(q["S12"]), np.abs(q["S21"]), atol=1e-12)
    assert np.nanmax(q["commutator_defect"]) < 1e-11

    w, M = q["background"].weak, len(q["background"].weak)
    for i in range(len(f)):
        nth = 1 / np.expm1(
            HBAR
            * 2
            * np.pi
            * q["background"].problem.freqs_hz[i, w]
            / (KB * temperature)
        )
        nn = np.tile(nth, 4) + 0.5
        V = q["S"][i] @ np.diag(nn) @ q["S"][i].conj().T + q["C"][i]
        np.testing.assert_allclose(np.diag(V).real, nn, rtol=1e-10)


def _tight_classical(analysis, signals, modes):
    # The classical reference needs tight tolerances: with the defaults it is off
    # by up to ~0.03 dB on these mismatched devices.
    cfg = BlochSolverConfig(
        simulate_stopband_modes=False,
        small_signal=True,
        passes=300,
        convergence_threshold=1e-12,
    )
    return analysis.gain(
        signals,
        PUMP,
        Is0=1e-9,
        model="bloch",
        modes=modes,
        bloch_config=cfg,
        rk_config=RKSolverConfig(rtol=1e-11, atol=1e-16),
    ).gain_db


def test_pumped_segmented_matches_classical():
    """Segment-local pump envelopes and junction blocks with the pump on."""
    segs = [
        TWPA(
            cells=[
                {**c, "L": c["L"] * g, "Lf": c["Lf"] * g}
                for c in (CELL_U, CELL_L, CELL_U)
            ],
            N=50,
            Istar=6.3e-3,
            Idc=1e-3,
            Z0_ref=70.0,
        )
        for g in (1.0, 1.01)
    ]
    analysis = TWPAnalysis(
        twpa=TWPA(cells=segs, Z0_ref=70.0, Ip0=2.5e-4),
        freqs=(0.05, 20, 1e-3),
        ports=Ports(Z_ext=70.0),
    )
    signals = np.array([2.0, 4.0, 5.0])
    q = quantum_response(analysis, signals, PUMP, check_commutators=True)
    np.testing.assert_allclose(
        q["gain_db"], _tight_classical(analysis, signals, "basic_3wm"), atol=1e-4
    )
    assert np.all(q["commutator_defect"] < 1e-11)


def test_pumped_matches_classical_with_more_modes():
    """Small-signal gain of the classical bloch model, valid channel, Caves bound."""
    analysis = _mismatched_analysis(Ip0=2.5e-4, Z_ext=70.0)
    modes = ModeSet(("p", "s", "i", "ps"), (("i", "p-s"), ("ps", "p+s")))
    signals = np.array([2.0, 4.0, 5.0])
    q = quantum_response(analysis, signals, PUMP, modes=modes, check_commutators=True)
    np.testing.assert_allclose(
        q["gain_db"], _tight_classical(analysis, signals, modes), atol=1e-4
    )
    assert np.all(q["commutator_defect"] < 1e-11)
    assert np.all(q["added_noise"] >= q["caves_bound"])
