"""Tests for the classical background and linear terms of the quantum model."""

import numpy as np
from test_bloch import _mismatched_analysis

from twpasolver.cmes.solver_config import BlochSolverConfig
from twpasolver.modes_rwa import ModeSet
from twpasolver.quantum import build_background
from twpasolver.quantum.linearize import (
    generator,
    hamiltonian_defect,
    linear_terms,
    pump_field,
)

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


def test_linear_terms_give_a_hamiltonian_generator():
    analysis = _mismatched_analysis(Ip0=2.5e-4, Z_ext=70.0)
    bg = build_background(analysis, SIGNALS, PUMP, modes=MODES)
    x = np.linspace(0, bg.x[-1], 7)
    pf = pump_field(bg, x)
    for i in range(len(SIGNALS)):
        terms = linear_terms(bg, i)
        assert len(terms.coeff) > 0
        K = generator(terms, pf, x)
        assert hamiltonian_defect(K) < 1e-12
