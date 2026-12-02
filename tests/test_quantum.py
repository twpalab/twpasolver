"""Tests for the linearised quantum model in the Bloch basis."""

import numpy as np
from test_bloch import _mismatched_analysis

from twpasolver.cmes.solver_config import BlochSolverConfig
from twpasolver.quantum import build_background, quantum_response


def test_quantum_matches_classical_and_is_symplectic():
    """Small-signal gain equals the classical bloch gain; the channel is a valid Gaussian map."""
    analysis = _mismatched_analysis(Ip0=2.5e-4, Z_ext=70.0)
    signal_freqs = np.array([2.0, 12.5])
    pump = 14.3
    cfg = BlochSolverConfig(
        simulate_stopband_modes=False, passes=60, convergence_threshold=1e-8
    )
    bg = build_background(analysis, signal_freqs, pump, bloch_config=cfg)
    q = quantum_response(
        analysis, signal_freqs, pump, background=bg, check_commutators=True
    )
    q_np = quantum_response(analysis, signal_freqs, pump, background=bg, engine="numpy")
    classical = analysis.gain(
        signal_freqs, pump, Is0=1e-9, model="bloch", bloch_config=cfg, thin=5
    )
    assert np.allclose(q["gain_db"], classical.gain_db, atol=1e-3)
    assert np.allclose(q["gain_db"], q_np["gain_db"], atol=1e-10)
    assert np.all(q["commutator_defect"] < 1e-10)
    assert np.all(q["step_defect"] < 1e-10)
    assert np.all(q["added_noise"] >= q["caves_bound"])
