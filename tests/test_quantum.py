"""Tests for the linearised quantum model in the Bloch basis."""

from pathlib import Path

import numpy as np
import pytest
from test_bloch import CELL_L, CELL_U, HOLOTYPE, _connector, _mismatched_analysis

from twpasolver.analysis import Ports, TWPAnalysis
from twpasolver.cmes.bloch import lossless_copy
from twpasolver.cmes.solver_config import BlochSolverConfig, RKSolverConfig
from twpasolver.models import TWPA
from twpasolver.modes_rwa import ModeSet
from twpasolver.quantum import bose, build_background, output_noise, quantum_response
from twpasolver.quantum.kernels import _generator
from twpasolver.quantum.linearize import (
    canonical_modes,
    linear_terms,
    linear_terms_all,
    pump_field,
)
from twpasolver.quantum.observables import HBAR, KB, observables

DATA = Path(__file__).resolve().parent / "data"
SIGNALS = np.array([2.0, 5.0])
PUMP = 14.3
# 3WM with the signal sidebands s2 = 2s and i2 = p - 2s (order 2 in s).
MODES = ModeSet(
    ("p", "s", "i", "s2", "i2"), (("i", "p-s"), ("s2", "s+s"), ("i2", "p-s-s"))
)


def test_background_is_the_small_signal_pump_solve():
    analysis = _mismatched_analysis(Z_ext=70.0)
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
        SIGNALS,
        PUMP,
        Is0=0.0,
        model="bloch",
        modes=MODES,
        bloch_config=cfg,
        points=analysis.twpa.N_tot // 5 + 1,
    )
    np.testing.assert_allclose(np.abs(bg.pump_fwd[0, -1]), np.abs(r.I_fwd[:, 0, -1]))
    np.testing.assert_allclose(np.abs(bg.pump_bwd[0, 0]), np.abs(r.I_bwd[:, 0, 0]))


def test_generator_is_hamiltonian():
    analysis = _mismatched_analysis(Z_ext=70.0)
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


def _holotype(segmented):
    base = TWPA.from_file(str(HOLOTYPE))
    if not segmented:
        return base
    segs = []
    for g in (1.0, 1.01, 0.99, 1.02):
        seg = base.model_copy(deep=True, update={"N": base.N // 4})
        for cell in seg.cells:
            cell.L, cell.Lf = cell.L * g, cell.Lf * g
        segs.append(seg)
    return TWPA(cells=segs, Z0_ref=base.Z0_ref)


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
        twpa=_holotype(segmented),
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
        rk_config=RKSolverConfig(rtol=1e-11, atol=1e-12),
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
            Z0_ref=70.0,
        )
        for g in (1.0, 1.01)
    ]
    analysis = TWPAnalysis(
        twpa=TWPA(cells=segs, Z0_ref=70.0),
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
    analysis = _mismatched_analysis(Z_ext=70.0)
    modes = ModeSet(("p", "s", "i", "ps"), (("i", "p-s"), ("ps", "p+s")))
    signals = np.array([2.0, 4.0, 5.0])
    q = quantum_response(analysis, signals, PUMP, modes=modes, check_commutators=True)
    np.testing.assert_allclose(
        q["gain_db"], _tight_classical(analysis, signals, modes), atol=1e-4
    )
    assert np.all(q["commutator_defect"] < 1e-11)
    assert np.all(q["added_noise"] >= q["caves_bound"])


@pytest.mark.parametrize(
    "tag, Ip0", [("2e-4", 7.606466312708946e-05), ("8e-4", 1.6683931507116253e-04)]
)
def test_matches_harmonic_balance(tag, Ip0):
    """Gain, added noise and EPR variance against linearized HB of the same circuit."""
    f, g_hb, n_hb, epr_hb = np.loadtxt(DATA / f"hb_quantum_d{tag}.csv", delimiter=",").T
    delta = float(tag)
    twpa = TWPA.from_file(str(DATA / "imskit_v3_canonical.json"))
    assert all(c.delta == 2e-4 for c in twpa.cells)
    for cell in twpa.cells:
        cell.delta = delta
    q = quantum_response(
        TWPAnalysis(twpa=twpa, freqs=(0.05, 50, 0.01)),
        f,
        14.3,
        modes=ModeSet.extended_3wm(2, 2),
        inputs_fwd={"p": Ip0},
    )
    # Weak modes near stopbands (pi, ps, p2s, p2i) are on the fixed edge basis.
    assert q["background"].tables["edge_flag"].any()
    dG = np.abs(q["gain_db"] - g_hb)
    assert np.median(dG) < 0.07 and dG.max() < 0.1
    assert np.abs(q["added_noise"] - n_hb).max() < 0.004
    assert np.abs(q["epr_variance_db"] - epr_hb).max() < 0.08


@pytest.mark.parametrize("G, eta_s, eta_i", [(100.0, 1.0, 1.0), (100.0, 0.9, 0.7)])
def test_observables_of_a_lossy_two_mode_squeezer(G, eta_s, eta_i):
    """Closed form: two-mode squeezer of gain G, then loss eta_s, eta_i, vacuum inputs."""
    r = np.arccosh(np.sqrt(G))
    mu, nu = np.cosh(r), np.sinh(r)
    # Right port out <- left port in on (a_s, a_i, a_s^dag, a_i^dag); backward waves pass.
    T = np.array([[mu, 0, 0, nu], [0, mu, nu, 0], [0, nu, mu, 0], [nu, 0, 0, mu]])
    t = np.sqrt([eta_s, eta_i, eta_s, eta_i])
    S = np.zeros((8, 8), dtype=complex)
    S[:4, 4:] = np.eye(4)
    S[4:, :4] = t[:, None] * T
    loss = 1 - t**2
    C = np.diag(np.r_[np.zeros(4), loss / 2]).astype(complex)
    D = np.diag(np.r_[np.zeros(4), loss * [1, 1, -1, -1]]).astype(complex)
    obs = observables(S, D, C, ["s", "i"], np.zeros(2), signal=0, idler=1)

    a = (eta_s * np.cosh(2 * r) + 1 - eta_s) / 2
    b = (eta_i * np.cosh(2 * r) + 1 - eta_i) / 2
    c = np.sqrt(eta_s * eta_i) * np.sinh(2 * r) / 2
    np.testing.assert_allclose(obs["gain_db"], 10 * np.log10(eta_s * G))
    np.testing.assert_allclose(
        obs["added_noise"], (eta_s * (G - 1) / 2 + (1 - eta_s) / 2) / (eta_s * G)
    )
    np.testing.assert_allclose(obs["epr_variance_db"], 10 * np.log10(a + b - 2 * c))
    assert obs["commutator_defect"] < 1e-12


def test_edge_basis_weak_modes_match_classical():
    """Lossless: weak modes on the edge basis give the classical edge-basis gain."""
    twpa = lossless_copy(TWPA.from_file(str(DATA / "imskit_v3_holotype.json")))
    analysis = TWPAnalysis(twpa=twpa, freqs=(0.2, 80, 2e-3))
    modes = ModeSet.extended_3wm(2, 2)
    signals = np.array([6.23, 7.5])  # p2s, p2i inside the third stopband at 7.5
    q = quantum_response(
        analysis,
        signals,
        16.0,
        modes=modes,
        inputs_fwd={"p": 1e-4},
        check_commutators=True,
    )
    flag = q["background"].tables["edge_flag"]
    labels = q["background"].problem.mode_labels
    assert flag[1, 0, labels.index("p2s")] and flag[1, 0, labels.index("p2i")]
    classical = analysis.gain(
        signals,
        16.0,
        Ip0=1e-4,
        Is0=1e-9,
        model="bloch",
        modes=modes,
        # With the pumps frozen the RK step control follows the weak modes only;
        # the residual floor is then ~1e-8 (6e-7 dB here).
        bloch_config=BlochSolverConfig(
            small_signal=True, passes=400, convergence_threshold=1e-7
        ),
        rk_config=RKSolverConfig(rtol=1e-11, atol=1e-12),
        points=817,  # the residual floor of the tight lossless solve needs a finer grid
    )
    assert classical.converged.all()
    np.testing.assert_allclose(q["gain_db"], classical.gain_db, atol=1e-4)
    # The defect is absolute: ~1e-10 at 26 dB is ~3e-13 relative to |S|^2.
    assert np.all(q["commutator_defect"] < 1e-9)


def test_temperature_adds_idler_noise_and_keeps_commutators():
    """Lossless 3-mode amplifier: N_add = (n_i + 1/2)(1 - 1/G); D does not depend on T."""
    analysis = TWPAnalysis(twpa=DATA / "imskit_v3_holotype.json", freqs=(0.2, 80, 2e-3))
    signals = np.array([6.001, 7.501, 9.501])
    kw = dict(loss=False, check_commutators=True, inputs_fwd={"p": 1e-4})
    cold = quantum_response(analysis, signals, 16.0, **kw)
    hot = quantum_response(
        analysis, signals, 16.0, temperature=0.2, background=cold["background"], **kw
    )
    G = 10 ** (hot["gain_db"] / 10)
    n_i = 1 / np.expm1(HBAR * 2 * np.pi * (16.0 - signals) * 1e9 / (KB * 0.2))
    # Reflections at the device ends make the amplifier slightly non-ideal.
    np.testing.assert_allclose(hot["added_noise"], (n_i + 0.5) * (1 - 1 / G), rtol=0.01)
    np.testing.assert_allclose(hot["commutator_defect"], cold["commutator_defect"])


def test_output_noise_reproduces_added_noise():
    """Both ports at the run temperature: output noise / G - (n_s + 1/2) is N_add."""
    analysis = _mismatched_analysis(Z_ext=70.0)
    T = 0.1
    q = quantum_response(analysis, SIGNALS, PUMP, temperature=T)
    n = bose(2 * np.pi * q["weak_freqs_hz"], T)
    N_out = output_noise(q, n, n)[:, 0]
    G = 10 ** (q["gain_db"] / 10)
    np.testing.assert_allclose(
        N_out / G - (n[:, 0] + 0.5), q["added_noise"], rtol=1e-12
    )


@pytest.mark.parametrize("segmented", [False, True])
def test_gain_only_matches_full_response(segmented):
    """Gain-only path (loss in the generator, no noise matrices) gives the full model's gain."""
    analysis = TWPAnalysis(twpa=_holotype(segmented), freqs=(0.2, 80, 2e-3))
    signals = np.array([4.0, 6.001, 8.0])
    full = quantum_response(analysis, signals, 16.0, inputs_fwd={"p": 1e-4})
    fast = quantum_response(
        analysis, signals, 16.0, background=full["background"], gain_only=True
    )
    np.testing.assert_allclose(
        fast["gain_db"], full["gain_db"], atol=1e-5
    )  # nan at fp/2 in both


def test_auto_step_matches_fine_steps():
    """step_cells="auto" (rate estimate checked on a subset) stays on the fine-step gain."""
    analysis = TWPAnalysis(twpa=DATA / "imskit_v3_holotype.json", freqs=(0.2, 80, 2e-3))
    signals = np.linspace(4.0, 12.0, 30)
    fine = quantum_response(
        analysis, signals, 16.0, inputs_fwd={"p": 1e-4}, gain_only=True, step_cells=0.5
    )
    auto = quantum_response(
        analysis,
        signals,
        16.0,
        background=fine.get("background"),
        inputs_fwd={"p": 1e-4},
        gain_only=True,
        step_cells="auto",
    )
    np.testing.assert_allclose(auto["gain_db"], fine["gain_db"], atol=0.01)


def test_batch_terms_match_linear_terms():
    """The Numba batch of linear_terms_all builds the same generator as linear_terms, point by point."""
    analysis = TWPAnalysis(twpa=_holotype(True), freqs=(0.2, 80, 2e-3))
    bg = build_background(
        analysis, np.array([4.0, 6.001, 9.0]), 16.0, inputs_fwd={"p": 1e-4}
    )
    on = canonical_modes(bg, None)
    n_terms, coeff, phase, slots, tgt, src, scale = linear_terms_all(bg, on)
    M = len(bg.weak)
    for i in range(len(on)):
        t = linear_terms(bg, i, on[i])
        np.testing.assert_allclose(scale[i], t.scale)
        for s in range(on.shape[1]):
            sel = t.seg == s
            x = bg.problem.seg_bounds[s] + np.linspace(0, 50, 5)
            pf = pump_field(bg, x)
            ref = _generator(
                x - x[0],
                pf,
                t.coeff[sel],
                t.phase[sel],
                t.slots[sel],
                t.tgt[sel],
                t.src[sel],
                int(sel.sum()),
                t.scale[s],
                M,
            )
            n = n_terms[i, s]
            got = _generator(
                x - x[0],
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
            assert n == sel.sum()
            np.testing.assert_allclose(
                got, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max()
            )


def test_backward_pump_alone_adds_no_forward_pump():
    """inputs_bwd alone: no default forward pump is added (it used to blow up backward-pumped devices)."""
    analysis = TWPAnalysis(twpa=DATA / "imskit_v3_holotype.json", freqs=(0.2, 80, 2e-3))
    bg = build_background(analysis, np.array([6.0]), 16.0, inputs_bwd={"p": 1e-4})
    p = bg.pump[0]
    assert np.isfinite(bg.pump_fwd).all() and np.isfinite(bg.pump_bwd).all()
    # forward pump only from reflections of the backward one
    assert np.abs(bg.pump_fwd[p]).max() < 0.2 * np.abs(bg.pump_bwd[p]).max()
