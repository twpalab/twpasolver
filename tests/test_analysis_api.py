"""API and robustness tests for ``TWPAnalysis``, file I/O and the circuit models."""

import logging
import os
import warnings
from dataclasses import asdict, replace

import numpy as np
import pytest
from pydantic import ValidationError

from twpasolver.analysis import GainResult, PhaseMatchingResult, Ports, TWPAnalysis
from twpasolver.analysis.core import DEFAULT_IP0
from twpasolver.cmes.solver_config import BlochSolverConfig
from twpasolver.file_utils import read_file, save_to_file
from twpasolver.logger import log
from twpasolver.matrices_arrays import ABCDArray
from twpasolver.models import TWPA, LCLfBaseCell
from twpasolver.models.oneport import Capacitance, Inductance, OnePortArray, Resistance
from twpasolver.modes_rwa import ModeSet

KI = {"Istar": 6.3e-3, "Idc": 1e-3}
CELL_U = {
    "name": "LCLfBaseCell",
    "N": 30,
    "L": 49.9e-12,
    "C": 24.2e-15,
    "Lf": 0.87e-9,
    **KI,
}
CELL_L = {
    "name": "LCLfBaseCell",
    "N": 6,
    "L": 48.6e-12,
    "C": 8.2e-15,
    "Lf": 0.28e-9,
    **KI,
}
SIGNALS = np.array([3.0, 5.0, 6.0])
PUMP = 12.0


def _small_twpa(**kwargs):
    return TWPA(cells=[CELL_U, CELL_L, CELL_U], N=20, **kwargs)


@pytest.fixture(scope="module")
def analysis():
    an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, 20, 1e-2))
    return an


def _bloch_gain(an, **kwargs):
    return an.gain(
        SIGNALS,
        pump=PUMP,
        Is0=1e-8,
        model="bloch",
        bloch_config=BlochSolverConfig(passes=10, save_all_passes=True),
        **kwargs,
    )


def _assert_same(a, b):
    """Recursive equality of saved and reloaded data."""
    if isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            _assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)) and any(isinstance(i, dict) for i in a):
        assert isinstance(b, list) and len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif isinstance(a, str):
        assert a == b
    else:
        a_arr = np.asarray(a)
        if a_arr.dtype.kind == "U":
            assert [str(x) for x in a] == [str(x) for x in b]
        else:
            np.testing.assert_array_equal(a_arr, np.asarray(b))


# TWPAnalysis end to end, HDF5 round trips


def test_twpanalysis_end_to_end(analysis, tmp_path):
    an = analysis
    simple = an.gain(SIGNALS, pump=PUMP, Is0=1e-8, model="simple")
    assert np.all(np.isfinite(simple.gain_db))
    bloch = _bloch_gain(an)
    assert np.all(np.isfinite(bloch.gain_db))
    assert bloch.history
    pm = an.phase_matching(pump_freqs=PUMP + np.arange(3), signal_freqs=SIGNALS)
    assert pm.delta.shape == (len(pm.signal_freqs), len(pm.pump_freqs))
    bw = bloch.bandwidth()
    assert bw["max_gain"] == np.max(bloch.gain_db)

    name = str(tmp_path / "gain.hdf5")
    bloch.save(name)
    loaded = GainResult.load(name)
    _assert_same(asdict(bloch), asdict(loaded))
    assert loaded.mode("p") == bloch.mode("p")
    name = str(tmp_path / "pm.hdf5")
    pm.save(name)
    _assert_same(asdict(pm), asdict(PhaseMatchingResult.load(name)))
    name = str(tmp_path / "bw.hdf5")
    save_to_file(name, bw, writer="hdf5")
    _assert_same(bw, read_file(name, writer="hdf5"))


def test_sweep_of_gain_results_saves(analysis, tmp_path):
    res = [
        analysis.gain(SIGNALS[:1], pump=p, Is0=1e-8, model="simple")
        for p in (11.0, 12.0)
    ]
    name = str(tmp_path / "sweep.hdf5")
    data = {"sweep": [asdict(r) for r in res]}
    save_to_file(name, data, writer="hdf5")
    _assert_same(data, read_file(name, writer="hdf5"))


def test_digit_keyed_dict_stays_dict(tmp_path):
    name = str(tmp_path / "d.hdf5")
    data = {"a": {"0": 1.0, "1": 2.0}, "b": [{"x": 1}, {"x": 2}], "c": {0: "p"}}
    save_to_file(name, data, writer="hdf5")
    assert read_file(name, writer="hdf5") == data


def test_failed_save_keeps_previous_file(tmp_path):
    name = str(tmp_path / "keep.hdf5")
    save_to_file(name, {"x": np.arange(3)}, writer="hdf5")
    with pytest.raises(Exception):
        save_to_file(name, {"bad": object()}, writer="hdf5")
    np.testing.assert_array_equal(read_file(name, writer="hdf5")["x"], np.arange(3))
    assert not os.path.exists(name + ".tmp")
    name = str(tmp_path / "keep.json")
    save_to_file(name, {"x": [1, 2]}, writer="json")
    with pytest.raises(TypeError):
        save_to_file(name, {"x": [3], "bad": object()}, writer="json")
    assert read_file(name, writer="json") == {"x": [1, 2]}
    assert not os.path.exists(name + ".tmp")


# Base data state, k_star guard


def test_linear_follows_grid_and_unit():
    an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, 20, 1e-2))
    n = len(an.linear.freqs)
    an.freqs = (0.05, 20, 2e-2)
    np.testing.assert_array_equal(an.linear.freqs, an.f / an.unit_multiplier)
    assert len(an.linear.freqs) < n
    an.unit = "MHz"
    np.testing.assert_array_equal(an.linear.freqs, an.f / an.unit_multiplier)
    an.freqs = np.array([1000.0, 2000.0])
    np.testing.assert_array_equal(an.linear.freqs, [1000.0, 2000.0])
    assert an.linear.k.shape == (1, 2)


def test_base_data_computed_on_demand():
    an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, 20, 1e-2))
    g = an.gain(SIGNALS, pump=PUMP).gain_db
    an.twpa.N = 40
    g_long = an.gain(SIGNALS, pump=PUMP).gain_db
    assert np.all(np.isfinite(g)) and not np.allclose(g, g_long)


def test_k_star_guard_with_coarse_grid():
    an = TWPAnalysis(twpa=_small_twpa(), freqs=(3, 20, 1e-2))
    assert np.all(np.isfinite(an.linear.k_star))


# Stopband from the supercell half trace


def test_stopbands_do_not_depend_on_grid_end():
    bands = []
    for f_max in (10, 20, 40):
        an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, f_max, 1e-2))
        bands.append(an.linear.stopbands)
    # every band is listed; only the one cut by the grid end changes
    assert bands[2].shape[1] == 2 and len(bands[2]) > 3
    assert np.all(bands[2][:, 0] < bands[2][:, 1])
    assert np.all(bands[2][:-1, 1] < bands[2][1:, 0])
    np.testing.assert_array_equal(bands[0], bands[2][:1])
    np.testing.assert_array_equal(bands[1][:2], bands[2][:2])


def _flat_line_analysis():
    """LC ladder with a ~300 GHz cutoff: dispersionless and without stopband."""
    twpa = TWPA(
        cells=[LCLfBaseCell(L=50e-12, C=20e-15, Lf=0.0, **KI)],
        N=2000,
    )
    an = TWPAnalysis(twpa=twpa, freqs=(0.05, 30, 1e-2))
    return an


def test_no_stopband_gives_empty_stopbands():
    an = _flat_line_analysis()
    assert an.linear.stopbands.shape == (0, 2)
    assert np.all(np.isfinite(an.linear.k_star))


def test_gain_needs_pump(analysis):
    with pytest.raises(TypeError):
        analysis.gain(SIGNALS)


# 4WM Kerr mismatch


@pytest.mark.parametrize(
    "mixing, config, pump, kerr",
    [("4WM", "basic_4wm", 7.0, -2), ("3WM", "basic_3wm", 14.0, -1)],
)
def test_phase_matching_kerr_mismatch_on_flat_line(mixing, config, pump, kerr):
    """Kerr part of dk on a flat line: -2 chi k_p (4WM), -chi k_p (3WM), as in the CMEs."""
    an = _flat_line_analysis()
    Ip = 1e-3
    kw = dict(
        mixing=mixing,
        modes=config,
        pump_freqs=[pump],
        signal_freqs=[5.0, 6.0],
        relative=False,
    )
    dk = an.phase_matching(pump_Ip0=Ip, **kw)
    dk_lin = an.phase_matching(pump_Ip0=0.0, **kw).delta
    chi = an.linear.seg_xi[0] * Ip**2 / 8
    k_p = dk.k_triplets[0][0]
    np.testing.assert_allclose((dk.delta - dk_lin) / (chi * k_p), kerr, rtol=1e-3)


# gain(Ip0=...) is local, position grid


def test_gain_default_ip0(analysis):
    kw = dict(pump=PUMP, Is0=1e-8, model="simple")
    np.testing.assert_array_equal(
        analysis.gain(SIGNALS, **kw).gain_db,
        analysis.gain(SIGNALS, Ip0=DEFAULT_IP0, **kw).gain_db,
    )


def test_gain_position_grid_has_two_points_at_least(analysis):
    res = analysis.gain(
        SIGNALS[:1],
        pump=PUMP,
        model="simple",
        points=2,
    )
    assert len(res.x) == 2


# phase_matching ranges


def test_phase_matching_explicit_ranges(analysis):
    pm = analysis.phase_matching(pump_freqs=[13, 14, 15], signal_freqs=[3.0, 5.0])
    np.testing.assert_array_equal(pm.pump_freqs, [13, 14, 15])
    pm = analysis.phase_matching(pump_freqs=(13, 14, 0.1), signal_freqs=[3.0])
    assert len(pm.pump_freqs) == 10


def test_phase_matching_segmented_is_length_weighted_mean():
    segs = [
        TWPA(cells=[CELL_U, CELL_L, CELL_U], N=20),
        TWPA(cells=[{**c, "Istar": 9e-3} for c in (CELL_U, CELL_L, CELL_U)], N=10),
    ]
    kw = dict(pump_freqs=[PUMP], signal_freqs=SIGNALS, relative=False)
    f = (0.05, 20, 1e-2)
    dev = TWPA(cells=segs)
    delta = TWPAnalysis(twpa=dev, freqs=f).phase_matching(**kw).delta
    parts = [TWPAnalysis(twpa=s, freqs=f).phase_matching(**kw).delta for s in segs]
    w = np.array([s.N_tot for s in segs], dtype=float)
    assert np.all(np.isfinite(delta))
    np.testing.assert_allclose(delta, (w[0] * parts[0] + w[1] * parts[1]) / w.sum())


def test_phase_matching_zero_pump_is_linear(analysis):
    kw = dict(pump_freqs=[13.0], signal_freqs=[3.0, 5.0], relative=False)
    lin = analysis.phase_matching(pump_Ip0=0.0, **kw).delta
    kerr = analysis.phase_matching(**kw).delta
    pm = analysis.phase_matching(pump_Ip0=0.0, **kw)
    k_p, k_s, k_i = pm.k_triplets.T
    np.testing.assert_allclose(lin[:, 0], k_p - k_s - k_i)
    assert not np.allclose(lin, kerr)


# bloch with 2-D initial amplitudes


def test_bloch_2d_initial_amplitudes(analysis):
    labels = list(ModeSet.basic().labels)
    y0 = np.zeros(len(labels), dtype=complex)
    y0[labels.index("p")] = 1e-3
    y0[labels.index("s")] = 1e-8
    ref = _bloch_gain(analysis, initial_amplitudes_fwd=y0)
    res = _bloch_gain(analysis, initial_amplitudes_fwd=np.tile(y0, (len(SIGNALS), 1)))
    np.testing.assert_array_equal(res.gain_db, ref.gain_db)


# bandwidth


def test_bandwidth_of_nan_gain_raises(analysis):
    res = analysis.gain(SIGNALS, pump=PUMP, Is0=1e-8, model="simple")
    with pytest.raises(ValueError, match="NaN"):
        replace(res, gain_db=np.full(3, np.nan)).bandwidth()


# Logging


def test_log_does_not_reach_root_handler():
    records: list = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logging.getLogger().addHandler(handler)
    try:
        log.warning("printed once, by the twpasolver handler")
    finally:
        logging.getLogger().removeHandler(handler)
    assert records == [] and log.handlers


# Validation


def test_twpanalysis_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        TWPAnalysis(
            twpa=_small_twpa(), freqs=(0.05, 9, 1e-3), freqs_arange=(0, 9, 1e-3)
        )


def test_port_must_be_a_model():
    with pytest.raises(ValidationError, match="TwoPortModel"):
        Ports(input=[50.0, 50.0])


def test_twpanalysis_json_round_trip_keeps_grid(tmp_path):
    from twpasolver.models import Inductance

    an = TWPAnalysis(
        twpa=_small_twpa(),
        freqs=(0.05, 20, 1e-2),
        unit="GHz",
        ports=Ports(input=Inductance(L=3e-10)),
    )
    path = str(tmp_path / "analysis.json")
    an.dump_to_file(path)
    back = TWPAnalysis.from_file(path)
    np.testing.assert_array_equal(back.f, an.f)
    assert back.ports.input == an.ports.input and back.ports.output is None


def test_warmup_runs():
    from twpasolver.cmes.warmup import warmup

    warmup(verbose=False)


def test_history_stops_at_the_passes_used(analysis):
    """History entries after the last pass a point ran are NaN, not repeated."""
    r = _bloch_gain(analysis)
    used = r.diagnostics["passes_used"]
    g = r.history["gain_db"]
    assert g.shape[0] == 10 and np.all((used >= 1) & (used <= 10))
    for f, u in enumerate(used):
        assert np.isclose(g[u - 1, f], r.gain_db[f]) and np.isnan(g[u:, f]).all()


def test_response_with_connectors_matches_unpumped_bloch():
    """With no pump, the bloch S21/S11 are the linear response including the connectors."""
    from twpasolver.models import Capacitance, Inductance, compose

    ports = Ports(
        input=Inductance(L=3e-10),
        output=compose(
            Inductance(L=2e-10), Capacitance(C=1e-13, twoport_parallel=True)
        ),
        Z_ext=50.0,
    )
    an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, 20, 1e-2), ports=ports)
    cfg = BlochSolverConfig(passes=200, convergence_threshold=1e-10)
    r = an.gain(SIGNALS, pump=PUMP, Ip0=0.0, Is0=1e-8, model="bloch", bloch_config=cfg)
    lin = TWPAnalysis(twpa=_small_twpa(), freqs=list(SIGNALS), ports=ports).response()
    np.testing.assert_allclose(r.gain_db, 20 * np.log10(np.abs(lin.s.S21)), atol=1e-6)
    np.testing.assert_allclose(
        r.gain_db_11, 20 * np.log10(np.abs(lin.s.S11)), atol=1e-6
    )
    bare = an.response(connectors=False)
    np.testing.assert_allclose(np.asarray(bare.abcd), an.linear.abcd)


def test_small_signal_bloch_matches_full_at_low_signal(analysis):
    full = analysis.gain(SIGNALS, pump=PUMP, Is0=1e-8, model="bloch")
    small = analysis.gain(
        SIGNALS,
        pump=PUMP,
        Is0=1e-8,
        model="bloch",
        bloch_config=BlochSolverConfig(small_signal=True),
    )
    assert small.converged.all()
    # The two paths use different edge-mode solves (trapezoid vs exact phases).
    np.testing.assert_allclose(small.gain_db, full.gain_db, atol=1e-3)


def test_pump_mask_keeps_frozen_residual(analysis, monkeypatch):
    """With frozen pumps the pump mask is the frozen mask: passing it changes nothing."""
    import twpasolver.analysis.core as core

    cfg = BlochSolverConfig(small_signal=True)
    kw = dict(pump=PUMP, model="bloch", bloch_config=cfg)
    ref = analysis.gain(SIGNALS, **kw)
    solve = core.solve_bloch
    monkeypatch.setattr(core, "solve_bloch", lambda *a, pumps=None, **k: solve(*a, **k))
    bare = analysis.gain(SIGNALS, **kw)
    np.testing.assert_array_equal(
        ref.diagnostics["passes_used"], bare.diagnostics["passes_used"]
    )
    np.testing.assert_array_equal(ref.gain_db, bare.gain_db)
    with pytest.raises(ValueError, match="pump_mask"):
        monkeypatch.setattr(
            core,
            "solve_bloch",
            lambda *a, pumps=None, **k: solve(*a, pumps=np.flatnonzero(pumps), **k),
        )
        analysis.gain(SIGNALS, **kw)


def test_freeze_pump_matches_joint_small_signal(analysis):
    """Pumps solved once and kept fixed give the joint small-signal solve."""
    gains = [
        analysis.gain(
            SIGNALS,
            pump=PUMP,
            model="bloch",
            bloch_config=BlochSolverConfig(
                small_signal=True,
                freeze_pump=freeze,
                convergence_threshold=1e-8,
                passes=200,
            ),
        )
        for freeze in (True, False)
    ]
    assert gains[0].converged.all() and gains[1].converged.all()
    np.testing.assert_allclose(gains[0].gain_db, gains[1].gain_db, atol=1e-3)


def test_modes_outside_grid_raise():
    """Mode parameters are never extrapolated beyond the linear-response grid."""
    an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, 20, 1e-2))
    with pytest.raises(ValueError, match=r"\['p2'\].*extend TWPAnalysis.freqs"):
        an.gain(SIGNALS, pump=PUMP, modes=ModeSet.extended_3wm(1, 0, 0))


def test_plots_render():
    """Every plot entry point draws without errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    an = TWPAnalysis(twpa=_small_twpa(), freqs=(0.05, 30, 1e-2))
    r = an.gain(SIGNALS, pump=PUMP, Is0=1e-8, model="bloch")
    an.plot_response()
    r.plot()
    r.plot_currents()
    r.plot_currents(backward=True, log_scale=False)
    an.phase_matching([3.0, 5.0], [11.0, 12.0]).plot()
    modes = ModeSet.extended_3wm(2, 2, 1)  # edges that skip levels get waypoints
    for layout in ("hierarchical", "circular", "spring"):
        modes.plot_relations(tones={"p": PUMP, "s": 5.0}, layout=layout)
    with warnings.catch_warnings():  # a mode with no incoming edge
        warnings.simplefilter("error")
        ModeSet(("p", "s", "z"), (("z", "p-p"),)).plot_relations()
    plt.close("all")


def test_frequencies_validation():
    with pytest.raises(ValidationError):
        TWPAnalysis(twpa=_small_twpa(), freqs=(1, 2, 0))
    with pytest.raises(ValidationError, match="empty"):
        TWPAnalysis(twpa=_small_twpa(), freqs=(2, 1, 0.5))
    with pytest.raises(ValidationError):
        TWPAnalysis(twpa=_small_twpa())
    for bad in ([5.0, 4.0, 6.0], [5.0], (0, 9, 1e-2)):
        with pytest.raises(ValidationError, match="increasing frequencies > 0"):
            TWPAnalysis(twpa=_small_twpa(), freqs=bad)


def test_impedance_must_have_positive_real_part():
    with pytest.raises(ValidationError, match="must be positive"):
        TWPA(cells=[CELL_U], Z0_ref=0)


def test_abcd_setter_rejects_wrong_length():
    abcd = ABCDArray(np.tile(np.eye(2, dtype=complex), (2, 1, 1)))
    with pytest.raises(ValueError):
        abcd.A = np.array([5])
    abcd.A = [3, 4]
    np.testing.assert_array_equal(abcd.A, [3, 4])


# Models


def test_twpa_slice_keeps_parameters():
    twpa = TWPA(cells=[CELL_U, CELL_L], N=7)
    part = twpa[0:1]
    assert (part.cells[0].Istar, part.cells[0].Idc, part.N) == (6.3e-3, 1e-3, 7)
    assert len(part.cells) == 1
    arr = OnePortArray(
        parallel=True, cells=[Resistance(R=1), Capacitance(C=1e-12), Resistance(R=2)]
    )
    assert arr[0:2].parallel


def test_nested_cells_do_not_mutate_input():
    cells = [Resistance(R=1), [Resistance(R=2), Resistance(R=3)]]
    OnePortArray(cells=cells)
    assert isinstance(cells[1], list)


def test_abcd_array_protocol():
    cell = LCLfBaseCell(L=49.9e-12, C=24.2e-15, Lf=0.87e-9).get_cell(
        np.array([1e9, 2e9])
    )
    assert np.asarray(cell.abcd, dtype=complex).dtype == complex
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        np.array(cell.abcd)


def test_network_s_matches_for_complex_z0():
    model = LCLfBaseCell(L=49.9e-12, C=24.2e-15, Lf=0.87e-9, Z0_ref=30 + 20j)
    cell = model.get_cell(np.array([1e9, 5e9]))
    np.testing.assert_allclose(cell.to_network().s, np.asarray(cell.s), atol=1e-12)


def test_zero_repetitions_is_identity():
    freqs = np.array([1e9, 2e9])
    abcd = (LCLfBaseCell(L=49.9e-12, C=24.2e-15, Lf=0.87e-9) * 0).get_abcd(freqs)
    np.testing.assert_array_equal(np.asarray(abcd), np.tile(np.eye(2), (2, 1, 1)))


def test_resistance_on_integer_freqs():
    np.testing.assert_array_equal(Resistance(R=2.5).Z(np.array([1, 2])), [2.5, 2.5])


# modes_rwa


def test_cyclic_relations_raise():
    with pytest.raises(ValueError, match="cyclic"):
        ModeSet(["a", "b", "c"], [["a", "b+c"], ["b", "a-c"]])


def test_frequency_inputs(analysis):
    pm = analysis.phase_matching([5.0, 6.0], pump_freqs=12.0)
    np.testing.assert_array_equal(pm.pump_freqs, [12.0])
    with pytest.raises(ValueError, match="explicit frequencies"):
        analysis.phase_matching([5.0, 6.0], pump_freqs=(11.0, 12.0, 13.0))
    with pytest.raises(ValueError, match="explicit frequencies"):
        analysis.phase_matching([5.0, 6.0], pump_freqs=(11.0, 12.0, 1.0))
    with pytest.raises(ValueError, match="Repeated"):
        analysis.gain([5.0, 5.0, 6.0], pump=PUMP)
    with pytest.raises(ValueError, match="non-empty"):
        analysis.phase_matching([], pump_freqs=[12.0])
    with pytest.raises(ValueError, match="points"):
        analysis.gain(SIGNALS, pump=PUMP, points=1)
    signals = np.array([6.0, 5.0])
    r = analysis.gain(signals, pump=PUMP)
    r.signal_freqs[0] = 99.0
    assert signals[0] == 6.0
    one = analysis.gain(5.0, pump=PUMP)
    assert one.signal_freqs.shape == (1,) and one.bandwidth()["total_bw"] == 0.0


def test_bandwidth_does_not_depend_on_signal_order(analysis):
    up = analysis.gain(np.arange(4.0, 6.01, 0.5), pump=PUMP).bandwidth(3.0)
    down = analysis.gain(np.arange(6.0, 3.99, -0.5), pump=PUMP).bandwidth(3.0)
    assert down["total_bw"] == up["total_bw"] > 0
    assert down["bandwidth_edges"] == up["bandwidth_edges"]


def test_result_does_not_keep_the_pass_history(analysis):
    r = _bloch_gain(analysis)
    assert r.I_fwd.base is None and r.I_bwd.base is None


def test_high_pass_line_deep_in_its_low_frequency_stopband():
    """Bloch parameters stay finite where the eigenvalues of T reach ~1e9 (0.1 MHz)."""
    from twpasolver.models import TwoPortArray

    shunt = Inductance(L=1.67e-9, twoport_parallel=True)
    cell = TwoPortArray(cells=[Capacitance(C=1.33e-12), shunt, Capacitance(C=1.33e-12)])
    an = TWPAnalysis(twpa=TWPA(cells=[cell], N=100), freqs=(1e-4, 10, 1e-3))
    lin = an.linear
    for arr in (lin.k, lin.alpha, lin.reflection_coeff):
        assert np.all(np.isfinite(arr))
    # alpha per cell from the larger eigenvalue: acosh(|tr|/2) at 0.1 MHz
    T = np.asarray(cell.single_abcd(np.array([1e5])))[0]
    np.testing.assert_allclose(
        lin.alpha[0, 0], np.arccosh(abs(np.trace(T)) / 2), rtol=1e-9
    )
