"""Netlist export to JosephsonCircuits.jl, checked without Julia."""

import numpy as np
import pytest

from twpasolver.export import jc_netlist, write_jc_netlist
from twpasolver.mathutils import a2s
from twpasolver.models import (
    RFSQUID,
    SNAIL,
    TWPA,
    Capacitance,
    Inductance,
    JosephsonJunction,
    KineticInductance,
    LCLfBaseCell,
    OnePortArray,
    Resistance,
    TwoPortArray,
)
from twpasolver.models.nonlinear import PHI0


def nodal_s21(rows, freqs):
    """S21 of the netlist rows from the nodal admittance matrix, matched ports, exp(+j w t)."""
    n = max(int(x) for r in rows for x in r[1:3])
    ports = {int(r[4][0]): (int(r[1]), r[4][1]) for r in rows if r[3] == "P"}
    out = []
    for f in freqs:
        w = 2 * np.pi * f
        Y = np.zeros((n + 1, n + 1), complex)
        for _, a, b, kind, v in rows:
            if kind == "P":
                y = 1 / v[1]
            elif kind in ("L", "NL"):
                y = 1 / (1j * w * v[0])
            elif kind == "C":
                y = 1j * w * complex(v[0], v[1])
            else:
                y = 1 / v[0]
            i, j = int(a), int(b)
            Y[i, i] += y
            Y[j, j] += y
            Y[i, j] -= y
            Y[j, i] -= y
        I = np.zeros(n + 1, complex)
        (p1, Z0), (p2, _) = ports[1], ports[2]
        I[p1] = 2 / Z0  # Norton source of a unit incident wave
        V = np.linalg.solve(Y[1:, 1:], I[1:])
        out.append(V[p2 - 1])
    return np.array(out)


def device():
    """Series and shunt dipoles, nesting with repetitions, loss, a KI cell and segments."""
    snail = OnePortArray(
        cells=[SNAIL(Ic=2e-6, alpha=0.1, flux=0.4), Capacitance(C=50e-15)],
        parallel=True,
    )
    shunt = OnePortArray(
        cells=[
            JosephsonJunction(Ic=1e-6),
            Capacitance(C=30e-15, delta=1e-3),
            Resistance(R=1e4),
        ],
        parallel=True,
        twoport_parallel=True,
    )
    res = OnePortArray(
        cells=[Capacitance(C=5e-15), Inductance(L=1e-9)], twoport_parallel=True
    )
    inner = TwoPortArray(
        cells=[snail, Capacitance(C=60e-15, twoport_parallel=True)], N=2
    )
    seg1 = TWPA(
        cells=[
            inner,
            TwoPortArray(cells=[RFSQUID(Ic=1e-6, L=50e-12, flux=0.3), shunt, res]),
        ],
        N=3,
    )
    seg2 = TWPA(
        cells=[LCLfBaseCell(L=100e-12, C=40e-15, Lf=0.0, Istar=1e-4, Idc=2e-5, N=4)],
        N=2,
    )
    return TWPA(cells=[seg1, seg2], N=2)


def test_linear_response_matches_abcd():
    twpa, freqs = device(), np.linspace(1e9, 30e9, 40)
    s21 = a2s(np.asarray(twpa.get_abcd(freqs)), 50.0)[:, 1, 0]
    np.testing.assert_allclose(
        nodal_s21(jc_netlist(twpa), freqs), s21, rtol=1e-9, atol=1e-12
    )


def test_order():
    """Exact junction series in the rows; cubic rows match the CMEs' coefficients."""
    rows = jc_netlist(TWPA(cells=[JosephsonJunction(Ic=1e-6)], N=2), order=7)
    nl = [r for r in rows if r[3] == "NL"]
    assert len(nl) == 2
    np.testing.assert_allclose(
        nl[0][4][1:], [0, -1 / 6, 0, 1 / 120, 0, -1 / 5040], atol=1e-15
    )
    assert nl[0][4][0] == pytest.approx(PHI0 / (2 * np.pi * 1e-6))
    cubic = [r for r in jc_netlist(device()) if r[3] == "NL"]
    assert all(len(r[4]) == 3 for r in cubic)


def test_write_and_unsupported(tmp_path):
    rows = jc_netlist(device())
    lines = write_jc_netlist(device(), tmp_path / "d.tsv").read_text().splitlines()
    assert len(lines) == len(rows) + 1 and lines[1].split("\t")[:4] == [
        "P1",
        "1",
        "0",
        "P",
    ]
    assert len({r[0] for r in rows}) == len(rows)
    with pytest.raises(NotImplementedError):
        jc_netlist(TWPA(cells=[KineticInductance(L=1e-10, qp_loss=1e-12)], N=1))
