"""
Netlist export of twpasolver models to JosephsonCircuits.jl.

:func:`jc_netlist` expands a model into its circuit, every repetition written out: series
steps join consecutive line nodes, shunt steps go from the line node to ground, and the
inner series/parallel structure of one-ports adds nodes as needed. Nonlinear elements
become ``NonlinearInductor(L0, PolynomialCPR([1, c2, ..., c_order]))``, their exact
current-phase relation (:meth:`~twpasolver.models.nonlinear.NonlinearOnePort.cpr`)
expanded about their own bias (no dc current flows in the netlist). ``order=3`` gives the
cubic nonlinearity of the CMEs; higher orders approach the physical element.
:func:`write_jc_netlist` writes the rows as a TSV file, which the Julia
function ``read_twpasolver_netlist`` in :data:`JC_LOADER` turns into a ``Circuit``.

Row kinds and values: ``P`` port (number, Z0), ``L`` inductor (L), ``C`` capacitor
(Re C, Im C; ``C (1 - j delta)`` with a loss tangent), ``R`` resistor (R), ``NL``
nonlinear inductor (L0, c2, ..., c_order). The JosephsonCircuits pump source ``current`` of a
port is the peak incident current, the ``Ip0`` of twpasolver.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from twpasolver.models.nonlinear import KineticInductance, NonlinearOnePort
from twpasolver.models.oneport import (
    Capacitance,
    Inductance,
    OnePortArray,
    OnePortModel,
    Resistance,
)
from twpasolver.models.twoportarrays import TwoPortArray

JC_LOADER = Path(__file__).with_name("jc_netlist.jl")

Row = tuple[str, str, str, str, tuple[float, ...]]


def _short(m: Any) -> bool:
    """Zero inductance or resistance: no element, its two nodes are one."""
    return (isinstance(m, Inductance) and m.L == 0) or (
        isinstance(m, Resistance) and m.R == 0
    )


class _Builder:
    def __init__(self, order: int) -> None:
        self.order = order
        self.rows: list[Row] = []
        self._nodes = itertools.count(1)
        self._names: dict[str, itertools.count] = {}
        self._nl: dict[int, tuple[str, tuple[float, ...]]] = (
            {}
        )  # per element, not per repetition

    def node(self) -> str:
        """A new node name."""
        return str(next(self._nodes))

    def add(self, kind: str, n1: str, n2: str, *values: float) -> None:
        """Append a row named after its kind."""
        count = self._names.setdefault(kind, itertools.count(1))
        self.rows.append((f"{kind}{next(count)}", n1, n2, kind, values))

    def dipole(self, m: OnePortModel, n1: str, n2: str) -> None:
        """One-port ``m`` between ``n1`` and ``n2``; inner repetitions are ignored, as in ``Z``."""
        # pylint: disable=too-many-branches
        if isinstance(m, OnePortArray):
            if m.parallel:
                for c in m.cells:
                    self.dipole(c, n1, n2)
            else:
                cells = [c for c in m.cells if not _short(c)]
                if not cells:
                    raise NotImplementedError(f"Short circuit {m!r} between two nodes.")
                nodes = [n1] + [self.node() for _ in cells[1:]] + [n2]
                for c, a, b in zip(cells, nodes, nodes[1:]):
                    self.dipole(c, a, b)
        elif isinstance(m, NonlinearOnePort):
            if isinstance(m, KineticInductance) and m.qp_loss:
                raise NotImplementedError(
                    "Quasiparticle loss has no circuit element in the netlist."
                )
            if id(m) not in self._nl:
                cpr = m.cpr(self.order)
                lin = not cpr.c[2:].any()
                self._nl[id(m)] = (
                    ("L", (cpr.L,)) if lin else ("NL", (cpr.L, *cpr.c[2:]))
                )
            kind, values = self._nl[id(m)]
            self.add(kind, n1, n2, *values)
        elif isinstance(m, Inductance) and m.L > 0:
            self.add("L", n1, n2, m.L)
        elif isinstance(m, Capacitance):
            if m.C > 0:  # zero capacitance is open
                self.add("C", n1, n2, m.C, -m.C * m.delta)
        elif isinstance(m, Resistance) and m.R > 0:
            self.add("R", n1, n2, m.R)
        else:
            raise NotImplementedError(
                f"No netlist element for {m!r} (shorts and distributed lines included)."
            )

    def twoport(self, m: Any, a: str) -> str:
        """Cascade ``m`` (repeated ``m.N`` times) from node ``a``; returns the output node."""
        for _ in range(int(m.N)):
            if isinstance(m, TwoPortArray):
                for c in m.cells:
                    a = self.twoport(c, a)
            elif not isinstance(m, OnePortModel):
                raise NotImplementedError(f"No netlist element for {type(m).__name__}.")
            elif m.twoport_parallel:
                self.dipole(m, a, "0")
            elif not _short(m):
                b = self.node()
                self.dipole(m, a, b)
                a = b
        return a


def jc_netlist(model: Any, Z0: float = 50.0, order: int = 3) -> list[Row]:
    """
    Circuit rows ``(name, node1, node2, kind, values)`` of ``model`` between port 1 and port 2.

    ``model`` is any two-port model (a ``TWPA``, a cell); ground is node ``"0"``. Nonlinear
    elements are expanded to ``phi^order``.
    """
    b = _Builder(order)
    first = b.node()
    b.add("P", first, "0", 1, Z0)
    b.add("P", b.twoport(model, first), "0", 2, Z0)
    return b.rows


def write_jc_netlist(
    model: Any, path: str | Path, Z0: float = 50.0, order: int = 3
) -> Path:
    """Write the netlist of ``model`` as TSV for ``read_twpasolver_netlist`` (``JC_LOADER``)."""
    path = Path(path)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# name\tnode1\tnode2\tkind\tvalues...\n")
        for name, n1, n2, kind, values in jc_netlist(model, Z0, order):
            fh.write(
                "\t".join([name, n1, n2, kind, *(repr(float(v)) for v in values)])
                + "\n"
            )
    return path
