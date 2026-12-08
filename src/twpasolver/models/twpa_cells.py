"""
Basic cells of kinetic-inductance TWPAs.

Each cell is a ``TwoPortArray`` that builds its own ``cells`` from its fields: the
series line is a ``KineticInductance`` (nonlinear if ``Istar`` is set), the shunt branch
a composition of linear one-ports. The ``cells`` are rebuilt on validation and not
saved, so the JSON form keeps only the fields.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat, model_validator

from twpasolver.models.nonlinear import KineticInductance
from twpasolver.models.oneport import (
    Capacitance,
    Inductance,
    OnePortArray,
    OnePortModel,
    Stub,
)
from twpasolver.models.twoportarrays import TwoPortArray

required = partial(Field, ...)


class _KICell(TwoPortArray):
    """Cell with a kinetic-inductance series line ``L`` and a shunt branch."""

    name: Literal["_KICell"] = "_KICell"  # type: ignore[assignment]
    cells: list[Any] = Field(default_factory=list, exclude=True)
    L: NonNegativeFloat = required(description="Inductance of the straight line.")
    qp_loss: NonNegativeFloat = Field(0, description="Quasiparticle-loss coefficient.")
    delta: NonNegativeFloat = Field(0, description="Loss tangent.")
    Istar: PositiveFloat | None = Field(
        None, description="Nonlinearity scale current of the line (linear if None)."
    )
    Istar2: PositiveFloat | None = Field(
        None, description="Second-order scaling current of the line."
    )
    Idc: NonNegativeFloat = Field(0.0, description="Dc bias current of the line.")

    def _line(self, L: float) -> KineticInductance | None:
        if L == 0:
            return None
        return KineticInductance(
            L=L,
            Istar=self.Istar,
            Istar2=self.Istar2,
            Idc=self.Idc,
            qp_loss=self.qp_loss,
        )

    def _shunt(self) -> OnePortModel:
        raise NotImplementedError

    def _build(self) -> list:
        raise NotImplementedError

    @model_validator(mode="after")
    def _rebuild_cells(self):
        cells = [c for c in self._build() if c is not None]
        object.__setattr__(self, "cells", cells)
        return self


class LCLfBaseCell(_KICell):
    """
    Base cell of the LC TWPA model: series line ``L``, shunt finger ``C`` with inductance ``Lf``.

    The shunt branch is ``C`` in series with ``Lf/2``. Shunt first, ``[Y][L]``, or
    ``centered`` ``[L/2][Y][L/2]``.
    """

    name: Literal["LCLfBaseCell"] = "LCLfBaseCell"  # type: ignore[assignment]
    C: NonNegativeFloat = required(description="Capacitance of the stub finger.")
    Lf: NonNegativeFloat = required(description="Inductance of the stub finger.")
    centered: bool = False

    def _shunt(self) -> OnePortModel:
        return OnePortArray(
            cells=[Capacitance(C=self.C, delta=self.delta), Inductance(L=self.Lf / 2)],
            twoport_parallel=True,
        )

    def _build(self) -> list:
        if self.centered:
            return [self._line(self.L / 2), self._shunt(), self._line(self.L / 2)]
        return [self._shunt(), self._line(self.L)]


class StubBaseCell(_KICell):
    """
    Base cell of the stub-filter TWPA model: a centre line loaded by two open stubs.

    ``line=True``: lumped centre line split around the stubs, ``[L/2][stubs][L/2]``.
    Each of the two open stubs is a distributed line of length ``l1`` with inductance
    ``Lf`` and capacitance ``C`` per unit length. ``qp_loss`` acts on the centre line,
    ``delta`` on the stub capacitance.

    ``line=False`` (legacy): stubs and centre line share ``L`` and ``C`` per unit length,
    centre line lumped (``L*l2``) after the stubs; ``Lf`` and ``qp_loss`` are unused.
    """

    name: Literal["StubBaseCell"] = "StubBaseCell"  # type: ignore[assignment]
    C: NonNegativeFloat = required(
        description="Capacitance per unit length of each stub."
    )
    Lf: NonNegativeFloat = required(
        description="Inductance per unit length of each stub (line=True)."
    )
    l1: NonNegativeFloat = Field(1, description="Length of the stub finger.")
    l2: NonNegativeFloat = Field(1, description="Length of the straight line.")
    line: bool = Field(
        False,
        description=(
            "Lumped centre line split around stubs with their own inductance Lf "
            "([L/2][stubs][L/2]) instead of the legacy shared-L stub cell."
        ),
    )

    def _shunt(self) -> OnePortModel:
        stub = Stub(
            L=self.Lf if self.line else self.L,
            C=self.C,
            length=self.l1,
            delta=self.delta,
        )
        return OnePortArray(cells=[stub, stub], parallel=True, twoport_parallel=True)

    def _build(self) -> list:
        if self.line:
            return [self._line(self.L / 2), self._shunt(), self._line(self.L / 2)]
        line = self._line(self.L * self.l2)
        return [self._shunt(), line and line.model_copy(update={"qp_loss": 0.0})]
