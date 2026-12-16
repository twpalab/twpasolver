"""Cells validated by name, user models, nonlinear-element hook and model repetition."""

from typing import Literal

import numpy as np
import pytest
from pydantic import ValidationError

from twpasolver import TWPAnalysis
from twpasolver.matrices_arrays import ABCDArray
from twpasolver.models import (
    TWPA,
    Capacitance,
    Inductance,
    KineticInductance,
    LCLfBaseCell,
    OnePortArray,
    TwoPortArray,
)
from twpasolver.twoport import TwoPortModel

CELL = dict(L=49.9e-12, C=24.2e-15, Lf=0.87e-9)


class UserSeriesL(TwoPortModel):
    """A user model defined after the package import."""

    name: Literal["UserSeriesL"] = "UserSeriesL"
    L: float

    def single_abcd(self, freqs):
        abcd = np.zeros((len(freqs), 2, 2), dtype=complex)
        abcd[:, 0, 0] = abcd[:, 1, 1] = 1
        abcd[:, 0, 1] = 2j * np.pi * np.asarray(freqs) * self.L
        return ABCDArray(abcd)


class HalfNonlinearCell(LCLfBaseCell):
    """Unnamed subclass adding no fields."""


def test_user_model_by_instance_dict_and_json():
    twpa = TWPA(cells=[UserSeriesL(L=1e-11), {"name": "UserSeriesL", "L": 2e-11}])
    assert [type(c) for c in twpa.cells] == [UserSeriesL, UserSeriesL]
    back = TWPA.model_validate(twpa.model_dump())
    assert back.cells[1].L == 2e-11 and isinstance(back.cells[1], UserSeriesL)


def test_unnamed_subclass_keeps_its_type_and_cells_are_copied():
    cell = HalfNonlinearCell(**CELL)
    twpa = TWPA(cells=[cell])
    assert type(twpa.cells[0]) is HalfNonlinearCell and twpa.cells[0] is not cell


def test_unknown_name_and_wrong_base_raise():
    with pytest.raises(ValidationError, match="Unknown model name"):
        TWPA(cells=[{"name": "NoSuchCell"}])
    with pytest.raises(ValidationError, match="OnePortModel"):
        OnePortArray(cells=[LCLfBaseCell(**CELL)])
    OnePortArray(cells=[Inductance(L=1e-9)])


def test_composed_cell_is_one_unit_cell_and_matches_lclf():
    """A cell built with compose counts as one unit cell and gives the LCLf gain."""
    ki = dict(Istar=6.3e-3, Idc=1e-3)
    shunt = OnePortArray(
        cells=[Capacitance(C=CELL["C"]), Inductance(L=CELL["Lf"] / 2)],
        twoport_parallel=True,
    )
    composed = TwoPortArray(cells=[shunt, KineticInductance(L=CELL["L"], **ki)], N=3)
    grid = (0.05, 20, 1e-2)
    built = TWPA(cells=[composed], N=20)
    ref = TWPA(cells=[LCLfBaseCell(**CELL, **ki, N=3)], N=20)
    assert built.N_tot == ref.N_tot == 60
    sig = np.array([3.0, 5.0])
    g = [
        TWPAnalysis(twpa=t, freqs=grid)
        .gain(sig, pump=12.0, Ip0=1e-3, Is0=1e-8, model="bloch")
        .gain_db
        for t in (built, ref)
    ]
    np.testing.assert_allclose(g[0], g[1], atol=1e-9)


def test_mul_copies_and_validates():
    cell = LCLfBaseCell(**CELL, N=2)
    tripled = cell * 3
    assert tripled.N == 6 and cell.N == 2 and tripled is not cell
    with pytest.raises(ValidationError):
        cell * -1


def test_unnamed_subclass_with_new_fields_raises():
    with pytest.raises(TypeError, match="declare name"):

        class Extra(LCLfBaseCell):  # pylint: disable=unused-variable
            extra: float = 1.0
