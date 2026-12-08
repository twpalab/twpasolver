"""Arrays of TwoPortModels, including nested lists, and the TWPA model."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, NonNegativeInt, computed_field, model_validator

from twpasolver.matrices_arrays import ABCDArray, abcd_identity
from twpasolver.models.modelarray import ModelArray


class TwoPortArray(ModelArray):
    """Generic container for arrays of TwoPortModels."""

    name: Literal["TwoPortArray"] = Field(default="TwoPortArray")

    def single_abcd(self, freqs: np.ndarray) -> ABCDArray:
        """Cascade the ABCD matrices of the cells."""
        sc = abcd_identity(len(freqs))
        for cell in self.cells:
            sc = sc @ cell.get_abcd(freqs)
        return sc


class TWPA(TwoPortArray):
    """
    A TWPA device, or one uniform segment of it.

    A device whose cells are all ``TWPA`` is segmented; otherwise its ``cells`` are
    the unit cells of one period (supercell), repeated ``N`` times. Every entry of
    ``cells`` is one unit cell, counted ``cell.N`` times, whatever its inner
    structure. The nonlinearity lives on the elements of the cells.
    """

    name: Literal["TWPA"] = Field(default="TWPA")  # type: ignore[assignment]

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, data: Any) -> Any:
        """Old device files set the nonlinearity and the pump on the TWPA."""
        removed = sorted(set(_REMOVED) & set(data)) if isinstance(data, dict) else []
        if removed:
            raise ValueError(
                f"TWPA no longer takes {removed}: set Istar, Istar2 and Idc on the cells "
                "(e.g. LCLfBaseCell, KineticInductance) and pass the pump amplitude Ip0 "
                "to the analysis methods."
            )
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def N_tot(self) -> NonNegativeInt:
        """Total number of unit cells: segments summed, or ``sum(cell.N)`` per period."""
        if self.cells and all(isinstance(c, TWPA) for c in self.cells):
            return sum(c.N_tot for c in self.cells) * self.N
        return sum(int(c.N) for c in self.cells) * self.N


_REMOVED = ("Istar", "Istar2", "Idc", "Ip0")
