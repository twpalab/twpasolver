Implementing New Models
=======================

User models extend the ``TwoPortModel`` and ``OnePortModel`` base classes. The API reference documents these classes, and notebook 05 of the :doc:`tutorials` builds a complete custom cell.

Adding a New TwoPortModel
-------------------------

To define a new two-port model by subclassing ``TwoPortModel``, implement the **single_abcd(freqs: numpy.ndarray) -> ABCDArray** method. It takes a 1-D array of frequencies in Hz and returns the ABCD matrix of a single iteration of the model (``N`` repetitions are applied by the base class).

Give the model a **name: Literal["ClassName"] = "ClassName"** field. Every subclass that declares its own ``name`` is registered when it is defined, so arrays (``TwoPortArray``, ``TWPA``) accept it as an instance or as a dict with that ``name``, for example when a model is loaded from JSON. This works for models defined after importing ``twpasolver`` too. Names must be unique; a later class with the same name replaces the earlier one. A subclass that does not declare its own ``name`` can still be used as an instance, but is saved and loaded as its parent, so it may not add fields (defining one that does raises ``TypeError``).

Example:

.. code-block:: python

  class MyTwoPortModel(TwoPortModel):
      """Custom two-port model."""

      name: Literal["MyTwoPortModel"] = "MyTwoPortModel"

      def single_abcd(self, freqs: np.ndarray) -> ABCDArray:
          """ABCD matrix of the custom model; freqs in Hz."""
          # Implement the ABCD calculation logic here
          ...

Adding a New OnePortModel
-------------------------

``OnePortModel`` is a ``TwoPortModel`` whose ``single_abcd()`` is already implemented: it inserts the element in series, or in parallel if ``twoport_parallel``, into a two-port network.

To add a new one-port model, implement the **Z(freqs: numpy.ndarray) -> numpy.ndarray** method. It takes a 1-D array of frequencies in Hz and returns the impedance of the component. ``OnePortArray`` accepts only one-port models.

Example:

.. code-block:: python

  class Resistance(OnePortModel):
      """Model of a resistor."""

      name: Literal["Resistance"] = "Resistance"
      R: NonNegativeFloat

      def Z(self, freqs: np.ndarray) -> np.ndarray:
          """Impedance of the resistor."""
          return np.full_like(freqs, self.R, dtype=float)

Nonlinear Cells
---------------

Nonlinear elements are one-ports from :mod:`twpasolver.models.nonlinear`: ``NonlinearInductance(L, epsilon, xi)``,
``KineticInductance``, ``JosephsonJunction``, ``SNAIL``. Compose them with linear one-ports into cells, in series with
the line or in shunt (``twoport_parallel=True``), alone or inside parallel or series groups. The ``bloch`` and
quantum models need nothing else. Each entry of a ``TWPA``'s ``cells`` is one unit cell, whatever its inner
structure. For example a resonant-phase-matching cell, a shunt capacitor followed by a kinetic inductance shunted by
a series LC branch:

.. code-block:: python

  from twpasolver.models import (
      Capacitance, Inductance, KineticInductance, OnePortArray, TWPA, compose,
  )

  branch = OnePortArray(cells=[Inductance(L=4.92e-9), Capacitance(C=53.5e-15)])
  series = OnePortArray(
      cells=[KineticInductance(L=100e-12, Istar=100e-6), branch], parallel=True
  )
  rpm = compose(Capacitance(C=48.7e-15, twoport_parallel=True), series)
  twpa = TWPA(cells=[rpm], N=500)

A new kind of nonlinear element subclasses ``NonlinearOnePort`` with a ``name`` and either a ``cpr(order)`` method,
returning its exact current-phase relation about the bias as a ``CPR`` (``CPR.from_series`` takes the current as
a power series in the reduced flux), or only a ``taylor()`` method returning ``(L, epsilon, xi)``
(``to_current_form`` converts the derivatives ``U2, U3, U4`` of an inductive energy). With only ``taylor()`` the
element is an exact cubic in the current form.
