Nonlinear Elements
==================

How the 3WM and 4WM couplings of the ``bloch`` CMEs follow from a supercell whose nonlinear elements sit inside
one-port dipoles placed in series with the line or in shunt to ground. It extends Ch. 6 of the thesis (Sec. "Exact
projection"), which treats a series nonlinear inductance only, and keeps its notation.

Nonlinear elements
------------------

A lossless nonlinear inductive element is set by the relation between its flux and its current, or by its
inductive energy ``U(Phi)`` with ``I = dU/dPhi``. Around its bias point the rf flux ``phi`` and current ``i`` obey,
to cubic order, either of two equivalent forms:

* flux form: ``i = U2 phi + U3/2 phi^2 + U4/6 phi^3``, with ``Uk = d^k U / dPhi^k`` at the bias;
* current form (the thesis definition, Ch. 2 eq. ``kinetic-dc-bias``, Ch. 6 eq. ``cmes_flux``):
  ``L(I_b + i) = dPhi/dI = L (1 + eps i + xi i^2)``, i.e. ``phi = L (i + eps/2 i^2 + xi/3 i^3)``,

related by series reversion: ``L = 1/U2``, ``eps = -U3/U2^2``, ``xi = (3 U3^2 - U2 U4) / (2 U2^4)``.
An element is three numbers. Examples:

* kinetic inductance ``L(I) = L0 (1 + I^2/I*^2)``: ``eps = 2 I_b/(I*^2 + I_b^2)``, ``xi = 1/(I*^2 + I_b^2)``
  (exact: ``Phi(I)`` is a cubic);
* Josephson junction, ``U = -E_J cos(2 pi Phi/Phi_0)`` at phase ``phi_b``: ``Uk`` are the derivatives of ``U`` at
  ``phi_b``, so ``L = L_J0/cos phi_b``, ``eps = sin phi_b/(I_c cos^2 phi_b)``;
* SNAIL or any other element: the derivatives of its ``U`` at the static working point.

**Exact relations.** Beyond cubic order, every element also has its exact current-phase relation about the bias,
as a power series in the reduced flux ``phi = 2 pi Phi/Phi_0`` (``element.cpr(order)``, a ``CPR``):
``I = (phi_0/L) (phi + c2 phi^2 + c3 phi^3 + ...)``, with ``phi_0 = Phi_0/(2 pi)``. This is the convention of
JosephsonCircuits' ``PolynomialCPR``. The coefficients come from the exact potentials, not from a perturbative
expansion:

* junction: the Taylor series of ``I_c sin`` about ``phi_b``;
* SNAIL: the exact derivatives of ``-alpha cos(phi) - n cos((phi - phi_ext)/n)`` at its minimum;
* rf-SQUID: the junction phase from ``(delta - delta_0) + a (sin delta - sin delta_0) = phi`` by series
  reversion, then ``I = Phi/L + I_c (sin delta - sin delta_0)``;
* kinetic inductance: the exact ``Phi(I)``, a polynomial, reverted.

The cubic coefficients above are its first three terms (``taylor()`` is ``cpr(3)``). The CMEs use only these; the
higher orders measure what the cubic truncation leaves out. They feed the netlist export at ``order > 3``. For a
SNAIL at half flux with a weak Kerr term, they change the gain of a 30 dB device by several dB at a pump of
``0.9 phi_0/L``.

Each element carries its own bias. The circuit decides what bias is consistent (a dc current flows through
series elements and leaks to ground through any shunt inductance); the user sets it.

Dipoles
-------

A dipole is a one-port built with ``compose`` / ``OnePortArray`` from nonlinear elements and linear ones, nested in
series and parallel, for example a SNAIL in parallel with a capacitance and a linear inductance. It is placed in
series with the line (it carries the line current ``I``) or in shunt (it sees the node voltage ``V``), like any
one-port (``twoport_parallel``). Its linear part (every element replaced by its ``L = 1/U2``) enters the ABCD as
usual.

**Reducing inductive parts.** Any part of a dipole made only of inductive elements (nonlinear elements and linear
inductors, which have ``U3 = U4 = 0``) reduces to one effective element, exactly to cubic order, with two rules:

* parallel: the elements share the flux, so the flux-form coefficients add, ``Uk = sum Uk``;
* series: the elements share the current, so the current-form coefficients add, ``L = sum L``,
  ``L eps = sum L eps``, ``L xi = sum L xi``;

switching between the two forms with the reversion above at every level of nesting. This is current conservation
across the elements, done once and for all. The same two rules hold at any order for the exact series
(``dipole_cpr(model, order)``): the flux-form series add in parallel and the current-form series add in series,
with power-series reversion in between. Up to the dc approximation for the self-response (below), a composite
dipole is then as exact as its elements. For ``M`` SNAILs in series with a linear inductance it gives exactly
the renormalised coefficients of Frattini's thesis (2021, eqs. 2.28-2.30), including
``c4 -> (p^4/M^3) [c4 - 3 c3^2 (1 - p)/c2]`` with ``p`` the SNAIL participation ratio (checked symbolically). The
``c3^2`` term is the local cascade of the section below. His ``g3`` and ``g4`` (eq. 2.42) are the flux-form
coefficients of the whole inductive dipole times ``phi_zpf^k / k!``, i.e. a mode-level quantity built on the same
``U3`` and ``U4``. The second-order ``g3^2`` correction to the Kerr that he lists separately corresponds here to
cascades through the modes of the ``ModeSet``.

Each element is expanded about its own dc working point, found from the dc problem of the dipole (capacitors
open). Without a dc current through the dipole, a linear inductor in series does not move the working point
(Frattini, Sec. 2.2.2). With a dc current or a dc-connected loop it must be solved again.

Capacitors make a dipole dynamic and are not reduced. Each inductive core left after the reduction enters the
kernel through its flux profile and its self-response, as below.

The variable that fixes the dipole from outside, ``I`` in series and ``V`` in shunt, is continuous across the
dipole: no source inside it changes it. So the amplitude jump at the dipole can be computed from the field before
it, and the only approximation inside a dipole is the one below on the self-response.

Source of one element
---------------------

The nonlinear part of element ``e``, ``i_nl = U3/2 Phi_e^2 + U4/6 Phi_e^3``, is a current source across the
element. By reciprocity, the forward amplitude of mode ``n`` jumps by

``Delta A+_n = +(j w_n / 2W_n) Phi-_{n,e} [i_nl]_n``,

with ``Phi-_{n,e}`` the flux across the element in the backward Bloch mode and ``[.]_n`` the phasor at ``w_n``
(Ch. 6, eq. ``cmes_phasor_power``). For a bare series element this is the thesis source
``-(j w_n/2W_n) I-_n L [eps/2 i^2 + xi/3 i^3]_n``.

The element flux is its linear value plus the response of the dipole to the element's own source,

``Phi_e = Phi_e,lin + z_e i_nl + ...``,

where ``Phi_e,lin`` follows from ``I`` or ``V`` through the dipole's linear network, and ``z_e`` is the flux across
the element per unit current injected across it, with the dipole port held (open for a series dipole, shorted
for a shunt one). Inserting it at second order adds ``-U3^2 z_e/2`` to the ``Phi^3`` coefficient. This is the
local part of cascaded 3WM. The propagating part goes through the modes of the ``ModeSet`` as before.

``z_e`` depends on the intermediate frequency of each process, but only when the dipole has internal dynamics
(capacitors). The solver takes its low-frequency value ``z0_e``, where capacitors are open and ``z0_e`` is the
inductance seen by the element through inductive paths (at most its own ``L``):

* element directly in shunt, or in parallel inside a shunt dipole: ``z = 0``, exact;
* element directly in series, or with only inductors around it: ``z`` is constant, exact;
* element with ``U3 != 0`` inside a dipole with capacitors (a biased SNAIL or junction in parallel with a
  capacitance placed in series): relative error ``~ (w / w_res)^2`` on the ``U3^2`` part of the 4WM weight,
  with ``w_res`` the internal resonance of the dipole. With ``U3 = 0`` the term is absent.

Kernel weights
--------------

The kernel keeps its form. Each element ``e`` of the supercell enters through its flux profile
``Phi_{m,e}`` (per mode and direction) and two constant weights,

``w3_e = -U3,    w4_e = -U4/2 + 3/2 U3^2 z0_e``,

and the coupling of a process ``n <- m1 m2 (m3)`` with reciprocal vector ``G`` is

``-(j w_n / W_n) c_q (1/N_c) sum_e w_e Phi-_{n,e} Phi_{m1,e} Phi_{m2,e} (Phi_{m3,e}) exp(-i G x_e)``,

where ``c_q = 1/(4 prod mu!)`` is the RWA coefficient (``ModeSet.rwa_terms`` times 1/4), ``N_c`` is the number of
unit cells per supercell and ``x_e`` the position of the dipole. With ``Phi = L I`` and ``z0 = L``, a series
element gives back exactly ``L eps`` and ``L xi`` on current profiles, which is the present kernel. Today's KI
results are unchanged.

Manley-Rowe holds element by element: the target and the inputs of every row use the same quantity, the element
flux. ``test_generator_is_hamiltonian`` checks this for any mix of dipoles.

Positions and coarse-graining
-----------------------------

The coupling is the supercell average of the jumps (Ch. 6), so the amplitudes must change little over one
supercell. The position ``x_e`` (in unit cells) only splits the phase between profile and envelope; another
choice changes the result by ``O(Delta k d)``.

What is not covered
-------------------

* Nonlinear elements that do not reduce to a dipole in series or shunt (bridged or multi-port embeddings).
* Terms beyond cubic order per element: none for a kinetic inductance with ``Istar`` only. For a junction they
  renormalise the kept couplings by a relative ``~ phi_p^2/12`` at pump phase amplitude ``phi_p``.
* The frequency dependence of ``z_e`` (above), and modes outside the ``ModeSet``.

Homogeneous models
------------------

``simple`` and the continuum ``phase_matching`` reduce the line to one wave equation for the current, which needs
every nonlinear element directly in series. They use ``eps = sum_e L_e eps_e / sum_e L_e`` (and the same for ``xi``)
and raise otherwise.

Checks
------

* Series KI devices: tables and gains identical to the present code.
* Mixed devices: generator Hamiltonian to round-off.
* Harmonic balance (JosephsonCircuits.jl, WP-D6): shunt-junction line, junction line with ``C_J``, SNAIL line.
* Normalisation: ``W`` against group velocity times the energy per supercell, on a lossless cell.
