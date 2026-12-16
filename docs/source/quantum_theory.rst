Quantum Model Notes
===================

:func:`twpasolver.quantum.quantum_response` gives the linear quantum response of a TWPA around a classical pump:
gain, added noise, quantum efficiency and two-mode squeezing. This page states what it solves and how it was
checked; :doc:`notebooks/06_quantum` shows it at work and the module docstrings of :mod:`twpasolver.quantum` hold
the details. The derivation follows Ch. 6 of the thesis (Sec. "Quantum description").

Weak and pump modes
-------------------

One independent mode of the :class:`~twpasolver.ModeSet` is the small signal; every other independent mode is a
classical pump. The order of a mode in the signal is the absolute coefficient of the signal in its frequency: 0 for
the pumps and their harmonics, 1 for the signal, idler and conversion products (the *weak* modes), 2 or more for
signal sidebands. Only the terms of lowest order in the signal are kept
(``ModeSet.rwa_terms(power, small_signal=...)``): rows driving a pump contain pumps only, so the pump is solved once
with the classical ``bloch`` model and no signal, and rows driving a weak mode contain exactly one weak amplitude,
so the weak modes obey linear equations. Sidebands are second order and drop out. The same selection is available
to the classical solver as ``BlochSolverConfig.small_signal``.

Canonical variables
-------------------

A forward Bloch wave of boundary current ``A`` carries the power ``W |A|^2 / 2`` in a lossless passband, with

``W = (Zb+ + Zb-) / 2 = sinh(gamma d) / C``,

half the reciprocity invariant of the Bloch pair (``W = Zb`` for a symmetric supercell). The photon-flux amplitudes
``a = A sqrt(W / 2 hbar omega)`` have ``|a|^2`` photons per second. ``W`` must be real, so the weak modes are
expanded on the Bloch modes of the **lossless** supercell; the loss is added separately (below).

Linear generator
----------------

Collecting ``v = (a+, a-, a+*, a-*)`` over the weak modes, ``dv/dx = K(x) v``. ``K`` is built from the same rows and
coefficients as the classical solver (``bloch_fb._segment_rows``): forward-solve rows give the forward amplitudes,
backward-solve rows (solved in ``s = L - x``) give the backward ones with the opposite coefficient and reciprocal
vector. The two right-hand sides agree to round-off.

``K`` is Hamiltonian, ``K^dag Sigma + Sigma K = 0`` with ``Sigma = diag(+1, -1, -1, +1)`` (creation operators and
backward waves count with a minus sign). The partner rows of a process (the same multiset of modes driving each of
its modes) carry the same RWA multiplicity, the same stopband-guard weight (a product over the modes of the
process), the same harmonic limit and cutoff (both set by the process), and supercell averages of the same product
of profiles, because ``phi- = conj(phi+)`` in a lossless passband. In flux variables their couplings are therefore
equal (squeezing terms) or conjugate (conversion terms), which is the condition above. It holds to round-off for any
pump background (``test_generator_is_hamiltonian``).

Loss
----

For every weak mode and segment, the per-cell generator of ``(A+, A-)`` over one **lossy** supercell, written in the
lossless Bloch basis, is split with ``Sigma = diag(1, -1)`` into a flux-conserving part
``K_c = (K - Sigma K^dag Sigma) / 2`` (phase corrections and conservative backscatter) and a dissipative part
``K_d = (K + Sigma K^dag Sigma) / 2``. The split is unique: it does not need to tell Bragg reflection from
dissipation. ``K_c`` joins the generator; ``K_d`` becomes per-mode loss blocks whose noise follows from the
fluctuation-dissipation closure ``D = J - S J S^dag``, ``C = (n_th + 1/2) D``. Backscatter between the two directions
oscillates as ``exp(j (2k - G_m) x)`` and is kept only when quasi-phase-matched, i.e. near stopband edges; far from
them ``K_d`` is the attenuation ``alpha`` of the lossy device. The couplings themselves still come from the lossless
profiles (an error of order ``delta``).

Stopbands
---------

Close to a stopband edge the native Bloch basis degenerates (``W -> 0``) and inside a stopband it is evanescent, not
canonical. As in the classical ``bloch`` model (``BlochSolverConfig.simulate_stopband_modes``, the default), a weak
mode there is expanded on a fixed lossless Bloch pair of the passband side of the nearest edge, with the carrier
``kappa_e = m pi / d``. That basis is canonical, so the mode keeps mixing, and its 2x2 generator on the basis holds
the Bragg coupling between the two directions. The split with ``Sigma`` puts the Bragg coupling, which conserves
the photon flux, in ``K_c`` and the dissipation in ``K_d``, with no need to tell one from the other. With
``simulate_stopband_modes=False`` the stopband guard switches the processes of such modes off instead. Deeper inside
a stopband (splitting ``|sinh(gamma d)| > 1``) the fixed basis is far from the evanescent pair and the expansion
breaks down, and the mode is driven only off resonance (a local response the CMEs do not describe): its processes
are switched off, it is not canonical there and crosses the segment passively.

Device ends and junctions
-------------------------

The device ends (with their connectors) and the junctions between segments are per-mode passive scatterers between
two Bloch bases, from continuity of ``(V, I)``. A weak mode that is not a canonical travelling wave in a segment
(only with the stopband guard, or where no edge basis is found) has no mixing there and crosses the segment as a
passive linear wave: the scattering of the lossy segment is computed between reference lines and folded into the
next boundary. Its vacuum input and the noise of its loss are kept.

Cascade and step
----------------

Each segment is ``L(h/2) P L(h) P ... P L(h/2)``: lossless parametric steps ``P`` (Magnus ``Omega_1 + Omega_2`` with
Gauss collocation, diagonal Pade exponential, so every step is exactly symplectic) between loss blocks ``L``. All
blocks are joined with the Redheffer star product, which solves the two-point boundary problem exactly and keeps
``S J S^dag + D = J`` for any step, loss and reflection. The error is about ``step^2``: the default 2 supercells per
step is within ~2e-3 dB of a converged gain on the holotype with 9 modes; halve ``step_cells`` to check.

Observables
-----------

From the device block ``(S, C, D)`` and the input occupations (vacuum or thermal at ``temperature``): the output
covariance ``V_out = S V_in S^dag + C``, the gain ``|S_ss|^2``, the input-referred added noise, the quantum efficiency
and its ideal value ``G / (2G - 1)``, the Caves bound, and for the idler the quadrature squeezing, the EPR variance
(minimised over both local-oscillator phases) and the logarithmic negativity. :func:`~twpasolver.quantum.output_noise` gives the
output noise of every weak mode for other input occupations at the two ports (e.g. a hot source at the input in a
Y-factor measurement), with the loss baths at the temperature of the run.

Validation
----------

* Pump off: all four S-parameters of a lossy device with lossy connectors, uniform and segmented, equal the exact
  linear cascade to < 1e-4, down to a few MHz from a stopband edge; commutators and thermal equilibrium of every
  output to ~1e-13.
* Pump on: the gain equals the classical small-signal ``bloch`` gain (tight tolerances) to < 1e-4 dB, uniform and
  segmented, with conversion modes; commutators to ~1e-11.
* Observables against a lossy two-mode squeezer in closed form.
* Weak modes on the edge basis, lossless device: the gain equals the classical edge-basis ``bloch`` gain to
  ~1e-5 dB (``test_edge_basis_weak_modes_match_classical``).
* Linearized harmonic balance (JosephsonCircuits.jl) of the canonical holotype at loss tangents 2e-4 and 8e-4:
  gain within 0.07 dB, added noise within 0.0023 quanta, EPR variance within 0.05 dB
  (``test_matches_harmonic_balance``; with the stopband guard instead of the edge basis: 0.4 dB, 0.005, 0.12 dB).
  Without loss one point, where both second-order products sit at the third stopband, differs by 0.6 dB in gain
  and 2.7 dB in EPR; the classical ``bloch`` gain shows the same difference.

Limits
------

* The pump is classical: no pump noise, no back-action of the weak modes, no stationary answer near
  self-oscillation (a warning flags large round-trip gains).
* Pump harmonics on the edge basis are lossless in the pump background (the classical edge tables come from the
  lossless supercell); weak modes on the edge basis take their loss from the lossy supercell.
* Weak modes with a negative frequency are left out (with a warning); the degenerate point ``omega_s = omega_p / 2``
  is skipped.
* The couplings use the lossless Bloch profiles; strongly lossy elements would need a biorthogonal lossy basis.
