"""
Forward-backward coupled mode equations in the Bloch-mode basis.

Extension of :mod:`twpasolver.cmes.bloch` to counter-propagating waves,
reflections at the device terminations and segmented (piecewise-uniform)
devices. A segmented device is a chain of uniform segments, each made of whole
supercells of its own; a uniform device is the one-segment case of
:func:`bloch_fb_segmented_cmes_solve`.

Physics summary (package convention exp(+j omega t), forward ~ exp(-gamma x))
-----------------------------------------------------------------------------
* Inside a segment every mode is expanded exactly as
  ``psi_n = A+_n psi+_n + A-_n psi-_n`` on that segment's Bloch modes, with
  ``psi+_n(0) = (Zb+_n, 1)`` and ``psi-_n(0) = (-Zb-_n, 1)``. Both amplitudes
  are currents referenced to +x, so the total current through a nonlinear
  inductor is ``A+ phi+ e^{-gamma x} + A- phi- e^{+gamma x}``.
* Projecting the nonlinear series source with the reciprocity invariant
  ``<psi+_n, psi-_n> = Zb+_n + Zb-_n = 2 W_n`` gives
  ``dA+_n/dx = -(j omega_n / 2 W_n) <L Pi_n phi-_n> e^{+gamma x}`` and
  ``dA-_n/dx = +(j omega_n / 2 W_n) <L Pi_n phi+_n> e^{-gamma x}``.
  The backward solve runs in the mirrored coordinate s = L - x, which flips
  the sign of the second equation: both solves use the prefactor
  ``-j omega_n / W_n`` (times the RWA coefficient and the element weights),
  and differ only in the partner profile (phi- for the forward target, phi+
  for the backward one) and in which profile each input carries
  (own direction vs counter direction). Reciprocal vectors ``2 pi m / d_s``,
  term selection and stopband-edge treatment are those of each segment.
* Because the expansion fixes voltage and current at every supercell
  boundary (``phi = 1`` there), ``V = Zb+ A+ - Zb- A-`` and ``I = A+ + A-``
  hold exactly, with the nonlinearity on, at the device ends and at every
  junction. The boundary coefficients are therefore constant (no derivative
  correction, no damping of a self-consistent update):

    input  (x=0):  A+ = t_in a_in + rho_in A-,
                   t_in = 2 Ze / (apcz_in (Zb+ + Zout_in)),
                   rho_in = (Zb- - Zout_in) / (Zb+ + Zout_in),
                   b_in = tof_in (1 + rho_in) A-
    output (x=L):  A- = -t_out a_out + rho_out A+,
                   t_out = 2 Ze / (apcz_out (Zb- + Zout_out)),
                   rho_out = (Zb+ - Zout_out) / (Zb- + Zout_out),
                   b_out = -tof_out (1 + rho_out) A+

  where ``a``/``b`` are the incident/outgoing currents in the external line,
  ``apcz = A + C Ze``, ``Zout = (B + D Ze)/(A + C Ze)`` and
  ``tof = det/apcz`` of each connector (port 2 facing the device). The minus
  signs at the output end come from referencing the backward current to +x.

Junction conditions
-------------------
Every junction lies on a supercell boundary of both neighbours. Continuity of
(V, I) and the projection with the reciprocity invariant give, for the junction
between a left segment L and a right segment R::

    A+_R = t  A+_L + rho_R A-_R,      t   = 2 W_L / (Zb+_R + Zb-_L),
    A-_L = t' A-_R + rho_L A+_L,      t'  = 2 W_R / (Zb+_R + Zb-_L),
                                      rho_R = (Zb-_R - Zb-_L) / (Zb+_R + Zb-_L),
                                      rho_L = (Zb+_L - Zb+_R) / (Zb+_R + Zb-_L).

The input boundary above is the special case ``Zb-_L -> Zout``. Identical
neighbours give ``t = t' = 1``, ``rho = 0``. In flux variables
(``a ∝ sqrt(W) A``) the junction map is reciprocal, and unitary for lossless
passbands, so energy and Manley-Rowe conservation survive composition.

Phases and coordinates
----------------------
Only the propagation phase is factored out of the integration variables; the
loss stays in the envelope through the ``alpha * A`` term. With the
piecewise-constant wavenumber the phase is

    Phi_f(x) = integral_0^x kappa(x') dx'         (forward, physical x),
    Phi_b(s) = Phi_f(L) - Phi_f(L - s)            (backward, mirrored s = L - x),

and the fields entering the products are ``B+ e^{j Phi_f}``, ``B- e^{j Phi_b}``.
Reciprocal-vector phases are referred to the origin of each segment
(``exp(j G_m (x - x_s))`` in the solve coordinate), which is exact in both
directions because every segment holds a whole number of its supercells.

Grid
----
Envelopes are discontinuous at junctions. The solver works on an internal grid
made of one sub-grid per segment, each containing both segment ends (junction
positions appear twice: left and right limits). Counter-propagating fields are
interpolated only inside the segment being integrated, and the integrator is
restarted at every junction. Results are returned on the caller's grid
(the left limit is used at a junction position).

Iteration
---------
One pass is a forward sweep over the segments (junction steps use the current
backward estimate) followed by a backward sweep (junction steps use the
forward fields just computed). The pass is a map u -> G(u) on the backward
envelopes u on the internal grid. Strong counter-propagating coupling (e.g. a
Bragg-matched forward/backward pair near a stopband, or internal reflections)
puts eigenvalues of this map outside the unit circle and the plain iteration
diverges even though the boundary-value problem has a regular solution.
Anderson acceleration (``anderson_depth`` previous passes, per-mode weighted
least squares) solves for the fixed point instead. It cannot cure an
instability inside a single sweep (a mode close to a stopband edge whose
forward-only subsystem grows exponentially); such modes are solved exactly on
a fixed edge basis (``edge_K``, ``edge_mode``).
"""

from __future__ import annotations

import numba as nb
import numpy as np

from twpasolver.bonus_types import (
    ComplexArray,
    FloatArray,
    nb_complex1d,
    nb_complex2d,
    nb_float1d,
    nb_int2d,
)
from twpasolver.cmes.bloch_common import (
    _anderson_mix,
    _bloch_row_coeffs,
    _cubic_stencil,
    _expm,
    _expm_2x2,
    _filter_wm_terms_bloch,
    _interp_rows,
    _mode_scales,
    _relative_residual,
    _stencil_value,
    _weak_scales,
)
from twpasolver.cmes.rk45 import rk45_solve
from twpasolver.cmes.solver_config import (
    BLOCH_M_MAX_AUTO_BASE,
    BlochSolverConfig,
    RKSolverConfig,
    input_scale,
)
from twpasolver.logger import log

_DEFAULTS = BlochSolverConfig()

# Grid of the exact edge-mode solve: at least EDGE_SUBSTEPS points per supercell
# (the sources turn by up to kappa_cutoff * pi per supercell), and steps h with
# |K| h <= EDGE_BRAGG_STEP for the edge generator K of the segment.
EDGE_SUBSTEPS = 2
EDGE_BRAGG_STEP = 0.25
# Grid spacing (unit cells) of the frozen modes (pumps solved once): their cubic
# interpolation error in the right-hand sides goes as spacing^4.
FROZEN_SPACING = 4.0

# --------------------------------------------------------------------------- #
# Linear pieces (plain NumPy)
# --------------------------------------------------------------------------- #


def junction_coefficients(
    Zb_plus: ComplexArray, Zb_minus: ComplexArray
) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
    """
    Exact junction coefficients between consecutive segments.

    Parameters
    ----------
    Zb_plus, Zb_minus : (..., n_seg, n_modes) complex
        Bloch impedances of every segment (forward / backward mode), referred
        to the supercell boundary that sits at the junction.

    Returns
    -------
    t, t_prime, rho_L, rho_R : (..., n_seg, n_modes) complex
        Entry ``j`` describes the junction between segments ``j - 1`` (left)
        and ``j`` (right). Entry 0 is the identity (no junction).
    """
    Zp = np.asarray(Zb_plus, dtype=np.complex128)
    Zm = np.asarray(Zb_minus, dtype=np.complex128)
    t = np.ones_like(Zp)
    tp = np.ones_like(Zp)
    rho_L = np.zeros_like(Zp)
    rho_R = np.zeros_like(Zp)
    ZpL, ZmL = Zp[..., :-1, :], Zm[..., :-1, :]
    ZpR, ZmR = Zp[..., 1:, :], Zm[..., 1:, :]
    den = ZpR + ZmL
    t[..., 1:, :] = (ZpL + ZmL) / den
    tp[..., 1:, :] = (ZpR + ZmR) / den
    rho_R[..., 1:, :] = (ZmR - ZmL) / den
    rho_L[..., 1:, :] = (ZpL - ZpR) / den
    return t, tp, rho_L, rho_R


def build_segment_grid(
    x_array: FloatArray, seg_bounds: FloatArray
) -> tuple[FloatArray, np.ndarray, np.ndarray]:
    """
    Internal grid with both ends of every segment, and the map to ``x_array``.

    Returns
    -------
    x_int : (n_int,) float
        Concatenation of the per-segment grids ``[x_s, interior x_array points,
        x_{s+1}]``; junction positions appear twice.
    offsets : (n_seg + 1,) int
        Segment ``s`` occupies ``x_int[offsets[s]:offsets[s+1]]``.
    take : (n_x,) int
        Index into ``x_int`` of the value reported at each ``x_array`` point
        (left limit at a junction, segment 0 at ``x = 0``).
    """
    x_array = np.asarray(x_array, dtype=np.float64)
    seg_bounds = np.asarray(seg_bounds, dtype=np.float64)
    n_seg = len(seg_bounds) - 1
    pieces = []
    offsets = np.zeros(n_seg + 1, dtype=np.int64)
    for s in range(n_seg):
        lo, hi = seg_bounds[s], seg_bounds[s + 1]
        inner = x_array[(x_array > lo) & (x_array < hi)]
        pieces.append(np.concatenate([[lo], inner, [hi]]))
        offsets[s + 1] = offsets[s] + len(pieces[-1])
    x_int = np.concatenate(pieces)

    take = np.empty(len(x_array), dtype=np.int64)
    for k, xv in enumerate(x_array):
        s = int(np.searchsorted(seg_bounds, xv, side="left")) - 1
        s = min(max(s, 0), n_seg - 1)
        sub = x_int[offsets[s] : offsets[s + 1]]
        take[k] = offsets[s] + int(np.argmin(np.abs(sub - xv)))
    return x_int, offsets, take


def segment_phases(kappas: FloatArray, seg_bounds: FloatArray) -> FloatArray:
    """
    Accumulated forward phase at the segment boundaries, shape (..., n_seg + 1).

    ``kappas`` (..., n_seg): kernel wavenumbers of every segment. The kernel
    and :func:`segmented_phase` both use this table.
    """
    kappas = np.asarray(kappas, dtype=np.float64)
    lengths = np.diff(np.asarray(seg_bounds, dtype=np.float64))
    return np.concatenate(
        [np.zeros(kappas.shape[:-1] + (1,)), np.cumsum(kappas * lengths, axis=-1)],
        axis=-1,
    )


def segmented_phase(
    kappas: FloatArray, cum: FloatArray, seg_bounds: FloatArray, x: FloatArray
):
    """
    Exact cumulative propagation phase for piecewise-constant wavenumbers.

    Parameters
    ----------
    kappas : (..., n_seg) float
        Kernel wavenumbers (``Im`` of the kernel gammas) of every segment.
    cum : (..., n_seg + 1) float
        Their :func:`segment_phases`.
    seg_bounds : (n_seg + 1,) float
    x : (n_x,) float

    Returns
    -------
    (Phi_f, Phi_b) : (..., n_x) float
        Forward phase at physical ``x`` and backward phase at mirrored
        coordinate ``s = x`` (i.e. physical position ``L - x``).
    """
    kappas = np.asarray(kappas, dtype=np.float64)
    seg_bounds = np.asarray(seg_bounds, dtype=np.float64)
    L = seg_bounds[-1]
    lengths = np.diff(seg_bounds)

    def phi(xv):
        s = np.clip(
            np.searchsorted(seg_bounds, xv, side="right") - 1, 0, len(lengths) - 1
        )
        return cum[..., s] + kappas[..., s] * (xv - seg_bounds[s])

    x = np.asarray(x, dtype=np.float64)
    Phi_f = phi(x)
    Phi_b = cum[..., -1:] - phi(L - x)
    return Phi_f, Phi_b


# --------------------------------------------------------------------------- #
# Kernel
# --------------------------------------------------------------------------- #


@nb.njit(cache=True)
def _rhs_fields(x, currents, kappas, x0, phi0, ctr_x, ctr_vals, ctr_y0, ctr_phi0, end):
    """
    Field vector of :func:`bloch_fb_segment_rhs` at ``x``.

    Returns ``ar`` (4 n: own, conj own, counter, conj counter, with their
    carriers), the own carriers ``ep`` and the counter carriers ``en``.
    """
    n = len(currents)
    y = end - x
    ep = np.exp(1j * (phi0 + kappas * (x - x0)))
    en = np.exp(1j * (ctr_phi0 + kappas * (y - ctr_y0)))
    ar = np.empty(4 * n, dtype=nb.complex128)
    i0, w0, w1, w2, w3 = _cubic_stencil(ctr_x, y)
    for i in range(n):
        ctr = _stencil_value(ctr_vals, i, i0, w0, w1, w2, w3) * en[i]
        ar[i] = currents[i] * ep[i]
        ar[i + n] = np.conj(ar[i])
        ar[i + 2 * n] = ctr
        ar[i + 3 * n] = np.conj(ctr)
    return ar, ep, en


@nb.njit(cache=True)
def _rhs_rows(ar, n, rows_3wm, rows_4wm, c3, c4, g3, g4, xl):
    """
    Mixing terms of every target (carrier not yet removed) from the field vector ``ar``.

    Rows sorted by reciprocal vector (as :func:`_segment_rows` returns them)
    cost one exponential per distinct value.
    """
    out = np.zeros(n, nb.complex128)
    g_prev = 0.0
    e = 1.0 + 0.0j
    for r in range(rows_3wm.shape[0]):
        if g3[r] != g_prev:
            g_prev = g3[r]
            e = np.exp(1j * g_prev * xl)
        out[rows_3wm[r, 0]] += c3[r] * ar[rows_3wm[r, 1]] * ar[rows_3wm[r, 2]] * e
    for r in range(rows_4wm.shape[0]):
        if g4[r] != g_prev:
            g_prev = g4[r]
            e = np.exp(1j * g_prev * xl)
        out[rows_4wm[r, 0]] += (
            c4[r] * ar[rows_4wm[r, 1]] * ar[rows_4wm[r, 2]] * ar[rows_4wm[r, 3]] * e
        )
    return out


@nb.njit(
    nb_complex1d(
        nb.float64,
        nb_complex1d,
        nb_float1d,
        nb_float1d,
        nb_int2d,
        nb_int2d,
        nb_complex1d,
        nb_complex1d,
        nb_float1d,
        nb_float1d,
        nb.float64,
        nb_float1d,
        nb_float1d,
        nb_complex2d,
        nb.float64,
        nb_float1d,
        nb.float64,
    ),
    cache=True,
)
def bloch_fb_segment_rhs(
    x,
    currents,
    alphas,
    kappas,
    rows_3wm,
    rows_4wm,
    row_coeffs_3wm,
    row_coeffs_4wm,
    row_g_3wm,
    row_g_4wm,
    x0,
    phi0,
    ctr_x,
    ctr_vals,
    ctr_y0,
    ctr_phi0,
    end,
):
    """
    RHS of the Bloch forward/backward CMEs inside one segment.

    Field bookkeeping as described in the module docstring,
    with segment-local phases:

    * own carrier ``exp(j (phi0 + kappa (x - x0)))``, ``x0`` the start of the
      segment in the solve coordinate and ``phi0`` the accumulated phase there;
    * counter field read at ``y = end - x`` from ``ctr_vals`` sampled on
      ``ctr_x`` (the same physical segment in the counter coordinate, whose
      start is ``ctr_y0`` with phase ``ctr_phi0``);
    * reciprocal-vector phase ``exp(j G (x - x0))``.
    """
    n = len(currents)
    ar, ep, _ = _rhs_fields(
        x, currents, kappas, x0, phi0, ctr_x, ctr_vals, ctr_y0, ctr_phi0, end
    )
    out = _rhs_rows(
        ar,
        n,
        rows_3wm,
        rows_4wm,
        row_coeffs_3wm,
        row_coeffs_4wm,
        row_g_3wm,
        row_g_4wm,
        x - x0,
    )
    for i in range(n):
        out[i] = out[i] / ep[i] + alphas[i] * currents[i]
    return out


# --------------------------------------------------------------------------- #
# Edge-basis modes in a segmented device
# --------------------------------------------------------------------------- #
#
# Edge modes: predicted in the forward sweep, frozen in the backward sweep,
# solved exactly as a 2x2 two-point problem once per pass, with
# a generator K_s per segment: the fixed-basis K in segments where the mode is
# flagged, diag(-alpha, alpha) in its native segments. With the forward phase
# Phi_f(x) (piecewise linear, continuous) the physical boundary amplitudes are
# c+ exp(j Phi_f) and c- exp(-j Phi_f), so a junction at x_j reads
#     c+_R = t c+_L + rho_R exp(-2j Phi_f(x_j)) c-_R,
#     c-_L = t' c-_R + rho_L exp(+2j Phi_f(x_j)) c+_L,
# and the backward envelope storage is c-(x) = B(L - x) exp(j Phi_f(L)).


@nb.njit(cache=True)
def bloch_fb_segment_rhs_edge(
    x,
    currents,
    alphas,
    kappas,
    rows_3wm,
    rows_4wm,
    row_coeffs_3wm,
    row_coeffs_4wm,
    row_g_3wm,
    row_g_4wm,
    x0,
    phi0,
    ctr_x,
    ctr_vals,
    ctr_y0,
    ctr_phi0,
    end,
    edge_code,
    own_x,
    own_vals,
    lin_own,
    lin_ctr,
    ctr_phase,
):
    """
    :func:`bloch_fb_segment_rhs` with the edge-basis modes of one solve direction.

    ``edge_code[i]``: 0 ordinary mode; 1 frozen (own field read from
    ``own_vals`` on ``own_x``, zero derivative); 2 integrated with the extra
    linear terms ``lin_own[i] c + lin_ctr[i] ctr_phase[i] u_i(end - x)``, with
    ``u_i`` the counter envelope of the segment (``ctr_vals`` on ``ctr_x``).
    """
    n = len(currents)
    cur = currents.copy()
    any_frozen = False
    any_lin = False
    for i in range(n):
        if edge_code[i] == 1.0:
            any_frozen = True
        elif edge_code[i] == 2.0:
            any_lin = True
    if any_frozen:
        i0, w0, w1, w2, w3 = _cubic_stencil(own_x, x)
        for i in range(n):
            if edge_code[i] == 1.0:
                cur[i] = _stencil_value(own_vals, i, i0, w0, w1, w2, w3)
    out = bloch_fb_segment_rhs(
        x,
        cur,
        alphas,
        kappas,
        rows_3wm,
        rows_4wm,
        row_coeffs_3wm,
        row_coeffs_4wm,
        row_g_3wm,
        row_g_4wm,
        x0,
        phi0,
        ctr_x,
        ctr_vals,
        ctr_y0,
        ctr_phi0,
        end,
    )
    j0, v0, v1, v2, v3 = 0, 0.0, 0.0, 0.0, 0.0
    if any_lin:
        j0, v0, v1, v2, v3 = _cubic_stencil(ctr_x, end - x)
    for i in range(n):
        if edge_code[i] == 1.0:
            out[i] = 0.0
        elif edge_code[i] == 2.0:
            ctr = _stencil_value(ctr_vals, i, j0, v0, v1, v2, v3)
            out[i] += lin_own[i] * cur[i] + lin_ctr[i] * ctr_phase[i] * ctr
    return out


@nb.njit(cache=True)
def _self_linear_rows(rows, n_modes):
    """True for rows linear in their target (one unconjugated occurrence among the inputs)."""
    n_in = rows.shape[1] - 3
    out = np.zeros(rows.shape[0], dtype=np.bool_)
    for r in range(rows.shape[0]):
        count = 0
        lin = True
        for q in range(n_in):
            block = rows[r, 1 + q] // n_modes
            if rows[r, 1 + q] - block * n_modes == rows[r, 0]:
                count += 1
                lin = lin and (block == 0 or block == 2)
        out[r] = lin and count == 1
    return out


@nb.njit(cache=True)
def _take_rows(rows, coeffs_f, coeffs_b, gs, mask):
    """Rows (and their forward/backward coefficients and reciprocal vectors) where ``mask``."""
    idx = np.flatnonzero(mask)
    return rows[idx], coeffs_f[idx], coeffs_b[idx], gs[idx]


@nb.njit(cache=True)
def _segment_slice(sel, s):
    """Rows, coefficients and reciprocal vectors of segment ``s`` of an :func:`_edge_rows` selection."""
    rows, off, cf, cb, gs = sel
    a, b = off[s], off[s + 1]
    return rows[a:b], cf[a:b], cb[a:b], gs[a:b]


@nb.njit(cache=True)
def _edge_rows(rows, off, cf, cb, gs, is_flag, n_modes, linear):
    """
    Rows targeting an edge mode (``is_flag > 0``) that are (``linear``) or are
    not linear in their target, per segment like ``rows`` (offsets ``off``).

    Returns ``(rows, offsets, forward coeffs, backward coeffs, reciprocal
    vectors)``; the order of ``rows`` is kept.
    """
    n_seg = off.shape[0] - 1
    lin = _self_linear_rows(rows, n_modes)
    mask = np.zeros(rows.shape[0], dtype=np.bool_)
    off_out = np.zeros(n_seg + 1, dtype=np.int64)
    for s in range(n_seg):
        count = 0
        for r in range(off[s], off[s + 1]):
            mask[r] = is_flag[rows[r, 0]] > 0.0 and lin[r] == linear
            if mask[r]:
                count += 1
        off_out[s + 1] = off_out[s] + count
    r_out, cf_out, cb_out, g_out = _take_rows(rows, cf, cb, gs, mask)
    return r_out, off_out, cf_out, cb_out, g_out


@nb.njit(cache=True)
def _edge_sources_segmented(
    xs,
    sub_off,
    flag_idx,
    kappas_seg,
    src3,
    src4,
    lin3,
    lin4,
    x_int,
    s_int,
    offsets,
    Phi_f_b,
    Phi_b_b,
    A_fwd,
    A_bwd,
    end,
    phase_end,
):
    """
    Nonlinear sources ``S+-(x)`` of the edge modes on the edge grid ``xs``.

    Segment ``s`` owns ``xs[sub_off[s]:sub_off[s+1]]`` (both ends included).
    ``S+`` is the forward-solve derivative of ``c+`` and ``S- = -exp(j Phi_f(L))
    dB/ds`` the physical derivative of ``c-``; only rows targeting an edge mode
    are evaluated, with the segment's own rows, coefficients and phases:
    ``src3``/``src4`` and ``lin3``/``lin4`` from :func:`_edge_rows`.

    Rows linear in the edge mode itself (cross-phase modulation and
    pump-induced coupling of its two directions) are left out of ``S`` and
    returned as the Jacobian ``J`` (n_flag, n_xs, 2, 2) of ``(S+, S-)`` with
    respect to ``(c+, c-)``, for the BVP to treat implicitly: explicit, they
    lag one pass and the iteration diverges once the grid resolves an
    evanescent edge mode.
    """
    n_modes = A_fwd.shape[0]
    n_seg = offsets.shape[0] - 1
    n_int = x_int.shape[0]
    n_flag = flag_idx.shape[0]
    S_plus = np.zeros((n_flag, xs.shape[0]), dtype=np.complex128)
    S_minus = np.zeros((n_flag, xs.shape[0]), dtype=np.complex128)
    J = np.zeros((n_flag, xs.shape[0], 2, 2), dtype=np.complex128)
    for s in range(n_seg):
        q = n_seg - 1 - s
        a = offsets[s]
        b = offsets[s + 1]
        ca = n_int - offsets[s + 1]
        cb = n_int - offsets[s]
        sr3, sc3f, sc3b, sg3 = _segment_slice(src3, s)
        sr4, sc4f, sc4b, sg4 = _segment_slice(src4, s)
        lr3, lc3f, lc3b, lg3 = _segment_slice(lin3, s)
        lr4, lc4f, lc4b, lg4 = _segment_slice(lin4, s)
        seg_x = np.ascontiguousarray(x_int[a:b])
        seg_s = np.ascontiguousarray(s_int[ca:cb])
        Af = np.ascontiguousarray(A_fwd[:, a:b])
        Ab = np.ascontiguousarray(A_bwd[:, ca:cb])
        k_s = np.ascontiguousarray(kappas_seg[s])
        pf = np.ascontiguousarray(Phi_f_b[:, s])
        pb = np.ascontiguousarray(Phi_b_b[:, q])
        n = n_modes
        for j in range(sub_off[s], sub_off[s + 1]):
            x = xs[j]
            y = end - x
            cur = _interp_rows(Af, seg_x, x)
            cur_b = _interp_rows(Ab, seg_s, y)
            # fmt: off
            ar, ep, en = _rhs_fields(x, cur, k_s, seg_x[0], pf, seg_s, Ab, seg_s[0], pb, end)
            ar_b, ep_b, en_b = _rhs_fields(y, cur_b, k_s, seg_s[0], pb, seg_x, Af, seg_x[0], pf, end)
            out = _rhs_rows(ar, n, sr3, sr4, sc3f, sc4f, sg3, sg4, x - seg_x[0])
            out_b = _rhs_rows(ar_b, n, sr3, sr4, sc3b, sc4b, sg3, sg4, y - seg_s[0])
            for qq in range(n_flag):
                f = flag_idx[qq]
                pe = phase_end[f]
                S_plus[qq, j] = out[f] / ep[f]
                S_minus[qq, j] = -pe * out_b[f] / ep_b[f]
                # Jacobian columns: the same fields with a unit c+ (col 0) or
                # c- (col 1) on the mode (backward storage B = c- / pe).
                saved = (ar[f], ar[f + 2 * n], ar_b[f], ar_b[f + 2 * n])
                for col in range(2):
                    u = 1.0 - col
                    v = col / pe
                    ar[f] = u * ep[f]
                    ar[f + 2 * n] = v * en[f]
                    ar_b[f] = v * ep_b[f]
                    ar_b[f + 2 * n] = u * en_b[f]
                    for k in (f, f + 2 * n):
                        ar[k + n] = np.conj(ar[k])
                        ar_b[k + n] = np.conj(ar_b[k])
                    o = _rhs_rows(ar, n, lr3, lr4, lc3f, lc4f, lg3, lg4, x - seg_x[0])
                    o_b = _rhs_rows(ar_b, n, lr3, lr4, lc3b, lc4b, lg3, lg4, y - seg_s[0])
                    J[qq, j, 0, col] = o[f] / ep[f]
                    J[qq, j, 1, col] = -pe * o_b[f] / ep_b[f]
                ar[f], ar[f + 2 * n], ar_b[f], ar_b[f + 2 * n] = saved
                for k in (f, f + 2 * n):
                    ar[k + n] = np.conj(ar[k])
                    ar_b[k + n] = np.conj(ar_b[k])
            # fmt: on
    return S_plus, S_minus, J


@nb.njit(cache=True)
def _edge_bvp_prepare(K_seg, xs, sub_off, J, rho_out, t_j, tp_j, rhoL_j, rhoR_j, Phi_j):
    """
    Source-free part of :func:`_edge_bvp_solve_segmented`: the step propagators
    ``P`` (n, 2, 2) and the Riccati coefficients ``R`` (n,), which do not depend
    on the sources (fixed over the passes when ``J`` is).
    """
    n_seg = K_seg.shape[0]
    n = xs.shape[0]
    P = np.empty((n, 2, 2), dtype=np.complex128)
    for s in range(n_seg):
        for j in range(sub_off[s], sub_off[s + 1] - 1):
            P[j] = _expm_2x2((K_seg[s] + 0.5 * (J[j] + J[j + 1])) * (xs[j + 1] - xs[j]))
    R = np.empty(n, dtype=np.complex128)
    R[n - 1] = rho_out
    for s in range(n_seg - 1, -1, -1):
        lo = sub_off[s]
        hi = sub_off[s + 1]
        for j in range(hi - 2, lo - 1, -1):
            a, b, c, d = P[j, 0, 0], P[j, 0, 1], P[j, 1, 0], P[j, 1, 1]
            R[j] = (R[j + 1] * a - c) / (d - R[j + 1] * b)
        if s > 0:
            e2 = np.exp(2j * Phi_j[s])
            r_r = rhoR_j[s] / e2
            R[lo - 1] = rhoL_j[s] * e2 + tp_j[s] * R[lo] * t_j[s] / (1.0 - r_r * R[lo])
    return P, R


@nb.njit(cache=True)
def _edge_bvp_apply(
    P, R, xs, sub_off, S_plus, S_minus, cp_in, rho_in, cm_out, t_j, tp_j, rhoR_j, Phi_j
):
    """Sources part of :func:`_edge_bvp_solve_segmented` (``P, R``: :func:`_edge_bvp_prepare`)."""
    n_seg = sub_off.shape[0] - 1
    n = xs.shape[0]
    sp = np.zeros(n, dtype=np.complex128)
    sm = np.zeros(n, dtype=np.complex128)
    for s in range(n_seg):
        for j in range(sub_off[s], sub_off[s + 1] - 1):
            h = xs[j + 1] - xs[j]
            a, b, c, d = P[j, 0, 0], P[j, 0, 1], P[j, 1, 0], P[j, 1, 1]
            sp[j] = 0.5 * h * (a * S_plus[j] + b * S_minus[j] + S_plus[j + 1])
            sm[j] = 0.5 * h * (c * S_plus[j] + d * S_minus[j] + S_minus[j + 1])
    return _edge_bvp_sweep(
        P, R, sp, sm, sub_off, cp_in, rho_in, cm_out, t_j, tp_j, rhoR_j, Phi_j
    )


@nb.njit(cache=True)
def _edge_bvp_sweep(
    P, R, sp, sm, sub_off, cp_in, rho_in, cm_out, t_j, tp_j, rhoR_j, Phi_j
):
    """
    Two-point sweep of the edge BVP with the step propagators ``P``, Riccati
    coefficients ``R`` and the step source contributions ``(sp, sm)``:
    ``c(x_{j+1}) = P_j c(x_j) + (sp_j, sm_j)``.
    """
    n_seg = sub_off.shape[0] - 1
    n = sp.shape[0]
    Q = np.empty(n, dtype=np.complex128)
    Q[n - 1] = cm_out
    for s in range(n_seg - 1, -1, -1):
        lo = sub_off[s]
        hi = sub_off[s + 1]
        for j in range(hi - 2, lo - 1, -1):
            b, d = P[j, 0, 1], P[j, 1, 1]
            Q[j] = (R[j + 1] * sp[j] + Q[j + 1] - sm[j]) / (d - R[j + 1] * b)
        if s > 0:
            r_r = rhoR_j[s] / np.exp(2j * Phi_j[s])
            Q[lo - 1] = tp_j[s] * Q[lo] / (1.0 - r_r * R[lo])
    c_plus = np.empty(n, dtype=np.complex128)
    c_minus = np.empty(n, dtype=np.complex128)
    c_plus[0] = (cp_in + rho_in * Q[0]) / (1.0 - rho_in * R[0])
    c_minus[0] = R[0] * c_plus[0] + Q[0]
    for s in range(n_seg):
        lo = sub_off[s]
        hi = sub_off[s + 1]
        if s > 0:
            r_r = rhoR_j[s] / np.exp(2j * Phi_j[s])
            den = 1.0 - r_r * R[lo]
            c_plus[lo] = (t_j[s] * c_plus[lo - 1] + r_r * Q[lo]) / den
            c_minus[lo] = R[lo] * c_plus[lo] + Q[lo]
        for j in range(lo, hi - 1):
            c_plus[j + 1] = P[j, 0, 0] * c_plus[j] + P[j, 0, 1] * c_minus[j] + sp[j]
            c_minus[j + 1] = R[j + 1] * c_plus[j + 1] + Q[j + 1]
    return c_plus, c_minus


@nb.njit(cache=True)
def _edge_phi(K_seg, J, xs, sub_off, gt, gr, goff, f, row, sign):
    """
    Exact source integrals of one step for the groups targeting edge mode ``f``:
    for a source ``a(u) e^{j rho u} e_row`` (``rho = sign * r``, ``a`` linear over
    the step ``h``) the step contribution is ``Phi0 a(0) + Phi1 (a(h) - a(0))``
    with ``Phi0 = int_0^h e^{M (h - u)} e^{j rho u} du e_row``, ``Phi1`` the same
    weighted by ``u / h`` and ``M = K + J`` (midpoint). With ``Z = M - j rho``:
    ``int_0^h e^{Z (h - u)} u^n du`` by its Taylor series for ``|Z h| <= 1`` and by the
    resolvent recursion ``I_n = Z^-1 (n I_{n-1} - h^n)`` otherwise; near a
    resonance (``Z`` nearly singular) from a 4x4 exponential (Van Loan).
    Returns ``Phi0, Phi1`` (n_xs, ng_max, 2), groups by their index within the
    segment.
    """
    n_seg = sub_off.shape[0] - 1
    ng_max = 0
    for s in range(n_seg):
        ng_max = max(ng_max, goff[s + 1] - goff[s])
    phi0 = np.zeros((xs.shape[0], ng_max, 2), dtype=np.complex128)
    phi1 = np.zeros((xs.shape[0], ng_max, 2), dtype=np.complex128)
    A = np.zeros((4, 4), dtype=np.complex128)
    for s in range(n_seg):
        for j in range(sub_off[s], sub_off[s + 1] - 1):
            h = xs[j + 1] - xs[j]
            M = K_seg[s] + 0.5 * (J[j] + J[j + 1])
            P = _expm_2x2(M * h)
            for g in range(goff[s], goff[s + 1]):
                if gt[g] != f:
                    continue
                rho = sign * gr[g]
                eh = np.exp(1j * rho * h)
                Zh = M * h
                Zh[0, 0] -= 1j * rho * h
                Zh[1, 1] -= 1j * rho * h
                tr = Zh[0, 0] + Zh[1, 1]
                det = Zh[0, 0] * Zh[1, 1] - Zh[0, 1] * Zh[1, 0]
                disc = np.sqrt(0.25 * tr * tr - det)
                lam = min(abs(0.5 * tr + disc), abs(0.5 * tr - disc))
                nrm = max(abs(Zh[0, 0]) + abs(Zh[1, 0]), abs(Zh[0, 1]) + abs(Zh[1, 1]))
                g_loc = g - goff[s]
                if nrm <= 1.0:
                    # I0 = h sum (Zh)^k / (k+1)!, I1 = h^2 sum (Zh)^k / (k+2)!, on e_row
                    t = np.zeros(2, dtype=np.complex128)
                    t[row] = 1.0
                    i0 = t / 1.0
                    i1 = t / 2.0
                    fac0, fac1 = 1.0, 2.0
                    for kk in range(1, 30):
                        t = Zh @ t
                        fac0 *= kk + 1.0
                        fac1 *= kk + 2.0
                        i0 = i0 + t / fac0
                        i1 = i1 + t / fac1
                        if np.abs(t).max() / fac0 < 1e-17:
                            break
                    for r in range(2):
                        phi0[j, g_loc, r] = eh * h * i0[r]
                        phi1[j, g_loc, r] = eh * h * i1[r]
                elif lam >= 0.25:
                    inv = np.empty((2, 2), dtype=np.complex128)
                    inv[0, 0], inv[1, 1] = Zh[1, 1] / det, Zh[0, 0] / det
                    inv[0, 1], inv[1, 0] = -Zh[0, 1] / det, -Zh[1, 0] / det
                    Em = P / eh  # e^{Z h}
                    # dimensionless: I0 / h = (Zh)^-1 (e^{Zh} - 1), I1 / h^2 = (Zh)^-1 (I0 / h - 1)
                    i0 = inv[:, row] * 0.0
                    for r in range(2):
                        i0[r] = (
                            inv[r, 0] * Em[0, row]
                            + inv[r, 1] * Em[1, row]
                            - inv[r, row]
                        )
                    i1 = inv @ i0
                    i1[0] -= inv[0, row]
                    i1[1] -= inv[1, row]
                    for r in range(2):
                        phi0[j, g_loc, r] = eh * h * i0[r]
                        phi1[j, g_loc, r] = eh * h * i1[r]
                else:
                    A[:, :] = 0.0
                    A[:2, :2] = M * h
                    A[row, 2] = h
                    A[2, 2] = 1j * rho * h
                    A[3, 3] = A[2, 2]
                    A[2, 3] = 1.0
                    E = _expm(A)
                    for r in range(2):
                        phi0[j, g_loc, r] = E[r, 2]
                        phi1[j, g_loc, r] = E[r, 3]
    return phi0, phi1


@nb.njit(cache=True)
def _edge_step_sources(
    qq,
    f,
    xs,
    sub_off,
    terms_f,
    terms_b,
    phi_f0,
    phi_f1,
    phi_b0,
    phi_b1,
    Q_fwd,
    Q_bwd,
    fidx_x,
    fidx_s,
    A_fwd,
    A_bwd,
    pe,
):
    """
    Step source contributions ``(sp, sm)`` of edge mode ``f`` on the node grid
    ``xs`` (= the internal grid ``x_int``): group amplitudes at the nodes (weak
    envelopes read there, pump products ``Q`` at the fine-grid indices
    ``fidx_x`` / ``fidx_s``), integrated over each step with the exact phases
    of :func:`_edge_phi` (``phi_*[qq]``).
    """
    n_modes = A_fwd.shape[0]
    n_seg = sub_off.shape[0] - 1
    n = xs.shape[0]
    sp = np.zeros(n, dtype=np.complex128)
    sm = np.zeros(n, dtype=np.complex128)
    for d in range(2):
        gt, gs, gr, goff, tg, tc, tq, toff, qid, qoff = terms_f if d == 0 else terms_b
        ph0 = phi_f0 if d == 0 else phi_b0
        ph1 = phi_f1 if d == 0 else phi_b1
        Qd = Q_fwd if d == 0 else Q_bwd
        for s in range(n_seg):
            lo, hi = sub_off[s], sub_off[s + 1]
            ng = goff[s + 1] - goff[s]
            amp = np.zeros((hi - lo, ng), dtype=np.complex128)
            kg = np.empty(ng, dtype=np.complex128)
            for j in range(lo, hi):
                js = n - 1 - j  # the same node on the mirrored grid
                fi = fidx_x[j] if d == 0 else fidx_s[js]
                for g in range(ng):
                    kg[g] = 0.0
                for h in range(toff[s], toff[s + 1]):
                    kg[tg[h]] += tc[h] * Qd[qid[qoff[s] + tq[h]], fi]
                # phase e^{j r xl}: xl from the segment start in the solve coordinate
                xl = xs[j] - xs[lo] if d == 0 else xs[hi - 1] - xs[j]
                for g in range(ng):
                    gg = goff[s] + g
                    if gt[gg] != f:
                        continue
                    src = gs[gg]
                    b = src % n_modes
                    if d == 0:
                        w = A_fwd[b, j] if src < 2 * n_modes else A_bwd[b, js]
                    else:
                        w = A_bwd[b, js] if src < 2 * n_modes else A_fwd[b, j]
                    if (src // n_modes) % 2 == 1:
                        w = np.conj(w)
                    amp[j - lo, g] = kg[g] * w * np.exp(1j * gr[gg] * xl)
            fac = 1.0 if d == 0 else -pe
            sgn = 1.0 if d == 0 else -1.0  # rho = sgn * r: the phase runs backward in x
            for j in range(lo, hi - 1):
                for g in range(ng):
                    a0 = amp[j - lo, g]
                    if a0 == 0.0 and amp[j + 1 - lo, g] == 0.0:
                        continue
                    # slow amplitude at the step end: the node value without the step's phase
                    rot = np.exp(-1j * sgn * gr[goff[s] + g] * (xs[j + 1] - xs[j]))
                    da = amp[j + 1 - lo, g] * rot - a0
                    sp[j] += fac * (ph0[qq, j, g, 0] * a0 + ph1[qq, j, g, 0] * da)
                    sm[j] += fac * (ph0[qq, j, g, 1] * a0 + ph1[qq, j, g, 1] * da)
    return sp, sm


@nb.njit(cache=True)
def _edge_bvp_solve_segmented(
    K_seg,
    xs,
    sub_off,
    S_plus,
    S_minus,
    J,
    cp_in,
    rho_in,
    cm_out,
    rho_out,
    t_j,
    tp_j,
    rhoL_j,
    rhoR_j,
    Phi_j,
):
    """
    Two-point solution of ``dc/dx = (K_s + J(x)) c + S`` across segments and junctions.

    Inside segment ``s`` the step from ``xs[j]`` is ``exp((K_s + J_mid) h_s)``,
    ``J_mid`` the mean of ``J`` (n, 2, 2) at its two ends, with trapezoidal
    sources (uniform sub-grid ``xs[sub_off[s]:sub_off[s+1]]``, both ends
    included); exact for ``J = 0``. The
    discrete Riccati sweep ``c-_j = R_j c+_j + Q_j`` is built from the output
    end, ``c-(L) = cm_out + rho_out c+(L)``, and carried across junction ``s``
    (between segments ``s-1`` and ``s``) by its scattering relations
    (``t_j``, ``tp_j``, ``rhoL_j``, ``rhoR_j`` of the mode, forward phase
    ``Phi_j[s]`` there); the forward pass starts from
    ``c+(0) = cp_in + rho_in c-(0)``. Returns ``(c_plus, c_minus)`` on ``xs``,
    with the left and right limits at each junction in the two segments.
    """
    P, R = _edge_bvp_prepare(
        K_seg, xs, sub_off, J, rho_out, t_j, tp_j, rhoL_j, rhoR_j, Phi_j
    )
    return _edge_bvp_apply(
        P,
        R,
        xs,
        sub_off,
        S_plus,
        S_minus,
        cp_in,
        rho_in,
        cm_out,
        t_j,
        tp_j,
        rhoR_j,
        Phi_j,
    )


@nb.njit(cache=True)
def _segment_rows(
    kappas_seg,
    relations_3wm,
    relations_4wm,
    base_3wm,
    base_4wm,
    prefac_seg,
    phi_plus_seg,
    phi_minus_seg,
    w3_nl,
    w4_nl,
    positions,
    n_cells,
    pw3_seg,
    pw4_seg,
    kappa_cutoff,
    m_lim_seg,
):
    """
    Kept rows and their coefficients for every segment, concatenated.

    ``m_lim_seg`` (n_seg, n_modes): harmonic limit of every mode per segment
    (see :func:`twpasolver.cmes.bloch_common._filter_wm_terms_bloch`).

    Returns ``r3, r4`` (rows), ``off3, off4`` (per-segment offsets),
    ``g3, g4`` (reciprocal vectors) and the coefficients of both solve
    directions ``c3f, c3b, c4f, c4b``.
    """
    n_seg = kappas_seg.shape[0]
    n_g = 2 * np.max(m_lim_seg) + 1
    max3 = len(relations_3wm) * 4 * n_g
    max4 = len(relations_4wm) * 8 * n_g
    r3 = np.empty((n_seg * max3, 5), dtype=np.int64)
    r4 = np.empty((n_seg * max4, 6), dtype=np.int64)
    g3 = np.empty(n_seg * max3, dtype=np.float64)
    g4 = np.empty(n_seg * max4, dtype=np.float64)
    c3f = np.empty(n_seg * max3, dtype=np.complex128)
    c3b = np.empty(n_seg * max3, dtype=np.complex128)
    c4f = np.empty(n_seg * max4, dtype=np.complex128)
    c4b = np.empty(n_seg * max4, dtype=np.complex128)
    off3 = np.zeros(n_seg + 1, dtype=np.int64)
    off4 = np.zeros(n_seg + 1, dtype=np.int64)
    for s in range(n_seg):
        nc = n_cells[s]
        k_s = np.ascontiguousarray(kappas_seg[s])
        a3, a4 = _filter_wm_terms_bloch(
            k_s,
            relations_3wm,
            relations_4wm,
            kappa_cutoff,
            nc,
            np.ascontiguousarray(m_lim_seg[s]),
        )
        # Sorted by reciprocal vector, for _rhs_rows.
        a3 = a3[np.argsort(a3[:, 4])]
        a4 = a4[np.argsort(a4[:, 5])]
        pp = np.ascontiguousarray(phi_plus_seg[s])
        pm = np.ascontiguousarray(phi_minus_seg[s])
        pf = np.ascontiguousarray(prefac_seg[s])
        w3s = np.ascontiguousarray(w3_nl[s])
        w4s = np.ascontiguousarray(w4_nl[s])
        ps = np.ascontiguousarray(positions[s])
        b3 = np.ascontiguousarray(base_3wm[s])
        b4 = np.ascontiguousarray(base_4wm[s])
        cf3 = _bloch_row_coeffs(a3, b3, pf, pp, pm, w3s, ps, nc, True)
        cb3 = _bloch_row_coeffs(a3, b3, pf, pp, pm, w3s, ps, nc, False)
        cf4 = _bloch_row_coeffs(a4, b4, pf, pp, pm, w4s, ps, nc, True)
        cb4 = _bloch_row_coeffs(a4, b4, pf, pp, pm, w4s, ps, nc, False)
        g_unit = 2.0 * np.pi / nc
        # Rows of switched-off processes are dropped: their exp factors may overflow.
        o = off3[s]
        for r in range(a3.shape[0]):
            w = pw3_seg[s, a3[r, 3]]
            if w == 0.0:
                continue
            r3[o] = a3[r]
            g3[o] = a3[r, 4] * g_unit
            c3f[o] = cf3[r] * w
            c3b[o] = cb3[r] * w
            o += 1
        off3[s + 1] = o
        o = off4[s]
        for r in range(a4.shape[0]):
            w = pw4_seg[s, a4[r, 4]]
            if w == 0.0:
                continue
            r4[o] = a4[r]
            g4[o] = a4[r, 5] * g_unit
            c4f[o] = cf4[r] * w
            c4b[o] = cb4[r] * w
            o += 1
        off4[s + 1] = o
    n3 = off3[n_seg]
    n4 = off4[n_seg]
    return (
        r3[:n3].copy(),
        r4[:n4].copy(),
        off3,
        off4,
        g3[:n3].copy(),
        g4[:n4].copy(),
        c3f[:n3].copy(),
        c3b[:n3].copy(),
        c4f[:n4].copy(),
        c4b[:n4].copy(),
    )


@nb.njit(inline="always")
def _sweep(
    I0,
    ctr_field,
    alphas_seg,
    kappas_seg,
    r3,
    r4,
    off3,
    off4,
    g3,
    g4,
    c3,
    c4,
    own_grid,
    ctr_grid,
    own_off,
    ctr_off,
    Phi_own,
    Phi_ctr,
    t_jn,
    rho_jn,
    backward,
    end,
    rk,
    edge_code,
    own_full,
    lin_own_seg,
    lin_ctr_seg,
    ctr_phase,
):
    """
    One sweep over all segments, the counter-propagating ``ctr_field`` frozen.

    Forward: own grid ``x_int`` with ``offsets``, junction coefficients
    ``t, rho_R``; backward: the mirrored coordinate ``s_int`` with
    ``n_int - offsets[::-1]``, junction coefficients ``t', rho_L``. ``p`` runs
    over the segments in the sweep direction, ``c = n_seg - 1 - p`` is the
    same segment in the counter direction. ``Phi_own[m, p]`` / ``Phi_ctr[m, c]``
    are the accumulated phases at segment starts, length ``n_seg + 1``.
    """
    n_modes = I0.shape[0]
    n_seg = own_off.shape[0] - 1
    n_int = own_grid.shape[0]
    A = np.empty((n_modes, n_int), dtype=np.complex128)
    y0 = I0.copy()
    for p in range(n_seg):
        c = n_seg - 1 - p
        s = c if backward else p  # physical segment
        a = own_off[p]
        b = own_off[p + 1]
        ca = ctr_off[c]
        cb = ctr_off[c + 1]
        if p > 0:
            # Forward, junction s at the left of s: A+_R = t A+_L + rho_R A-_R.
            # Backward, junction s + 1 at the right of s: A-_L = t' A-_R + rho_L A+_L.
            jn = s + 1 if backward else s
            for j in range(n_modes):
                A_ctr = ctr_field[j, cb - 1] * np.exp(1j * Phi_ctr[j, c + 1])
                y0[j] = t_jn[jn, j] * A[j, a - 1] + rho_jn[jn, j] * A_ctr * np.exp(
                    -1j * Phi_own[j, p]
                )
        phi0 = np.ascontiguousarray(Phi_own[:, p])
        ctr_phi0 = np.ascontiguousarray(Phi_ctr[:, c])
        seg_x = np.ascontiguousarray(own_grid[a:b])
        sol = rk45_solve(
            bloch_fb_segment_rhs_edge,
            (seg_x[0], seg_x[-1]),
            y0,
            args=(
                np.ascontiguousarray(alphas_seg[s]),
                np.ascontiguousarray(kappas_seg[s]),
                r3[off3[s] : off3[s + 1]],
                r4[off4[s] : off4[s + 1]],
                c3[off3[s] : off3[s + 1]],
                c4[off4[s] : off4[s + 1]],
                g3[off3[s] : off3[s + 1]],
                g4[off4[s] : off4[s + 1]],
                seg_x[0],
                phi0,
                np.ascontiguousarray(ctr_grid[ca:cb]),
                np.ascontiguousarray(ctr_field[:, ca:cb]),
                ctr_grid[ca],
                ctr_phi0,
                end,
                edge_code,
                seg_x,
                np.ascontiguousarray(own_full[:, a:b]),
                np.ascontiguousarray(lin_own_seg[s]),
                np.ascontiguousarray(lin_ctr_seg[s]),
                ctr_phase,
            ),
            atol=rk[0],
            rtol=rk[1],
            t_eval=seg_x,
            first_step=rk[2],
            max_steps_per_cell=rk[3],
        )
        A[:, a:b] = sol
    return A


# --------------------------------------------------------------------------- #
# Small-signal rows around fixed pumps
# --------------------------------------------------------------------------- #
#
# With small-signal rows every term driving a weak mode has one weak factor and
# pump factors otherwise. With the pumps fixed, a term of segment s reads, in the
# envelope frame (carriers divided out),
#     c e^{j Theta} e^{j r xl} Q(x) w,
# with xl the segment-local coordinate, w the weak envelope (own, counter or
# conjugated), r = G - kappa_t + sum(+-kappa) the residual phase, Theta the
# constant carrier phase at the segment start and Q the product of the pump
# envelopes of the term. The products Q of every pair of pump fields do not
# depend on the frequency point: they are tabulated once on the fine pump grid
# (:func:`_pump_products`). Per point, terms with the same target, weak factor
# and r form a group; terms of a group with the same Q are merged. An RHS
# evaluation is then one lookup per pump product in use, one product per term
# and one shared exponential and product per group.


def _pump_products(own, ctr, pumps):
    """
    Products of every pair of pump fields on the own fine grid, ``((4 P + 1)^2, n_f)``.

    Fields (slots): own, conj own, counter, conj counter of every pump (``ctr``
    is on the mirrored grid: reversed here), preceded by 1; row
    ``(s0 + 1) (4 P + 1) + s1 + 1`` is the product of slots ``s0, s1`` (-1: none).
    """
    c = ctr[pumps][:, ::-1]
    slots = np.concatenate(
        [np.ones((1, own.shape[1])), own[pumps], own[pumps].conj(), c, c.conj()]
    )
    return np.ascontiguousarray(
        (slots[:, None, :] * slots[None, :, :]).reshape(-1, own.shape[1])
    )


@nb.njit(cache=True)
def _add_linear_rows(
    rows,
    lo,
    hi,
    n_in,
    gs,
    coeffs,
    k,
    phi0,
    cphi0,
    Ls,
    pump_index,
    g_start,
    t_start,
    gt,
    gsrc,
    gr,
    ng,
    tg,
    tc,
    tq,
    nt,
):
    """Append rows ``lo:hi`` (``n_in`` inputs) of a segment as merged terms; returns ``ng, nt``."""
    n_modes = pump_index.shape[0]
    n_p = 0
    for b in range(n_modes):
        if pump_index[b] >= 0:
            n_p += 1
    for r in range(lo, hi):
        t = rows[r, 0]
        theta = -phi0[t]
        slope = gs[r] - k[t]
        weak = -1
        s0 = -1
        s1 = -1
        for q in range(1, n_in + 1):
            f = rows[r, q]
            b = f % n_modes
            kind = f // n_modes
            sg = -1.0 if kind % 2 == 1 else 1.0
            if kind < 2:
                theta += sg * phi0[b]
                slope += sg * k[b]
            else:
                theta += sg * (cphi0[b] + k[b] * Ls)
                slope -= sg * k[b]
            if pump_index[b] >= 0:
                slot = kind * n_p + pump_index[b]
                if s0 < 0:
                    s0 = slot
                else:
                    s1 = slot
            else:
                weak = f
        if weak < 0:
            continue  # no weak factor: not a small-signal row of a weak mode
        if s1 >= 0 and s1 < s0:
            s0, s1 = s1, s0
        pat = (s0 + 1) * (4 * n_p + 1) + s1 + 1
        g = -1
        for h in range(g_start, ng):
            if (
                gt[h] == t
                and gsrc[h] == weak
                and abs(gr[h] - slope) <= 1e-12 * (1.0 + abs(slope))
            ):
                g = h
                break
        if g < 0:
            g = ng
            gt[g] = t
            gsrc[g] = weak
            gr[g] = slope
            ng += 1
        c = coeffs[r] * np.exp(1j * theta)
        m = -1
        for h in range(t_start, nt):
            if tg[h] == g and tq[h] == pat:
                m = h
                break
        if m < 0:
            tg[nt] = g
            tq[nt] = pat
            tc[nt] = c
            nt += 1
        else:
            tc[m] += c
    return ng, nt


@nb.njit(cache=True)
def _linear_terms(
    r3,
    r4,
    off3,
    off4,
    g3,
    g4,
    c3,
    c4,
    kappas_seg,
    Phi_own,
    Phi_ctr,
    seg_bounds,
    pump_index,
    backward,
):
    """
    Merged small-signal terms of every segment for one solve direction.

    Returns per group the target ``gt``, the weak factor ``gsrc`` (field index
    as in :func:`_rhs_fields`) and the residual phase ``gr``, sorted by ``gr``
    within each segment (offsets ``goff``); per term its group (local to the
    segment) ``tg``, coefficient ``tc`` and slot ``tq`` in the segment's list of
    pump products ``qid`` (rows of :func:`_pump_products`), with offsets
    ``toff`` and ``qoff``.
    """
    n_seg = kappas_seg.shape[0]
    n_rows = r3.shape[0] + r4.shape[0]
    gt = np.empty(n_rows, dtype=np.int64)
    gsrc = np.empty(n_rows, dtype=np.int64)
    gr = np.empty(n_rows, dtype=np.float64)
    tg = np.empty(n_rows, dtype=np.int64)
    tc = np.empty(n_rows, dtype=np.complex128)
    tq = np.empty(n_rows, dtype=np.int64)
    qid = np.empty(n_rows, dtype=np.int64)
    goff = np.zeros(n_seg + 1, dtype=np.int64)
    toff = np.zeros(n_seg + 1, dtype=np.int64)
    qoff = np.zeros(n_seg + 1, dtype=np.int64)
    ng = 0
    nt = 0
    nq = 0
    for s in range(n_seg):
        p = n_seg - 1 - s if backward else s
        c = n_seg - 1 - p
        k = np.ascontiguousarray(kappas_seg[s])
        phi0 = np.ascontiguousarray(Phi_own[:, p])
        cphi0 = np.ascontiguousarray(Phi_ctr[:, c])
        Ls = seg_bounds[s + 1] - seg_bounds[s]
        g_start = ng
        t_start = nt
        ng, nt = _add_linear_rows(
            r3,
            off3[s],
            off3[s + 1],
            2,
            g3,
            c3,
            k,
            phi0,
            cphi0,
            Ls,
            pump_index,
            g_start,
            t_start,
            gt,
            gsrc,
            gr,
            ng,
            tg,
            tc,
            tq,
            nt,
        )
        ng, nt = _add_linear_rows(
            r4,
            off4[s],
            off4[s + 1],
            3,
            g4,
            c4,
            k,
            phi0,
            cphi0,
            Ls,
            pump_index,
            g_start,
            t_start,
            gt,
            gsrc,
            gr,
            ng,
            tg,
            tc,
            tq,
            nt,
        )
        # Groups sorted by residual phase (one exponential per value), local indices.
        order = np.argsort(gr[g_start:ng])
        new_of = np.empty(ng - g_start, dtype=np.int64)
        new_of[order] = np.arange(ng - g_start)
        gt[g_start:ng] = gt[g_start:ng][order]
        gsrc[g_start:ng] = gsrc[g_start:ng][order]
        gr[g_start:ng] = gr[g_start:ng][order]
        q_start = nq
        for h in range(t_start, nt):
            tg[h] = new_of[tg[h] - g_start]
            slot = -1
            for u in range(q_start, nq):
                if qid[u] == tq[h]:
                    slot = u - q_start
                    break
            if slot < 0:
                qid[nq] = tq[h]
                slot = nq - q_start
                nq += 1
            tq[h] = slot
        goff[s + 1] = ng
        toff[s + 1] = nt
        qoff[s + 1] = nq
    return (
        gt[:ng].copy(),
        gsrc[:ng].copy(),
        gr[:ng].copy(),
        goff,
        tg[:nt].copy(),
        tc[:nt].copy(),
        tq[:nt].copy(),
        toff,
        qid[:nq].copy(),
        qoff,
    )


@nb.njit(inline="always")
def _add_linear_terms(
    out, cur, ctr, ph, gt, gsrc, tg, tc, tq, qid, Q, k0, w0, w1, w2, w3, qv, kg
):
    """
    Add the terms of one segment (:func:`_linear_terms`) to ``out``: own and
    counter weak envelopes ``cur``, ``ctr``, group phases ``ph`` (``e^{j r xl}``),
    pump products ``Q`` at the stencil ``k0, w0..w3`` of the fine grid; ``qv``
    and ``kg`` are work buffers (at least as long as ``qid`` and ``gt``).
    """
    n = cur.shape[0]
    for u in range(qid.shape[0]):
        qv[u] = _stencil_value(Q, qid[u], k0, w0, w1, w2, w3)
    for g in range(gt.shape[0]):
        kg[g] = 0.0
    for h in range(tg.shape[0]):
        kg[tg[h]] += tc[h] * qv[tq[h]]
    for g in range(gt.shape[0]):
        src = gsrc[g]
        b = src % n
        w = cur[b] if src < 2 * n else ctr[b]
        if (src // n) % 2 == 1:
            w = np.conj(w)
        out[gt[g]] += kg[g] * ph[g] * w


@nb.njit(cache=True)
def bloch_fb_segment_rhs_linear(
    x,
    currents,
    alphas,
    x0,
    gt,
    gsrc,
    gr,
    tg,
    tc,
    tq,
    qid,
    Q,
    fz_x,
    fz_a,
    ctr_x,
    ctr_vals,
    end,
    edge_code,
    own_x,
    own_vals,
    lin_own,
    lin_ctr,
    ctr_phase,
):
    """
    Small-signal RHS around fixed pumps (code 3 in ``edge_code``, zero
    derivative), with the terms of :func:`_linear_terms` and the pump products
    ``Q`` on the fine grid (the segment is ``fz_x``, from index ``fz_a``).
    Edge codes 1 and 2 as in :func:`bloch_fb_segment_rhs_edge`.
    """
    n = len(currents)
    cur = currents.copy()
    any_frozen = False
    for i in range(n):
        if edge_code[i] == 1.0:
            any_frozen = True
    if any_frozen:
        i0, w0, w1, w2, w3 = _cubic_stencil(own_x, x)
        for i in range(n):
            if edge_code[i] == 1.0:
                cur[i] = _stencil_value(own_vals, i, i0, w0, w1, w2, w3)
    j0, v0, v1, v2, v3 = _cubic_stencil(ctr_x, end - x)
    ctr = np.zeros(n, dtype=np.complex128)
    for i in range(n):
        if edge_code[i] != 3.0:
            ctr[i] = _stencil_value(ctr_vals, i, j0, v0, v1, v2, v3)
    i0, w0, w1, w2, w3 = _cubic_stencil(fz_x, x)
    # Groups are sorted by r: one exponential per distinct value.
    ph = np.empty(gt.shape[0], dtype=np.complex128)
    r_prev = np.nan
    e = 1.0 + 0.0j
    for g in range(gt.shape[0]):
        if gr[g] != r_prev:
            r_prev = gr[g]
            e = np.exp(1j * r_prev * (x - x0))
        ph[g] = e
    out = np.zeros(n, dtype=np.complex128)
    _add_linear_terms(
        out,
        cur,
        ctr,
        ph,
        gt,
        gsrc,
        tg,
        tc,
        tq,
        qid,
        Q,
        fz_a + i0,
        w0,
        w1,
        w2,
        w3,
        np.empty(qid.shape[0], dtype=np.complex128),
        np.empty(gt.shape[0], dtype=np.complex128),
    )
    for i in range(n):
        if edge_code[i] == 1.0 or edge_code[i] == 3.0:
            out[i] = 0.0
        else:
            out[i] += alphas[i] * cur[i]
            if edge_code[i] == 2.0:
                out[i] += lin_own[i] * cur[i] + lin_ctr[i] * ctr_phase[i] * ctr[i]
    return out


@nb.njit(cache=True)
def _sweep_linear(
    I0,
    ctr_field,
    alphas_seg,
    terms,
    Q,
    fz_grid,
    fz_off,
    own_grid,
    ctr_grid,
    own_off,
    ctr_off,
    Phi_own,
    Phi_ctr,
    t_jn,
    rho_jn,
    backward,
    end,
    rk,
    edge_code,
    own_full,
    lin_own_seg,
    lin_ctr_seg,
    ctr_phase,
):
    """:func:`_sweep` with :func:`bloch_fb_segment_rhs_linear` (terms: :func:`_linear_terms`)."""
    gt, gsrc, gr, goff, tg, tc, tq, toff, qid, qoff = terms
    n_modes = I0.shape[0]
    n_seg = own_off.shape[0] - 1
    n_int = own_grid.shape[0]
    A = np.empty((n_modes, n_int), dtype=np.complex128)
    y0 = I0.copy()
    for p in range(n_seg):
        c = n_seg - 1 - p
        s = c if backward else p  # physical segment
        a = own_off[p]
        b = own_off[p + 1]
        ca = ctr_off[c]
        cb = ctr_off[c + 1]
        if p > 0:
            jn = s + 1 if backward else s
            for j in range(n_modes):
                A_ctr = ctr_field[j, cb - 1] * np.exp(1j * Phi_ctr[j, c + 1])
                y0[j] = t_jn[jn, j] * A[j, a - 1] + rho_jn[jn, j] * A_ctr * np.exp(
                    -1j * Phi_own[j, p]
                )
        seg_x = np.ascontiguousarray(own_grid[a:b])
        sol = rk45_solve(
            bloch_fb_segment_rhs_linear,
            (seg_x[0], seg_x[-1]),
            y0,
            args=(
                np.ascontiguousarray(alphas_seg[s]),
                seg_x[0],
                gt[goff[s] : goff[s + 1]],
                gsrc[goff[s] : goff[s + 1]],
                gr[goff[s] : goff[s + 1]],
                tg[toff[s] : toff[s + 1]],
                tc[toff[s] : toff[s + 1]],
                tq[toff[s] : toff[s + 1]],
                qid[qoff[s] : qoff[s + 1]],
                Q,
                fz_grid[fz_off[p] : fz_off[p + 1]],
                fz_off[p],
                np.ascontiguousarray(ctr_grid[ca:cb]),
                np.ascontiguousarray(ctr_field[:, ca:cb]),
                end,
                edge_code,
                seg_x,
                np.ascontiguousarray(own_full[:, a:b]),
                np.ascontiguousarray(lin_own_seg[s]),
                np.ascontiguousarray(lin_ctr_seg[s]),
                ctr_phase,
            ),
            atol=rk[0],
            rtol=rk[1],
            t_eval=seg_x,
            first_step=rk[2],
            max_steps_per_cell=rk[3],
        )
        A[:, a:b] = sol
    return A


@nb.njit(parallel=True, cache=True)
def _bloch_fb_solve_segmented(
    x_int,
    s_int,
    offsets,
    take,
    take_b,
    seg_bounds,
    y0_array_fwd,
    y0_array_bwd,
    gammas_seg,
    relations_3wm,
    relations_4wm,
    base_3wm,
    base_4wm,
    prefac_table,
    phi_plus_table,
    phi_minus_table,
    w3_nl,
    w4_nl,
    positions,
    n_cells,
    t_table,
    tp_table,
    rhoL_table,
    rhoR_table,
    Zp_in_table,
    Zm_in_table,
    Zp_out_table,
    Zm_out_table,
    passes,
    kappa_cutoff,
    m_lim_table,
    convergence_threshold,
    save_all_passes,
    anderson_depth,
    pw3_table,
    pw4_table,
    Ze_table,
    Zout_in_table,
    Zout_out_table,
    apcz_in_table,
    apcz_out_table,
    rk,
    edge_K_table,
    edge_mode_table,
    phase_table,
    frozen_mask,
    frozen_fwd,
    frozen_bwd,
    fz_x,
    fz_s,
    fz_off,
    Q_fwd,
    Q_bwd,
    pump_index,
    fidx_x,
    fidx_s,
    res_mask,
    u_seed,
):
    """
    Forward/backward Bloch CME solve for all frequency points (segmented).

    ``phase_table`` (n_freq, n_modes, n_seg + 1): :func:`segment_phases`.
    Modes with ``frozen_mask > 0`` (fixed pumps, ``pump_index`` their order) are
    not solved: their envelopes are ``frozen_fwd`` on ``x_int`` and
    ``frozen_bwd`` on ``s_int``, and the small-signal terms use their products
    ``Q_fwd`` / ``Q_bwd`` (:func:`_pump_products`) on the finer grids ``fz_x`` /
    ``fz_s`` (segment offsets ``fz_off``); ``fidx_x`` / ``fidx_s`` are the
    indices of the internal nodes on those grids.
    ``res_mask`` (n_modes,): the pumps, for the residual scale of the other modes
    (:func:`_weak_scales`). ``u_seed`` (n_modes, n_int), or empty: initial backward
    envelopes of the solved modes at every point (zeros otherwise).
    Also returns the internal envelopes of the first frequency point.
    """
    n_freq = gammas_seg.shape[0]
    n_seg = gammas_seg.shape[1]
    n_modes = gammas_seg.shape[2]
    n_int = x_int.shape[0]
    n_x = take.shape[0]
    end = seg_bounds[n_seg]
    offsets_b = n_int - offsets[::-1]  # segment offsets on the mirrored s_int
    fz_off_b = fz_x.shape[0] - fz_off[::-1]

    if save_all_passes:
        I_out = np.empty((2 * n_freq * passes, n_modes, n_x), dtype=np.complex128)
    else:
        I_out = np.empty((2 * n_freq, n_modes, n_x), dtype=np.complex128)
    converged_flags = np.zeros(n_freq, dtype=np.bool_)
    residuals = np.full(n_freq, np.inf)
    passes_used = np.zeros(n_freq, dtype=np.int64)
    A0_fwd = np.zeros((n_modes, n_int), dtype=np.complex128)
    A0_bwd = np.zeros((n_modes, n_int), dtype=np.complex128)

    for i in nb.prange(n_freq):  # pylint: disable=not-an-iterable
        alphas_seg = np.ascontiguousarray(gammas_seg[i].real)  # (n_seg, n_modes)
        kappas_seg = np.ascontiguousarray(gammas_seg[i].imag)

        # Accumulated phases at segment starts (length n_seg + 1); backward in
        # the mirrored coordinate, as segmented_phase.
        Phi_f_b = np.ascontiguousarray(phase_table[i])
        Phi_b_b = np.empty((n_modes, n_seg + 1), dtype=np.float64)
        for q in range(n_seg + 1):
            for j in range(n_modes):
                Phi_b_b[j, q] = Phi_f_b[j, n_seg] - Phi_f_b[j, n_seg - q]
        phase_end = np.empty(n_modes, dtype=np.complex128)
        for j in range(n_modes):
            phase_end[j] = np.exp(1j * Phi_f_b[j, n_seg])

        # End boundaries (first / last segment Bloch impedances).
        Ze_i = Ze_table[i]
        Zout_in = Zout_in_table[i]
        Zout_out = Zout_out_table[i]
        Zp0 = Zp_in_table[i]
        Zm0 = Zm_in_table[i]
        ZpL = Zp_out_table[i]
        ZmL = Zm_out_table[i]
        t_in = 2.0 * Ze_i / (apcz_in_table[i] * (Zp0 + Zout_in))
        rho_in = (Zm0 - Zout_in) / (Zp0 + Zout_in)
        t_out = 2.0 * Ze_i / (apcz_out_table[i] * (ZmL + Zout_out))
        rho_out = (ZpL - Zout_out) / (ZmL + Zout_out)

        t_j = np.ascontiguousarray(t_table[i])
        tp_j = np.ascontiguousarray(tp_table[i])
        rhoL_j = np.ascontiguousarray(rhoL_table[i])
        rhoR_j = np.ascontiguousarray(rhoR_table[i])

        r3, r4, off3, off4, g3, g4, c3f, c3b, c4f, c4b = _segment_rows(
            kappas_seg,
            relations_3wm,
            relations_4wm,
            base_3wm,
            base_4wm,
            prefac_table[i],
            phi_plus_table[i],
            phi_minus_table[i],
            w3_nl,
            w4_nl,
            positions,
            n_cells,
            pw3_table[i],
            pw4_table[i],
            kappa_cutoff,
            m_lim_table[i],
        )

        I_fwd = t_in * y0_array_fwd[i]
        I_bwd = np.zeros(n_modes, dtype=np.complex128)
        A_bwd_i = np.zeros((n_modes, n_int), dtype=np.complex128)

        # Edge-basis modes: predictor in the forward sweep (code 2), frozen in
        # the backward sweep (code 1), exact 2x2 solve across all segments and
        # junctions after both. Their attenuation is in K, not in the kernel.
        is_flag = edge_mode_table[i].copy()
        for j in range(n_modes):
            if frozen_mask[j] > 0.0:
                is_flag[j] = 0.0
        n_flag = 0
        for j in range(n_modes):
            if is_flag[j] > 0.0:
                n_flag += 1
        flag_idx = np.empty(n_flag, dtype=np.int64)
        code_fwd = np.zeros(n_modes, dtype=np.float64)
        code_bwd = np.zeros(n_modes, dtype=np.float64)
        lin_own_seg = np.zeros((n_seg, n_modes), dtype=np.complex128)
        lin_ctr_seg = np.zeros((n_seg, n_modes), dtype=np.complex128)
        alphas_run = alphas_seg.copy()
        q = 0
        for j in range(n_modes):
            if is_flag[j] > 0.0:
                flag_idx[q] = j
                code_fwd[j] = 2.0
                code_bwd[j] = 1.0
                for s in range(n_seg):
                    alphas_run[s, j] = 0.0
                    lin_own_seg[s, j] = edge_K_table[i, s, j, 0, 0]
                    lin_ctr_seg[s, j] = edge_K_table[i, s, j, 0, 1]
                q += 1
        linear = False
        for j in range(n_modes):
            if frozen_mask[j] > 0.0:
                linear = True
        if linear:
            # Fixed pumps: the edge solve integrates the source phases exactly
            # (_edge_phi), so its grid is the internal grid.
            sub_off = offsets.copy()
            xs_edge = x_int.copy()
        else:
            sub_off = np.zeros(n_seg + 1, dtype=np.int64)
            for s in range(n_seg):
                ln = seg_bounds[s + 1] - seg_bounds[s]
                k_max = 0.0
                for qe in range(n_flag):
                    k_max = max(k_max, np.abs(edge_K_table[i, s, flag_idx[qe]]).max())
                per_cell = max(EDGE_SUBSTEPS / n_cells[s], k_max / EDGE_BRAGG_STEP)
                sub_off[s + 1] = sub_off[s] + int(np.ceil(ln * per_cell)) + 1
            xs_edge = np.empty(sub_off[n_seg], dtype=np.float64)
            for s in range(n_seg):
                xs_edge[sub_off[s] : sub_off[s + 1]] = np.linspace(
                    seg_bounds[s], seg_bounds[s + 1], sub_off[s + 1] - sub_off[s]
                )
        own_bwd = np.zeros((n_modes, n_int), dtype=np.complex128)
        for j in range(n_modes):
            if frozen_mask[j] > 0.0:
                code_fwd[j] = 3.0
                code_bwd[j] = 3.0
                A_bwd_i[j] = frozen_bwd[j]
        if u_seed.shape[0] > 0:
            for j in range(n_modes):
                if frozen_mask[j] <= 0.0:
                    A_bwd_i[j] = u_seed[j]
                    I_fwd[j] += rho_in[j] * u_seed[j, n_int - 1] * phase_end[j]
        # Rows of the edge sources (S) and of their Jacobian (J); fixed over the passes.
        src3 = _edge_rows(r3, off3, c3f, c3b, g3, is_flag, n_modes, False)
        src4 = _edge_rows(r4, off4, c4f, c4b, g4, is_flag, n_modes, False)
        lin3 = _edge_rows(r3, off3, c3f, c3b, g3, is_flag, n_modes, True)
        lin4 = _edge_rows(r4, off4, c4f, c4b, g4, is_flag, n_modes, True)
        # Fixed pumps: merged small-signal groups with tabulated pump coefficients.
        # (no rows, so empty groups, without fixed pumps)
        o3 = np.minimum(off3, r3.shape[0] if linear else 0)
        o4 = np.minimum(off4, r4.shape[0] if linear else 0)
        terms_f = _linear_terms(
            r3,
            r4,
            o3,
            o4,
            g3,
            g4,
            c3f,
            c4f,
            kappas_seg,
            Phi_f_b,
            Phi_b_b,
            seg_bounds,
            pump_index,
            False,
        )
        terms_b = _linear_terms(
            r3,
            r4,
            o3,
            o4,
            g3,
            g4,
            c3b,
            c4b,
            kappas_seg,
            Phi_b_b,
            Phi_f_b,
            seg_bounds,
            pump_index,
            True,
        )
        # The same for the sources of the edge modes.
        e3 = np.minimum(src3[1], src3[0].shape[0] if linear else 0)
        e4 = np.minimum(src4[1], src4[0].shape[0] if linear else 0)
        edge_tf = _linear_terms(
            src3[0],
            src4[0],
            e3,
            e4,
            src3[4],
            src4[4],
            src3[2],
            src4[2],
            kappas_seg,
            Phi_f_b,
            Phi_b_b,
            seg_bounds,
            pump_index,
            False,
        )
        edge_tb = _linear_terms(
            src3[0],
            src4[0],
            e3,
            e4,
            src3[4],
            src4[4],
            src3[3],
            src4[3],
            kappas_seg,
            Phi_b_b,
            Phi_f_b,
            seg_bounds,
            pump_index,
            True,
        )

        converged = False
        depth = anderson_depth
        dG = np.zeros((depth, n_modes, n_int), dtype=np.complex128)
        dF = np.zeros((depth, n_modes, n_int), dtype=np.complex128)
        g_last = np.zeros((n_modes, n_int), dtype=np.complex128)
        f_last = np.zeros((n_modes, n_int), dtype=np.complex128)
        n_hist = 0
        head = 0
        have_last = False
        res_last = np.inf
        scale_floor = 10.0 * rk[0]

        A_fwd_x = np.empty((n_modes, n_x), dtype=np.complex128)
        A_bwd_x = np.empty((n_modes, n_x), dtype=np.complex128)

        # With fixed pumps, J and the edge propagators depend on the pumps only:
        # computed on the first pass and kept.
        edge_cached = False
        P_e = np.empty((n_flag, xs_edge.shape[0], 2, 2), dtype=np.complex128)
        R_e = np.empty((n_flag, xs_edge.shape[0]), dtype=np.complex128)
        J_e = np.zeros((n_flag, xs_edge.shape[0], 2, 2), dtype=np.complex128)
        S_p = np.zeros((n_flag, xs_edge.shape[0]), dtype=np.complex128)
        S_m = np.zeros((n_flag, xs_edge.shape[0]), dtype=np.complex128)
        ngf = 0
        ngb = 0
        for s in range(n_seg):
            ngf = max(ngf, edge_tf[3][s + 1] - edge_tf[3][s])
            ngb = max(ngb, edge_tb[3][s + 1] - edge_tb[3][s])
        phf0 = np.zeros((n_flag, xs_edge.shape[0], ngf, 2), dtype=np.complex128)
        phf1 = np.zeros((n_flag, xs_edge.shape[0], ngf, 2), dtype=np.complex128)
        phb0 = np.zeros((n_flag, xs_edge.shape[0], ngb, 2), dtype=np.complex128)
        phb1 = np.zeros((n_flag, xs_edge.shape[0], ngb, 2), dtype=np.complex128)
        u_k = A_bwd_i
        for k in range(passes):
            for qq in range(n_flag):
                own_bwd[flag_idx[qq]] = u_k[flag_idx[qq]]
            if linear:
                A_fwd_i = _sweep_linear(
                    I_fwd,
                    u_k,
                    alphas_run,
                    terms_f,
                    Q_fwd,
                    fz_x,
                    fz_off,
                    x_int,
                    s_int,
                    offsets,
                    offsets_b,
                    Phi_f_b,
                    Phi_b_b,
                    t_j,
                    rhoR_j,
                    False,
                    end,
                    rk,
                    code_fwd,
                    own_bwd,
                    lin_own_seg,
                    lin_ctr_seg,
                    phase_end,
                )
            else:
                A_fwd_i = _sweep(
                    I_fwd,
                    u_k,
                    alphas_run,
                    kappas_seg,
                    r3,
                    r4,
                    off3,
                    off4,
                    g3,
                    g4,
                    c3f,
                    c4f,
                    x_int,
                    s_int,
                    offsets,
                    offsets_b,
                    Phi_f_b,
                    Phi_b_b,
                    t_j,
                    rhoR_j,
                    False,
                    end,
                    rk,
                    code_fwd,
                    own_bwd,
                    lin_own_seg,
                    lin_ctr_seg,
                    phase_end,
                )
            for j in range(n_modes):
                if frozen_mask[j] > 0.0:
                    A_fwd_i[j] = frozen_fwd[j]

            for j in range(n_modes):
                I_bwd[j] = (
                    -t_out[j] * y0_array_bwd[i, j]
                    + rho_out[j] * A_fwd_i[j, n_int - 1] * phase_end[j]
                )

            if linear:
                A_bwd_i = _sweep_linear(
                    I_bwd,
                    A_fwd_i,
                    alphas_run,
                    terms_b,
                    Q_bwd,
                    fz_s,
                    fz_off_b,
                    s_int,
                    x_int,
                    offsets_b,
                    offsets,
                    Phi_b_b,
                    Phi_f_b,
                    tp_j,
                    rhoL_j,
                    True,
                    end,
                    rk,
                    code_bwd,
                    own_bwd,
                    lin_own_seg,
                    lin_ctr_seg,
                    phase_end,
                )
            else:
                A_bwd_i = _sweep(
                    I_bwd,
                    A_fwd_i,
                    alphas_run,
                    kappas_seg,
                    r3,
                    r4,
                    off3,
                    off4,
                    g3,
                    g4,
                    c3b,
                    c4b,
                    s_int,
                    x_int,
                    offsets_b,
                    offsets,
                    Phi_b_b,
                    Phi_f_b,
                    tp_j,
                    rhoL_j,
                    True,
                    end,
                    rk,
                    code_bwd,
                    own_bwd,
                    lin_own_seg,
                    lin_ctr_seg,
                    phase_end,
                )

            for qq in range(n_flag):
                A_bwd_i[flag_idx[qq]] = own_bwd[flag_idx[qq]]
            for j in range(n_modes):
                if frozen_mask[j] > 0.0:
                    A_bwd_i[j] = frozen_bwd[j]
            if n_flag > 0:
                if not edge_cached:
                    S_p, S_m, J_e = _edge_sources_segmented(
                        xs_edge,
                        sub_off,
                        flag_idx,
                        kappas_seg,
                        src3,
                        src4,
                        lin3,
                        lin4,
                        x_int,
                        s_int,
                        offsets,
                        Phi_f_b,
                        Phi_b_b,
                        A_fwd_i,
                        A_bwd_i,
                        end,
                        phase_end,
                    )
                for qq in range(n_flag):
                    f = flag_idx[qq]
                    pe = phase_end[f]
                    K_f = np.ascontiguousarray(edge_K_table[i, :, f])
                    if not edge_cached:
                        P_e[qq], R_e[qq] = _edge_bvp_prepare(
                            K_f,
                            xs_edge,
                            sub_off,
                            np.ascontiguousarray(J_e[qq]),
                            rho_out[f] * pe * pe,
                            np.ascontiguousarray(t_j[:, f]),
                            np.ascontiguousarray(tp_j[:, f]),
                            np.ascontiguousarray(rhoL_j[:, f]),
                            np.ascontiguousarray(rhoR_j[:, f]),
                            np.ascontiguousarray(Phi_f_b[f]),
                        )
                        if linear:
                            Jq = np.ascontiguousarray(J_e[qq])
                            phf0[qq], phf1[qq] = _edge_phi(
                                K_f,
                                Jq,
                                xs_edge,
                                sub_off,
                                edge_tf[0],
                                edge_tf[2],
                                edge_tf[3],
                                f,
                                0,
                                1.0,
                            )
                            phb0[qq], phb1[qq] = _edge_phi(
                                K_f,
                                Jq,
                                xs_edge,
                                sub_off,
                                edge_tb[0],
                                edge_tb[2],
                                edge_tb[3],
                                f,
                                1,
                                -1.0,
                            )
                    if linear:
                        sp, sm = _edge_step_sources(
                            qq,
                            f,
                            xs_edge,
                            sub_off,
                            edge_tf,
                            edge_tb,
                            phf0,
                            phf1,
                            phb0,
                            phb1,
                            Q_fwd,
                            Q_bwd,
                            fidx_x,
                            fidx_s,
                            A_fwd_i,
                            A_bwd_i,
                            pe,
                        )
                        c_p, c_m = _edge_bvp_sweep(
                            P_e[qq],
                            R_e[qq],
                            sp,
                            sm,
                            sub_off,
                            t_in[f] * y0_array_fwd[i, f],
                            rho_in[f],
                            -t_out[f] * y0_array_bwd[i, f] * pe,
                            np.ascontiguousarray(t_j[:, f]),
                            np.ascontiguousarray(tp_j[:, f]),
                            np.ascontiguousarray(rhoR_j[:, f]),
                            np.ascontiguousarray(Phi_f_b[f]),
                        )
                    else:
                        c_p, c_m = _edge_bvp_apply(
                            P_e[qq],
                            R_e[qq],
                            xs_edge,
                            sub_off,
                            np.ascontiguousarray(S_p[qq]),
                            np.ascontiguousarray(S_m[qq]),
                            t_in[f] * y0_array_fwd[i, f],
                            rho_in[f],
                            -t_out[f] * y0_array_bwd[i, f] * pe,
                            np.ascontiguousarray(t_j[:, f]),
                            np.ascontiguousarray(tp_j[:, f]),
                            np.ascontiguousarray(rhoR_j[:, f]),
                            np.ascontiguousarray(Phi_f_b[f]),
                        )
                    # Back to the internal grids, segment by segment (left and
                    # right limits at the junctions): c+ on x, B(s) = c-(L-s)/pe.
                    for sg in range(n_seg):
                        lo = sub_off[sg]
                        hi = sub_off[sg + 1]
                        xg = xs_edge[lo:hi]
                        cpr = np.ascontiguousarray(c_p[lo:hi].real)
                        cpi = np.ascontiguousarray(c_p[lo:hi].imag)
                        cmr = np.ascontiguousarray(c_m[lo:hi].real)
                        cmi = np.ascontiguousarray(c_m[lo:hi].imag)
                        for t in range(offsets[sg], offsets[sg + 1]):
                            xv = x_int[t]
                            A_fwd_i[f, t] = np.interp(xv, xg, cpr) + 1j * np.interp(
                                xv, xg, cpi
                            )
                        for t in range(n_int - offsets[sg + 1], n_int - offsets[sg]):
                            xm = end - s_int[t]
                            A_bwd_i[f, t] = (
                                np.interp(xm, xg, cmr) + 1j * np.interp(xm, xg, cmi)
                            ) / pe
                edge_cached = linear

            # Map to the output grid for storage.
            for j in range(n_modes):
                for kx in range(n_x):
                    A_fwd_x[j, kx] = A_fwd_i[j, take[kx]]
                    A_bwd_x[j, kx] = A_bwd_i[j, take_b[kx]]

            f_k = A_bwd_i - u_k
            scales = _mode_scales(A_bwd_i, scale_floor) + _mode_scales(A_fwd_i, 0.0)
            res = _relative_residual(
                f_k, _weak_scales(scales, res_mask, y0_array_fwd[i], y0_array_bwd[i])
            )
            residuals[i] = res
            # A blown-up (NaN/inf) iterate never recovers: stop without
            # flagging convergence, so the caller reports the point.
            blown_up = not np.isfinite(res)
            if not blown_up and k > 0 and res < convergence_threshold:
                converged = True
            if not converged and not blown_up:
                if res > 10.0 * res_last:
                    n_hist = 0
                    have_last = False
                if have_last:
                    dG[head] = A_bwd_i - g_last
                    dF[head] = f_k - f_last
                    head = (head + 1) % depth
                    if n_hist < depth:
                        n_hist += 1
                g_last[:, :] = A_bwd_i
                f_last[:, :] = f_k
                have_last = True
                res_last = res
                if n_hist > 0:
                    u_next = _anderson_mix(
                        A_bwd_i, f_k, dG, dF, n_hist, head, depth, scales
                    )
                else:
                    u_next = A_bwd_i.copy()
            else:
                u_next = A_bwd_i.copy()

            for j in range(n_modes):
                I_fwd[j] = (
                    t_in[j] * y0_array_fwd[i, j]
                    + rho_in[j] * u_next[j, n_int - 1] * phase_end[j]
                )

            id_add_fwd = 0
            id_add_bwd = n_freq
            if save_all_passes:
                id_add_fwd = k * n_freq
                id_add_bwd = k * n_freq + n_freq * passes
            I_out[i + id_add_fwd] = A_fwd_x
            I_out[i + id_add_bwd] = A_bwd_x

            u_k = np.ascontiguousarray(u_next)
            passes_used[i] = k + 1

            if converged or blown_up or k == passes - 1:
                if i == 0:
                    A0_fwd[:, :] = A_fwd_i
                    A0_bwd[:, :] = A_bwd_i
            if converged or blown_up:
                converged_flags[i] = converged
                if save_all_passes:
                    for kk in range(k + 1, passes):
                        I_out[i + kk * n_freq] = A_fwd_x
                        I_out[i + kk * n_freq + n_freq * passes] = A_bwd_x
                break

    return I_out, converged_flags, residuals, passes_used, A0_fwd, A0_bwd


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def bloch_fb_segmented_cmes_solve(
    x_array: FloatArray,
    seg_bounds: FloatArray,
    y0_array_fwd: ComplexArray,
    y0_array_bwd: ComplexArray,
    gammas_seg: ComplexArray,
    relations_3wm: np.ndarray,
    relations_4wm: np.ndarray,
    base_3wm: ComplexArray,
    base_4wm: ComplexArray,
    prefac: ComplexArray,
    phi_plus: ComplexArray,
    phi_minus: ComplexArray,
    w3_nl: FloatArray,
    w4_nl: FloatArray,
    positions: FloatArray,
    n_cells: np.ndarray,
    Zb_plus: ComplexArray,
    Zb_minus: ComplexArray,
    passes: int = _DEFAULTS.passes,
    kappa_cutoff: float = _DEFAULTS.kappa_cutoff,
    m_max: int | np.ndarray = BLOCH_M_MAX_AUTO_BASE,
    convergence_threshold: float = _DEFAULTS.convergence_threshold,
    save_all_passes: bool = _DEFAULTS.save_all_passes,
    anderson_depth: int = _DEFAULTS.anderson_depth,
    process_weights_3wm: FloatArray | None = None,
    process_weights_4wm: FloatArray | None = None,
    Ze: float | ComplexArray = 50.0,
    Zout_in: ComplexArray | None = None,
    Zout_out: ComplexArray | None = None,
    abcd_in: ComplexArray | None = None,
    abcd_out: ComplexArray | None = None,
    rk_config: RKSolverConfig | None = None,
    edge_K: ComplexArray | None = None,
    edge_mode: np.ndarray | None = None,
    frozen: np.ndarray | None = None,
    diagnostics: dict | None = None,
    pump_mask: np.ndarray | None = None,
    warm_pump: bool = False,
) -> dict[str, np.ndarray]:
    """
    Solve the forward/backward Bloch CMEs of a segmented device.

    Parameters
    ----------
    x_array : (n_x,) float
        Output grid on ``[0, L]``; must be symmetric under ``x -> L - x``
        (e.g. ``linspace(0, L, n)``).
    seg_bounds : (n_seg + 1,) float
        Segment boundaries in unit cells, ``seg_bounds[-1] = L``. Every
        segment must hold a whole number of its own supercells.
    gammas_seg : (n_freq, n_seg, n_modes) complex
        Kernel propagation constants (``-alpha - j k``) of every segment.
    base_3wm, base_4wm : (n_seg, n_rel)
        RWA coefficient ``1/(4 prod mu!)`` of every relation.
    prefac : (n_freq, n_seg, n_modes)
        ``-j omega / W`` of every segment.
    phi_plus, phi_minus : (n_freq, n_seg, n_modes, n_nl)
        Intracell flux profiles (padded with zeros to the largest ``n_nl``).
    w3_nl, w4_nl, positions : (n_seg, n_nl)
        3WM and 4WM weights of the nonlinear elements (0 for padding) and their
        positions inside the segment's supercell (unit cells).
    n_cells : (n_seg,) int
        Unit cells per supercell of every segment.
    Zb_plus, Zb_minus : (n_freq, n_seg, n_modes)
        Bloch impedances of every segment; consecutive segments define the
        junction coefficients (:func:`junction_coefficients`), the first and
        last ones the end boundaries.
    process_weights_3wm, process_weights_4wm : (n_freq, n_seg, n_rel), optional
        Real factors of every relation row per segment; default 1.
    edge_K : (n_freq, n_seg, n_modes, 2, 2) complex, optional
        Per-unit-cell linear generator of ``(c+, c-)`` of every edge mode in
        every segment: the fixed-basis ``K`` where the mode is flagged,
        ``diag(-alpha, alpha)`` in its native segments.
    edge_mode : (n_freq, n_modes) bool, optional
        Modes solved exactly across the line (flagged in at least one
        segment). Their tables, ``prefac`` and kernel gammas must already be
        the edge-basis ones where flagged. Default: none.
    rk_config : RKSolverConfig, optional
        Settings of the RK45 integrator (default ``RKSolverConfig()``).
    m_max : int or (n_freq, n_seg, n_modes) int array
        Harmonic limit, global or per frequency, segment and mode (a process
        uses the largest limit among its modes). Default: the base limit of
        ``m_max='auto'``, which the analysis layer resolves per mode.
    passes, kappa_cutoff, convergence_threshold, save_all_passes, anderson_depth
        As in :class:`BlochSolverConfig`, whose defaults they take.
    frozen : (n_modes,) bool, optional
        Modes that do not depend on the other modes nor on the frequency point
        (the pumps of a small-signal problem, whose rows have pump factors
        only). They are solved once, on the first point to
        ``min(convergence_threshold, 1e-4)``, and kept fixed on every point.
    diagnostics : dict, optional
        If given, filled with ``converged`` and ``residuals`` (n_freq,).
    pump_mask : (n_modes,) bool, optional
        The pumps (order 0 in the signal): with them, the other undriven modes are
        converged to a fraction of the largest of them (:func:`_weak_scales`).
    warm_pump : bool
        Without frozen modes: solve the pumps alone once and start every point from
        them (an initial guess only).

    Returns
    -------
    dict
        ``I_fwd``, ``I_bwd`` : (n_saved, n_freq, n_modes, n_x)
            Forward and backward mode currents (with the propagation phase) on
            ``x_array``; ``n_saved`` is ``passes`` with ``save_all_passes``, else 1.
        ``a_in``, ``a_out`` : (n_freq, n_modes)
            Currents incident from the external lines at x=0 and x=L.
        ``b_in``, ``b_out`` : (n_saved, n_freq, n_modes)
            Currents going out into the external lines at x=0 and x=L: the
            transmitted device wave plus the prompt reflection of the incident one.
    """
    # Integrate in units of the largest input: the RK tolerances are relative to it.
    amp = input_scale(y0_array_fwd, y0_array_bwd)
    y0_array_fwd = np.asarray(y0_array_fwd) / amp
    y0_array_bwd = np.asarray(y0_array_bwd) / amp
    base_3wm = np.asarray(base_3wm) * amp
    base_4wm = np.asarray(base_4wm) * amp**2
    gammas_seg = np.asarray(gammas_seg, dtype=np.complex128)
    if gammas_seg.ndim != 3:
        raise ValueError("gammas_seg must have shape (n_freq, n_seg, n_modes).")
    n_freq, n_seg, n_modes = gammas_seg.shape
    seg_bounds = np.asarray(seg_bounds, dtype=np.float64)
    x_array = np.asarray(x_array, dtype=np.float64)
    if len(seg_bounds) != n_seg + 1:
        raise ValueError("seg_bounds must have n_seg + 1 entries.")
    if not np.isclose(x_array[0], 0.0) or not np.isclose(x_array[-1], seg_bounds[-1]):
        raise ValueError("x_array must span [0, seg_bounds[-1]].")
    if not np.allclose(x_array, seg_bounds[-1] - x_array[::-1]):
        raise ValueError("x_array must be symmetric under x -> L - x.")
    n_cells = np.asarray(n_cells, dtype=np.int64)
    lengths = np.diff(seg_bounds)
    if np.any(np.abs(lengths / n_cells - np.round(lengths / n_cells)) > 1e-9):
        raise ValueError("Every segment must hold a whole number of its supercells.")

    x_int, offsets, take = build_segment_grid(x_array, seg_bounds)
    s_int = seg_bounds[-1] - x_int[::-1]
    # Backward envelopes live on the mirrored internal grid, which is the
    # internal grid of the mirrored device (x_array is symmetric).
    s_int_chk, _, take_b = build_segment_grid(
        x_array, seg_bounds[-1] - seg_bounds[::-1]
    )
    if not np.allclose(s_int_chk, s_int):
        raise ValueError("Internal grid construction is not mirror-consistent.")

    Zp = np.asarray(Zb_plus, dtype=np.complex128)
    Zm = np.asarray(Zb_minus, dtype=np.complex128)
    t, tp, rho_L, rho_R = junction_coefficients(Zp, Zm)

    def _table(val, default):
        if val is None:
            return default
        if np.ndim(val) == 0:
            return np.full((n_freq, n_modes), complex(val), dtype=np.complex128)
        arr = np.asarray(val, dtype=np.complex128)
        if arr.shape != (n_freq, n_modes):
            raise ValueError(
                f"Boundary table must have shape {(n_freq, n_modes)}, got {arr.shape}."
            )
        return arr

    Ze_table = _table(Ze, None)
    Zout_in_table = _table(Zout_in, Ze_table)
    Zout_out_table = _table(Zout_out, Ze_table)

    def _apcz_tof(abcd):
        if abcd is None:
            ones = np.ones((n_freq, n_modes), dtype=np.complex128)
            return ones, ones.copy()
        tab = np.asarray(abcd, dtype=np.complex128)
        A, B, C, D = (tab[..., k] for k in range(4))
        apcz = A + C * Ze_table
        return apcz, (A * D - B * C) / apcz

    apcz_in, tof_in = _apcz_tof(abcd_in)
    apcz_out, tof_out = _apcz_tof(abcd_out)

    def _weights(val, n_rel):
        if val is None:
            return np.ones((n_freq, n_seg, n_rel), dtype=np.float64)
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape != (n_freq, n_seg, n_rel):
            raise ValueError(
                f"Process weights must have shape {(n_freq, n_seg, n_rel)}, "
                f"got {arr.shape}."
            )
        return arr

    pw3 = _weights(process_weights_3wm, len(relations_3wm))
    pw4 = _weights(process_weights_4wm, len(relations_4wm))
    if anderson_depth < 1:
        raise ValueError(f"anderson_depth must be >= 1, got {anderson_depth}.")

    edge_mode_f: np.ndarray
    if edge_mode is None:
        edge_mode_f = np.zeros((n_freq, n_modes), dtype=np.float64)
    else:
        edge_mode_f = np.asarray(edge_mode, dtype=np.float64)
    if edge_K is None:
        edge_K = np.zeros((n_freq, n_seg, n_modes, 2, 2), dtype=np.complex128)

    kappas_mf = np.transpose(gammas_seg.imag, (0, 2, 1))  # (n_freq, n_modes, n_seg)
    phase_table = segment_phases(kappas_mf, seg_bounds)

    def c(a, dtype=None):
        # Writable and contiguous: Numba types read-only (broadcast) arrays
        # differently, and each extra signature is a full kernel compile.
        return np.require(a, dtype, ["C", "W"])

    m_max_table = np.broadcast_to(
        np.asarray(m_max, dtype=np.int64), (n_freq, n_seg, n_modes)
    )
    grid = (x_int, s_int, offsets, take, take_b)

    all3 = np.ones(len(relations_3wm), dtype=bool)
    all4 = np.ones(len(relations_4wm), dtype=bool)

    def run(
        sl,
        threshold,
        g,
        mask,
        f_fwd,
        f_bwd,
        fz,
        k3=all3,
        k4=all4,
        y0=(y0_array_fwd, y0_array_bwd),
        edge=edge_mode_f,
        rm=None,
        u=np.zeros((0, 0), dtype=np.complex128),
    ):
        # One point per chunk: the cost per point varies with the passes it needs.
        with nb.parallel_chunksize(1):
            return _bloch_fb_solve_segmented(
                *(c(a) for a in g),
                c(seg_bounds),
                c(y0[0][sl], dtype=np.complex128),
                c(y0[1][sl], dtype=np.complex128),
                c(gammas_seg[sl]),
                c(np.asarray(relations_3wm)[k3], dtype=np.int64),
                c(np.asarray(relations_4wm)[k4], dtype=np.int64),
                c(base_3wm[:, k3], dtype=np.complex128),
                c(base_4wm[:, k4], dtype=np.complex128),
                c(np.asarray(prefac)[sl], dtype=np.complex128),
                c(np.asarray(phi_plus)[sl], dtype=np.complex128),
                c(np.asarray(phi_minus)[sl], dtype=np.complex128),
                c(w3_nl, dtype=np.float64),
                c(w4_nl, dtype=np.float64),
                c(positions, dtype=np.float64),
                c(n_cells),
                c(t[sl]),
                c(tp[sl]),
                c(rho_L[sl]),
                c(rho_R[sl]),
                c(Zp[sl, 0, :]),
                c(Zm[sl, 0, :]),
                c(Zp[sl, -1, :]),
                c(Zm[sl, -1, :]),
                int(passes),
                float(kappa_cutoff),
                c(m_max_table[sl]),
                float(threshold),
                bool(save_all_passes),
                int(anderson_depth),
                c(pw3[sl][..., k3]),
                c(pw4[sl][..., k4]),
                c(Ze_table[sl]),
                c(Zout_in_table[sl]),
                c(Zout_out_table[sl]),
                c(apcz_in[sl]),
                c(apcz_out[sl]),
                (
                    rk_config if rk_config is not None else RKSolverConfig()
                ).kernel_args(),
                c(np.asarray(edge_K)[sl], dtype=np.complex128),
                c(edge[sl]),
                c(phase_table[sl]),
                c(mask),
                c(f_fwd),
                c(f_bwd),
                *(c(a) for a in fz),
                c(mask if rm is None else rm, dtype=np.float64),
                c(u, dtype=np.complex128),
            )

    def no_fields(g):
        zero = np.zeros((n_modes, len(g[0])), dtype=np.complex128)
        no_q = np.zeros((1, 1), dtype=np.complex128)
        no_i = np.zeros(len(x_int), dtype=np.int64)
        return (
            zero,
            zero,
            (
                g[0],
                g[1],
                g[2],
                no_q,
                no_q,
                np.full(n_modes, -1, dtype=np.int64),
                no_i,
                no_i,
            ),
        )

    mask: np.ndarray = np.zeros(n_modes)
    f_fwd, f_bwd, fz = no_fields(grid)
    if frozen is not None and np.any(frozen) and n_freq > 1:
        # The frozen modes do not depend on the point: solve them once, tightly,
        # on a finer grid (the right-hand sides interpolate them; the coarse
        # output grid costs ~0.3 dB on Macklin).
        L = seg_bounds[-1]
        # A refinement of x_array, so the resampling onto the coarse grid is exact at its points.
        r = max(1, int(np.ceil(L / (len(x_array) - 1) / FROZEN_SPACING)))
        x_fine = np.linspace(0, L, (len(x_array) - 1) * r + 1)
        xf, offf, takef = build_segment_grid(x_fine, seg_bounds)
        sf = L - xf[::-1]
        _, _, takef_b = build_segment_grid(x_fine, L - seg_bounds[::-1])
        fine = (xf, sf, offf, takef, takef_b)
        thr = min(convergence_threshold, 1e-4)
        frozen = np.asarray(frozen, dtype=bool)
        p3 = frozen[np.asarray(relations_3wm, dtype=np.int64).reshape(-1, 3)[:, 0]]
        p4 = frozen[np.asarray(relations_4wm, dtype=np.int64).reshape(-1, 4)[:, 0]]
        # The frozen modes alone: their rows (frozen factors only) and inputs; the
        # other modes stay at zero, without rows or edge solves.
        pumps_only = tuple(np.where(frozen, y, 0) for y in (y0_array_fwd, y0_array_bwd))
        z_fwd, z_bwd, z_fz = no_fields(fine)
        out0 = run(
            slice(0, 1),
            thr,
            fine,
            mask,
            z_fwd,
            z_bwd,
            z_fz,
            p3,
            p4,
            pumps_only,
            edge_mode_f * frozen,
        )
        if not out0[1][0]:
            log.warning("The frozen modes did not converge on the first point.")
        mask = frozen.astype(np.float64)
        # Rows driving a frozen mode are not needed any more.
        k3, k4 = ~p3, ~p4
        pumps = np.flatnonzero(frozen)
        pump_index = np.full(n_modes, -1, dtype=np.int64)
        pump_index[pumps] = np.arange(len(pumps))
        fz = (
            xf,
            sf,
            offf,
            _pump_products(out0[4], out0[5], pumps),
            _pump_products(out0[5], out0[4], pumps),
            pump_index,
            _node_indices(x_int, offsets, xf, offf),
            _node_indices(s_int, len(x_int) - offsets[::-1], sf, len(xf) - offf[::-1]),
        )
        f_fwd = _resample(out0[4], xf, offf, x_int, offsets)
        f_bwd = _resample(
            out0[5], sf, len(xf) - offf[::-1], s_int, len(x_int) - offsets[::-1]
        )
    else:
        k3, k4 = all3, all4
    # Residual scale: the pumps keep their own, the other undriven modes the largest of theirs.
    rm = mask if pump_mask is None else np.asarray(pump_mask, dtype=np.float64)
    if rm.shape != (n_modes,):
        raise ValueError(f"pump_mask must have shape ({n_modes},), got {rm.shape}.")
    seed: np.ndarray = np.zeros((0, 0), dtype=np.complex128)
    if (
        warm_pump
        and frozen is None
        and pump_mask is not None
        and np.any(pump_mask)
        and n_freq > 1
    ):
        # The pumps alone, once (they barely depend on the point): the start of every point.
        on = np.asarray(pump_mask, dtype=bool)
        q3 = on[np.asarray(relations_3wm, dtype=np.int64).reshape(-1, 3)[:, 0]]
        q4 = on[np.asarray(relations_4wm, dtype=np.int64).reshape(-1, 4)[:, 0]]
        pumps_only = tuple(np.where(on, y, 0) for y in (y0_array_fwd, y0_array_bwd))
        outp = run(
            slice(0, 1),
            min(convergence_threshold, 1e-4),
            grid,
            np.zeros(n_modes),
            f_fwd,
            f_bwd,
            fz,
            q3,
            q4,
            pumps_only,
            edge_mode_f * on,
        )
        if outp[1][0]:
            seed = np.where(on[:, None], outp[5], 0)
    I_out, converged, residuals, passes_used, _, _ = run(
        slice(None),
        convergence_threshold,
        grid,
        mask,
        f_fwd,
        f_bwd,
        fz,
        k3,
        k4,
        rm=rm,
        u=seed,
    )
    if not np.all(converged):
        bad = np.flatnonzero(~converged)
        log.warning(
            "Bloch forward-backward CMEs did not converge for %d of %d "
            "frequency points within %d passes (indices %s; last relative "
            "residuals %s).",
            bad.size,
            n_freq,
            passes,
            bad[:20].tolist(),
            np.array2string(
                residuals[bad[:20]], formatter={"float_kind": lambda v: f"{v:.1e}"}
            ),
        )
    if diagnostics is not None:
        diagnostics["converged"] = converged
        diagnostics["residuals"] = residuals
        diagnostics["passes_used"] = passes_used

    n_saved = passes if save_all_passes else 1
    raw = I_out.reshape((2, n_saved, n_freq, n_modes, len(x_array)))
    Phi_f, Phi_b = segmented_phase(kappas_mf, phase_table, seg_bounds, x_array)
    # In place: with save_all_passes the buffer holds every pass.
    raw[0] *= np.exp(1j * Phi_f)
    raw[1] *= np.exp(1j * Phi_b)
    I_fwd = raw[0]
    # Backward envelopes are solved on s = L - x; x_array is symmetric.
    I_bwd = raw[1][..., ::-1]

    a_in = np.asarray(y0_array_fwd, dtype=np.complex128)
    a_out = np.asarray(y0_array_bwd, dtype=np.complex128)
    Zp0, Zm0, ZpL, ZmL = Zp[:, 0], Zm[:, 0], Zp[:, -1], Zm[:, -1]
    rho_in = (Zm0 - Zout_in_table) / (Zp0 + Zout_in_table)
    rho_out = (ZpL - Zout_out_table) / (ZmL + Zout_out_table)
    b_in = (
        tof_in * (1 + rho_in) * I_bwd[..., 0]
        + _prompt_reflection(abcd_in, Zp0, Ze_table) * a_in
    )
    b_out = (
        -tof_out * (1 + rho_out) * I_fwd[..., -1]
        + _prompt_reflection(abcd_out, ZmL, Ze_table) * a_out
    )
    return {
        key: amp * val
        for key, val in (
            ("I_fwd", I_fwd),
            ("I_bwd", I_bwd),
            ("a_in", a_in),
            ("a_out", a_out),
            ("b_in", b_in),
            ("b_out", b_out),
        )
    }


def _node_indices(x, off, xf, offf):
    """Index on the finer segmented grid ``xf`` of every node of ``x`` (a subset), per segment."""
    out = np.empty(len(x), dtype=np.int64)
    for a, b, fa, fb in zip(off[:-1], off[1:], offf[:-1], offf[1:]):
        seg = xf[fa:fb]
        k = np.clip(np.searchsorted(seg, x[a:b]), 1, len(seg) - 1)
        k = fa + np.where(
            np.abs(seg[k - 1] - x[a:b]) <= np.abs(seg[k] - x[a:b]), k - 1, k
        )
        assert np.allclose(
            xf[k], x[a:b]
        ), "the internal grid must be a subset of the fine grid"
        out[a:b] = k
    return out


def _resample(vals, x_from, off_from, x_to, off_to):
    """Rows of ``vals`` on the segmented grid ``x_from`` interpolated onto ``x_to``, per segment."""
    out = np.empty((vals.shape[0], len(x_to)), dtype=np.complex128)
    for a, b, ta, tb in zip(off_from[:-1], off_from[1:], off_to[:-1], off_to[1:]):
        for j in range(vals.shape[0]):
            out[j, ta:tb] = np.interp(
                x_to[ta:tb], x_from[a:b], vals[j, a:b].real
            ) + 1j * np.interp(x_to[ta:tb], x_from[a:b], vals[j, a:b].imag)
    return out


def _prompt_reflection(abcd, Zb_launch, Ze):
    """
    Current reflected into the external line per unit incident current, off the
    connector ``abcd`` (port 2 on the device) loaded by the launched Bloch mode.
    """
    if abcd is None:
        Zin = Zb_launch
    else:
        A, B, C, D = (np.asarray(abcd)[..., k] for k in range(4))
        Zin = (A * Zb_launch + B) / (C * Zb_launch + D)
    return (Ze - Zin) / (Ze + Zin)
