"""
Compiled kernels of the quantum device: one parallel loop over frequency points.

Every element is a scattering block ``(S, C, D)`` on ``[left port; right
port]``, each port ``(a_1..a_M, a_1^dag..a_M^dag)``, with ``S J S^dag + D = J``
(``J = diag(Jp, Jp)``, ``Jp = diag(I_M, -I_M)``): ``S`` maps the inputs (left:
forward waves, right: backward waves) to the outputs, ``D`` and ``C`` are the
commutator and symmetrised covariance of the internal noise. A segment is
``L(h/2) P L(h) P ... P L(h/2)`` with ``P`` the lossless parametric steps
(Magnus + Pade) and ``L`` the per-mode 2x2 loss blocks; segments are joined by
the passive boundary blocks, and the device is the running Redheffer star
product of all of them. The matrices are small, so the kernels use their own
loop-based linear algebra (no BLAS calls inside the parallel loop).
"""

from __future__ import annotations

import numba as nb
import numpy as np

from twpasolver.cmes.bloch_common import _expm, _expm_2x2, _inv, _matmul

# --------------------------------------------------------------------------- #
# Small dense linear algebra
# --------------------------------------------------------------------------- #


@nb.njit(cache=True)
def _mmh(A, B):
    """``A @ B^dag``."""
    n, m = A.shape
    p = B.shape[0]
    out = np.zeros((n, p), dtype=np.complex128)
    for i in range(n):
        for j in range(p):
            acc = 0.0 + 0.0j
            for k in range(m):
                acc += A[i, k] * np.conj(B[j, k])
            out[i, j] = acc
    return out


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #


def collocation_weights(n_q: int):
    """
    Gauss-Legendre nodes ``c``, weights ``w`` on [0, 1] and the integration
    matrix ``Q[a, b] = int_0^{c_a} l_b(t) dt`` of the Lagrange basis.
    """
    z, w0 = np.polynomial.legendre.leggauss(n_q)
    c = 0.5 * (z + 1.0)
    w = 0.5 * w0
    Q = np.zeros((n_q, n_q))
    for b in range(n_q):
        others = np.delete(c, b)
        poly = np.poly1d(others, r=True) / np.prod(c[b] - others)
        P = np.polyint(poly)
        Q[:, b] = P(c) - P(0.0)
    return c, w, Q


@nb.njit(cache=True)
def _parametric_block(K, w, Q, h, perm):
    """
    Lossless step from the generator ``K`` (nq, n, n) at its collocation nodes.

    Magnus ``Omega_1 + Omega_2`` (Gauss collocation; 2 nodes = classical 4th
    order), diagonal Pade exponential, then the scattering form on ports
    ``F(x) = (a^+, a^+*)``, ``B(x) = (a^-, a^-*)``: inputs ``(F(x), B(x+h))``,
    outputs ``(B(x), F(x+h))``.
    """
    nq, n, _ = K.shape
    m2 = n // 2
    O1 = np.zeros((n, n), dtype=np.complex128)
    O2 = np.zeros((n, n), dtype=np.complex128)
    for a in range(nq):
        Ia = np.zeros((n, n), dtype=np.complex128)
        for b in range(nq):
            if Q[a, b] != 0.0:
                Ia += Q[a, b] * K[b]
        O1 += w[a] * K[a]
        O2 += w[a] * (_matmul(K[a], Ia) - _matmul(Ia, K[a]))
    T = _expm(h * O1 + 0.5 * h * h * O2)
    Tp = np.empty((n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            Tp[i, j] = T[perm[i], perm[j]]
    iBB = _inv(Tp[m2:, m2:].copy())
    X = _matmul(iBB, Tp[m2:, :m2].copy())
    TFB = Tp[:m2, m2:].copy()
    S = np.empty((n, n), dtype=np.complex128)
    S[:m2, :m2] = -X
    S[:m2, m2:] = iBB
    S[m2:, :m2] = Tp[:m2, :m2] - _matmul(TFB, X)
    S[m2:, m2:] = _matmul(TFB, iBB)
    return S


@nb.njit(cache=True)
def _passive_block(s2, nth):
    """
    Block of per-mode passive 2x2 scatterers ``s2`` (M, 2, 2).

    ``s2[m]`` maps (left in, right in) to (left out, right out) of mode ``m``;
    the noise follows from ``R = I - s s^dag`` (fluctuation-dissipation): ``D``
    is ``R`` on the annihilation entries and ``-R*`` on the creation ones, ``C``
    is ``(n_th + 1/2) R`` and its conjugate.
    """
    M = s2.shape[0]
    n = 4 * M
    S = np.zeros((n, n), dtype=np.complex128)
    C = np.zeros((n, n), dtype=np.complex128)
    D = np.zeros((n, n), dtype=np.complex128)
    for m in range(M):
        s = s2[m]
        g = nth[m] + 0.5
        for o in range(2):
            for i in range(2):
                S[2 * M * o + m, 2 * M * i + m] = s[o, i]
                S[2 * M * o + M + m, 2 * M * i + M + m] = np.conj(s[o, i])
                r = (1.0 if o == i else 0.0) - (
                    s[o, 0] * np.conj(s[i, 0]) + s[o, 1] * np.conj(s[i, 1])
                )
                D[2 * M * o + m, 2 * M * i + m] = r
                D[2 * M * o + M + m, 2 * M * i + M + m] = -np.conj(r)
                C[2 * M * o + m, 2 * M * i + m] = g * r
                C[2 * M * o + M + m, 2 * M * i + M + m] = g * np.conj(r)
    return S, C, D


@nb.njit(cache=True)
def _loss_scatterers(Kd, r, xa, xb):
    """
    Per-mode scattering of the dissipative generator over ``[xa, xb]``.

    ``K_d(x) = R(x) K_d0 R(x)^-1``, ``R = diag(e^{j r x/2}, e^{-j r x/2})``, has
    the exact transfer ``R(xb) exp((K_d0 - diag(j r/2, -j r/2))(xb - xa)) R(xa)^-1``.
    """
    M = Kd.shape[0]
    out = np.empty((M, 2, 2), dtype=np.complex128)
    G = np.empty((2, 2), dtype=np.complex128)
    for m in range(M):
        h = r[m] / 2
        G[0, 0] = (Kd[m, 0, 0] - 1j * h) * (xb - xa)
        G[0, 1] = Kd[m, 0, 1] * (xb - xa)
        G[1, 0] = Kd[m, 1, 0] * (xb - xa)
        G[1, 1] = (Kd[m, 1, 1] + 1j * h) * (xb - xa)
        T = _expm_2x2(G)
        T[0, 0] *= np.exp(1j * h * (xb - xa))
        T[0, 1] *= np.exp(1j * h * (xb + xa))
        T[1, 0] *= np.exp(-1j * h * (xb + xa))
        T[1, 1] *= np.exp(-1j * h * (xb - xa))
        out[m, 0, 0] = -T[1, 0] / T[1, 1]
        out[m, 0, 1] = 1.0 / T[1, 1]
        out[m, 1, 0] = T[0, 0] - T[0, 1] * T[1, 0] / T[1, 1]
        out[m, 1, 1] = T[0, 1] / T[1, 1]
    return out


@nb.njit(cache=True)
def _generator(x, pf, coeff, phase, slots, tgt, src, n_terms, scale, M):
    """
    Flux-basis generator ``K(x)`` (nq, 4M, 4M) on ``(a^+, a^-, a^{+*}, a^{-*})``.

    ``x`` (nq,) segment-local positions, ``pf`` (nq, 4Np+1) pump fields; the first
    ``n_terms`` terms in the current basis; ``scale`` (M,) ``sqrt(W/omega)``.
    """
    nx = x.shape[0]
    n2 = 2 * M
    n4 = 4 * M
    K = np.zeros((nx, n4, n4), dtype=np.complex128)
    for t in range(nx):
        top = np.zeros((n2, n4), dtype=np.complex128)
        for q in range(n_terms):
            top[tgt[q], src[q]] += (
                coeff[q]
                * np.exp(1j * phase[q] * x[t])
                * pf[t, slots[q, 0]]
                * pf[t, slots[q, 1]]
                * pf[t, slots[q, 2]]
            )
        for r in range(n2):
            for c in range(n4):
                top[r, c] *= scale[r % M] / scale[c % M]
        for r in range(n2):
            for c in range(n2):
                K[t, r, c] = top[r, c]
                K[t, r, n2 + c] = top[r, n2 + c]
                K[t, n2 + r, c] = np.conj(top[r, n2 + c])
                K[t, n2 + r, n2 + c] = np.conj(top[r, c])
    return K


# --------------------------------------------------------------------------- #
# Redheffer star product
# --------------------------------------------------------------------------- #


@nb.njit(cache=True)
def _sandwich_A(E, F, C):
    """``L C L^dag`` for ``L = [[I, E], [0, F]]`` and a Hermitian ``C``, block by block."""
    m2 = E.shape[0]
    C11, C12, C21, C22 = C[:m2, :m2], C[:m2, m2:], C[m2:, :m2], C[m2:, m2:]
    T12 = C12 + _matmul(E, C22)
    out = np.empty_like(C)
    out[:m2, :m2] = C11 + _matmul(E, C21) + _mmh(T12, E)
    out[:m2, m2:] = _mmh(T12, F)
    out[m2:, :m2] = out[:m2, m2:].conj().T
    out[m2:, m2:] = _mmh(_matmul(F, C22), F)
    return out


@nb.njit(cache=True)
def _sandwich_B(G, H, C):
    """``L C L^dag`` for ``L = [[G, 0], [H, I]]`` and a Hermitian ``C``, block by block."""
    m2 = G.shape[0]
    C11, C12, C21, C22 = C[:m2, :m2], C[:m2, m2:], C[m2:, :m2], C[m2:, m2:]
    U = _mmh(C11, H) + C12
    out = np.empty_like(C)
    out[:m2, :m2] = _mmh(_matmul(G, C11), G)
    out[:m2, m2:] = _matmul(G, U)
    out[m2:, :m2] = out[:m2, m2:].conj().T
    out[m2:, m2:] = _matmul(H, U) + _mmh(C21, H) + C22
    return out


@nb.njit(cache=True)
def _star(SA, CA, DA, SB, CB, DB, track_D, noisy_B=True):
    n = SA.shape[0]
    m2 = n // 2
    All = SA[:m2, :m2].copy()
    Alr = SA[:m2, m2:].copy()
    Arl = SA[m2:, :m2].copy()
    Arr = SA[m2:, m2:].copy()
    Bll = SB[:m2, :m2].copy()
    Blr = SB[:m2, m2:].copy()
    Brl = SB[m2:, :m2].copy()
    Brr = SB[m2:, m2:].copy()
    IX = -_matmul(Arr, Bll)
    for i in range(m2):
        IX[i, i] += 1.0
    X = _inv(IX)
    # Y = (I - Bll Arr)^-1 = I + Bll X Arr (push-through identity)
    BllX = _matmul(Bll, X)
    Y = _matmul(BllX, Arr)
    for i in range(m2):
        Y[i, i] += 1.0
    XArl = _matmul(X, Arl)
    AlrBllX = _matmul(Alr, BllX)
    BrlX = _matmul(Brl, X)
    AlrY = _matmul(Alr, Y)
    BrlXArr = _matmul(BrlX, Arr)
    S = np.empty((n, n), dtype=np.complex128)
    S[:m2, :m2] = All + _matmul(Alr, _matmul(Bll, XArl))
    S[:m2, m2:] = _matmul(AlrY, Blr)
    S[m2:, :m2] = _matmul(Brl, XArl)
    S[m2:, m2:] = Brr + _matmul(BrlXArr, Blr)
    # C' = LA C_A LA^dag + LB C_B LB^dag, LA = [[I, Alr Bll X], [0, Brl X]],
    # LB = [[Alr Y, 0], [Brl X Arr, I]]; a noiseless B (parametric step) adds nothing.
    C = _sandwich_A(AlrBllX, BrlX, CA)
    if noisy_B:
        C += _sandwich_B(AlrY, BrlXArr, CB)
    if track_D:
        D = _sandwich_A(AlrBllX, BrlX, DA)
        if noisy_B:
            D += _sandwich_B(AlrY, BrlXArr, DB)
    else:
        D = DA
    fb = 0.0
    for i in range(m2):
        for j in range(m2):
            v = np.abs(X[i, j])
            if v > fb:
                fb = v
    return S, C, D, fb


@nb.njit(cache=True)
def _star_passive(S, C, D, s2, nth, track_D, fb):
    """Append the passive block of per-mode scatterers ``s2``; track the round trip."""
    B = _passive_block(s2, nth)
    S, C, D, q = _star(S, C, D, B[0], B[1], B[2], track_D)
    return S, C, D, max(fb, q)


@nb.njit(cache=True, parallel=True)
def device_nb(
    seg_steps,
    seg_len,
    c,
    w,
    Q,
    pf,
    coeff,
    phase,
    slots,
    tgt,
    src,
    n_terms,
    scale,
    Kd,
    r_loss,
    bnd,
    nth,
    track_D,
):
    """
    Device blocks of every frequency point.

    ``seg_steps`` (n_seg,) parametric steps per segment, ``seg_len`` (n_seg,)
    segment lengths (unit cells); ``c, w, Q`` collocation nodes, weights and
    integration matrix; ``pf`` (n_steps_total * nq, 4Np+1) pump fields at the
    nodes, step-major over all segments. Per frequency point: terms
    (F, n_seg, T) padded, ``n_terms`` (F, n_seg), ``scale`` (F, n_seg, M), loss
    generators ``Kd`` (F, n_seg, M, 2, 2) and residuals ``r_loss`` (F, n_seg, M),
    boundary scatterers ``bnd`` (F, n_seg + 1, M, 2, 2), bath occupations
    ``nth`` (F, M). Returns ``S, C, D`` (F, 4M, 4M) (``D`` zero unless
    ``track_D``) and the largest round-trip gain met in the cascade.
    """
    F = coeff.shape[0]
    n_seg = seg_steps.shape[0]
    M = nth.shape[1]
    n = 4 * M
    nq = c.shape[0]
    perm = np.empty(n, dtype=np.int64)
    for j in range(M):
        perm[j] = j  # a+
        perm[M + j] = 2 * M + j  # a+*
        perm[2 * M + j] = M + j  # a-
        perm[3 * M + j] = 3 * M + j  # a-*
    S_out = np.empty((F, n, n), dtype=np.complex128)
    C_out = np.empty((F, n, n), dtype=np.complex128)
    D_out = np.zeros((F, n, n), dtype=np.complex128)
    fb_out = np.ones(F)
    for f in nb.prange(F):  # pylint: disable=not-an-iterable
        S, C, D = _passive_block(bnd[f, 0], nth[f])
        Z = np.zeros((n, n), dtype=np.complex128)
        fb = 1.0
        row = 0
        for s in range(n_seg):
            N = seg_steps[s]
            h = seg_len[s] / N
            S, C, D, fb = _star_passive(
                S,
                C,
                D,
                _loss_scatterers(Kd[f, s], r_loss[f, s], 0.0, h / 2),
                nth[f],
                track_D,
                fb,
            )
            for j in range(N):
                x0 = j * h
                K = _generator(
                    x0 + c * h,
                    pf[row : row + nq],
                    coeff[f, s],
                    phase[f, s],
                    slots[f, s],
                    tgt[f, s],
                    src[f, s],
                    n_terms[f, s],
                    scale[f, s],
                    M,
                )
                row += nq
                S, C, D, q = _star(
                    S, C, D, _parametric_block(K, w, Q, h, perm), Z, Z, track_D, False
                )
                fb = max(fb, q)
                xb = min(x0 + 1.5 * h, seg_len[s])
                S, C, D, fb = _star_passive(
                    S,
                    C,
                    D,
                    _loss_scatterers(Kd[f, s], r_loss[f, s], x0 + 0.5 * h, xb),
                    nth[f],
                    track_D,
                    fb,
                )
            S, C, D, fb = _star_passive(S, C, D, bnd[f, s + 1], nth[f], track_D, fb)
        S_out[f] = S
        C_out[f] = C
        if track_D:
            D_out[f] = D
        fb_out[f] = fb
    return S_out, C_out, D_out, fb_out


# --------------------------------------------------------------------------- #
# Gain only: the scattering matrix without noise, loss inside the generator
# --------------------------------------------------------------------------- #


@nb.njit(cache=True)
def _star_S(SA, SB):
    """Redheffer star product of two scattering matrices (``SA`` on the left), and the round trip."""
    n = SA.shape[0]
    m2 = n // 2
    Alr = SA[:m2, m2:].copy()
    Arl = SA[m2:, :m2].copy()
    Arr = SA[m2:, m2:].copy()
    Bll = SB[:m2, :m2].copy()
    Blr = SB[:m2, m2:].copy()
    Brl = SB[m2:, :m2].copy()
    IX = -_matmul(Arr, Bll)
    for i in range(m2):
        IX[i, i] += 1.0
    X = _inv(IX)
    XArl = _matmul(X, Arl)
    BllX = _matmul(Bll, X)
    Y = _matmul(BllX, Arr)
    for i in range(m2):
        Y[i, i] += 1.0
    S = np.empty((n, n), dtype=np.complex128)
    S[:m2, :m2] = SA[:m2, :m2] + _matmul(Alr, _matmul(Bll, XArl))
    S[:m2, m2:] = _matmul(_matmul(Alr, Y), Blr)
    S[m2:, :m2] = _matmul(Brl, XArl)
    S[m2:, m2:] = SB[m2:, m2:] + _matmul(_matmul(_matmul(Brl, X), Arr), Blr)
    fb = 0.0
    for i in range(m2):
        for j in range(m2):
            fb = max(fb, np.abs(X[i, j]))
    return S, fb


@nb.njit(cache=True)
def _passive_S(s2):
    """Scattering matrix of the per-mode passive scatterers ``s2`` (M, 2, 2) (:func:`_passive_block` without noise)."""
    M = s2.shape[0]
    S = np.zeros((4 * M, 4 * M), dtype=np.complex128)
    for m in range(M):
        for o in range(2):
            for i in range(2):
                S[2 * M * o + m, 2 * M * i + m] = s2[m, o, i]
                S[2 * M * o + M + m, 2 * M * i + M + m] = np.conj(s2[m, o, i])
    return S


@nb.njit(cache=True, parallel=True)
def device_gain_nb(
    seg_steps,
    seg_len,
    c,
    w,
    Q,
    pf,
    coeff,
    phase,
    slots,
    tgt,
    src,
    n_terms,
    scale,
    Kd,
    r_loss,
    bnd,
):
    """
    Scattering matrix ``S`` (F, 4M, 4M) of every frequency point, as :func:`device_nb`
    without the noise matrices: the dissipative generator ``Kd(x) = R(x) Kd0 R(x)^-1``
    is added to the parametric generator at the collocation nodes (non-Hermitian,
    attenuating), instead of separate passive loss blocks. Returns ``S`` and the
    largest round-trip gain met in the cascade.
    """
    F = coeff.shape[0]
    n_seg = seg_steps.shape[0]
    M = scale.shape[2]
    n = 4 * M
    nq = c.shape[0]
    perm = np.empty(n, dtype=np.int64)
    for j in range(M):
        perm[j] = j
        perm[M + j] = 2 * M + j
        perm[2 * M + j] = M + j
        perm[3 * M + j] = 3 * M + j
    S_out = np.empty((F, n, n), dtype=np.complex128)
    fb_out = np.ones(F)
    for f in nb.prange(F):  # pylint: disable=not-an-iterable
        S = _passive_S(bnd[f, 0])
        fb = 1.0
        row = 0
        for s in range(n_seg):
            N = seg_steps[s]
            h = seg_len[s] / N
            for j in range(N):
                x = j * h + c * h
                K = _generator(
                    x,
                    pf[row : row + nq],
                    coeff[f, s],
                    phase[f, s],
                    slots[f, s],
                    tgt[f, s],
                    src[f, s],
                    n_terms[f, s],
                    scale[f, s],
                    M,
                )
                row += nq
                for a in range(nq):
                    for m in range(M):
                        e = np.exp(1j * r_loss[f, s, m] * x[a])
                        k00 = Kd[f, s, m, 0, 0]
                        k01 = Kd[f, s, m, 0, 1] * e
                        k10 = Kd[f, s, m, 1, 0] / e
                        k11 = Kd[f, s, m, 1, 1]
                        K[a, m, m] += k00
                        K[a, m, M + m] += k01
                        K[a, M + m, m] += k10
                        K[a, M + m, M + m] += k11
                        K[a, 2 * M + m, 2 * M + m] += np.conj(k00)
                        K[a, 2 * M + m, 3 * M + m] += np.conj(k01)
                        K[a, 3 * M + m, 2 * M + m] += np.conj(k10)
                        K[a, 3 * M + m, 3 * M + m] += np.conj(k11)
                S, q = _star_S(S, _parametric_block(K, w, Q, h, perm))
                fb = max(fb, q)
            S, q = _star_S(S, _passive_S(bnd[f, s + 1]))
            fb = max(fb, q)
        S_out[f] = S
        fb_out[f] = fb
    return S_out, fb_out
