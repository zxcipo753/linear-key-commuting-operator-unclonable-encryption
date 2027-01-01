#!/usr/bin/env python3
"""Finite checks for linear-key unclonable encryption with commuting receivers.

Run with Python 3.8+ and assertions enabled. The standard library suffices
for the exact checks and the floating-point tests of the shared frames.
NumPy enables additional matrix examples. The general security statements
are proved analytically in main.tex.
"""

import argparse
import itertools as it
import math
import os
import random
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import isqrt, sqrt
from random import Random

# Avoid thread-pool overhead for the small dense matrix tests.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"


try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None


if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def check(truth, reason):
    if not truth:
        raise AssertionError(reason)


# The shared form and the scalar criterion.
def parity(x):
    return bin(x).count("1") % 2


def apply(cols, x):
    y = 0
    while x:
        t = x & -x
        y ^= cols[t.bit_length() - 1]
        x ^= t
    return y


def rank(rows):
    piv = {}
    for x in rows:
        while x and x.bit_length() in piv:
            x ^= piv[x.bit_length()]
        if x:
            piv[x.bit_length()] = x
    return len(piv)


class TraceField:
    def __init__(self, d):
        self.d = d
        self.size = 1 << d
        self.mod = (0, 3, 7, 11, 19, 37, 67, 131, 283, 529, 1033, 2053, 4179)[d]
        # Testing all multiplication maps is also an irreducibility check.
        for x in range(1, self.size):
            check(rank([self.mul(1 << i, x) for i in range(d)]) == d, "field")
        self.sq = [self.mul(x, x) for x in range(self.size)]
        tr = []
        for x in range(self.size):
            u, t = x, 0
            for _ in range(d):
                t ^= u
                u = self.sq[u]
            check(u == x and t in (0, 1), "trace")
            tr.append(t)
        self.dual = [
            sum(tr[self.mul(x, 1 << j)] << j for j in range(d))
            for x in range(self.size)
        ]
        check(len(set(self.dual)) == self.size, "trace pairing")

    def mul(self, x, y):
        a = 0
        while y:
            if y & 1:
                a ^= x
            x <<= 1
            y >>= 1
            if x >= self.size:
                x ^= self.mod
        return a


def poly_mul(a, b):
    z = 0
    while b:
        if b & 1:
            z ^= a
        a <<= 1
        b >>= 1
    return z


def continued_fraction(s, bits):
    # First s bits store coefficients, remaining s-1 bits are cuts.
    cuts = [0] + [j for j in range(1, s) if (bits >> (s + j - 1)) & 1] + [s]
    p, q = 0, 1
    for a, b in reversed(list(zip(cuts, cuts[1:]))):
        h = (1 << (b - a)) | ((bits >> a) & ((1 << (b - a)) - 1))
        p, q = q, p ^ poly_mul(h, q)
    check(q.bit_length() == s + 1 and p.bit_length() <= s, "continued fraction degree")
    out = 0
    for i in range(2 * s):
        p <<= 1
        if p >> s:
            p ^= q
            out |= 1 << i
    return out, cuts[-2]


def recover_seed(s, prefix):
    """Extend by zero, solve the binary recurrence, then recover the cuts."""
    mask = (1 << s) - 1
    columns = [(prefix >> j) & mask for j in range(s)]
    right, kernel = inverse_basis(columns, s)
    check(not kernel, "singular recurrence")
    q = (1 << s) ^ apply(right, prefix >> s)
    # Polynomial part of q times the prescribed Laurent expansion at infinity.
    p = 0
    for j in range(s):
        if prefix >> j & 1:
            p ^= q >> (j + 1)
    coeff = cuts = offset = 0
    while p:
        a = 0
        while q.bit_length() >= p.bit_length():
            shift = q.bit_length() - p.bit_length()
            a ^= 1 << shift
            q ^= p << shift
        degree = a.bit_length() - 1
        check(degree > 0, "proper convergent")
        coeff |= (a ^ (1 << degree)) << offset
        last = offset
        offset += degree
        if offset < s:
            cuts |= 1 << (s + offset - 1)
        q, p = p, q
    check(q == 1 and offset == s, "reduced denominator")
    return cuts | (coeff & ~(1 << last))


def hankel(s):
    mask = (1 << (2 * s - 1)) - 1
    vals = [continued_fraction(s, i) for i in range(mask + 1)]
    code = []
    counts = Counter(x & mask for x, _ in vals)
    for i, (x, j) in enumerate(vals):
        if (i >> j) & 1:
            continue
        check(x ^ vals[i ^ (1 << j)][0] == 1 << (2 * s - 1), "toggle innermost bit")
        check(rank([(x >> t) & ((1 << s) - 1) for t in range(s)]) == s, "Hankel rank")
        code.append(x & mask)
    check(
        set(counts.values()) == {2} and len(code) == len(set(code)) == 1 << (2 * s - 2),
        "Hankel fibers",
    )
    # Independently enumerate the entire codomain, including singular candidates.
    full = {
        x
        for x in range(mask + 1)
        if rank([(x >> j) & ((1 << s) - 1) for j in range(s)]) == s
    }
    check(full == set(code), "Hankel surjectivity")
    # Actual short seed: read the cuts first, then insert a zero at the
    # start of the last block of coefficient bits.
    short = {}
    for raw in range(1 << (2 * s - 2)):
        cuts = raw >> (s - 1)
        coeffs = raw & ((1 << (s - 1)) - 1)
        j = cuts.bit_length()
        lo = coeffs & ((1 << j) - 1)
        expanded = (cuts << s) | lo | ((coeffs ^ lo) << 1)
        word, last = continued_fraction(s, expanded)
        check(j == last and word & mask not in short, "short Hankel seed")
        short[word & mask] = expanded
    check(short.keys() == full, "short seed image")
    for x in code:
        seed = recover_seed(s, x)
        check(seed == short[x], "recovered seed")
        result, last = continued_fraction(s, seed)
        check(
            (result & mask) == x and not ((seed >> last) & 1),
            "inverse continued fraction",
        )
    return code


def inverse_basis(cols, bits):
    # Column operations track the right inverse and each kernel vector.
    piv = {}
    ker = []
    for j, col in enumerate(cols):
        x, v = col, 1 << j
        while x and x.bit_length() in piv:
            u, w = piv[x.bit_length()]
            x ^= u
            v ^= w
        if x:
            piv[x.bit_length()] = (x, v)
        else:
            ker.append(v)
    check(len(piv) == bits and rank(ker) == len(cols) - bits, "coefficient map")
    right = []
    for j in range(bits):
        x, v = 1 << j, 0
        while x:
            u, w = piv[x.bit_length()]
            x ^= u
            v ^= w
        right.append(v)
    check(
        all(apply(cols, v) == 1 << j for j, v in enumerate(right))
        and all(apply(cols, v) == 0 for v in ker),
        "splitting",
    )
    return right, ker


def phase_data(n, m, lab, seed):
    N = 1 << n
    row = [[parity(t & seed) for t in r] for r in lab]
    Q = [
        sum(
            row[1 << i][1 << j]
            for i in range(n)
            for j in range(n)
            if (x >> i) & (x >> j) & 1
        )
        % 4
        for x in range(N)
    ]
    D = [sum(v << j for j, v in enumerate(r[N : N + n - m])) for x, r in enumerate(row)]
    return Q, D, row


def graph(n, m, D):
    inv = {D[z << m]: z for z in range(1 << (n - m))}
    if len(inv) < 1 << (n - m):
        return None
    return [inv[D[1 << i]] for i in range(m)]


def shared_form(n, m, f, code):
    s = n - m
    d = f.d
    check(d == n + s, "field degree")
    basis = [
        1 << i for i in list(range(2 * s, d)) + list(range(s)) + list(range(s, 2 * s))
    ]
    N = 1 << n
    H = [apply(basis, i) for i in range(N)]
    lab = [[f.dual[f.mul(x, y)] for y in H + basis[n:]] for x in H]
    # Trace columns of the Hankel block evaluated on a basis of possible multipliers.
    coeff = [
        lab[(1 << min(i, s - 1)) << m][N + max(0, i - s + 1)] for i in range(2 * s - 1)
    ]
    for i, j in product(range(s), repeat=2):
        check(coeff[i + j] == lab[(1 << i) << m][N + j], "mixed Hankel block")
    cols = [
        sum(parity(w & (1 << j)) << i for i, w in enumerate(coeff)) for j in range(d)
    ]
    right, ker = inverse_basis(cols, 2 * s - 1)
    seeds = [
        apply(right, t) ^ apply(ker, c) for t in code for c in range(1 << len(ker))
    ]
    check(len(seeds) == len(set(seeds)) == 1 << (d - 1), "density two")
    # The mask separates distinct differences. For a fixed nonzero
    # difference all orientations are characters indexed by the H-row.
    # Hence the covariance eigenvalues in its block equal N times the
    # frequencies of row labels with the J-row zero.
    peaks = {}
    for h in range(1, N):
        row = [lab[h][1 << i] for i in range(n)] + lab[h][N:]
        check(rank(row) == d, "uniform auxiliary row")
        hist = Counter(
            sum(parity(b & t) << j for j, t in enumerate(row[:n]))
            for b in seeds
            if all(parity(b & t) == 0 for t in row[n:])
        )
        peaks[h] = N * max(hist.values(), default=0) * (1 << s)
        check(peaks[h] <= 2 * len(seeds), "covariance cap")
    # For any pair the off-diagonal covariance is the restriction to the
    # differences with the appropriate dot-product parity.
    for delta in range(1, 1 << m):
        a = max(v for h, v in peaks.items() if parity(h & delta))
        f_max = max(v for h, v in peaks.items() if not parity(h & delta))
        check(a == 2 * len(seeds), "exact second moment for every difference")
        check(f_max == (2 * len(seeds) if m > 1 else 0), "centered support moment")
    check((1 << m) * len(seeds) == 1 << (2 * n - 1), "number of keys")
    return lab, seeds


def basis_checks(n, m, lab, seeds):
    s = n - m
    N, M, r = 1 << n, 1 << m, 1 << s
    all_data = []
    for seed in seeds:
        Q, D, T = phase_data(n, m, lab, seed)
        all_data.append((Q, D))
        cols = graph(n, m, D)
        check(cols is not None, "selected singular")
        for i, j in product(range(N), repeat=2):
            check((Q[i ^ j] - Q[i] - Q[j] - 2 * T[i][j]) % 4 == 0, "fourth-root lift")
        check(
            {h for h in range(N) if not D[h]}
            == {u + (apply(cols, u) << m) for u in range(M)},
            "graph identity",
        )
        trans = [sum(parity(v & z) << i for i, v in enumerate(cols)) for z in range(r)]
        check(
            Counter((i % M) ^ trans[i // M] for i in range(N))
            == Counter({i: r for i in range(M)}),
            "full mask restriction",
        )
        # All message+pad values and all preparation coins. Walsh sums are
        # integers after factoring out the common fourth-root phase.
        labels = [(x ^ trans[z]) + (z << m) for x in range(M) for z in range(r)]
        check(sorted(labels) == list(range(N)), "partition")
        for x in range(M):
            for z in range(r):
                k = labels[x * r + z]
                check(((k % M) ^ trans[k >> m]) == x, "decode")
            for h in range(N):
                a = sum((-1) ** parity(h & k) for k in labels[x * r : (x + 1) * r])
                check(a == r * (not D[h]) * (-1) ** parity(h & x), "Walsh")
        if np is not None:
            H = np.array([[(-1) ** parity(i & j) for j in labels] for i in range(N)])
            U = (1j ** np.array(Q))[:, None] * H / N**0.5
            check(np.allclose(U.conj().T @ U, np.eye(N)), "unitary")
            blocks = U.reshape(N, M, r).transpose(1, 0, 2)
            projs = blocks.conj() @ blocks.transpose(0, 2, 1)
            check(
                np.allclose(projs.sum(0), np.eye(N))
                and np.allclose(projs @ projs, projs),
                "projection",
            )
            for x in range(M):
                entries = np.array(
                    [
                        [
                            (1j ** (Q[j] - Q[i]))
                            * (-1) ** parity((i ^ j) & x)
                            * (D[i ^ j] == 0)
                            for j in range(N)
                        ]
                        for i in range(N)
                    ]
                )
                check(np.allclose(M * projs[x], entries), "transposed entries")
    return all_data


def dagger(X):
    return X.conj().swapaxes(-1, -2)


def top(X):
    return np.linalg.eigvalsh(X)[-1]


def le(X, Y, tag):
    check(
        np.allclose(X, dagger(X)) and np.allclose(Y, dagger(Y)) and top(X - Y) < 2e-8,
        tag,
    )


def normal(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def matrix_function(X, fun):
    eig, V = np.linalg.eigh(X)
    return (V * fun(eig)[..., None, :]) @ dagger(V)


def check_operators(n, m, data):
    # All keys. Pair 0,1. The sign of A incorporates the actual mask.
    N, M, r = 1 << n, 1 << m, 1 << (n - m)
    diff = np.bitwise_xor.outer(np.arange(N), np.arange(N))
    raw = []
    for phases, D in data:
        a = 1j ** np.array(phases)
        raw.append(a.conj()[:, None] * a[None, :] * (np.array(D)[diff] == 0))
    signs = np.array([[(-1) ** parity(x & y) for y in range(N)] for x in range(M)])
    blocks = np.stack(raw)[:, None] * signs[None, :, :, None] * signs[None, :, None, :]
    F0 = blocks.reshape(-1, N, N)
    F1 = blocks[:, np.arange(M) ^ 1].reshape(-1, N, N)
    P = (F0 + F1) / 2
    A = (F0 - F1) / 2
    F = P - np.eye(N)
    count = len(P)
    check(count == 1 << (2 * n - 1), "key count")
    check(np.allclose(P.mean(0), np.eye(N)) and np.allclose(A.mean(0), 0), "means")
    for G in A, F:
        g = G.reshape(count, -1)
        # Dual Gram avoids a large number of zero eigenvalues.
        predicted = 0 if G is F and m == 1 else 2 / r
        check(abs(top(g @ dagger(g) / count) - predicted) < 1e-8, "direct covariance")
    W = P / (M / 2) ** 0.5
    check(np.allclose(W @ W, P), "square root")
    rng = np.random.default_rng(200 * n + m)
    X = normal(rng, N, 3, 3)
    X /= np.sqrt(top((X @ dagger(X)).sum(0)))
    L = (X @ dagger(X)).sum(0)
    t = top((dagger(X) @ X).sum(0))
    Z = (W @ X.reshape(N, -1)).reshape(-1, N, 3, 3)
    D = (Z @ dagger(Z)).sum(1) - L
    check(
        np.allclose(D, np.einsum("kba,aij,blj->kil", F, X, X.conj(), optimize=True)),
        "row orientation",
    )
    le((D @ D).mean(0), (2 * t / r) * L, "row square")
    T = matrix_function(D, lambda z: (1 + np.maximum(z, 0)) ** (-0.5))
    den = np.linalg.inv(np.eye(3) + T @ T)
    C = 2 * T @ den
    H = (np.eye(3) - T @ T) @ den
    check(
        np.allclose(C @ C + H @ H, np.eye(3)) and np.allclose(C @ T + H, np.eye(3)),
        "rotation",
    )
    check(np.linalg.eigvalsh(T @ (L + D) @ T).max() <= 1 + 1e-8, "contractive clipping")
    # Key-dependent contractions in commuting tensor factors.
    paul = np.array(
        [np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])]
    )
    B = np.array([np.kron(paul[i], np.eye(2)) for i in rng.integers(0, 4, count)])
    C = np.array([np.kron(np.eye(2), paul[i]) for i in rng.integers(0, 4, count)])

    def average(a, b):
        return (
            np.einsum("kij,kab->iajb", a, b, optimize=True).reshape(4 * N, 4 * N)
            / count
        )

    S = average(A, B)
    T = average(A, C)
    K = average(P, B @ C)
    I = np.eye(4 * N)
    check(np.linalg.norm(S @ T, 2) < 2 / r + 1e-8, "endpoint product")
    blockrow = np.hstack((S, T))
    check(np.allclose(blockrow @ dagger(blockrow), S @ S + T @ T), "Gram identity")
    check(
        abs(top(dagger(blockrow) @ blockrow) - top(S @ S + T @ T)) < 1e-8,
        "Gram spectra",
    )
    le(S @ S + T @ T, (1 + 2 / r) * I, "block overlap")
    le(S @ T + T @ S, (4 / r) * I, "cross term")
    le((S + T) @ (S + T), (1 + 6 / r) * I, "sum of observables")
    value = 0.5 + top(S + T + K - I) / 4
    check(value <= 0.5 + (1 + 6 / r) ** 0.5 / 4 + 1e-8, "small-gap estimate")
    direct = (
        average(F0, (np.eye(4) + B) @ (np.eye(4) + C))
        + average(F1, (np.eye(4) - B) @ (np.eye(4) - C))
    ) / 8
    check(np.allclose(direct, (I + S + T + K) / 4), "game expansion")
    return value


def overlap_checks():
    """Test backward attenuation on noncommuting spikes with nested rare events.
    This separate scalar clipping test uses a different recursion from the
    positive comparison proof. The spike ensemble is synthetic.
    """
    rng = np.random.default_rng(8191)
    stages, dim = 6, 5
    I = np.eye(dim)
    R = 8.0 ** np.arange(1, stages + 1)
    ell = 0.7 / R**2
    d2 = 1 / (stages * R**2)
    # Key j>0 has spikes in the first j scales.
    weights = list(d2 / 600)
    weights = np.array([1 - sum(weights)] + weights)
    rows = []
    for i in range(stages):
        v = normal(rng, dim)
        vv = np.outer(v, v.conj()) / (v @ v.conj())
        spike = 10 * vv
        prob = weights[i + 1 :].sum()
        L = ell[i] * I
        X = [
            L - prob / (1 - prob) * spike if j <= i else L + spike
            for j in range(stages + 1)
        ]
        rows.append(np.array(X))

    def avg(Y):
        return np.einsum("k,kij->ij", weights, Y)

    E = np.zeros(stages)
    S, H, C, B, M = [{} for _ in range(5)]
    for i in reversed(range(stages)):
        D = rows[i] - ell[i] * I
        check(
            np.linalg.norm(avg(D)) < 1e-12 and top(avg(D @ D)) <= d2[i] * 1.001,
            "spike variance",
        )
        check(
            np.allclose(rows[i], dagger(rows[i]))
            and np.linalg.eigvalsh(rows[i]).min() >= 0,
            "synthetic positive row squares",
        )
        Z = matrix_function(rows[i], lambda v: np.sqrt(np.maximum(0, v)))
        T = matrix_function(D, lambda v: (1 + np.maximum(0, v)) ** (-0.5))
        B[i] = I - T @ T
        S[i] = np.zeros_like(D)
        for j in range(i + 1, stages):
            S[i] += 2 ** (j - i) * (H[j] @ dagger(H[j]) + C[j] @ B[j] @ B[j] @ C[j])
        C[i] = matrix_function(S[i], lambda v: (1 + np.maximum(0, v)) ** (-0.5))
        H[i] = I - C[i] @ T
        M[i] = C[i] @ T @ Z
        E[i] = top(avg(S[i]))
        check(top(avg(dagger(H[i]) @ H[i])) <= 2 * (E[i] + d2[i]) + 1e-14, "H*H")
        check(top(avg(H[i] @ dagger(H[i]))) <= 6 * E[i] + 4 * d2[i] + 1e-14, "HH*")
        check(top(avg(C[i] @ B[i] @ B[i] @ C[i])) <= 2 * (E[i] + d2[i]) + 1e-14, "CB2C")
    check((R**2) @ E <= 6 / 23, "backward sum")
    check(
        np.linalg.eigvalsh(sum(x @ dagger(x) for x in M.values())).max() <= 16,
        "horizontal row cost",
    )
    for i in range(stages):
        for j in range(i, stages):
            W = dagger(H[j]) @ H[i]
            bound = (6 * (d2[j] + E[j])) ** 0.5 + (
                2 * (d2[i] + E[i]) * 2.0 ** (i - j)
            ) ** 0.5
            check(top(avg(dagger(W) @ W)) ** 0.5 <= bound + 1e-10, "error products")
            if j > i:
                pair = dagger(M[i]) @ M[j]
                check(
                    np.linalg.eigvalsh(pair @ dagger(pair)).max()
                    <= ell[j] + 2.0 ** (-(j - i) / 2) + 1e-10,
                    "row overlap",
                )
    check(
        max(np.linalg.norm(x - dagger(x)) for x in H.values()) > 1e-5,
        "test should see nonsymmetric errors",
    )


def agreement_checks():
    rng = np.random.default_rng(261231)

    def refl(d):
        Q, _ = np.linalg.qr(normal(rng, d, d))
        return (Q * ((-1) ** np.arange(d))) @ dagger(Q)

    # Row entries are on opposite tensor factors. Each row here has
    # two auxiliary slots. G and F have joint row square at most I.
    N, db, dc = 4, 3, 2

    def make_rows(dim, left):
        x = normal(rng, 2, N, 2, dim, dim)
        x /= np.sqrt(top((x @ dagger(x)).sum((0, 1, 2))))
        if left:
            return np.kron(x, np.eye(dc))
        return np.kron(np.eye(db), x)

    for _ in range(32):
        G = make_rows(db, True)
        F = make_rows(dc, False)
        xi = normal(rng, 2, 2, db * dc)
        ze = normal(rng, 2, 2, db * dc)
        xi[1] *= 0.03
        ze[1] *= 0.03
        J = refl(N)
        B = np.kron(refl(db), np.eye(dc))
        C = np.kron(np.eye(db), refl(dc))
        g = np.einsum("aijuv,ajv->aiu", G, xi)
        f = np.einsum("aijuv,ajv->aiu", F, ze)
        gs, fs = g.sum(0), f.sum(0)
        joint = (
            np.vdot(fs @ C.T, gs @ B.T)
            - np.vdot(J @ fs, g[1] @ B.T)
            - np.vdot(f[1] @ C.T, J @ gs)
        ).real
        exact = 0
        for a, b in product(range(2), repeat=2):
            base = np.vdot(f[b] @ C.T, g[a] @ B.T)
            minus = a * np.vdot(J @ f[b], g[a] @ B.T) + b * np.vdot(
                f[b] @ C.T, J @ g[a]
            )
            exact += (base - minus).real
            if a * b == 0:
                U = B @ G[a] - b * np.einsum("ij,jluv->iluv", J, G[a])
                V = C @ F[b] - a * np.einsum("ij,jluv->iluv", J, F[b])
                first = np.einsum("ijuv,lv->ijlu", dagger(U), ze[b])
                second = np.einsum("iluv,jv->ijlu", dagger(V), xi[a])
                check(
                    abs(np.vdot(first, second).real - (base - minus).real) < 1e-9,
                    "crossed pair identity",
                )
        check(abs(joint - exact) < 1e-9, "joint expansion")
        a0, a1 = (np.linalg.norm(x) for x in xi)
        b0, b1 = (np.linalg.norm(z) for z in ze)
        check(
            joint
            <= (a0 * a0 + b0 * b0) / 2 + 2 * (a1 * a1 + b1 * b1) + 3 * a1 * b1 + 1e-9,
            "joint agreement",
        )
        check(joint <= (a0**2 + b0**2) / 2 + 2 * (a1**2 + b1**2) + a1*b1 + 1e-9,
              "agreement after all four pairings")
        # The pointwise version of the split identity uses <q,P p> in place of h^2.
        B, C, J = (
            np.kron(np.eye(N), B),
            np.kron(np.eye(N), C),
            np.kron(J, np.eye(db * dc)),
        )
        I = np.eye(len(J))
        Mp = I - B @ C - J @ (B - C)
        Mq = I - B @ C + J @ (B - C)
        le(Mp @ Mp, 4 * Mp, "M_p")
        le(Mq @ Mq, 4 * Mq, "M_q")
        x = normal(rng, len(J))
        y = normal(rng, len(J))
        v = x + y
        left = np.vdot(v, (J @ (B + C) + B @ C - I) @ v).real / 2
        rhs = (
            np.vdot(v, J @ (C @ x + B @ y))
            - np.vdot(y, x)
            + np.vdot(y, B @ C @ x)
            - (np.vdot(x, Mp @ x) + np.vdot(y, Mq @ y)) / 2
        ).real
        check(abs(left - rhs) < 1e-9, "disagreement identity")


def arithmetic():
    # The following constants also exercise the separate scalar clipping regression.
    # Rational upper bounds on the radicals in the Schur and error sums.
    check(Q(19, 16) ** 4 < 2 and 1 + 2 * (Q(3, 7) + Q(16, 3)) < 16, "Schur constant")
    check(
        Q(49, 20) ** 2 > 6 and Q(99, 70) ** 2 > 2 and Q(71, 100) ** 2 > Q(1, 2),
        "radical bounds",
    )
    check(
        2 * Q(99, 70) * (Q(49, 20) * Q(8, 7) + Q(99, 70) * Q(100, 29)) < 23, "error sum"
    )
    check(48 < 7**2 and 26 + 2 * 7 == 40 and 7 * 7 >= 37, "squared error and alignment")
    check(
        1 + Q(1, 2) + 1008 + 2 * (28 + 1 + 6 + 144) + 9 * 40 <= 1728 <= 2 * 900,
        "auxiliary scalar clipping constant",
    )
    for n in range(2, 129):
        for m in range(1, n):
            s = n - m
            d = n + s
            check((2 * s - 2) + (d - (2 * s - 1)) + m == 2 * n - 1, "key length")
            check(
                2 ** (2 * n - 2) < 1 + 2 ** (2 * n - 2) <= 2 ** (2 * n - 1),
                "atom rounding",
            )


def check_shared_form():
    print("Shared form, continued fractions and scalar second moments")
    arithmetic()
    codes = {}
    for s in range(1, 10):
        codes[s] = hankel(s)
        print(f"s={s} invertible Hankel strings={len(codes[s])} of {1 << (2*s - 1)}")
    fields = {d: TraceField(d) for d in range(3, 10)}
    for n in range(2, 6):
        for m in range(1, n):
            s = n - m
            lab, seeds = shared_form(n, m, fields[n + s], codes[s])
            data = basis_checks(n, m, lab, seeds)
            report = f"n={n} m={m} keys={len(data) * (1 << m)}"
            if np is not None:
                report += (f" NumPy shared-form example, fixed observables,"
                           f" top eigenvalue={check_operators(n, m, data):.8f}")
            print(report)
    if np is None:
        print("NumPy absent. Skipping only the optional NumPy matrix examples.")
    else:
        overlap_checks()
        agreement_checks()
        print("Noncommuting overlap, joint agreement and disagreement checks passed.")


# Phase moments and ordered matrix products.
MOD = {1: 0x3, 2: 0x7, 3: 0xB, 4: 0x13, 5: 0x25, 10: 0x409}


def mult(a, b, n):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a >> n:
            a ^= MOD[n]
    return out


def trace(x, n):
    y = 0
    for _ in range(n):
        y ^= x
        x = mult(x, x, n)
    assert y in (0, 1)
    return y


class PhaseField:
    def __init__(self, n):
        self.n = n
        self.N = N = 1 << n
        self.R = R = range(N)
        self.mul = m = [[mult(i, j, n) for j in R] for i in R]
        assert all(sorted(row) == list(R) for row in m[1:])
        self.tr = tr = [trace(i, n) for i in R]
        self.ch = ch = [[1 - 2 * tr[m[i][j]] for j in R] for i in R]
        assert all(sum(row) == 0 for row in ch[1:])
        ones = [[1 << i for i in range(n) if y >> i & 1] for y in R]
        self.q = q = [
            [sum(tr[m[b][m[i][j]]] for i in ones[y] for j in ones[y]) % 4 for y in R]
            for b in R
        ]
        for b, x, y in product(R, repeat=3):
            assert (q[b][x ^ y] - q[b][x] - q[b][y]) % 4 == 2 * tr[m[b][m[x][y]]]
        # Count roots directly, including both degenerate coefficients.
        for h, z in product(R, repeat=2):
            freq = [0] * N
            for b in R:
                freq[m[b][h] ^ m[z][m[b][b]]] += 1
            for v in R:
                if z * h:
                    inverse = m[m[h][h]].index(1)
                    expected = 1 + ch[m[z][v]][inverse]
                elif z or h:
                    expected = 1
                else:
                    expected = N if not v else 0
                assert freq[v] == expected


def product_matrix(A, B):
    cols = list(zip(*B))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in A]


def transpose(A):
    return list(map(list, zip(*A)))


def rootfloor(a, p):
    lo, hi = 0, 1 << ((a.bit_length() + p - 1) // p)
    while lo + 1 < hi:
        t = (lo + hi) // 2
        if t**p <= a:
            lo = t
        else:
            hi = t
    assert lo**p <= a < (lo + 1) ** p
    return lo


def norm_box(A, den, steps=2):
    """M=(AA^T)^(2^steps). max diag M <= ||A||^(2^(steps+1)) <= ||M||_inf."""
    M = product_matrix(A, transpose(A))
    p = 2
    for _ in range(steps):
        M = product_matrix(M, M)
        p *= 2
    low = max(M[i][i] for i in range(len(M)))
    high = max(sum(map(abs, row)) for row in M)
    scale = 10**6

    def scaled_floor(x):
        return rootfloor((x * scale**p) // den**p, p)

    return scaled_floor(low), scaled_floor(high) + 1


def check_signed_sum(S, T, den, beta):
    """Test the overlap estimate before subtracting the success baseline."""
    signed = [[x + y for x, y in zip(a, b)] for a, b in zip(S, T)]
    low, high = norm_box(signed, den, 3)
    check(0 < low < high, "nonzero signed sum for the selected observables")
    check(Q(high, 10**6)**2 <= 1 + 3 * beta, "signed sum norm bound")


def hash_maps(n, s):
    """Seed field has degree max(m,s); first coordinates are high bits."""
    width = n - s
    k = max(width, s)
    R = range(1 << k)
    r = 1 << s
    mul = [[mult(a, b, k) for b in R] for a in R]
    assert all(sorted(row) == list(R) for row in mul[1:])
    h = [x << (k - width) for x in range(1 << width)]
    return [
        tuple((mul[u][x] ^ mul[v][mul[x][x]]) % r for x in h)
        for u, v in product(R, repeat=2)
    ]


def phase_and_hash(F):
    """Check multiset phases by the actual tables and enumerate all (u,v)."""
    N, R, m, tr = F.N, F.R, F.mul, F.tr
    # Character sums for the two independent sign seeds.
    assert [sum(1 - 2 * tr[m[a][b]] for a in R) for b in R] == [N] + [0] * (N - 1)
    classes_checked = []
    for length in range(1, 4):
        classes, labels = defaultdict(list), set()
        for indices in combinations_with_replacement(R, length):
            x, y, z = indices + (0,) * (3 - length)
            e1 = x ^ y ^ z
            e2 = m[x][y] ^ m[x][z] ^ m[y][z]
            e3 = m[m[x][y]][z]
            cube = m[x][m[x][x]] ^ m[y][m[y][y]] ^ m[z][m[z][z]]
            assert cube == (m[e1][m[e1][e1]] ^ m[e1][e2] ^ e3)
            tag = (e1, e2, cube)
            assert tag not in labels
            labels.add(tag)
            phase = tuple(sum(F.q[b][j] for j in indices) % 4 for b in R)
            assert all(phase[b] == (F.q[b][e1] - 2 * tr[m[b][e2]]) % 4 for b in R)
            classes[e1, cube].append(phase)
        # The a,c sums already cancel for different classes. Check every
        # remaining pair directly by summing the fourth roots over b.
        for group in classes.values():
            for f, g in combinations(group, 2):
                diff = [(i - j) % 4 for i, j in zip(f, g)]
                assert diff.count(0) == diff.count(2) == N // 2
        classes_checked.append(len(labels))
    for s in range(1, F.n):
        r = 1 << s
        ones = [1 << j for j in range(s, F.n)]
        parity = [bin(i).count("1") % 2 for i in R]
        tables = hash_maps(F.n, s)
        for i in range(1, N // r):
            hist = Counter(t[i] for t in tables)
            assert len(hist) == r and set(hist.values()) == {len(tables) // r}
            for j in range(1, i):
                hist = Counter((t[i], t[j]) for t in tables)
                assert len(hist) == r * r and set(hist.values()) == {
                    len(tables) // (r * r)
                }
        for T in tables:
            mz = [sum(j * parity[T[j // r] & z] for j in ones) for z in range(r)]
            for h in range(0, N, r):
                for suffix in range(r):
                    amplitude = sum(
                        1 - 2 * parity[(h & mz[z]) ^ (suffix & z)] for z in range(r)
                    )
                    assert amplitude == r * (suffix == T[h // r])
        check_phase_compression(F, s, tables)
    print(f" n={F.n} distinct multiset labels at lengths 1,2,3: {classes_checked}")


def third_moment(F, s):
    """Check the ordered third moment with noncommuting two-by-two matrices.

    Form directed entries from the actual hash for each seed. Sum triples
    selected by multiset matching, grouping identical projected hash maps.
    Compare with a second calculation using the two closed triangle words.
    """
    R = F.R
    r = 1 << s
    X = [
        ((i * i + 2) % 7 - 3, (i + 4) % 5 - 2, (3 * i + 1) % 7 - 3, (i * 3 + 2) % 5 - 2)
        for i in R
    ]

    def trans(A):
        a, b, c, d = A
        return a, c, b, d

    def times(A, B):
        a, b, c, d = A
        e, f, g, h = B
        return a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h

    def add(A, B):
        return tuple(a + b for a, b in zip(A, B))

    def scale(k, A):
        return tuple(k * a for a in A)

    def psd(A):
        a, b, c, d = A
        return a >= 0 and d >= 0 and b == c and a * d >= b * b

    V = (0, 0, 0, 0)
    for x in X:
        V = add(V, times(trans(x), x))
    q = V[0] + V[3]  # scale X by 1/sqrt(q) to get L,V <= I
    assert psd(V) and q
    xx = [[times(trans(x), y) for y in X] for x in X]
    assert any(
        times(xx[i][i], xx[j][j]) != times(xx[j][j], xx[i][i])
        for i, j in product(R, repeat=2)
    )

    def word(i, a, b, c, e, j):
        return times(times(xx[i][a], xx[b][c]), xx[e][j])

    zero = (0, 0, 0, 0)
    delta = r
    allowed = [
        (i, j)
        for i, j in product(R, repeat=2)
        if i // r != j // r and not ((i ^ j) & delta)
    ]
    maps = Counter(hash_maps(F.n, s))
    num = sum(maps.values())
    pair_total, triple_total = zero, zero
    count = 0
    for T, mult_key in maps.items():
        edges = [(i, j) for i, j in allowed if T[(i ^ j) // r] == ((i ^ j) % r)]
        # Represent an imbalance by a base-8 integer. Each multiplicity is
        # at most 3, so equality of two encodings is exact.
        balance = {(1 << (3 * i)) - (1 << (3 * j)): (i, j) for i, j in edges}
        assert len(balance) == len(edges)
        square = zero
        for t, (b, a) in balance.items():
            e, c = balance[-t]
            square = add(
                square, times(times(X[a], trans(X[b])), times(X[c], trans(X[e])))
            )
        for i in R:
            p = times(times(trans(X[i]), square), X[i])
            pair_total = add(pair_total, scale(mult_key, p))
        for t, (i, j) in balance.items():
            for t2, (b, a) in balance.items():
                last = balance.get(-t - t2)
                if last is None:
                    continue
                e, c = last
                triple_total = add(
                    triple_total, scale(mult_key, word(i, a, b, c, e, j))
                )
                count += mult_key
    pform, tform = zero, zero
    for i in R:
        for a, b in allowed:
            pform = add(pform, word(i, a, b, b, a, i))
    triangle_count = 0
    for i, j, k in product(R, repeat=3):
        if (
            len({i // r, j // r, k // r}) != 3
            or len({i & delta, j & delta, k & delta}) != 1
        ):
            continue
        tform = add(tform, word(i, i, k, k, j, j))
        tform = add(tform, word(i, k, j, i, k, j))
        triangle_count += 1
    assert scale(r, pair_total) == scale(num, pform)
    assert scale(r * r, triple_total) == scale(num, tform)
    assert count * r * r == 2 * triangle_count * num
    assert psd(add(scale(q * q, V), scale(-1, pform)))
    assert psd(add(scale(5 * q * q, V), scale(-1, tform)))
    assert psd(add(pair_total, triple_total))
    if triangle_count:
        assert tform != zero
    print(
        f" n={F.n} s={s} ordered triangle count={triangle_count} weighted third term={tform}"
    )


def phase_game(F, s):
    """Fixed observables for pair 0,1 with a two-coefficient hash and full seed a.

    Bob and Charlie use the real parts of two selected diagonal phases
    times X or Z. Character matching sums over all n bits of the linear
    phase coefficient a and all n bits of c, before key compression.
    For each matching entry the b sum uses the actual quadratic table.
    """
    N, R, mul = F.N, F.R, F.mul
    r = 1 << s
    hashes = hash_maps(F.n, s)
    labels = [i + N * mul[i][mul[i][i]] for i in R]
    group = defaultdict(list)
    for i, j in product(R, repeat=2):
        group[labels[i] ^ labels[j]].append((i, j))
    assert all(len(items) == (2 if tag else N) for tag, items in group.items())
    dim = 4 * N
    S, T, K = ([[0] * dim for _ in range(dim)] for _ in range(3))

    def axis(P, x):
        if P == 0:
            return (1 - x, 1)
        if P == 1:
            return (x, 1 - 2 * x)
        return (x, 1)

    real = (1, 0, -1, 0)
    imag = (0, 1, 0, -1)
    for idx, h in enumerate(hashes):
        y = r ^ h[1]
        z = (3 * r) ^ h[3] if N >= 4 * r else y
        B, C = idx % 2, (idx // 2) % 2
        for mat, left, right, targets in (
            (S, B, None, (y,)),
            (T, None, C, (z,)),
            (K, B, C, (y, z)),
        ):
            tag = 0
            for t in targets:
                tag ^= labels[t]
            for i, j in group[tag]:
                u, suffix = divmod(i ^ j, r)
                if h[u] != suffix or (u % 2 != int(mat is not K)):
                    continue
                num = num_i = 0
                for q in F.q:
                    e = (q[j] - q[i]) % 4
                    w = 1
                    for a in targets:
                        w *= real[q[a]]
                    num += w * real[e]
                    num_i += w * imag[e]
                assert num_i == 0
                assert num * (2 if len(targets) == 1 or y == z else 4) == N
                for x, v in product(range(2), repeat=2):
                    xx, sx = axis(left, x)
                    vv, sv = axis(right, v)
                    mat[4 * i + 2 * xx + vv][4 * j + 2 * x + v] += sx * sv * num
    den = len(hashes) * N
    assert all(mat == transpose(mat) for mat in (S, T, K))
    ST = product_matrix(S, T)
    SKT = product_matrix(product_matrix(S, K), T)
    win = [
        [(i == j) * den + S[i][j] + T[i][j] + K[i][j] for j in range(dim)]
        for i in range(dim)
    ]
    a = norm_box(ST, den**2)
    b = norm_box(SKT, den**3)
    w = norm_box(win, 4 * den, 3)
    check(0 < w[0] < w[1] < 500_000,
          "reported winning-operator upper endpoint below one half")
    assert 0 < a[0] < a[1] and r * a[1] <= 10**6
    assert b[1] <= 10**6
    check_signed_sum(S, T, den, Q(1, r))
    print(
        f" phase (full linear seed) n={F.n} s={s} labels={len(hashes) * N**3}"
        f" ST={a} SKT={b} win-op={w}"
    )


def half_constants():
    lam = Q(1, 5)
    assert (1 + 4 * lam + lam**2) / 4 <= Q(1, 2)
    assert Q(9, 8) ** 2 * (1 - lam) >= 1
    assert Q(11, 4) + Q(2, 11) + Q(1, 2) + Q(9, 8) < 5
    # Exact coefficient checks for the retained quadratic terms before averaging, with arbitrary
    # (not necessarily optimal) vectors and h^2 replaced by p*q.
    for j, B, C, p, q in product(
        (-1, 1), (Q(-1), Q(1, 3), Q(1)), (Q(-1), Q(2, 5), Q(1)), (-2, 3), (-1, 4)
    ):
        mp = 1 - B * C - j * (B - C)
        mq = 1 - B * C + j * (B - C)
        assert 0 <= mp <= 4 and 0 <= mq <= 4
        lhs = (p + q) ** 2 * (j * (B + C) + B * C - 1) / 2
        rhs = (
            (p + q) * j * (C * p + B * q)
            - p * q
            + p * q * B * C
            - (mp * p * p + mq * q * q) / 2
        )
        assert lhs == rhs


# Auxiliary polynomial hash, Walsh and trace examples, separate from the shared form.
def sign(x):
    return 1 - 2 * (bin(x).count("1") % 2)


def dot(i, j):
    return sign(i & j)


def clog(m):
    return (m - 1).bit_length()


class Field:
    # Moduli include the leading term. Multiplication permutations are checked.
    mod = (0, 3, 7, 11, 19, 37, 67, 131, 0x11B, 0x211, 0x409)

    def __init__(self, n):
        self.n = n
        self.N = 1 << n
        self.all = range(self.N)
        self.times = [[self.multiply(x, y) for y in self.all] for x in self.all]
        for x in range(1, self.N):
            check(len(set(self.times[x])) == self.N, "nonzero multiplication")
        self.tr = []
        for x in self.all:
            a, z = x, 0
            for _ in range(n):
                z ^= a
                a = self.times[a][a]
            check(a == x and z in (0, 1), "trace and Frobenius")
            self.tr.append(z)
        check(sum(self.tr) == self.N // 2, "trace nondegeneracy")

    def multiply(self, x, y):
        z = 0
        while y:
            if y & 1:
                z ^= x
            y >>= 1
            x <<= 1
            if x & self.N:
                x ^= self.mod[self.n]
        return z

    def evaluate(self, u, a):
        z = 0
        for j in reversed(range(u.bit_length())):
            z = self.times[a][z] ^ ((u >> j) & 1)
        return z


fields = {}


def field(n):
    if n not in fields:
        fields[n] = Field(n)
    return fields[n]


def xor_all(values):
    s = 0
    for x in values:
        s ^= x
    return s


def linear(cols, u):
    return xor_all(x for j, x in enumerate(cols) if u & (1 << j))


def hash_laws(n, m):
    s, h = n - m, n - m + clog(m) + 2
    r, M, f = 1 << s, 1 << m, field(h)
    check(n + m + 2 * h == 2 * n + s + 2 * clog(m) + 4, "fixed key length")
    laws = Counter()
    roots = [0] * M
    for a in f.all:
        ev = [f.evaluate(u, a) for u in range(M)]
        for u in range(1, M):
            roots[u] += int(ev[u] == 0)
        basis = [ev[1 << j] for j in range(m)]
        for b in f.all:
            cols = tuple(f.times[b][x] % r for x in basis)
            laws[cols] += 1
    total = f.N**2
    check(sum(laws.values()) == total, "seed multiplicities")
    hist = [Counter() for _ in range(M)]
    for cols, count in laws.items():
        for u in range(M):
            hist[u][linear(cols, u)] += count
    for u in range(1, M):
        check(roots[u] <= u.bit_length() - 1, "degree")
        for v in range(r):
            expected = (f.N - roots[u]) * (f.N // r) + (v == 0) * roots[u] * f.N
            check(hist[u][v] == expected, "exact probability including roots")
            check(4 * r * expected <= 5 * total, "hash variance")
    for t in range(1, s + 1):
        g = field(t)
        for u in range(1, M):
            out = Counter(g.evaluate(2 * u, a) for a in g.all)
            check(max(out.values()) <= m, "single-seed concentration")
    if m <= s:
        g = field(s)
        for u in range(1, M):
            check(set(g.times[u]) == set(range(r)), "exact multiplication hash")
    return laws, hist


def power_tables(n, m):
    """Compare the dual-basis and two-list trace algorithm with direct multiplication by the transposed hash."""
    s = n - m
    f = field(s + clog(m) + 2)
    # Coordinate vectors for x -> tr(y x), computed by the Hankel recurrence.
    moments = [f.tr[1]]
    a = 1
    for _ in range(2 * f.n - 2):
        a = f.times[a][2]
        moments.append(f.tr[a])

    def coord(y):
        return sum(
            (sum(moments[i + j] * ((y >> j) & 1) for j in range(f.n)) % 2) << i
            for i in range(f.n)
        )

    trace_row = [coord(y) for y in f.all]
    check(len(set(trace_row)) == f.N, "trace dual basis")
    for x in f.all:
        for y in f.all:
            check((dot(x, trace_row[y]) < 0) == f.tr[f.times[x][y]], "Hankel trace")
    eta = [trace_row.index(z) for z in range(1 << s)]
    k = isqrt(m - 1) + 1
    for alpha in f.all:
        power = [1]
        for j in range(m):
            power.append(f.times[alpha][power[-1]])
        # Reduced inputs g=eta_z gamma range over the entire field.
        for g in f.all:
            giant = g
            for i in range(k):
                for j in range(k):
                    if k * i + j >= m:
                        break
                    left = dot(trace_row[giant], power[j])
                    right = 1 - 2 * f.tr[f.times[g][power[k * i + j]]]
                    check(left == right, "two-list product")
                giant = f.times[giant][power[k]]
        for z in range(1 << s):
            check(
                f.tr[f.times[alpha][eta[z]]] == (dot(alpha, z) < 0),
                "truncated vector functional",
            )


def phase_tables(n):
    f = field(n)
    mul, tr, I = f.times, f.tr, f.all
    cube = [mul[mul[x][x]][x] for x in I]
    labels = {(x ^ y, cube[x] ^ cube[y]) for x, y in combinations(I, 2)}
    check(len(labels) == f.N * (f.N - 1) // 2, "Gold Sidon labels")
    real, fourth = [], []
    for c in I:
        d = [tr[c]]
        pow_t = 1
        for _ in range(3 * n - 3):
            pow_t = f.multiply(pow_t, 2)
            d.append(tr[mul[c][pow_t]])
        for j in range(n, len(d)):
            check(
                d[j] == xor_all(d[j - n + i] for i in range(n) if (f.mod[n] >> i) & 1),
                "phase recurrence",
            )
        rc, qc = [], []
        for y in I:
            on = [i for i in range(n) if (y >> i) & 1]
            bit = tr[mul[c][cube[y]]]
            check(
                sum(d[2 * i + j] for i in on for j in on) % 2 == bit,
                "quadratic circuit",
            )
            rc.append(2 * bit)
            qc.append(sum(d[i + j] for i in on for j in on) % 4)
        for x, y in product(I, repeat=2):
            check(
                (qc[x ^ y] - qc[x] - qc[y]) % 4 == 2 * tr[mul[c][mul[x][y]]],
                "fourth-root polar identity",
            )
        real.append(rc)
        fourth.append(qc)
    # Equal nonzero difference is forced by pad + graph. Direct character sums.
    for J in range(1, f.N):
        for x in I:
            for y in range(x, f.N):
                for table, ordered in ((real, False), (fourth, True)):
                    vals = Counter(
                        (q[x ^ J] - q[x] - q[y ^ J] + q[y]) % 4 for q in table
                    )
                    keep = x == y or (not ordered and x ^ y == J)
                    check(
                        vals[0] - vals[2] == f.N * keep and vals[1] == vals[3],
                        "phase covariance and orientation",
                    )
    return real, fourth


def check_blocks(n, m, laws, hist):
    s, M, N = n - m, 1 << m, 1 << n
    r = 1 << s
    walsh = [sum(dot(t, z) for z in range(r)) for t in range(r)]
    check(walsh == [r] + [0] * (r - 1), "suffix characters")
    char = [sum(dot(t, w) for w in range(M)) for t in range(M)]
    check(char == [M] + [0] * (M - 1), "pad characters")
    for cols in laws:
        mz = [sum((dot(x, z) < 0) << j for j, x in enumerate(cols)) for z in range(r)]
        perm = [((x ^ mz[z]) << s) | z for x in range(M) for z in range(r)]
        check(sorted(perm) == list(range(N)), "all message blocks")
        check(
            all((y >> s) ^ mz[y % r] == x // r for x, y in enumerate(perm)),
            "decryption",
        )
        for u in range(M):
            t = linear(cols, u)
            check(all(dot(u, mz[z]) == dot(t, z) for z in range(r)), "transpose")
            for v in range(r):
                check(
                    sum(dot(u, mz[z]) * dot(v, z) for z in range(r)) == r * (v == t),
                    "Walsh sum from inputs",
                )
    # Both F and A, for every distinct pair and difference.
    counts = sum(laws.values())
    for x0, x1 in combinations(range(M), 2):
        totals = [0, 0]
        for j in range(1, N):
            u, v = j >> s, j % r
            for b, e in enumerate((1, -1)):
                amp = (dot(x0, u) + e * dot(x1, u)) // 2
                actual = amp**2 * hist[u][v]
                expected = hist[u][v] if u and dot(x0 ^ x1, u) == e else 0
                check(actual == expected and 4 * r * actual <= 5 * counts, "F/A entry")
                totals[b] += N * actual
        check(
            totals == [counts * N * (M // 2 - 1), counts * N * M // 2],
            "Frobenius masses",
        )
    check(N * N // (2 * r) == (M // 2) ** 2 * 2 * r, "whole signed support test")
    check((N * N // 2).bit_length() == 2 * n, "fair-bit rounding")


def mat_vec_product(cols, z):
    return sum(int(dot(c, z) < 0) << i for i, c in enumerate(cols))


def gauss(exponents):
    """Sum powers of i as a pair of integers."""
    counts = [0] * 4
    for e in exponents:
        counts[e % 4] += 1
    return (counts[0] - counts[2], counts[1] - counts[3])


def rank_test(n, m, ph, w, mz, edges, entries):
    """Check A applied to every conjugated basis column, including the kernel."""
    N, r = 1 << n, 1 << (n - m)
    rows = [[] for _ in range(N)]
    for k, shift in entries[1].items():
        i, j = edges[k]
        d = (shift + ph[j] - ph[i]) % 4
        rows[i].append((j, d))
        rows[j].append((i, -d))
    c = 1 << (m - 1)
    check(sum(map(len, rows)) == 2 * r * c * c, "full support Frobenius norm")
    for x, z in product(range(1 << m), range(r)):
        j = ((x ^ w ^ mz[z]) << (n - m)) | z
        v = [(ph[i] + 2 * (dot(i, j) == -1)) % 4 for i in range(N)]
        eigenvalue = c * ((x == 0) - (x == 1))
        for i, row in enumerate(rows):
            # The extra v_i factor converts the i-th output to a real integer.
            check(
                gauss(t + v[i] - v[l] for l, t in row) == (eigenvalue, 0),
                "A conjugate eigenvector",
            )
        if x == 0:
            check(
                gauss(t + v[i] - v[l] for i, row in enumerate(rows) for l, t in row)
                == (N * c, 0),
                "rank-one test",
            )


def direct(n, m, tables, laws, hist):
    # Build scaled (N/r) Q_x^T from both actual columns, independently of the entry formula.
    s, N, M = n - m, 1 << n, 1 << m
    r = 1 << s
    edges = list(combinations(range(N), 2))
    shifts = [i ^ j for i, j in edges]
    pad_count = sum(laws.values()) * N * M
    for tab, ordered in zip(tables, (False, True)):
        means, cov = Counter(), Counter()
        finite_grams = 0
        for cols, copies in laws.items():
            mz = [mat_vec_product(cols, z) for z in range(r)]
            for w in range(M):
                # Integer Walsh contribution, before the phase.
                entries = [{}, {}]
                for k, (i, j) in enumerate(edges):
                    J = i ^ j
                    u, v = J >> s, J % r
                    pair = []
                    for x in (0, 1):
                        t = sum(dot(J, ((x ^ w ^ mz[z]) << s) | z) for z in range(r))
                        check(
                            t == r * dot(u, x ^ w) * (linear(cols, u) == v),
                            "direct entry",
                        )
                        pair.append(t // r)
                    for b, e in enumerate((1, -1)):
                        t = (pair[0] + e * pair[1]) // 2
                        if t:
                            entries[b][k] = 2 * (t == -1)
                for ph in tab:
                    rank_test(n, m, ph, w, mz, edges, entries)
                    finite_grams += copies
                    for b, d in enumerate(entries):
                        support = [
                            (k, (t + ph[edges[k][1]] - ph[edges[k][0]]) % 4)
                            for k, t in d.items()
                        ]
                        for k, p in support:
                            means[b, k, p] += copies
                            for l, q in support:
                                cov[b, k, l, 0, (p - q) % 4] += copies
                                cov[b, k, l, 1, (p + q) % 4] += copies
        check(finite_grams == pad_count, "all keys counted")
        for b, k in product(range(2), range(len(edges))):
            for e in (0, 1):
                check(means[b, k, e] == means[b, k, e + 2], "both mean components")
            u, v = shifts[k] >> s, shifts[k] % r
            weight = hist[u][v] * N * M if u and u % 2 == b else 0
            for l, rev in product(range(len(edges)), range(2)):
                expected = weight if k == l and not (ordered and rev) else 0
                z = [cov[b, k, l, rev, h] for h in range(4)]
                check(z[0] - z[2] == expected and z[1] == z[3], "direct covariance")
        print(
            "  direct F,A means + both orientations:",
            pad_count,
            "keys,",
            "fourth-root" if ordered else "cubic",
        )


# Integer 2 by 2 matrices, in row order. Dot products use the ordinary trace.
I2, X2, Z2 = (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 0, -1)
ZERO = (0,) * 4


def add(*xs):
    return tuple(map(sum, zip(*xs))) if xs else ZERO


def scale(t, x):
    return tuple(t * a for a in x)


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def adj(x):
    return x[0], x[2], x[1], x[3]


def mul(x, *ys):
    a, b, c, d = x
    for e, f, g, h in ys:
        a, b, c, d = a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h
    return a, b, c, d


def tr(x):
    return x[0] + x[3]


def sq(x):
    return sum(v * v for v in x)


def psd(x):
    return x[1] == x[2] and min(x[0], x[3], x[0] * x[3] - x[1] ** 2) >= 0


def trace_example(tables, laws, hist, balanced):
    # n=3,m=2. Left and right actions on 2 by 2 matrices commute.
    # These vectors do not have the reference marginal I/8 of a splitter state.
    # The symbolic scale of X_i is 1/sqrt(D), common weight scale cancels.
    D = 8 if balanced else 128
    a = (1, 0, 0, 2) if balanced else (3, 1, 1, 2)
    b = (2, 0, 0, 1) if balanced else (4, -1, -1, 2)
    if balanced:
        X = [(0, int(i != 0) * dot(i, 3), int(i != 7) * dot(i, 5), 0) for i in range(8)]
    else:
        X = [(i % 3 - 1, dot(i, 2), int(i % 4 == 1), dot(i, 7)) for i in range(8)]
    p, q = [mul(x, b) for x in X], [mul(a, x) for x in X]
    psi = list(map(add, p, q))
    E = [(i, i, 1) for i in range(8)]

    def lj(g):
        return (
            add(*(scale(t, mul(X[j], b, adj(X[i]))) for i, j, t in g)),
            add(*(scale(t, mul(adj(X[i]), a, X[j])) for i, j, t in g)),
        )

    def form(v, g, y, u=I2, w=I2):
        return sum(t * tr(mul(adj(v[i]), u, y[j], w)) for i, j, t in g)

    L, J = lj(E)
    ha, hb = sub(scale(D, a), L), sub(scale(D, b), J)
    rho = add(*(mul(x, adj(x)) for x in psi))
    sig = add(*(mul(adj(x), x) for x in psi))
    B = add(*(mul(adj(x), x) for x in X))
    C = add(*(mul(x, adj(x)) for x in X))
    Da, Db = tr(mul(a, C, a, C)), tr(mul(b, B, b, B))
    en = tr(rho)
    z = form(q, E, p)
    check(z == tr(mul(a, L)) == tr(mul(b, J)), "common trace")
    check(en == form(p, E, p) + form(q, E, q) + 2 * z, "split")
    check(psd(ha) and psd(hb), "positive balance residuals")
    if balanced:
        # Positive definite marginals allow delta=0. Before common rescaling,
        # rho/D=(7/2)a^2, sig/D=(7/2)b^2, lambda^2=1/14.
        lam2 = Q(1, 14)
        check(ha == a and hb == b and B == C == scale(7, I2), "saddle")
        for weight, marginal, h in ((a, rho, ha), (b, sig, hb)):
            whw = mul(weight, h, weight)
            check(
                scale(D, mul(whw, whw))
                == scale(lam2**3, mul(marginal, marginal, marginal)),
                "squared positive saddle equation",
            )
            check(
                psd(sub(scale(D, mul(weight, weight)), scale(lam2, marginal))),
                "marginal domination",
            )
            check(sq(h) <= D * tr(mul(weight, h)) <= D * lam2 * en, "penalty bound")
        for val, part in ((Da, q), (Db, p)):
            check(
                val <= D * (2 * form(part, E, part) / lam2 + 4 * lam2 * en),
                "trace variance cost",
            )
    else:
        check(p != q and mul(a, L) != mul(L, a), "noncentral trace test")
    total = sum(laws.values()) * 8 * 4
    bA, bF = [
        max(
            Q(2 * hist[u][v], sum(laws.values()))
            for u in range(1, 4)
            for v in range(2)
            if u % 2 == bit
        )
        for bit in (1, 0)
    ]
    stats = Counter()
    axes = set()
    for cols, copies in laws.items():
        for c, ph in enumerate(tables[0]):
            for pad in range(4):
                u = scale(dot(c ^ pad, 5), (X2, Z2)[(cols[0] ^ pad ^ c) % 2])
                v = scale(dot((c >> 1) ^ pad, 3), (X2, Z2)[(cols[1] ^ (c >> 1)) % 2])
                axes.add((abs(u[0]), abs(v[0])))
                P, A = [], []
                for i in range(8):
                    for d in range(4):
                        j = i ^ (2 * d + linear(cols, d))
                        t = dot(pad, d) * (-1 if ph[i] != ph[j] else 1)
                        (A if d % 2 else P).append((i, j, t))
                lp, jp = lj(P)
                lf, jf = sub(lp, L), sub(jp, J)
                stats["variance L"] += copies * sq(lf)
                stats["variance J"] += copies * sq(jf)
                stats["mean L"] += copies * tr(mul(ha, lf))
                stats["mean J"] += copies * tr(mul(hb, jf))
                Ua, Vb = mul(u, a, u), mul(v, b, v)
                Kcross = form(q, P, p, u, v)
                upper = tr(mul(Ua, lp)) + tr(mul(Vb, jp))
                # P^2=2P here. Check the full square in the agreement bound using Z=P X / sqrt(2).
                PX = [
                    add(*(scale(t, X[j]) for i, j, t in P if i == l)) for l in range(8)
                ]
                err = [sub(mul(u, x), mul(x, v)) for x in PX]
                check(
                    2 * (upper - 2 * Kcross)
                    == sum(tr(mul(adj(x), a, x, b)) for x in err),
                    "weighted agreement square",
                )
                for r0, r1, g, dev, h0 in ((a, Ua, lp, lf, ha), (b, Vb, jp, jf, hb)):
                    y = sub(r1, r0)
                    check(
                        2 * D * tr(mul(y, g)) <= sq(sub(dev, h0)),
                        "quadratic absorption",
                    )
                ss = form(q, A, psi, u)
                tt = form(p, A, psi, I2, v)
                stats["S"] += copies * ss
                stats["T"] += copies * tt
                stats["K"] += copies * Kcross
                value = (
                    form(psi, A, psi, u)
                    + form(psi, A, psi, I2, v)
                    + form(psi, P, psi, u, v)
                )
                weight = form(psi, P, psi)
                stats["weight"] += copies * weight
                stats["adv4"] += copies * (value - weight)
                joint8 = 0
                for e in (-1, 1):
                    both = P + [(i, j, e * t) for i, j, t in A]
                    joint8 += form(
                        psi, both, psi, add(I2, scale(e, u)), add(I2, scale(e, v))
                    )
                check(joint8 == 2 * (value + weight), "joint effects expansion")
                check(
                    value - weight <= 2 * (ss + tt + Kcross - form(q, P, p)),
                    "two diagonal orders",
                )
    check(
        len(axes) == 4 and stats["weight"] == total * en,
        "noncommuting choices and mean",
    )
    check(stats["mean L"] == stats["mean J"] == 0, "centered deviations")
    check(
        stats["variance L"] <= total * bF * Db
        and stats["variance J"] <= total * bF * Da,
        "both centered scalar estimates",
    )
    check(stats["S"] ** 2 <= total**2 * bA * sq(a) * tr(mul(sig, B)), "S endpoint")
    check(stats["T"] ** 2 <= total**2 * bA * sq(b) * tr(mul(rho, C)), "T endpoint")
    check(
        4 * D * (stats["K"] - total * z) <= total * (sq(ha) + sq(hb) + bF * (Da + Db)),
        "agreement",
    )
    if balanced:
        check(
            stats["S"] ** 2 * lam2 * D <= total**2 * bA * sq(a) * form(p, E, p),
            "S bound with marginal",
        )
        check(
            stats["T"] ** 2 * lam2 * D <= total**2 * bA * sq(b) * form(q, E, q),
            "T bound with marginal",
        )
    check(
        stats["adv4"] <= 2 * (stats["S"] + stats["T"] + stats["K"] - total * z),
        "combination",
    )
    print(
        "  exact moving support:",
        "saddle" if balanced else "noncentral",
        "test-vector expectation",
        Q(1, 2) + Q(stats["adv4"], 4 * total * en),
    )


def scalar_constants():
    # v=(1,i)/sqrt(2), A has off-diagonal entries i and -i.
    check(gauss((1 - 1, 3 + 1)) == (2, 0), "bilinear rank-one array")
    check(gauss((1 + 1, 3 + 1)) == (0, 0), "conjugation regression")
    for n in range(1, 201):
        d = 1 << n
        check((d * d // 2).bit_length() == 2 * n, "centering and key rounding")
        if n >= 2:
            threshold = 1 + Q(2 * d * d, 5)
            assert (1 << (2 * n - 2)) < threshold <= (1 << (2 * n - 1))
        for s in range(1, n):
            m = n - s
            for real in (0, 1):
                if s >= 4 * clog(m) + 4 + 4 * real:
                    t = (3 * s + 3) // 4 + clog(m) + real
                    check(
                        t < s and n + m + t == 2 * n - s // 4 + clog(m) + real,
                        "sub-2n cost",
                    )
                    check(
                        (m << real) ** 4 << (3 * s) <= 1 << (4 * t), "quarter exponent"
                    )
            beta = Q(5, 2 * (1 << s))
            check((1 + 3 * beta < 4) == (s >= 2), "real threshold")
            check(1 + 3 * beta / 2 < 4, "complex threshold")
            check((beta < Q(1, 8)) == (s >= 5), "auxiliary scalar threshold")
    for j in range(1, 257):
        t = Q(j, 512)
        # sqrt(beta)/lambda=t and lambda^2=t.
        full = (1 + 2 * t) * t / 4 + t / 4 + t**3 / (4 * t) + t**4
        check(full == t / 2 + 3 * t * t / 4 + t**4 <= t, "cost polynomial")
    check(full == Q(1, 2), "endpoint")


def check_auxiliary_hashes():
    for n in range(2, 7):
        tables = phase_tables(n)
        for m in range(1, n):
            laws, hist = hash_laws(n, m)
            check_blocks(n, m, laws, hist)
            power_tables(n, m)
            if (n, m) in ((3, 2), (4, 2)):
                direct(n, m, tables, laws, hist)
            if (n, m) == (3, 2):
                for balanced in (True, False):
                    trace_example(tables, laws, hist, balanced)
        print("n =", n, "all m < n passed")


# Key counts and concentration estimates.
def check_small_cases():
    # Exact squared Bloch best responses for one qubit, one fair key bit
    # and the same two axes with an independent pad.
    z, x = (0, 0, 1), (1, 0, 0)
    neg = lambda a: tuple(-u for u in a)
    for axes, secret, bias2 in [
        ((z,), False, Q(1, 4)),
        ((z, neg(z)), True, Q(1, 4)),
        ((z, x), False, Q(1, 8)),
        ((z, neg(z), x, neg(x)), True, Q(1, 8)),
    ]:
        sums = list(zip(*axes))
        assert all(sum(line) == 0 for line in sums) == secret
        best = max(
            sum(sum(c * u for c, u in zip(e, line)) ** 2 for line in sums)
            for e in it.product((-1, 1), repeat=len(axes))
        )
        assert Q(best, 4 * len(axes) ** 2) == bias2

    # Saturated pair trace and the controlled rank obstruction.
    N, r = 16, 2
    assert N * N // (2 * r) == 64 and 1 + N * N // (2 * r) * r == 129
    for n in range(2, 5):
        N = 2**n
        for h in (1, 2):
            if N < 2 * h + 1:
                continue
            labels = set()
            for A in it.combinations(range(N), h + 1):
                for B in it.combinations(set(range(N)) - set(A), h):
                    labels.add(
                        tuple(sorted((x, 1) for x in A))
                        + tuple(sorted((x, -1) for x in B))
                    )
            # Python 3.8 introduced math.comb.
            assert len(labels) == math.comb(N, h + 1) * math.comb(N - h - 1, h)
    print("One-qubit costs and covariance obstructions passed")


def check_scalar():
    for n in range(1, 11):
        N = 1 << n
        for m in range(1, n + 1):
            r = N >> m
            B = N // (2 * r)
            assert B * r * r <= Q(N * N, B)
            assert Q(N * N - B, N * N - 1) >= Q(1, 2)
            if B > 1:
                assert Q(N * N - 1, B - 1) <= Q(2 * N * N, B)
            aa = Q(1)
            for k in range(1, 10):
                aa *= Q(2 * k - 1, N + 2 * k - 1)
                assert aa <= Q(math.prod(range(1, 2 * k, 2)), N**k)
            for L in {1, r, 2 * r}:
                # Auxiliary loose tail estimate. Lemma 27 is checked separately.
                assert 1 + m + L * B + 6 * N < Q(25 * (N + L * (1 << m)), 2)
    assert 2 - 3 * (Q(1, 8) + 4 * Q(1, 32)) >= 1
    for j in range(1001):
        u = Q(j, 50)
        assert max(0, u - 1) ** 2 <= u**4 / 16
    print("Scalar tails, Gram normalizations and key-bound constants passed")


def check_list_exponent():
    """Appendix E, Lemma 27: bound the log prefactor by 5N + LM/2."""
    # Positive Taylor terms certify ln 2 < 7/10 and ln 9 < 11/5.
    for x, target in ((Q(7, 10), 2), (Q(11, 5), 9)):
        assert sum(x**j / math.factorial(j) for j in range(11)) > target
    cases = 0
    for n in range(2, 257):
        N = 1 << n
        for m in range(1, n):
            M, r = 1 << m, 1 << (n - m)
            lengths = {1, r, 2*r}
            if r >= 8:
                lengths.add(r // 8)
            for L in lengths:
                # Multiply (1+m) ln 2 + 2N ln 9 + (LM/2) ln 2 by 20.
                LM = L * M
                assert 14*(1+m) + 88*N + 7*LM < 100*N + 10*LM, (n, m, L)
                cases += 1
    assert cases == 129798
    print(f"Lemma 27 strict union bound: {cases} integer comparisons passed.")


# Further finite identities for comparison and regression testing.
def incidence(F, s, skew):
    """Check both sets directly, without the quadratic counting formula."""
    R, N, mul, ch = F.R, F.N, F.mul, F.ch
    r, d = 1 << s, 2 << s
    S, U = range(r), range(0, N, r)
    weights = [1] * N
    if skew:
        weights = [8 * r] * N
        weights[0] += 1
        weights[1] -= 1
    den = sum(weights)
    bias = max(abs(sum(w * t for w, t in zip(weights, row))) for row in ch[1:])
    assert 8 * r * bias <= den
    annihilator = [a for a in R if all(ch[a][z] == 1 for z in S)]
    table = [tuple(ch[a][t] for t in U) for a in annihilator]
    assert len(table) == len(U)
    for i, a in enumerate(table):
        for j, b in enumerate(table):
            assert sum(x * y for x, y in zip(a, b)) == len(U) * (i == j)
    primal = [[0] * N for _ in R]
    for b, u in product(R, repeat=2):
        c = (mul[b][b] ^ u) or 1
        assert sorted(mul[c][t ^ z] for t in U for z in S) == list(R)
        for h in range(1, N):
            if mul[c][h] in annihilator:
                primal[h][mul[b][h]] += weights[u]
    top = max(map(max, primal))
    assert r * top <= den + r * bias
    dual_max = 0
    for delta in U[1:]:
        D = list(S) + [delta ^ z for z in S]
        dual = [[0] * N for _ in R]
        for b, u in product(R, repeat=2):
            c = (mul[b][b] ^ u) or 1
            H = [h for h in R if mul[h][c] in annihilator and ch[mul[h][c]][delta] == 1]
            assert len(H) * d == N
            perp = [a for a in R if all(ch[h][a] == 1 for h in H)]
            assert sorted(mul[c][z] for z in D) == perp
            for h in R:
                row = dual[h]
                bh = mul[b][h]
                for a in perp:
                    row[bh ^ a] += weights[u]
        assert dual[0][0] == N * den
        dual[0][0] = 0
        peak = max(map(max, dual))
        assert peak <= (d + 1) * den + (d - 1) * bias
        assert 8 * r * (peak - d * den) <= 9 * d * den
        dual_max = max(peak, dual_max)
    return Q(top, den), Q(dual_max, den)


def ordered(F, s):
    """Verify the reshuffling of the field coefficients entrywise, using Gaussian integer pairs."""
    N, R, m, tr, ch = F.N, F.R, F.mul, F.tr, F.ch
    r = 1 << s
    d = 2 * r

    # Delta has just one new coordinate, so D is range(d).
    def entry(h, l, i, j):
        if i != j ^ h:
            return None
        return (tr[m[h][l]] + 2 * tr[m[l][j]]) % 4

    def coeff(labels, i, j, b, a):
        re = im = 0
        for h, l in labels:
            e, f = entry(h, l, i, j), entry(h, l, b, a)
            if e is None or f is None:
                continue
            re += (1, 0, -1, 0)[(e + f) % 4]
            im += (0, 1, 0, -1)[(e + f) % 4]
        return re, im

    for slope in R:
        c = (m[slope][slope] ^ 1) or 1
        H = [(h, m[slope][h]) for h in R if all(ch[m[h][c]][z] == 1 for z in range(d))]
        dual = [
            (h, l)
            for h, l in product(R, repeat=2)
            if all(ch[h][v] == ch[l][u] for u, v in H)
        ]
        assert len(H) * len(dual) == N * N
        for i, j, b, a in product(R, repeat=4):
            re, im = coeff(H, i, j, b, a)
            assert (re * d, im * d) == coeff(dual, i, a, b, j)


def field_game(F, s):
    """Auxiliary field example with fixed observables, built from amplitudes.

    Q^T entry times N is a Gaussian integer. A conjugate-paired mask
    choice for observables makes every imaginary numerator cancel exactly.
    """
    N, R, m, ch, q = F.N, F.R, F.mul, F.ch, F.q
    r, d = 1 << s, 2 << s
    U = range(0, N, r)
    pair = (N - r, (N - r) ^ r)
    axes = set()
    # B,C indexed by X (0) or Z (1). Accumulate N by N coefficients.
    acc = [[[0] * (N * N) for _ in range(2)] for _ in range(8)]
    secrecy = [[0] * (N * N) for _ in pair]
    count = 0
    for b in R:
        rt = next(i for i in R if m[i][i] == b)
        # q_b(y) mod 2 = tr(sqrt(b) y)
        assert all(q[b][i] % 2 == F.tr[m[rt][i]] for i in R)
        phases = [(q[b][j] - q[b][i]) % 4 for i, j in product(R, repeat=2)]
        for u in R:
            c = (m[b][b] ^ u) or 1
            translate = m[c].index(rt) & -r
            # Walsh sums of suffix labels, indexed by i xor j.
            Walsh = [sum(ch[m[c][z]][h] for z in range(r)) for h in R]
            assert Walsh[0] == r
            assert set(Walsh) <= {0, r}
            for t in U:
                canonical = min(t, t ^ translate)
                code = (
                    13 * (b + 1)
                    + 19 * u
                    + 7 * (canonical // r)
                    + 5 * b * u
                    + 11 * (canonical // r) * c
                )
                a, f = (code // 3) % 2, (code // 7) % 2
                sb, sc = (-1) ** ((code // 11) % 2), (-1) ** ((code // 17) % 2)
                axes.add((a, f))
                labels = [m[c][x ^ t] for x in pair]
                # Sum rank-one amplitudes over z directly for each difference.
                rows = [[ch[label][h] * Walsh[h] for h in R] for label in labels]
                for x, label, row in zip(pair, labels, rows):
                    assert all(
                        row[h] == sum(ch[m[c][x ^ t ^ z]][h] for z in range(r))
                        for h in R
                    )
                count += 1
                for h in R:
                    first, second = rows[0][h], rows[1][h]
                    if not first and not second:
                        continue
                    assert (first + second) % d == (first - second) % d == 0
                    P, A = (first + second) // d, (first - second) // d
                    assert abs(P) + abs(A) == 1
                    for i in R:
                        j = i ^ h
                        idx = i * N + j
                        e = phases[idx]
                        sign = 1 - 2 * (e >> 1)
                        comp = e & 1
                        acc[a][comp][idx] += sign * sb * A
                        acc[2 + f][comp][idx] += sign * sc * A
                        acc[4 + 2 * a + f][comp][idx] += sign * sb * sc * P
                        # Checking each off-diagonal coefficient before the phase.
                        secrecy[0][idx] += first
                        secrecy[1][idx] += second
            # Stronger than the aggregate check: cancellation for each b,u.
            for sec in secrecy:
                for i in R:
                    sec[i * N + i] -= N
                assert not any(sec)
    assert count == N * N * len(U) and len(axes) == 4
    assert all(not any(z[1]) for z in acc)
    dim = 4 * N
    S, T, K = ([[0] * dim for _ in range(dim)] for _ in range(3))

    def action(axis, bit):
        if axis is None:
            return bit, 1
        return (1 ^ bit, 1) if axis == 0 else (bit, 1 - 2 * bit)

    for slot, (vals, _) in enumerate(acc):
        if slot < 2:
            dest, B, C = S, slot, None
        elif slot < 4:
            dest, B, C = T, None, slot - 2
        else:
            dest, B, C = K, (slot - 4) // 2, slot % 2
        for i, j in product(R, repeat=2):
            coef = vals[i * N + j]
            if coef:
                for x, y in product(range(2), repeat=2):
                    xx, bx = action(B, x)
                    yy, cy = action(C, y)
                    dest[4 * i + 2 * xx + yy][4 * j + 2 * x + y] += bx * cy * coef
    assert all(M == transpose(M) for M in (S, T, K))
    assert any(
        K[i][j] for i, j in product(range(dim), repeat=2) if i // 4 != j // 4
    ) == (N > d)
    ST = product_matrix(S, T)
    SKT = product_matrix(product_matrix(S, K), T)
    win = [
        [count * (i == j) + S[i][j] + T[i][j] + K[i][j] for j in range(dim)]
        for i in range(dim)
    ]
    a, b = norm_box(ST, count**2), norm_box(SKT, count**3)
    w = norm_box(win, 4 * count, 3)
    check(0 < w[0] < w[1] < 500_000,
          "reported winning-operator upper endpoint below one half")
    beta = Q(9, 8 * r)
    assert a[0] > 0 and b[0] > 0
    assert Q(a[1], 10**6) <= beta
    assert Q(b[1], 10**6) <= 1
    check_signed_sum(S, T, count, beta)
    print(f" auxiliary field n={F.n} s={s} labels={count} ST={a} SKT={b} win-op={w}")


def compressed_offset():
    """n=32, s=2 uses k0=10. Enumerate all 2^20 seeds.

    Check sample parities directly, including a degree-31 polynomial with
    nontrivial root set, against the independent root-count prediction.
    """
    n, s = 32, 2
    k = s + 3 + (n - 1).bit_length()
    assert 2 * k == 20 < n
    R = range(1 << k)
    assert sorted(mult(2, v, k) for v in R) == list(R)
    # Certify irreducibility by counting the orbit of a primitive element.
    x, seen = 1, set()
    for _ in range((1 << k) - 1):
        seen.add(x)
        x = mult(x, 2, k)
    assert len(seen) == (1 << k) - 1 and x == 1
    tr = [trace(v, k) for v in R]
    masks = (1, 2, 0x80000001, 0x80000000, 0x4A312C89, 0xFFFFFFFF)
    roots = [0] * len(masks)
    parity_sum = [0] * len(masks)
    parity = [1 - 2 * (bin(y).count("1") % 2) for y in range(65536)]
    for v in R:
        columns = [0] * k
        power = 1
        evaluations = [0] * len(masks)
        for j in range(n):
            for i in range(k):
                columns[i] |= tr[mult(1 << i, power, k)] << j
            for i, mask in enumerate(masks):
                if mask >> j & 1:
                    evaluations[i] ^= power
            power = mult(power, v, k)
        for i, val in enumerate(evaluations):
            roots[i] += val == 0
        offsets = [0]
        for col in columns:
            offsets.extend([y ^ col for y in offsets])
        assert len(offsets) == 1 << k
        for i, mask in enumerate(masks):
            parity_sum[i] += sum(
                parity[(y & mask) & 65535] * parity[(y & mask) >> 16] for y in offsets
            )
    for degree_mask, total, zero_count in zip(masks, parity_sum, roots):
        assert total == zero_count * (1 << k)
        assert zero_count < degree_mask.bit_length()
        assert abs(total) * (8 << s) <= 1 << (2 * k)
    print(" n=32 s=2 offset seeds=1048576, sample polynomial root counts", roots)


def check_row_constants():
    # Upper bound every increasing power of delta at delta=1/12.
    d = Q(1, 12)
    y = Q(29, 100)  # sqrt(delta)
    assert y * y >= d
    assert Q(1, 2) + d / 4 + 1 + Q(1, 4) + 1 <= 3
    assert y / 4 + Q(1, 2) <= Q(4, 5) ** 2
    assert 1 + d * y <= Q(11, 10) ** 2
    assert Q(5, 32) * (1 + y + d**3 * y) <= Q(1, 2) ** 2
    assert d * y + y <= Q(3, 5) ** 2
    assert (Q(1, 4) - d**2 * (1 + y)) ** 2 >= d * y * (1 + y)
    assert Q(1, 4) > d**2 * (1 + y)
    assert sum([Q(4, 5), Q(11, 10), Q(1, 2), Q(8, 5), Q(1, 2)]) == Q(9, 2)
    assert Q(3, 2) ** 2 >= 2 and Q(1, 5) ** 2 >= d * y
    assert Q(1, 5) + 3 + Q(9, 2) * Q(3, 2) + Q(81, 4) * d < 12
    assert (Q(9, 8 << 13) ** 2) * 12**7 < 1 <= (Q(9, 8 << 12) ** 2) * 12**7


def obstructions(F):
    # n=4, r=2, D={0,1,2,3}, h=1. No offset.
    R, m, ch = F.R, F.mul, F.ch
    D = range(4)
    l = next(y for y in R[1:] if all(ch[y][z] == 1 for z in D))
    count = sum((l ^ b) in {m[m[b][b] or 1][z] for z in D} for b in R)
    assert count == 7 + int(l in D) and count > Q(5) + Q(3, 16)
    # A fixed multiplier gives a single Pauli covariance eigenvalue 1.
    h = next(y for y in R[1:] if ch[y][1] == 1 and ch[y][2] == -1)
    vals = [
        sum(ch[h][a ^ t ^ z] * (1 if a == 0 else -1) for z in range(2) for a in (0, 2))
        // 4
        for t in range(0, 16, 2)
    ]
    assert sum(vals) == 0 and sum(v * v for v in vals) == len(vals)
    # Abstract agreement inequality with ST=0.
    a, b, k = Q(2, 5), Q(3, 10), Q(1, 2)
    assert (1 - k) ** 2 - a * a - b * b == 0
    assert 1 + k - a - b >= 0 and a * b * a == Q(6, 125)
    assert (1 + a + k + b) / 4 == Q(11, 20)
    print(" no-offset witness (h,l), corrected root count:", (1, l), count)


def cycles(p):
    todo = set(range(len(p)))
    ans = []
    while todo:
        i = start = min(todo)
        size = 0
        while i in todo:
            todo.remove(i)
            i = p[i]
            size += 1
        assert i == start
        ans.append(size)
    return tuple(sorted(ans))


def solve(A, b):
    n = len(b)
    a = [list(map(Q, row)) + [Q(y)] for row, y in zip(A, b)]
    for j in range(n):
        i = next(i for i in range(j, n) if a[i][j])
        a[i], a[j] = a[j], a[i]
        d = a[j][j]
        a[j] = [x / d for x in a[j]]
        for k in range(n):
            if k != j:
                a[k] = [x - a[k][j] * y for x, y in zip(a[k], a[j])]
    return [row[-1] for row in a]


def check_gram(q):
    perms = list(it.permutations(range(q)))
    classes = sorted(set(map(cycles, perms)))
    reps = [next(p for p in perms if cycles(p) == c) for c in classes]
    count = 0
    for n in (2, 3, 4, 5):
        N = 2**n
        if q > N:
            continue

        # Central Gram system compressed only by permutation conjugacy.
        def gramrow(p, N=N):
            inv = tuple(p.index(i) for i in range(q))
            by = Counter()
            for t in perms:
                c = cycles(tuple(inv[i] for i in t))
                by[cycles(t)] += N ** len(c)
            return [by[c] for c in classes]

        A = [gramrow(p) for p in reps]
        if n == 3:
            for t in perms:
                assert gramrow(t) == A[classes.index(cycles(t))]
        for m in range(1, n + 1):
            d = 2 ** (n - m + 1)
            eigen = N // d - 1
            moments = [d * eigen**k + (N - d) * (-1) ** k for k in range(q + 1)]
            b = [math.prod(moments[j] for j in typ) for typ in classes]
            f = solve(A, b)
            assert [sum(x * y for x, y in zip(row, f)) for row in A] == b
            if m == 1:
                assert not any(f)
            if q == 2:
                assert f[classes.index((2,))] == Q(N * eigen, N * N - 1)
            count += 1
    return count


def block_steps(p, external):
    # The label i of edge i occurs at its source and at its predecessor's
    # target. The cut at the external position is between those occurrences.
    opened = set()
    order = list(reversed(range(len(p))))
    if external:
        opened.add(p[0])
        order.remove(0)
    splits = 0
    for k in order:
        assert p[k] != k
        pair = {k, p[k]}
        splits += len(pair & opened) == 1
        opened.symmetric_difference_update(pair)
    assert opened == ({0} if external else set())
    return splits


def check_paths():
    ctr = Counter()
    for q in range(2, 6):
        for p in it.permutations(range(q)):
            fixed = [i for i in range(q) if p[i] == i]
            if fixed:
                if fixed != [0] or q % 2 == 0:
                    continue
                split = block_steps(tuple(i - 1 for i in p[1:]), False)
            else:
                split = block_steps(p, q % 2)
            c = len(cycles(p))
            assert split <= q - 2 * c + q % 2
            assert 2 * (c - q) + split <= -2 * (q // 2)
            ctr[q] += 1
    assert ctr == {2: 1, 3: 3, 4: 9, 5: 53}
    print("Haar permutation paths, including fixed external positions:", dict(ctr))
    print("Exact central Gram systems:", sum(check_gram(q) for q in range(2, 6)))


def patterns(n, word=(), v=0):
    if len(word) == n:
        yield word
        return
    for i in range(v + 1):
        if len(word) % 2 and word[-1] == i:
            continue
        yield from patterns(n, word + (i,), max(v, i + 1))


def pairings(a, b):
    vertices = set(a)
    outs = [[i for i, x in enumerate(a) if x == v] for v in vertices]
    ins = [[i for i, x in enumerate(b) if x == v] for v in vertices]
    assert max(map(len, outs)) <= 2
    for choices in it.product(*(it.permutations(x) for x in ins)):
        p = [-1] * len(a)
        for src, dst in zip(outs, choices):
            for i, j in zip(src, dst):
                p[i] = j
        yield tuple(p)


def check_graph():
    for q in (4, 5):
        good = contracts = 0
        for w in patterns(2 * q):
            a, b = w[::2], w[1::2]
            v = len(set(w))
            # Auxiliary graph count modulo eight only. Fourth roots would
            # identify multiplicities differing by four.
            bal = all((a.count(i) - b.count(i)) % 8 == 0 for i in range(v))
            assert bal == (Counter(a) == Counter(b))
            if not bal:
                continue
            good += 1
            assert 2 <= v <= q
            assert 2 * q - v + 2 - 12 <= -2
            pairs = list(pairings(a, b))
            for p, z in it.product(pairs, repeat=2):
                cb, cz = len(cycles(p)), len(cycles(z))
                e = len({a[i] for i in range(q) if p[i] != z[i]})
                assert cz <= cb + e
                # p maps an outgoing edge to the incoming edge at its source.
                perm = tuple(p.index(i) for i in range(q))
                split = block_steps(perm, q % 2)
                assert 2 * (cz - q - e) + split <= -4
                contracts += 1
        assert good and contracts
        print(
            "Controlled degree",
            q,
            "balanced patterns",
            good,
            "row/column pairing combinations",
            contracts,
        )


def field_multiply(a, b, mod):
    c = 0
    while b:
        if b & 1:
            c ^= a
        a <<= 1
        if a.bit_length() == mod.bit_length():
            a ^= mod
        b >>= 1
    return c


def check_fields():
    for s, mod in ((1, 3), (2, 7), (3, 11), (4, 19)):
        r = 2**s
        W = list(range(r))

        def f(x, y, mod=mod):
            return field_multiply(x, y, mod)

        assert all({f(a, b) for b in W} == set(W) for a in W[1:])

        def tr(x, s=s, f=f):
            t = 0
            for _ in range(s):
                t ^= x
                x = f(x, x)
            assert t in (0, 1)
            return t

        for b in W:
            assert sum((-1) ** tr(f(b, x)) for x in W) == (0 if b else r)

            def q(x, s=s, f=f, b=b, tr=tr):
                ind = [1 << i for i in range(s) if x & (1 << i)]
                return sum(tr(f(b, f(i, j))) for i in ind for j in ind) % 4

            for x, y in it.product(W, repeat=2):
                assert (q(x ^ y) - q(x) - q(y) - 2 * tr(f(f(b, x), y))) % 4 == 0
        mats = [
            (a, b, c, d)
            for a, b, c, d in it.product(W, repeat=4)
            if f(a, d) ^ f(b, c) == 1
        ]
        assert len(mats) == r * (r * r - 1)
        for x, y in it.product(W, repeat=2):
            if x or y:
                orbit = Counter(
                    (f(a, x) ^ f(b, y), f(c, x) ^ f(d, y)) for a, b, c, d in mats
                )
                assert len(orbit) == r * r - 1 and set(orbit.values()) == {r}
        size = 2 ** (15 * s)
        z = size % len(mats)
        assert Q(2 * z * (len(mats) - z), len(mats) * size) <= Q(1, r**12)
        k = min(r, 10)
        # The Vandermonde determinant is the product of pair differences.
        for subset in it.combinations(W, k):
            det = 1
            for a, b in it.combinations(subset, 2):
                det = f(det, a ^ b)
            assert det
        print("Field", r, "SL2 size", len(mats), "polar law and orbits passed")


def obstruction():
    # m=18, s=2, h=9. Delta selects the last coordinate of the polynomial.
    m, s = 18, 2
    h = s + clog(m) + 2
    # For this small witness, use the actual union rather than its size bound.
    g = field(h)
    labels = set()
    for a in g.all:
        powers, x = [], 1
        for _ in range(m - 1):
            powers.append(x)
            x = g.times[a][x]
        for b in g.all:
            labels.add(sum((g.times[b][x] & 1) << i for i, x in enumerate(powers)))
    check(len(labels) == 27093, "small ordered witness character count")
    ratio = Q(len(labels), 1 << (m - 1))
    print("  union size", len(labels), "relative dimension", ratio)
    check(
        1 - ratio > Q(5, 2 * (1 << s)) * (1 + ratio), "ordered covariance obstruction"
    )
    # Symbolic cardinality witness m=22, and the recurrence on a smaller field.
    bound = Q(1 << (2 * h), 1 << 21)
    check(1 - bound > Q(5, 8) * (1 + bound), "symbolic character bound")
    g = field(4)
    first = {}
    for a, b in product(g.all, repeat=2):
        row = []
        for _ in range(9):
            row.append(b % 4)
            b = g.times[a][b]
        check(
            first.setdefault(tuple(row[:-1]), row[-1]) == row[-1], "column recurrence"
        )


def fibers(m, s):
    """Enumerate the free graph data of a conditioned linear hash, omitting the uniform syndrome."""
    M, r = 1 << m, 1 << s
    basis = [1 << i for i in range(m)]
    upper = [(i, j) for i in range(m) for j in range(i, m)]

    def pair(x, y):
        return int(dot(x % r, y >> s) != dot(x >> s, y % r))

    def graph():
        for d in product(range(r * r), repeat=m):
            for seed in range(1 << len(upper)):
                b = [0] * m
                for k, (i, j) in enumerate(upper):
                    bit = (seed >> k) & 1
                    b[j] |= bit << i
                    if i != j:
                        b[i] |= (bit ^ pair(d[i], d[j])) << j
                yield b, d

    rows = list(graph())
    check(len(rows) == 1 << (2 * s * m + len(upper)), "triangular graph count")
    for delta in range(1, M):
        last = delta & -delta
        frame = [(x ^ last if x & delta else x) for x in basis if x != last] + [last]
        check(len({linear(frame, u) for u in range(M)}) == M, "adapted basis")
        check(
            [dot(delta, x) for x in frame] == [1] * (m - 1) + [-1],
            "syndrome difference",
        )
        blocks = {}
        for b, d in rows:
            # Transpose the basis on Z, multiply by the basis on X.
            db = [linear(d, x) for x in frame]
            bb = [
                sum((dot(y, linear(b, x)) < 0) << i for i, y in enumerate(frame))
                for x in frame
            ]
            check(
                all(
                    (((bb[i] >> j) ^ (bb[j] >> i)) & 1) == pair(db[i], db[j])
                    for i, j in upper
                ),
                "isotropic graph",
            )
            prefix = tuple(zip(bb[:-1], db[:-1]))
            ext = blocks.setdefault(prefix, set())
            label = (bb[-1], db[-1])
            check(label not in ext, "basis bijection")
            ext.add(label)
        for ext in blocks.values():
            # Different completions have identical prefix flip. Their product has
            # zero flip, while every nonidentity prefix stabilizer has nonzero flip.
            check(len(ext) == 2 * r * r, "restricted label count")
            check(
                len({(z >> (m - 1), t) for z, t in ext}) == 2 * r * r, "all free bits"
            )
            check(Q(2 * r, len(ext)) == Q(1, r), "restricted Bessel constant")
    print(
        "  conditional graph m,s =", m, s, "checked", len(rows), "graphs per difference"
    )


def check_six_words(field_data):
    """Exhaust the three-word linearized hashes. Keep repeated maps."""
    n, R, table = field_data.n, field_data.R, field_data.mul
    for s in range(1, n):
        m, r = n - s, 1 << s
        inputs = range(1 << m)
        terms = []
        for h in inputs:
            u = h << s
            v = table[u][u]
            terms.append((u, v, table[v][v]))
        multiplicity = Counter(
            tuple((table[a][u] ^ table[b][v] ^ table[c][w]) % r for u, v, w in terms)
            for a, b, c in product(R, repeat=3)
        )
        total = sum(multiplicity.values())
        assert total * field_data.N**3 == 1 << (6 * n)
        assert 3 * n + 2 * max(m, s) <= 5 * n - 2
        # Fix eta = 0 without changing the field degree.
        fixed = Counter(
            tuple((table[a][u] ^ table[b][v]) % r for u, v, _ in terms)
            for a, b in product(R, repeat=2)
        )
        assert sum(fixed.values()) * field_data.N**3 == 1 << (5 * n)
        for i in range(1, 1 << m):
            assert Counter(t[i] for t in fixed.elements()) == {x: field_data.N**2 // r for x in range(r)}
            for j in range(1, i):
                frequencies = Counter((t[i], t[j]) for t in fixed.elements())
                assert len(frequencies) == r*r and set(frequencies.values()) == {field_data.N**2 // (r*r)}
        for row in multiplicity:
            assert row[0] == 0
            for i in inputs:
                for j in inputs:
                    assert row[i ^ j] == row[i] ^ row[j]
        for i in range(1, 1 << m):
            single = Counter()
            for row, weight in multiplicity.items():
                single[row[i]] += weight
            assert single == {x: total // r for x in range(r)}
            for j in range(1, i):
                pair = Counter()
                for row, weight in multiplicity.items():
                    pair[row[i], row[j]] += weight
                assert len(pair) == r * r and set(pair.values()) == {total // (r * r)}
    print(f" n={n} five- and six-word hash laws passed")


def check_resource_identities():
    """Small rational tests of the truncation, rank and key constants."""
    # Integer numerators. The first two have norm two. Dividing all
    # three by three gives sum of squares I, hence the factor 81 below.
    Z = [(2, 0, 0, -2), (0, 2, 2, 0), (1, 0, 0, 1)]
    eye = (1, 0, 0, 1)
    assert add(*(mul(z, z) for z in Z)) == scale(9, eye)
    moments = []
    for signs in product((-1, 1), repeat=len(Z)):
        H = add(*(scale(s, z) for s, z in zip(signs, Z)))
        moments.append(mul(H, H, H, H))
    fourth = add(*moments)
    diag = add(*(mul(z, z, z, z) for z in Z))
    crossing = add(*(mul(x, y, x, y) for x, y in product(Z, repeat=2)))
    assert fourth == scale(
        len(moments), add(scale(162, eye), crossing, scale(-2, diag))
    )
    assert psd(sub(scale(3 * 81 * len(moments), eye), fourth))
    assert (1 - Q(4, 8)) ** 2 > Q(3, 16)
    for n in range(2, 11):
        N = 1 << n
        for m in range(1, n):
            M, r = 1 << m, 1 << (n - m)
            # Gaussian second and fourth moments for a rank-r pair.
            second, fourth = Q(2, r), Q(12, r * r) + Q(12, r**3)
            assert fourth <= 9 * second**2
            assert second / (3 * 4) ** 2 == Q(1, 72 * r)
            assert r * M == N and r * (M // 2) == (1 << (n - 1))
            for ell in (m, n, 2 * n):
                K = 1 << ell
                u = Q(M, 16 * K)
                assert u / 64 == Q(M, 1024 * K)
                assert 2 * u * K / M == Q(1, 8)
    print("Fourth moments, rank normalization and key constants passed.")


# Elliptic quadrics, symplectic quotients and positive comparison.
def span(basis):
    values = [0]
    for v in basis:
        values += [x ^ v for x in values]
    return values


def basis_of(space):
    basis = []
    generated = {0}
    for x in sorted(space):
        if x not in generated:
            basis.append(x)
            generated |= {t ^ x for t in generated}
    check(generated == set(space), "binary subspace")
    return basis


class TowerField:
    """Tiny fields only. Find a primitive binary modulus by full cycle testing."""

    def __init__(self, degree):
        self.size = size = 1 << degree
        period = size - 1
        for modulus in range(size + 1, 2 * size, 2):
            log = [-1] * size
            exp = []
            x = 1
            while log[x] == -1:
                log[x] = len(exp)
                exp.append(x)
                x <<= 1
                if x & size:
                    x ^= modulus
            if len(exp) == period and x == 1:
                self.log, self.exp = log, exp + exp
                return
        raise ArithmeticError("primitive modulus missing")

    def mul(self, x, y):
        return self.exp[self.log[x] + self.log[y]] if x and y else 0

    def power(self, x, exponent):
        if not x:
            check(exponent > 0, "positive power at zero")
            return 0
        return self.exp[(exponent * self.log[x]) % (self.size - 1)]

    def trace(self, x, step, length):
        value = 0
        for _ in range(length):
            value ^= x
            x = self.power(x, step)
        return value


def walsh(values):
    out = list(values)
    h = 1
    while h < len(out):
        for base in range(0, len(out), 2 * h):
            for i in range(base, base + h):
                x, y = out[i], out[i + h]
                out[i], out[i + h] = x + y, x - y
        h *= 2
    return out


def symplectic_map(n, form):
    remaining = [1 << k for k in range(2 * n)]
    left, right = [], []
    while remaining:
        u = remaining.pop(0)
        v = next(w for w in remaining if form(u, w))
        remaining.remove(v)
        left.append(u)
        right.append(v)
        remaining = [w ^ (u if form(w, v) else 0) ^ (v if form(w, u) else 0)
                     for w in remaining]
    for i, x in enumerate(left + right):
        for j, y in enumerate(left + right):
            check(form(x, y) == (abs(i - j) == n), "symplectic basis")
    binary = {x: i for i, x in enumerate(span(left + right))}
    check(len(binary) == 1 << (2 * n), "symplectic coordinates")
    return binary


def graph_value(h, z, b, field):
    if not b:
        return 0
    v = 0
    power = z
    while h:
        v ^= field.mul(h & ((1 << b) - 1), power)
        power = field.mul(power, z)
        h >>= b
    return v


def spectrum(n, weights):
    N = 1 << n
    tr = walsh(weights)
    return [tr[(v >> n) | ((v % N) << n)] for v in range(N * N)]


def quotient_checks(n, a, L, V, coords, S0, ff, families):
    # n is the ambient label length before projecting.
    N = 1 << n
    d = n // a

    def bracket(x, y):
        return parity(((x % N) & (y >> n)) ^ ((x >> n) & (y % N)))

    complement, current = [], set(V)
    for x in L:
        if x not in current:
            complement.append(coords[x])
            current |= {v ^ x for v in current}
    check(len(complement) == a, "trace complement")
    cases = 0
    for j in range(1, min(a, d - 1, n - a - 1) + 1):
        H = span(complement[:j])
        check(not S0.intersection(H), "kernel disjointness")
        dual = [x for x in range(N * N) if all(not bracket(x, h) for h in H)]
        check(len(dual) == N * N >> j, "orthogonal dimensions")
        cosets = {}
        for x in dual:
            if x not in cosets:
                for h in H:
                    cosets[x ^ h] = x
        reps = sorted(set(cosets.values()))
        m = n - a - j
        check(len(reps) == 1 << (2 * (n - j)), "quotient cardinality")
        check(m == (d - 1) * (n - j) // d, "endpoint floor")
        w = {x: sum((x ^ h) in S0 for h in H) for x in reps}
        check(w[0] == 0, "no zero-class weight")
        # Walsh evaluation on one representative per class, with all lifts
        # independently counted. No quotient symplectic basis is needed.
        fw = spectrum(n, [w.get(v, 0) for v in range(N * N)])
        for v in reps:
            check(fw[v] * len(H) == sum(ff[v ^ h] for h in H), "lift formula")
            cap = (1 << (n - j)) if v == 0 else 1
            # Use the exact uniform cone weight, also for a nonzero lift.
            exact_cap = (N >> j) + 1 if v == 0 else 1
            check(fw[v] <= exact_cap * ((N >> a) - 1), "sharp quotient weight")
            # The zero class has the extra identity allowance in (A).
            cap_full = (N >> j) + 1 if v == 0 else 1
            check(fw[v] * N * ((N >> a) - 1) <= cap_full * (N >> a) * len(S0),
                  "full comparison on quotient")
            check(fw[v] * N * ((N >> a) - 1) <= 2 * cap * (N >> a) * len(S0),
                    "quotient Fourier cap")
        for inner, spaces, mult in families:
            if inner <= j:
                continue
            out = inner - j
            inc, images = Counter(), Counter()
            for space in spaces:
                inter = [x for x in space if x in cosets]
                basis = basis_of(inter)
                check(len(basis) >= out, "intersection dimension")
                word = [cosets[x] for x in span(basis[:out])]
                check(len(set(word)) == 1 << out and word[0] == 0, "injective image")
                check(all(not bracket(cosets[u], cosets[v])
                            for u, v in combinations(basis[:out], 2)), "isotropic quotient")
                inc.update(word[1:])
                images[tuple(sorted(word))] += 1
            check(all(inc[u] <= mult * w[u] for u in reps), "lift incidence")
            # Compare incidence and the scaled Fourier bound for this
            # actual graph dimension, before taking the quotient.
            check(max(ff[1:]) * N * ((1 << inner)-1) <= (1 << inner) * len(S0),
                  "graph Fourier coefficient")
            check(len(S0) <= 4 * ((1 << inner)-1) * len(spaces),
                  "graph normalization before quotient")
            # Test the comparison on the quotient for this graph dimension.
            for v in reps:
                cap = (N >> j) + 1 if v == 0 else 1
                check(fw[v] * N * ((1 << inner) - 1) <= cap * (1 << inner) * len(S0),
                      "projected graph comparison")
            check(max(images.values()) <= mult * (1 << j), "image multiplicity")
            check(len(spaces) * (1 << out) == 1 << (2*n - a - j), "quotient keys")
            cases += 1
    return cases


def check_operator_comparison():
    # Realignment and cubic trace in the comparison converse for non-Pauli lists.
    for n in (4, 8):
        for _ in range(4):
            hs = herm(random_complex((5, n, n))) / n
            flat = hs.reshape(5, -1)
            J = flat.T @ flat.conj()
            T = sum(np.kron(x, x.conj()) for x in hs)
            J2 = flat[:3].T @ flat[:3].conj()
            T2 = sum(np.kron(x, x.conj()) for x in hs[:3])
            close(np.trace(J @ J2), np.trace(T @ T2), "polarized norm equality")
            close(np.trace(T), sum(abs(np.trace(x)) ** 2 for x in hs), "first trace")
            close(np.trace(T @ T @ T),
                  sum(abs(np.trace(x @ y @ z)) ** 2 for x in hs for y in hs for z in hs),
                  "cubic trace identity")
            I = np.eye(n)
            basis = np.linalg.qr(random_complex((n, n)))[0].T
            blocks = [basis[i:i+2].T @ basis[i:i+2].conj() for i in range(0, n, 2)]
            F = [n / 2 * P - I for P in blocks]
            TF = sum(np.kron(x, x.conj()) for x in F) / len(F)
            leq(-np.eye(n ** 2), TF, "centered lower spectrum")
            leq(TF, (n / 2 - 1) * np.eye(n ** 2), "centered upper spectrum")
            close(np.trace(TF), 0, "zero centered superoperator trace")


def field_checks(n, a, E):
    N, q, d = 1 << n, 1 << a, n // a
    universe = range(N * N)
    bar = [E.power(x, N) for x in universe]
    norm = [E.mul(x, bar[x]) for x in universe]
    L = [x for x in universe if x == bar[x]]
    tr = {x: E.trace(x, 2, n) for x in L}
    check(set(tr.values()) == {0, 1}, "absolute trace")

    def form(u, v):
        x = E.mul(u, bar[v])
        return tr[x ^ bar[x]]

    coords = symplectic_map(n, form)
    V = {x for x in L if E.trace(x, q, d) == 0}
    vb = basis_of(V)
    check(len(vb) == n - a, "trace kernel dimension")
    S = {x for x in universe if x and norm[x] in V}
    T = {x for x in universe if norm[x] == 1}
    check(len(T) == N + 1 and len(S) == (N + 1) * (N // q - 1), "cone sizes")
    fibers = Counter(E.mul(t, x) for t in T for x in V if x)
    check(fibers == Counter(S), "unique norm decomposition")
    tau = next(x for x in universe if bar[x] != x)
    rotations = {E.mul(t ^ tau, E.power(t ^ bar[tau], -1)) for t in L}
    check(rotations == T - {1}, "exact fair rotation sampler")
    S0 = {coords[x] for x in S}
    ff = spectrum(n, [int(u in S0) for u in universe])
    check(ff[0] == len(S0), "character at zero")
    check(all(ff[w] == N // q - 1 - N * (w in S0) for w in range(1, N * N)),
            "all nontrivial cone characters")
    check(sum(x ** 3 for x in ff) >= 0, "third Fourier power")
    check(sum(x * x for x in ff) == N * N * len(S), "Parseval")
    vspace = span(vb)
    tables, families = [], []
    for m in range(1, n - a + 1):
        M, b = 1 << m, n - a - m
        mult = min(1 << b, (m + b - 1) // b) if b else 1
        small = TowerField(b) if b else None
        graphs = []
        for z in range(1 << b):
            g = [vspace[h | (graph_value(h, z, b, small) << m)] for h in range(M)]
            check(g == span(g[1 << j] for j in range(m)), "graph linearity")
            graphs.append(g)
        for h in range(1, M):
            check(max(Counter(g[h] for g in graphs).values()) <= mult,
                    "graph fiber size")
        directions = Counter()
        seen = set()
        spaces = []
        for theta in sorted(rotations):
            for g in graphs:
                word = [coords[E.mul(theta, x)] for x in g]
                independent = [word[1 << i] for i in range(m)]
                check(word == span(independent) and len(set(word)) == M,
                        "independent generators")
                for x, y in combinations(independent, 2):
                    check(parity(((x % N) & (y >> n)) ^ ((y % N) & (x >> n))) == 0,
                            "commutation")
                seen.add(tuple(sorted(word)))
                directions.update(word[1:])
                spaces.append(word)
        count = N * (1 << b)
        check(len(seen) == len(spaces) == count, "no repeated spaces")
        check(count * M == 1 << (2 * n - a), "key count")
        check(mult * max(ff[1:]) <= mult * M * (1 << b), "sharp Fourier weight")
        check(ff[0] == (N + 1) * ((N >> a) - 1), "identity weight")
        check(set(directions) <= S0 and max(directions.values()) <= mult,
                "pointwise incidence")
        check(max(directions.values()) * len(S0) <= 4 * mult * (M - 1) * count,
                "domination")
        check(max(ff[1:]) * N * (M - 1) <= M * len(S0), "upper sign")
        check([sum(sign(h & e) for e in range(M)) for h in range(M)]
                == [M] + [0] * (M - 1), "all mask characters")
        for diff in range(1, M):
            check(sum(parity(h & diff) for h in range(M)) == M // 2,
                    "all signed pair filters")
        families.append((m, spaces, mult))
        if n <= 4:
            tables.append((n, a, m, spaces, S0, ff, mult))
    return tables, quotient_checks(n, a, L, V, coords, S0, ff, families)


def quadric_constants():
    check(Q(17, 2) ** 2 / 256 < 1, "scale masses")
    check(Q(4) / (1 - Q(1, 31)) <= 5, "scale sum")
    # Rational majorants, including the auxiliary estimates at ratio 16.
    check(Q(7, 5)**2 < 2 < Q(10, 7)**2, "bounds on square root of two")
    check(3 + 6 / (Q(7, 5) - 1) < 25, "row Schur sum")
    check(4 * Q(9, 2) * (Q(16, 15) + Q(8, 5)) < 60, "tail cross")
    check((Q(20, 7) + 8)**2 < 121, "main error")
    check(4 * 2 * 425 < (484 - 425)**2, "mixed correction")
    check(10 + 2 * (50 + 3 + 484) + 5 * 121 + 2975 + Q(1, 2) < 5000,
            "auxiliary ratio-16 coefficient")
    # The common proof uses ratio eight and the full factor 1/4
    # in the bound on the expected positive excess.
    mass = Q(9, 2)
    budget = 1 + mass**2 / 64
    check(budget < 2 and budget / 2 + Q(1, 7) < 1, "weighted scale sum")
    check(mass / 64 < Q(1, 8) and Q(9, 8) * 3 < 4, "Gram blocks")
    check(Q(9, 8) + 4 / (Q(7, 5) - 1) < 16, "combined row")
    check(32 * mass == 144, "cost of the fixed input")
    check(8 * (Q(8, 7) + Q(8, 5)) + Q(1, 64) < 24, "tail error")
    check(4 * 8 * 24 < (60 - 32)**2, "main error at ratio eight")
    check(4 * 5 * 60 < 35**2 and 4 * 2 * 144 < 34**2, "linear terms")
    check(10 + 2 * (35 + 3 + 178) + 5 * 60 + 7 * 144 + Q(1, 2) < 1800,
          "relaxed comparison estimate")
    for n in range(2, 121):
        for d in range(2, n + 1):
            a, j = divmod(n, d)
            m0 = (d - 1) * a
            check(2 * (n - j) - a == (n - j) + m0, "length formula")
            up = (n + d - 1) // d
            j_up = d * up - n
            m_end = ((d - 1) * n) // d
            check(n - m_end == up and 0 <= j_up < d, "endpoint ceiling")
            check(n + j_up + m_end == 2 * n - up + j_up, "endpoint key cost")
            if d == 2:
                check(n // 2 == m0 and j in (0, 1), "half-rate rounding")


def check_quadrics():
    quadric_constants()
    tests = []
    instances = quotients = 0
    for n in range(2, 8):
        E = TowerField(2 * n)
        for a in range(1, n):
            if n % a == 0:
                batch, fresh = field_checks(n, a, E)
                quotients += fresh
                tests.extend(batch)
                instances += n - a
    check((instances, quotients, len(tests)) == (30, 23, 8), "enumeration coverage")
    print(f"Exact field, mask and support checks passed for {instances} parameter triples.")
    print(f"Exact symplectic quotient checks passed for {quotients} projected families.")
    return tests


def herm(x):
    return (x + dagger(x)) / 2


def func(x, f):
    w, u = np.linalg.eigh(herm(x))
    return (u * f(w)[..., None, :]) @ dagger(u)


def root(x):
    return func(x, lambda w: np.sqrt(np.maximum(w, 0)))


def invroot(x):
    return func(x, lambda w: 1 / np.sqrt(w))


def positive(x):
    return func(x, lambda w: np.maximum(w, 0))


def close(x, y, label):
    check(np.allclose(x, y, atol=3e-9, rtol=3e-9), label)


def leq(x, y, label):
    check(np.linalg.eigvalsh(herm(y - x)).min() >= -2e-8, label)


def random_complex(shape):
    return matrix_rng.normal(size=shape) + 1j * matrix_rng.normal(size=shape)


def random_positive(dim):
    z = random_complex((dim, dim))
    return (z @ dagger(z)) / dim + np.eye(dim) / 8


def reflection(dim):
    u = np.linalg.qr(random_complex((dim, dim)))[0]
    return herm((u * np.array([(-1) ** i for i in range(dim)])) @ dagger(u))


def paulis(n):
    N = 1 << n
    D = np.zeros((N * N, N, N), complex)
    for u in range(N * N):
        x, z = u % N, u >> n
        phase = (1j) ** bin(x & z).count("1")
        for i in range(N):
            D[u, x ^ i, i] = phase * sign(i & z)
    close(dagger(D), D, "Pauli orientation")
    close(D @ D, np.eye(N), "Pauli squares")
    return D


def projectors(table, D):
    n, a, m, spaces, cone, ff, mult = table
    N, M = 1 << n, 1 << m
    I = np.eye(N)
    pairs = []
    for word in spaces:
        basis = [D[word[1 << j]] for j in range(m)]
        Q = []
        for syndrome in range(M):
            proj = I
            for i, P in enumerate(basis):
                proj = proj @ ((I + sign(syndrome & (1 << i)) * P) / 2)
            Q.append(proj)
        Q = np.array(Q)
        close(Q, dagger(Q), "Hermitian")
        close(Q @ Q, Q, "idempotents")
        close(Q.sum(axis=0), I, "syndrome resolution")
        close(np.trace(Q, axis1=1, axis2=2), N // M, "block rank")
        flat = Q.reshape(M, -1)
        close(flat @ dagger(flat), (N // M) * np.eye(M), "decoder orthogonality")
        for x in range(M):
            close(sum(Q[x ^ e] for e in range(M)) / M, I / M, "secrecy")
        for e in range(M):
            pairs.append((Q[e].T, Q[e ^ 1].T))
    X, Y = np.array(pairs).transpose(1, 0, 2, 3)
    A, F = (M / 2) * (X - Y), (M / 2) * (X + Y) - I
    for G in (A, F):
        coeff = G.reshape(len(G), -1) @ dagger(D.reshape(N * N, -1)) / N
        close(coeff.imag, 0, "Pauli coefficients real")
        gram = dagger(coeff) @ coeff / len(coeff)
        close(gram, np.diag(gram.diagonal()), "mask orthogonality")
        caps = np.array([4 * mult * (M - 1) * (u in cone) / len(cone)
                         for u in range(N * N)])
        check(np.max(gram.diagonal().real - caps) < 1e-9, "weight domination")
        close(G.mean(axis=0), 0, "centering")
    return A, F


def row_sums(X):
    return (X @ dagger(X)).sum(axis=0), (dagger(X) @ X).sum(axis=0)


def row_normed(X):
    L, V = row_sums(X)
    return X / np.sqrt(max(np.linalg.norm(L, 2), np.linalg.norm(V, 2)))


def apply_row(G, X):
    return np.einsum("kji,iab,jcb->kac", G, X, X.conj(), optimize=True)


def partial_coeffs(D, B):
    N = D.shape[1]
    return np.einsum("vji,iajb->vab", D, B.reshape(N, 2, N, 2),
                     optimize=True)


def check_realignment(table, D, A, F, *, sharp):
    n, a, m, spaces, cone, ff, mult = table
    N, M = 1 << n, 1 << m
    I = np.eye(2)
    # Test both normalizations on the same random inputs.
    w = mult / len(spaces)
    lam2 = w * ((N >> a) - 1)
    relaxed_w, relaxed_lam2 = 4 * mult * (M - 1) / len(cone), 4 * mult * M / N
    check(w <= relaxed_w and lam2 <= mult * M / N <= relaxed_lam2, "normalizations")
    if not sharp:
        w, lam2 = relaxed_w, relaxed_lam2
    B, C = random_positive(2 * N), random_positive(2 * N)
    Bv, Cv = partial_coeffs(D, B), partial_coeffs(D, C)
    P = np.kron(D[sorted(cone)], I)
    lhs = w * np.trace(B @ P @ C @ P, axis1=-1, axis2=-2).sum()
    rhs = w * np.einsum("v,vij,vji->", ff, Bv, Cv) / N
    close(lhs, rhs, "realignment")
    check(lhs.real >= -1e-9, "positive factors")
    for G in (A, F):
        Q = np.kron(G, I)
        val = np.trace(B @ Q @ C @ Q, axis1=-1, axis2=-2).mean()
        check(-1e-9 <= val.real <= lhs.real + 1e-8, "comparison sum")
        val2 = np.trace(B @ Q @ B @ Q, axis1=-1, axis2=-2).mean().real
        check(val2 <= lam2 * (np.linalg.norm(Bv[0]) ** 2 + np.linalg.norm(B) ** 2)
                + 1e-8, "diagonal estimate")
        X = row_normed(random_complex((N, 2, 3)))
        L, V = row_sums(X)
        K = L @ L + (X @ V @ dagger(X)).sum(axis=0)
        Dk = apply_row(G, X)
        R = random_positive(2)
        l = np.trace(R @ Dk @ R @ Dk, axis1=-1, axis2=-2).mean().real
        check(l <= lam2 * np.trace(R @ R @ K).real + 1e-8, "weighted square")
        rho = random_positive(2)
        rho = rho / np.trace(rho)
        t = 0.17
        R = invroot(K) @ root(root(K) @ rho @ root(K)) @ invroot(K)
        close(R @ K @ R, rho, "noncommuting weight")
        Y = root(rho) @ (Dk - t * K) @ root(rho)
        opt = np.trace(positive(Y), axis1=-1, axis2=-2).mean().real
        check(opt <= lam2 / (4 * t) + 1e-8, "positive part dual")
        # Test with non-Hermitian D_k and the indicated left square.
        Z, Y = [row_normed(random_complex((N, 2, 2))) for _ in range(2)]
        R1, L1 = random_positive(2), random_positive(2)
        z, y = Z @ root(R1), root(L1) @ Y
        H = random_complex((len(G), 2, 2))
        direct = np.einsum("iab,kij,kac,jcb->", y.conj(), G, H, z, optimize=True)
        direct /= len(G)
        U, Vv = Z @ root(root(R1)), Y @ root(root(R1))
        mixed = np.einsum("kij,jab,icb->kac", G, U, Vv.conj(), optimize=True)
        close(direct, np.trace(root(L1) @ H @ mixed, axis1=1, axis2=2).mean(),
              "orientation")
        bound = 4 * lam2 * np.trace(R1).real * np.trace(L1).real
        bound *= np.linalg.norm((H @ dagger(H)).mean(axis=0), 2)
        check(abs(direct) ** 2 <= bound + 1e-8, "mixed estimate")
        H /= np.linalg.norm(H, ord=2, axis=(1, 2))[:, None, None]
        diag = np.einsum("iab,kij,kac,jcb->", y.conj(), G, H, y, optimize=True)
        check(abs(diag) / len(G) <= sqrt(2 * lam2) * np.trace(L1).real + 1e-8,
                "diagonal contraction")


def check_excess_examples():
    # A concrete family where a weighted bound and an operator square differ.
    for d in (16, 32, 64):
        D = np.zeros((d, d + 1, d + 1))
        k = np.arange(d)
        D[k, 0, k + 1] = D[k, k + 1, 0] = 1
        I = np.eye(d + 1)
        close((D @ D).mean(axis=0)[0, 0], 1, "unweighted eigenvalue")
        eta2 = 1 / sqrt(d) + 1 / d
        for t in (0.1, 0.4, 0.9, 1.2):
            delta = np.zeros_like(D)
            delta[k, k + 1, k + 1] = max(0, 1 / t - t)
            leq(D, t * I + delta, "majorization")
            leq(delta.mean(axis=0), eta2 / (4 * t) * I, "mean majorant")
        for _ in range(3):
            R = random_positive(d + 1)
            lhs = np.trace(R @ D @ R @ D, axis1=-1, axis2=-2).mean().real
            check(lhs <= eta2 * np.trace(R @ R).real, "weighted example")


def check_scales(ratio):
    # Synthetic noncommuting rows. Here the positive parts themselves serve
    # as witnesses. This tests the order calculations, not the minimax proof.
    count, dim, keys = 6, 4, 19
    I = np.eye(dim)
    for trial in range(8):
        Z = random_complex((count, keys, dim, 5))
        factors = np.power(2.0, matrix_rng.uniform(-7, 0, (count, keys, 1, 1)))
        Z *= factors
        E = [0.5 * float(ratio**2) ** (-i - 1) for i in range(count)]
        S, C, B, M = [[None] * count for _ in range(4)]
        d2 = []
        for i in reversed(range(count)):
            D = Z[i] @ dagger(Z[i]) - E[i] * I
            d2.append(np.linalg.norm((D @ D).mean(axis=0), 2))
            delta = [positive(D - 2.0 ** (-h) * I) for h in range(i + 1)]
            S[i] = sum(2.0 ** (-2 * h) * delta[h] for h in range(i + 1))
            S[i] += sum((8.0 ** (j - i) * B[j] for j in range(i + 1, count)), 0)
            C[i] = invroot(I + S[i])
            B[i] = I - C[i] @ C[i]
            M[i] = C[i] @ C[i] @ Z[i]
            close(C[i] @ S[i] @ C[i], B[i], "normalization order")
            leq(M[i] @ dagger(M[i]), (1 + E[i]) * I, "single row bound")
            for h, excess in enumerate(delta):
                leq(D, 2.0 ** (-h) * I + excess, "scale allowance")
                leq(excess.mean(axis=0), (2**h * d2[-1] / 4) * I, "mean scale excess")
            for j in range(i + 1, count):
                h = j - i
                leq(C[i] @ B[j] @ C[i], 8.0 ** (-h) * I, "overlap cut")
                error = C[i] @ C[i] @ B[j] @ B[j] @ C[i] @ C[i]
                leq(error, 8.0 ** (-h) * S[i], "ordered error product")
                overlap = np.linalg.norm(dagger(M[i]) @ M[j], 2, axis=(1, 2))
                check(overlap.max() <= 2 * 2 ** (-h / 2) + 1e-8, "block overlap")
        total = sum(Y @ dagger(Y) for Y in M)
        leq(total, 16 * I, "horizontal concatenation")
        lhs = sum(ratio ** (2*i) * np.linalg.norm(t.mean(axis=0), 2)
                  for i, t in enumerate(S))
        rhs = sum(ratio ** (2*i) * t for i, t in enumerate(reversed(d2)))
        gap_sum = 8 / (ratio**2 - 8)
        check(lhs <= rhs / 2 + gap_sum * lhs + 1e-7, "backward recursion")


def check_game(A, F):
    # For arbitrary pieces the h^2 term in the agreement identity
    # is the real overlap. Use unequal, non-collinear pieces.
    N = A.shape[1]
    dim = 2
    I, E = np.eye(dim), np.eye(N)
    ia = np.eye(dim ** 2)
    v = random_complex((N * dim ** 2,))
    v /= np.linalg.norm(v)
    residual = random_complex(v.shape)
    residual -= np.vdot(v, residual) * v
    p = 0.65 * v + 0.2 * residual / np.linalg.norm(residual)
    q = v - p
    overlap = np.vdot(q, p).real
    S = np.zeros((N * dim ** 2, N * dim ** 2), dtype=complex)
    T, K = np.zeros_like(S), np.zeros_like(S)
    cross = dp = dq = win4 = 0.0
    for ak, fk in zip(A, F):
        P = E + fk
        scale = np.linalg.norm(P, 2)
        W, J = P / sqrt(scale), ak / scale
        close(W @ J @ W, ak, "WJW")
        B = np.kron(reflection(dim), I)
        C = np.kron(I, reflection(dim))
        S += np.kron(ak, B)
        T += np.kron(ak, C)
        K += np.kron(P, B @ C)
        x, y = np.kron(W, ia) @ p, np.kron(W, ia) @ q
        mp = np.kron(E, ia - B @ C) - np.kron(J, B - C)
        mq = np.kron(E, ia - B @ C) + np.kron(J, B - C)
        for op in (mp, mq):
            leq(np.zeros_like(op), op, "disagreement positive")
            leq(op, 4 * np.eye(len(v)), "disagreement upper")
        dp += np.vdot(x, mp @ x).real
        dq += np.vdot(y, mq @ y).real
        cross += np.vdot(y, np.kron(E, B @ C) @ x).real
        for sign in (1, -1):
            effects = (ia + sign * B) @ (ia + sign * C)
            win4 += np.vdot(v, np.kron(P + sign * ak, effects) @ v).real / 2
    nkeys = len(A)
    total = np.vdot(v, ((S + T + K) / nkeys) @ v).real - 1
    close(total, win4 / nkeys - 2, "effect expansion")
    rhs = np.vdot(v, T @ p + S @ q).real + cross - (dp + dq) / 2
    close(total / 2, rhs / nkeys - overlap, "agreement")


def check_components():
    n, u, v, width = 5, 3, 4, 2

    def action(L, A, R):
        return np.einsum("ij,kjl,ml->kim", L, A, R, optimize=True)

    def build(dim, left):
        Z, I = random_positive(dim), np.eye(dim)
        T = invroot(I + Z)
        L, H = 2 * T @ np.linalg.inv(I + T @ T), Z @ np.linalg.inv(2 * I + Z)
        U = H @ np.linalg.inv(T)
        close(L @ T, I - H, "two-component identity")
        close(L @ L + H @ H, I, "joint contraction")
        leq(U @ U, Z, "square bound")
        arrays, vectors, parts, costs = [], [], [], []
        for factor in (L, H):
            R = random_complex((n, width, dim, dim))
            norm = invroot((R @ dagger(R)).sum(axis=(0, 1)))
            R = factor @ norm @ R
            xi = random_complex((width, u, v))
            arrays.append(R)
            vectors.append(xi)
            costs.append(np.linalg.norm(xi))
            expr = "iwba,wac->ibc" if left else "iwca,wba->ibc"
            parts.append(np.einsum(expr, R, xi))
        leq(sum((R @ dagger(R)).sum(axis=(0, 1)) for R in arrays), I,
            "rows for the joint pairing")
        return arrays, vectors, parts, costs

    for _ in range(32):
        B, C, J = reflection(u), reflection(v), reflection(n)
        Iu, Iv = np.eye(u), np.eye(v)
        G, xi, gp, a = build(u, True)
        F, zeta, fp, b = build(v, False)
        g, f = sum(gp), sum(fp)
        main = np.vdot(action(Iu, f, C), action(B, g, Iv))
        main -= np.vdot(np.einsum("ij,jkl->ikl", J, f), action(B, gp[1], Iv))
        main -= np.vdot(action(Iu, fp[1], C), np.einsum("ij,jkl->ikl", J, g))
        estimate = (a[0] ** 2 + b[0] ** 2) / 2
        estimate += 2 * (a[1] ** 2 + b[1] ** 2) + 3 * a[1] * b[1]
        check(main.real <= estimate + 1e-8, "joint pairing")
        check(main.real <= estimate - 2 * a[1] * b[1] + 1e-8, "four-pair bound")
        first = second = grouped = 0.0
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            if i == j == 1:
                check(first <= b[0] ** 2 + 4 * b[1] ** 2 + 1e-8, "first three pairs")
                check(second <= a[0] ** 2 + 4 * a[1] ** 2 + 1e-8, "second three pairs")
            D = B @ G[i] - j * np.einsum("kl,lwab->kwab", J, G[i])
            E = C @ F[j] - i * np.einsum("kl,lwab->kwab", J, F[j])
            DA = np.einsum("iwab,tbc->iwtac", dagger(D), zeta[j])
            EA = np.einsum("itcb,wab->iwtac", dagger(E), xi[i])
            first += np.linalg.norm(DA) ** 2
            second += np.linalg.norm(EA) ** 2
            gp2 = action(B, gp[i], Iv) - j * np.einsum("kl,lab->kab", J, gp[i])
            fp2 = action(Iu, fp[j], C) - i * np.einsum("kl,lab->kab", J, fp[j])
            close(np.vdot(DA, EA).real, np.vdot(fp2, gp2).real, "commuted arrays")
            grouped += np.vdot(fp2, gp2).real
        jf = np.einsum("ij,jkl->ikl", J, fp[1])
        jg = np.einsum("ij,jkl->ikl", J, gp[1])
        close(grouped, main.real + np.vdot(jf, jg).real, "four-pair expansion")
        check(first <= b[0] ** 2 + 4 * b[1] ** 2 + 1e-8, "first array group")
        check(second <= a[0] ** 2 + 4 * a[1] ** 2 + 1e-8, "second array group")


def check_quadric_matrices(tests):
    global matrix_rng
    matrix_rng = np.random.default_rng(346791)
    for table in tests:
        D = paulis(table[0])
        A, F = projectors(table, D)
        # Replay the random examples with both sets of comparison constants.
        state = matrix_rng.bit_generator.state
        check_realignment(table, D, A, F, sharp=False)
        matrix_rng.bit_generator.state = state
        check_realignment(table, D, A, F, sharp=True)
        check_game(A, F)
    print(f"Projectors, moments and game identities passed for {len(tests)} triples.")
    check_operator_comparison()
    check_excess_examples()
    check_scales(16)
    check_components()
    check_scales(8)
    print("Comparison traces, majorants, six scales at both ratios and 32 component tests passed.")


# Successive measurements, common rows and the terminal polynomial phase.
def next_power(n):
    return 1 << (n - 1).bit_length()


def key_count(n, s):
    assert 0 < s < n
    v = next_power(32 * (s + 1 + n.bit_length()))
    assert v >= 128
    d, paid, masks, steps = n, 0, 0, 0
    assert (1000 * n - 1).bit_length() <= v // 4 - s
    while d >= 128 * v:
        t = d // 128
        length = 1 + ((d - 1) // v).bit_length()
        assert 1 << (length - 2) < (d + v - 1) // v <= 1 << (length - 1)
        assert v <= t and 256 * t >= d
        g = (2 * t + v - 1) // v
        assert 4 * v * (1 << (length - 1)) >= 2 * d
        assert 1 << length > 3 * (g - 1)
        assert 12 * v * (g - 1) + 2 * t <= d // 4
        assert 2 + 4 * t <= d // 4
        # 3 E0 <= 2^(-v/2), using the history error estimate.
        assert (9 * n * n * (2 + 2 * (n + 1))).bit_length() <= v
        paid += 4 * v * length * length
        masks += t
        steps += 1
        d -= t
    f = next_power(d)
    assert f < 256 * v and d > s and d - s + masks == n - s
    return paid + masks + 8 * f, steps, d


def grid(length, count):
    """Greedy conditional expectations for the grid overlap bound, with integer tie breaking."""
    result = []
    for i in range(count):
        weights = [1] * i
        graph = []
        for col in range(length):
            costs = [0] * length
            for w, old in zip(weights, result):
                costs[old[col]] += w
            pick = costs.index(min(costs))
            graph.append(pick)
            for k, old in enumerate(result):
                if old[col] == pick:
                    weights[k] *= 2
        assert sum(weights) <= 3 * i
        assert weights == [2 ** sum(a == b for a, b in zip(old, graph))
                           for old in result]
        result.append(tuple(graph))
    assert len(set(result)) == count
    return result


def check_lengths():
    for n in range(2, 48):
        for s in range(1, n):
            assert key_count(n, s)[0] == 8 * next_power(n)
    for k in range(15, 42):
        for s in (1, 64, 128, 255):
            key_count((1 << k) - 11, s)
    ks = key_count(1 << 36, 128)
    assert ks == (82_337_210_196, 1415, 1_040_556)
    assert 5 * ks[0] < 6 * (1 << 36)
    assert key_count(1 << 56, 1 << 28)[0] == 97_112_927_662_960_260
    # One feasible active length at rate 99/100. Count only, without
    # materializing the ciphertext or searching all smaller lengths.
    n, u = 1 << 64, 1 << 27
    m = 99*n // 100
    bits, steps, _ = key_count(m+u, u)
    assert (bits, steps) == (18_296_374_380_725_938_018, 2120)
    assert m+u < n and bits <= n
    large = [key_count(1 << k, 1 << (k // 2))[0] for k in (56, 60, 64)]
    assert all(2 * a < 3 * (1 << k) for a, k in zip(large, (56, 60, 64)))
    for length in range(8, 15):
        grid(length, 1 << (length - 7))
    print("Length and overlap checks passed. n=2^36, s=128, key=%d." % ks[0])


def multiply(a, b, f=4):
    """F4 and F16 in fixed irreducible polynomial bases."""
    modulus = {2: 0b111, 4: 0b10011}[f]
    c = 0
    while b:
        if b & 1:
            c ^= a
        a <<= 1
        if a >= (1 << f):
            a ^= modulus
        b >>= 1
    return c


def power(a, e, f=4):
    out = 1
    for _ in range(e):
        out = multiply(out, a, f)
    return out


def evaluate(coeffs, x, f):
    y = 0
    for c in reversed(coeffs):
        y = multiply(y, x, f) ^ c
    return y


def binary_rank(values):
    pivots = {}
    for x in values:
        while x:
            b = x.bit_length()
            if b not in pivots:
                pivots[b] = x
                break
            x ^= pivots[b]
    return len(pivots)


def multilinear(symbols, data):
    vals = [symbols[0]]
    for var in symbols[1:]:
        vals += [multiply(v, var) for v in vals]
    ans = 0
    for k, term in enumerate(vals):
        ans ^= multiply((data >> (4*k)) & 15, term)
    return ans


def check_symbols():
    for f in (2, 4):
        for x in range(1, 1 << f):
            assert power(x, (1 << f) - 1, f) == 1
    # Complete multiplier average for selected two-variable polynomials.
    for data in (1, 0xA725, 0x1111, 0x0120, 0x8000, 0x7A00):
        counts = Counter(multilinear(v, data) for v in product(range(16), repeat=3))
        for h in range(1, 16):
            s = sum(cnt * sign(val & h) for val, cnt in counts.items())
            assert 0 <= s <= 2 * 16**2
    # A reduced symbol width. Check the old-row span after fixing cells.
    rng = Random(113)
    graphs = grid(5, 9)
    cells = [[rng.randrange(16) for _ in range(5)] for _ in range(5)]
    assignments = 0
    for earlier, current in combinations(graphs, 2):
        overlap = [i for i in range(5) if earlier[i] == current[i]]
        fixed = [cells[col][earlier[col]] for col in range(5)]
        free = sum(1 << col for col in overlap)
        # Expand the polynomial symbolically. Input bit i multiplies the
        # leading symbol and the subset of the last four indexed by i//4.
        # Group by the surviving monomial in the unfixed variables.
        coeff = defaultdict(lambda: [0]*4)
        for i in range(64):
            monomial = 1 | ((i // 4) << 1)
            value = 1 << (i % 4)
            for col, symbol in enumerate(fixed):
                if (monomial & ~free) & (1 << col):
                    value = multiply(value, symbol)
            rows = coeff[monomial & free]
            for h in range(4):
                rows[h] |= ((value >> h) & 1) << i
        forms = [row for rows in coeff.values() for row in rows]

        # Evaluate the actual mask independently on every F_16 assignment,
        # including the Boolean corners. Check equality of the two spans.
        table = []
        for on in product(range(16), repeat=len(overlap)):
            sym = fixed.copy()
            for col, value in zip(overlap, on):
                sym[col] = value
            vals = [multilinear(sym, 1 << i) for i in range(64)]
            table.extend(sum(((z >> h) & 1) << i for i, z in enumerate(vals))
                         for h in range(4))
            assignments += 1
        actual = binary_rank(table)
        assert actual <= 4 * (1 << len(overlap))
        assert actual == binary_rank(forms) == binary_rank(forms + table)
    print("Multilinear symbols, bias and coefficient spans passed:",
          assignments, "field assignments")


# In the successive-measurement tests, the small complex matrices have
# dyadic components and their unscaled component sums use fewer than 53 bits.
def matrix_adjoint(a):
    return [[x.conjugate() for x in row] for row in zip(*a)]


def mm(a, b):
    cols = list(zip(*b))
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def plus(a, b):
    return [[x+y for x, y in zip(row, col)] for row, col in zip(a, b)]


def matrix_scale(a, s):
    return [[s*x for x in row] for row in a]


def eye(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def matrix_trace(a):
    return sum(row[i] for i, row in enumerate(a))


def kron(a, b):
    return [[x*y for x in ar for y in br] for ar in a for br in b]


def norm2(a):
    return sum((z*z.conjugate()).real for row in a for z in row)


def blockdiag(a, b):
    return [row + [0]*len(b[0]) for row in a] + [[0]*len(a[0]) + row for row in b]


def pauli(d, label):
    D = 1 << d
    x, z = label % D, label // D
    out = [[0]*D for _ in range(D)]
    for i in range(D):
        out[i ^ x][i] = (1j ** bin(x & z).count("1")) * sign(z & i)
    return out


def partial(a, D):
    k = len(a) // D
    return [[sum(a[t*k+i][t*k+j] for t in range(D)) for j in range(k)]
            for i in range(k)]


def check_history():
    d = 2
    D = 1 << d
    rng = Random(99)
    b = [[rng.randrange(-2, 3) + 1j*rng.randrange(-2, 3)
          for _ in range(3)] for i in range(2*D)]
    z = mm(b, matrix_adjoint(b))
    ps = [kron(pauli(d, lab), eye(2)) for lab in range(D*D)]
    coeff = [norm2(partial(mm(p, z), D)) for p in ps]
    for u, p in enumerate(ps):
        value = sum(sign(((u % D) & (i // D)) ^ ((u // D) & (i % D))) * c
                    for i, c in enumerate(coeff))
        assert value == D * matrix_trace(mm(mm(z, p), mm(z, p))) and value >= 0
    # Two isotropic combinations of four noncommuting generators.
    labels = (1, 4, 2, 8)
    def word(y):
        a = eye(2*D)
        for i, lab in enumerate(labels):
            if (y >> i) & 1:
                a = mm(ps[lab], a)
        return a
    words = [word(i) for i in range(16)]
    h = (5, 10)
    for i in range(4):
        p = mm(words[h[0] if i & 1 else 0], words[h[1] if i & 2 else 0])
        assert p == words[(h[0] if i & 1 else 0) ^ (h[1] if i & 2 else 0)]
    # The unused generators are put on the left, as in the proof.
    basis = h + (1, 2)
    assert binary_rank(basis) == 4
    changed = []
    for i in range(16):
        a = eye(2*D)
        label = 0
        for j, y in enumerate(basis):
            if (i >> j) & 1:
                a = mm(words[y], a)
                label ^= y
        assert any(a == matrix_scale(words[label], t) for t in (1, -1, 1j, -1j))
        changed.append(a)
    def entry(i, j):
        return partial(mm(mm(changed[i], z), matrix_adjoint(changed[j])), D)
    blocks = [[entry(i, j) for j in range(4)] for i in range(4)]
    for i, j, t in product(range(4), repeat=3):
        assert entry(i + 4*t, j + 4*t) == blocks[i][j]
    def walsh(a, b):
        r = matrix_scale(eye(2), 0)
        for i, j in product(range(4), repeat=2):
            r = plus(r, matrix_scale(blocks[i][j], sign(a & i)*sign(b & j)))
        return matrix_scale(r, 1/16)
    total = matrix_scale(eye(2), 0)
    for a in range(4):
        q = matrix_scale(eye(2*D), 0)
        for i in range(4):
            q = plus(q, matrix_scale(changed[i], sign(a & i)/4))
        assert mm(q, q) == q and matrix_adjoint(q) == q
        assert walsh(a, a) == partial(mm(q, z), D)
        total = plus(total, walsh(a, a))
        for j in range(4):
            if j != a:
                assert norm2(walsh(a, j)) == 0
    assert total == partial(z, D)
    print("Pauli Fourier signs, history basis change and joint outcomes passed.")


def field_rank(a, f):
    a = [list(x) for x in a]
    k = 0
    for col in range(len(a[0])):
        pivot = next((i for i in range(k, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[k], a[pivot] = a[pivot], a[k]
        inv = power(a[k][col], (1 << f)-2, f)
        a[k] = [multiply(x, inv, f) for x in a[k]]
        for i in range(k+1, len(a)):
            if a[i][col]:
                a[i] = [x ^ multiply(a[i][col], y, f) for x, y in zip(a[i], a[k])]
        k += 1
    return k


def hashes(m, s):
    f = next_power(m+s)
    laws = Counter()
    for a, b in product(range(1 << f), repeat=2):
        values = tuple((multiply(a, u, f) ^ multiply(b, multiply(u, u, f), f))
                       % (1 << s) for u in range(1 << m))
        assert values[0] == 0
        assert all(values[x ^ y] == (values[x] ^ values[y])
                   for x in range(1 << m) for y in range(1 << m))
        laws[values] += 1
    for x in range(1, 1 << m):
        counts = Counter()
        for val, cnt in laws.items():
            counts[val[x]] += cnt
        assert len(counts) == 1 << s and len(set(counts.values())) == 1
        for y in range(x+1, 1 << m):
            counts = Counter()
            for val, cnt in laws.items():
                counts[val[x], val[y]] += cnt
            assert len(counts) == 1 << (2*s) and len(set(counts.values())) == 1
    return laws


def outside(m, s, x, val, phases):
    """Transposed terminal block, with prefix in the low m bits."""
    D, M = 1 << (m+s), 1 << m
    return [[phases[i].conjugate()*phases[k]*sign((i ^ k) & x)
             * (val[(i ^ k) % M] == ((i ^ k) >> m))
             for k in range(D)] for i in range(D)]


def prepare(m, s, x, val, phases):
    """Terminal basis columns, multiplied by sqrt(D)."""
    D = 1 << (m+s)
    def label(z):
        ht = sum(parity(val[1 << j] & z) << j for j in range(m))
        return (x ^ ht) + (z << m)
    return [[phases[i]*sign(i & label(z)) for z in range(1 << s)] for i in range(D)]


def check_last_block():
    # Vandermonde independence on every 6-subset of F16.
    rows = [[power(x, e) for e in range(6)] for x in range(16)]
    for subset in combinations(rows, 6):
        assert field_rank(subset, 4) == 6
    phases4 = Counter(tuple(evaluate(c, x, 2) for x in range(4))
                      for c in product(range(4), repeat=6))
    assert len(phases4) == 4**4 and set(phases4.values()) == {16}
    for m, s in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1)):
        D, M, r = 1 << (m+s), 1 << m, 1 << s
        f = next_power(m+s)
        coeffs = (2, 3, 1, 2, 0, 1)
        phases = [1j**(evaluate(coeffs, i, f) & 3) for i in range(D)]
        sigs = {(i, k): tuple((int(k == j)-int(i == j)) % 4 for j in range(D))
                for i, k in product(range(D), repeat=2) if i != k}
        assert len(set(sigs.values())) == D*(D-1) and (0,)*D not in sigs.values()
        law = hashes(m, s)
        weights = Counter()
        for val, multiplicity in law.items():
            total = matrix_scale(eye(D), 0)
            for x in range(M):
                a = prepare(m, s, x, val, phases)
                assert mm(matrix_adjoint(a), a) == matrix_scale(eye(r), D)
                R = outside(m, s, x, val, phases)
                assert matrix_scale(R, r) == [list(row) for row in zip(*mm(a, matrix_adjoint(a)))]
                assert mm(R, R) == matrix_scale(R, M)
                total = plus(total, R)
            assert total == matrix_scale(eye(D), M)
            for i, k in sigs:
                if R[i][k]:
                    weights[i, k] += multiplicity
        for i, k in sigs:
            assert r*weights[i, k] == sum(law.values()) * ((i ^ k) % M != 0)
    # Exhaust the projected two-bit instance, including the zero hash.
    for val in hashes(1, 1):
        for x in (0, 1):
            mean = matrix_scale(eye(4), 0)
            for word, count in phases4.items():
                R = outside(1, 1, x, val, [1j**z for z in word])
                mean = plus(mean, matrix_scale(R, count))
            assert mean == matrix_scale(eye(4), 4**6)
    print("Last-block hash, phase law, supports, secrecy and covariance passed.")


# Fast exact real 2 by 2 integer matrices for the ordered moment.
UNIT = (1, 0, 0, 1)


def prod(a, b):
    p, q, r, s = a
    i, j, k, l = b
    return p*i+q*k, p*j+q*l, r*i+s*k, r*j+s*l


def tpose(a):
    return a[0], a[2], a[1], a[3]


def acc(a, scale_b, b):
    return tuple(x + scale_b*y for x, y in zip(a, b))


def multi(*args):
    a = args[0]
    for b in args[1:]:
        a = prod(a, b)
    return a


def pos(a):
    p, q, r, s = a
    return q == r and p >= 0 and s >= 0 and p*s >= q*q


def column(X):
    a = ZERO
    for x in X:
        a = acc(a, 1, prod(tpose(x), x))
    return a


def edge_sig(i, j):
    # Integer encoding of the signed multiplicities of k -> l.
    # Base 8 is larger than all possible digit differences in a triple.
    return 8**j - 8**i


def actual_moment(val, path, A, inside):
    """Constant phase coefficient. No triangle assumption in the summation."""
    m, r = 4, 2
    D = m*r
    def edges(msg):
        for i in range(D):
            for k in range(D):
                if val[(i ^ k) % m] == ((i ^ k)//m):
                    yield i, k, sign(msg & (i ^ k)), edge_sig(i, k)
    coeff = {}
    for msg, B in inside:
        for b, a, sgn, char in edges(msg):
            if b != a:
                coeff[char] = acc(coeff.get(char, ZERO), sgn, prod(B[a], tpose(B[b])))
    out = ZERO
    for i, k, sgn, char in edges(path):
        value = ZERO
        for h, mat in coeff.items():
            other = coeff.get(-h-char)
            if other:
                value = acc(value, 1, prod(mat, other))
        out = acc(out, sgn, multi(tpose(A[i]), value, A[k]))
    return out


def predicted_moment(A, B, diff):
    """Terms of the predicted mean in units of 1/r^2, r=2."""
    d2, first, second = ZERO, ZERO, ZERO
    for i in range(8):
        for a, b in product(range(8), repeat=2):
            if (a ^ b) % 4:
                word = multi(tpose(A[i]), B[a], tpose(B[b]), B[b], tpose(B[a]), A[i])
                d2 = acc(d2, 2, word)
        for k, l in product(range(8), repeat=2):
            if len({i % 4, k % 4, l % 4}) < 3:
                continue
            sgn = sign((i ^ k) & diff)
            first = acc(first, sgn, multi(tpose(A[i]), B[i], tpose(B[l]), B[l],
                                           tpose(B[k]), A[k]))
            second = acc(second, sgn, multi(tpose(A[i]), B[l], tpose(B[k]), B[i],
                                             tpose(B[l]), A[k]))
    return d2, first, second


def check_third():
    rng = Random(481)
    law = hashes(2, 1)
    assert len(law) == 4 and len(set(law.values())) == 1
    seen = [False, False]
    for trial in range(4):
        X = [[tuple(rng.randint(-2, 2) for _ in range(4)) for _ in range(8)]
             for j in range(2)]
        assert any(prod(a, b) != prod(b, a) for a, b in combinations(X[0], 2))
        V = column(X[0] + X[1])
        # X_i / scale0 is both row and column contractive, so u=1 works.
        scale0 = isqrt(V[0]+V[3])+1
        assert pos(acc(tuple(scale0**2*x for x in UNIT), -1, V))
        for messages in ((0, 0), (0, 1), (3, 1), (3, 0)):
            full = ZERO
            for h, A in enumerate(X):
                for val in law:
                    full = acc(full, 1, actual_moment(val, messages[h], A,
                                                       list(zip(messages, X))))
                for j, B in enumerate(X):
                    observed = ZERO
                    for val in law:
                        observed = acc(observed, 1, actual_moment(val, messages[h], A,
                                                                   [(messages[j], B)]))
                    d2, first, second = predicted_moment(A, B, messages[h] ^ messages[j])
                    assert observed == acc(acc(d2, 1, first), 1, second)
                    assert first == tpose(first) and second == tpose(second)
                    if h != j and messages[h] != messages[j]:
                        seen[0] |= first != ZERO
                        seen[1] |= second != ZERO and first != second
                    va = column(A)
                    assert pos(acc(tuple(4*scale0**4*x for x in va), -1, first))
                    assert pos(acc(tuple(scale0**4*x for x in va), -1, second))
            # Full is four times the expectation for the unscaled rows.
            assert pos(full)
            assert pos(acc(tuple(28*scale0**4*x for x in V), -1, full))
    assert all(seen)
    print("Ordered mixed-path triangles and common-row third moment passed.")


def inner(a, b):
    return sum(x.conjugate()*y for u, v in zip(a, b) for x, y in zip(u, v))


def op(A, x):
    # Receiver operator on columns of x, with ordinary ket convention.
    return mm(x, [list(r) for r in zip(*A)])


def signed(x):
    return x[:len(x)//2] + matrix_scale(x[len(x)//2:], -1)


def check_row_gram():
    rng = Random(67)
    # Verify the transpose in the row allowance, allowing E to mix both past paths.
    def mat(n, k):
        return [[rng.randrange(-1, 2) + 1j*rng.randrange(-1, 2)
                 for _ in range(k)] for _ in range(n)]
    X = [mat(2, 3) for _ in range(4)]
    z = mat(4, 2)
    e = mat(4, 2)
    e = mm(e, matrix_adjoint(e))
    F = blockdiag(pauli(1, 3), matrix_scale(pauli(1, 3), -1))
    W = blockdiag([[1, -1j]], [[1, 1j]])
    assert mm(matrix_adjoint(W), W) == plus(F, eye(4))
    Z = []
    for w in W:
        row = matrix_scale(X[0], 0)
        for c, a in zip(w, X):
            row = plus(row, matrix_scale(a, c))
        Z.append(row)
    change = matrix_scale(eye(2), 0)
    for group, sgn in ((Z, 1), (X, -1)):
        for a in group:
            change = plus(change, matrix_scale(mm(a, matrix_adjoint(a)), sgn))
    left = inner(z, mm(e, op(change, z)))
    xi = [op(matrix_adjoint(a), z) for a in X]
    right = sum(F[j][i]*inner(xi[i], mm(e, xi[j]))
                for i, j in product(range(4), repeat=2))
    assert left == right and left != 0 and left.imag == 0
    # A primal-dual pair for the row allowance, with noncommuting
    # density rho and test D. Clear scalar denominators in the PSD tests.
    rho, d = (1, 0, 0, 4), (0, 1, 1, 0)
    four_s, two_phi = (4, 2, 2, 1), (1, 2, 2, 4)
    assert pos(four_s) and pos(acc(four_s, -4, d))
    assert pos(two_phi) and pos(acc(acc(ZERO, 2, rho), -1, two_phi))
    assert prod(rho, d) != prod(d, rho)
    assert sum(prod(rho, four_s)[::3]) == 2 * sum(prod(two_phi, d)[::3]) == 8
    # For scalar rows b is the nuclear norm of the matrix of columns.
    # Evaluate its square on a normalized two-column stack by the Gram
    # trace and determinant, using the Gram before dividing by two.
    separate = [[1, 0], [0, 1]]
    duplicated = [[1, 1], [0, 0]]
    for stack, target in ((separate, 2), (duplicated, 1)):
        gram = mm(matrix_adjoint(stack), stack)
        det = gram[0][0]*gram[1][1] - gram[0][1]*gram[1][0]
        assert matrix_trace(gram) + 2*isqrt(det) == 2*target
    print("Row Gram transpose, positive allowance and common-input example passed.")


def check_pairing():
    # Two matrix factors on a four-dimensional space. Scale by integer
    # powers of two to test the array equality and defect bound.
    def vec(values):
        return [[z] for z in values]
    xi = vec([1, 0, 0, 1])
    for perturb in (0, 1, 2):
        zeta = vec([1, perturb, 0, 1])
        sums = [matrix_scale(eye(4), 0) for j in range(2)]
        gap, overlap = 0, 0
        for lab in range(4):
            A = pauli(1, lab)
            X = matrix_scale(kron(A, eye(2)), 1/2)
            Y = matrix_scale(kron(eye(2), [list(row) for row in zip(*A)]), 1/2)
            for i, mat in enumerate((X, Y)):
                sums[i] = plus(sums[i], mm(mat, matrix_adjoint(mat)))
            a, b = mm(matrix_adjoint(X), zeta), mm(matrix_adjoint(Y), xi)
            lhs = inner(mm(Y, zeta), mm(X, xi))
            assert lhs == inner(a, b)
            overlap += lhs
            gap += norm2(plus(a, matrix_scale(b, -1)))
        assert sums == [eye(4), eye(4)]
        assert gap == norm2(xi) + norm2(zeta) - 2*overlap.real
        assert gap == perturb**2
    print("Commutant pairing and alignment defect passed.")


def prefix(a):
    # Conjugated decoder bra times sqrt(2). A phase on the first
    # qubit, a controlled permutation and a Hadamard give these rows.
    return [[(1j**b)*sign(a & b)*int(k == (i ^ b)) for b in range(2)
             for k in range(8)] for i in range(8)]


def full_columns(a, suffix, val, phases):
    # Direct encoded columns times 4, without using prefix().
    cols = prepare(2, 1, suffix, val, phases)
    return [[(1j**b)*sign(a & b)*z for z in cols[k ^ b]]
            for b in range(2) for k in range(8)]


def check_score():
    rng = Random(711)
    B, C = kron(pauli(1, 1), eye(2)), kron(eye(2), pauli(1, 3))
    BC = mm(B, C)
    assert BC == mm(C, B)
    HX = kron([[1, 0], [0, 0]], eye(2))
    assert mm(B, HX) != mm(HX, B)
    assert mm(C, HX) == mm(HX, C)
    def vectors():
        return [[rng.randrange(-2, 3) + 1j*rng.randrange(-2, 3)
                 for _ in range(4)] for _ in range(16)]
    p, q = vectors(), vectors()
    u = plus(p, q)
    change = plus(BC, matrix_scale(eye(4), -1))
    total = plus(B, C)
    diff = plus(B, matrix_scale(C, -1))
    law = list(hashes(2, 1))
    nonzero = False
    for trial in range(12):
        val = law[trial % len(law)]
        phases = [1j**rng.randrange(4) for _ in range(8)]
        mask = trial % 2
        # Check all physical supports for this reduced two-step experiment.
        supports = []
        for j in range(8):
            a, suffix = (j >> 2) ^ mask, j % 4
            output = full_columns(a, suffix, val, phases)
            G = matrix_scale([list(r) for r in zip(*mm(output, matrix_adjoint(output)))], 1/2)
            R = outside(2, 1, suffix, val, phases)
            W = prefix(a)
            assert mm(matrix_adjoint(W), mm(R, W)) == G
            assert mm(G, G) == matrix_scale(G, 8) and matrix_trace(G) == 16
            supports.append(G)
        assert all(sum(G[i][j] for G in supports) == 8*(i == j)
                   for i, j in product(range(16), repeat=2))
        for i, j in ((0, 1), (1, 5), (3, 4)):
            # Score before taking the path average, i.e. omit the common 1/2.
            left = 0
            for index, sgn in ((i, 1), (j, -1)):
                left += inner(u, mm(supports[index], op(plus(change, matrix_scale(total, sgn)), u)))
            P = prefix((i >> 2)^mask) + prefix((j >> 2)^mask)
            p0, q0 = mm(P, p), mm(P, q)
            R = blockdiag(outside(2, 1, i % 4, val, phases),
                          outside(2, 1, j % 4, val, phases))
            W = matrix_scale(R, 1/2)
            assert mm(matrix_adjoint(W), W) == R
            x, y = mm(W, p0), mm(W, q0)
            v = plus(x, y)
            right = inner(v, plus(op(change, v), signed(op(total, v))))
            assert right == left and right.imag == 0
            dp = -inner(x, plus(op(change, x), signed(op(diff, x))))
            dq = -inner(y, plus(op(change, y), matrix_scale(signed(op(diff, y)), -1)))
            assert dp.imag == dq.imag == 0 and min(dp.real, dq.real) >= 0
            split = inner(v, signed(plus(op(C, x), op(B, y)))) + inner(y, op(change, x))
            assert left == 2*split.real - dp - dq
            # The signed correction uses the product B H_X in this order.
            F = plus(R, matrix_scale(eye(16), -1))
            corr = signed(op(B, op(HX, p0)))
            jb = inner(y, signed(op(B, op(HX, x))))
            assert jb == inner(q0, mm(F, corr)) + inner(q0, corr)
            nonzero |= (jb != 0 and jb != inner(y, signed(op(HX, op(B, x)))))
    assert nonzero
    print("Reduced two-stage support, score, disagreement and correction identities passed.")


def check_successive_measurements():
    check_lengths()
    check_symbols()
    check_history()
    check_row_gram()
    check_pairing()
    check_last_block()
    check_third()
    check_score()


def check_phase_compression(field, s, tables):
    """A linear phase translates Walsh inputs, leaving only a message mask."""
    n, r = field.n, 1 << s
    M = 1 << (n - s)
    v = [sum(field.tr[field.mul[a][1 << j]] << j for j in range(n))
         for a in field.R]
    check(sorted(v) == list(field.R), "trace characters give all translations")
    for table in set(tables):
        lt = [sum(parity(table[1 << j] & z) << j for j in range(n - s))
              for z in range(r)]
        masks = Counter()
        for value in v:
            left, right = divmod(value, r)
            mask = left ^ lt[right]
            masks[mask] += 1
            for z in range(r):
                check((left ^ lt[z]) == (mask ^ lt[z ^ right]), "translated graph")
        check(masks == Counter({i: r for i in range(M)}), "uniform compressed mask")


def check_parameters():
    """Independent integer and rational checks of the bounds in the text."""
    for n in range(2, 257):
        for s in range(1, n):
            m, d = n - s, (n + s - 1) // s
            a = (n + d - 1) // d
            j, b = d * a - n, s - a
            check(0 <= j < a <= s and j < d, "integer selector")
            check(n + j + b + m == 2*n - a + j <= 2*n - 1, "projected key")
            kappa = min(1 << b, (m + j + b - 1) // b) if b else 1
            if m == 1:
                check(d == 2 and kappa <= 2, "one-bit comparison")
            check(3*n + 2*max(m, s) - s == 2*n + m + 2*max(m, s),
                  "linear phase saving")
            if s >= 3:
                check(10 * 8 + 1 == 9**2 and ((1 << (s-3)) << m) == 1 << (n-3),
                      "short public list")
    # sqrt(2)>24/17 and sqrt(198)<15, with strict integer tests.
    check(Q(24, 17)**2 < 2 and Q(9, 8) + 4 / (Q(24, 17)-1) < 11,
          "sharpened Schur sum")
    check(2 * 11 * Q(9, 2) == 99, "squared tail cost")
    subtotal = 10 + 2*(35+3) + 99 + Q(1, 2) + Q(5*99, 2) + 5*60
    check(subtotal == 733 and (2*374 - subtotal)**2 > 198, "comparison constant")
    check(2 - 3*(Q(1, 8) + Q(4, 32)) == Q(5, 4) and 347**2 > 3*200**2,
          "support constant 512")
    check(5 + 5 <= 10 and 18 < 5**2 and 4*10 == 40 and 16*10 == 160,
          "positive comparison rank constants")
    check(25 + 1 + 5 + 24 + 2*(78 + 7 + 48) == 321, "terminal agreement costs")
    check(2*321 + Q(100, 1000) < 4*1000, "advantage after error propagation")
    print("Integer selector, key counts and comparison constants passed.")


# Shared Pauli frames. In these tests (u, f, v) denote the support P,
# signed difference A and centered support F in the paper. The scalar r
# in the receiver examples is M/2. Dense matrices use lists of rows.
def weight(x):
    return bin(x).count("1")


def frame_sign(x):
    return (-1) ** (weight(x) % 2)


def remainder(a, b):
    while a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length() - b.bit_length())
    return a


def modulus(d):
    # Small test fields only. The paper constructs general fields by towers.
    for f in range((1 << d) + 1, 2 << d, 2):
        if all(remainder(f, g) for g in range(2, 1 << (d // 2 + 1))):
            return f
    raise AssertionError("no irreducible polynomial")


class FrameField:
    def __init__(self, degree):
        self.d = degree
        self.q = 1 << degree
        self.f = modulus(degree)
        self.dual = [sum(self.trace(self.mul(v, 1 << i)) << i
                         for i in range(degree)) for v in range(self.q)]
        assert sorted(self.dual) == list(range(self.q))
        for a in range(1, self.q):
            assert len({self.mul(a, b) for b in range(self.q)}) == self.q

    def mul(self, a, b):
        c = 0
        while b:
            if b & 1:
                c ^= a
            a <<= 1
            if a & self.q:
                a ^= self.f
            b >>= 1
        return c

    def trace(self, x):
        y = 0
        for _ in range(self.d):
            y ^= x
            x = self.mul(x, x)
        assert y in (0, 1)
        return y


frame_field = lru_cache(None)(FrameField)


def curve_frame(h, m, t, w):
    k = frame_field(h)
    out = []
    for a in range(1 << m):
        x0 = k.mul(w or 1, a)
        x1 = k.mul(t, x0)
        z0 = k.mul(t, x1)
        z1 = k.mul(t, z0)
        out.append(x0 | (x1 << h) | (k.dual[z0] << (2*h))
                   | (k.dual[z1] << (3*h)))
    return out


def packed_frame(n, m, t, slope):
    k, l = frame_field(n), frame_field(n-m)
    out = []
    for a in range(1 << m):
        x = a | (l.mul(t, a) << m)
        out.append(x | (k.dual[k.mul(slope, x)] << n))
    return out


def symplectic_sign(a, b, n):
    mask = (1 << n) - 1
    return frame_sign((((a >> n) & b) ^ ((b >> n) & a)) & mask)


def check_frame(n, m, z):
    assert len(set(z)) == 1 << m and z[0] == 0
    assert all(0 <= x < 1 << (2*n) for x in z)
    for a in range(1 << m):
        for i in range(m):
            b = 1 << i
            assert z[a ^ b] == z[a] ^ z[b]
            assert symplectic_sign(z[a], z[b], n) == 1


def frame_walsh(a):
    a = list(a)
    step = 1
    while step < len(a):
        for j in range(0, len(a), 2*step):
            for i in range(j, j + step):
                u, v = a[i], a[i+step]
                a[i], a[i+step] = u+v, u-v
        step *= 2
    return a


def check_labels():
    # Count raw seed trials with multiplicity for the probability law.
    # Deduplicate only for reporting, by (qubits, message bits, ordered table).
    cubic_trials = characters = packed_trials = 0
    cubic_tables, packed_tables = set(), set()
    neg = False
    for h, m, b in [(1, 1, 0), (2, 2, 1), (2, 2, 2), (3, 2, 2),
                    (3, 3, 3), (4, 2, 2), (4, 3, 4)]:
        n, q = 2*h, 1 << h
        hist = [[0] * (1 << (2*n)) for _ in range((1 << m) - 1)]
        for t, w in product(range(1 << b), range(q)):
            z = curve_frame(h, m, t, w)
            check_frame(n, m, z)
            cubic_tables.add((n, m, tuple(z)))
            if w == 0:
                assert z == curve_frame(h, m, t, 1)
            for a, val in enumerate(z[1:]):
                hist[a][val] += 1
            cubic_trials += 1
        for masses in hist:
            # The symplectic pairing permutes the ordinary Walsh characters.
            spec = frame_walsh(masses)
            assert spec[0] == q << b
            assert max(spec[1:]) <= 3*q
            assert sum(x*x for x in spec) == len(masses)*sum(v*v for v in masses)
            characters += len(spec)-1
            neg |= min(spec) < 0
    assert neg
    for n, m, tbits in [(3, 1, 2), (4, 2, 2), (5, 2, 2), (5, 2, 3),
                        (6, 2, 3), (6, 3, 3), (7, 3, 4)]:
        seen = set()
        for t, r in product(range(1 << tbits), range(1 << n)):
            z = packed_frame(n, m, t, r)
            check_frame(n, m, z)
            packed_tables.add((n, m, tuple(z)))
            assert seen.isdisjoint(z[1:])
            seen.update(z[1:])
            xmask = (1 << n)-1
            for a in range(1, 1 << m):
                assert z[a] & xmask & ((1 << m)-1) == a
            packed_trials += 1
        assert len(seen) == (1 << (n+tbits))*((1 << m)-1)
    assert (cubic_trials, len(cubic_tables), characters) == (442, 397, 697845)
    assert (packed_trials, len(packed_tables)) == (3552, 3424)
    print("Label checks, seed trials with multiplicity:",
          cubic_trials, "cubic trials,", len(cubic_tables), "distinct tables,",
          characters, "nonconstant character sums,", packed_trials,
          "packed trials,", len(packed_tables), "distinct tables")


# A signed word is i**p X**x Z**z. The raw product phase matters.
def generators(n, labels):
    ans = []
    for j in range((len(labels)-1).bit_length()):
        v = labels[1 << j]
        x, z = v & ((1 << n)-1), v >> n
        ans.append((x, z, weight(x & z) % 4))
    return ans


def times(a, b):
    x, z, p = a
    y, w, q = b
    return (x ^ y, z ^ w, (p+q+2*weight(z & y)) % 4)


def words(n, labels):
    gen = generators(n, labels)
    out = []
    for a, label in enumerate(labels):
        w = (0, 0, 0)
        for j, g in enumerate(gen):
            if a & (1 << j):
                w = times(w, g)
        assert (w[0] | (w[1] << n)) == label
        assert times(w, w) == (0, 0, 0)
        out.append(w)
    for i, j in product(range(len(out)), repeat=2):
        assert times(out[i], out[j]) == out[i ^ j]
    return out


def action(word, j, transpose=False):
    x, z, p = word
    if transpose:
        p = -p
    return j ^ x, (1j ** p) * frame_sign(j & z)


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def dense_scale(t, a):
    return [[t*x for x in row] for row in a]


def dense_add(*args):
    return [[sum(col) for col in zip(*rows)] for rows in zip(*args)]


def dense_sub(a, b):
    return [[x-y for x, y in zip(u, v)] for u, v in zip(a, b)]


def dense_trace(a):
    return sum(a[i][i] for i in range(len(a)))


def dag(a):
    return [[x.conjugate() for x in row] for row in zip(*a)]


def dense_mul(a, *others):
    for b in others:
        cols = list(zip(*b))
        a = [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]
    return a


def dense(word_list, y, take, n, transpose=True):
    size = 1 << n
    a = [[0] * size for _ in range(size)]
    for u, w in enumerate(word_list):
        if take(u):
            for j in range(size):
                i, v = action(w, j, transpose)
                a[i][j] += frame_sign(y & u) * v
    return a


def score_operators(ws, y, d, n):
    f = dense(ws, y, lambda a: frame_sign(a & d) == -1, n)
    v = dense(ws, y, lambda a: a != 0 and frame_sign(a & d) == 1, n)
    return dense_add(v, identity(1 << n)), f, v


def check_residual(n, ws, y, d, u, v):
    # Physical index j = j_left + L*j_right.  Pick B times C equal to
    # (-1)^(a.y) W_a.  Evaluate N <v_EPR, A (B times C) v_EPR> exactly
    # by summing the matching entries of A, without building the joint space.
    assert n % 2 == 0
    half, size = n//2, 1 << n
    l = 1 << half
    count = 0
    for a in range(1, len(ws)):
        if frame_sign(a & d) != 1:
            continue
        x, z, phase = ws[a]
        xa, za = x % l, z % l
        xb, zb = x >> half, z >> half
        pb = weight(xb & zb)
        left = (xa, za, (phase-pb+2*weight(a & y)) % 4)
        right = (xb, zb, pb % 4)
        assert times(left, left) == times(right, right) == (0, 0, 0)
        prod = residual = weighted = 0
        for j in range(size):
            ia, ca = action(left, j % l)
            ib, cb = action(right, j >> half)
            i, coeff = ia + l*ib, ca*cb
            target, value = action(ws[a], j)
            assert (i, coeff) == (target, frame_sign(a & y)*value)
            prod += (i == j)*coeff
            residual += v[i][j]*coeff
            weighted += u[i][j]*coeff
        assert prod == 0 and residual == size
        assert weighted-dense_trace(u) == 0
        count += 1
    return count


def check_projectors():
    count = residuals = 0
    examples = [(4, curve_frame(2, 2, t, w))
                for t, w in product(range(4), range(1, 4))]
    examples += [(4, packed_frame(4, 2, 2, 7)),
                 (6, packed_frame(6, 3, 4, 13))]
    nonreal = negative = False
    for n, labels in examples:
        size, msize = 1 << n, len(labels)
        ws = words(n, labels)
        for x, z, p in ws:
            nonreal |= bool(p % 2)
            negative |= (p-weight(x & z)) % 4 == 2
        # Each Q below is M times the transposed projector.
        qs = [dense(ws, y, lambda a: True, n) for y in range(msize)]
        assert dense_add(*qs) == dense_scale(msize, identity(size))
        for y, q in enumerate(qs):
            assert dag(q) == q and dense_trace(q) == size
            raw = dense(ws, y, lambda a: True, n, False)
            assert q == [list(row) for row in zip(*raw)]
            assert dense_mul(q, q) == dense_scale(msize, q)
            for j in range(msize.bit_length()-1):
                # Check the generator eigenvalue on every column.
                for row in range(size):
                    k, coeff = action(ws[1 << j], row, True)
                    assert all(coeff*q[row][l] == frame_sign(y & (1 << j))*q[k][l]
                               for l in range(size))
            for d in range(1, msize):
                u, f, v = score_operators(ws, y, d, n)
                assert dense_add(u, f) == q and dense_sub(u, f) == qs[y ^ d]
                residuals += check_residual(n, ws, y, d, u, v)
                assert u == dag(u) and f == dag(f)
                if size <= 16:
                    assert dense_mul(f, f) == dense_scale(msize//2, u)
                    assert dense_mul(u, u) == dense_scale(msize//2, u)
                    assert dense_mul(u, f) == dense_scale(msize//2, f)
                count += 1
    assert nonreal and negative
    assert (count, residuals) == (212, 324)
    print("Exact signed projector checks:", count, "mask/difference cases")
    print("Exact isolated-residual checks:", residuals, "common-word choices")


def check_frame_score():
    # Clear denominators. The scalar decisions are b/5 and c/5.
    count = 0
    for r, a, b, c in product([1, 2, 4, 8], [-1, 0, 1], range(-5, 6), range(-5, 6)):
        u, f = r*abs(a), r*a
        excess = u*(b*c-25)+5*f*(b+c)
        assert excess <= min(10*f*c, 10*f*b)
        assert 2*(10*f*c-excess) == ((u+f)*(5-b)*(5+c)+(u-f)*(5+b)*(5-c))
        assert 2*(excess+50*u) == (u+f)*(5+b)*(5+c)+(u-f)*(5-b)*(5-c)
        count += 1
    assert count == 1452
    print("Exact joint-score identities:", count, "cases")


# Two-by-two receiver tests. H = HS(C^2), with B acting by left
# multiplication and C by right multiplication. Lists carry the physical index.
FRAME_I2 = identity(2)
TOL = 3e-8


def frame_close(x, y):
    if isinstance(x, list):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            frame_close(a, b)
    else:
        assert abs(x-y) < TOL*(1+abs(x)+abs(y)), (x, y)


def mul2(a, *rest):
    for b in rest:
        (x, y), (z, w) = a
        (r, s), (t, u) = b
        a = [[x*r+y*t, x*s+y*u], [z*r+w*t, z*s+w*u]]
    return a


def real(x):
    frame_close(x.imag, 0)
    return x.real


def eigs(a):
    frame_close(a, dag(a))
    mid = real(dense_trace(a))/2
    rad = math.hypot(a[0][0].real-mid, abs(a[0][1]))
    return mid-rad, mid+rad


def psd2(a):
    assert eigs(a)[0] >= -TOL, a


def calc(a, f):
    lo, hi = eigs(a)
    if hi-lo < 1e-13:
        return dense_scale(f((lo+hi)/2), FRAME_I2)
    slope = (f(hi)-f(lo))/(hi-lo)
    return dense_add(dense_scale(slope, a), dense_scale(f(lo)-slope*lo, FRAME_I2))


def root2(a):
    assert eigs(a)[0] > 1e-12
    return calc(a, math.sqrt)


def invroot2(a):
    assert eigs(a)[0] > 1e-12
    return calc(a, lambda x: 1/math.sqrt(x))


def random2(rng):
    return [[complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
             for _ in range(2)] for _ in range(2)]


def observable(rng):
    h = random2(rng)
    h = dense_add(h, dag(h))
    h = dense_sub(h, dense_scale(real(dense_trace(h))/2, FRAME_I2))
    return dense_scale(1/eigs(h)[1], h)


def row(xs):
    return dense_add(*(mul2(x, dag(x)) for x in xs))


def col(xs):
    return dense_add(*(mul2(dag(x), x) for x in xs))


def hs_inner(xs, ys):
    return sum(dense_trace(mul2(dag(x), y)) for x, y in zip(xs, ys))


def hs_norm2(xs):
    return real(hs_inner(xs, xs))


def diff(xs, ys):
    return [dense_sub(x, y) for x, y in zip(xs, ys)]


def adjoints(xs):
    return [dag(x) for x in xs]


def apply_blocks(a, xs, coeff=1):
    # a acts only on the list coordinate, leaving matrix entries unchanged.
    out = []
    for line in a:
        x = y = z = w = 0
        for t, mat in zip(line, xs):
            if t:
                (r, s), (u, v) = mat
                x += t*r
                y += t*s
                z += t*u
                w += t*v
        out.append([[coeff*x, coeff*y], [coeff*z, coeff*w]])
    return out


def factor_pair(size, rng):
    # Enforce X_i^* zeta = xi Z_i^*.  Then both row bounds and
    # Cauchy-Schwarz in the row duality formula are equalities.
    xs = [random2(rng) for _ in range(size)]
    norm = invroot2(row(xs))
    xs = [mul2(norm, x) for x in xs]
    zeta = [[1.0, .12+.09j], [.12-.09j, .31]]
    a = col([mul2(dag(zeta), x) for x in xs])
    xi = root2(a)
    zs = [mul2(dag(zeta), x, invroot2(a)) for x in xs]
    frame_close(row(xs), FRAME_I2)
    frame_close(col(zs), FRAME_I2)
    for x, z in zip(xs, zs):
        frame_close(mul2(dag(x), zeta), mul2(xi, dag(z)))
    p = [mul2(x, xi) for x in xs]
    q = [mul2(zeta, z) for z in zs]
    t = 1/math.sqrt(hs_norm2([dense_add(x, y) for x, y in zip(p, q)]))
    xi, zeta = dense_scale(t, xi), dense_scale(t, zeta)
    p, q = [dense_scale(t, x) for x in p], [dense_scale(t, y) for y in q]
    d2 = hs_norm2([xi])
    frame_close(hs_inner(q, p), d2)
    frame_close(hs_norm2([zeta]), d2)
    frame_close(hs_norm2(p)+hs_norm2(q)+2*d2, 1)
    return (xs, xi, p), (adjoints(zs), dag(zeta), adjoints(q)), d2


def regularize(fac, kappa):
    xs, xi, p = fac
    t = dense_add(FRAME_I2, dense_scale(1/kappa, col(xs)))
    z = invroot2(t)
    xs = [mul2(x, z) for x in xs]
    newxi = mul2(root2(t), xi)
    psd2(dense_sub(FRAME_I2, row(xs)))
    psd2(dense_sub(dense_scale(kappa, FRAME_I2), col(xs)))
    frame_close([mul2(x, newxi) for x in xs], p)
    frame_close(hs_norm2([newxi]), hs_norm2([xi])+hs_norm2(p)/kappa)
    return xs, newxi, p


def sandwich(r, h):
    return real(dense_trace(mul2(r, h, r, h)))


def check_fourier(fac, n, kappa):
    xs, _, p = fac
    rhohalf = root2(row(p))
    f = []
    size = 1 << n
    # G_ij = X_i X_j^*.  Evaluate Tr_N(P G) via the Pauli permutation.
    for label in range(size*size):
        word = generators(n, [0, label])[0]
        parts = []
        for i in range(size):
            j, coeff = action(word, i)
            parts.append(dense_scale(coeff, mul2(xs[i], dag(xs[j]))))
        h = dense_add(*parts)
        frame_close(h, dag(h))
        f.append(sandwich(rhohalf, h))
    spectrum = frame_walsh(f)
    assert min(spectrum) >= -TOL
    frame_close(sum(spectrum)/(size*size), f[0])
    assert f[0] <= hs_norm2(p)+TOL
    assert spectrum[0]/(size*size) <= kappa*hs_norm2(p)/size+TOL
    # Parseval constant term in the positive pairing.
    total = 0
    for x, y in product(xs, xs):
        a = mul2(x, dag(y))
        total += dense_trace(mul2(rhohalf, dag(a), rhohalf, a))
    frame_close(spectrum[0]/size, total)


def repair(fac, u, r, stats, prefix, packed):
    xs, xi, p = fac
    tx = apply_blocks(u, xs, 1/math.sqrt(r))
    pp = apply_blocks(u, p, 1/math.sqrt(r))
    h = dense_sub(row(tx), row(xs))
    # Expand the reversed Gram contraction to test the transpose.
    h2 = dense_add(*(mul2(y, dag(x)) for x, y in zip(xs, diff(apply_blocks(u, xs), xs))))
    frame_close(h, h2)
    rho, theta = row(p), row(pp)
    psd2(dense_sub(dense_scale(r, rho), theta))
    rh = root2(rho)
    # The closed-form optimizer uses invertible theta in these examples.
    th, thi = root2(theta), invroot2(theta)
    a = mul2(th, h, th)
    ap = calc(a, lambda t: max(t, 0))
    proj = calc(a, lambda t: float(t > 0))
    major = mul2(thi, ap, thi)
    psi = mul2(th, proj, th)
    psd2(major)
    psd2(dense_sub(major, h))
    psd2(psi)
    psd2(dense_sub(theta, psi))
    cost = real(dense_trace(mul2(theta, major)))
    frame_close(cost, dense_trace(mul2(psi, h)))
    frame_close(cost, dense_trace(ap))
    z = mul2(invroot2(rho), psi, invroot2(rho))
    psd2(z)
    psd2(dense_sub(dense_scale(r, FRAME_I2), z))
    frame_close(cost, dense_trace(mul2(rh, h, rh, z)))
    sh, sz = sandwich(rh, h), sandwich(rh, z)
    assert cost**2 <= sh*sz + TOL
    assert sz <= r*real(dense_trace(psi)) + TOL
    stats[prefix+"cost"] += cost
    stats[prefix+"variance"] += sh
    stats[prefix+"z"] += sz
    stats[prefix+"mass"] += real(dense_trace(psi))
    stats[prefix+"indef"] += int(eigs(h)[0] < -1e-6 < 1e-6 < eigs(h)[1])
    stats[prefix+"noncomm"] += int(hs_norm2([dense_sub(mul2(theta, h), mul2(h, theta))]) > 1e-12)
    if packed:
        major = calc(h, abs)
    e = invroot2(dense_add(FRAME_I2, major))
    psd2(dense_sub(FRAME_I2, mul2(e, row(tx), e)))
    ep = [mul2(e, y) for y in pp]
    frame_close(ep, [mul2(e, x, xi) for x in tx])
    err = hs_norm2(diff(pp, ep))
    assert hs_norm2(ep) <= hs_norm2(pp)+TOL
    if packed:
        assert err <= r*real(dense_trace(mul2(rho, h, h)))+TOL
    else:
        assert err <= cost+TOL
    stats[prefix+"err"] += err
    stats[prefix+"projected"] += hs_norm2(pp)
    return pp, ep, mul2(h, h)


def mixed_gram_check(left, right, f, b, detailed):
    xs, xi, p = left
    ys, zt, qt = right
    fp = apply_blocks(f, p)
    lhs = hs_inner(adjoints(qt), [mul2(b, a) for a in fp])
    v = dense_add(*(mul2(a, y) for a, y in zip(fp, ys)))
    frame_close(lhs, dense_trace(mul2(zt, b, v)))
    val = hs_norm2([v])
    assert abs(lhs)**2 <= hs_norm2([zt])*val+TOL
    if detailed:
        # xi = rho^(1/2) L. Conjugate the right multiplication through
        # L before using J(T)=T^* on the Hilbert-Schmidt standard form.
        rho = mul2(xi, dag(xi))
        rh, l = root2(rho), mul2(invroot2(rho), xi)
        frame_close(mul2(l, dag(l)), FRAME_I2)
        fx = apply_blocks(f, xs)
        total = direct = 0
        for i, j in product(range(len(xs)), repeat=2):
            g = mul2(dag(fx[i]), fx[j])
            h = mul2(ys[j], dag(ys[i]))
            k = mul2(l, dag(h), dag(l))
            direct += dense_trace(mul2(dag(xi), g, xi, h))
            total += dense_trace(mul2(rh, dag(g), rh, k))
        frame_close(direct, val)
        frame_close(total, val)
    return val


def receiver_tests(packed):
    # With n=4, m=2 the packed example has g=0. The matrix identities
    # still apply, but this is outside the strict range of the packed frame theorem.
    n, m, kappa = 4, 2, 3
    size, msize, r = 1 << n, 1 << m, 1 << (m-1)
    if packed:
        labels = [packed_frame(n, m, t, z) for t in range(4) for z in range(size)]
    else:
        labels = [curve_frame(2, m, t, w) for t, w in product(range(4), repeat=2)]
    beta = max(sum(symplectic_sign(u, lab[a], n) for lab in labels)
               for a in range(1, msize) for u in range(1, size*size))/len(labels)
    beta = max(beta, 0)
    gamma_p = size/len(labels)
    rng = random.Random(11491+int(packed))
    left, right, d2 = factor_pair(size, rng)
    lp, lq = regularize(left, 1), regularize(right, 1)
    rp, rq = regularize(left, kappa), regularize(right, kappa)
    check_fourier(rp, n, kappa)
    check_fourier(rq, n, kappa)
    p, q = left[2], adjoints(right[2])
    v0 = [dense_add(x, y) for x, y in zip(p, q)]
    kp, kq = hs_norm2([lp[1]]), hs_norm2([lq[1]])
    frame_close(kp+kq, 1)
    count = indef = noncomm = 0
    for d in range(1, msize):
        stats = Counter()
        hsq = {prefix: dense_scale(0, FRAME_I2) for prefix in "pq"}
        num = len(labels)*msize
        for lab in labels:
            ws = words(n, lab)
            for y in range(msize):
                u, f, _ = score_operators(ws, y, d, n)
                b, c = observable(rng), observable(rng)
                pp, ep, hp = repair(rp, u, r, stats, "p", packed)
                qt, et, hq = repair(rq, conjugate_entries(u), r, stats, "q", packed)
                hsq["p"] = dense_add(hsq["p"], hp)
                hsq["q"] = dense_add(hsq["q"], hq)
                tt, eq = adjoints(qt), adjoints(et)
                frame_close(tt, apply_blocks(u, q, 1/math.sqrt(r)))
                joint = hs_inner(tt, [mul2(b, x, c) for x in pp])
                fixed = hs_inner(eq, [mul2(b, x, c) for x in ep])
                frame_close(joint, hs_inner(q, [mul2(b, x, c) for x in apply_blocks(u, p)]))
                assert abs(fixed) <= math.sqrt(hs_norm2([rp[1]])*hs_norm2([rq[1]]))+TOL
                stats["mixed"] += (joint-hs_inner(tt, pp)).real
                stats["baseline"] += hs_inner(tt, pp).real
                stats["repairloss"] += abs(joint-fixed)
                stats["fixedabs"] += abs(fixed)
                val = mixed_gram_check(lp, lq, f, b, count % 29 == 0)
                stats["gram"] += val
                fp, fq = apply_blocks(f, p), apply_blocks(f, q)
                stats["pc"] += abs(hs_inner(p, [mul2(x, c) for x in fp]))
                stats["qb"] += abs(hs_inner(q, [mul2(b, x) for x in fq]))
                stats["mb"] += abs(hs_inner(q, [mul2(b, x) for x in fp]))
                stats["mc"] += abs(hs_inner(q, [mul2(x, c) for x in fp]))
                uv, fv = apply_blocks(u, v0), apply_blocks(f, v0)
                dv = [dense_add(dense_sub(mul2(b, x, c), x), mul2(b, z), mul2(z, c))
                      for x, z in zip(uv, fv)]
                score = real(hs_inner(v0, dv))
                assert score <= 2*real(hs_inner(v0, [mul2(b, z) for z in fv]))+TOL
                assert score <= 2*real(hs_inner(v0, [mul2(z, c) for z in fv]))+TOL
                stats["score"] += score
                count += 1
        indef += stats["pindef"] + stats["qindef"]
        noncomm += stats["pnoncomm"] + stats["qnoncomm"]
        avg = {k: value/num for k, value in stats.items()}
        frame_close(avg["baseline"], d2)
        var = (r-1)*(beta+kappa/size)
        err = math.sqrt(r*gamma_p*kappa) if packed else (r*var)**.25
        for name, z in (("p", rp[2]), ("q", rq[2])):
            mass = hs_norm2(z)
            frame_close(avg[name+"projected"], mass)
            assert avg[name+"variance"] <= var*mass+TOL
            assert avg[name+"mass"] <= mass+TOL
            assert avg[name+"z"] <= r*mass+TOL
            assert avg[name+"cost"]**2 <= avg[name+"z"]*avg[name+"variance"]+TOL
            assert avg[name+"cost"] <= math.sqrt(r*var)*mass+TOL
            if packed:
                mean_square = dense_scale(1/num, hsq[name])
                psd2(dense_sub(dense_scale(gamma_p*kappa, FRAME_I2), mean_square))
                allowance = r*real(dense_trace(mul2(row(z), mean_square)))
            else:
                allowance = math.sqrt(avg[name+"z"]*avg[name+"variance"])
            assert avg[name+"err"] <= allowance+TOL and allowance < mass
        lin = gamma_p if packed else r*(beta+1/size)
        mix = gamma_p if packed else 2*lin
        assert avg["pc"] <= math.sqrt(lin)*kp+TOL
        assert avg["qb"] <= math.sqrt(lin)*kq+TOL
        assert avg["gram"] <= mix*kp+TOL
        assert max(avg["mb"], avg["mc"]) <= math.sqrt(mix*kp*kq)+TOL
        # Use the measured mean-square losses before substituting the
        # uniform constants. These bounds are specific to the chosen rows.
        p2, q2 = hs_norm2(p), hs_norm2(q)
        loss = math.sqrt(avg["perr"]*q2) + math.sqrt(avg["qerr"]*p2)
        mixed = avg["fixedabs"] + loss - d2
        score = 2*(sum(avg[k] for k in ("pc", "qb", "mb", "mc")) + mixed)
        assert avg["repairloss"] <= loss+TOL and loss < 2*math.sqrt(p2*q2)
        assert avg["mixed"] <= mixed+TOL and mixed < math.sqrt(p2*q2)-d2
        assert avg["score"] <= score+TOL and score < 2

        # Loose aggregate checks only: delta_kappa exceeds one and the
        # uniform score bound exceeds two in both four-qubit examples.
        # Keep the substitutions separate from the tighter tests above.
        uniform_score = 2*(math.sqrt(lin)+math.sqrt(mix)+err)+1/kappa
        assert avg["perr"] <= err**2*p2+TOL and avg["qerr"] <= err**2*q2+TOL
        assert avg["repairloss"] <= 2*err*math.sqrt(p2*q2)+TOL
        assert avg["mixed"] <= err+1/(2*kappa)+TOL
        assert avg["score"] <= uniform_score+TOL
    assert indef > 0 and noncomm > 0
    print("Packed" if packed else "Curve", "receiver tests:", count,
          "keys/differences,", indef, "indefinite defects,", noncomm,
          "noncommuting state/defect pairs")
    print(f" Loose aggregate checks only: delta_kappa={err:.4f},"
          f" uniform score bound={uniform_score:.4f}",
          "(packed boundary g=0)" if packed else "(cubic)")


def conjugate_entries(a):
    # Conjugating the list representation by X -> X^* conjugates coefficients.
    return [[z.conjugate() for z in row] for row in a]


# Larger Clifford circuits. Binary matrices are lists of column bit strings.
def matvec(cols, v):
    out = 0
    while v:
        bit = v & -v
        out ^= cols[bit.bit_length()-1]
        v ^= bit
    return out


def binary_transpose(cols):
    return [sum(((x >> j) & 1) << i for i, x in enumerate(cols))
            for j in range(len(cols))]


def complete_basis(xs, n):
    pivots, cols = {}, []
    for x in xs+[1 << j for j in range(n)]:
        z = x
        while z:
            i = z.bit_length()-1
            if i not in pivots:
                pivots[i] = z
                cols.append(x)
                break
            z ^= pivots[i]
    assert cols[:len(xs)] == xs and len(cols) == n
    a, b = list(cols), [1 << i for i in range(n)]
    for j in range(n):
        k = next(k for k in range(j, n) if (a[k] >> j) & 1)
        a[k], a[j] = a[j], a[k]
        b[k], b[j] = b[j], b[k]
        for i in range(n):
            if i != j and (a[i] >> j) & 1:
                a[i] ^= a[j]
                b[i] ^= b[j]
    assert [matvec(cols, x) for x in b] == [1 << j for j in range(n)]
    return cols, b


def check_circuit(n, xs, zs, rng):
    m = len(xs)
    t, ti = complete_basis(xs, n)
    tt, tit = binary_transpose(t), binary_transpose(ti)
    g = [matvec(tt, z) for z in zs]+[0]*(n-m)
    g[m:] = binary_transpose(g)[m:]
    assert binary_transpose(g) == g
    d = [matvec(tit, matvec(g, v)) for v in ti]
    assert binary_transpose(d) == d
    assert [matvec(d, x) for x in xs] == zs

    def gamma(v):
        # Evaluate S and controlled-Z phases on |v>.
        p = 0
        for j in range(n):
            if (v >> j) & 1:
                p += ((d[j] >> j) & 1)+2*weight(v & d[j] & ((1 << j)-1))
        return p % 4

    bits = 0
    for i, (x, z) in enumerate(zip(xs, zs)):
        diff_phase = (gamma(x)-weight(z & x)) % 4
        assert diff_phase in (0, 2)
        bits |= (diff_phase//2) << i
        assert matvec(ti, x) == 1 << i
        for v in [0, rng.getrandbits(n), rng.getrandbits(n)]:
            assert (gamma(v ^ x)-gamma(v)-weight(x & z)
                    -2*weight(v & z)) % 4 == diff_phase

    # Compare two computational amplitudes separated by each flip.
    # The phase ratio is independent of the random suffix.
    for _ in range(3):
        msg, mask = rng.getrandbits(m), rng.getrandbits(m)
        prefix = msg ^ mask ^ bits
        u = rng.getrandbits(n)
        v = matvec(t, u)
        assert matvec(ti, v) == u
        phase = gamma(v)+2*weight(prefix & u)
        decoded = 0
        for i, (x, z) in enumerate(zip(xs, zs)):
            other = matvec(ti, v ^ x)
            new_phase = gamma(v ^ x)+2*weight(prefix & other)
            delta = (phase+weight(x & z)+2*weight(v & z)-new_phase) % 4
            assert delta in (0, 2)
            decoded |= (delta//2) << i
        assert decoded ^ mask == msg
    return weight(bits)


def poly_gcd(a, b):
    while b:
        a, b = b, remainder(a, b)
    return a


class CircuitField(FrameField):
    # Deterministic small-suite search, avoiding exponential-size lookup tables.
    # For each degree use a polynomial whose Frobenius tests prove irreducibility.
    def __init__(self, d):
        self.d, self.q = d, 1 << d
        for self.f in range(self.q+1, 2*self.q, 2):
            x = 2
            for j in range(1, d+1):
                x = self.mul(x, x)
                if j <= d//2 and poly_gcd(x ^ 2, self.f) != 1:
                    break
            else:
                if x == 2:
                    break
        else:
            raise AssertionError("no irreducible polynomial")
        traces = [self.trace(remainder(1 << j, self.f)) for j in range(2*d-1)]
        self.pair = [sum(traces[i+j] << j for j in range(d)) for i in range(d)]


def check_cliffords():
    rng = random.Random(8713)
    tests = flips = 0
    for h, m, b in [(8, 2, 6), (16, 4, 12), (20, 4, 12), (64, 16, 48)]:
        k = CircuitField(h)
        for j in range(4):
            t = rng.getrandbits(b) if j else 0
            w = rng.getrandbits(h) if j > 1 else 0
            xs, zs = [], []
            for i in range(m):
                a = k.mul(w or 1, 1 << i)
                c = k.mul(t, a)
                e = k.mul(t, c)
                f = k.mul(t, e)
                xs.append(a | (c << h))
                zs.append(matvec(k.pair, e) | (matvec(k.pair, f) << h))
            flips += check_circuit(2*h, xs, zs, rng)
            tests += 1
    for n, m in [(16, 5), (64, 16)]:
        k, l = CircuitField(n), CircuitField(n-m)
        for _ in range(4):
            t, slope = rng.getrandbits(n-m), rng.getrandbits(n)
            xs = [(1 << i) | (l.mul(t, 1 << i) << m) for i in range(m)]
            zs = [matvec(k.pair, k.mul(slope, x)) for x in xs]
            flips += check_circuit(n, xs, zs, rng)
            tests += 1
    assert flips > 0
    print("Exact Clifford tests:", tests, "circuits up to 128 qubits,", flips,
          "nonzero generator sign corrections")


def check_frame_parameters():
    # Cubic bound, in units of 2^(-(b-2m)/4).  The first coefficient is
    # at most 7/4 since 1/sqrt(2)<3/4.
    # Compare all the exponents after multiplying by four.
    assert 4**2 < 2*3**2  # 1/sqrt(2) < 3/4
    assert 7+2+1 <= 3*4
    count = 0
    for n in range(7, 1025):
        h = n//2
        q = 1 << h
        for m in range(1, (n-1)//6 + 1):
            b = h - m + (n % 2)
            assert 1 <= m <= h and 2*m < b <= h
            # Count t and raw w choices before multiplying by the mask.
            assert (1 << b)*q*(1 << m) == 1 << n
            assert b-2*m == (n+1)//2-3*m
            assert 2*(b-m) >= b-2*m
            assert 4*(2*h-b) >= b-2*m
            if n == 8*m:
                assert 8*(b-2*m) == n and b == 3*m
            count += 1
    # For the packed bound, R gamma_p = 2^(-g-1) and kappa^3 = 2^(g+1).
    # Enumerate the subspace dimensions and compare the resulting raw
    # key counts and moments to the claimed interval of integer budgets.
    count2 = 0
    for n in range(3, 161):
        N = 1 << n
        for m in range(1, (n-1)//2 + 1):
            M = 1 << m
            R0 = M//2
            budgets = []
            for tbits in range(m+1, n-m+1):
                D1 = N * (1 << tbits)
                length = (D1*M).bit_length()-1
                budgets.append(length)
                g = length-n-2*m
                assert R0*N * (1 << (g+1)) == D1
                # gamma_p^3 <= (R0*gamma_p)^2, with denominators cleared.
                assert N**3 <= (R0*N)**2 * D1
                count2 += 1
            assert budgets == list(range(n+2*m+1, 2*n+1))
    for m in range(1, 4097):
        h, b = 5*m, 3*m
        assert h+b+m == 9*m < 2*h and b-2*m == m
    print("Exact parameter checks:", count, "one-key-bit-per-qubit cases,",
          count2, "higher-rate budgets, 4096 shorter-key examples")


def check_frame_comparisons():
    """Average the actual signed coefficients in an orthonormal Pauli basis."""
    cases = Counter()
    # Reference maxima on the nonidentity directions, indexed by (n, A/F).
    exact_maxima = {(9, "A"): Q(23, 32), (10, "A"): Q(47, 64),
                    (9, "F"): Q(3, 8), (10, "F"): Q(3, 8)}
    # Two cubic cases with b=h, two with ell=n, and one packed case.
    # Use the active register for both the word phases and the spectrum.
    for n, m, bits, packed in ((4, 2, 2, False), (6, 2, 3, False),
                               (9, 2, 3, False), (10, 2, 3, False),
                               (5, 2, 3, True)):
        h = n // 2
        active = n if packed else 2*h
        N, M = 1 << active, 1 << m
        slopes = N if packed else 1 << h
        labels = [(packed_frame(n, m, t, w) if packed else curve_frame(h, m, t, w))
                  for t, w in product(range(1 << bits), range(slopes))]
        seeds = len(labels)
        if (n, "A") in exact_maxima:
            assert bits == h + n % 2 - m
            assert seeds*M == 1 << n
        for d, odd in product(range(1, M), (True, False)):
            array = "A" if odd else "F"
            keep = [a for a in range(1, M) if (frame_sign(a & d) < 0) == odd]
            assert len(keep) == (M//2 if odd else M//2-1)
            gram = Counter()
            masses = Counter()
            for lab in labels:
                raw = words(active, lab)
                gen = generators(active, lab)
                factors = {}
                for a in keep:
                    x, z, phase = raw[a]
                    # Transposition reverses X,Z. Hermiticity makes the
                    # resulting phase equal to -phase modulo four.
                    diff = (-phase - weight(x & z)) % 4
                    assert diff in (0, 2)
                    factors[a] = 1 - diff
                    # Independently evaluate (W^T)_{x,0} = W_{0,x} by
                    # applying the generators to |x> in reverse order.
                    pos, amplitude = x, 1
                    for j in reversed(range(m)):
                        if a & (1 << j):
                            pos, unit = action(gen[j], pos)
                            amplitude *= unit
                    assert pos == 0 and amplitude == factors[a] * 1j**weight(x & z)
                    masses[lab[a]] += 1
                for y in range(M):
                    coeff = {lab[a]: factors[a]*frame_sign(a & y) for a in keep}
                    for u, v in product(coeff, repeat=2):
                        gram[u, v] += coeff[u]*coeff[v]
            # Entries of J in the D_z/sqrt(N) basis, scaled by seeds*M.
            assert all(c == 0 for (u, v), c in gram.items() if u != v)
            assert {u: N*c for (u, v), c in gram.items() if u == v} == {
                u: N*M*cnt for u, cnt in masses.items()}
            assert sum(masses.values()) == seeds*len(keep)
            if packed:
                assert max(masses.values()) == 1
                gamma_p = Q(max(N*c for c in gram.values()), seeds*M)
                assert gamma_p == Q(N, seeds) == Q(1, 1 << bits)
            else:
                # Conjugation eigenvalues times the seed count, in dual order.
                spec = frame_walsh(masses[z] for z in range(N*N))
                lam2 = (M//2)*max(Q(3, 1 << bits), Q(1, N))
                assert lam2 == Q(3*M, 2 << bits)
                assert spec[0] == seeds*len(keep) <= seeds*(N+1)*lam2
                peak = Q(max(spec[1:]), seeds)
                assert peak <= lam2
                if (n, array) in exact_maxima:
                    assert peak == exact_maxima[n, array]
                    if d == 1:
                        print(f" Cubic ell=n={n}, active={active}, m={m}, b={bits}:"
                              f" {array} maximum={peak} on {N*N-1} nonidentity directions")
                for u in (1, N+1, N*N-1):
                    index = ((u % N) << active) | (u >> active)
                    assert spec[index] == sum(c*symplectic_sign(u, z, active)
                                              for z, c in masses.items())
            cases["packed" if packed else "cubic"] += 1
    assert cases == {"cubic": 24, "packed": 6}
    print("Global frame comparisons:", sum(cases.values()),
          "signed array/difference cases (24 cubic, 6 packed)")
    # This separate loop checks the integer exponents, without forming spectra.
    rate_cases = 0
    for n in range(5, 1025):
        h = n//2
        q = 1 << h
        for m in range(1, (n-1)//4 + 1):
            b = h - m + (n % 2)
            assert 1 <= m < b <= h
            assert (1 << b)*q*(1 << m) == 1 << n
            # Compare the moment coefficient R0*(3/2^b) to the
            # advertised (3/2)*2^(-ceil(n/2)+2m) using integers.
            R0 = 1 << (m-1)
            assert 2*R0 * (1 << ((n+1)//2-2*m)) == 1 << b
            rate_cases += 1
    print("Cubic ell=n global exponent arithmetic:", rate_cases, "length pairs")


def check_shared_frames():
    """Run exact frame tests and the two standard-library receiver examples."""
    check_labels()
    check_projectors()
    check_frame_score()
    check_cliffords()
    receiver_tests(False)
    receiver_tests(True)
    check_frame_parameters()
    check_frame_comparisons()


# Joint recovery. These checks use polynomial coefficients without reduction,
# with integer pairs for Gaussian integers and fractions for the row tests.
def require(ok, *details):
    if not ok:
        raise AssertionError(details)


def popcount(x):
    return bin(x).count("1")


def hash_parity(x):
    return popcount(x) & 1


def polynomial_sign(x):
    return 1 - 2 * hash_parity(x)


def poly_product(x, y):
    """Polynomial product without reduction in F_2[t]."""
    z = 0
    while y:
        if y & 1:
            z ^= x
        x <<= 1
        y >>= 1
    return z


def poly_cube(x):
    return poly_product(poly_product(x, x), x)


def key_part_lengths(m, s):
    n = m + s
    return (m, n - 1, s + 2 * m - 2, 2 * n - 1, 3 * n - 2)


def hash_forms(m, s, x):
    """Rows acting on the concatenation of tapes r,d."""
    nr = m + s - 1
    base = x | (poly_product(x, x) << nr)
    return tuple(base << i for i in range(s))


def linear_hash(m, s, r, d, x):
    out = 0
    for i in range(s):
        for j in range(m):
            if x >> j & 1:
                out ^= (((r >> (i + j)) ^ (d >> (i + 2 * j))) & 1) << i
    return out


def hash_rank(rows):
    pivots = {}
    for word in rows:
        while word:
            i = word.bit_length() - 1
            if i not in pivots:
                pivots[i] = word
                break
            word ^= pivots[i]
    return len(pivots)


def check_hash():
    singles = pairs = 0
    for m in range(1, 7):
        for s in (1, 2, 3, 4, 7, 11):
            table = [hash_forms(m, s, x) for x in range(1, 1 << m)]
            for rows in table:
                require(hash_rank(rows) == s, "single rank", m, s, rows)
                singles += 1
            for x, y in combinations(table, 2):
                require(hash_rank(x + y) == 2 * s, "pair rank", m, s, x, y)
                pairs += 1

    # For a fixed pair count every fiber, including all extensions.
    m, s = 2, 3
    _, nr, nd, _, _ = key_part_lengths(m, s)
    fibers = Counter()
    for r, d in product(range(1 << nr), range(1 << nd)):
        values = []
        for x in (1, 3):
            value = linear_hash(m, s, r, d, x)
            from_forms = sum(hash_parity(row & (r | (d << nr))) << i
                             for i, row in enumerate(hash_forms(m, s, x)))
            require(value == from_forms)
            values.append(value)
        x, y = values
        fibers[x & 1, y & 1, x >> 1, y >> 1] += 1
    require(len(fibers) == 1 << (2 * s))
    require(set(fibers.values()) == {1 << (nr + nd - 2 * s)})
    return singles, pairs, len(fibers)


def hankel_exponent(n, b, y):
    coords = [i for i in range(n) if y >> i & 1]
    return sum((b >> (i + j)) & 1 for i in coords for j in coords) % 4


def polynomial_exponent(n, b, c, y):
    return (hankel_exponent(n, b, y) + 2 * hash_parity(c & poly_cube(y))) % 4


def gate_exponent(n, b, c, y):
    # Independent diagonal circuit from the gate description.
    out = 0
    for i in range(n):
        if not y >> i & 1:
            continue
        out += b >> (2 * i) & 1
        for j in range(i + 1, n):
            out += 2 * (y >> j & 1) * (b >> (i + j) & 1)
        for j in range(n):
            out += 2 * (y >> j & 1) * (c >> (i + 2 * j) & 1)
    return out % 4


def check_phases():
    polar = triples = 0
    for n in range(1, 5):
        domain = range(1 << n)
        for b in range(1 << (2 * n - 1)):
            q = [hankel_exponent(n, b, y) for y in domain]
            for x, y in product(domain, repeat=2):
                require((q[x ^ y] - q[x] - q[y]) % 4 == 2 * hash_parity(b & poly_product(x, y)))
                polar += 1
    for n in range(1, 7):
        seen = set()
        for x, y, z in combinations_with_replacement(range(1 << n), 3):
            sig1 = x ^ y ^ z
            sig2 = poly_product(x, y) ^ poly_product(y, z) ^ poly_product(z, x)
            cubes = poly_cube(x) ^ poly_cube(y) ^ poly_cube(z)
            require(cubes == poly_cube(sig1) ^ poly_product(sig1, sig2)
                    ^ poly_product(poly_product(x, y), z))
            data = sig1, sig2, cubes
            require(data not in seen, "triple collision", n, data)
            seen.add(data)
            triples += 1
    return polar, triples


FOURTH_ROOTS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def check_recovery_circuit(m, s, key):
    """Amplitudes are powers of i with the common 1/sqrt(N) suppressed."""
    w, r, d, b, c = key
    n = m + s
    N = 1 << n
    M = 1 << m
    L = [linear_hash(m, s, r, d, u) for u in range(M)]
    phases = [polynomial_exponent(n, b, c, i) for i in range(N)]
    require(phases == [gate_exponent(n, b, c, i) for i in range(N)])
    inputs = set()
    for z in range(M):
        amplitudes = []
        for v in range(1 << s):
            transpose_v = sum(hash_parity(L[1 << j] & v) << j for j in range(m))
            word = (z ^ w ^ transpose_v) | (v << m)
            inputs.add(word)
            amp = [(phases[i] + 2 * hash_parity(i & word)) % 4 for i in range(N)]
            amplitudes.append(amp)

            # Undo the phase and use the complete inverse Walsh matrix.
            recovered = []
            for t in range(N):
                vals = [FOURTH_ROOTS[(amp[i] - phases[i] + 2 * hash_parity(t & i)) % 4]
                        for i in range(N)]
                coeff = tuple(map(sum, zip(*vals)))
                require(coeff in ((0, 0), (N, 0)))
                if coeff == (N, 0):
                    recovered.append(t)
            require(recovered == [word])
            suffix = recovered[0] >> m
            decoded = (recovered[0] & (M - 1)) ^ w
            for j in range(m):
                decoded ^= hash_parity(suffix & L[1 << j]) << j
            require(decoded == z)
        for i, j in product(range(N), repeat=2):
            vals = [FOURTH_ROOTS[(a[j] - a[i]) % 4] for a in amplitudes]
            actual = tuple(map(sum, zip(*vals)))
            u = (i ^ j) & (M - 1)
            exp = (phases[j] - phases[i] + 2 * hash_parity((z ^ w) & u)) % 4
            factor = (1 << s) if L[u] == (i ^ j) >> m else 0
            require(actual == tuple(factor * t for t in FOURTH_ROOTS[exp]), "transpose", i, j)
    require(inputs == set(range(N)))


def check_recovery_circuits():
    total = 0
    for key in product(*(range(1 << length) for length in key_part_lengths(1, 1))):
        check_recovery_circuit(1, 1, key)
        total += 1
    for m, s in ((2, 1), (2, 2), (3, 1), (1, 3)):
        for i in range(8):
            key = tuple(((37 * i + 19 * j + 7) ** 3 + 11 * i * j) % (1 << length)
                        for j, length in enumerate(key_part_lengths(m, s)))
            check_recovery_circuit(m, s, key)
            total += 1
    return total


def phase_tape_sum(exps):
    """Sum i^(dot(tape,exps)) over all binary tapes, without rounding."""
    re, im = 1, 0
    for z in exps:
        u, v = FOURTH_ROOTS[z % 4]
        re, im = re * (1 + u) - im * v, im * (1 + u) + re * v
    return re, im


def ordered_entry_moments():
    """Sum over all 2^19 keys at m=2,s=1 via exact factorization.

    Test every ordered 1-, 2- and 3-edge word away from the zero
    diagonal. Use all hash tapes and the actual phase for each basis
    bit. This computation does not use the multiset criterion to sum.
    """
    m, s, n = 2, 1, 3
    wlen, nr, nd, nb, nc = key_part_lengths(m, s)
    M, N = 1 << m, 1 << n
    total = 1 << sum(key_part_lengths(m, s))
    require(total == 1 << 19)
    edges = [(i, j) for i in range(N) for j in range(N) if i != j]
    graph, angle, fixed = {}, {}, {}
    z = 2
    for edge in edges:
        i, j = edge
        u = (i ^ j) & (M - 1)
        mask = 0
        for r, d in product(range(1 << nr), range(1 << nd)):
            if linear_hash(m, s, r, d, u) == ((i ^ j) >> m):
                mask |= 1 << (r | (d << nr))
        graph[edge] = mask
        coeffs = [2 * (u >> h & 1) for h in range(wlen)]
        coeffs += [hankel_exponent(n, 1 << h, j) - hankel_exponent(n, 1 << h, i)
                   for h in range(nb)]
        coeffs += [polynomial_exponent(n, 0, 1 << h, j) - polynomial_exponent(n, 0, 1 << h, i)
                   for h in range(nc)]
        angle[edge] = tuple(coeffs)
        fixed[edge] = polynomial_sign(z & u)

    def word_sum(word):
        mask = (1 << (1 << (nr + nd))) - 1
        sign = 1
        for edge in word:
            mask &= graph[edge]
            if not mask:
                return 0, 0
            sign *= fixed[edge]
        deg = map(sum, zip(*(angle[edge] for edge in word)))
        re, im = phase_tape_sum(deg)
        factor = sign * popcount(mask)
        return factor * re, factor * im

    def triangle(word):
        (i, j), (a, b), (c, d) = word
        if a != j:
            (a, b), (c, d) = (c, d), (a, b)
        return (j == a and b == c and d == i
                and len({x & (M - 1) for x in (i, j, b)}) == 3)

    second, third = {}, {}
    count = 0
    for degree in (1, 2, 3):
        for word in product(edges, repeat=degree):
            actual = word_sum(word)
            expected = 0
            if degree == 2:
                (i, j), reverse = word
                if reverse == (j, i) and (i ^ j) & (M - 1):
                    expected = total >> s
                if actual[0]:
                    second[word] = actual[0]
            if degree == 3:
                if triangle(word):
                    expected = total >> (2 * s)
                if actual[0]:
                    third[word] = actual[0]
            require(actual == (expected, 0), "entry moment", word, actual, expected)
            count += 1
    require(len(second) == 48 and len(third) == 384)
    return total, second, third, count


def check_field_transfer(total, second, third):
    """Compare the full message block in Section 17 with Section 2 at m=2, s=1."""
    f = PhaseField(3)
    tables = hash_maps(3, 1)
    # As in ordered_entry_moments, the message is 2 and the prefix uses
    # the low two bits. The field tables put the prefix in the high bits.
    label = [2 * (i % 4) + i // 4 for i in f.R]
    cube = [f.mul[x][f.mul[x][x]] for x in f.R]
    phases = []
    for w, b, c in product(range(4), f.R, f.R):
        phases.append([(f.q[b][x] + 2 * (f.tr[f.mul[c][cube[x]]]
                        ^ parity((2 ^ w) & (x >> 1)))) % 4 for x in label])
    keys = len(tables) * len(phases)
    require(keys == 1 << 12)
    active, angles = {}, {}
    for i, j in product(f.R, repeat=2):
        if i == j:
            continue
        u, v = divmod(label[i] ^ label[j], 2)
        active[i, j] = sum(1 << k for k, h in enumerate(tables) if h[u] == v)
        angles[i, j] = tuple(p[j] - p[i] for p in phases)

    # Scalar entries commute. Test each multiset once, including repetitions.
    # Sum the actual compressed phases without assuming a multiset rule.
    count = 0
    for degree, reference in enumerate(({}, second, third), start=1):
        for word in combinations_with_replacement(active, degree):
            valid = (1 << len(tables)) - 1
            for edge in word:
                valid &= active[edge]
            real = 0
            if valid:
                hist = Counter(sum(values) % 4 for values in zip(*(angles[e] for e in word)))
                require(hist[1] == hist[3], word)
                real = popcount(valid) * (hist[0] - hist[2])
            require(real * total == reference.get(word, 0) * keys, word)
            count += 1
    print(f"Field transfer: {count} scalar edge multisets over {keys} compressed keys")


# Small real matrices. The scalar entries are integers or fractions.
RECOVERY_I2 = ((1, 0), (0, 1))
RECOVERY_ZERO2 = ((0, 0), (0, 0))


def rat_scale(c, a):
    return tuple(tuple(c * x for x in row) for row in a)


def rat_add(a, b):
    return tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def rat_sub(a, b):
    return rat_add(a, rat_scale(-1, b))


def matrix_sum(items):
    out = RECOVERY_ZERO2
    for a in items:
        out = rat_add(out, a)
    return out


def rat_transpose(a):
    return tuple(zip(*a))


def rat_dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def rat_product(a, *args):
    for b in args:
        bt = rat_transpose(b)
        a = tuple(tuple(rat_dot(ra, cb) for cb in bt) for ra in a)
    return a


def rat_action(a, x):
    return tuple(rat_dot(row, x) for row in a)


def rat_tensor(a, b):
    return tuple(tuple(x * y for x in ra for y in rb) for ra in a for rb in b)


def rat_psd2(a):
    (x, y), (z, w) = a
    return y == z and x >= 0 and w >= 0 and x * w >= y * y


def check_ordered_moments(total, second, third):
    """Verify (17)-(19) with a noncommuting row. The denominator of each
    row entry is h. All moment matrices below are cleared of denominators.
    """
    h = 8
    raw = (
        ((1, 2), (0, -1)), ((0, 1), (2, 1)),
        ((1, -1), (1, 0)), ((-2, 0), (1, 2)),
        ((0, -2), (1, 1)), ((1, 2), (1, -2)),
        ((2, 0), (0, 1)), ((-1, 1), (1, 2)),
    )
    row = matrix_sum(rat_product(a, rat_transpose(a)) for a in raw)
    col = matrix_sum(rat_product(rat_transpose(a), a) for a in raw)
    require(rat_psd2(rat_sub(rat_scale(h ** 2, RECOVERY_I2), row)))
    require(rat_psd2(rat_sub(rat_scale(h ** 2, RECOVERY_I2), col)))  # u = 1
    groups = [matrix_sum(rat_product(rat_transpose(raw[i]), raw[i]) for i in (j, j + 4))
              for j in range(4)]
    require(rat_product(groups[0], groups[1]) != rat_product(groups[1], groups[0]))

    # The factor on a directed edge (i,j) of F is A_j A_i^*.
    coeff = {(i, j): rat_product(raw[j], rat_transpose(raw[i])) for i, j in product(range(8), repeat=2)}
    eg2 = matrix_sum(rat_scale(num, rat_product(coeff[a], coeff[b]))
                     for (a, b), num in second.items())
    require(rat_psd2(eg2))
    require(rat_psd2(rat_sub(rat_scale(total * h ** 4 // 2, RECOVERY_I2), eg2)))
    base = matrix_sum(rat_product(rat_transpose(a), eg2, a) for a in raw)
    centered = matrix_sum(rat_scale(num, rat_product(rat_transpose(raw[i]), coeff[a], coeff[b], raw[k]))
                          for ((i, k), a, b), num in third.items())
    s1, s2 = RECOVERY_ZERO2, RECOVERY_ZERO2
    for i, k, j in product(range(8), repeat=3):
        if len({i % 4, k % 4, j % 4}) == 3:
            x, y, z = raw[i], raw[k], raw[j]
            s1 = rat_add(s1, rat_product(rat_transpose(x), x, rat_transpose(z), z, rat_transpose(y), y))
            s2 = rat_add(s2, rat_product(rat_transpose(x), z, rat_transpose(y), x, rat_transpose(z), y))
    require(s1 != RECOVERY_ZERO2 and s2 != RECOVERY_ZERO2 and s1 != s2, "distinguish both orders")
    require(centered == rat_scale(total // 4, rat_add(s1, s2)), "triangle expansion")
    require(rat_psd2(rat_sub(rat_scale(4 * h ** 4, col), s1)))
    require(rat_psd2(rat_sub(rat_scale(h ** 4, col), s2)))
    # beta=1/2, u=1, RHS coefficient in (18) is 7/4.
    lhs = rat_add(base, centered)
    require(rat_psd2(lhs))
    require(rat_psd2(rat_sub(rat_scale(7 * total * h ** 4 // 4, col), lhs)))
    return s1, s2


def vecsum(items):
    return tuple(map(sum, zip(*items)))


def vplus(x, y):
    return tuple(a + b for a, b in zip(x, y))


def columns_ip(x, y):
    return sum(rat_dot(a, b) for a, b in zip(x, y))


def row_variance(row, t2, z, total, second):
    """Evaluate <z, E[G^2] z> from the enumerated, unconjugated moments."""
    # F_ij multiplies row[j] T^2 row[i]^*. Move its adjoint onto z.
    def edge(i, j):
        return rat_action(row[j], rat_action(t2, rat_action(rat_transpose(row[i]), z)))

    return sum(Q(weight, total) * rat_dot(edge(j, i), edge(a, b))
               for ((i, j), (a, b)), weight in second.items())


def check_alignment(total, second):
    # One input component on each side, padded with zero physical rows.
    # v is unnormalized. All the identities here are homogeneous.
    c = (3, 4)
    xi = zeta = (3, 0, 0, 4)
    shape = list(product(range(2), repeat=2))
    X, Y = [], []
    for i, j in shape:
        unit = tuple(tuple(int((a, b) == (i, j)) for b in range(2)) for a in range(2))
        X.append(rat_tensor(rat_scale(Q(c[j], 5), unit), RECOVERY_I2))
        Y.append(rat_tensor(RECOVERY_I2, rat_scale(Q(c[i], 5), rat_transpose(unit))))
    zero = rat_tensor(RECOVERY_ZERO2, RECOVERY_ZERO2)
    X.extend([zero] * 4)
    Y.extend([zero] * 4)
    for row in (X, Y):
        value = zero
        for a in row:
            value = rat_add(value, rat_product(a, rat_transpose(a)))
        require(value == rat_tensor(RECOVERY_I2, RECOVERY_I2))
    p = [rat_action(x, xi) for x in X]
    q = [rat_action(y, zeta) for y in Y]
    v = list(map(vplus, p, q))
    require(p != q and columns_ip(q, p) == rat_dot(xi, xi) == rat_dot(zeta, zeta))
    require(columns_ip(v, v) == columns_ip(p, p) + columns_ip(q, q) + 2 * rat_dot(xi, xi))
    require(vecsum(rat_action(rat_transpose(x), qi) for x, qi in zip(X, q)) == xi)
    for x, y in zip(X, Y):
        require(rat_action(rat_transpose(x), zeta) == rat_action(rat_transpose(y), xi))
    for i, j in shape:
        unit = tuple(tuple(int((a, b) == (i, j)) for b in range(2)) for a in range(2))
        tb = rat_tensor(unit, RECOVERY_I2)
        tc = rat_tensor(RECOVERY_I2, unit)
        require(columns_ip(q, [rat_action(tb, w) for w in p]) == rat_dot(zeta, rat_action(tb, zeta)))
        require(columns_ip(p, [rat_action(tc, w) for w in q]) == rat_dot(xi, rat_action(tc, xi)))

    # Mean-square calculation immediately before (23). Set u=2 and
    # form T_X^2 exactly rather than taking numerical square roots.
    for row, z, w, tensor_on_left in ((X, zeta, p, True), (Y, xi, q, False)):
        v2 = ((Q(18, 25), 0), (0, Q(32, 25)))
        t2 = ((Q(25, 34), 0), (0, Q(25, 41)))
        embed = ((lambda a: rat_tensor(a, RECOVERY_I2)) if tensor_on_left
                 else (lambda a: rat_tensor(RECOVERY_I2, a)))
        col = zero
        for op in row:
            col = rat_add(col, rat_product(rat_transpose(op), op))
        require(col == embed(v2))
        require(rat_product(rat_add(rat_tensor(RECOVERY_I2, RECOVERY_I2),
                                    rat_scale(Q(1, 2), col)), embed(t2))
                == rat_tensor(RECOVERY_I2, RECOVERY_I2))
        loss = row_variance(row, embed(t2), z, total, second)
        require(0 < loss <= columns_ip(w, w) / 2)
    return len(row)


def check_unequal_inputs(total, second):
    """Distinguish the two original columns in (23) and (24), with u=1."""
    # The nonzero entries of [[12,0,5],[16,0,0],[0,4,0]] index four
    # distinct prefixes. Its row and column norms give the Schmidt coefficients
    # of zeta and xi. The common normalization by 21 gives unit vectors.
    r, c = (13, 16, 4), (20, 4, 5)
    I = tuple(map(tuple, eye(3)))
    identity = rat_tensor(I, I)
    zero = rat_scale(0, identity)
    xi = tuple(Q(c[i], 21) * I[i][j] for i, j in product(range(3), repeat=2))
    zeta = tuple(Q(r[i], 21) * I[i][j] for i, j in product(range(3), repeat=2))
    require(xi != zeta and rat_dot(xi, xi) == rat_dot(zeta, zeta) == 1)
    X, Y = [], []
    for i, j, h in ((0, 0, 12), (0, 2, 5), (1, 0, 16), (2, 1, 4)):
        unit = tuple(tuple(a*b for b in I[j]) for a in I[i])
        x = rat_scale(Q(h, r[i]), rat_tensor(unit, I))
        y = rat_scale(Q(h, c[j]), rat_tensor(I, rat_transpose(unit)))
        require(rat_action(rat_transpose(x), zeta) == rat_action(rat_transpose(y), xi))
        X.append(x)
        Y.append(y)
    X.extend([zero] * 4)
    Y.extend([zero] * 4)

    # Independent scalar calculation: only prefixes 0,2 share a column
    # for X, and only 0,1 share a row for Y. For either pair the two
    # coefficients are d and 1, so T^2 contributes 1/(2+d^2).
    dx, dy = Q(12, 13), Q(3, 5)
    want_x = Q(13**2 + 16**2, 2 * 21**2) * (dx / (2 + dx**2))**2
    want_y = Q(20**2 + 5**2, 2 * 21**2) * (dy / (2 + dy**2))**2
    for label, row, opposite, own, expected in (
            ("X", X, zeta, xi, want_x), ("Y", Y, xi, zeta, want_y)):
        horizontal = col = zero
        for a in row:
            horizontal = rat_add(horizontal, rat_product(a, rat_transpose(a)))
            col = rat_add(col, rat_product(rat_transpose(a), a))
        require(horizontal == identity)
        t2 = tuple(tuple(Q(entry, 1 + col[i][i]) for entry in line)
                   for i, line in enumerate(identity))
        require(rat_product(rat_add(identity, col), t2) == identity)
        actual = row_variance(row, t2, opposite, total, second)
        swapped = row_variance(row, t2, own, total, second)
        require(actual == expected and swapped != expected, label, actual, swapped, expected)
        require(0 < actual <= rat_dot(own, rat_action(col, own)) / 2)
        print(f"Opposite input {label}: variance {actual}, exchanged input {swapped}")


def check_square_identity():
    """Extract all ordered coefficients of (25).

    Vectors x,y,e,f are formal generators. Operator labels are B,C,BC.
    The two orientations of each mixed term are checked separately.
    """
    x, y, e, f = (tuple(int(i == j) for i in range(4)) for j in range(4))
    g = tuple(a - b for a, b in zip(x, e))
    ell = tuple(a - b for a, b in zip(y, f))
    B, C, BC = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    Dp, Dq = (0, 1, -1), (1, 0, -1)
    coeff = Counter()

    def bilinear(sign, l, op, r):
        for i, j, k in product(range(4), range(4), range(3)):
            coeff[i, j, k] += sign * l[i] * r[j] * op[k]

    def square(sign, w, op):
        bilinear(sign, w, op, w)

    square(-1, vplus(x, y), BC)
    square(1, x, C)
    square(1, y, B)
    for l, op, r in ((ell, BC, g), (y, B, e), (f, C, x)):
        bilinear(1, l, op, r)
        bilinear(1, r, op, l)
    square(1, e, B)
    square(1, f, C)
    square(-1, vplus(x, f), Dp)
    square(-1, vplus(y, e), Dq)
    square(-1, vplus(e, f), BC)
    require(len(coeff) == 48 and all(v == 0 for v in coeff.values()), coeff)
    return len(coeff)


def check_recovery_constants():
    # At s >= 6, gamma <= 5/4 + 1/8 + 1/256. At the larger value
    # sqrt(2), the top eigenvalue of [[gamma, 2], [2, 0]] is 2 sqrt(2).
    require((Q(5, 4) + Q(1, 8) + Q(1, 256))**2 < 2)
    cases = 0
    for m, lam in product(list(range(1, 49)) + [128, 257], range(1, 65)):
        s = m + 2 * lam + 4
        require(sum(key_part_lengths(m, s)) == 9 * m + 7 * s - 6 == 16 * m + 14 * lam + 22)
        require(m + s == 2 * m + 2 * lam + 4)
        n = m + s
        require(3*n + 2*max(m, s) - s == 2*n + m + 2*s == 7*m + 8*lam + 16)
        a = Q(1, 1 << m)
        beta = Q(1, 1 << s)
        delta = Q(1, 1 << (m + lam + 2))
        u = 1 << (lam + 2)
        require(a / u == beta * u == delta)
        require(delta * delta == a * beta)
        require(a + 4 * delta == a * (1 + Q(1, 1 << lam)))
        require(16 * beta / 2 == Q(1, 1 << (2 * lam + m + 1)))
        require(beta * u + beta * beta * (4 * u * u + u)
              == delta * (1 + 4 * delta + beta))
        require(sum(key_part_lengths(m, s + 2)) - sum(key_part_lengths(m, s)) == 14)
        require(a * Q(1, 1 << (s + 2)) == (delta / 2) ** 2)
        cases += 1
    for k in range(1025):
        z = Q(k, 1024)
        require(16 * z * (1 - z) <= (z + 4 * (1 - z)) ** 2)
        require(Q(5, 2) * z + z + 4 * (1 - z) == 4 - z / 2 <= 4)
    return cases


def check_marginal_example():
    for m in range(2, 33):
        a = Q(1, 1 << m)
        A = ((1 - a, 0), (0, a))
        D = ((a, 0), (0, 1 - a))
        W = rat_scale(a * (1 - a), ((1, 1), (1, 1)))
        require(rat_add(A, D) == RECOVERY_I2)
        require(rat_product(rat_sub(A, rat_scale(a, RECOVERY_I2)),
                            rat_sub(D, rat_scale(a, RECOVERY_I2))) == RECOVERY_ZERO2)
        require(rat_psd2(W) and rat_psd2(rat_sub(A, W)) and rat_psd2(rat_sub(D, W)))
        require(rat_action(W, (1, 1)) == (2 * a * (1 - a),) * 2)
        require(2 * a * (1 - a) > a)
    return 31


def check_joint_recovery():
    single, pairs, fibers = check_hash()
    print(f"Hash ranks: {single} singles, {pairs} pairs, {fibers} extension fibers")
    polar, triples = check_phases()
    print(f"Phase identities: {polar} polarizations, {triples} multisets")
    print(f"Exact encoder/decoder instances: {check_recovery_circuits()}")
    total, second, third, count = ordered_entry_moments()
    assert count == 178808
    print(f"Ordered words: {count} over {total} keys, "
          f"{len(second)} nonzero second and {len(third)} nonzero third moments")
    check_field_transfer(total, second, third)
    s1, s2 = check_ordered_moments(total, second, third)
    print(f"Noncommuting triangle sums (common denominator 8^6): {s1}, {s2}")
    print(f"Aligned row coordinates: {check_alignment(total, second)}")
    check_unequal_inputs(total, second)
    print(f"Zero ordered coefficients of the joint identity: {check_square_identity()}")
    print(f"Parameter choices: {check_recovery_constants()}")
    print(f"Marginal matrix examples: {check_marginal_example()}")
    print("Joint recovery: PASS (exact finite checks).")


def check_coupled_bounds():
    """Exact scalar margins at the interfaces of the security estimates."""
    # A binary label in the refined joint estimate. Clear positive denominators.
    for s in range(1, 257):
        r = 1 << s
        if s < 6:
            assert r + 3 <= 35 < 100
            assert (1 + Q(3, r))/16 <= Q(5, 2)**2/r
        else:
            assert (Q(5, 4) + Q(1, 8) + Q(1, 4*r))**2 < 2
            assert 8*Q(1, 2*r) == Q(4, r) <= Q(5, 2)**2/r
        for m in (1, s, s+1):
            n, d = m+s, max(m, s)
            assert (6*n-s, 5*n-s, 3*n+2*d-s) == (5*n+m, 4*n+m, 2*n+m+2*d)
            # One independent mask preimage per private suffix.
            assert (1 << m)*r == 1 << n
    # The stopping length and the examples in Sections 3 and 5.
    assert next_power(32*(128+1+(1 << 36).bit_length())) == 8192
    for n in (2, 3, 1 << 16, 1 << 36):
        for s in (1, n-1):
            v = next_power(32*(s+1+n.bit_length()))
            ell, steps, last = key_count(n, s)
            assert last >= (127*v if steps else n) and last > s
            assert steps or ell == 8*next_power(n)
    for m, target in ((60, 180), (80, 200), (90, 210)):
        n, s = 120, 120-m
        d = (n+s-1)//s
        a = (n+d-1)//d
        assert 2*n-a+(d*a-n) == target

    # Use theta <= lambda^2/1000, 0 < lambda <= 1, delta <= a_0.
    assert 6 + 9 + 8 <= 24 and Q(24, 1000) < Q(1, 2)  # exp(x) <= 1/(1-x)
    assert 4*8 == 32 and 4*5 <= 5**2
    assert 2*40 + 2*5*2 == 100 and 2*32 + 2*100 <= 300
    assert Q(32, 1000) + 4 <= 5 and Q(1, 4) + 5 <= 3**2
    assert 1 + 4 + 1 == 6 and 4*6 == 24
    assert 2*(4+1)**2 <= (2*5)**2  # the opposite input after the factor 1/2
    assert 40*(2+Q(10, 1000)) <= 100
    assert (25-Q(400, 1000))**2 >= 2*16**2
    assert (7-Q(100, 1000))**2 >= 2*4**2
    assert 2*24 + 2*3*5 == 78 and 2*24 == 48
    assert 2*(25+1+5+24+2*(78+7+48)) == 642
    assert (642+Q(100, 1000))/4 < 1000

    # Equal coefficients, the ordered tail sum, and the four joint pairings.
    assert 2**2 == 2*(1+1) and Q(5, 4)*2 <= 3
    assert 2*(Q(5, 4))*(2+Q(3, 2)) < 10
    assert (1+Q(81, 256))/2 + Q(1, 7) <= 1
    assert Q(9, 8) + 4/(Q(24, 17)-1) < 11 and Q(24, 17)**2 < 2
    assert 2*11*Q(9, 2) == 99 and 2*99 == 198
    assert Q(3, 8)**2 > Q(1, 8) and 8*(Q(8, 7)+Q(8, 5)) < 23
    assert 23+Q(1, 64) < 24 and 4*8*24 < (60-8-24)**2
    assert 4*5*60 < 35**2
    assert 10+2*(35+3)+99+Q(1, 2)+Q(5, 2)*99+5*60 == 733
    assert 198 < (748-733)**2 and 748 == 2*374
    assert Q(1, 4)**2/4 == Q(1, 64) and 2**9 == 512
    assert 4*(10+1) == 44 and 10*8+1 == 9**2

    # In the distributional header hybrid only the unopened bit changes.
    for ell in range(1, 9):
        keys = range(1 << ell)
        slots = set(product(range(ell), (0, 1)))
        for k in keys:
            assert sorted(order ^ k for order in keys) == list(keys)
            for opened in keys:
                order = k ^ opened
                selected = {(i, (opened >> i) & 1) for i in range(ell)}
                header = {(i, j): (k >> i) & 1 for i, j in slots}
                assert (len(slots), len(header), len(selected)) == (2*ell, 2*ell, ell)
                for pos in range(ell):
                    branch = (pos, 1 ^ ((opened >> pos) & 1))
                    assert branch not in selected
                    header[branch] ^= 1
                assert all(header[i, j] == (j ^ ((order >> i) & 1)) for i, j in slots)
                assert all(header[i, j] == (k >> i) & 1 for i, j in selected)
        # Finite examples of the triangle and union bounds, including zero loss.
        for e in (0, 1, 3):
            eps, eta, delta = Q(1, 8), Q(e, 64), Q(e, 32)
            steps = [(-1)**i * eta for i in range(ell)]
            assert Q(1, 2)+eps+abs(sum(steps)) <= Q(1, 2)+eps+ell*eta
            assert 1-(1-delta)**ell <= ell*delta
    print("Field, prefix, terminal, comparison and header arithmetic passed.")


def check_two_coefficients():
    """Integer 2-by-2 rows test both coefficients before the excess bound."""
    eye = (1, 0, 0, 1)
    rows = [(1, 0, 0, 0), (0, 0, 1, 0), (1, 0, 1, 0), (0, 1, 0, -1)]
    states = [(1, 0, 0, 0), (2, 1, 1, 1), (1, -1, -1, 2)]
    # X_i = rows[i]/sqrt(3), with all later rows zero. Work before scaling.
    L = add(*(mul(x, adj(x)) for x in rows))
    V = add(*(mul(adj(x), x) for x in rows))
    assert L == scale(3, eye) and V == (4, 0, 0, 2)
    assert all(psd(r) for r in states)
    checks = 0
    for h, m, b in [(1, 1, 0), (2, 1, 1), (2, 2, 2), (3, 2, 2), (3, 3, 3)]:
        n, R0, beta = 2*h, 1 << (m-1), Q(3, 1 << b)
        N = 1 << n
        labels = [curve_frame(h, m, t, w) for t, w in product(range(1 << b), range(1 << h))]
        for odd in (False, True):
            # Difference one. The mask removes all terms with unequal words.
            counts = Counter(lab[a] for lab in labels for a in range(1, 1 << m)
                             if (a & 1) == odd)
            j = R0 if odd else R0-1
            assert sum(counts.values()) == j*len(labels)
            c0, c1 = Q(j, N), j*beta
            for kappa in (1, Q(4, 3), 3, 1 << (2*h-b)):
                if odd:
                    assert c0+c1 == R0*(beta+Q(1, N))
                else:
                    eta2 = c1+kappa*c0
                    assert R0*eta2 == R0*(R0-1)*(beta+Q(kappa, N))
                    if eta2:
                        # u^2=R0*eta^2/4, so the two costs are equal.
                        u2 = R0*eta2/4
                        assert u2 + R0*eta2/2 + (R0*eta2)**2/(16*u2) == R0*eta2
                    else:
                        assert m == 1 and not counts
            # Compute X D_z X^* without its global i-phase. The phase
            # squares to (-1)^(x.z), even with the Pauli transposed.
            mats = []
            for label, mass in counts.items():
                x, z = label & (N-1), label >> n
                y = add(*(scale(frame_sign(i & z), mul(rows[i ^ x], adj(row)))
                          for i, row in enumerate(rows) if (i ^ x) < len(rows)))
                sign = frame_sign(x & z)
                assert adj(y) == scale(sign, y)
                mats.append((mass*sign, y))
            bounds = []
            for r in states:
                partial = add(*(mul(adj(x), r, x) for x in rows))
                full = tr(mul(r, L, r, L))
                assert sq(partial) <= 12*sq(r) and full <= 9*sq(r)
                bounds.append(c0*sq(partial)+c1*full)
            for i, r in enumerate(states):
                for k, t in enumerate(states):
                    val = Q(sum(w*tr(mul(r, y, t, y)) for w, y in mats), len(labels))
                    assert val >= 0 and val**2 <= 4*bounds[i]*bounds[k]
                    if i == k:
                        assert val <= bounds[i] <= (12*c0+9*c1)*sq(r)
                    checks += 1
    print("Two-coefficient positive-input tests:", checks, "ordered cases including F=0.")


def check_manuscript_bounds():
    """Guard the printed constants separately from the arithmetic above."""
    from pathlib import Path

    source = Path(__file__).with_name("main.tex")
    if not source.exists():
        print("Printed bounds: SKIPPED (no companion main.tex)")
        return
    tex = source.read_text(encoding="utf-8")
    # Each tuple is checked in its own equation, so a second occurrence in
    # a summary table cannot hide a change to the statement or estimate.
    displays = {
        "jointbound": (r"\min\{1,\ a+4\sqrt{a\beta}\}",),
        "jointscale": (r"\delta=\sqrt{a\beta}", r"u=\sqrt{a/\beta}", r"a/u=\beta u=\delta"),
        "jointorders": (r"\preceq4u^2 V", r"\preceq u V"),
        "jointthird": (r"[\beta u+\beta^2(4u^2+u)]V",),
        "jointloss": (r"\tfrac{\delta}{4}(1+4\delta+\beta)P^2",),
        "jointopposite": (r"\tfrac14\beta P^2",),
        "jointother": (r"\tfrac{\delta}{4}(1+4\delta+\beta)Q^2", r"\tfrac14\beta Q^2"),
        "jointsquares": (r"-[x+f]_{D_p}-[y+e]_{D_q}-[e+f]_{BC}",),
        "jointcommon": (r"2ah^2+(a/u)(P^2+Q^2)",),
        "jointlinear": (r"\le3\delta h(P+Q)",),
        "high": (r"w[1+\logp(n/w)]^3", r"\min\{\tfrac12,1000\,2^{-s/2}\}"),
        "lower": (r"\frac{\sqrt2}{12}\,2^{-s/2}", r"\frac{M}{512\eps^2}", r"\eps\le1/32"),
        "bits": (r"\ell\ge n-9-2\log_2 C_0",),
        "main": (r"\ell=2n-1", r"\frac{\sqrt{1+6/r}}4", r"374\sqrt{2/r}"),
        "finite": (r"\ell=2n-a+j", r"374\sqrt{\kappa/r}", r"1& b=0", r"\min\{2^b,\lceil m'/b\rceil\}& b>0"),
        "rate": (r"2-1/d_\alpha", r"2^{-s/2}"),
        "curve": (r"\ell=h+b+m", r"3\cdot 2^{-(b-2m)/4}"),
        "exactkey": (r"\ell=n", r"3\cdot 2^{-(\lceil n/2\rceil-3m)/4}"),
        "examples": (r"n=8m,\quad s=7m", r"3\cdot 2^{-n/32}", r"n=10m,\quad s=9m", r"\ell=9m=9n/10", r"3\cdot 2^{-m/4}"),
        "packed": (r"2\cdot 2^{-(\ell-n-2m)/3}",),
        "residual": (r"EE'+2(E^2+(E')^2)",),
        "count": (r"\ell=n-d_*+8f+\sum_{\text{steps}}4vL^2",),
        "measure": (r"\delta=2^{-v/2}",),
        "forms": (r"12v(g-1)+T\le13T\le d/4",),
        "bias": (r"A/D+2\beta",),
        "history": (r"E_0=g\,2^v\sqrt{2^{1-d/2}+2L2^{-4v}}",),
        "testone": (r"\le 2\delta",),
        "regular": (r"\le 2^v I", r"+2^{-v}\|z\|^2"),
        "allowance": (r"\le2\delta",),
        "repair": (r"2\delta \bn_+(p)", r"5\delta \bn_+(p)^2", r"2\delta \cn_+(q)", r"5\delta \cn_+(q)^2"),
        "tests": (r"2\delta \bn_+(p)^2", r"2\delta \cn_+(q)^2", r"10\delta \bn_+(p)\cn_+(q)"),
        "carry": (r"h^2+32n\delta", r"\le5\theta"),
        "signed": (r"\le100\theta",),
        "drift": (r"\E\Delta^2\le 300\theta",),
        "localcov": (r"\le 2\beta\sum_{ab}",),
        "rowvar": (r"\le 2\beta u I", r"\E_*D_j^2\le\beta u I"),
        "triangles": (r"4\big[\beta u+\beta^2(4u^2+u)\big] V",),
        "oppositepaired": (r"\sqrt2\,\lambda", r"\sqrt{2\lambda}\,\Delta"),
        "pairedres": (r"\lambda+4\lambda^2+\lambda^3", r"\le6\lambda"),
        "finalcost": (r"h^2+5\lambda", r"\le 3", r"\le24\lambda", r"\le5\lambda"),
        "criterion": (r"\win-\tfrac12\le374\lambda",),
        "rigid": (r"\mu^{-1}\ge1+\frac{N^2}{2r\beta_A}",),
        "obstruction": (r"\frac{N^{3/2}}{160 C^2}", r"\frac{NM}{64 C}"),
        "quarter": (r"\ip q{FBCp}=\tfrac14", r"\ip q{(BC-I)p}=-\tfrac14", r"\ip q{P(BC-I)p}=0"),
        "framecombine": (r"\tfrac12(a_{\rm d}+a_{\rm o}+\delta_\kappa)", r"\frac1{4\kappa}"),
        "frametarget": (r"\sqrt{R_0(\beta+1/N)}", r"\sqrt2\,a_{\rm d}", r"[R_0(R_0-1)(\beta+\kappa/N)]^{1/4}"),
        "framecost": (r"u+\frac{R_0\eta^2}{4u}",),
        "frameestimate": (r"\frac{1+\sqrt2}{2}", r"\frac12\big[R_0(R_0-1)(\beta+\kappa/N)\big]^{1/4}", r"\frac1{4\kappa}"),
        "packedbound": (r"\sqrt{\gamma_{\rm p}}+\tfrac12\sqrt{R_0\gamma_{\rm p}\kappa}", r"\frac1{4\kappa}"),
        "curveglobal": (r"374\sqrt{3/2}\cdot 2^{-(b-m)/2}",),
        "packedglobal": (r"374\cdot 2^{-(\ell-n-m)/2}",),
        "twoorders": (r"T_H\preceq c_0 N\Pi+c_1\id", r"c_0,c_1\ge0"),
        "moment": (r"\le\mathcal L_c(B)^2", r"\le2\mathcal L_c(B)\mathcal L_c(C)"),
        "weighted": (r"c_1 L^2+c_0\sum_i X_i V_X X_i^*",),
        "excess": (r"\frac{\eta^2}{4u}I",),
        "tail": (r"\le99\lambda\norm p^2", r"\le24\lambda"),
        "budget": (r"\le(9/2)\norm p^2", r"\le\sqrt\lambda/2"),
        "allowances": (r"\le2^{-h}I+\Delta_{i,h}", r"\le2^h d_i^2 I/4"),
        "back": (r"2^{-2h}\Delta_{i,h}", r"2^{3(j-i)}H_j"),
        "mainrow": (r"\E Z\le2\lambda I",),
        "rowcost": (r"2h^2+\lambda(1-2h^2)\le1", r"a_1^2+b_1^2\le99\lambda", r"\le2\lambda I"),
        "meansq": (r"(\sqrt8+\sqrt{24})^2\lambda<60\lambda",),
        "sumjoint": (r"\tfrac12+\tfrac52\cdot99",),
        "sharp": (r"\frac{\sqrt{1+3/r}}4,\frac5{2\sqrt r}",),
        "third": (r"[\beta u+\beta^2(4u^2+u)] V_X",),
        "list": (r"\sqrt{10/L+1/r}",),
    }
    for name, terms in displays.items():
        marker = r"\label{eq:" + name + "}"
        check(tex.count(marker) == 1, marker)
        body = tex.split(marker, 1)[1].split(r"\end{equation}", 1)[0]
        for term in terms:
            check(term in body, marker + " missing " + term)
    other = (
        r"\pstr\le 2^{-m}(1+2^{-\lambda})", r"\pind\le\tfrac12+2^{-\lambda-(m+1)/2}",
        r"\gamma\le5/4+1/8+1/256<\sqrt2", r"p_{\rm joint}-a\le2\sqrt2\,\delta",
        r"s=m+2\lambda+4", r"9m+7s-6=16m+14\lambda+22", r"m+s=2m+2\lambda+4",
        r"\eps\le1000\,2^{-\lfloor\delta n\rfloor/2}", r"\eps\le1/\sqrt{2r}",
        r"n+2m<\ell\le 2n", r"n+m\le\ell\le2n", r"d\ge128v", r"\tau=\lfloor d/128\rfloor",
        r"127v", r"32w\le v<64w", r"v=8192", r"1\,415", r"d_*=1\,040\,556", r"\ell=82\,337\,210\,196<1.2n",
        r"E_0+2E_0\le3n\sqrt{2+2(n+1)}\,2^{-v}\le\delta", r"1000\theta\le2^{-s}",
        r"64n\delta+200\theta\le300\theta", r"400\theta+16\sqrt2\,\lambda\le25\lambda",
        r"[25+1+5+24+2(78+7+48)]\lambda=321\lambda", r"642\lambda+100\theta",
        r"\frac{25(1-\sqrt3/4)^2}{4096}", r"347^2>3\cdot200^2",
        r"\mathcal L\le4\eps/(1-\sqrt3/4)", r"\frac54\sqrt{\frac M{16K}}",
        r"\beta_A\le2/r", r"K\ge N^{3/2}/(40C^2)", r"a(P^2+Q^2)+2ah^2=a",
        r"c_0=j_L/N,\ c_1=j_L\beta", r"\eta^2=j_F(\beta+\kappa/N)", r"u=\sqrt{R_0}\eta/2",
        r"R_0\gamma_{\rm p}=2^{-g-1}", r"\tfrac74(R_0\gamma_{\rm p})^{1/3}",
        r"\tfrac12(1+81/256)+\tfrac17", r"9/8+4/(\sqrt2-1)<11", r"\sum_i M_iM_i^*\le11I",
        r"\lambda/64", r"<23\lambda", r"(733+\sqrt{198})\lambda<748\lambda",
        r"r+3\le35<100", r"2\sqrt2\sqrt{1/(2r)}=2/\sqrt r\le5/(2\sqrt r)",
        r"6n-s,5n-s,2n+m+2d", r"3n+2d-s=2n+m+2d=3m+4s=7m+8\lambda+16",
        r"2\sqrt{10/L+1/r}", r"4(10/L+1/r)I-D^2", r"\eps\le\sqrt{11/r}", r"t\ge N/2",
        r"44I/r-D^2", r"2^{N/2}", r"\lceil\log_2(11/\eps^2)\rceil", r"t\ge2^{m+u-1}",
        r"\(2\ell\) published base keys", r"\(2\ell\) header ciphertexts", r"\(\ell\) indexed secret keys",
        r"178\,808", r"2^{19}", "442 cubic", "3,552 packed", "397 and 3,424", "697,845 nonconstant",
        "212 mask", "324 common words", "1,452 scalar score", r"23/32,47/64", r"\(3/8\)",
        r"\eps\le9/\sqrt r", r"t\ge\max\{2,N/16\}", r"1/2+\eps+\ell\eta", r"\ell\delta",
    )
    for term in other:
        check(term in tex, "Missing formula " + term)
    print("Printed bounds:", len(displays), "labeled equations and", len(other), "additional formulas checked.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-numpy",
        action="store_true",
        help="require the additional NumPy matrix checks",
    )
    if parser.parse_args().require_numpy and np is None:
        parser.error("NumPy is required for the requested matrix tests.")
    print("Multiplicative recovery and binary distinguishing with the same key law")
    check_joint_recovery()
    print("Successive Pauli measurements and the coupled terminal blocks")
    check_successive_measurements()
    check_parameters()
    check_shared_form()
    tables = check_quadrics()
    if np is not None:
        check_quadric_matrices(tables)
    print("Companion phase moments and fixed-observable operators")
    print("Four phase and four auxiliary field examples with fixed observables.")
    print("Exact norm intervals are [low, high) in millionths, separate from NumPy examples.")
    half_constants()
    for n in range(2, 6):
        data = PhaseField(n)
        check_six_words(data)
        phase_and_hash(data)
        third_moment(data, 1 if n < 5 else 2)
        phase_game(data, n // 2)
    print("Resource bounds")
    check_scalar()
    check_list_exponent()
    check_small_cases()
    check_resource_identities()
    print("Auxiliary regressions (separate families and test vectors)")
    check_auxiliary_hashes()
    scalar_constants()
    check_row_constants()
    for n in range(2, 6):
        data = PhaseField(n)
        if n <= 3:
            ordered(data, 1)
        if n == 4:
            obstructions(data)
        for s in range(1, n):
            exact = incidence(data, s, False)
            stress = incidence(data, s, True)
            print(f" n={n} s={s} uniform={exact} stress={stress}")
        field_game(data, n // 2)
    compressed_offset()
    check_paths()
    check_graph()
    check_fields()
    obstruction()
    for m, s in ((1, 2), (2, 1), (2, 2), (3, 1)):
        fibers(m, s)
    print("Cubic and packed Pauli frames")
    check_shared_frames()
    check_coupled_bounds()
    check_two_coefficients()
    check_manuscript_bounds()
    print("Exact suite: PASS")
    print("Shared-frame receiver examples (floating point): PASS")
    print(
        "NumPy suite: PASS" if np is not None else "NumPy suite: SKIPPED (unavailable)"
    )
    print("All checks passed.")


if __name__ == "__main__":
    main()
