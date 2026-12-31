#!/usr/bin/env python3
"""Finite checks for linear-key unclonable encryption (Python 3.8+, standard library).

Matrices are pairs of integer arrays for the real and imaginary parts.
The operator inequalities for general strategies are proved in the paper.
Only the specified two-qubit measurements are used for norm enclosures.
"""

from fractions import Fraction
from itertools import combinations


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def field(n):
    q = 1 << n
    poly = {2: 7, 3: 11, 4: 19}[n]

    def multiply(x, y):
        out = 0
        while y:
            if y & 1:
                out ^= x
            y >>= 1
            x <<= 1
            if x & q:
                x ^= poly
        return out

    mul = [[multiply(x, y) for y in range(q)] for x in range(q)]
    trace = []
    for x in range(q):
        t = 0
        y = x
        for _ in range(n):
            t ^= y
            y = mul[y][y]
        check(y == x and t in (0, 1), "field trace")
        trace.append(t)
    for row in mul[1:]:
        check(sorted(row) == list(range(q)), "field multiplication")
    return mul, trace


def lines(n):
    """q times each transposed basis projector, stored by flat entry index."""
    q = 1 << n
    mul, tr = field(n)
    projectors = []

    def quad(b, x):
        bits = [1 << i for i in range(n) if x & (1 << i)]
        return sum(tr[mul[b][mul[e][f]]] for e in bits for f in bits) % 4

    for b in range(q):
        phase = [quad(b, x) for x in range(q)]
        for x in range(q):
            for y in range(q):
                check(
                    (phase[x ^ y] - phase[x] - phase[y]) % 4 == 2 * tr[mul[b][mul[x][y]]],
                    "polar identity",
                )
        basis = []
        for u in range(q):
            p = [(phase[x] + 2 * tr[mul[u][x]]) % 4 for x in range(q)]
            basis.append(
                [(q * x + y, (p[y] - p[x]) % 4, 1) for x in range(q) for y in range(q)]
            )
        projectors.append(basis)
    projectors.append([[(u * q + u, 0, q)] for u in range(q)])
    return mul, projectors


def zero(size):
    return [[0] * size for _ in range(size)]


def matrix(size):
    return zero(size), zero(size)


def adj(a):
    x, y = a
    return [list(c) for c in zip(*x)], [[-v for v in c] for c in zip(*y)]


def dot(a, b):
    size = len(a[0])
    x, y = matrix(size)
    for i in range(size):
        xi, yi = x[i], y[i]
        for k, (u, v) in enumerate(zip(a[0][i], a[1][i])):
            if not (u or v):
                continue
            for j, (s, t) in enumerate(zip(b[0][k], b[1][k])):
                xi[j] += u * s - v * t
                yi[j] += v * s + u * t
    return x, y


SCALE = 10**9
# Trial lower endpoints only. Both endpoints must pass fresh directed
# matrix tests. Missing entries are found by integer bisection.
HINTS = {
    (2, 1): [149396033, 80297955, 35612386, 23197187, 10288022],
    (2, 2): [186601905, 87161558, 45312661, 28602255, 15829123],
    (3, 1): [39485222, 10630165, 3113850, 838307, 245561],
    (3, 2): [55496777, 13871397, 2963001, 1079795, 249443],
    (3, 3): [86293238, 24805835, 5716744, 2383924, 517641],
    (4, 1): [12464596, 3599785, 1161062, 335315, 108151],
    (4, 2): [18683167, 4676531, 1103390, 320220, 78354],
    (4, 3): [30543511, 6736172, 1455674, 360465, 81504],
    (4, 4): [61862477, 8747937, 1738770, 340938, 78104],
}


def directed_pd(gram, denom, trial, direction):
    """Test positive definiteness of trial^2 I - SCALE^2 A* A.

    A = integer numerator / denom. After clearing denominators each
    Schur complement is rounded to a Hermitian integer matrix with
    rounding error of norm <= 2 * remaining dimension. Shifting by
    that amount in the specified direction makes each step one-sided.
    For direction -1 a True result certifies positive definiteness.
    For direction +1 a False result certifies failure of strict PD.
    """
    n = len(gram[0])
    factor = SCALE**2 << 32
    diagonal = (trial * denom) ** 2 << 32
    x, y = [[[-factor * a for a in row] for row in part] for part in gram]
    for i in range(n):
        x[i][i] += diagonal
    for k in range(n):
        pivot = x[k][k]
        if pivot <= 0:
            return False
        shift = direction * 2 * (n - k - 1)
        # Only the lower triangle is stored after the first update.
        for i in range(k + 1, n):
            u, v = x[i][k], y[i][k]
            if u or v:
                for j in range(k + 1, i + 1):
                    s, t = x[j][k], y[j][k]
                    x[i][j] -= (u * s + v * t) // pivot
                    y[i][j] -= (v * s - u * t) // pivot
            x[i][i] += shift
    return True


def norm_floor(a, denom, hint):
    gram = dot(adj(a), a)
    check(gram == adj(gram), "Hermitian Gram matrix")
    if hint is None:
        lo, hi = 0, SCALE + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if directed_pd(gram, denom, mid, -1):
                hi = mid
            else:
                lo = mid
        hint = lo
    check(not directed_pd(gram, denom, hint, +1), "lower norm bound")
    check(directed_pd(gram, denom, hint + 1, -1), "upper norm bound")
    return hint


def universal_bounds(q, d):
    """Evaluate the paper's analytic bounds for the field ensemble."""
    delta = Fraction(q * q, d * (q * q - 1))
    if d == q:
        return [delta] * 5
    # sqrt(1+t) <= 1+t/2
    bound = 3 * delta / 4 + Fraction(1, 2) + delta**2 / 16
    check(bound < 1, "uniform finite bound")
    return [delta, delta + Fraction(1, 4), bound**2, bound**2, bound**2]


def covariance_check(n, m, mul, proj):
    """Check the ordered entry moments directly for the field pair 0, 1.

    Each of the q(q^2-1) triples has the same multiplicity. The arrays
    represent dF and dA, with the second index pair in the order (b, a).
    """
    q, r = 1 << n, 1 << (n - m)
    d = 2 * r
    pairs = [divmod(p, q) for p in range(q * q)]
    for signed in (False, True):
        mean = [[0, 0] for _ in pairs]
        real, imag = matrix(q * q)
        for basis in proj:
            for multiplier in range(1, q):
                for shift in range(q):
                    entries = [[0, 0] for _ in pairs]
                    if not signed:
                        for i in range(q):
                            entries[i * (q + 1)][0] = -d
                    for x in range(d):
                        sign = -1 if signed and x >= r else 1
                        for pos, phase, w in basis[mul[multiplier][x] ^ shift]:
                            entries[pos][phase % 2] += sign * (w if phase < 2 else -w)
                    nz = [(p, u, v) for p, (u, v) in enumerate(entries) if u or v]
                    for p, u, v in nz:
                        mean[p][0] += u
                        mean[p][1] += v
                        for t, x, y in nz:
                            real[p][t] += u * x - v * y
                            imag[p][t] += u * y + v * x
        check(all(z == [0, 0] for z in mean), "centered field entries")
        factor = q * d * (q if signed else q - d)
        for p, (i, j) in enumerate(pairs):
            for t, (b, a) in enumerate(pairs):
                expected = factor * (q * int(i == a and j == b) - int(i == j and b == a))
                check(
                    real[p][t] == expected and imag[p][t] == 0, "ordered field covariance"
                )


def moments(n, m, mul, proj):
    """Average over field keys, grouping by the two redundant parameters.

    The pair is x0=0, x1=1 with suffix in the low bits. B and C are
    signed Pauli X/Z on two separate qubits. They ignore c and z.
    """
    q, r = 1 << n, 1 << (n - m)
    d = 2 * r
    size = 4 * q
    s, t, k = [matrix(size) for _ in range(3)]
    total = matrix(q)
    count = 0
    axes = set()
    for b, basis in enumerate(proj):
        # Partition by output basis vector before expanding projectors.
        # Columns of each tally: total, B_Z,B_X,C_Z,C_X,BZCZ,BZCX,BXCZ,BXCX.
        weights = [[0] * 9 for _ in basis]
        for a in range(1, q):
            for u in range(q):
                count += 1
                labels = [mul[a][x] ^ u for x in range(d)]
                orient = 1 if min(labels[:r]) < min(labels[r:]) else -1
                h = min(labels)
                bx = (b + a + h) % 2
                cx = (a + (b >> 1) + (h >> 1)) % 2
                axes.add((bx, cx))
                bs = orient * (-1) ** ((b & h).bit_length() % 2)
                cs = orient * (-1) ** ((a & (h ^ b)).bit_length() % 2)
                for x, label in enumerate(labels):
                    w = weights[label]
                    w[0] += 1
                    w[1 + bx] += bs if x < r else -bs
                    w[3 + cx] += cs if x < r else -cs
                    w[5 + 2 * bx + cx] += bs * cs
        for w, entries in zip(weights, basis):
            for pos, phase, weight in entries:
                i, j = divmod(pos, q)
                v = weight if phase < 2 else -weight
                z = phase % 2
                total[z][i][j] += v * w[0]
                for l in range(4):
                    bv = -1 if l & 2 else 1
                    cv = -1 if l & 1 else 1
                    row, col = 4 * i + l, 4 * j + l
                    s[z][row][col] += v * bv * w[1]
                    s[z][row][col ^ 2] += v * w[2]
                    t[z][row][col] += v * cv * w[3]
                    t[z][row][col ^ 1] += v * w[4]
                    k[z][row][col] += v * bv * cv * w[5]
                    k[z][row][col ^ 1] += v * bv * w[6]
                    k[z][row][col ^ 2] += v * cv * w[7]
                    k[z][row][col ^ 3] += v * w[8]
    check(count * q * q == q**3 * (q * q - 1), "design cardinality")
    check(len(axes) == 4, "all four axis pairs")
    denom = d * count  # each input projector in lines() is multiplied by q
    check(
        total == ([[denom * int(i == j) for j in range(q)] for i in range(q)], zero(q)),
        "POVM normalization",
    )
    for mat in (s, t, k):
        check(adj(mat) == mat, "Hermitian moment")
    off_block = any(
        v
        for part in k
        for i, row in enumerate(part)
        for j, v in enumerate(row)
        if i // 4 != j // 4
    )
    check(off_block == (m > 1), "ciphertext off-block entries of K")
    out = []
    u = s
    hints = HINTS.get((n, m), [None] * 5)
    bounds = universal_bounds(q, d)
    for j in range(5):
        value = norm_floor(dot(u, t), denom ** (j + 2), hints[j])
        check(
            0 <= value and Fraction(value + 1, SCALE) <= bounds[j],
            "interval vs universal estimate",
        )
        out.append(value)
        if j < 4:
            u = dot(u, k)
    return out, bounds


def design_check(n, mul, proj):
    """Exhaust each conjugation on Pauli labels and the diagonal phase law."""
    q = 1 << n
    actions = set()
    for slope in range(q + 1):
        for a in range(1, q):
            inv = mul[a].index(1)
            for c in range(q):
                # M(a) U_c followed by V_slope.
                x, y, u, v = a, mul[c][inv], 0, inv
                if slope < q:
                    x, y, u, v = y, x ^ mul[slope][y], v, mul[slope][v]
                check(mul[x][v] ^ mul[u][y] == 1, "determinant")
                actions.add((x, y, u, v))
    check(len(actions) == q * (q * q - 1), "distinct SL2 actions")
    for h in range(q):
        for l in range(q):
            if h + l == 0:
                continue
            counts = [0] * (q * q)
            for x, y, u, v in actions:
                i = mul[x][h] ^ mul[u][l]
                j = mul[y][h] ^ mul[v][l]
                counts[i * q + j] += 1
            check(counts == [0] + [q] * (q * q - 1), "nonidentity Pauli orbit")
    _, tr = field(n)
    for h in range(1, q):
        check(sum((-1) ** tr[t] for t in mul[h]) == 0, "character cancellation")
    # Check each transposed projector as a Hermitian rank-one Gram
    # matrix and each basis resolution. The two diagonal key parameters
    # never change these projectors.
    for b, basis in enumerate(proj):
        accum = matrix(q)
        for label, line in enumerate(basis):
            if b == q:
                check(line == [(label * (q + 1), 0, q)], "computational basis")
            else:
                phases = {pos: phase for pos, phase, w in line if w == 1}
                check(len(phases) == q * q, "support")
                for i in range(q):
                    for j in range(q):
                        check(
                            phases[q * i + j] == (phases[j] - phases[i]) % 4,
                            "rank-one Gram",
                        )
            for pos, phase, w in line:
                i, j = divmod(pos, q)
                accum[phase % 2][i][j] += w if phase < 2 else -w
        check(
            accum == ([[q * int(i == j) for j in range(q)] for i in range(q)], zero(q)),
            "resolution of identity",
        )


def carryless_product(x, y):
    out = 0
    while y:
        if y & 1:
            out ^= x
        x <<= 1
        y >>= 1
    return out


def fixed_key_check(n):
    """Pair character labels, Toeplitz seeds, words, and message differences."""
    q = 1 << n
    cube = [carryless_product(x, carryless_product(x, x)) for x in range(q)]
    characters = {(x ^ y, cube[x] ^ cube[y]) for x, y in combinations(range(q), 2)}
    check(len(characters) == q * (q - 1) // 2, "off-diagonal pair characters")
    check(all(u and v < 1 << (3 * n - 2) for u, v in characters), "phase bit budget")

    def sign(v):
        return (-1) ** f"{v:b}".count("1")

    for m in range(1, n):
        s = n - m
        r = 1 << s
        seeds = 1 << (n - 1)
        hits = [0] * q
        for seed in range(seeds):
            rows = [(seed >> i) & (r - 1) for i in range(m)]
            # Reverse the column ordering for literal Toeplitz diagonals.
            rows = [int(f"{x:0{s}b}"[::-1], 2) for x in rows]
            masks = [
                sum((sign(z & row) < 0) << i for i, row in enumerate(rows))
                for z in range(r)
            ]
            inputs = [[((x ^ masks[z]) << s) | z for z in range(r)] for x in range(1 << m)]
            check(
                sorted(y for block in inputs for y in block) == list(range(q)),
                "orthogonal supports",
            )
            for diff in range(q):
                u, v = divmod(diff, r)
                transpose = 0
                for i, row in enumerate(rows):
                    if u & (1 << i):
                        transpose ^= row
                for x, block in enumerate(inputs):
                    w = sum(sign(diff & y) for y in block)
                    check(w == r * sign(u & x) * int(transpose == v), "Walsh sum")
                hits[diff] += int(transpose == v)
        for delta in range(1, 1 << m):
            for diff in range(1, q):
                u = diff >> s
                chi = sign(u & delta)
                var_f = hits[diff] * ((1 + chi) // 2) ** 2
                var_a = hits[diff] * ((1 - chi) // 2) ** 2
                check(r * var_f == seeds * int(u != 0 and chi == 1), "variance of F")
                check(r * var_a == seeds * int(chi == -1), "variance of A")


def scalar_checks():
    """Check the two-dimensional example and the power/resolvent constants."""
    a, k, x = Fraction(2, 5), Fraction(1, 2), Fraction(3, 10)
    check((1 - k) ** 2 == a * a + x * x and 1 + k >= a + x, "four positivity constraints")
    check(a * a * x == Fraction(6, 125), "abstract first power")
    check((1 + a + k + x) / 4 == Fraction(11, 20), "abstract top eigenvalue")
    check(4**2 > 2 + 6 and (4**2 - 2 - 6) ** 2 > 4 * 2 * 6, "sum of RMS errors")
    check(2 * (3 + 12) == 30 and 2 * (12 + 60) == 144, "increments")
    check(30 + 144 <= 200, "propagation constant")
    check(
        Fraction(12, 8) + Fraction(1, 24) + Fraction(100, 144) <= Fraction(9, 4),
        "resolvent constant",
    )


def main():
    scalar_checks()
    print("j = 0,1,2,3,4. Each integer L certifies L <= 10^9 ||S K^j T|| < L+1.")
    print("The uniform upper bounds evaluate the analytic inequalities in the paper.")
    for n in (2, 3, 4):
        mul, proj = lines(n)
        design_check(n, mul, proj)
        fixed_key_check(n)
        for m in range(1, n + 1):
            if n <= 3:
                covariance_check(n, m, mul, proj)
            results, bounds = moments(n, m, mul, proj)
            print("n =", n, "m =", m, "specified reflections:", results)
            print("  analytic upper bounds:", ", ".join(map(str, bounds)), flush=True)
    print("All checks passed.")


if __name__ == "__main__":
    main()
