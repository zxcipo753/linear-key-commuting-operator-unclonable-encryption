# Linear-Key Unclonable Encryption in the Commuting-Operator Model

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

## Result

A single ciphertext carries $m$ classical bits in $n$ qubits, with $1 \le m < n$.
The sender encrypts one of two distinct messages chosen with equal probability.
The splitter processes the ciphertext and distributes the result before key
release. For every such pair, the probability that both receivers identify the
sender's choice using measurements that commute across parties satisfies

$$
p_{\mathrm{win}} \le \frac12 +
\min\left\{\frac12,\frac94\,2^{-(n-m-1)/24}\right\}.
$$

This bound holds on arbitrary Hilbert spaces, including the spatial
tensor-product model. The scheme has perfect correctness and perfect secrecy
before key release. It uses $5n-3$ independent fair key bits, $n-m$ private
encryption coins, and no rejection sampling or auxiliary frame. A binary
Toeplitz matrix and polynomial phases give a uniform quadratic-size circuit.

With $n-m=\lceil\sqrt n\rceil$, the rate tends to one and the advantage is
exponentially small in $\sqrt n$. Perfect secrecy and correctness require
at least $m$ fair key bits, so the linear order is optimal at this rate.
The [full Clifford construction](https://arxiv.org/abs/2607.28561v2) has
a quadratic key and a stronger security exponent. Appendix A gives a second
application to a field Clifford two-design. Its uniform key has a $5n$-bit
encoding and a non-dyadic distribution.

## Reproduction

`main.tex` contains the article and its bibliography. From this directory,
run `tectonic main.tex` to typeset it. The mathematical proof is self-contained
with respect to the finite computations.

Run the verifier with Python 3.8 or later. It uses only the standard library,
requires no input files, and writes its results to standard output.

```sh
python3 -I -B -W error ./verify.py
```

A successful run ends with `All checks passed.` Appendix B explains the
integer arithmetic, the endpoint tests, and the bounds used for comparison.

| Check | Scope |
| --- | --- |
| Binary phases and Toeplitz matrices | $n=2,3,4$, every $1\le m<n$, all unordered pair labels, seeds, Walsh sums and nonzero message differences |
| Field construction | $n=2,3,4$, basis projectors, phase law, determinant-one actions, Pauli orbits and character sums |
| Direct field covariances | $n=2,3$, every $1\le m\le n$, messages $0$ and $1$ |
| Certified field norm intervals | $n=2,3,4$, every $1\le m\le n$, messages $0$ and $1$, powers $j=0,1,2,3,4$ |

Each of the 45 printed integers $L$ certifies
$L\le 10^9\lVert SK^jT\rVert<L+1$ for the signed Pauli measurements
defined in `moments`. Both ends of each interval are tested afresh. The
separate rational upper bounds for all commuting strategies come from the
proof in Appendix B. The case $m=n$ is included only in the finite field
checks and bounds.

The archive is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
