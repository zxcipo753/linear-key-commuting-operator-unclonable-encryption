# Linear-Key Information-Theoretic Unclonable Encryption for Commuting Operators

Qian Peng and Peiwei Wu  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
[Zenodo series DOI 10.5281/zenodo.25827140](https://doi.org/10.5281/zenodo.25827140) · [Manuscript](main.pdf) · [TeX source](main.tex) · [Verification program](verify.py)

**Release 2.0.0 · December 31, 2026.** The DOI above identifies the series and may resolve to another release. The local links and [checksums](SHA256SUMS.txt) identify the files in this distribution. The [citation metadata](CITATION.cff) includes a reproducible SHA-256 identifier for this build.

## One ciphertext and a delayed key

Two distinct messages are known before a single ciphertext is split. A fair bit chooses the message. After separation, all receivers learn the fresh key and all must identify the chosen bit. The advantage $\varepsilon$ is the supremum of joint success minus $1/2$ over pairs and strategies. In $C_{qc}$ the effects of different receivers commute across all keys on an arbitrary Hilbert space.

Write $1\le m<n$ for the message length and the number of transmitted qubits, $s=n-m$, $N=2^n$, $M=2^m$ and $r=2^s$. Both main schemes use $s$ private preparation bits, run in uniform polynomial time, decrypt perfectly and give average ciphertext $I/N$ for every message.

[Bhattacharyya, Broadbent and Culf, Definitions 9 and 11 and Theorems 1–2](https://arxiv.org/pdf/2607.28561v2) give the spatial bound for $1\le m\le n$. Put $D=2r$. The full projective Clifford label has quadratic length. Its group order is divisible by three, so a fixed number of independent fair bits cannot sample the full uniform law exactly. All remaining rows count exact fair bits and use the commuting model with finite $t$ and $1\le m<n$.

| Construction | Receivers | Key bits | Advantage at most |
| --- | --- | --- | --- |
| [BBC26, full Clifford](https://arxiv.org/pdf/2607.28561v2) | Spatial, $t=2$ | $\Theta(n^2)$ label | $(D^{3/2}-1)/(2(D^2-1))\le1/(2\sqrt D)$ |
| [Peng–Wu, Theorem 1](https://doi.org/10.5281/zenodo.25827141) | $t=2$ | $5n-3$ | $\min\{1/2,(9/4)2^{-(s-1)/24}\}$ |
| Theorem 1, shared trace form | $t\ge2$ | $2n-1$ | $\min\{1/2,\sqrt{1+6/r}/4,900\sqrt{2/r}\}$ |
| Theorem 2, commuting Paulis, equation (3) | $t\ge2$ | $2n-a+j$ | $\min\{1/2,900\sqrt{4\kappa/r}\}$ |
| Proposition 12, small redundancy | $t\ge2$ | $5n$ or $6n$ | $\min\{\sqrt{1+3/r}/4,5/(2\sqrt r)\}$ |
| Theorem 3(iii), public list of bases | $t\ge 2^{n-1}$ | $n$ | $10/\sqrt r$ |

For **Theorem 1**, a continued fraction uses $2s-2$ bits to sample an invertible binary Hankel matrix without rejection. The trace lift takes $m+1$ bits and the mask takes $m$. When $s=1$ the Hankel matrix is fixed. The last term of Theorem 1 is 3,600 times the simplified BBC26 bound.

At $s=1$, **Proposition 12** gives the stronger bound $\sqrt{5/2}/4$. Fixing the third hash coefficient $\eta=0$ saves one field word. Using two coefficients in a separate field of degree $\max(m,s)$ reduces the count to $3n+2\max(m,s)$.

For **Theorem 2**, at fixed $m=\lfloor\alpha n\rfloor$, $0<\alpha<1$, choose $d=\lceil1/(1-\alpha)\rceil$. Set $a=\lceil n/d\rceil$, $j=da-n$, $b=s-a$. The displayed finite bound assumes $j\le a$ and $b\ge0$. The factor $\kappa$ equals one at $b=0$ and $\min\{2^b,\lceil(m+j)/b\rceil\}$ otherwise. These conditions hold eventually and $\kappa=O_\alpha(1)$. Theorem 1 covers exceptional small lengths. A symplectic quotient of the enlarged label space keeps the transmission at $n$ qubits. At $\alpha=1-1/d$ it gives $b=0$ even when $d$ does not divide $n$.

The key cost is $(2-1/d)n+O_\alpha(1)$ at advantage $O_\alpha(2^{-s/2})$. This is $3n/2+O(1)$ through rate one half. At $n=120$, the costs for $m=60,80,90$ are respectively 180, 200 and 210 bits. The uniform construction uses 239 bits in each case. The examples compare key counts. The probability constants have slack.

## What is optimal

For one challenge pair let $P$ be the scaled support, $A$ its signed difference and $F=P-I$, as in equation (4). The common comparison principle assumes **$\mathbb E P=I$** and condition (A) for both $A$ and $F$. It gives advantage at most $900\lambda$. The scalar second moments in (5) with constant $\gamma$ imply (A) with $\lambda=\sqrt\gamma$. For centered $A$, Proposition 6 gives the exact fair-bit threshold $2n-1$ at $\gamma=2/r$. Positive comparison permits a large negative eigenvalue of the Pauli conjugation map.

- **Cost of the comparison.** For $m\ge2$, Theorem 3(i) uses the support identities and (A) for $F$ alone with $\lambda^2=C M/N$ for a fixed $C>0$. Even with arbitrary Hermitian comparison matrices it forces $K=\Omega_C(\max\{N^{3/2},NM\})$. The leading coefficient matches Theorem 2 through rate one half and at each $\alpha=1-1/d$. A gap can remain between successive endpoints above one half.
- **Cost of the game.** For any perfectly correct scheme, Theorem 3(ii) gives $\varepsilon\ge(\sqrt2/12)2^{-s/2}$. For $\varepsilon\le1/32$ it gives $K\ge M/(1024\varepsilon^2)$. Here $K$ counts positive-probability keys, including for a nonuniform law. No secrecy or comparison hypothesis is needed. If $s\to\infty$ and $\varepsilon\le C_0\,2^{-s/2}$ for a length-independent $C_0>0$ (possibly depending on a fixed rate), then eventually $\varepsilon\le1/32$ and $\ell\ge n-10-2\log_2 C_0$. The limit $-\log_2\varepsilon/s\to1/2$ alone gives only $\ell\ge n-o(s)-O(1)$ by this calculation. The leading coefficient for two receivers remains open.
- **Many receivers.** The public list in Theorem 3(iii) attains the leading coefficient one in the stated receiver range. Its description can be exponentially long. The separate public-key application assumes post-quantum IND-CPA security and negligible decryption error for the chosen base parameters. It concerns an efficient splitter and two efficient receivers. Each released bit key includes the branch index and the matching secret key.

## Version history

[Linear-Key Unclonable Encryption in the Commuting-Operator Model](https://doi.org/10.5281/zenodo.25827141) (v1.0.0, [archived source](https://github.com/zxcipo753/linear-key-commuting-operator-unclonable-encryption/blob/26a2b5b05256b5e326b1c705869201cbff35f152/main.tex)) used $5n-3$ fair key bits and bounded advantage by $(9/4)2^{-(s-1)/24}$, capped at $1/2$. Its proof required an additional ordered operator moment. The current release v2.0.0 retains the two-receiver reduction and mutual-commutant duality of Sections 4 and 5 and gives a common proof for the Hankel and elliptic-quadric constructions. It attains the inverse-square-root exponent, improves the key counts and separates the comparison converse from the general resource bounds.

## Reproduction

Check the distributed hashes before rebuilding. Keep all seven listed files together, including the hidden .zenodo.json file, the license and the PDF. The manifest excludes itself. Tectonic may change the PDF timestamp. The bibliography is embedded in the source.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
python3 -I -B -W error verify.py --require-numpy
tectonic -X compile main.tex
~~~

The exact suite needs Python 3.8 or later and the standard library. It requires no network access or input files. The ordinary command also runs the numerical suite if NumPy is available to the isolated interpreter. Otherwise it explicitly reports the skip. The third command requires NumPy and fails if it is unavailable. A full run reports `Exact suite: PASS`, `NumPy suite: PASS` and `All checks passed.`

To reproduce the build identifier in CITATION.cff, run the following command on the distributed files before recompiling. It hashes the five checksum lines in filename order, excluding the two files that describe the identifier.

~~~sh
shasum -a 256 .zenodo.json LICENSE main.pdf main.tex verify.py | shasum -a 256
~~~

### Scope of the tests

| Suite | What is checked |
| --- | --- |
| Exact, Theorem 1 and Proposition 6 | For $1\le s\le9$, all Hankel strings, both seed encodings and the inverse recurrence. For all ten pairs $2\le n\le5$, $1\le m<n$, trace restriction, graph, fourth-root lift, Walsh sums, decoding, key counts and covariance via character multiplicities for every nonzero message difference. |
| Exact, Theorem 2 | All 30 ambient triples with $2\le n'\le7$, proper positive divisor $a$ of $n'$ and $1\le m'\le n'-a$. Field towers, norm fibers, all character sums, graph incidences, isotropy, mask characters and pair filters. For 23 projected families, the quotient, lift incidences, image multiplicities, Fourier bounds and key counts. |
| Exact, Proposition 12 | For $2\le n\le5$, phase labels through length three and hash laws with two and three coefficients. Ordered triangle sums on selected real noncommuting rows use two coefficients of degree $\max(m,s)$ at $(n,s)=(2,1),(3,1),(4,1),(5,2)$. Only the last two have nonempty triangle sums. |
| Exact, Theorem 3 | One noncommuting fourth-moment example, scalar clipping samples, equal-rank moment formulas, support constants, balanced-reflection moments and finite-list counts. The general noncommuting normalization, averaging over arbitrary ranks and existence of a good list are analytic. |
| Numerical, constructions and comparison | For the pair $0,1$ on the ten Hankel instances and eight unprojected Pauli triples with $n'\le4$, projector and fixed-observable checks. Selected matrix examples test positive-input moments, weighted excess bounds, mixed and diagonal estimates, realignment and first and third traces for non-Pauli lists. |
| Numerical, agreement | Synthetic six-scale examples, including the ratio-eight recursion, and two sets of 32 seeded joint-pairing examples. The split identity uses the actual real overlap of arbitrary pieces. No minimization over splittings is performed. |

Additional regressions cover polynomial hashes, Walsh and trace examples, separate row normalizations, and finite graph, field and permutation identities. The graph test uses residues modulo eight, independently of the fourth-root argument. The two printed test-vector expectations have reference marginals different from $I/8$. The integer norm intervals for selected observables use millionths with an inclusive lower and exclusive upper endpoint. All eight exact winning-operator upper endpoints lie below $1/2$, so the positive-part advantage checks have zero left side. The verifier separately encloses the nonzero norm of $S+T$ and checks $\lVert S+T\rVert^2\le 1+3\beta_A$ on these examples. The ratio-16 estimates and the scalar clipping constant 1728 are auxiliary. The proof of the $900\lambda$ bound uses the ratio-eight recursion.

These finite tests do not optimize over strategies. The general operator results, simultaneous choice of majorants, polynomial-time and asymptotic claims, and converse theorems are proved in the manuscript.

## Licensing

The manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification software is covered by the [MIT license](LICENSE).
