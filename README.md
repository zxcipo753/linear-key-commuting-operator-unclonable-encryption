# Linear-Key Information-Theoretic Unclonable Encryption for Commuting Operators

**Qian Peng and Peiwei Wu** · 2.1.0 · December 31, 2026  
[Correspondence with Qian Peng](mailto:qianpeng@student.unimelb.edu.au) · [Manuscript](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [Zenodo metadata](.zenodo.json)

## One ciphertext and a fresh key

A fair bit selects one of two known messages. The receivers split a single ciphertext before learning the complete key. All must identify the bit. The advantage $\varepsilon$ is the supremum of their joint success probability minus $1/2$ over pairs and strategies. In $\mathcal C_{qc}$ the effects of different receivers commute across all keys on an arbitrary Hilbert space.

Let $1\le m<n$ be the message length in bits and ciphertext length in qubits, respectively. Put $s=n-m$, $r=2^s$, $N=2^n$, $M=2^m$, and $w=s+1+\lceil\log_2(n+1)\rceil$. The four constructions below are uniform polynomial time, use $s$ private preparation bits, recover perfectly and have mean ciphertext $I/N$ for every message. The bounds apply to every finite number of receivers at least two and are capped at $1/2$.

| Construction | Independent fair key bits | Advantage bound |
| --- | --- | --- |
| Theorem 1, successive Pauli measurements | $n+O(w[1+\log_2^+(n/w)]^3)$ | $1000/\sqrt r$ |
| Theorem 3, shared trace form | $2n-1$ | $\min\{\sqrt{1+6/r}/4,374\sqrt{2/r}\}$ |
| Theorem 4, elliptic quadric | $2n-a+j$ | $374\sqrt{\kappa/r}$ |
| Appendix D, compressed phase | $2n+m+2\max\{m,s\}$, $5n-s$ or $6n-s$ | $\min\{\sqrt{1+3/r}/4,5/(2\sqrt r)\}$ |

Here $\log_2^+ u=\max(0,\log_2 u)$. At high rate, $s=o(n)$ with $s\to\infty$, Theorem 1 uses $(1+o(1))n$ bits. Section 3 gives the exact recurrence. For example $n=2^{36}$ and $s=128$ give 1,415 prefix steps and 82,337,210,196 key bits. This example evaluates the count only.

Theorem 4 takes $d=\lceil n/s\rceil$, $a=\lceil n/d\rceil$, $j=da-n$ and $b=s-a$. Use $\kappa=1$ for $b=0$ and $\kappa=\min\{2^b,\lceil(m+j)/b\rceil\}$ otherwise. These choices work at every length. At fixed rate $m=\lfloor\alpha n\rfloor$, the count is $(2-1/d_\alpha)n+O_\alpha(1)$ for $d_\alpha=\lceil1/(1-\alpha)\rceil$. This gives $3n/2+O(1)$ through rate one half. Theorem 3 also gives $1/\sqrt{2r}$ for a one-bit message.

## What the lower bounds cover

* **The game.** Theorem 2 requires only perfect recovery. It gives $\varepsilon\ge(\sqrt2/12)2^{-s/2}$ and $K\ge M/(512\varepsilon^2)$ at $\varepsilon\le1/32$, where $K$ counts keys of positive probability. Thus $\ell\ge n-9-2\log_2 C_0$ eventually if $\varepsilon\le C_0 2^{-s/2}$ with $C_0>0$ fixed and $s\to\infty$.
* **Global comparison.** Section 8 proves a $2n-O(1)$ cost for centered scalar Frobenius covariance and a $\max\{3n/2,n+m\}-O(1)$ cost for the full comparison (A) at bounded constant. Theorem 1 uses a fresh terminal key after a sequence of short measurements and common row repairs.
* **Public lists.** Appendix E proves existence by finite search. It gives $n$ secret bits for $t\ge N/2$ receivers with advantage at most $\sqrt{11/r}$. For $s\ge3$ it also gives $n-3$ bits for $t\ge\max\{2,N/16\}$ with advantage at most $9/\sqrt r$. The public list is excluded from the key count. There is no polynomial bound here on the list length, search time or circuit size.

Open problems include an absolute $n+O(s)$ bound uniform across rates, the optimal leading coefficient at constant rate, and reusable multi-ciphertext UE-IND in the plain model.

## Reproduction

Run from the parent of this directory with Python 3.9 or later and assertions enabled.

~~~sh
python3 -I -B -W error out_v210/verify.py
~~~

From inside this directory use `python3 -I -B -W error verify.py`. The exact suite needs only the Python standard library. The program runs the numerical matrix examples when NumPy is available to the isolated interpreter. To require both suites in an environment with NumPy, run

~~~sh
python3 -I -B -W error out_v210/verify.py --require-numpy
~~~

The exact suite covers the key recurrence, grid and polynomial masks, Pauli histories, row identities, two-path triangles and reduced circuit scores. It also tests Hankel strings through $s=9$, 30 quadric triples and 23 projected families, compressed phase masks, moment formulas and finite parameter inequalities. All eight winning-operator enclosures for the specified observables have upper endpoints strictly below $1/2$. The program prints half-open intervals in millionths. These examples do not optimize over strategies. The general security proofs, field construction, asymptotics and existence arguments are analytic.

The [single LaTeX file](main.tex) contains all proofs and bibliography entries. It needs a standard LaTeX installation with Latin Modern, AMS packages, geometry and hyperref. No external figures, proof files or bibliography database are required. A PDF is outside this source distribution.

## Citation and licenses

The [Zenodo series DOI](https://doi.org/10.5281/zenodo.25827140) covers all versions. Refer to [CITATION.cff](CITATION.cff) for the software version and author identifiers. The manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is distributed under the [MIT License](LICENSE).
