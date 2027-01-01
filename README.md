# Linear-Key Information-Theoretic Unclonable Encryption for Commuting Operators

**Qian Peng and Peiwei Wu** · 2.2.1 · 2026-12-31  
[Correspondence with Qian Peng](mailto:qianpeng@student.unimelb.edu.au) · [Zenodo series DOI](https://doi.org/10.5281/zenodo.25827140) · [Paper](main.pdf) · [LaTeX](main.tex) · [Verification](verify.py) · [Citation](CITATION.cff)

## How short can the key be?

A fair bit selects one of two prescribed $m$-bit messages. The receivers split one $n$-qubit ciphertext before learning the entire fresh classical key. All must identify the bit. Write $\varepsilon$ for the supremum of their joint success probability minus $1/2$ over pairs and strategies. In $\mathcal C_{qc}$, effects of distinct receivers commute across all keys on an arbitrary Hilbert space. Theorems 1–6 and Corollary 1 hold for every finite number $t\ge2$ of receivers.

**The exponent determines the key budget.** At fixed message rate $\alpha$, the infimum key rate for some exponential decay in $n$ is $\alpha$. At the optimal scale $\Theta(2^{-(n-m)/2})$, perfect recovery requires at least $n-O(1)$ key bits as $n-m$ grows.

### Maximally mixed padding

Corollary 1 applies to every fixed $0<\alpha<c\le1$ with $m=\lfloor\alpha n\rfloor$. For a sufficiently small fixed rational $\delta>0$, run Theorem 1 on $d=m+\lfloor\delta n\rfloor$ qubits and append $n-d$ independent maximally mixed qubits. For all sufficiently large $n$ this gives

$$
\ell\le\lfloor cn\rfloor,\qquad \varepsilon\le1000\cdot 2^{-\lfloor\delta n\rfloor/2}.
$$

The decoder ignores the suffix. The scheme has perfect recovery, mean ciphertext $I/2^n$ for each message, rank $2^{n-m}$ at each key and $n-m$ private preparation bits. Given the integer budget, a uniform polynomial-time algorithm can scan the exact key counts in Section 3 for the largest feasible active length. Taking the normalized partial trace over the suffix preserves the score of every commuting strategy.

At length $d$ the advantage scale is larger than the full-register optimum by $2^{(n-d)/2}$. Theorem 2 gives $\ell\ge m+2\log_2(1/\varepsilon)-9$ once $\varepsilon\le1/32$. Thus a fixed positive exponent requires a linear surplus over $m$, even though the key rate can approach $\alpha$ as the exponent decreases.

### Shared Pauli frames

Theorems 5 and 6 give explicit finite exponents and $O(n^2)$-gate Clifford circuits using a single ordered family of commuting Pauli checks. Sections 11–14 give the proofs and deterministic polynomial-time synthesis. Two cubic examples are constructed on all $n$ qubits without an appended register. At $n=8m$, the key has exactly $n$ bits and $\varepsilon\le 3\cdot 2^{-n/32}$. At $n=10m$, the key has **$9n/10$ bits** and $\varepsilon\le 3\cdot 2^{-n/40}$.

The counts include the independent $m$-bit mask and measure fair bits drawn. The raw multipliers $w=0,1$ give the same frame at a fixed curve parameter. The second coordinate pair is idle at curve parameter zero, but the labels across all seeds in each example span the full binary Pauli space.

Set $s=n-m$, $N=2^n$, $M=2^m$ and $r=2^s$. All the efficient constructions recover perfectly, give mean ciphertext $I/N$ for each message and use $s$ unrevealed private preparation bits. Every advantage bound can be capped at $1/2$.

| Frame and range | Independent fair key bits $\ell$ | Direct upper bound on $\varepsilon$ |
| --- | --- | --- |
| Cubic, $n=2h$, $1\le m\le h$, $0\le b\le h$ | $h+b+m$ | $3\cdot 2^{-(b-2m)/4}$ |
| Cubic, $1\le m\le\lfloor n/2\rfloor$ | $n$ | $3\cdot 2^{-(\lceil n/2\rceil-3m)/4}$ |
| Cubic, $h=5m$, $b=3m$ | $9m=9n/10$ | $3\cdot 2^{-m/4}$ |
| Packed, $1\le m<n/2$ | $n+2m<\ell\le2n$ | $2\cdot 2^{-(\ell-n-2m)/3}$ |

For $\ell=n$, take $h=\lfloor n/2\rfloor$ and $b=\lceil n/2\rceil-m$. At odd lengths the last qubit is independently maximally mixed. The direct estimate decays exponentially at every fixed rate below $1/6$. The packed construction at $\ell=2n$ covers every fixed rate below $1/2$.

A pair of messages shares $m-1$ independent syndrome checks. Section 11.2 shows how isolating their contribution can leave a residual of exactly $1/4$ even when joint success is $1/2$. The proof keeps the common weight inside the score. It uses dual row norms, a one-sided Tomita variance estimate and a positive operator in the commutant to control the cost of row repair. Disjoint packed labels allow an elementary proof without modular conjugation.

Section 13.3 applies the global comparison principle to the same frames. The cubic estimate $374\sqrt{3/2}\cdot 2^{-(b-m)/2}$ uses the active dimension $2^{2h}$ and gives exponential decay at $\ell=n$ for every fixed rate below $1/4$. At $n=10m$ with $\ell=9m$ its exponent is $m$. For the packed frame the direct coefficient is $\gamma_{\rm p}=N/D_1$ for $D_1=2^{\ell-m}$ seeds. The comparison uses $\sqrt{\gamma_{\rm p}}$, giving $374\cdot 2^{-(\ell-n-m)/2}$ whenever $s\ge m$ and $0\le\ell-n-m\le s$. Take the smaller applicable bound at a given length.

### The optimal advantage exponent

For $1\le m<n$ put $w=s+1+\lceil\log_2(n+1)\rceil$ and $\log_2^+ u=\max(0,\log_2 u)$.

| Construction | Independent fair key bits | Advantage bound |
| --- | --- | --- |
| Theorem 1, successive Pauli measurements | $n+O(w[1+\log_2^+(n/w)]^3)$ | $1000/\sqrt r$ |
| Theorem 3, shared trace form | $2n-1$ | $\min\{\sqrt{1+6/r}/4,374\sqrt{2/r}\}$ |
| Theorem 4, elliptic quadric | $2n-a+j$ | $374\sqrt{\kappa/r}$ |
| Appendix D, compressed phase | $2n+m+2\max\{m,s\}$, $5n-s$ or $6n-s$ | $\min\{\sqrt{1+3/r}/4,5/(2\sqrt r)\}$ |

At high rate, $s=o(n)$ with $s\to\infty$, Theorem 1 uses $(1+o(1))n$ bits. Section 3 gives the exact recurrence. For example $n=2^{36}$ and $s=128$ give 1,415 prefix steps and 82,337,210,196 key bits. This example evaluates the count only. Theorem 3 also gives $1/\sqrt{2r}$ for a one-bit message.

Theorem 4 takes $d=\lceil n/s\rceil$, $a=\lceil n/d\rceil$, $j=da-n$ and $b=s-a$. Use $\kappa=1$ for $b=0$ and $\kappa=\min\{2^b,\lceil(m+j)/b\rceil\}$ otherwise. At fixed rate $m=\lfloor\alpha n\rfloor$ the key count is $(2-1/d_\alpha)n+O_\alpha(1)$ for $d_\alpha=\lceil1/(1-\alpha)\rceil$. This gives $3n/2+O(1)$ through rate one half.

## Lower bounds and open questions

* **The game.** Theorem 2 assumes perfect recovery and allows arbitrary probabilities on a finite positive-mass support of $K$ keys. It gives $\varepsilon\ge(\sqrt2/12)2^{-s/2}$ for all such schemes and $K\ge M/(512\varepsilon^2)$ for $\varepsilon\le1/32$. Thus $\ell\ge n-9-2\log_2 C_0$ eventually if $\varepsilon\le C_0 2^{-s/2}$ with $C_0>0$ fixed and $s\to\infty$.
* **Global comparison.** At the optimal scale, Section 8 proves a $2n-O(1)$ cost for centered scalar Frobenius covariance and a $\max\{3n/2,n+m\}-O(1)$ cost for the full comparison (A) at bounded constant. These are costs of the comparison hypotheses.
* **Many receivers.** Appendix E gives finite-search public lists with $n$ secret bits and advantage at most $\sqrt{11/r}$ for $t\ge N/2$. For $s\ge3$ it gives $n-3$ bits and advantage at most $9/\sqrt r$ for $t\ge\max\{2,N/16\}$. The public list is excluded from the key count. There is no polynomial bound on its length, the search time or the circuit size.

**Two commuting receivers.** Can $\ell\le n$ attain the optimal scale $\Theta(2^{-(n-m)/2})$ at every fixed rate $0<\alpha<1$? Section 15 also asks about an absolute prefactor as rates tend to $1/2$ or to $1$ with $s\to\infty$, and a uniform $n+O(s)$ key budget at that scale.

**Scope.** All unconditional commuting-operator results concern one fresh key and one ciphertext. Appendix F gives a computational public-key application for a single ciphertext under post-quantum IND-CPA security. At setup the recipient publishes two base public keys per bit of the payload key and retains one hidden indexed secret key per position. Both receivers learn the retained list after the split. Repeated encryption under one key, multiple copies and batches of challenges are separate experiments.

## Lean 4 formalization

The accompanying release archive `linear-key-commuting-operator-unclonable-encryption-lean4-v221.tar.gz` formalizes selected components of the manuscript under the namespace `Unclonable`, using Lean 4.35.0 and Mathlib (`56a005855ea17e0b0958f73ec801ae140b0a1679`). Among the twenty-seven numbered results, ten have standalone proofs (Lemmas 7, 8, 10–12, 15, 16, and 25 and Propositions 17 and 18), seven have selected components or intermediate reductions proved (Theorems 1–3 and 6, Lemmas 9 and 20, and Proposition 24), and ten remain outside the formalization (Corollary 1, Theorems 4–5, Lemmas 13, 14, 19, 21, 22, and 26, and Proposition 23), together with the unnumbered $374\lambda$ comparison principle. In particular, `Pauli.packed_scheme` establishes the finite lengths, exact recovery, mean ciphertext, and advantage bound of Theorem 6 without formalizing uniform polynomial-time synthesis or $O(n^2)$ Clifford gate counts, and `Bias.Paulis.predual_bound` uses an intrinsic unital $C^*$-space formulation while leaving the general noncommutative $L_2$ decomposition in Lemma 20 external. See `SCOPE.md` inside the archive for the statement-by-statement mapping.

Because the archive unpacks directly into the current directory, extract it into a fresh subdirectory before checking its checksums and stored proof audit:

~~~sh
mkdir -p lean4 && tar -xzf linear-key-commuting-operator-unclonable-encryption-lean4-v221.tar.gz -C lean4 && (cd lean4 && shasum -a 256 -c SHA256SUMS && python3 -W error -IB audit.py && python3 -W error -IBO audit.py)
~~~

Running `bash replay.sh` on a Lean 4.35.0 host reproduces both independent kernel and Nanoda checks from source.

## Reproduction

Run the commands in the directory containing [main.tex](main.tex) and [verify.py](verify.py). The full distribution also contains [main.pdf](main.pdf), [README.md](README.md), [CITATION.cff](CITATION.cff), [.zenodo.json](.zenodo.json), [LICENSE](LICENSE) and [SHA256SUMS.txt](SHA256SUMS.txt). Check the seven entries in the manifest **before rebuilding** because PDF metadata can change.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
tectonic --only-cached main.tex
~~~

The verifier needs Python 3.8 or later with assertions enabled. The standard library covers the exact suite and the floating-point receiver examples. NumPy enables additional matrix tests when the isolated interpreter can import it. To require them, append `--require-numpy` to the Python command. The offline build uses Tectonic's local resource cache. The bibliography is part of the source.

### What the verifier checks

* **Exact checks.** The program tests the key recurrence, grid overlaps, polynomial masks, Pauli histories, row identities, two-path triangles, reduced circuit scores, Hankel strings through $s=9$, 30 quadric triples, 23 projected families and phase compression. It compares the actual row space over all 1,011 shared-cell assignments in the grid examples with an independently computed coefficient span.
* **Fixed observables.** For $n=2,3,4,5$ and $s=\lfloor n/2\rfloor$, four phase examples use the two-coefficient hash with the full $n$-bit linear phase seed $a$ before compression. Four separate auxiliary field examples use observables paired under mask translation. All eight exact winning-operator norm intervals have upper endpoints below $1/2$ and are printed as half-open intervals in millionths. They concern only the chosen observables. A separate optional NumPy example for the shared trace form at $(n,m)=(2,1)$ has value about $0.525705$.
* **Frame labels and circuits.** The 442 cubic and 3,552 packed seed trials count multiplicity. Deduplication by $n,m$ and ordered binary label table gives 397 cubic and 3,424 packed tables. The label tests include 697,845 nonconstant character sums. Other checks cover 212 signed projector cases, 324 common words, 1,452 scalar score cases and 24 circuits of 16 to 128 qubits with sampled amplitude ratios.
* **Section 13.3.** The 30 signed comparisons cover 24 cubic and six packed array/difference cases. Two cubic choices use $b=h$. The two with $\ell=n$ use $(n,m,h,b)=(9,2,4,3)$ and $(10,2,5,3)$, on eight and ten active qubits. Their largest nonidentity eigenvalues are $23/32$ and $47/64$ for $A$, and $3/8$ for both $F$ lists. Separate arithmetic loops check 86,870 direct exact-key choices, 130,560 global exponent cases, 338,120 packed budgets and 4,096 shorter-key examples.
* **Receiver examples.** The standard-library floating-point tests cover 192 cubic and 768 packed key/difference cases using two-by-two matrices. They check row order, dual costs, selected modular pairings and bounds based on measured repair errors. At these four-qubit sizes the uniform aggregate estimates are loose. The packed example has $g=0$, outside Theorem 6's strict range.

The general operator bounds, uniform constructions, asymptotics and existence proofs are analytic. The manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is distributed under the [MIT License](LICENSE).
