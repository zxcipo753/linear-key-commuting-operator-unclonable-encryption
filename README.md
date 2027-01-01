# Linear-Key Unclonable Encryption with Multiplicative Recovery Bounds for Commuting Receivers

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · [Correspondence with Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

**v2.4.0 · First released 2026-12-31 · Expanded 2027-01-01** · [Zenodo series DOI](https://doi.org/10.5281/zenodo.25827140)

[LaTeX source](main.tex) · [Verification](verify.py) · [Citation](CITATION.cff) · [Deposit metadata](.zenodo.json) · [Checksums](SHA256SUMS.txt)

The first date on the manuscript marks the [original release](https://doi.org/10.5281/zenodo.25827141). The [earlier binary release, v2.2.1](https://doi.org/10.5281/zenodo.25855504), already contained the six binary results now numbered Theorems 2–7. The [archived v2.3.0 expansion](https://doi.org/10.5281/zenodo.25857085) introduced **Theorem 1** and the general hidden-label bound. The series DOI covers all releases. The checksums supplied here identify this revised source copy.

## One encoder for two security experiments

A splitter receives one ciphertext. The receivers separate before learning the entire fresh secret key and cannot communicate afterward. They win only if all return the correct answer. **Theorem 1** uses the same stateless symmetric scheme and key distribution in both experiments, with a fresh key for the single challenge.

| Experiment | Target | Upper bound on unanimous success |
| --- | --- | --- |
| UE-STR | The whole uniform $m$-bit message | $2^{-m}(1+2^{-\lambda})$ |
| UE-IND | A fair bit choosing between two messages fixed before key generation | $1/2+2^{-\lambda-(m+1)/2}$ |

Answering with a fixed string gives recovery probability $2^{-m}$. The theorem bounds the **relative excess** over this value by $2^{-\lambda}$. It applies to every finite number $t\ge2$ of receivers in $\mathcal C_{qc}$. The local algebras commute across all choices of key and label on an arbitrary Hilbert space, including type III representations. The two bounds require neither a Connes embedding assumption nor a computational assumption.

For integers $m,\lambda\ge1$ the polynomial encoder in Theorem 1 uses $16m+14\lambda+22$ independent fair key bits including the mask. Encryption also samples $m+2\lambda+4$ private bits, which are never released. It transmits $n=2m+2\lambda+4$ qubits. The uniform encoder and decoder use $O(n^2)$ Boolean operations and Clifford gates. Decryption is perfect and each message has mean ciphertext $I/2^n$.

**Shorter key with field preparation.** Appendix D.1 applies the fixed-message bound of Section 2.3 to three field laws. Appendix D.2 gives both guarantees after compression, as summarized in Section 17. Removing the linear phase saves $s$ bits and gives $2n+m+2\max\{m,s\}$ fair key bits, or $7m+8\lambda+16$ at the lengths of Theorem 1. This variant has a quadratic-size Clifford diagonal and polynomial-time classical preparation. The quadratic Boolean operation count above applies to the polynomial encoder.

### How the multiplicative bound arises

Section 2 proves the result for a hidden label and any suffix length $s=n-m\ge1$. If each site's correct-label effects have mean at most $aI$ for each key, equation (2) bounds joint acceptance by

$$
\min\{1,\ a+4\sqrt{a\,2^{-s}}\}.
$$

For a uniform label with $D$ answers take $a=1/D$. The choices $D=2^m$ and $D=2$ with $s=m+2\lambda+4$ give the two rows of the table. For the polynomial encoder, increasing $s$ by two halves the certified excess and costs 14 key bits, two private bits and two qubits.

The final scalar estimate in Section 2.7 also gives $p_{\rm joint}-a\le 2\sqrt{2}\sqrt{a\,2^{-s}}$ for $s\ge6$. Theorem 1 uses the bound in (2), which applies to every $s\ge1$.

* **Sections 2.2–2.3** derive the Clifford encoder, pairwise independence of the hash on nonzero inputs and the directed three-cycle moments. The polynomial cube in the sign is quadratic in the bits.
* **Sections 2.4–2.6** split an arbitrary vector over mutual commutants and estimate both orders of the third moment in (18)–(19). The same row is tested on two different inputs.
* **Section 2.7** completes the squares in (25), accounts for the common term in (27) and obtains coefficient one on $a$. Section 2.8 couples the suffixes and treats the entire enlarged register.

## Shorter keys for distinguishing alone

Write $\varepsilon=p_{\mathrm{IND}}-1/2$ for the supremum of the joint distinguishing advantage over pairs and strategies. At fixed message rate $\alpha$, the infimum key rate for some exponential decay in $n$ is $\alpha$. At the optimal scale $\Theta(2^{-(n-m)/2})$, perfect recovery requires at least $n-O(1)$ key bits as $n-m$ grows.

### Maximally mixed padding

Corollary 1 applies to every fixed $0<\alpha<c\le1$ with $m=\lfloor\alpha n\rfloor$. For a sufficiently small fixed rational $\delta>0$, run Theorem 2 on $d=m+\lfloor\delta n\rfloor$ qubits and append $n-d$ independent maximally mixed qubits. For all sufficiently large $n$ this gives

$$
\ell\le\lfloor cn\rfloor,\qquad \varepsilon\le1000\cdot 2^{-\lfloor\delta n\rfloor/2}.
$$

The decoder ignores the suffix. The scheme has perfect recovery, mean ciphertext $I/2^n$ for each message, rank $2^{n-m}$ at each key and $n-m$ private preparation bits. Given the integer budget, a uniform polynomial-time algorithm can scan the exact key counts in Section 5 for the largest feasible active length. Taking the normalized partial trace over the suffix preserves the score of every commuting strategy.

At length $d$ the advantage scale is larger than the full-register optimum by $2^{(n-d)/2}$. Theorem 3 gives $\ell\ge m+2\log_2(1/\varepsilon)-9$ once $\varepsilon\le1/32$. Thus a fixed positive exponent requires a linear surplus over $m$, even though the key rate can approach $\alpha$ as the exponent decreases.

### Shared Pauli frames

Theorems 6 and 7 give explicit finite exponents and $O(n^2)$-gate Clifford circuits using a single ordered family of commuting Pauli checks. Sections 13–16 give the proofs and deterministic polynomial-time synthesis. Two cubic examples are constructed on all $n$ qubits without an appended register. At $n=8m$, the key has exactly $n$ bits and $\varepsilon\le 3\cdot 2^{-n/32}$. At $n=10m$, the key has **$9n/10$ bits** and $\varepsilon\le 3\cdot 2^{-n/40}$.

The counts include the independent $m$-bit mask and measure fair bits drawn. The raw multipliers $w=0,1$ give the same frame at a fixed curve parameter. The second coordinate pair is idle at curve parameter zero, but the labels across all seeds in each example span the full binary Pauli space.

Set $s=n-m$, $N=2^n$, $M=2^m$ and $r=2^s$. All the efficient constructions recover perfectly, give mean ciphertext $I/N$ for each message and use $s$ unrevealed private preparation bits. Every advantage bound can be capped at $1/2$.

| Frame and range | Independent fair key bits $\ell$ | Direct upper bound on $\varepsilon$ |
| --- | --- | --- |
| Cubic, $n=2h$, $1\le m\le h$, $0\le b\le h$ | $h+b+m$ | $3\cdot 2^{-(b-2m)/4}$ |
| Cubic, $1\le m\le\lfloor n/2\rfloor$ | $n$ | $3\cdot 2^{-(\lceil n/2\rceil-3m)/4}$ |
| Cubic, $h=5m$, $b=3m$ | $9m=9n/10$ | $3\cdot 2^{-m/4}$ |
| Packed, $1\le m<n/2$ | $n+2m<\ell\le2n$ | $2\cdot 2^{-(\ell-n-2m)/3}$ |

For $\ell=n$, take $h=\lfloor n/2\rfloor$ and $b=\lceil n/2\rceil-m$. At odd lengths the last qubit is independently maximally mixed. The direct estimate decays exponentially at every fixed rate below $1/6$. The packed construction at $\ell=2n$ covers every fixed rate below $1/2$.

A pair of messages shares $m-1$ independent syndrome checks. Section 13.2 shows how isolating their contribution can leave a residual of exactly $1/4$ even when joint success is $1/2$. The proof keeps the common weight inside the score. For cubic frames, the two coefficients in Appendix A give the linear estimates and the cost of repair on a projected vector. Appendix A.5 proves the Tomita pairing and block variance independently. Disjoint packed labels allow an elementary proof by scalar covariance and an absolute-value majorant.

Section 15.3 applies the global comparison principle to the same frames. The cubic estimate $374\sqrt{3/2}\cdot 2^{-(b-m)/2}$ uses the active dimension $2^{2h}$ and gives exponential decay at $\ell=n$ for every fixed rate below $1/4$. At $n=10m$ with $\ell=9m$ its exponent is $m$. For the packed frame the direct coefficient is $\gamma_{\rm p}=N/D_1$ for $D_1=2^{\ell-m}$ seeds. The comparison uses $\sqrt{\gamma_{\rm p}}$, giving $374\cdot 2^{-(\ell-n-m)/2}$ whenever $s\ge m$ and $0\le\ell-n-m\le s$. Take the smaller applicable bound at a given length.

### The optimal advantage exponent

For $1\le m<n$ put $w=s+1+\lceil\log_2(n+1)\rceil$ and $\log_2^+ u=\max(0,\log_2 u)$.

| Construction | Independent fair key bits | Advantage bound |
| --- | --- | --- |
| Section 2, polynomial encoder | $9m+7s-6$ | $2\sqrt{2/r}$ |
| Theorem 2, successive Pauli measurements | $n+O(w[1+\log_2^+(n/w)]^3)$ | $1000/\sqrt r$ |
| Theorem 4, shared trace form | $2n-1$ | $\min\{\sqrt{1+6/r}/4,374\sqrt{2/r}\}$ |
| Theorem 5, elliptic quadric | $2n-a+j$ | $374\sqrt{\kappa/r}$ |
| Appendix D, compressed phase | $2n+m+2\max\{m,s\}$, $5n-s$ or $6n-s$ | $\min\{\sqrt{1+3/r}/4,5/(2\sqrt r)\}$ |

At high rate, $s=o(n)$ with $s\to\infty$, Theorem 2 uses $(1+o(1))n$ bits. Section 5 gives the exact recurrence. For example $n=2^{36}$ and $s=128$ give 1,415 prefix steps and 82,337,210,196 key bits. This example evaluates the count only. Theorem 4 also gives $1/\sqrt{2r}$ for a one-bit message.

Theorem 5 takes $d=\lceil n/s\rceil$, $a=\lceil n/d\rceil$, $j=da-n$ and $b=s-a$. Use $\kappa=1$ for $b=0$ and $\kappa=\min\{2^b,\lceil(m+j)/b\rceil\}$ otherwise. At fixed rate $m=\lfloor\alpha n\rfloor$ the key count is $(2-1/d_\alpha)n+O_\alpha(1)$ for $d_\alpha=\lceil1/(1-\alpha)\rceil$. This gives $3n/2+O(1)$ through rate one half.

## Lower bounds and open questions

* **The game.** Theorem 3 assumes perfect recovery and allows arbitrary probabilities on a finite positive-mass support of $K$ keys. It gives $\varepsilon\ge(\sqrt2/12)2^{-s/2}$ for all such schemes and $K\ge M/(512\varepsilon^2)$ for $\varepsilon\le1/32$. Thus $\ell\ge n-9-2\log_2 C_0$ eventually if $\varepsilon\le C_0 2^{-s/2}$ with $C_0>0$ fixed and $s\to\infty$.
* **Global comparison.** At the optimal scale, Section 10 proves a $2n-O(1)$ cost for centered scalar Frobenius covariance and a $\max\{3n/2,n+m\}-O(1)$ cost for the full comparison (A) at bounded constant. These are costs of the comparison hypotheses.
* **Many receivers.** Appendix E gives finite-search public lists with $n$ secret bits and advantage at most $\sqrt{11/r}$ for $t\ge N/2$. For $s\ge3$ it gives $n-3$ bits and advantage at most $9/\sqrt r$ for $t\ge\max\{2,N/16\}$. The public list is excluded from the key count. There is no polynomial bound on its length, the search time or the circuit size.

**Two commuting receivers.** At the lengths of Theorem 1, how short can a key be while retaining both of its guarantees? For the binary task alone, can $\ell\le n$ attain the optimal scale $\Theta(2^{-(n-m)/2})$ at every fixed rate $0<\alpha<1$? Section 17 also asks about an absolute prefactor as rates tend to $1/2$ or to $1$ with $s\to\infty$, and a uniform $n+O(s)$ key budget at that scale.

**Scope.** All unconditional commuting-operator results concern one fresh key and one ciphertext. Appendix F gives a computational public-key application for a single ciphertext under post-quantum IND-CPA security. At setup the recipient publishes two base public keys per bit of the payload key and retains one hidden indexed secret key per position. Both receivers learn the retained list after the split. Repeated encryption under one key, multiple copies and batches of challenges are separate experiments.

## Reproduction

Run the commands in the directory containing [main.tex](main.tex) and [verify.py](verify.py). The distribution includes [README.md](README.md), [CITATION.cff](CITATION.cff), [LICENSE](LICENSE), `main.pdf`, and [SHA256SUMS.txt](SHA256SUMS.txt). Check the six-entry manifest (`CITATION.cff`, `LICENSE`, `README.md`, `main.pdf`, `main.tex`, `verify.py`) **before rebuilding** because PDF metadata can change.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
tectonic -X compile main.tex
~~~

The verifier needs Python 3.8 or later with assertions enabled. The standard library covers the exact suite and the floating-point receiver examples. NumPy enables additional matrix tests when the isolated interpreter can import it. To require them, append `--require-numpy` to the Python command. With a populated Tectonic cache, add `--only-cached` to the compile command for an offline build. The bibliography is part of the source.

### What the verifier checks

Theorem 1 and the general operator bounds are proved mathematically in the manuscript. This release contains the manuscript and the finite verification program `verify.py`.

* **Joint recovery.** The exact suite checks 720 single and 15,282 paired hash ranks, 64 extension fibers, 34,952 polarizations, 52,704 triple multisets and 1,056 encoder/decoder instances. At $m=2,s=1$ and one fixed message, it evaluates all 178,808 ordered off-diagonal words of lengths one through three. It sums over $2^{19}$ keys by enumerating the hash strings and factoring the independent binary mask and phase sums. There are 48 nonzero second moments and 384 nonzero third moments.
* **Field transfer.** At the same lengths and message, the program sums over the 4,096 compressed field keys of Appendix D.1. It checks 32,508 multisets of one to three off-diagonal entries, including repetitions, against the corresponding polynomial-encoder moments. Only the scalar entries are permuted.
* **Operator identities.** The resulting coefficients test both triangle orders on a noncommuting rational example. For aligned rows with unequal input columns, the program compares the variances in the proofs of (23)–(24) with separate exact rational formulas and checks that exchanging the inputs changes each value. Further checks cover all 48 ordered coefficients of (25), 3,200 parameter choices and 31 examples for the relaxed marginal inequalities.
* **Public lists.** For Lemma 27, rational Taylor sums bound the logarithms in the prefactor. The program tests the strict comparison with $5N+LM/2$ in 129,798 cases covering $2\le n\le256$, $1\le m<n$ and distinct values of $L$ among $1,r,2r$ and, for $s\ge3$, $r/8$.
* **Exact checks.** The program tests the key recurrence, grid overlaps, polynomial masks, Pauli histories, row identities, two-path triangles, reduced circuit scores, Hankel strings through $s=9$, 30 quadric triples, 23 projected families and phase compression. It compares the actual row space over all 1,011 shared-cell assignments in the grid examples with an independently computed coefficient span.
* **Fixed observables.** For $n=2,3,4,5$ and $s=\lfloor n/2\rfloor$, four phase examples use the two-coefficient hash with the full $n$-bit linear phase seed $a_{\rm ph}$ before compression. Four separate auxiliary field examples use observables paired under mask translation. All eight exact winning-operator norm intervals have upper endpoints below $1/2$ and are printed as half-open intervals in millionths. They concern only the chosen observables. A separate optional NumPy example for the shared trace form at $(n,m)=(2,1)$ has value about $0.525705$.
* **Frame labels and circuits.** The 442 cubic and 3,552 packed seed trials count multiplicity. Deduplication by $n,m$ and ordered binary label table gives 397 cubic and 3,424 packed tables. The label tests include 697,845 nonconstant character sums. Other checks cover 212 signed projector cases, 324 common words, 1,452 scalar score cases and 24 circuits of 16 to 128 qubits with sampled amplitude ratios.
* **Coupled bounds.** Exact arithmetic checks the two suffix regimes, prefix and terminal constants, tail costs and header choices through eight positions. Five cubic parameter sets give 90 ordered positive-input tests for the two coefficients in Appendix A, including an empty even list. With the companion source present, a separate check compares printed formula fragments against the expected bounds.
* **Section 15.3.** The 30 signed comparisons cover 24 cubic and six packed array/difference cases. Two cubic choices use $b=h$. The two with $\ell=n$ use $(n,m,h,b)=(9,2,4,3)$ and $(10,2,5,3)$, on eight and ten active qubits. Their largest nonidentity eigenvalues are $23/32$ and $47/64$ for $A$, and $3/8$ for both $F$ lists. Separate arithmetic loops check 86,870 direct exact-key choices, 130,560 global exponent cases, 338,120 packed budgets and 4,096 shorter-key examples.
* **Receiver examples.** The standard-library floating-point tests cover 192 cubic and 768 packed key/difference cases using two-by-two matrices. They check row order, dual costs, selected modular pairings and bounds based on measured repair errors. At these four-qubit sizes the uniform aggregate estimates are loose. The packed example has $g=0$, outside Theorem 7's strict range.

The general operator bounds, uniform constructions, asymptotics and existence proofs are proved mathematically in the manuscript. The manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is distributed under the [MIT License](LICENSE).

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
