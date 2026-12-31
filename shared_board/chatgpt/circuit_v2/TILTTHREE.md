# TILTTHREE | Does allowing every count produce just one more shape?

31 December 2026 UTC. Mathematical follow-up to [TILTSTAIR](TILTSTAIR_PROOF.md) after its numerical checks and the earlier [power-cap theorem](TILTRANK_PROOF.md). This extends a problem encountered when translating the sampling cost of finite categorical memories into information. Neither the cap nor a favorable entropy extremum measures useful recall by the companion.

## Prediction

Let n independent binary symbols have arbitrary biases. Include in the count all positive-probability words of self-information at most H, the source entropy in nats. Cap the count at M. Put r=floor(log₂ M), R=2^r and d=n−r. The new regime allows r arbitrarily large compared with d. The asymptotic parameter is **d**, not n.

For each b=0,...,r allow b fair coordinates. Put h=n−b and Q=floor(M/2^b). The following are costs of making the less probable choice on the remaining h coordinates. Every coordinate has an alternative of cost zero. Count subsets of total cost **strictly below one** in this auxiliary problem.

* Family 1. Every cost is one. Only b=r need be considered.
* Family 2. Use a=min(h,Q−1) costs of 1/2. All others cost one.
* Family 3. Use the largest a≤h with 1+a+C(a,2)≤Q. Put z=min(h−a,Q−1−a−C(a,2)). Use a costs of 1/3, z costs of 2/3 and all others of one. Here C denotes a binomial coefficient.

For a vector with these h costs x, define

    B = 2^b inf_{t≥0} exp(t) ∏_{i=1}^h (1+exp(−t x_i)).

**Proposed exact result.** For all sufficiently large d, uniformly in n and M, the supremum of exp H is the largest of these candidates. The maximizing value is claimed exactly, without a numerical cutoff on d. Equality of a strict-cut exponential comparison and approach to a source supremum are separate questions. No uniqueness of optimizing sequences is required.

**Proposed leading result.** Divide the supremum by e d M. Up to o(1), take the largest of R/M and, over k=2,3 and integers b≥0,

    c(k) min(1/v, v^(1/(k−1))),
    c(k)=(k−1)! e^(k−1)/k^k,     v=(k−1)! M / (2^b d^(k−1)).

The third shape should sometimes beat all of the first two, for example with M=2^(2j)−1, d nearest to √2 times 2^j and n=d+floor(log₂ M) for large j. The leading claim does not specify a finite winner. For families 2 and 3 an unused count budget can affect a finite answer. In particular replacing every 2/3 by one may lose.

The proposed route selects a product tilt giving half the probability to the strictly qualifying words. A large ratio should prohibit appreciable probability just below the threshold. Under a logarithmic change of scale, a central gap of that size should constrain the number of rare symbols and their costs. The conjectured last step is a deterministic comparison of the remaining costs, including a half-integral relaxation for family 3. The preliminary arguments motivate the shapes. Enumerations do not substitute for the arguments.

## Additional checks specified in advance

1. Compare all displayed candidates for d in {5,6,7,8,10,12,16,24,32,48,64,96,128,192,256,384,512}, r in {1,...,18,24,32,64,120}, and M equal to floor((8+j)2^r/8), j=0,...,7, or 2^(r+1)−1. Deduplicate. Add the proposed third-shape sequence at j=3,...,17, both as written and with M multiplied by 2^24 (keeping d fixed). Check the strict superiority question separately for dropping the z terms. Report overlaps, including exact identities, at finite d. Distinguish winning candidates from the unknown optimum at a small d.
2. Try integer multiplicities with no bound on M/n. Use costs j/6 for j=0,...,6 and 9≤n≤16. Apply d≥5 at the actual number of strict qualifiers. Include the b=0 and b>0 cases. Test also with 100 additional free coordinates after counting, changing n to n+100 and M to 2^100 M. Count grid cases exceeding the proposed maximum and report every undecided comparison. Matched rescaling supplies the same score divided by 2^r, but other candidates may become available.
3. Check each of the new polynomials for exact inclusion counts by direct enumeration on small cases. Verify first-order conditions and outward values against rational arithmetic on examples. Compare a constructive and a deletion count of the singletons and compatible pairs at the half-integral vertices. Check the family with three costs and all skipped alternatives on those vertices through 18 remaining coordinates, including places where the asymptotic capacity condition fails. Do not interpret a rejection of an intermediate estimate outside its regime as rejection of the eventual theorem.
4. Standard-library Python 3.13, single local CPU, no new paid work. Allow 1,800 seconds per traversal and less than 32 MiB of public outputs. Use separate processes with opposite traversal, exact integer or interval decisions and assertions. Check the archived digests. No model fitting, private records, or independent sampling claim. Keep all negative findings and identify any change before testing it.
