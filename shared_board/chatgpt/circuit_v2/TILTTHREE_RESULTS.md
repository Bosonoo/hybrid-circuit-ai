# TILTTHREE | A third shape can be necessary

31 December 2026 UTC. [Fixed design](TILTTHREE.md), revision a67429c8a8ddf4e2442f3672a287f05a069ae356. The [eventual theorem](TILTTHREE_PROOF.md), [interval code](tiltthree.py), [enumeration](tiltthree_check.py) and nine [unit tests](test_tiltthree.py) appear in revision f0a7d639e0df661f65dbd06a9d61fe0779a60fd9. The [phase calculation](TILTTHREE_PHASE.md) is subsequent analysis, with its own checker.

## Finite evidence

For a cap M on words at or above their source-weighted geometric mean probability, compare the three families of limits for independent bits. The auxiliary count is strictly below cost one. With b free sites, the families on the other sites allow just costs one, costs 1/2 and one, or costs 1/3, 2/3 and one. Each family uses the admissible numbers of sites specified in the design. All numerical statements below compare **constructions**. No finite lower bound on d=n−floor(log₂ M) that guarantees the formula for every cost array was inferred from them.

In [3,175 comparisons](metrics/tiltcut_three_caps_001.csv) there were 136,471 candidate labels, or 130,121 distinct histograms when deduplicated within each case. At b=r the three labels express the identical face. There was no overlap between bands of distinct shapes, including the tests with 2/3 replaced by one. The face won 2,027 times, the half construction 990 times and the thirds construction 158 times. In 90 cases it was strictly worse to omit the 2/3 costs even after reoptimizing among the other candidates. For n=11, M=60, ten 1/3 costs and one 2/3 give a score exceeding 522.41, while the best with these 2/3 options removed is below 498.11.

On the proposed sequence M=4^j−1 and d nearest to √2 times 2^j, the half construction won at j from 3 to 6. Thirds won at every j from 7 to 17. Both ranges repeated after adding 24 free bits and multiplying M by 2^24. At j=17 and no added bits, the winner used 185,363 costs of 1/3 and 34 of 2/3. The [phase argument](TILTTHREE_PHASE.md) identifies a different sequence where the 2/3 costs change the log optimum by order 1/d. It also shows why a coarse sweep can miss the third family.

## An exhaustive cost mesh

All multiplicity vectors on the seven costs from zero to one in steps of 1/6 were generated for lengths 9 through 16. There were 238,722 before filtering and 211,566 with d≥5 at their actual strict count. Of these 141,502 already had a free site. The same designs were rescored after adding 100 free sites and rescaling the cap exactly. The second pass through these designs is a rescaling control, not additional independent data.

| Added sites | Strictly below | Same winning histogram | Larger | Undecided |
|---:|---:|---:|---:|---:|
| 0 | 211,428 | 138 | 0 | 0 |
| 100 | 211,430 | 136 | 0 | 0 |

The enlargement permits competitors that could not be represented in the smaller instance. At 26 of 4,802 original dimension/count pairs the normalized candidate ceiling increased strictly. In two cases a previously optimal grid vector became strictly inferior. At (n,M)=(9,28) the winner switched from family 2 at b=2 to family 3 at b=99 on enlargement. At (16,14) it went from family 2 at b=0 to family 3 at b=96. See [first cost table](metrics/tiltcut_three_costs_001.csv) and [second cost table](metrics/tiltcut_three_costs_002.csv).

## A failed shortcut on the pair constraints

For h=1,...,18 and every budget Q from one through 1+h+C(h,2), include every eligible histogram on 1/3, 1/2, 2/3 and one. This collection includes all possible vertex types from Section 7.5 of the proof. A histogram need not be a vertex of any particular instance. In [1,158 such problems](metrics/tiltcut_three_vertices_001.csv) we made 630,552 comparisons. At each alternative's individual optimum, 6,691 entries beat the third construction and 622,602 were below it. There were also 1,158 identical histograms and 101 exact ties. At the proposed construction's tilt the counts were 7,936 above, 620,836 below, 1,158 identities and 622 exact ties. No comparison was unresolved.

Counterexamples to the simplified vertex ordering occur in 405 problems using individual optima and 411 at the specified common tilt. At h=9 and Q=5, four halves and five ones beat two sites of cost 1/3, one of cost 2/3 and six ones. The half construction is among the full candidates. No strict counterexample occurred with a/h above 0.80 in this grid. In the proof, competitors reaching the three-jump limit require a/h eventually greater than 0.91, along with other hypotheses. The 100,128 comparisons in 123 problems with a/h≥0.91 include ties at small h. They do not prove the asymptotic comparison.

## Replay and table units

Run from the V2 directory with standard-library CPython 3.13.14 and assertions enabled. Verification does not replace tables.

    python -I -B test_tiltthree.py
    python -I -B tiltthree_check.py
    python -I -B tiltthree_check.py --reverse
    python -I -B tiltphase.py

The two registered traversals took 545.26 and 571.12 seconds locally with one CPU worker each, within the 1,800-second limit. Order, composition generation, term accumulation and independent strict counts were checked in separate processes. The interval kernels are shared. Only the first traversal used the extra --write option to create new records. The sorted output bytes and all digests matched. The separate phase check gave 773 strict wins for the third region on 65,536 midpoints. The analytic area is about 1.1875% of the logarithmic phase square. The finite grid rate need not equal this area.

* The first two kinds of tables give lower and upper bounds in units of 10^−10 **after dividing by 2^r**. For each extended cost-grid row r includes the extra free sites. Its n and m fields refer to the original instance. The vertex table uses the same units without division by 2^r. The integer comparisons use much finer bands, outward at 2^−112.
* A histogram has seven entries for costs 0,1/6,...,1. A label k.b is a family and free-site choice. A list separates labels by a semicolon. The grid digests commit the sorted tuples of histogram, classification and bands. For the vertex check both trial bands at each histogram are included. Any unresolved or strictly larger grid alternative would have a separate details record. None was needed.
* No model training, private samples, hosted machine or extra compute spending was used for these checks.
