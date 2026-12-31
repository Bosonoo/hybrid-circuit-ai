# SCOREFIELD | Distance to a strict win against every competitor

An extension of [SCOREANGLE](SCOREANGLE.md) in the analysis of joint feedback. All four-rival counts, previous failures, and the measured displacements are already known. The first four rivals proved the impossibility of winning inside a three-dimensional span. They generally force only a small displacement by themselves. This last question about the readout replaces the four with all 22 rivals. No new model, fit, history or altered target. No further competitor selection.

## Cases, scope and reporting

Use **all** 179 individual impossibility certificates in [SCOREHULL](SCOREHULL.md), separated by table, panel, start and course. Record every unfinished and excluded case. Keep individual questions, not entire pairs, as the unit of this calculation. The 94 main Vary references come from 84 pairs which already passed the joint change test. No choice of stopping threshold, history or weighting from the new outcomes. Results cannot change any earlier gate.

For the frozen tied output contrast matrix B with all 22 rows, define

    τ_all = inf { ‖(I − P)y‖² / ‖y‖² : By > 0 },

where P is orthogonal projection onto the columns of H, the three terminal vectors for interventions 0, 1, 4. Strict feasibility of the original joint vector h is already checked. The four-rival lower endpoint is a certified lower bound, and D(h) an upper bound. Report minimum, median, maximum brackets of τ_all, of τ_all/D(h), and of τ_all relative to the corresponding four-rival threshold. Also count τ_all exceeding 1/10000, 1/1000, 1/100, 1/10 and 1/2, with unresolved cases explicit. No prediction about those scales. Summaries pool only within a specified arm and panel and repeat the same summaries per fit. A large angle need not be progress on any untrained problem. Only the final linear decision is under study.

## Method and stopping

Seek rigorous intervals using integer arithmetic. Goal for each certificate is absolute width ≤ 0.000001 in **squared units**. Keep wider brackets if the work cap binds. Do not call the midpoint exact. The infimum equals the minimum squared distance to the closed winning cone from a unit vector in the span. Check a lower bound through a finite conic covering in three dimensions and upper bounds through feasible witnesses. For example, for x = Hc and any q ≥ 0, the squared distance to the cone is at least −2 qᵀ Bx − qᵀ BBᵀ q. Interpolate q across each sector and certify its quadratic inequality on the entire sector. Use a second arithmetic traversal to verify the cover and strict versus limiting cases, with tests for singular directions, boundary winners, negative controls and a case where extra rivals tighten the four-row result. Refinement order may change the enclosures. Require compatible certified intervals, exact population checks and replay of the stored calculation.

Besides the earlier contractions use only squared distances between anonymous output rows of the nine publicly reconstructible synthetic parents. They determine BBᵀ by polarization. Check overlap with all four-rival contractions. Publish no parameters, optimizer state or per-channel activations.

Keep a single low-priority CPU and no paid work. Limit this diagnostic to four hours of cumulative analysis including inspection of coefficients, validation and replay, 250 MiB of new public and temporary data, and retain at least 17 GiB of disk. Freeze the solver, proof, per-case work allowances and checks before the calculation on measured contractions. Guard every committed insertion by the original source hashes. If all 22 contrasts do not have full row rank, leave that measurement bounded by the old endpoints unless a consistent lower-dimensional verification is possible under the same protocol.
