# ONEANCHOR | Can all replacements share the same scores on the original history?

Follow-up to [CUBELABEL](CUBELABEL_PROOF.md). The first test allowed different intercepts even when a replacement had yet to enter the model. An examiner may have produced contradictory stories about the same initial decision. This is a stricter question about those same public outputs, not a new trial or prospective random sample.

## What is known

The earlier test classified 2 out of 360,180 TWOINKS cubes as incompatible, both with the same binary pattern on masks 0, 1, 6 and 7. The catalogue has 2,674 compatible partitions up to renaming. A preliminary bounded pass through those patterns attempted an arbitrary fixed top-class bias and equal biases for the other classes. It found witnesses for 1,740 partitions by that particular training procedure. The remaining 934 occurred on 2,462 cubes, counting only individually feasible words. Non-convergence has no force as a negative certificate. The records contain 373 distinct patterns ignoring class identities. In 9,569 of 15,660 groups every cube has at most two winners. The number of incompatible groups under a common intercept has not yet been computed.

## Exact question

In every endpoint × history × question separately, compare the 23 masks-of-input cubes corresponding to the 23 replacement stations. There are 5,220 × 3 such **groups**. Keep all earlier trials. At a mask m with bits m1,m2,m3 the candidate score of class c under replacement d is

```text
b[c] + u[c,d,1] m1 + u[c,d,2] m2 + u[c,d,3] m3 .
```

Require strict victory against every rival class. The vector b of 23 scores must be the same for the whole group. The three added terms are otherwise arbitrary per replacement, with no products or context-dependent bias. For the original emitted station all three can be zero, since it reproduces the same winner. This is exactly testing whether an additive function of three categorical station inputs could agree with every observed winner in that group. The design does not observe all 23 cubed triples. Only 1 + 22 × 7 distinct triples are tested per group. There are no missing winners in the discovery data. Allow a different classifier for each history and question. No fitted classifier is ever applied to the companion.

Use exact arithmetic to publish a feasible witness or a balanced obstruction for each verdict. Nonconvergence, insufficient resources and implementation failures count as unresolved, never as incompatibility. Count residuals after excluding *groups* with local contradictions. Report each start, treatment and question and preserve null controls. Also show how often a single strictly ranked original answer with all losing classes tied would have sufficed. This is descriptive, without any promotion or success threshold.

## Finite geometry to investigate

With two controls, if the same winner p occurs at the two singleton masks but another r at the joint mask, affinity forces p above r at zero. If the singleton winners differ they impose no such condition. Test sufficiency by construction, including simultaneous labels. For three controls ask whether the possible intercepts for each compatible winner pattern can be described by strict comparisons of pairs of scores alone. Investigate using projections of linear inequalities. Keep explicit witnesses for additional requirements or a proof if they suffice. Do not assume that pairwise comparisons suffice by extrapolation. The earlier geometry, failed approximate fits and all known interaction counts remain separate.

One local CPU thread, standard library, two hours for the new calculations, 300 MiB additional private space, the existing free-space safeguard, no private inputs, cloud, device actions or new training. Preserve the original results. No claims about other inputs, unobserved triples, the trained circuit's true score functions or the larger writer.
