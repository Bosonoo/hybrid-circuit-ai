# Research materials for independent review

[Combined results and offline viewer](PAPER_RECOMBINATION.md) · [Screening scope](PAPER_SCOPE.md) · [Sparse verification and stronger bounds](HEAVYROWS.md) · [Worst-content thresholds](POLYWRITE.md) · [New state-exchange design](FACTORTABLE.md)

The work began with two analyses of [Archive 190](https://github.com/Bosonoo/hybrid-circuit-ai/tree/492a6f1653cbeab7e9f7a8db465e4c29f07122b9/shared_board/chatgpt/circuit_v2) and related experiments. The [initial secondary plans](https://github.com/Bosonoo/hybrid-circuit-ai/commit/ab54e71fc8c48dbe470302404a95c61ec6f6463a) were public before computing the new contrasts. The design correction, follow-ups and tests retain the original gates. Neither a submission nor peer review is implied. SHA-256 digests identify evidence. Public reconstruction of a table and training a fresh model are different operations.

## Which evidence goes with which question?

For a comparison with the literature, begin with the [claim review](PAPER_CLAIMS.md). For code, see the [build record](PAPER_REBUILDS.md) and the [evidence sets](paper_materials.py).

The table gives the first nine questions and their original snapshots. Follow-ups include [opposing exceptions](RULEPATCH_AUDIT.md) and a [fresh replication](RULEPATCHR_RESULTS.md) for B, [the larger writer](INKRELAY.md) in P, [joint responses](SCOREFIELD_PROOF.md) in Q, [preserving margins](SCOREFLOOR_PROOF.md) in S and [additive winner patterns](CUBELABEL_PROOF.md) in T. The archive contains source, proofs, public measurements and the record of unsuccessful tests. The manuscripts are drafts for author review. These are specific claims open to challenge. There is no assertion of universal priority.

| Question | Where to begin | Evidence snapshot |
|---|---|---|
| A. Can waiting to see an interfering write improve a reader's guaranteed spelling margin? | [Main comparison](POLYWRITE.md), [full-symbol variant](ALLRIVAL_PROOF.md), [matched margin](SAMEFLOOR.md) | [216](https://github.com/Bosonoo/hybrid-circuit-ai/commit/b890419cf339771677f0e8a76f9efda459922555) |
| B. Can a successful recurrent state transplant retrieve a memorized answer even when a rule fails? | [Training results](FACTORTABLE_RESULTS.md), [all assignments](FREEDONOR.md), [source budget](PREFIXCOST.md) | [244](https://github.com/Bosonoo/hybrid-circuit-ai/commit/81813b65bca16b6866edeaa35fd45d8be09e0617) |
| C. How many rows buy the sharp advantage for a fixed dictionary? | [Row lower bound and construction](ROWSLICE_PROOF.md), [finite counts](SLICECAP.md), [rounding](SLICESHIFT_PROOF.md) | [230](https://github.com/Bosonoo/hybrid-circuit-ai/commit/c5e2cf43307a12c39803d9ff3d91f4c8137af0af) |
| D. What is the sharp worst-case factor between an optimized exponential bound and the actual tail? | [Nonidentical products](TILTMASS_PROOF.md), [second constant](TILTFORK_PROOF.md), [without replacement](TILTSUM_PROOF.md) | [249](https://github.com/Bosonoo/hybrid-circuit-ai/commit/dc6f4e31276a9b7417cf08ee71bcedbcf9dee547) |
| E. How many words attain at least their source's geometric mean probability? | [Binary case](TILTSIZE_PROOF.md), [event mass](TILTSCALE_PROOF.md), [entropy result](TILTRANK_PROOF.md) | [254](https://github.com/Bosonoo/hybrid-circuit-ai/commit/dbd1852ce24ebb1a76d80a1a51d770d5ab8bcec8) |
| F. When can a second batch of transmissions shorten an addressed exchange? | [Weighted means](PAIRWIRE_PROOF.md), [length](PAIRWIRE_LENGTH.md), [adaptive messages](PAIRWIRE_FEEDBACK.md), [fixed budgets](PAIRWIRE_TAIL.md) | [269](https://github.com/Bosonoo/hybrid-circuit-ai/commit/5f9a351f397b8694f5a8541ad49893a4595fe794) |
| G. How well can a local ranking follow random exchanges? | [Two permissible pivots](SECONDWIRE.md), [growing horizon](KEELWIRE.md), [correction](WAKEWIRE.md), [measured failures](WEIGHWIRE_RESULTS.md) | [304](https://github.com/Bosonoo/hybrid-circuit-ai/commit/e7041329dcfe31821fed4504decfef5d9c4ad007) |
| H. What determines the power of the margin as the population grows? | [Smooth models](SMOOTHWIRE.md), [rectifiers](REEDWIRE.md), [prior to training](INKWIRE.md), [reversals](TURNWIRE.md) | [304](https://github.com/Bosonoo/hybrid-circuit-ai/commit/e7041329dcfe31821fed4504decfef5d9c4ad007) |
| I. How much additive noise permits anonymous tracking without passing previous decisions back? | [Packing](MARKWIRE.md), [private idle values](GRIDWIRE.md), [margins](VERGEWIRE.md), [limits on rectifiers](PLANEWIRE.md), [many symbols](TWOWIRE.md) | [308](https://github.com/Bosonoo/hybrid-circuit-ai/commit/969e371b48c8d6c5e58c43bbae23cf88a92a18a5) |

A and C analyze the same idealized decision rule. C takes the extremal boundary from A as a starting point and asks for its cost with a restricted write dictionary. The question about finite-size errors in C led to D. E asks for a factor that adapts to event probability even when the number of sites is arbitrarily large. The independence assumptions in D and E do **not** describe natural texts from the recurrent writer. B has a separate training design. None of these results establishes general reasoning by the companion.

#### Subsequent evidence

The [extension at Archive 312](https://github.com/Bosonoo/hybrid-circuit-ai/commit/03fb1434c23b16e9bfc4bbcc2b8cef6b6132c4f6) revises question I. Select set M for this revision. Set I remains the original. [SPURWIRE](SPURWIRE.md) settles the first unequal case k=m+1, m≥2 at two gaps. [SEVENWIRE](SEVENWIRE.md) certifies a family at six gaps including every such case with m≤30. The inequality 5k≤14m describes the reach of that block construction, not a converse for arbitrary codes. The first six-gap case left out is m=31, k=87.

The [extension at Archive 319](https://github.com/Bosonoo/hybrid-circuit-ai/commit/43687b351a688697b05ef247e360a4ba9969b616) concerns question E between powers of the alphabet. Select set N for this study. [A finite sufficient length](TILTSTAIR_PROOF.md), [three choices on bits](TILTTHREE_PROOF.md), [which choice wins](TILTTHREE_PHASE.md), [products with three or more letters](TILTPRISM_PROOF.md) and the [recount](TILTCHECK.md) address different parts. The two general lists apply for sufficiently large deficits without an explicit uniform cutoff. The finite tests also report failures of stronger shortcuts. This is a study of independent laws, separate from the behavior of trained writers.

Question B has a [registered follow-up](RULEPATCH.md) on sparse competing labels. [CLEARGRID](CLEARGRID.md) checks the information in those practice tables without examining a fitted network. It uses additional structural assumptions. Keep this distinct from finding the rule by training.

### Four related exchange problems

F–I share the idea of passing one token between two marked sites. They use different communication and decision rules. The distinctions matter more than the observation that they all use a mean.

* **F.** A bounded weight ratio, a hidden denominator and bounded noise. The sender can use a discrete observation to choose a later input. The [alphabet](PAIRWIRE_ALPHABET.md), [terminal ranking](PAIRWIRE_TERMINAL.md) and [additional batch](PAIRWIRE_CASCADE.md) have their own assumptions. The length change with feedback occurs in a shrinking interval between two thresholds.
* **G.** Sites know their private participation and see execution flags. They compete by score. The best terminal ranking and best ranking through every date need not coincide. Use [SECONDWIRE](SECONDWIRE.md) and [SHOALWIRE](SHOALWIRE.md) to correct the earlier restriction to the first pivot. [ODDSWIRE](ODDSWIRE.md) and [PIVOTGAIN](PIVOTGAIN.md) give the windows and effect of permitting a second pivot. In the learned comparison, the direction reversal found by changing probability weights in an earlier sample failed to repeat at the registered sizes on 36 new pairs. Keep the favorable fixed-size comparison separate. [GAPWIRE](GAPWIRE.md) checks numerical decisions. [TIDEWAY](TIDEWAY.md) and [its supplement](TIDEWAY_SUPPLEMENT.md) retain unfinished partition walks as well as the combined coverage.
* **H.** The continuous map uses exact real observations and the worst score gap can shrink with population. Ranking and private signs have different sharp exponents. [RAYWIRE](RAYWIRE.md) treats loss of an initial scale. [PINWIRE](PINWIRE.md) and [INKWIRE](INKWIRE.md) separate a nonzero response from a correct decision. G and H reuse the same cells. They do not supply independent learned replications of one another.
* **I.** Earlier common averages have adversarial additive errors. Their values may influence continuous sends, without amplifying a comparison into an internal bit. [Unequal blocks](RIDGEWIRE.md), [four and six levels](CRESTWIRE.md) and [the scalar obstruction](PLANEWIRE.md) approach the limiting error from different directions. Some nondivisible endpoints at two, four and six **gaps** remain unresolved in this snapshot. [TWOWIRE](TWOWIRE.md) includes a correction for both protected labels at one end and a separately verifiable finite certificate.

The common task, code reuse, differing assumptions and earlier public disclosures should accompany any publication decision. In particular the trained cells say nothing about whether the mathematical protocols will emerge during training. A paper identifier below labels a question and its evidence. It does not recommend nine independent submissions.

[Set T at Archive 351](https://github.com/Bosonoo/hybrid-circuit-ai/commit/6cdb1735518ae23e21c7f922c18aa87f1e4665c1) asks which winning answers rule out one affine score per answer under three binary interventions. [CUBELABEL](CUBELABEL_PROOF.md) gives five minimal obstructions and a characterization on at most eight binary points. [ONEANCHOR](ONEANCHOR_PROOF.md) treats a shared initial score vector. [FOURANCHOR](FOURANCHOR_PROOF.md) gives a four-switch counterexample. [INKRULER](INKRULER_CHECKS.md) tests actual score differences. The data on the same switches can tell very different stories depending on whether scores or only labels are recorded. The study includes the public observations from TWOINKS and SPLITINK. The smaller set T is for verifying proofs and analyses, separate from retraining the underlying models.

From NEW/T/study, the following run with Python 3.13 using only its standard library. Each of the first three checks covers a different result. The last two reconstruct the margin calculations from saved data and supporting counts.

```text
python -I -B cubelabel_verify.py
python -I -B oneanchor_verify.py
python -I -B fouranchor.py
python -I -B inkruler_verify.py
python -I -B cube_report.py
```

[Set Q at Archive 365](https://github.com/Bosonoo/hybrid-circuit-ai/commit/f613b5bb98754614f545a1719a4a1f8d2b150b64) asks whether simultaneous feedback can realize a winning answer that the separate measured responses cannot make win in any linear combination. [WRITEBACK](WRITEBACK_CHECKS.md) changes which second questions follow the first answers, holding individual lesson marginals fixed. [TWOINKS](TWOINKS_CHECKS.md) crosses three paths. [SPLITINK](SPLITINK_CHECKS.md) tests the contrast again on three further tables. The practical first-table requirement fails in all starts. The new interaction size prediction fails in two of nine. On the 754 successful main Vary exchanges, [SCORECONE](SCORECONE_CHECKS.md) shows that 84 pairs are impossible even for a separate linear mixture per question. [SCOREHULL](SCOREHULL_CHECKS.md) reproduces all 94 individual obstructions before normalization. [SCOREANGLE](SCOREANGLE_PROOF.md) gives a bound using four rivals. [SCOREFIELD](SCOREFIELD_PROOF.md) certifies intervals against all 22. The median minimum fraction of squared length outside the span is 0.001650645 to displayed precision. The median observed fraction is 0.84562. Reaching a new direction can matter even when the minimum departure for a strict win is small. This is a geometric calculation on already selected references. A free choice of direction does not imply the model can reach it.

The seven linked instructions cover rebuilding the models and intervention records. For a quick public audit from NEW/Q/study, with isolated CPython 3.13 and assertions enabled, use the following. The last command writes the table arrays to standard output. To establish maximality repeat the full score-cone computation. Use the separate arithmetic checks in the linked proof notes. Set Q shares single-leg training with B and observations with T. It requires no private checkpoints.

```text
python -I -B writeback_public.py
python -I -B twoinks_count.py
python -I -B splitink_count.py
python -I -B scorecone_count.py --certificates
python -I -B scorehull.py
python -I -B scoreangle_verify.py
python -I -B scorefield_verify.py
python -I -B feedback_tables.py
```

### Set P • What the last reply can control in the larger writer

Revision [370](https://github.com/Bosonoo/hybrid-circuit-ai/commit/7ace077f9d88e74c66f935c76fd003ca369f5455). This set follows the larger recurrent writer, including the [complete alphabet interventions](INKRELAY.md), [their bounds](REPLYSEAL.md) and [the different teaching schedules](SPURTRACK.md). It shares a task with Q but has a different input, preparation, state and answer interface. These are synthetic requests. No device was connected. The public tests begin with frozen response records. Private parent weights and generated recurrent states are excluded. The training modules included as test dependencies do not constitute a redistributable initial checkpoint.

For each of six endpoints, 270 histories and each of 23 candidate reply values, the final trace alone reached at most four valid next answers on any one history. Even an independent relabelling per history cannot exceed the size of its valid answer set. Clearing the trace and explicitly naming the origin instead made many more answers accessible. The second intervention changes two things. A separate mixed lesson reproduced no complete reference pairs at any start. This does not establish a bound on a retrained interface or on larger model families.

From NEW/P/study these commands use the Python 3.13 standard library. The first checks the individual rows and reachable alphabet. The second rebuilds the upper and lower assignment certificates. The third audits them. The fourth scores the six mixed lessons. The last writes the display arrays to standard output. Additional tests with torch and tokenizers include historical scorers and local numerical controls. See [SPURTRACK checks](SPURTRACK_CHECKS.md) for the separate training procedure.

```text
python -I -B inkrelay_count.py
python -I -B replyseal.py
python -I -B replyseal_audit.py
python -I -B spurtrack_count.py
python -I -B answer_tables.py
```

### Set S • Holding the observed lead over competing classes

Addendum to Q, at [revision 371](https://github.com/Bosonoo/hybrid-circuit-ai/commit/2516b93f60ba55a3b7e9e5e4033fd595cbf4b088). All 195 Q files reappear unchanged with twelve files for the [margin calculation](SCOREFLOOR.md). Use [the derivation](SCOREFLOOR_PROOF.md) for the objective, certificates and elapsed-time conventions. This is one conditional sensitivity analysis on the 179 already selected decisions. It adds no fits or test cases.

In NEW/S/study use Python 3.13 with the standard library. Set E1 to the rounded-up elapsed seconds for the forward calculation and E2 to cumulative elapsed seconds after the reverse calculation. The new interval calculations take the earlier Q measurements as inputs. To reproduce the earlier geometry as well, run the Q checks. A strict win, preservation of the smallest lead and preservation of every individual lead are three different constraints. None of these is a test of calibrated confidence.

```text
python -I -B test_scorefloor.py
python -I -B test_scorefloor_size.py
python -I -B scorefloor.py
python -I -B scorefloor.py --reverse --elapsed E1
python -I -B scorefloor_verify.py --elapsed E2
python -I -B margin_tables.py
```

### O. Two opposing assignments of exceptions

Supplement to B using new fits on the same three designs. [RULEPATCH](RULEPATCH.md) fixes the choice of balanced changes, thresholds, optimizer and protocol. [CLEARGRID](CLEARGRID.md) is a separate completion diagnostic with explicit assumptions. [Registered measurement](RULEPATCH_CHECKS.md) and [a second computation of extrema](RULEPATCH_AUDIT.md) distinguish exact exception access from the failed joint test. The 66-file subset is fixed at 81d0fcfa71ea43d54251b07d9476859d8d824055. Historical scores of the intact and permuted fits enter as published references. Rebuild them with B.

From NEW/O/study the following checks require only Python 3.13 with the standard library. NumPy 2.5.5 adds the exhaustive histogram calculations in both orders. PyTorch 2.14.1 CPU adds the training and score replication. For that run, execute the commands in [the design](RULEPATCH.md) and [the scoring supplement](RULEPATCH_CHECKS.md) with a fresh trusted scratch parent outside Git and cumulative elapsed seconds as described there. Keep every fit. The partial matching search is a separate audit on the same decisions.

```text
python -I -B test_exception_sources.py
python -I -B test_cleargrid.py
python -I -B cleargrid_run.py
python -I -B cleargrid_run.py --reverse
python -I -B exception_sources.py
python -I -B exception_sources.py --reverse
python -I -B exception_tables.py
```

### U. A new test of fixed exception recovery

The [prediction](RULEPATCHR.md) came before the [draws](RULEPATCHR_DRAWS.md). We tested a property found retrospectively in O. On three new tables crossed with three new initializations, each main fixed count exceeded the largest total for any of 35 alternatives. The main condition had to keep the same addresses under every legal source choice. Each alternative could pick its most favorable assignment of questions. Neither the earlier joint criterion nor the stronger comparison excluding all copying opportunities passed. See the [paired counts, controls and limitations](RULEPATCHR_RESULTS.md).

* The set contains 126 files from [Archive 391](https://github.com/Bosonoo/hybrid-circuit-ai/commit/71aa8310ab2c4c1e6b5637f001de645310ad3b49). It includes the comparison tables for the two prior cohorts. Use sets B and O to repeat the two earlier training runs.
* In a fresh export from [paper_rebuild.py](paper_rebuild.py) run these commands **from NEW/U**. The package validates all 19 displays. The worked example uses one specific changed answer on the first table to show why some pairs cannot occur and why the possible pairs have unequal weights.

~~~text
python -I -B -S verify.py brief
python -I -B -S study/rulepatchr_walk.py
python -I -B verify.py check
python -I -B -u verify.py all WORK
~~~

The short checks use CPython 3.13.14. The third command adds NumPy 2.5.5 and calculates the distributions and both sets of secondary tests from the preserved decisions. The last command also fits the networks from initialization with CPU PyTorch 2.14.1, measures the interventions in both orders and recalculates the comparisons. Use a new trusted absolute path WORK outside Git with at least 17 GiB remaining. See [the rebuild record](PAPER_REBUILDS.md) for environment and interruption details. The [two-label check](BICOLOR_RESULTS.md) and the [neighbour checks](PIVOTFRAME_RESULTS.md) are separate predictions with separate failures.

### V. Requiring opposite answers at all four corners

Two training sets have opposite assignments of exceptional answers at 24 positions while all pairwise training counts remain identical. The same source identity has to retain its meaning across changes in its partner. See [design](FOURCORNERS.md), [failed joint prediction](FOURCORNERS_RESULTS.md), [shared explanation](SAMEORDER.md), [incomplete patterns](SAMEORDER_PARTIAL.md) and [separate verified calculation](SAMEORDER_RESULTS.md). The independent calculation extends the original order code without changing the recorded decisions or the definitions of the costs.

* Set V contains 123 sources, 13,503,207 bytes, at [Archive 407](https://github.com/Bosonoo/hybrid-circuit-ai/commit/a41675cdb0bb3b4b2cf633807e39e25c37425195). All 27 blocks of numerical inputs to the displays are checked, including support arrays. The 36 trajectories use distinct weights from the other sets.
* Export V as described in [the rebuild guide](PAPER_REBUILDS.md). Run the following commands inside NEW/V. The standard-library pass checks small proof examples and the saved display blocks. NumPy adds the decision and order computations. The final command adds model fitting and reconstruction of the original evidence and requires a new local trusted directory with more than 17 GiB free beyond its contents.

~~~text
python -I -B -S verify.py brief
python -I -B -S study/profile_tables.py
python -I -B verify.py check
python -I -B -u verify.py all WORK
~~~

The full and partial optimizations use the [insertion computation](SAMEORDER_PROFILE_CHECKS.md) and its separate records. The first solver has distinct budgets and output names. Rechecking the recorded calculations does not constitute an independent draw.

### X, Y, Z. Two intact sources, a common rival and a short contradiction

* X repeats the same experiment on **three new tables** J–L. A strict recovery requires all four corners to succeed in two paired models without borrowing the winning label from either intact source at any choice. See [the fresh test](FOURCORNERSR_RESULTS.md).
* Y determines which correct choices could win under any monotone combination of the two intact scores. See [the score comparison](SCOREPOOL_RESULTS.md). It depends on the existing V and X fits.
* Z asks how many distinct assignments suffice to refute a shared order after removing each completely successful occurrence. See [the controlled comparison](TWOMATCH_RESULTS.md) and [a later exhaustive check](TWOMATCH_CYCLES.md). Z reuses decisions. Treat X–Z as related analyses of one experiment.

| Set | Archive | Files | Bytes | Source inventory SHA-256 |
| --- | --- | ---: | ---: | --- |
| X | [413](https://github.com/Bosonoo/hybrid-circuit-ai/commit/444b147e6ca8d9b3bbe594444204e1be7f0a22b6) | 79 | 10,269,170 | `88aab911f1fcc4569940a7be4e842dd9c0de5e28babae37cdc811ec8d93291e2` |
| Y | [414](https://github.com/Bosonoo/hybrid-circuit-ai/commit/687e18eea2773c1edf41751ba115eeaff5b0af75) | 97 | 17,800,944 | `27697008856c63f1bce4813fe88a0fb6fa882be14f5b5f2638d6e1237c9d4817` |
| Z | [415](https://github.com/Bosonoo/hybrid-circuit-ai/commit/2faa283c62bc639b18ac4bf09b2fe47720042d3e) | 107 | 16,656,368 | `21ce72b52b70bde8e593a7b87b626b88203d675e42800694ef5b92341bd518f5` |

The [rebuild record](PAPER_REBUILDS.md) distinguishes exact reproduction of the tables from fresh optimization. Every source set retains the results under competing decisions, including failed predictions.

### W. Reading the evidence as one study

The [combined experiment and visual guide](PAPER_RECOMBINATION.md) starts at the question of whether a network can recover an exception it has learned. The same experiment tests generalization on questions governed by the unmodified rule. A high score on recovery can coexist with a near-zero score on new questions. Reproduce W by combining U, V, X, Y and Z. The graph argument and its small exhaustive checks are available [separately](TWOMATCH_LIMIT.md). The viewer requires no model or credentials.

| Purpose | Start here | What the comparison holds fixed |
| --- | --- | --- |
| Check a failed prediction | [V](FOURCORNERS_RESULTS.md) | Marginal counts in training |
| Examine recovery without intact answers | [X](FOURCORNERSR_RESULTS.md) and [Y](SCOREPOOL_RESULTS.md) | Both source states and each model's intact predictions |
| Test one explanation across several assignments | [Z](TWOMATCH_CYCLES.md) | The ranking, with each complete occurrence removed |
| Compare the same examples with two methods | [Supplement](MATCHWEIGHT_RESULTS.md) | The rectangle, assignment, paired fits and required subset of questions |

The last comparison is a retrospective analysis of G–L. See the [pre-count observations](MATCHWEIGHT.md) for the distinction between the anticipated complete-task implication and the later subset counts. Its [separate verification instructions](PAPER_REBUILDS.md#same-reminders-different-tests) use the repository directly. The supplemental files are outside the original 20 source sets. Do not combine the rows into an estimate of success on a fresh draw of training data.

### Retrieve an exact public evidence subset

[The material list](metrics/paper_materials_001.csv) maps sets A through I to 1,221 file memberships including the repository license, with 1,180 distinct blobs. Including the 89 memberships for revision M gives 1,310 memberships and 1,200 distinct blobs. The 142 source files in set N bring the totals to 1,452 memberships and 1,254 distinct blobs. With the 88 files in T there are 1,540 memberships and 1,339 distinct blobs. Set Q adds 195 files, for 1,735 memberships and 1,498 distinct blobs. Set P adds 483 files, for 2,218 memberships and 1,894 distinct blobs. Set S adds 207 files, for 2,425 memberships and 1,906 distinct blobs. Set O adds 66 files, for 2,491 memberships and 1,955 distinct blobs. With set U, the 126 additional memberships give 2,617 entries and 2,012 distinct blobs. With set V there are 2,740 memberships and 2,111 distinct blobs. Sets X, Y and Z bring the total to 3,023 memberships and 2,196 distinct blobs across 20 sets. G and H use a single source set GH. Each set has a fixed revision, expected file count and canonical manifest digest in [paper_materials.py](paper_materials.py). All paths are relative to the V2 directory except LICENSE, which comes from the repository root at that revision. Analysis code, tests and measured inputs are included. This index excludes drafts, typesetting files, weights, private raw observations and transient fit outputs.

In a full clone with the revisions listed in the manifest, from this directory, use Python 3.13 with Git on the path. The first command checks every source object without exporting files. The second shows how to recreate set I. Replace NEW with an unused folder outside the repository, under an existing trusted parent. Choose all instead of I for all sets. Use original Git bytes, including LF endings.

```text
python -I -B paper_materials.py all
python -I -B paper_materials.py I --export NEW
```

Each chosen set gets a study folder and a source_manifest.json. A missing historical blob, a digest discrepancy or an existing destination is an error. An interrupted export is incomplete. No model is fetched or executed by this step. From NEW/I/study, check the exact small-alphabet proof and the three-date construction, for example with

```text
python -I -B twowire_confirm.py
python -I -B planewire_check.py
python -I -B planewire_check.py --reverse
```

The first command reconstructs constraints for 202 roots, 12,224 nodes and 8,639 contradictory leaves. It does not import the branch-search code. The other two commands independently run the same ordered histories under different orders of enumeration. For a full reproduction, follow each set's linked protocols. The [noise exhibit reducer](markwire_exhibits.py) rebuilds the 22 data tables and five numerical series. The [ranking reducer](wakewire_exhibits.py) and [smooth reducer](smoothwire_exhibits.py) distinguish averages, worst cases and a finite tolerance for a neural winner. The study documentation also describes stopping rules and checks that reproduce earlier errors. Public files can support an aggregate recount even where a private starting state is unavailable.

### The companion results remain separate

The 52M studies that overlapped these analyses did not supply new gates passed by an integrated companion. The start-one [BARTER](BARTER.md) free tests, [GIFTWRAP](GIFTWRAP.md) wording contrasts, [AMMETER](AMMETER.md) first-piece scores and [TELLER](TELLER.md) relay substitutions localize different failures. The [tutor comparison](TUTORBENCH.md) retained the original 8/32 and 10/32 totals under its restricted learning budget. [Selective memory timing](retime_probe.md) failed both phases on both available starts. Their public tables permit independent recounts. These experiments should not be confused with the smaller, synthetic and reproducible networks in B, G and H.

### Reproduction and scope

From this directory use LF line endings, a compatible interpreter, single-threaded numerical libraries and assertions enabled. Each study page records controls, exact inputs and commands. To check the sharp bounds first run `python -I -B tiltsum.py` and `python -I -B tiltrank.py`, then repeat in separate processes with `--reverse`. For the earlier parts see [TILTCUT](TILTCUT.md), [deletion and matroid bases](TILTSHADOW.md), [projection defect](TILTSPLIT.md), [the uniform two-word case](TILTPAIR.md) and [the transition on pairs](TILTEDGE.md). The proof of the worst-case result for uniform subsets uses conditional deletion in two directions. A triangle's advantage concerns the additional restriction that at least two outcomes qualify. The first finite checks do not prove a general inequality. Keep the dependent-law examples in [TILTRANK](TILTRANK.md) and the failed simplified inequality in [TILTSCALE](TILTSCALE.md).

Public replays with isolated copies of the inputs confirmed all 19 numerical tables for A, eight for C, 19 for D and nine for E. A also reproduced six freshly trained readers. The 15 historical fits used in B were refitted on CPU and checked at 255 saved points. Their public test invokes the same deterministic program, so exact recovery is a reproducibility check. It does not provide 15 additional independent seeds. The separate 36-fit design, its ten-update checkpoint checks and two assessment orders are recorded in [FACTORTABLE](FACTORTABLE_RESULTS.md). The 36 fits were retrained in a separate directory using the Archive 240 study code, then their audits were repeated with Archive 244. The extra optimization controls have separate reconstructions. Exact reproduction on the reference stack does not guarantee identical floating-point results elsewhere.

## What does the timing of a memory read buy?

For the latest reader mathematics, begin with [COATTAIN](COATTAIN.md) for the sharp ratio at a fixed row count, the explicit construction, exact equality test and rational results. [POLYWRITE](POLYWRITE.md) derives the reduction to a common incoming word and the directed audit. [WORDCOVER](WORDCOVER.md) classifies finite dictionaries with unused rivals. The sharp ratio over arbitrary categorical banks can be infinite even for the studied words. The largest measured ratio on the six open readers was only 1.4092. The [exact table](metrics/coattain_summary_001.csv) confirms 1,638 equalities and 53 strict gains among 1,691 admitted decisions. Two gains reached .01, both on one generated spelling.

[SPELLRANGE](SPELLRANGE.md) reverses the problem, maximizing the gain over all incoming spelling dictionaries with each trained bank fixed. A positive difference is impossible for 1,211 of 1,691 eligible targets. [COUNTERNAMES](COUNTERNAMES.md) tests held names crossed with other interruptions. Keep that follow-up separate from the original assignment.

On four additional interruptions, [COUNTERNAMES](COUNTERNAMES.md#results-and-replay) found seven threshold gains of at least .01 among 6,764 eligible repeated branches. With independent reads at each site, 5,249 of 5,289 strict losses were still excluded. The two fresh traversals agreed. [SOURCEHULL](SOURCEHULL.md#results-and-replay) fixes both texts. Of 144 input pairs, 116 impose a finite ratio and 28 allow arbitrarily large ratios. The six actual readers attained at most 1.02564 on the latter inputs. See [all article tables and plot values](reader_exhibits.py).

[BUDGETREAD](BUDGETREAD.md#results-and-replay) adds a floor on initial readability. With margin at least 1/4, 140 of 144 word-set pairs admit simultaneous thresholds 1/5 precommitted and 1/3 adaptive. [ROWBUDGET](ROWBUDGET.md) gives a solver-free verification of which pairs can attain this separation. Two rows suffice for 137 and three are necessary on three more. The target and both word sets are known when constructing these examples. They do not measure trained performance.

Additional tests use the same environments. To replay from the public records only, in this directory run

```text
python -I -B test_polywrite.py
python -I -B polywrite_grade.py
python -I -B test_coattain.py
python -I -B coattain_grade.py
python -I -B test_wordcover.py
python -I -B wordcover.py
python -I -B test_heavyrows.py
python -I -B heavyrows.py
python -I -B heavyrows_sparse.py
python -I -B spellrange_grade.py
python -I -B counternames_grade.py
python -I -B sourcehull_study.py
python -I -B budgetread_study.py
python -I -B rowbudget_proof.py
python -I -B reader_exhibits.py
```

For a full check of the weights perform the reader rebuild below and follow the reproduction sections in the individual method reports, including [HEAVYROWS](HEAVYROWS.md). In all timing comparisons a recovered string here means mathematical feasibility under an unrestricted convex read. The learned network may still choose the wrong read or action. Independent cells, model inputs and intermediate checkpoint files are outside this distribution.

### Can intermediate thresholds do better?

[LOSSPACK](LOSSPACK.md) solves 139 of 144 continuous maxima at margin floor 1/4, and all 144 at floor 1/2. [GAPCURVE](GAPCURVE.md) resolves the five remaining cases with exact interval certificates. Only five at the lower floor improve beyond both old levels. The prediction of at least twelve failed. The sharp one-position advantage under a categorical read is 3/20. With two linked positions, a gain arbitrarily close to one half is possible.

### Could the advantage survive without helpful letters?

[ALLRIVAL](ALLRIVAL.md) removes every interfering word that preserves even one target symbol. Its [upper bound and construction](ALLRIVAL_PROOF.md) give exact maxima on all 138 nonempty restricted dictionaries when the old bank is allowed to vary. [SAMEFLOOR](SAMEFLOOR.md) compares the six open fits at their own initial margins. Even though 1,443 decisions had positive ceilings, the actual banks had a positive difference in 24, reaching a tenth of the limit in five. This is a comparison of optimal reads allowed by their banks. It gives no credit for an autonomous answer.

The [exhibit checker](reader_exhibits.py) regenerates the numerical tables from public files. The first isolated package check after adding SAMEFLOOR stopped at a missing local module on the search path. The script now resolves siblings from its own directory under isolated Python. Both local interpreters matched every table cell and 53 observations in the plot. No score changed. The high-precision constructions, replay details and failures are in the separate protocols linked above.

### How many rows buy the full advantage?

[ROWSLICE](ROWSLICE.md) fixes the whole dictionary. With three or more selectable marks, meeting the earlier high-level class ceiling requires disjoint blocks at distinct positions. It takes only one row per mark. A one-composition family exhibits an exponential cost in length even though its slots have just two rivals. The [containment and entropy proof](ROWSLICE_PROOF.md) distinguishes the number of rows from the bits in one row index. Exact tests covered 447 dictionary orbits, 24 diagonal constructions and 12 interval checks. The older trained-reader counts remain separate.

## How much did the memory have to change?

[READCONE](READCONE.md) regrades [FOOTHOLD](FOOTHOLD.md) from its per-probe margin intervals, answer flags and cross-reads. The three large fits share 96 histories and 288 answer probes. 181, 274 and 285 went from strictly accessible after the account to strictly excluded after one distractor. Of the 245, 156 and 201 wrong answers after rephrasing, 229, 135 and 190 remained accessible. Delayed misses were accessible in 66/264, 13/285 and 2/288 cases. The small circuit's third start missed the rephrasing majority prediction. A query can recover only what this particular spelling reader permits. The original bank tensors and pretrained bodies remain private. Recounting public scores cannot recover those witnesses.

[ROWLOAD](ROWLOAD.md) asks what even a different query could recover, and how many rows must have taken a substantial write. For the three large fits, [the bound](metrics/rowload_bounds_001.csv) forces at least two row replacements above 25% in 53, 92 and 96 histories out of 96. This is a conditional lower bound. The [six new reader fits](metrics/rowload_open_001.csv) need no private inputs. The [measured row counts](metrics/rowload_calibration_001.csv) show how conservative this bound can be. It certified two or more in 354 of 576 repeated histories, though all 576 met that condition directly. Allowing a separate read per required letter and stop restored only 6 of 1,139 strict losses. On simultaneous fits all mechanistic thresholds held, contrary to the prediction that one or more would fall short. No fit passed a single delayed six-answer group jointly with the action criterion. These are isolated synthetic readers. They receive alphabetic word boundaries and symbol indicators and lack the learned visual and language parents.

## Can a memory exchange recover an arbitrary lookup?

[CROSSGRID](CROSSGRID.md) regrades [CROSSSEAT](CROSSSEAT.md) and supplies the exact donor complement for the two-layer split. The older ABBA test held the first layer fixed. All 27 new frozen checks verified the original state and the old symbolic choices. On randomly permuted training labels with weight decay, exchanging states recovered 94.36%, 85.42% and 84.20% of the practised labels even though the held rule scored only 3.92%, 4.56% and 6.25%. Mean agreement on the ordinarily wrong held cells was 56.38%, 52.35% and 52.39%. All three missed the 60% criterion. The overall negative-control prediction therefore failed. Correct results on both held corners of an unordered rectangle were 7,931, 7,961 and 7,727 of 7,969 for the three regularised true-rule fits. Rectangles reuse the same 529 cells. These counts do not represent independent training draws. See [checks](metrics/crossgrid_checks_001.csv), [controls](metrics/crossgrid_chance_001.csv) and the [new four-arm design](FACTORTABLE.md).

[BLOCKSWAP](BLOCKSWAP.md) compares each individual state block against the two-block exchange. [LABELDOOR](LABELDOOR.md) asks if even a hindsight lookup table can recover the same answers given the two natural decisions and one donor identity. [TRANSVERSAL](TRANSVERSAL.md) tests one shared set of 23 unsupervised donors for all 414 other targets, counting the full distribution over 10,039,823 feasible assignments across three tables. [The 36 fits and supplementary controls](FACTORTABLE_RESULTS.md) are complete. All nine decayed shuffled fits recovered at least 247/300 taught answers and at most 13/114 new cyclic answers for every feasible matching at 8,000.

## Public recount

Use an unmodified checkout with LF line endings, in this directory, with assertions enabled. Original public-only checks for the swap study require Python. The new checks also use NumPy. Tested on CPython 3.13.14, NumPy 2.5.5. The original FOOTHOLD test uses an import from the working directory.

```text
python -I -B readcone.py
python -I -B rowload.py
python -I -B rowload_grade.py
python -I -B test_grover_public.py
python -I -B test_crossseat_public.py
python -I -B crossgrid.py
python -B -m unittest test_foothold test_readcone test_rowload test_crossgrid
```

[Inputs and checks](readcone.py) verify the public source files, receipts, stage joins and all archived summary intervals. The [row count](rowload.py) uses rational arithmetic, the [independent verifier](rowload_proof.py) directed integer rounding. Blank cells are never treated as victories. In READCONE `p`, `u`, `n` mean positive, unresolved, negative. A pair such as `pn` means a transition from positive to negative. Fractions with suffix `ppm` are scaled by one million. A missing denominator is -1. In ROWLOAD the public trial endpoints are integer units of 1e-8 logits, after gain 12. In CROSSGRID `U` is always a held cell. `Vtrain` is its practised opposite, `Vheld` its held opposite. The exploratory and confirmatory training draws are separate.

## End-to-end public reader training

Use a trusted, empty scratch directory outside any Git checkout with at least 17 GiB free. Replace WORK by that same absolute path in each command. This separate process uses PyTorch on the CPU. The tested study used PyTorch 2.14.1+cu130 with CUDA disabled and tokenizers 0.23.3, the latter imported by a legacy dependency. No tokenizer model or corpus is loaded. Source, software and numerical differences across machines can change hashes. Compare the new per-start scores separately in that event. Training checksums include the source bytes. Use LF endings. The original environment without tokenizers stopped at import before any update.

```text
python -I -B readcone.py --deck
python -I -B rowload_fit.py WORK
python -I -B rowload_exam.py WORK
python -I -B rowload_exam.py WORK --reverse
python -I -B rowload_grade.py --from-run WORK
```

A fresh run uses 2,048 updates per fit with a 10-update restart from step 100. The trainer stores weights and optimizer state locally. The comparison excludes wall times. The reverse examination recomputes each per-probe certificate in reverse order. Public rows contain symbolic or numeric outcomes and hashes only.

## Recreating the missing opposite state

The original public [GROVER protocol](GROVER.md) generates every input and specifies the 15 old fits. Practice state and timing are private. To recreate the complement, the nine electrical arms suffice. Run from this directory with a separate trusted scratch directory WORK, Python 3.13.14 and PyTorch 2.14.1+cpu. Substitute 1, 2 and 3 for I and rc, raw and shuffled for ARM, crossing both. Use forward slashes for I/ARM. Training is substantial. For a public score-only reconstruction just run the recount above.

```text
python -I -B grover_run.py WORK fit I/ARM
python -I -B grover_run.py WORK check I/ARM
python -I -B crossgrid_replay.py WORK --refit
```

The reference replay checked the original serialized files as well as the model, optimizer, complete sampled trajectory and configuration digests. The `--refit` switch ignores serialization bytes that include timing, still requiring exact semantic hashes. It cannot establish bit-for-bit equivalence on unrelated platforms. A new fit differing from the original is a replication attempt and should be retained separately.
