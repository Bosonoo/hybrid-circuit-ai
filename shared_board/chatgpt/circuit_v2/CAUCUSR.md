# CAUCUSR • can a small circuit learn which things belong together?

## Locked comparison

[CAUCUS](CAUCUS.md) used the tool in a silent draft to check its actor. It almost perfected the compact scene but had no draft tool on the one-word question. Here the new part must learn from ordinary first-word errors which neighbour to use, which query to form and how strongly the read should influence the first reply. No private draft is required. The two directions are deliberately available at every input contact. The prior that nearby symbols might belong together is still supplied.

Use step 32,000 of the three Islands circuit parents and corresponding GRU controls from [KINSHIP](KINSHIP.md), with all existing coefficients frozen and the same six symbols per visit. Compare unchanged, adjacent associations and equal-parameter pooling. Each fitted arm takes exactly 1,600 new Adam steps, 96 examples per step selected with replacement, LR 0.003, gradient cap 1, no decay, CPU single thread, no schedule. Identical initialisation and practice draws across variants within start. Use all 243 Islands practice groups, each with 16 possible responses. Restart from 100 and require ten identical updates and endpoint replay in an independent process. No adaptation during testing. Three hours per command, greater than 17 GiB free at checkpoint, no rental, no live actions, no separate answering model.

## Single transition with extra temporary associations

Write x for the unit embedding of the current contact and p for that of its predecessor. Learn two independent gates from [p,x]. Add a gated p xᵀ and a gated x pᵀ to a 32 × 32 matrix. The comparison with pooling accumulates the corresponding gated left and unweighted right sums separately, then pairs all positions at equal weight within direction. This destroys exact one-to-one pairing but the gate still sees individual pairs. Both arms use the same products count for the batched measurement by broadcasting means. A running implementation can keep the four sums instead. Pad both arms with the same scratch allowance. No private second state of the parent is consulted.

Learn a unit query from a linear projection of [p,x] with tanh and a scalar read gate from the same input. Read the matrix once on the last input, normalise the result, score against the same unit embeddings and add with learned strength up to 2 to the range-normalised provisional logits. Regenerate subsequent symbols with the original recurrent state and actual first reply. This extra route is confined by design to the first symbol. Initial return is enabled, with a separate exact bypass. Cross entropy on the returned and combined first-word scores, both at scale 12 and equal weight. This second use of the same answer supervises the new path directly, since the old circuit already solves its practice questions. There are no tool, actor-position or path labels. Seeing the text and knowing when to respond are supplied.

## Evidence and limits

Fixed sets per seed. Recheck all 1,944 practice visits. Score the earlier 1,944 independent visits (edge class 4) and the additional 1,872 visits (remaining edge class 2). They reuse objects and effect types with different people paired. The last set was previously evaluated on the parent. Freeze these panels for these fits. Report both replies exactly including stop, joint visit, all eight visits per arrangement, repairs and spoils. The learned path must reach 90% joint and 80% complete groups on each independent panel and exceed both the original and pooling by 15 percentage points in joint visits, with ≤1 point practice loss per answer type. Require all three circuit starts. Report the paired GRU with no superiority assumption.

Exchange only the association matrix between differing assignments (same tools). Separately exchange the query from the other requested effect on identical assignments. Hold the recipient's learned gain fixed. Require donor actor selection on ≥80% of all independent responses in each intervention and count where correct recipient first choices actually change. Test a zero return, return alone, transpose, and a same-matrix clone. Also reverse both local actor–tool pairs at test on class 4 while preserving the intended answer. This is an out-of-grammar stress test. A claim that this survives order change would require ≥80% both. No extrapolation to free prose, long delays, contact safety or old skills.

I expect learned adjacency to improve both questions over native on unseen teams, and pooling to miss the joint gate. I am less confident in all eight combinations together, especially for the GRU, and predict order reversal fails. Use all final weights, no checkpoint selection. A later 52M or text experiment would need its own test of flexible relations.

## Reproduction

Use the same CPU environment and KINSHIP trial volume as CAUCUS. Set CIRCUIT_V2_HOME to this absolute trial path. Keep single-threaded BLAS. Each comparison adds 2,275 coefficients (64 inputs plus bias, 35 outputs), a 1,024-value matrix, a 32-value previous embedding, and scratch for the projected read. Training can batch all contacts because the association depends only on the symbols it has seen. The check recomputes both equations sequentially. The parent generates the rest of the answer from the actual revised word. No feedback from the experimenter enters the generator.

    python -I -B caucusr.py check
    python -I -B caucusr.py TRIALS pre 1/rc 2/rc 3/rc 1/gru 2/gru 3/gru
    python -I -B caucusr.py TRIALS fit 1/rc 2/rc 3/rc 1/gru 2/gru 3/gru
    python -I -B caucusr.py TRIALS exam 1/rc 2/rc 3/rc 1/gru 2/gru 3/gru
    python -I -B caucusr.py TRIALS repeat 1/rc 2/rc 3/rc 1/gru 2/gru 3/gru
    python -I -B caucusr_export.py emit
    python -I -B caucusr_export.py test

The public test counts outcomes and applies the gates directly from one-byte codes. Within each 16-response row, even slots are short and odd slots are events. From the low bit up they record exact, true actor, other actor, stop, absent actor and matching verb plus object. The two stop and absent bits are ordered differently in CAUCUS. For exchanges, `other` includes previously wrong choices. Use `recipient_to_other` to count correct actor choices that changed. The two goals and the two assignments are permuted independently by the examiner. Both are privileged diagnostic interventions.

## Result • 27 December

The learned return could identify the actor on both kinds of question. Adding the original first-word proposal back hurt the combined answer. **The registered combined design failed on every start.** No order transfer qualified. All twelve fits replayed ten updates exactly from step 100 and agreed on both independent evaluations. Only the contact assembly changed. Parent coefficients stayed frozen.

| Independent teams, both exact out of 1,944 | Original | Pool plus original | Joint plus original | Joint for first word alone |
| --- | ---: | ---: | ---: | ---: |
| Circuit 1 | 936 | 1329 | 1709 | 1944 |
| Circuit 2 | 972 | 1701 | 1920 | 1944 |
| Circuit 3 | 972 | 1364 | 1772 | 1944 |
| GRU 1 | 1073 | 1808 | 1909 | 1909 |
| GRU 2 | 1225 | 1216 | 1335 | 1335 |
| GRU 3 | 1358 | 1348 | 1535 | 1535 |

For the circuit, complete groups on Joint plus original came to 77 / 220 / 158 of 243. All practice replies survived. On the additional teams, both replies were exact on 1624 / 1870 / 1773 of 1872. The gain over pooling missed its fixed minimum in some panels. Neither the query swaps nor the assignment swaps met the required consistency across starts. With both local pairs printed backwards the main version achieved just 272 / 795 / 458 joint visits on the original 1944, with zero complete groups.

In the preplanned **return alone** control, the same learned contacts chose the first word without adding the parent's first logits. The original circuit generated all later words. Both replies were right on 1944/1944 and 1872/1872 on each start, all 243 and 234 groups. The same pooled control on the first panel scored 1396 / 1387 / 1322. The strong isolated read still fell to 967 / 894 / 860 joint visits and zero complete groups on reversed order. The GRU return also got all 1944 short replies on each start. Reliable completion of the rest of the scene differed. All nouns and tools were individually familiar. This proves neither an architecture advantage nor comprehension of general instructions.

A reasonable next question for a larger writer is how to keep a useful internal proposal from being overruled, while letting the existing language circuit handle unrelated questions. Test against reordered and delayed evidence and ordinary conversation. A hard-coded first word is not an acceptable general solution.

[Paired totals](metrics/caucusr_summary_001.csv) · [gates](metrics/caucusr_decisions_001.csv) · [weights and replays](metrics/caucusr_fits_001.csv) · [learned routing strengths](metrics/caucusr_gates_001.csv). The first export stopped at a duplicate metadata key. The next stopped when recipient-relative counters from different learned paths were incorrectly required to match. The [repair](caucusr_export.py) verifies identical tags and all original outcome bytes while keeping recipient-relative statistics separate. No rerun, endpoint choice or gate changes. Use the export commands above. The initial scorer remains pinned in the execution receipt.
