# CASTON • can the current contacts carry a corrected association?

This is a numerical diagnostic of the mixing floor alongside [DAMASK](DAMASK.md). The owner prioritised instruction following and reasoning. If exact writes and exact requests already fail at the two-person load, blaming every miss on language or control would be premature. Conversely, good performance here only shows what supplied associations can do.

## Frozen design

Local, one CPU thread, no paid compute, no storage outside the project report and no training. Stop after one hour. No use of the sealed DAMASK histories. Use the existing alphabet, deterministic 64-value word addresses, 32-value spelling contacts, 6-piece limit including stop, 64 × 256 matrix and full 4,096-way spelling readout. Check against the library. The embedding features have no effect on these supplied writes. The 52M writer, learned pairing, silence, gate, address and policy are bypassed throughout. This grades no deployed model or comparison of learned architectures. A GRU has no matching preassigned matrix to intervene on here.

Generate 128 ordered worlds for each of three independent draws (1, 2 and 3), using Python random.Random(2001221 + 179 * draw) and independent full permutations of the three LOOM practice word pools in their existing order. Form new synthetic worlds. Compare the first 2, 4, 8 and 12 people with one distinct item and destination per person. These nested loads share words and trials. Each world contains exact item → person and person → place associations. Simultaneously write each association with strength one and clip to the existing rails, then branch the same matrix. Supply both which fact to update and whether a change is real. No new write on a hypothetical. Change the first person's place to the next unused place or transfer the first item to the second person. Keep the second item as an unaffected check. No movement of the second person. Test the existing addition, residual subtraction and no update on real changes. Read through the original query path with the right number of reads supplied. Swapping the first two initial item owners and blanking the matrix check history dependence. Do not supply an answer prefix, reduced vocabulary or a candidate list.

Score the complete first target spelling and stop for the holder and the inferred destination, and the inferred destination of the unaffected second item. Check these on the real and hypothetical branches together. Ties within 0.000001 lose. Count repairs and spoils against addition. Report the two change types separately. Also report the incorrect old destination persisting, damage to an initially correct unaffected answer and failures while using a supplied address for the direct destination read. It is possible to fail with one unit write and succeed with other learned strengths. This is a sufficient construction test, never a proof of impossibility.

## Prediction before measurement

At two people I expect at least 122/128 initially correct inferred places, and residual to deliver at least 116/128 paired complete outcomes for each change type, gain at least 26/128 over addition and lose no more than 3/128 initially correct unaffected destinations on each draw. The no-update condition cannot get both different place answers right. Expect at least one load of eight or twelve to fall below 116 in each draw. If the two-person numerical check passes, first investigate learned writes or language before enlarging the bank. Larger loads are a stress test. The same random contacts serve all draws and they are never independent training replicates.

## Result, 27 December

All three numerical draws matched both predictions. Each entry is the number of matched real and hypothetical pairs for which all six requested answers were correct including stop, out of 128. The same people recur across loads. The move and transfer columns share the initial state.

| People | Add, move | Residual, move | Add, transfer | Residual, transfer |
| --- | --- | --- | --- | --- |
| 2 | 15 / 18 / 17 | 128 / 128 / 128 | 34 / 41 / 32 | 128 / 128 / 128 |
| 4 | 21 / 20 / 24 | 127 / 127 / 127 | 19 / 24 / 22 | 127 / 127 / 128 |
| 8 | 17 / 22 / 19 | 112 / 117 / 110 | 12 / 13 / 10 | 109 / 118 / 112 |
| 12 | 16 / 12 / 17 | 81 / 75 / 81 | 12 / 9 / 8 | 81 / 73 / 81 |

The old add rule can make two destinations compete at one address. Removing the existing prediction before adding the new one repaired every two-person miss, without losing an unaffected answer in those trials. At twelve people the initial two-read destination was itself only 107, 100 and 111. Residual also damaged 6, 4 and 7 initially successful untouched answers after moves, and 7, 6 and 8 after transfers. Holding the old matrix gave no complete pair. With exactly two people, swapping the initial owners prevented all original inferred destination answers. A blank matrix never counted as evidence.

The examiner chose all deposits and queries, including the real-versus-hypothetical decision. The exact construction works at low load. It gives a reason to isolate learned selection and preservation first. It does not show the circuit can carry out those decisions by itself. Numerical work took 10.30, 10.22 and 9.93 CPU seconds of elapsed time per draw excluding setup, no paid resources.

### Replay

Use the existing CPU and tokenizer environment with the pinned INPUTS alphabet. The public recount only requires the Python standard library.

    python -I -B caston.py INPUTS
    python -I -B test_caston_public.py

[Paired flags](metrics/caston_items_001.csv) · [Counts and flips](metrics/caston_summary_001.csv) · [Decisions](metrics/caston_decision_001.csv) · [Source, input and trial digests](metrics/caston_runs_001.csv). Each four-bit flag uses 1 for the holder, 2 for the inferred destination, 4 for the other item's inferred destination and 8 for the separate direct diagnostic. The two branches use the same original matrix. A hypothetical with supplied no-write shares its exact results with the original. Control flags use the original goals. Add, residual and hold are scored on the new goals. A stale output is a complete match to the former destination.
