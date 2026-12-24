# LEAFTURN • a masked reading of interrupted stories

Registered 2026-12-24 06:09:01 UTC. One language-model reader who already knows the aggregate scores. No human panel or independent research group. The reader sees the actual synthetic situation and generated story, with the experiment and seed hidden until votes for **all** drafts are recorded. This is a retrospective diagnostic. The [BRAIDR](BRAIDR.md) correction produced nine event repairs and eight regressions, with no useful aggregate improvement. It could still affect the quality of the writing.

## Sample and safeguards

* Same 52M base family, three independent writer fits. [WRITELINK](WRITELINK.md) linked, [BRAID](BRAID.md) twice, BRAIDR twice. No retraining, new random generations, external services or payments. Six fixed return cases of 48 per fit. Use common scene indices 1, 5 and 10, at directions 0 and 1 for the first and last, 2 and 3 for the middle. Each pair switches which device works while keeping its owner. This gives 54 short stories. Cases repeat across versions and seeds and are not statistically independent.
* Use original freely generated return drafts after an occupation question and a greeting. Check closed-loop and independent replay receipts, token and script hashes. During review show the relevant supplied account and request followed by the complete model-written story, including every error. Shuffle individually within each question across versions and seeds with a private permutation. Seal its hash first. Score identical drafts on one question identically. Retain every position. Store only ratings, indices, hashes and counts publicly. Text, secret permutation until unmasking, and numerical states stay local.
* Use [READERSHIP](READERSHIP.md)'s six dimensions from 0 through 2. Readability, fidelity to the requested worker, functioning device and purpose, continuity within the story and prompt, cause and effect, earned ending, and concrete distinctive detail. Give 0 for absence or serious failure, 1 for partial/mixed and 2 for clear success. Mark contradictions, obvious loops and truncation separately. Repeated names can be coherent. Merely mentioning the proper noun does not establish success. Do not infer originality from absence of an exact training sentence match.
* Compare BRAID with linked, BRAIDR with linked and with BRAID, by individual case, then by direction pair. Carry the earlier threshold of four strict wins and a twelve-point total advantage per six, at least three more causal points and no fall on any other dimension **on each seed**. Also require no extra contradictory cases. Report ties, paired fidelity and exact matching with practice. No promotion from this small test. I expect occasional improvements or more coherent text with the wrong actor, and no robust prose gain across three seeds from either change. A long freely invented plot and an open conversation remain separate tests.

## Reading result • 24 December UTC

The 54 masked readings covered 48 distinct drafts. Each component was scored before revealing the order. Scores below are out of 72 per fit. Totals are out of 216 per method. This is one informed AI reader with a subjective rubric. Compare within request. It is not a blinded human evaluation.

| Writer | First | Second | Third | Total | Full fidelity / 18 | Assigned conflicts / 18 | Obvious loops / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier linked | 51 | 45 | 45 | 141 | 1 | 15 | 2 |
| BRAID two passes | 48 | 52 | 53 | 153 | 1 | 15 | 0 |
| BRAIDR adjusted read | 52 | 43 | 53 | 148 | 1 | 16 | 1 |

No method got both sides of any of its nine pairs fully faithful. No comparison passed the predeclared threshold on even one fit. The two-pass branch beat the earlier version on 7 individual readings, tied on 5 and lost on 6. The adjusted read beat two passes on 5, tied on 8, lost on 5. Endings often worked locally. In one situation the flood took a child's shoe early on. The closing observation returned to that detail after the child was safe. A different story introduced a hazard for a vehicle and ended with the safety of children whose connection to the vehicle was never established. Several versions gave the device to another worker with no handover. The difference between reading smoothly and respecting the setup is real.

A conflict flag includes using an assigned device under another occupation with no stated transfer. That is a strong convention. Some readers might supply the missing exchange themselves. The same mistake can cost fidelity and continuity. A repeated vivid ending can earn local credit on detail and still be unoriginal. There was no truncation in this sample. Do not interpret the totals as percentages of human ability. In particular, short passages on three situations cannot establish improvement on a long novel.

## Full deck • exploratory recount after reading

Across all 48 interrupted cases per fit, pair the two directions differing only in which device works, leaving the two holders unchanged. Twenty-four pairs per fit. The matched cases and labels recur across methods and seeds. Score only if each side meets the older automatic check on the same feature. This is a different criterion from awarding two points during the reading.

| Method | Both tools / 24 | Both workers / 24 | Both events / 24 | Practice sentence matches |
|---|---|---|---|---|
| Linked | 17 / 16 / 22 | 3 / 0 / 0 | 0 / 0 / 0 | 1037 of 1245 |
| BRAID | 20 / 21 / 21 | 3 / 1 / 0 | 2 / 0 / 0 | 1029 of 1224 |
| BRAIDR | 18 / 20 / 19 | 3 / 2 / 0 | 3 / 1 / 0 | 1026 of 1244 |

The two-pass authors often changed the device correctly across the opposite accounts, yet usually missed the corresponding person. Earlier unrelated job answers can also be correct without controlling who acts in the story. This motivates a causal examination of the relation at the moment of choosing the actor. It does not prove whether that selection failed at encoding, access or output.

For private repeats use `python -I -B leafturn_blind.py ROOT seal` then `show k` for k from 0 to 5. Record six grades and two flags in presentation order for each of the nine texts with `votes k "..."`. A new order is a separate reading and cannot reproduce the signed ratings automatically. To recheck published grades with no private texts run `python -I -B test_leafturn_public.py --public`. A local rebuild uses the sealed private records via `python -I -B leafturn_scores.py`. The public audit reconstructs the permutation, original order hash, grade hashes and the joins to the original story fingerprints.
