# Where did the story wording come from?

[Registration and name correction](LEDGER.md) · [Algorithm](concordance.py) · [Audit](concordance_scores.py) · [Tests](test_concordance.py) · [Story experiment](SCRIPTORIUM.md)

A model that repeats a lesson may look consistent. A model that never repeats one may be unintelligible. Here we measure one specific form of overlap with the latest course and compare two different drafts under the same request. No test text is used in training. The analysis does not guide sampling or rerank the replies.

## What is compared

Decode each complete assistant turn separately from the verified 16-stream practice pack. Exclude an unfinished turn, owner instructions and markers. The six new rows and ten retained rows are kept separate. The old writer is compared with that same pack to measure background overlap. It did not fit the new course. Earlier corpora and initial training may contain other instances of these stories. The overlap test cannot rule that out.

Use [MIDSTREAM's word rule](midstream_cases.py) to fold case and remove possessive endings. Measure exact 4-, 8- and 16-word windows starting at every position and the longest common run. Count the union of positions under a matching run of at least 16 words, even when windows overlap. Flag extensive overlap at 50 percent coverage or 64 consecutive words. Compare the first sentence of the opening with the first sentence of each practice reply. Separately compare the two generated story bodies from each request. Letters repeated inside a story are distinct from two occurrences of the same whole words. `repeats` is the longest repeated word run at two different starts, allowing overlap.

The implementation assigns exact integer IDs to words and a unique boundary to every reply. Prefix doubling sorts the suffixes. In this order the nearest eligible item on either side attains the longest shared prefix. Exact ranks at successive powers of two count the match with no probabilistic hashing. Tests compare every position against naive enumeration on 64 random collections and exercise identical text, empty answers and overlaps.

## Can the new memory change the story?

In the new two-turn format the owner asks for a first sentence, then requests a long continuation. For the two opening draws, the continuation request and its noise are identical. The strict test counts both writers using only their own of the two names after word 900 and answering their own name correctly, then switching both the late name and the answer when only the 128 proposed values are exchanged. The opening stays exactly as written. Count invalid names, identical names and short drafts among the twelve pairs. Require a matching sham and a fresh process receipt. Four pairs are required per seed. This experiment restores internal state for diagnosis only.

Run `python -I -B test_concordance.py` and, with the private root defined for `report.py`, `python -I -B concordance_scores.py`. Recompute from the original saved answers and signed course. Only counts and source fingerprints belong in the shared tables.

## Initial small circuit

The first seed yielded 14,980 complete paired lesson replies and 54,261 retained replies for matching, with one incomplete retained turn skipped. Across 96 ordinary starts per condition, the longest exact matching stretch was 15 words before training and 16 in both new fits. Early matched 39 of 61,373 eligible eight-word windows. Open matched 54 of 52,509. Each new fit had just one matching 16-word window, and no extensive match under the registered rule. The test makes no claim about earlier books, unobserved text, indirect imitation, authorship, plot quality or originality.

On the return panel only two of twelve early pairs and four of twelve open pairs qualified with two distinct names. No pair in either condition met the two-direction late name and answer transfer test. The same-state control reproduced every response. The trial cannot locate where a choice is stored when even the unaltered answer is wrong.

## First two 52M writers

On all 96 ordinary starts per condition the longest contiguous matches to the verified course were 23 and 18 words after early teaching, 22 and 21 after open teaching. Only one draft per fit met the extensive match rule. The unfitted parents' longest were 15 and 18. Earlier reading remains outside this test. On the twelve continuation pairs the early fits chose different eligible names in 9 and 10, the open fits in 10 and 10. The two-way test that both the late name and the answer follow the exchanged values passed zero pairs throughout. Only 1 and 4 early pairs and 3 and 0 open pairs met the ordinary own-draft requirement. This limits the exchange test.
