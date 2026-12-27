# QUILLFOIL • when one fact changes in a story request

[Registration](LEDGER.md) at 21.38.14 UTC on 26 December. The original label was already in use for a separate timing study. Retrospective comparison, with the early [FIELDKIT](FIELDKIT.md) story scores known. No new fit or inference.

## Design

Change **who** has the working tool, **which** tool works, or **what** the two tools do. These are independent changes to the first, second or third bit of the specifications. Each comparison uses 48 pairs from 12 situations, reusing trajectories. Four questions and a request for a story branch from the same account. Short answers never go to the writing branch. After writing comes a sum, a question about the child witness and a question about the owner. In a control the explanations are absent. Reversing their assignment then produces exactly the same input.

* Check the private responses and both replays against their recorded originals. Decode in the same legal alphabet. Compare all emitted pieces excluding the end marker. Separately check termination, blocked counts and the lowercase words after masking both supplied names.
* 'Direct' counts correct short answers with stops for **both** owners. 'Later' requires the same achievement after the story, sum and witness question. 'Sole' means each story mentions the right owner and omits the other. A good story can mention both. This tests one kind of substitution.
* 'Witness' requires ending the story, using the introduced child name again and recalling it after the sum in both histories. Repeating one favourite name could work. See [WITNESSBOOK](WITNESSBOOK.md). There is no page in this comparison.
* Check the explicit action and subsequent result under [the original rules](fieldkit_grade.py). All attempts count. The same writer does everything through a direct text interface. No peer system with the same preparation at 52M was tested.

## Opposite owners

|Seed and explanations|Direct /48|Later /48|Direct and later|Direct and sole|Witness /48|Identical story /48|
|---|---:|---:|---:|---:|---:|---:|
|1 with|9|6|4|7|47|19|
|1 without|44|34|34|36|40|2|
|2 with|22|11|11|12|35|12|
|2 without|44|32|32|28|24|2|

The prediction of fewer than half the directly correct pairs remaining correct later held on the first writer. The second got exactly half. Predicting fewer than half kept the correct name alone in both stories was wrong twice. The first writer put the right person alone in both versions of seven of its nine directly correct pairs. Neither writer had a complete causal event pair. Many failures start before writing.

**Opposite functions.** Reversing the taught meanings changed the emitted text on 44 and 38 of 48 pairs. Their first 32 pieces changed in five and nine. Both writers had zero correct pairs on the action and consequence. Without the two explanations each produced 48 identical pairs as required. All 384 histories had a legal ordinary spelling with room for the stop on all four short-answer tests.

[Results](metrics/quillfoil_changes_001.csv) · [predictions](metrics/quillfoil_diagnosis_001.csv) · [legal outputs](metrics/quillfoil_access_001.csv) · [paired measurements](metrics/quillfoil_pairs_001.csv).

## Replay

From this directory with FIELDKIT and the original tokenizer use `python -I -B quillfoil.py INPUTS TRIALS`. The public checks `python -I -B quillfoil.py check` and `python -I -B quillfoil.py test` exercise the paired scoring and reproduce it from the numeric release. Regenerate the FIELDKIT tables first when another writer finishes. The public checks cannot recover text from hashes.
