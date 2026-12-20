# Can one lesson teach the model which fact to change?

Suppose a person is called Nela, works as a baker and carries a key. A new job should leave both Nela and the key alone. Discussing a new job should leave all three facts alone. [WEFT and WEFTR](WEFT.md) told the circuit which words to keep in some conditions. TAPESTRY adds a relationship between those words during practice. Which older word should change? Which earlier role will the next question refer to?

## What the training target adds

Keep the [same transition](weft_cell.py) with four possible places to write. At the end of each message each row can select a position or keep its previous contents. Four messages give 16 such choices. The question makes a seventeenth choice of where to read. The [course](tapestry_cases.py) marks the word positions and the role, including **no write** on discussion or imagination. These are considerable extra labels. The [trainer](tapestry_train.py) checks them after the model makes its decisions.

* In **shown** and **paired**, the first three rows are assigned to person, job and item respectively for this loss. The remaining row should hold. This is a deliberately strong hint.
* In **single** and **settle**, there are 24 ways to assign the three roles to four rows. Each placement gets a score equal to the sum of its 17 log probabilities from one pass. Minimise minus the log of the sum of the probabilities of the 24 alternatives. The alternatives are disjoint because the three original word positions differ. The activity and gradients choose the association. Nobody supplies the best answer to the model.
* Both compute all placements. Divide the resulting loss by 17, average over eight factual examples and weight it by .50. Replace the previous extra word loss. Retain the spelling and stop, read activation and idle losses. Four idle messages per update get no extra assignment loss.
* **settle** and **paired** have the earlier four rounds of lateral competition before writing. The other two evaluate the same calculation with zero feedback strength. Nothing prescribes which row to use at test time. No lists of answers or stored conversation are offered at inference.

The older circuits and their native memory are frozen as in WEFTR. The additional bank has 6,144 mutable numbers, the entire addition has 18,727 state values and 50,889 trainable coefficients. The large SPINDLE bare circuit has no equally large GRU control. BRIEF and the residual GRU are the matched small comparison. Three seeds. Each sees the same WEFTR activity, 9,600 factual examples and 4,800 idle examples, with AdamW for 1,200 updates, .002 peak, 80 warm up, .02 decay and clip 1. Each fit replay checks updates 101–110 from its own checkpoint. [Unit tests](test_tapestry.py) check the exact probability calculation and permutation symmetry.

## Before seeing the scores

See the [register](LEDGER.md) for the predictions and thresholds. Score the original and WEFTR unfamiliar questions as development sets. The new rotation test uses 16 previously unused groups of lowercase spellings. Each takes three different assignments of the same words to person, occupation and item. Each assignment has four branches. The 192 answers share only 16 vocabularies. Keep all four answers together to score a history. No new rendering or typing is tested.

Require at least 40 of 48 correct on each branch, 32 of 48 complete and ten more complete than erasing the new bank on each test. Also check immediate and interrupted free reply, reset, earlier skills and an unfinished story. Retention matters even if most of the new answers work. For an effect of the new supervision require eight more complete histories than the corresponding WEFTR condition on both common panels and retention on every seed. The two direct comparisons of teaching and competition require five extra complete histories each time and retention. Comparing with WEFTR changes both the labels and loss. Rotations were reserved before fitting. They cannot establish a relative improvement over a model that never took that exam.

## Replay

Use the local research environment, private WEFTR course and SPINDLE parents from the [preceding study](WEFT.md). Keep the data root outside the checkout. Run the [evaluator](tapestry_run.py) to completion for each fitted arm, then [recount](tapestry_scores.py). The CPU default is available for the training program. The experiment uses the local CUDA device and its temperature limit. A stopped fit can use `--resume` with the same configuration.

```powershell
python -B -m unittest test_tapestry
python -I -B tapestry_cases.py $h
foreach ($family in "balladlarge","briefbase","equalres") {
    foreach ($seed in 1,2,3) {
        python -I -B tapestry_train.py $h $family $seed --device cuda
        foreach ($kind in "shown","single","paired","settle") {
            python -I -B tapestry_run.py $h $family $seed $kind
        }
    }
}
python -I -B tapestry_scores.py
```

Receipts store training and test hashes, scores and the earlier checks. A course, settings file, partial fit or evaluation with missing branches is not a pass. Checkpoints and generated passages remain private.

## What changed in the new questions?

INTERLINE holds all model parameters fixed. It tests the already selected `shown` arm on eight combinations, using the same three seeds of each model. A second deck contains different words **and** different language. A low score there cannot establish that an unfamiliar name was the problem. Even the first evaluation uses values excluded from this course. Earlier pretraining is a separate matter.

[Reconstruct the examples](interline_cases.py) using the existing two decks. The 48 groups have the same roles, the same order of four interventions, and the same question targets by role. Hold the original forms and timing fixed, substitute the entire vocabulary from the second deck, then try each component individually with the original values. The four other substitutions are the initial sentence form, correction or discussion wording, final question, and intervening filler with its placement. A final hybrid combines all four language changes with the original values. The endpoints are the exact original and exact second exam. Four tests check these identities and the construction. Frozen receipt `9255031851c54d87cd371212854709e86938d2ebb29f9b29a6d3293617b17f46`.

The [replay](interline_run.py) first generates each answer unaided. The [examiner](interline_scores.py) then has access to the training assignment, and can see all four rows of the bank. For each stored position compute the most correlated of all 4,096 code patterns and stop at the first end contact. An incomplete or invalid sequence fails. Score the spelled word the same way as a response. When the answer fails, inspect the row taught to carry that role. If the word is missing, mark that first. If the word is still there but the wrong row dominates or the correct contact stays below .65, mark a read failure. The remaining errors are labelled speech failures. Record the presence of the word in a different row as a separate diagnostic. None of this changes a proposed word or selects an action.

Compare 40/48 per branch and 32 complete groups as before. To identify a wording effect, require at least eight groups lost and at least five more than changing just the values, for all three seeds. To attribute the change to a single stage, require more than half of the increase in individual misses at that stage for every seed. Categories are operational. A successful answer does not show how it was produced. The first and second decks are reused diagnostic controls. Every actual state fingerprint and free reply on both must agree with the earlier measurement before the comparison is included.

After both earlier exams exist, use `python -B -m unittest test_interline` and `python -I -B interline_run.py DATA FAMILY SEED` for each of the nine settings, then `python -I -B interline_scores.py`. No new weights or fees.

### Fixed 52M panel by component

The 52M shown teacher gives a useful distinction. The same three checkpoints answered 459 of 576 probes on the first wording, and 456 with the alternative values substituted. Keep the words being remembered fixed and change the wording of the conversation instead and they fell to 279. Changing both gave 252. Each denominator is 3 seeds × 48 groups × 4 branches. The prompts and names repeat across seeds.

| Changed element | Correct by seed out of 192 | Missing in taught row | Read failure | Spelling failure | All four out of 144 |
| --- | --- | --- | --- | --- | --- |
| Original | 174 / 144 / 141 | 104 | 12 | 1 | 67 |
| Values | 172 / 135 / 149 | 114 | 6 | 0 | 58 |
| Final question | 125 / 115 / 123 | 104 | 109 | 0 | 40 |
| Wording | 93 / 98 / 88 | 229 | 61 | 7 | 14 |
| Both | 89 / 84 / 79 | 235 | 78 | 11 | 14 |

From the [eight-way score](metrics/interline_panels.csv), the changed question raised the read failure count by 97 without changing the missing count. Changes in how a correction is given also increased missing words from 104 to 151. These are first failures under the taught row assignment. An examiner could find a word an actor could not access. Stored evidence alone did not get a reply to the user. No hidden cue entered the unaided score.
