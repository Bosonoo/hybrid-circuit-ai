# FIRSTBAR • can the question change the problem before the story commits?

## Registration after FOYER start 1, before computing candidate margins

The Slow current carried 26 of 192 requested problems through a strict story and follow-up on the first start, against 24 for Fast and 16 for the cut of Slow. Only one of the 24 opposing pairs worked both ways. The practical difference between “saw both choices” and “used the chosen one” is whether the first distinct prediction changes **with** the instruction.

* Frozen [FOYER](FOYER.md) author, Fast and Slow, all three starts. Verify the archived program, model and examiner receipts, initial owner receipt and state, each pre-answer state, initial proposal, word contacts, bank and query. Use two 12-account batches. Compare every pair of different problems with the same object, owner, place and initial state over all three short cues, all three reformulations and the single opposing order pair per account. These are 72/72/24 comparisons per start and arm, with repeated accounts. No binomial independence assumption.
* Examiner only. Give both sides the **identical** practice introduction chosen by account number modulo eight, including the requested name, place and object, followed by the longest common piece prefix of the two different practised problem sentences. Evaluate the first subsequent piece without emitting a choice. This may favour practice text. Require different continuations, identical prefixes, both legal and neither the stop piece. The prefix and competitor never guide a submitted story. Keep the previously measured independent free outputs and stop records. Compare the correct and opposite continuation logits, rank versus the whole allowed vocabulary, log probability, entropy and stop. Record ties within 0.00001 logits as unresolved. Record writer-only and final rankings separately.
* Cross just the 128 saved request currents from the end of the other matched owner message into the reader. Keep all other voltages, bank, spelling, owner message and supplied prefix fixed. Compare own, clone sham, zero and donor. Prove the state changes nowhere else at the exchange and the new trace holds through the prefix. A separate cut during the whole interaction remains a different test. Reverse batch and branch order in a new process. Require identical candidate results and fingerprints. No labels at any point in autonomous evaluation. The states are never written back to a deployed companion.
* Primary. For a preferential signal both sides of a pair must strictly outrank the rival for their own question. Count the mean of the two signed logits too, which cancels a constant bias toward a common first word. Swapped success requires both signs to reverse. For evidence of useful orientation require ≥48/72 both ways on each single-topic panel and ≥16/24 both ways on changed intent for all starts of the same version. On the changed panel require ≥12 originally correct pairs to follow the donor and ≥6 net advantage of intact over zero for attributing the result to the added trace. Report repairs and spoils, each version, prior failures and high-scoring wrong alternatives. A pairwise pass with poor top-one or complete writing suggests a separate competition or expression problem. An isolated trained-word benefit suggests wording or priority trouble. No promotion from any candidate ranking.
* Local GPU, under an hour per arm per direction per start, <6.5 GiB allocation, <1 GiB scratch, 17 GiB reserve, existing temperature guard. No fit, rental, physical control, new data or external service. Test the prior and held claims separately from any later loss that explicitly rewards this decision.

## Recheck

From the [FOYER](FOYER.md) working copy with the corresponding start already measured, H and P as there. Repeat with 2 and 3. Fresh processes preserve the independent replay.

```
python -I -B test_firstbar.py H 1
python -I -B firstbar_run.py H P exam 1/fast 1/slow
python -I -B firstbar_run.py H P repeat 1/fast 1/slow
python -I -B firstbar_report.py H
python -I -B firstbar_counts.py
```

The last step checks the shareable evidence alone. The examiner results must not be summed with the free outputs.

## First start • replayed

Both alternatives outranked their rival on 10/72 short, 8/72 reworded and 1/24 reversed pairs for Fast. Slow gave 9, 9 and 0 respectively. No pair of reversals followed a swapped request current from an initially correct result. The two replays agreed. Both failed. On the changed goal, the slow author actually finished one pair in free writing even though the diagnostic did not solve one with supplied introductions. Its own introduction or phrasing can take it elsewhere.

### Additional analysis after start 1

Take the signed margins x and y, each correct token minus its rival, for **opposite** goals under one shared prefix. Write s = (x + y)/2, b = (x − y)/2. A positive s means preference shifted toward the target when the goal changed. Both can be right only when s exceeds |b| plus the tie allowance. This is an identity for these two predictions. The common preference can include context, style and practice frequency. It cannot identify a particular faulty node.

For Slow the median signed shift was .040, .091 and .021 logits compared with a median absolute common preference of .717, .608 and .681. In 50 of 72 reworded comparisons the shift favoured the request, vs 48 with the trace zeroed at the question boundary. Only 9 were both right. The medians summarize separate distributions. With changed intent, 14/24 moved towards the target, yet zero passed. An echo that carries some evidence may still be too weak, or already disagree with the purpose. A later intervention must improve free answers too.

`python -I -B firstbar_shift.py --record` rebuilds [this table](metrics/firstbar_shift_001.csv) from the public evidence, omit the flag to verify only. Margins are integer units of 10⁻⁸ logits, ties within 10⁻⁵. Swap lift is half the shift difference between own and donor, summarised by the median. Values are descriptive with repeated branches. See [OVERTURE](OVERTURE.md) for a separate training test.
