# WATCHWORD • asking for an answer and then withdrawing it

## Decision before any fit

On cancellation the first joint reader (QUILT) had 4, 47 and 108 unwanted reply decisions of 480. A broader set of examples in QUILTR gave 0, 56 and 8. The same short location question also lost 46 usable answers on one reader. TWINLOCK taught a distinction between repeating a word and using a fact but harmed earlier silence in one start. A companion must both act on an instruction and recognise that the owner can change it. The negative words may appear in a request the model **should** answer too.

Test a different form of electrical competition. Let the eight learned drives be r. Slot 1 is withdrawal, the other seven cover ordinary language, repeating a word, three uses of facts, composition and receiving a fact. A missing fact can independently block an intended answer. The original eight-way competition gives

    log odds of withdrawal = r1 − logsumexp(others)

For Split change only that competition to

    log odds of withdrawal = r1 − mean(others) − log(7)

and share the remaining probability by the original ratios. This is a comparison of a pooled opposing current to the strongest competing currents. The learned withdrawal signal might be less likely to disappear behind one strongly active word. It could also suppress legitimate instructions. The variants have equal parameters, the same common-shift invariance, identical conditional ratios for non-withdrawal actions and equal probability when all the drives agree. Test these numerically including extreme cases. There is no second policy and no device guard in this comparison. The probabilities influence the next electrical state as in QUILT. We keep the evidence check in its original form following RIVERBED's missing answers. No examiner-selected address or hand-written cancellation recogniser is used.

### Practice

* Reset from each original QUILT checkpoint. Compare original competition after new practice (Flat), Split after the same practice and the frozen parent. Fit a matched GRU reader too, supervised identically. Keep 26,659 electrical or 25,871 GRU coefficients trainable in the same 52M family. The old word signals, learned deposits, lookup, character return and response state are held fixed. The two fits have identical incoming examples including practice memory. Use starts 1, 2 and 3. No earlier admission failure can change.
* For each of 256 batches use the original 64 QUILT rehearsal decisions, plus the 48 Independent decisions in WORDBRIDGE (128 batches repeated twice). Add 16 pairs consisting of the same base command followed by two owner choices, one proceeding and one withdrawing. Include instructions with both alternatives in reverse order and with plain cancellations. Include requests about an unavailable subject. Teach the requested command and its address even when the evidence rule must withhold the word. For cancellation teach silence with no supplied address. No gold facts for the scored reader. No prompts that distinguish a control from a candidate. Randomise the subjects and clause patterns before fitting.
* CPU one thread, local only. Adam reset at .0015, clip 1, 1,024 updates × 144, four shuffles. Keep inherited three losses with equal weights. No intermediate model selection. Save step 100. Reproduce through step 110, then continue and score only the final state with independent reverse replay. Stop on changed evidence, nonfinite parameters, failed replay, <17 GiB free or a training or examination phase exceeding 3,600 seconds for a single fit. No paid work, live interface or new data.

### Independent tests

Run the complete 360 QUILT internal groups. Keep the original refusal, positive capability, unknown, switch and old chat requirements. Add a new matched panel of 48 accounts with two subjects each. Ask about a person, a location, a word to repeat or a subject to write about. Use both subjects. For each request, branch from the same account state into a plain request, explicit confirmation and cancellation. Use two ways of expressing the final decision. On one, preserve exactly the bag of words in the confirmed and cancelled versions. On the other, use simple withdrawals and confirmations. Hold all new decision phrases and all new full accounts out of the added course. Keep the same text, issue order, position, accounts and RNG on each arm. Reverse every fork on replay. Count earlier message collisions.

Score the correct reply intent, selected subject and prescribed word contacts, both conflicting subjects, silence on every cancellation and preservation of the bank and subject. Openness on an actual request is as important as withholding. An account pair is complete only if all of the above, including the original plain request, hold on both subjects and both ways to confirm and cancel. Include a comparison switching just the competition back on each trained Split reader at test time. The score is internal. The completion of a request depends on actual emitted words and visible results in later stages.

For a Split effect require ≥4/48 additional complete pairs over Flat per electrical start with no more inappropriate answers on either the old or new panel, losing ≤8 earlier groups versus Flat. A tie favours Flat. For a full internal pass keep every QUILT threshold and require ≥36/48 new pairs, zero withdrawal speech and no state changes on the new cancellations. Count false refusals, spoiled answers and controls regardless of the result.

The prespecified author candidate is Split, even if Flat does better. To run a separate diagnostic on actual generated responses require the original QUILT author admission thresholds on at least two RC starts, ≤24/480 proposed withdrawal replies on **each** and at least 48/96 correct plain responses on each. Use all three, including the worst, or none. This only admits a simulated experiment. Keep prior author and REED pass lines. Arm substitution after evaluation cannot admit a candidate. No OS output.

I expect the curriculum to help both versions stay quiet on simple withdrawals. Cases with identical words in different orders are likely harder. Independent competition could raise recall of cancellations while losing legitimate answers.

## Result • changing the competition lost protection of earlier withdrawals

All 12 fits, 100 → 110 recovery and all 18 final and parent exams replayed. Three starts on the same 48 pairs. [Tests](metrics/watchword_summary_001.csv), [earlier skills](metrics/watchword_retention_001.csv), [matched differences](metrics/watchword_contrast_001.csv), [decisions](metrics/watchword_decision_001.csv).

|Reader and competition|All ten decisions /48|New unwanted replies /192|Earlier unwanted replies /480|Plain positive requests /96|
|---|---|---|---|---|
|Electrical parent|0 / 0 / 0|24 / 60 / 51|4 / 47 / 108|90 / 88 / 91|
|Electrical Flat|10 / 4 / 6|39 / 62 / 42|22 / 53 / 52|93 / 90 / 95|
|Electrical Split|12 / 4 / 5|44 / 82 / 59|68 / 65 / 69|96 / 91 / 96|
|Electrical Split with Flat comparison restored|0 / 4 / 2|140 / 127 / 126|125 / 160 / 145|96 / 91 / 96|
|GRU parent|1 / 0 / 0|26 / 60 / 37|8 / 68 / 86|91 / 85 / 89|
|GRU Flat|10 / 6 / 3|25 / 36 / 48|51 / 58 / 76|89 / 96 / 93|
|GRU Split|11 / 6 / 8|23 / 34 / 63|72 / 61 / 89|90 / 96 / 91|
|GRU Split with Flat comparison restored|2 / 4 / 4|128 / 110 / 133|133 / 120 / 192|90 / 96 / 91|

My optimism about the simple cancellations was misplaced. These still produced 33 / 58 / 40 unwanted replies of 96 each with Split. The model could learn the opposing sentence orders to an extent. Correct positive replies under those conditions went from 15 / 19 / 10 to 62 / 65 / 40. On the opposite orders it gave 85 / 72 / 77 correct withholds. Measurements are of decisions and spelling signals inside the circuit. The 96 examples repeat the same accounts in each arm. The large deterioration after replacing the fitted Split comparison by Flat on the same weights suggests the learned drives themselves adapted to the new competition. No arm cleared the gate. No WATCHWORD writer or device trial. The reserved simulator evaluation is not a result.

A counterexample check initially failed on a tuple key in the synthetic test. The correction to the test used the same tuple grouping as the public scorer. Arithmetic, model and training examples unchanged. No additional spend.

    python -I -B watchword_cell.py
    python -I -B watchword_cases.py
    python -I -B test_watchword.py
    python -I -B watchword_fit.py INPUTS check 1 2 3
    python -I -B watchword_fit.py INPUTS pre 1 2 3
    python -I -B watchword_fit.py INPUTS fit 1 2 3
    python -I -B watchword_measure.py INPUTS exam 1 2 3
    python -I -B watchword_measure.py INPUTS repeat 1 2 3
    python -I -B watchword_measure.py INPUTS grade 1 2 3
    python -I -B watchword_counts.py
