# Can the circuit bring a whole word back?

[Registration](LEDGER.md) · [Earlier spelling](ONSET.md) · [Earlier bank](FILAMENT.md) · [Different optical model](FOOTHOLD.md) · [Language work](MEMORY_WORK.md)

An earlier test asked for an unfamiliar job. The 52M circuit often began with the wrong contact. Even when the examiner supplied each correct prefix in turn, the model still failed later in the word. A helpful current on the first letter would be insufficient. Here the circuit gets an opportunity to deposit an entire word and hold the same retrieval while speaking.

## Frozen comparison

Use the one-read 52M SPINDLE circuit, the smaller 5M circuit and the residual GRU. Use seeds 1, 2 and 3 from each. On each body compare the frozen path with two jointly stepped spelling variants. Only the new connections learn. The small controls share the new state, features, examples and number of updates. The large model has more parameters in its frozen part. The two circuit sizes have different prior training histories. A difference between them does not establish an effect of parameter count.

**What is supplied.** The direct port gives the user and reply boundaries, a completed line of printable ASCII and a fixed byte-pair alphabet. The new region segments runs of letters and encodes each word in isolation, so that copying a leading space is avoidable. There are 56 word sites per user line. Additional fixed inputs give upper case at the start, capped length, sentence punctuation and comma. The last word contact provides 64 embedding and 64 parent activation currents. The charged representation has twelve slots, each with twelve data signs and four parity signs. It represents up to eleven vocabulary contacts and end. All required labels fit. The choice of this encoding and of how long the retrieval can drive the output are engineering decisions.

**What is learned.** A 48-current local update runs four times on neighbouring words, separately within each line. Each of 32 rows can take a weighted sum of word voltages. A hold option competes with all word sites in a row. The per-word logit starts with bias −3 in addition to its learned projection. In `local` a learned signal from the mean and maximum of the line is added to the write logits. In `protect` the same projection controls a sigmoid times the proposed write fractions after that competition. Let p be the final fractions, v the 192-sign word values and M the earlier bank. Each row becomes

    M'[r] = (1 − sum_w p[r,w]) M[r] + sum_w p[r,w] v[w]

The query is learned from the current line. It takes a convex mixture of the updated rows, including writes from the question itself. A learned switch mixes the ordinary distribution with a distribution over all 4,096 contacts computed by taking each next set of sixteen signs against the codebook at gain four. Both distributions are normalised before mixing. The device alphabet masks unsupported contacts for greedy decoding, using exactly the same mask as ROLLCALL. All choices, including stop, enter the original recurrent circuit. An unfinished response after twelve steps continues through its ordinary path. There are 37,393 new learned coefficients, a new bank of 6,144 voltages, a 192-current active read, an opening and a phase. The total added state while answering is 6,338 values. Lines are processed by the same transition across a history. The region can influence the old language state via the contacts actually emitted. The old speaker is frozen, and there is no feedback from the spelling read to the earlier part of the question. This is a specialised language experiment.

**Extra supervision.** In addition to the required spelling through end, a binary target says whether a word answer should be spoken from memory. Neither which word nor which row to use is supplied to the live model. The mean valid-bit softplus at signal gain six teaches the read. A binary cross entropy teaches the switch. No correct prefixes, candidate sets, grammar rule identifying fields, previous transcripts, target lengths or task IDs enter the policy at test. The questions before evaluation are successive user utterances. No generated reply is inserted between those lines. This does not test a complete conversation, a real screen or the keyboard.

## Frozen material and protocol

[Course](wholeword_cases.py) · [Identity and sensory tape](wholeword_course.py) · [Transition](wholeword_cell.py) · [Fitting](wholeword_train.py) · [Unaided replies](wholeword_run.py) · [Recount](wholeword_scores.py)

The content seal is `ef10d7edeee8b6887e957208bff9c135de88800b2aca3b63f20d736ced9b5be3`. Construction initially rejected five word overlaps involving a verb. Rephrasing the lessons was completed before sealing and fitting. The held questions and words were unchanged. Of 3,072 lessons, 742 are direct, 794 have intervening news, 397 include real edits, 371 discuss changes and 768 require ordinary output. There are 4,246 different practice messages and 305 held messages. None of the evaluation messages is identical to a practice line. The exclusion check also rejects the held vocabulary from these extra lessons. Earlier language exposure is measured independently over the three REFRAIN and three SPINDLE streams. Some of these prior language materials contain individual target words. No broader claim of novelty is intended.

Fit the two variants from identical weights per seed on identical shuffled histories, batches of 24 for 16 passes. AdamW uses 0.003, betas 0.9 and 0.98, decay 0.002 and gradient clipping at 1. Recreate updates 101–110 from the step 100 checkpoint, including losses, new weight hashes and gradients where sampled. Continue the restored run through 2,048. Keep every seed and final step regardless of result. Encoding the frozen practice tape does not supply answer fields. The live reader processes actual user lines without the tape.

* Reproduce the 288 archived utterances per parent with their token sequences and unsupported raw proposals. There are twelve opposed accounts per field, two wordings, three fields, two decks and two delay settings. The original question is asked immediately or following 68 intervening contacts. Require 18/24 literal replies **per field** on delayed fresh cases. Also erase or exchange just the earlier word bank, leaving the original parent, question and subsequent updates live. The clone intervention must be exact.
* Require 36/48 per field on 24 other accounts with two changed questions each. For each of 48 further histories, ask about a changed and an unrelated fact after a genuine correction or a hypothetical variant. Require all four answers together in 36 histories. There is no transfer of answers between branches.
* For 48 other inputs, 16 each of conversation, arithmetic and story openings, require unchanged output on at least 46 through stop or 24 contacts. This measures interference. The earlier output can itself be wrong.
* Count literal case-sensitive answers through end, alternative encodings of that same text, normalised matches, first divergence, premature end, repairs, spoils and confidence ≥0.9 at the first wrong contact and across the whole path. Restart both variants in a second process from the 24 delayed fresh name states. Compare all actions and state hashes, including ten clock samples with completed rows held at end. Independently branch to ten live turns with one response contact each, so early stopping cannot make the restart comparison vacuous.
* Compare extra protection by its net gain of at least four complete corrections with at most one answer lost across the three fresh sets and at most one lost unrelated control, per seed. Report the worst field change as well. No global promotion from this language check alone.

## Replay in the V2 directory

Use the local research environment and the earlier SPINDLE and ROLLCALL receipts, stream digests, tokenizer and private checkpoints. The trained parameters, raw numerical trajectories, generated text and original datasets stay outside Git. Local CPU. Each fitted arm checks the earlier file identities before loading.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -I -B -u wholeword_course.py $h
& $py -B -m unittest test_wholeword test_wholeword_run test_wholeword_scores
foreach ($i in 1..3) {
    foreach ($f in 'onceballadlarge','barebriefbase','bareequalres') {
        & $py -I -B -u wholeword_train.py $h $f $i
        & $py -I -B -u wholeword_run.py $h $f $i generate
        & $py -I -B -u wholeword_run.py $h $f $i verify
    }
}
& $py -I -B -u wholeword_scores.py
```

## First 52M fit • preliminary after the 22:33:59 inventory

Seed 1 generated the exact delayed name, occupation and object in 1/24, 0/24, 0/24 with the parent, 12/24, 7/24, 12/24 with local writing and 5/24, 4/24, 8/24 with added protection. Erasing the new memory left zero of these 72 right in both fits. Local writing completed only 2/48 correction groups and matched 45/48 unrelated controls. The stricter gate completed zero groups but matched all 48 controls. This is generated text after an interruption. No sound, mouse or keyboard was involved. The same fixed scoring program will report every fit including the GRU. No selection based on one seed.

## Repetition changed the interpretation

Read [the decisions](metrics/wholeword_decisions.csv) as repeated tests of the same word histories. The biggest single result was 72/72 for the protected small model on seed 1. That model completed one of 48 edit groups. Its second seed got 18/72 and completed three groups. On the large local path the two totals were 31 and 18. On the protected large path they were 17 and 42. Local GRU got 29 and 29, protected GRU 38 and 18. A reliable advantage does not follow. [WORDTRACE](WORDTRACE.md) follows the actual writes and [CITATION](CITATION.md) tests giving them more direct training credit. All three seeds remain required.

## All nine parents and both write rules

Each entry lists seeds 1, 2 and 3 in order. The new words come from the same fixed histories across fits. Group credit requires the real change, its neighbour, the hypothetical and its neighbour all right. See [free replies](metrics/wholeword_decisions.csv) for the other marks.

| Parent | Local delayed /72 | Protected delayed /72 | Local edits /48 | Protected edits /48 | Unrelated unchanged /48, local then protected |
|---|---|---|---|---|---|
| 52M circuit | 31, 18, 30 | 17, 42, 43 | 2, 0, 3 | 0, 0, 0 | 45, 47, 38 and 48, 44, 41 |
| Small circuit | 39, 27, 24 | 72, 18, 15 | 0, 0, 0 | 1, 3, 0 | 44, 43, 44 and 45, 47, 45 |
| Small GRU | 29, 29, 13 | 38, 18, 24 | 2, 0, 6 | 2, 1, 1 | 47, 46, 40 and 42, 47, 43 |

The delayed gains reversed between seeds for every parent type. The third large local fit answered 30/72 but also gave the hypothetical replacement on 9/48. Its extra protection reduced this to six at the cost of all three complete groups. [STEWARD](STEWARD.md) tests whether a row can learn to use what it contains to decide whether to change.
