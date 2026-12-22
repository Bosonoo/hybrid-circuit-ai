# Can the writer tell when it needs to look?

[Registration](LEDGER.md) · [Active comparison](flyleaf_cell.py) · [Practise and answer](flyleaf_run.py) · [Paired tests](flyleaf_measure.py) · [Scoring](flyleaf_scores.py) · [Fixtures](test_flyleaf.py)

A writer produced two different drafts in response to the same request. It now receives the same follow-up in both. If one answer would be right and the other wrong, can the writer recognise which draft is worth reopening? The [earlier simulated hand](PAGEMATE.md) could occasionally exploit a saved answer, but rarely chose the more useful of two opportunities. [TURNPAGE](TURNPAGE.md) improved the way the circuit ends a copied word. The question here is when it decides to read.

## What changes

Keep one electrical writer. The [earlier recognition test](RESONANCE.md) could reconstruct a decision from a recorded unassisted answer. This version makes its decision inside a running actor before it receives a page. The acted route must produce the measured reply.

A 64-value trace is updated on the words the writer emitted. A temporary word pattern starts at ones. At each ASCII letter rotate it one place and multiply by the same fixed sign pattern for the letter as in RESONANCE. Ignore case. A separator closes a word, and repeated separators do nothing. Update once per completed word, including any acknowledgement the author writes. At the start of an independent history the trace is empty and the rate is one.

```text
trace ← trace + rate × (word − trace)
rate  ← rate / 4
```

This strongly favours the **beginning** of the response. That is a deliberate bias in a test asking for a name at the beginning. On sufficiently long responses the rate will effectively reach zero. This has no general mechanism yet for prioritising a later correction. The constant-rate control instead gives every incoming word .04, like the earlier study. Both receive all emitted words. Each is one memory updated in place. The trace does not decode a word, set a direction of movement or choose a character.

## Before looking

1. Receive the next question once using the existing [MARGINALIA](MARGINALIA.md) message port and its body. Preserve its live state. Make a temporary greedy prediction from that very state, using the same weights and printable vocabulary. Stop at twelve pieces or a natural end. There is no answering model, candidate list, file access, training label, prefix from the examiner or opportunity for this provisional prediction to write back to the live history.
2. Compare the first word of that prediction, capped at sixteen characters, against the trace by cosine. The earlier seven signals are two signed wording currents, peak probability, top-two gap, probability of stop, sum of squared probabilities and entropy. Use those seven, the similarity, seven products with it, and a bias. Only a strictly positive current can obtain an image of the page. A negative or zero current cannot call the image source. Count live preview symbols including stop and the actual batched network calls, including the update following the last predicted piece.
3. Give the chosen ordinary or inspected answer through the same writer as the one used in preview. A chosen view uses the task's fixed simulated document exposure through the trained glyph lens. It has the existing alphabet, known viewport, word boundaries, activated spelling bank and [handback rule](TURNPAGE.md). This test uses direct messages. It measures no cursor action, keyboard delivery or human reaction time. No external screen input is possible.

## Matched comparisons

Per body and seed, calibrate the one contact with 336 earlier practice cases from the short name and sentence openings. The target is the score of the earlier actual-page reply less the unassisted score and 0.10 per visit. These data use the older release, a possible source of mismatch with the test. Standardise each column on practice alone, with a .00001 floor. Ridge one, free intercept. Compare the constant-rate update, rotating the predicted word by 17 positions, replacing the signal by peak probability and using only the seven older currents. Also compare the previous voluntary decisions, exchanging only the trace across draws, compulsory and denied access. Check signal identity after a sham copy. Calculate the expected outcome at the same inspection count inside each question and panel.

On the two held panels, replay twelve distinct requests twice each. Preserve the author's original spelling choices including failures. On each opening start seven questions from their actual conversational state. These include actual and hypothetical changes and an interruption. The first decision uses the live comparison and receives only the light it requested. The examiner separately checks its entire delivered answer against the already verified TURNPAGE alternative, plus the state before and after receiving the question. It checks the cost, signal, preview prefix, light, complete answer and choice again on an independent restart. Other contacts are priced on paired recorded alternatives. They are controls, with no independent actuation. Underlying cases and some forced outcomes were known when the experiment was designed.

The [registered tests](LEDGER.md) require a useful margin after costs on the 192 primary trials, evidence from exchanging pages, selecting the right member of a pair, reduced repairs when exchanging just the internal trace, and preservation on all 336. A strict repair needs a direct miss, a blank miss, an own-page hit, two valid different openings and a switched answer using the other opening. All three seeds must qualify. Controllers, bodies, repeated prompts and alternative routes are dependent observations. The GRU is the small matched control. A 52M size effect cannot be isolated here.

## Reproduction

After AUTOGRAPH, MARGINALIA and TURNPAGE including their fresh-process checks. Use one numerical thread and the same private alphabet and assets as the earlier writers. Repeat with seeds 1, 2 and 3, and `onceballadlarge`, `barebriefbase` and `bareequalres`. No weights, text records or rendered screens in the public measurements.

```powershell
& $py -I -B test_flyleaf.py
& $py -I -B -u flyleaf_run.py $h onceballadlarge 1 fit
& $py -I -B -u flyleaf_run.py $h onceballadlarge 1 test
& $py -I -B -u flyleaf_run.py $h onceballadlarge 1 restart
& $py -I -B flyleaf_scores.py
```

## First 52M replay

In seed 1 the learned choice on the 192 primary replies took the page 13 times. It got 143 right against never 132, always 139, seven current 131, recent 132, rotated 133 and probability 131. At a cost of one tenth per access it beat the strongest listed control by 9.7 correct replies and random access at the same rates by 9.0 in expectation. The controlled benefit came entirely on “Please carry on for one more sentence.” Of 48 ordinary invitations, direct got 33, selected got 44 after 11 looks and ten gains had strict blank and other-draft evidence. Explicit continuations stayed at 9/48. Immediate and delayed short names stayed at 45/48 each.

Among 19 eligible twin pairs with opposite direct success, the reader looked only on the failed side nine times, only on the successful side zero times. All nine selected repairs met the strict evidence rule. Exchanging just the writer trace reduced strict gains from ten to nine and produced five losses on 93 primary looks. This small drop meets the registered minimum. The page remained a strong intervention on its own.

All 336 including actual and imagined changes went from 227 to 238 on 58 looks. Imagined changes improved from 24 to 41 of 48. Genuine changes fell from 35 to 18 of 48. All 17 newly spoiled changes reverted to the superseded opening. A match against a memory of an opening says nothing about whether that opening is current. **Primary met, full gate failed.** Fresh process matched 336 deliveries and decisions. There were 1,785 provisional piece decisions over 194 batched calls. The earlier fixed opening bias, short requests, paired draws, familiar grammar, page access port and no physical movement restrict this finding. Other seeds outstanding at this check.

## What the credited sentences actually contained

[Local reading sheet](leafwords.py) · [Recount](leafwords_scores.py) · [All invitations](metrics/leafwords_cases.csv) · [Group measures](metrics/leafwords_summary.csv)

A retrospective check replaces exact name, job and item word tokens with their roles, lowers case, drops possessive suffixes and punctuation and counts different remaining word lists. On large seed one, 44 successes on ordinary invitations used eleven patterns, one of them 24 times. Eleven repairs used four patterns. The ten strict repairs used only three, six with the most common pattern. Nine of the ten mentioned the requested job, one mentioned the requested object, none mentioned both together. No repair repeated the complete opening character for character. That leaves ample room for repetitions in other words and failures of meaning. A response can pass for naming the item and giving a different job. The next text needs to advance a story.

To inspect without sending any example to a service, use a previously completed private measurement and the local output folder. The command creates a new file exclusively. The second command checks it independently. An illustrative pair comes first and is identified as selected. All pairs follow. The public report has no raw text.

```powershell
& $py -I -B leafwords.py $h onceballadlarge 1
& $py -I -B leafwords.py $h onceballadlarge 1 --verify
& $py -I -B leafwords_scores.py
```

## Small controls, first seed

The small circuit and small GRU had ten and eight strict repairs out of 192 primary forks. Seven and six were selective under the twin check. Across all 336 short held trials there were 17 and zero newly stale replies. Only the GRU passed the first-seed combined gate. The large writer and small circuit failed it. The number of opportunities and willingness to make a change differ across fits. [Checking after a long draft](DOUBTPAGE.md) is a separate question.
