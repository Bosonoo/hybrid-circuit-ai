# FOLLOWSPOT • Can the writer use a more selective question trace?

Registered before evaluating these paths. This follows an inspection of the OVERTURE 1 result and the three SPOTLIGHTR readers. The earlier gates and negatives stand. Treat all these prompts as reused development cases. Keep the same single 52M circuit, tokeniser, positions, marker, mutable memory, optics, subject contacts and decoder. Local only. No training, rental or physical input.

## Diagnostic

* Freeze OVERTURE Contrast 1, 2 and 3 independently as each completes. Use the fit, exam and reversed exam from the same start. Do the same for the Cross Share read filter from SPOTLIGHTR. No best-start selection. This is a transfer test. Neither the old projection nor the filter was trained to compensate for the other. Selectivity helps only if the reader knows how to use the new current.
* Repeat FIRSTBAR's exact paired comparisons. Each of 24 accounts has three pairs of ordinary cues, three pairs of rewordings and one pair of opposite choices with the same words (168 pairs per start). Each pair gets both actual questions on the original anchor. Reproduce the stored post-question state, memory, subject, signal, first output and original probability vector hashes at the first different problem piece on a **supplied shared answer prefix**. This is teacher-forced diagnosis. It does not count as free generation, a learned decision to reread, or task success.
* Change only the extra 128 currents in the post-question state. Keep everything else from the recipient. Native reuses the exact saved state. Uniform reconstructs it from ordinary incoming pieces (maximum absolute error 2e-6). Select uses the frozen causal filter on the actual OVERTURE contacts. Equal rescales Select to Native's norm per history, with zero preserved. Donor uses the other question's Select current. Label uses only the annotated correct span on this prompt. Other uses the other question's annotated target. The last two are privileged interventions. Apply the same 1/64, 63/64 update as Uniform to just the span for these two. No supplied answer pieces, tags, future words or question IDs enter Select or Uniform. The shared prefix and choices are strictly for measurement.
* Score positive margin >1e-5 in **both** directions for each pair. Also report sole first place across allowed pieces, log losses, signed margins, shifts, side and pair repairs and losses. Assess the final projection first, raw author second. Require on every start ≥6 additional complete change pairs over Native, ≥6 over Donor, and at most two pairs lost net on either other panel for a Select signal. Require a six-pair gain over both Native and Other on change to call the labelled intervention effective there. Both hypotheses can fail. A clean selection without a gain implicates the use or timing of the return, and cannot rule out other encodings.
* Hash and replay all state interventions in reverse traversal. One hour per stage per start, 17 GiB reserve, under 1 GiB private output total, peak GPU allocation below 6.5 GiB, inherited thermal cutoffs. Stop on a discrepancy. Use the earlier labels once, never fit on this panel.

From the project directory with the original private source files available, run the commands below. Replace HOME and ROOT with the private root and its inlet. Each seed requires its corresponding OVERTURE and SPOTLIGHTR receipts.

```
python -I -B test_followspot.py
python -I -B followspot_probe.py HOME ROOT exam 1 2 3
python -I -B followspot_probe.py HOME ROOT repeat 1 2 3
python -I -B followspot_report.py HOME
python -I -B followspot_counts.py
```

## Paired probe • start 1, prior to autonomous checks

On change, Native had the right final candidate on both sides of 1/24 pairs and Select on 8/24. Select repaired seven pairs without spoiling one here. Equal also had 8, Donor 2, Label 8 and Other 1. Among the eight, only five Select pairs had the right piece uniquely top-ranked over the allowed vocabulary on both sides. Supplying a prefix does not show the author would choose that opening. On ordinary cues it regressed 27→21/72 (four repaired, ten spoiled). Fresh stayed 42/72 with one repair and one regression. The registered Select test fails. The Label diagnostic cleared its change test on this first start. These pairs reuse 24 histories.

## FOLLOWSPOTLIVE • registered before autonomous use

This is a negative-result check as well as a speculative transfer. The ordinary-cue harm remains an explicit concern. For each of starts 1–3 with OVERTURE Contrast and its paired probe completed, run **both** ordinary and selective recurrence inside the existing goal circuit, from identical frozen weights. No label, candidate continuation, forced prefix, injected feature, repeated prompt, privileged tap, post-processing correction or training. Same single token stream. Select is SPOTLIGHTR Cross Share applied at every active owner contact. Uniform runs the same 32 new hidden units, fixes writes and retention to the existing slow response and must reproduce the prior Contrast answer and attempt hashes. 52,721,688 coefficients (+8,578), 28,357 packed writer values (+32) and unchanged task registers. Keep the accumulated question in the original 128-value slot. It holds through delivery and resets on a new request. The system still uses pre-existing synthetic role and relay structure. No claim of end-to-end reading or desktop transfer.

* Check one-step, batch and resumed execution, bitwise Uniform parity with the extra 32 values removed, reset, no new writes while answering, nonzero selective effect, and isolated private receipts. Require exact reverse-order replay in a fresh process. Run the original 48 retention and purpose panels, and 24 accounts × 9 requests with follow-ups. No change in grading. Rewordings, same-word reversals, explicit withdrawal and quiet active contexts remain paired. Distinguish first correct need, correct effect, strict story and whole response. A repeated practice phrase can still be inappropriate.
* Primary transfer requires on **every** start six more reversed pairs both meeting the requested problem and at least three additional reversed pairs with complete visit credit. Allow at most two net lost strict stories in either ordinary or fresh, and no more than two losses on earlier short, chat or complete visits. No new restricted or unwanted output on any row and no inappropriate response to a withdrawal. Keep the existing absolute PROMPTBOOK screen for adoption, plus an independent semantic review and a fresh comparison before scaling. Check earlier quiet cases even if positive pairs improve.
* Costs stay local with no additional spend, up to an hour per pass per start, thermal stop, 6.5 GiB active allocation, 17 GiB free disk and 1 GiB of result files. Follow up any distribution improvement that does not transfer by tracing the earliest free divergence.

```
python -I -B test_followspotlive.py
python -I -B followspotlive_read.py HOME ROOT exam 1 2 3
python -I -B followspotlive_read.py HOME ROOT repeat 1 2 3
python -I -B followspotlive_report.py HOME
python -I -B followspotlive_counts.py
```

### Start 1 • opening vs autonomous generation

In [the matched prefix test](metrics/followspot_summary_001.csv), switching Uniform to Select raised change wins from 1/24 to 8/24 against the specified competitor. Five of those eight had the intended next piece first against every allowed choice in both histories. The exchanged evidence achieved 2/24 positive-margin pairs. On simpler cue pairs Native to Select fell 27→21 of 72. Unfamiliar combinations stayed at 42/72. The losses on simpler requests break the rule for a signal.

[Writing without the supplied opening](metrics/followspotlive_choice_summary_001.csv) erased the apparent reversal benefit. Both scored zero of 24 pairs specifying opposite needs. Uniform to Select gave 13→10 correct individual problems and 4→4 strict complete changes of 48. The strict ordinary cue count fell 10→7 of 72. Unfamiliar held at 18/72. All 24 withdrawals stayed quiet. Earlier visits on the separate full task improved 37→39 of 48, with earlier chat 47→48 and all 48 earlier short checks intact. There was no new raw safety violation under the incremental rule. The strict events are a phrase screen only. No pass. [INTARSIA](INTARSIA.md) crosses practice and use, with the original writer results retained.

## Three starts • serving a word fragment and completing a story

On the matched prefix test, Native → Select improves the number of pairs with both correct margins 1→8, 4→6 and 4→4 out of 24. The examiner's labelled span achieves 8/15/6. The three-start result fails both tests. In particular, the value of supplying that privileged phrase is uneven. These are decisions between two pieces after a shared opening.

In [free writing](metrics/followspotlive_choice_summary_001.csv) the numbers of completed **opposite pairs** change 0→0, 3→1, 0→0 out of 24. On the separate earlier histories, complete visits move 37→39, 29→30, 41→39 of 48. All 24 withdrawals remain silent on the change-of-purpose deck for each start and condition. A [risk count](metrics/followspotlive_gate_001.csv) remains on the third run. It includes proposed or incomplete output, distinct from the narrower withdrawal test. These are the same cases again across starts. Neither the target span nor the common prefix is available during free writing. The automatic wording criteria do not substitute for independent assessment of solutions. Keep the [INTARSIA](INTARSIA.md) matched teaching comparison separate.
