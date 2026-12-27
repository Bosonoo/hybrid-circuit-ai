# UNDERSTORY • does a decision survive the author's own opening?

The [PILOTLIGHT](PILOTLIGHT.md) writer got the next worker correct 21/24 times on a supplied long passage for its first familiar panel. The old CAMPFIRE writing trial had no complete event. These use different requests and sampling. We cannot infer that its own opening was what went wrong. Freeze a matched test on PILOTLIGHT's 12 paired assignments per condition and every BRIAR Whole 1, 2 and 3. The existing first-word counts of the first fit are known. The whole event and the new free comparison are prospective. No learning or changes to weights. No answer labels in generation.

## Method

* Same signed requests and first three paragraphs as PILOTLIGHT. Include familiar and unfamiliar names, settings and both. The 96 histories per model reuse 12 situations per setting panel. Require two evaluations in separate processes with the same results and reversed processing order. Keep the educator passage, examiner edits and available name labels out of the **free** continuation. They are our diagnostic, never development actions for the companion.
* Generate up to 512 pieces of the actual writing request, greedy at the normal masked vocabulary, with no other question or required story length. Count actual premature ends and withheld outputs. Keep using the one live state. Score all attempts including missing paragraphs as their own denominator. Inspect a fixed point, immediately after the third blank-line separator in the writer's own text. This is where the educator's solution occurs. Retain the first three paragraphs only where the separator ends at an exact emitted piece by position 416. Count failures to reach it. Score the following 96 pieces through stop. Replaying those exact opening IDs must generate the identical continuation. Count actions anywhere in the 512 pieces too. No credit as a whole long story for this shorter horizon.
* On a separate branch from the identical request give the common three-paragraph opening. Match the next-word decision to PILOTLIGHT. Then test the writer's own opening two paragraphs with the common third, common first two with its own third and the opposite writer's entire opening. Use exact emitted pieces up to the boundaries. Count any missing split and omit only that intervention, preserving the missing case in the all-history score. Check for actor and instrument mentions already present in each opening. Swapping may also disturb voice or chronology. Run every continuation independently. Hold weights and greedy decoding fixed. Supplying part of the draft makes a diagnostic continuation, never a free success.
* Score the first alphabetic word completed within the first 12 continuation pieces as in PILOTLIGHT. Then use the BRIAR verb and negation checks on the next 96 pieces for the worker, action, tool and later effect. Also score first actor, contrary actions, full pairs, phrases and tool alone separately. A partial last word cannot count as a complete effect. Keep named roles separate from merely mentioning a name. Grade a free event anywhere in the 512 with the same rule. Retain private tapes and export only counts and hashes.

## Predictions and gates

I predict a larger drop for generating the right action and tool than for the first actor after free writing. A meaningful free-to-supplied opening gap requires ≥3 net extra paired correct next names on ≥8 comparable pairs of the 12 familiar cases, each seed. For a local third-paragraph effect require the same net gain after replacing only that paragraph, no more than two individual spoiled correct names and a net improvement of ≥2 paired correct actions. Otherwise do not attribute the failure to that paragraph. A useful free result needs at least 6 paired correct actions and ≥3 paired actions followed by the effect anywhere in the 512 on **both** the familiar and both-unfamiliar panels per seed. Report all four panels. Lexical checks and role reversal cannot certify literary quality. No matched 52M GRU is available. No new paid work. Same local input limits, 86 C halt, 6.5 GiB GPU allocation, 17 GiB trial drive floor, one hour per exam. This is a diagnostic study, no change to any original decision.

## First two verified writers

These are greedy, at most 512 pieces long. Any occurrence of the credited event counts within that window, without the usual long story mark. The two fits use the same problems. [Panel outcomes](metrics/understory_panels_001.csv) and [exam receipts](metrics/understory_runs_001.csv).

|Free generation|Full events /24 on seed 1|Seed 2|Both assignments /12 on seed 1|Seed 2|
|---|---:|---:|---:|---:|
|Familiar|22|20|10|8|
|New people|19|14|7|3|
|New items and situations|0|0|0|0|
|Both unfamiliar|0|0|0|0|

An educator's opening changed **paired** next-name success on familiar cases from 10 to 9 and 8 to 10 out of 12, below the three-pair threshold. The special case with both unfamiliar on seed 2 gave eight more correct next-name pairs with the supplied opening out of eleven comparable. Replacing only paragraph three gained four paired names and four paired actions, with no individual name spoiled. That isolated result is absent on the first seed. The right effect still never followed. Keeping just the opening could not solve these new problems.

GRAFTLINE checks practice actions and effects by phrase as well. Seed 2 often produced familiar action and effect phrases in unfamiliar cases. Nine and ten of 24 used an earlier action on the new-item and both-unfamiliar panels, respectively. They did not constitute the requested new event. See [comparison](metrics/graftline_summary_001.csv). Both interventions and free readings are retained.

Use the signed earlier writer and prepared inputs as in [PILOTLIGHT](PILOTLIGHT.md). From this folder, after both private examinations, run the following. The public tests use aggregate measurements alone.

    python -I -B understory_scores.py INPUTS TRIALS
    python -I -B test_understory_public.py
    python -I -B graftline.py INPUTS TRIALS
    python -I -B test_graftline_public.py
