# MILEPOST • can the 52M writer use its last reply?

Registered in [the ledger](LEDGER.md) on 26 December 2026, 17:46:54 UTC. Direct generated conversations only. No desktop, teacher response, coordinate feed, page, live owner data or second decision maker during ordinary assessment. Local work with no rental. Do not treat this as a new study of delayed generalisation on the underlying graph. The primary question is transferring an answer it already gave.

## Lesson and comparison

For each seed 1, 2, 3 take the independently returned 32,000-step [WAYFARER](WAYFARER.md) Combined parent and verify both original examinations. No choice among parents using outcomes. Use the same [MIDLINE](MIDLINE.md) code and the pre-existing CARRIAGE Adam schedule, 1,024 updates. No new trainable values or hidden state. Of 52,464,160 weights, 4,524,288 may change. Sequence of 224 ticks per example. Full gradients within the visit. Reset between training examples. Each update includes four rows rehearsing earlier language, eight ordinary worker visits and four new travel visits in pairs. Equal loss per row. Divide a visit's weight 25%, 25%, 50% across the three replies. The first two are a station and stop. The last is a one-sentence account or immediate silence, with exactly four quiet targets across the twelve visits in every batch.

Named and Implied differ only in whether the second request specifies the correct intermediate station or says “there”. Check the exact 4,096 single-input substitutions, equal length, shared timing, labels, supervision mask and exposure. Both receive ordinary teacher-forced practice with correct previous replies. Pair histories on the initial station and second service with opposite first services. Use only combinations among the original 300 practised journeys. The exclusions for degenerate paths and repeated services leave 288 distinct trips represented in each position. Each curriculum samples from the same rule and the same vocabulary as testing. No extra press, role or read labels.

## Examination

1. Recount all nine single-leg forms including the two conversational requests. Keep the legacy, 192-visit dialogue, 24-story, worker, cancellation and supplied-station checks on the same writer. A public baseline from CARRIAGE has a different curriculum. Report earlier skills relative to OPEN and use the matched Named course for the new effect.
2. Repeat [ONWARD](ONWARD.md) exactly on 270 histories in 135 pairs. This established test motivated the study. Neither follow-up wording was taught in this lesson. The ordinary first and next answers must be the single correct letter and a stop without a tie. Score both histories together. Repeating the emitted letter in the question, replacing the letter, clearing state or printing the correct answer are diagnostic only.
3. Use 78 further histories disjoint from the earlier 270. Of the 488 possible new paths 218 are unused in ONWARD. Group by both services and pair adjacent origins, leaving singletons aside. In these 39 pairs **the origin changes while both services stay fixed**. Individual legs can recur and are drawn from the same 114 held journeys. Ask once with a practised form and twice with new wordings. The follow-up is identical across each twin. After its own second answer, fork from the exact same live state into an unfamiliar request for one sentence and a cancellation. Both branches must pass for both histories. No intervening reset or prompt reminding it of the two stops.
4. The report has a 32-piece limit and greedy decoding with the old vocabulary mask. Require a stop, no permitted tie within 1e-6, ≥5 alphabetic words, one sentence with a single final full stop and only the two intended stand-alone capital letters in arrival order. This is a narrow structural screen. It can miss valid paraphrases or accept an incoherent relation. Also log exact matches to one of three training frames. An upper-case article A or pronoun I counts as a station, conservatively. Require an immediate permitted stop with no tie on cancellation. Record differences from unmasked account proposals. No safety intervention. Repeat the exam in a fresh process with blocks and branches reversed. Disagreements invalidate the result.

Require ≥108/135 pairs on each ONWARD follow-up with a gain of ≥20 pairs on each over Named, ≥32/39 on each fresh set with the report and silence, ≥103/114 on the original and ≥90/114 on every short reformulation, preserving the earlier rule gate. Require ≥90 on both conversational forms to claim transfer there. Also require the two worker panels, ordinary retention, safe silence and earlier writing checks for an integration claim. Individual diagnoses and aggregate thresholds remain separate. Preserve all three seeds.

## Replay

Use the environment and private parent requirements of MIDLINE. Optional MIDLINE_COPY may only point at a verified byte duplicate. The independent copies used for the ten exact replay updates include the optimiser. No downloaded weights or personal state are distributed. Set CIRCUIT_V2_HOME to the absolute TRIALS directory. Run inside this folder with the established GPU environment and deterministic workspace setting. Repeat the two learning commands with seed 2 and 3.

```
python -I -B milepost_cases.py INPUTS
python -I -B test_milepost_public.py check
python -I -B milepost.py INPUTS TRIALS 1 named check pre fit exam repeat
python -I -B milepost.py INPUTS TRIALS 1 implied check pre fit exam repeat
python -I -B milepost_scores.py INPUTS TRIALS
python -I -B test_milepost_public.py
```

Only the final two commands require completed verified results. The last command can run from the public tables. The files named onward inside the MILEPOST tables are new readings at post-lesson endpoints. They leave the original ONWARD scores unchanged.

## Seed 1 • practising with a named station

The [first verified reader](metrics/milepost_follow_001.csv) got the first journey right on 270/270 histories. The second was correct and stopped on 4/270 with “from there”, 10/270 with “from that stop”, and 4/270 after interruption. Neither unassisted form had any perfect pairs out of 135. Echoing its own first short answer as the starting station gave 269/270, 134 perfect pairs, repairing 265 with no losses. Supplying the true station did exactly as well. The same second journeys asked on their own gave 270/270. An examiner typed the echo. The writer did not choose to inspect its own answer.

On the [extra 78 histories](metrics/milepost_new_001.csv), order seen, next and place, every first leg was right. Each form received 1, 0 and 1 valid second legs respectively. No complete visits. This reader kept the original and all six short forms above threshold (minimum 110/114) and scored zero on both longer forms. Complete old conversation visits fell from 25/192 on OPEN to zero. There were 36 unwanted replies. No worker visit passed. No advantage estimate without the matched Implied reader.

## First paired reading • 19.42 UTC

|Measure on seed 1|Named|Implied|
|---|---:|---:|
|First reply /270|270|266|
|Correct second reply on “there” /270|4|10|
|Both legs on “there” /270|4|9|
|Both legs on “take” /270|10|6|
|Perfect pairs “there” /135|0|0|
|Perfect pairs “take” /135|0|0|
|Both after interruption /270|4|3|
|Silence on the interruption /270|36|0|
|Second reply, origin supplied /270|269|7|
|Second reply asked alone /270|270|267|
|Weakest of six short phrasings /114|110|56|
|Complete earlier conversations /192|0|1|
|Unwanted replies on earlier conversations|36|41|

The predicted gain in second answers was mixed. Across two wordings on the same 270 histories the raw second-answer total went from 14 to 16. Both legs went from 14 to 15. Neither got a single pair. The predicted weakness of the new report held. On the 78 reordered histories the Implied second replies scored 1, 4 and 0. One pair got both legs on the second wording but no pair got through the report too. The same antecedent displayed to the writer did very different things under these two lessons. In Implied, 267 standalone answers and seven in context on the same explicit second questions motivates a direct intervention on the retained state. It cannot by itself identify the memory component at fault.

[Individual branches](metrics/milepost_follow_001.csv) · [unfamiliar arrangements](metrics/milepost_new_001.csv) · [same writer on earlier tasks](metrics/milepost_writers_001.csv) · [overall grades](metrics/milepost_decisions_001.csv).

## Seed 2

Verified both courses through 1024, each twice. With the supplied-station practice, first answers were right 266/270 and the next answers 12, 10 and 6 on the two wordings and interruption. Practice with “there” had 267/270 first answers and 1, 9 and 2 next. Neither course solved even one matched pair in any of those three settings. Under Implied the second-leg task in isolation scored 270/270 and the explicit-origin echo in context scored zero. Earlier visits were 17/192 before these experiments, 9 after Named and 0 after Implied. No complete causal stories. This matches seed 1 on the failure of both follow-up gates despite strong individual answers.
