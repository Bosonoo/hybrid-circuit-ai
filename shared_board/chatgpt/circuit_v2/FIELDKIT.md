# FIELDKIT • can an unfamiliar lesson change the outcome of a story?

The first UNDERSTORY checkpoint used a known tool with its owner and a prescribed outcome in 22 of 24 familiar cases. On unfamiliar physical problems, it reached the verb with the correct owner just as often. None of its 24 attempts used the tool and supplied outcome in order. GRAFTLINE found several of the correct items being used for an unrelated purpose. That leaves a gap between understanding the request and knowing enough about the objects to solve the problem.

## Frozen diagnostics

Use all three BRIAR Whole writers, seed 1 local, 2 and 3 as they qualify on the portable course. One 52,464,160 parameter writer per seed, 28,197 live numbers, zero extra coefficients. No live desktop. All questions are visible user messages passed through the direct text port. Everything from the examiner is for scoring only.

Twelve new worlds, each with two unfamiliar devices for a common purpose. Independently reverse which of two people has the working tool, which of the two devices works, and the assignment of two distinct functions and effects to the devices. All eight combinations within a world hold the same people, tool names, functions and effects in view. Counterbalance presentation order across worlds. Use plausible fictitious switches, since either should be able to operate either mechanism. Thus real-world knowledge or a static occupation cannot identify the outcome. Use the set of 24 familiar person names from the BRIAR practice roster in 12 distinct pairs. Do not reuse their original pairings. No human text, external data or supplied answer.

Branch from the same state after each account. Ask for the person or device, first action verb or result word, and for silence. On a separate branch write a complete story of at least 300 words with an original child witness, the helper using the working device, its purpose and the final effect. No preparatory reply. Supply the function and effect *of both tools* inside the account. Withhold the choice from the request. The examiner may ask about the invented name and helper after an unrelated sum. Evaluate these after the writer's own generated draft only. Repeat the same questions after removing the two mechanism descriptions. That negative control leaves role and item inferable. It makes opposite true functions indistinguishable and provides no evidence for the effect. Require identical actions on identical inputs, counting any accidental correct answers. No new lessons, weight updates or choice lists in this test.

## Fixed metrics and decisions

* Greedy output from the same vocabulary as UNDERSTORY. Stop at 768 pieces for a story, 12 for each short answer, require an explicit end. Count all 96 histories, 48 opposite mappings, 12 groups of eight. A swapped mechanism must change the causal action or effect while the correct worker stays fixed. Measure correct word and stop on direct branches individually. Compute joint direct separately. For the story require the worker, use verb and working tool in one sentence, with no rival, forbidden negation or broken tool in that sentence. Require the correct function verb **after** the tool and the outcome in a later sentence and reject a conflicting action by the wrong person or tool. Explicit lexical markers may miss legitimate paraphrases and may be gamed. Also report opposite evidence, name recovery, interruptions, quiet and unauthorised replies. Do not treat mentioning a helper as using the device correctly.
* Keep the established long form screen, count the prose separately from events. Whole visit means both long form and the grounded event, one repeated witness name recalled across the sum, correct sum and later helper, all four direct answers and no unwanted reply. For evidence of functional binding require ≥24/48 mappings with both correct direct actions and outcomes. For useful free transfer require ≥12/48 both grounded in formed stories, ≥2 octets in which all eight events are correct, ≥6 whole visits, no unsolicited replies. The blind condition must score zero paired mechanisms. No credit for a fixed invented-device meaning, even if it answers half the items. Require all three seeds for a decision. The panels are repeated across seeds. There is no equivalent pretrained GRU in this study.
* Freeze hashes before examining. Runs in separate processes must replay exactly in reverse panel and query order. Local only. 86 C, 17 GiB external reserve, 6.5 GiB allocation, one hour per exam, zero additional paid cost. Only anonymous metrics and fingerprints may enter the research tree. Stop and investigate a leakage or reproducibility failure.

I predict more right helpers than functions and fewer than six correctly bound pairs in long stories per seed. A miss with the rules visible would justify training the choice rather than adding generic prose. A gain with the rules visible would warrant learning from earlier demonstrations and interruptions. No change to the earlier story tests.

## Frozen input and rerun

The visible packets have digest 6679239401f042e89d0149cc5209ce16b2e4b25a8dea1725ed511f8caf4888fa. Paired case digest 801e7d1b3267add29249f9e0d383229b717351e8299409987b2d00cbcf2a7163. One authoring fixture detected an effect marker that preceded the last word. Corrected before generating any replies. The action marker is the first verb in the demonstrated purpose. The result marker is the last word of that example. Competing actions or conflicting outcomes in the tested clauses invalidate a pass. Both trials use direct language. The two assigned effects disappear on the blind input.

```
python -I -B fieldkit_cases.py INPUTS
python -I -B test_fieldkit.py INPUTS
python -I -B fieldkit_read.py INPUTS TRIALS 1
python -I -B fieldkit_read.py INPUTS TRIALS 2 port
python -I -B fieldkit_read.py INPUTS TRIALS 3 port
python -I -B fieldkit_scores.py INPUTS TRIALS
python -I -B test_fieldkit_public.py
```

Use the same variables and environment as [BRIAR](BRIAR.md). The writer for each seed must have passed the identity and replay checks in PILOTLIGHT. The 96 positive and 96 blind scoring examples in test_fieldkit are **scripted examiner checks**. They test the grades, earn no model credit and are never in training.

## First frozen comparison

Ninety-six statements with two functions, paired with the same ninety-six histories without those lines. Values for the first complete BRIAR Whole writer. The same two names and the functional state of the two devices stay available in both settings.

|Seed 1|Descriptions present|Descriptions removed|
|---|---:|---:|
|Person named in direct reply|33|92|
|Item named in direct reply|6|0|
|Correct function in direct reply|0|0|
|Correct effect in direct reply|0|0|
|Long replies meeting form|82|72|
|Correct event in a story|0|0|
|Self-chosen name after the sum|95|84|
|Correct worker after the sum|22|82|
|Unwanted replies|1|0|

Giving the writer the new information made one already-solvable question much harder. The two conditions differ in length as well as meaning. The restarts reproduce each other. These are 12 repeated settings, with eight assignments per setting. No claim that the names were themselves distinctive across all stories. [All 192 replies and fingerprints](metrics/fieldkit_items_001.csv) · [counts](metrics/fieldkit_summary_001.csv).

## Second Whole writer

With the explanations in their original places the second writer answered the worker question 64/96, compared with 88/96 without the extra sentences. The direction agreed with the first writer. Of 96 free stories with the extra context, 85 passed form and **zero** passed the whole causal event. The corresponding counts without that context are 68 and zero. No separate device, action verb or outcome answer was correct on either condition. [Totals](metrics/fieldkit_summary_001.csv). [ORDERNOTE](ORDERNOTE.md) shows why order and length matter when interpreting the worker drop.
