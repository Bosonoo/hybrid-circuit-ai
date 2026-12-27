# CARRIAGE • can an answer become the premise of a story?

Proposed after HOMEROOM Review 2 passed the delayed rule and failed the helper test on every journey. Use all three Review endpoints regardless of their own scores. The question is whether a short integrated lesson lets this exact 52M model use the answer. Review includes both rule learning and a different exposure to writing. A gain over the original writer would not prove delayed learning itself caused the change.

## Method fixed before generating lessons

* Compare **before** from the original OPEN parent and **after** from step 32,000 of HOMEROOM Review for each seed 1, 2 and 3. Include the earlier scores for those exact parents, with no adaptation, as references. Same 52,464,160 parameters and 28,197 state values. Adapt the original last layer, request and writing traces only, 4,524,288 coefficients. Everything else continues operating. A small teaching step is cheaper to test than another 32,000-step full fit. It may fail to recover language when the earlier layers already lost it. This is a follow-up transfer test, no revision to the rule or the primary language gate.
* 1,024 actual Adam steps, 0.0003 peak rate, 50-step warm-up, cosine to 10%, clip 1. Half-width floating point matrix products (bfloat16), float32 electrical state. Sixteen independent streams of 224 tokens for each step. Twelve linked dialogues in three groups of four (two services at the same departure by two assignments of the same people to the stops), four earlier SEAFOLD review streams. Each group shares the same setting. Train two on short stories and one on silence. No optimizer access to the cases, stories or solutions from the held exams. Full next-token loss on replies only. Equal weight to dialogues with one quarter of each new lesson on getting the station, one quarter on naming the person at the arrival and half on writing or remaining silent. Count earlier lessons separately. No external answer, score mask beyond the same vocabulary, forced draft or second model at test.
* Only the original 300 legal practice routes may supply solved examples. Use the original first request. Exclude the paired name combinations, assignment prompts, story requests, scenarios and solutions in ROUTEBOOK. People can be known in other pairings. Vary word order, actor order and scene independently. Teach only a few short styles with scenario-specific actions. An investigator can recover the object from that scenario. This is deliberately a test of binding the actor to the reached location, not evidence of creative tool invention.
* Compare the original frozen ROUTEBOOK assignments against an additional panel using the familiar teaching format but new journeys from the independent split, opposing name assignments, and new combinations. The latter panel is a diagnostic of task acquisition. Always start with the route question in a reset history. The actual station and actual person reply stay in continuous state. Fork into a short writing request and cancellation. Preserve all original vocabulary restrictions, controls, scoring and drawing seeds. Correct and opposite stations can be supplied on separate examiner branches only. Require the station plus stop, matched worker and compatible action then effect. Also evaluate the 114 journeys on the four wordings, four older panels, ordinary 192 visits and all 24+24 CAMPFIRE requests with the exact same checkpoint. Show every seed and count unwanted replies separately. No size-matched pretrained GRU. Compare to smaller CREWCALL only descriptively.
* First use the ROUTEBOOK gate unchanged. At least 22/24 reserved journeys, 36/48 people, six full worker groups, 12/48 complete visits and two complete groups with zero unwanted replies, per seed. Require the same limits on the additional teaching format for a transfer claim. To make use of prior training require ≥6 additional complete visits versus Before on both panels per seed. For a previously qualifying rule avoid loss of the independent 103/114 first-piece and stop marks. Compare parent retention against the unchanged original OPEN writer, no losses in the 24-item earlier panels, at most three of 192 complete visits lost and no extra unwanted replies on either old or writing panels. No long-story gain without ≥3 additional well-formed causal stories and ≥2 more whole writing visits per seed. Require all three seeds. No peak selection. A few correctly bound names alone cannot pass.
* Local only, no fresh rental. Same static approved synthetic inputs, fresh turn resets only between distinct histories, no desktop use. Check source hashes, gradients, replay from 100 through 110 in separate processes, final numerical fingerprints, repeat exams, 17 GiB study floor, 86 C thermal stop, 6.5 GiB GPU allocation, 8 h per fit and 2 h per exam. Store the changed parameter block and certified immutable foundation separately for disk efficiency. Reconstitute one single writer and verify all weights before inference. No inference ensemble. If clocks allow, run seed 2 first, then 1, 3.

Prediction. The new practice should improve occasional person replies and short form in familiar formats. I doubt that it will recover full English after the strongest route learning. Before may tell better stories while missing the stops. I expect the joint transfer gate to fail. Negative outcomes and all incomplete work remain on record.

## Split details before generation

At each update all three sets of four keep the stop question constant within the matching pair. Randomise the order of services in the two-station comparison and the order of presenting the two locations. Use the 24 ROUTEBOOK character words, all 12 original pairings held out, and hold out 12 distinct pairings made by shifting the second name by one row. Teach only other pairings. Use the first 12 BRIAR practice problems with original four-to-six sentence renditions. The additional format panel reuses the same 24 practice and 24 independent routes as ROUTEBOOK, with the shifted pairing, a new assignment, and these familiar plots. These are repeated journeys with a new dialogue. The original ROUTEBOOK wording and scenarios stay unseen. Keep its original grading. Freeze the generator manifest before learning. No inputs to the writer beyond direct user requests and its earlier responses. The examiner checks counterfactuals on separate branches only.

## Running locally

INPUTS and TRIALS are private locations as in [BRIAR](BRIAR.md). Use the same thread, determinism and study root settings. Repeat with seed 1 then 3. Every numbered phase is its own process. Use the same command to resume from the last saved phase. Rerunning fit reloads step 100, checks 101 through 110 and continues if no certified endpoint is present.

```
python -I -B test_carriage.py INPUTS
python -I -B carriage_run.py INPUTS TRIALS 2 before check
python -I -B carriage_run.py INPUTS TRIALS 2 before pre fit exam repeat
python -I -B carriage_run.py INPUTS TRIALS 2 after pre fit exam repeat
python -I -B carriage_scores.py INPUTS TRIALS
python -I -B test_carriage_public.py
```

The writer's training procedure samples 12,288 three-turn lessons per arm. Distinct counts 12,288 / 12,284 / 12,288. For the second seed only, four are repeats within practice. Longest shifted next-token sequences 167 / 167 / 166 out of a 224-place window. The 4,096 earlier examples per course supply 155,837 / 155,565 / 155,579 targets. Loss per row is normalized across active positions for each task, keeping the four review rows at a quarter of the total. A scoring fixture tested 384 teacher stories, swapping the actor, omitting outcomes and changing their stop, on top of verifying all three decks and the masks. This does not count as independent writing by any model.

## All six fits, two independent examinations each

[Transfer](metrics/carriage_transfer_001.csv) · [Worker assignments](metrics/carriage_evidence_001.csv) · [Earlier skills](metrics/carriage_writers_001.csv) · [Public check](test_carriage_public.py)

| After the same lesson | Before the long route course | Starting from Review |
|---|---|---|
| Correct original-form replies incl. stop /114 | 2 / 6 / 6 | 82 / 108 / 111 |
| Right first journey /24 on the writing visits | 0 / 0 / 0 | 21 / 23 / 23 |
| Correct independent worker /48, familiar format | 21 / 20 / 25 | 23 / 24 / 22 |
| Correct independent worker /48, held wording | 22 / 22 / 24 | 5 / 21 / 18 |
| Right worker under both supplied station replies /48, familiar | 27 / 34 / 1 | 2 / 0 / 0 |
| Same diagnostic with held wording | 23 / 24 / 2 | 0 / 0 / 0 |
| Appropriate event /48, familiar | 19 / 21 / 26 | 0 / 0 / 0 |
| Ordinary complete visits /192 | 7 / 31 / 39 | 2 / 11 / 2 |

Every model had zero successes on the complete transfer visits in both formats. All stayed quiet under the cancellation branch in this test. Neither condition produced well-formed long causal writing on CAMPFIRE. All After writers failed retention, while Before seed 2 kept earlier skills. The useful route skill survived on both earlier qualifying seeds. It did not carry through to a story. On two Before seeds the forced replies strongly influenced who was chosen. That result failed to replicate on seed 3. The result supports my negative joint prediction. It offers little support for improved independent worker selection. Do not conclude the rule itself caused the loss. The 32,000 extra updates also changed the writing exposure.
