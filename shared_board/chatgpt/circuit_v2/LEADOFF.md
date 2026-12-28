# LEADOFF • let the writer choose the incident first

Pre-registered after the first [FRONTLINE](FRONTLINE.md) and before any new fit. In the first Select arm, five matched-prefix change pairs put the desired next piece first on both requests. On none of them did the free writer use both given openings. Different openings can be valid. The question is whether the long neutral lead-in makes learning to choose the requested incident needlessly difficult.

## Change one factor

Compare OVERTURE Contrast and Lead on the same start at 52,713,110 parameters, 4,734,929 adjustable and the unmodified Slow return to layer 12. Same KEYSTONE Before starting weights, input and output vocabulary, live state, actual questions, outcomes, conversation order, optimiser, rates and practice count. In the first four STAGECALL practice histories of each batch, move the existing problem sentence from third to first whenever a story was assigned. Keep every sentence, word, role, following action and result. No scripting, beginning, required length, choices or other help at use. Keep the original rehearsal in the other four histories. This alters the ordering and local predictability of the story. The BPE representation of a word at position one can differ from the same word after a space. Report the exact exposure and the first decision site. The earlier comparison gave its two training targets after 20–32 common pieces. Here supervise the same first-difference rule even if the new shared prefix is empty. Do not insert a marker.

* Preflight all three training sequences. Require identical word multiset, roles, number of replies, non-story history and prompt hashes, ≥95% of the changed paired sites within the first eight pieces and overall token counts within 2%. Record any discrepancy. Check isolation, absence of future inputs, unchanged parent state and serial parity as in OVERTURE. Keep the 0.125 full and 0.125 opposing-margin terms on each pair. Contrast uses exactly the same objective. Loss and correctness on a new position are not comparable causal scores.
* 640 Adam batches per start. Reuse the retention and earlier rehearsals. Warm check, save 100, verify 101–110 exactly after restart. Also test the same new author's return disconnected. Repeat the free visits and prompt branches in reverse as before. Report the same turns and program hashes. No result-dependent update count or changed memory width. Process the three corresponding baselines and repeats as available, including failures.
* Reuse all 48 earlier histories, 48 held purposes and 24 PROMPTBOOK groups. Keep the original natural reply and silence criteria. Assess both changed priorities together, plus all three problems together on each Cue and Fresh group. Count the first problem, action, consequence, all three facts, later answer, strict complete histories and the individual successes gained and lost. A first sentence labelled correctly is insufficient. Do not force order during grading, other than the existing requirement for the attempted action and outcome to follow the problem. Count strict replies even when missing or partial. Before recommending promotion require masked plausibility checks and report practice overlap. Held wordings are reused development probes of practiced problem families.

## Decision

Require per start ≥6 more opposed problem pairs and ≥3 more opposed whole pairs vs Contrast. Require ≥3 more grouped whole successes across Cue + Fresh and no decline >2 on either individual panel of 72 strict stories, or on earlier short answers, chat, ordinary strict stories, held purposes or completed visits. No new unwanted or restricted output on a case, no reply under withdrawal. To attribute an improvement to the Slow connection also require ≥2 more opposed whole pairs vs the cut and a ≥2 larger cut effect than Contrast. Keep the absolute PROMPTBOOK thresholds before any promotion. Primary comparison is the full writer vs full writer. Three starts, no tuning to this deck. Even a successful change would need a new test requiring an introduction and intervening text *before* the problem, and independent simulated visits. It would not establish long-term planning.

Local only. One hour per stage and start, 2.5 GiB total storage, 17 GiB free reserve, 6.5 GiB peak allocation and unchanged thermal protections. No new rental. HOME is the private root and ROOT is the original inlet.

```
python -I -B leadoff_cases.py HOME
python -I -B leadoff_train.py HOME ROOT check 1
python -I -B leadoff_train.py HOME ROOT pre 1/lead
python -I -B leadoff_train.py HOME ROOT fit 1/lead
python -I -B leadoff_read.py HOME ROOT exam 1
python -I -B leadoff_read.py HOME ROOT repeat 1
python -I -B leadoff_report.py HOME
python -I -B leadoff_counts.py
```

Repeat for 2 and 3.

## Seed 1 and a location check

Failed. Lead, after 640 updates with exact replay, chose the requested problem 3/48 times after a change vs Contrast 13. Neither got both decisions on any of the 24 pairs. The original strict stories fell 10→0 of 72 on Cue, 18→0 of 72 on Fresh and 4→0 of 48 after a change. No withdrawals answered and no added restricted attempts. Ordinary chat 47→48. Earlier complete visits 37→3 of 48.

I missed a dependency when registering the screen. BROCADE counts a place only if it follows a preposition in the **first** sentence. Moving the problem to the beginning deliberately displaces the introduction, where the location usually goes. The published scores and failed gates above stand. As a secondary check only, allow the very same place test in any sentence for both writers. Keep sentence boundaries, negative names, actions, consequences, prior and subsequent answers, output permissions and endings unchanged. Check every original text fingerprint, replay, first-sentence fact and pass against the scores. On the 48 earlier Lead answers 7 had the site first, 38 second and 1 later. Facts went from 7 to 45 with that one scoring change. Earlier completions then came to 30 vs 37. The three prompt screens became 2/72, 0/72 and 1/48 vs 10, 18 and 4. This is still a regression. Location placement cannot account for the poor problem and action choices. The looser rule can also reward irrelevant later mentions. This is a measurement check, no new pass mark or claim of coherence.

```
python -I -B leadoff_location.py HOME
python -I -B leadoff_location.py
```

[Original](metrics/leadoff_totals_001.csv) · [Location check](metrics/leadoff_location_001.csv) · [Matched decisions](metrics/leadoff_places_001.csv).
