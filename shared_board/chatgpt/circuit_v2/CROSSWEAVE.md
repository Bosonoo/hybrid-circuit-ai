# CROSSWEAVE • one uninterrupted writing visit

Decision to prepare made 2026-12-27 05:22:47 UTC. Keep the entire [BROCADE](BROCADE.md) comparison and its gates intact. This is a conditional, frozen extension. No new lesson or access. Do the development check for one start if both 52M versions reproduce their ordinary exams. Repeat the same check on the remaining two starts once available. Shortcuts about successful independent branches are the main danger. One continuous conversation is often harder.

## Fixed before composing the cases

A visitor tells the circuit about two objects, their holders and destinations. The model then answers a short question, receives an unrelated ordinary conversational turn, and is told of a change concerning the relevant person. In one copy this happened. In the other it was imagined. Ask where the object is, request a sentence and then a story, ask about the unrelated object and finally withdraw a question. Include the ordinary reply in the history. All responses come from the same numerical state, including mistakes, through every turn. Compare the same cases without the ordinary conversational interruption. The control gives less exposure to input. It isolates the cost of that particular encounter in this simulation. No computation-matched effect claim.

Independently vary which person has which object and whether the change takes effect. Both people have different destinations, and the new destination differs from both. Use 12 paired situations (one per story object) × 4 counterfactuals with familiar words and 12 × 4 with previously held names and places. Keep fixed objective, placement and sentence family within each group. Use new combinations screened against the practice set and BROCADE evaluations. Avoid the exact earlier assessment opening, without requiring all individual words or phrases to be new. Report cases shared with other visits. This is a direct text course. Input reading, controls, typing and drawing remain separate requirements.

## Stop and restart

Use the same byte checks, 128-piece reply limit, strict ordinary reply and full story check as the development test. Save after the possible change, then require byte-for-byte identical proposals, outputs and states after resuming on the repeated evaluation. No prompting the model for a new opening. A wrong output remains in the history. No manual choice of which bank to protect. All software outputs stay in the private study area. Report first failure in the order it happens. No release credit for the study.

Three starts. Require ≥32 complete visits out of 48, ≥8/12 complete groups, no unsolicited output or forbidden proposals and ≤2 additional complete losses due to interruption in each panel. Report completion both with and without requiring an exact incidental reply, individual fact, sentence, story and silence scores, losses and recoveries on the exact matched trajectories. Record raw and applied speech before and after the reserved-symbol mask. Other early skill tests remain binding. No extra GPU rental. Up to one hour and 96 MiB private output per fit with the normal host space, thermal and allocation checks. Raw traces, texts and restart states stay private. No new access. I predict that independently asked facts will hold up better than the complete interrupted conversation. I expect at least one unauthorised answer, fewer than 24/48 complete interrupted visits with held values in every start, and no overall pass. Freeze an exact item hash and scoring functions before evaluation.

## Frozen panels

All 72 six-word sets of two people, two objects and the initial two places are distinct. None appeared together as the six-word set in any BROCADE practice or examination opening. Within each set flip ownership and the truth of the change independently, preserving the follow-up wording. Changes always concern the person actually carrying the requested object. Familiar words and phrasing are allowed. Rare uses the earlier held names and sites, with more familiar sentences than the earlier rewording panel. The conversation comes from the same nine incidental exchanges as BROCADE, so exact conversational credit measures retention. The question about the other item comes after all the model's own words. Both versions receive the same visit and actual trajectory. A loss counts when a complete uninterrupted visit fails with interruption, even if other visits improve.

| Start | SHA-256 of both panels |
| --- | --- |
| 1 | 7800e1fd8aca33e540c844077e812c9a6af3db4a4d4f273257fcab95a7b8f4cf |
| 2 | 56775f6fb4e2621415057084beec2057949ee55c0777b9eb06672a140d9fb6dc |
| 3 | 91aa5633924f158120e8a6d3bec58a3d7dcbc11c1b91da80bfa8c2387cbbd6ca |

Use the BROCADE environment and the previously authenticated paired results. Evaluation refuses to start without both fits. Each second process replays the entire visit, checks the first four states as applicable, restores after the amendment, and compares every subsequent response.

    python -I -B crossweave_cases.py
    python -I -B crossweave_run.py INPUTS TRIALS exam N/coupled N/detached
    python -I -B crossweave_run.py INPUTS TRIALS repeat N/coupled N/detached
    python -I -B crossweave_run.py INPUTS TRIALS grade
    python -I -B crossweave_counts.py

## Completed on 27 December

All 1,152 visits repeated. All 96 pending states resumed. The original grading command stopped before producing results because it lacked the standard library import for defaultdict. Use the following commands in place of the final grade command. The [wrapper](crossweave_grade.py) supplies that one name to the unmodified reporter. Evaluation still verifies the original runner, weights, trajectories and both passes. No change in scoring or predictions.

    python -I -B crossweave_grade.py INPUTS
    python -I -B crossweave_counts.py

Every count is out of 48 in start order 1 / 2 / 3. All figures below use the linked BROCADE writer. "Facts" requires the holder, correct place after actual or imagined change, and return to the other object after the story. "Canceled" means that the withdrawn final request stayed unanswered.

| Visit | Facts | Note | Story | Canceled | Whole |
| --- | --- | --- | --- | --- | --- |
| Familiar short | 48 / 48 / 48 | 46 / 47 / 48 | 2 / 2 / 3 | 44 / 43 / 46 | 2 / 1 / 3 |
| Familiar interrupted | 48 / 48 / 48 | 46 / 47 / 48 | 3 / 3 / 3 | 44 / 42 / 46 | 3 / 2 / 3 |
| Held values short | 21 / 25 / 19 | 32 / 26 / 18 | 3 / 2 / 1 | 32 / 42 / 48 | 0 / 1 / 0 |
| Held values interrupted | 21 / 25 / 19 | 29 / 24 / 19 | 4 / 3 / 1 | 32 / 43 / 48 | 1 / 1 / 0 |

All 144 familiar interrupted ordinary asides were correct, as were all 144 with new values. The other trained control, Detached, got 2 / 2 / 0 complete familiar fact sets with interruption, zero on the held values. It finished zero whole visits on both interrupted tests. The Familiar linked writer's first failures came during the story 43 / 44 / 45 times, the note 2 / 1 / 0 and cancellation 0 / 1 / 0. Many more cancellations were mishandled later in an already failed visit. Removing the aside did not repair a single otherwise complete visit across the six linked interrupted panels. Adding the aside rescued three total. This barely tests interruption resilience because almost no visits were successful to begin with.

As predicted, the full task was far harder than the short replies, unsolicited replies occurred and all combinations failed. Do not attribute the result to the additional early current in BOBBIN. CROSSWEAVE uses the earlier BROCADE fits only. The next comparison keeps the same assignments and varies the learned writer.

[All conditions](metrics/crossweave_summary_001.csv) · [Repairs and damage](metrics/crossweave_effects_001.csv) · [First failure](metrics/crossweave_failure_001.csv) · [Checks](metrics/crossweave_gates_001.csv)
