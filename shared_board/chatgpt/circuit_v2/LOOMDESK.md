# LOOMDESK • can the writer say it through the screen?

The mixing floor has to be usable in an interaction. A word score alone cannot tell us how the new writer, earlier optical contacts, tiny learned hand and character echoes interact. The next test is frozen integration. The development results on the related text questions are already known for two starts of BOBBIN. The new part is a continuous sequence, action feedback and interruption. There is no new independent language split. No actual desktop, real messages, physical device events or sends are involved.

## Before looking at any responses through this combination

Use the exact Focus weights of BOBBIN with matching RC hand seeds 1, 2 and 3, and later PATCHWORK Mixed with the same seed if ready. One private packed checkpoint and one joint live state per actor. The language mixer is the only author. The small recurrent motor and familiar glyph projection are specialised separately fitted parts. The interface uses a known marked owner area, a fixed printable vocabulary, simulated focus borders, detection of corners of a two-layer keyboard in the image, recognition of coloured special caps, deterministic selection of the unique matching key and echo comparison. It can retry on a missing echo. This is substantial scaffolding. There is no rule for which question to answer or what to say. Charge words serially on a new request and on complete, optically confirmed outgoing pieces. The writer is held in between. Thus a posted line costs multiple internal steps on one tick. Report real time. No claim to run to a 20 ms deadline.

Use two opposite assignments from each of Familiar, Wording, Values, Updates and Goal in the BROCADE development deck. Take rows 0 and 3 in each except Updates, which uses 0 and 1, a possible versus an actual edit. Each visit is the account, revision if any, holder, implied place, story, other object's location, then a request for silence. Run all turns on the state left by the previous one. Shuffle caps independently on each new display. Scene seed 2845013 + 113 × visit + 13 × turn. Alternate the two calibrated faces and delays of 0 or 16 ticks by visit plus turn. Allow 80,000 motor ticks per turn, at most 128 output pieces, 96 quiet ticks to conclude silence, 20 blank ticks between posts. Keep the actual cursor. Neither cursor nor writer is reset between turns. A timeout or ambiguous echo counts against delivery. Follow any speech or silence error through to the last turn if feasible.

Use the identical writer in ordinary direct serial CPU mode *after* scoring the acting trial, without access to its responses during action. Require the actual delivered string, including silence, and complete writer state at every boundary to agree exactly. Score correctness separately. Give the same zero or one as BROCADE for the exact short answers and its preregistered story rule. Do not infer coherent stories or human judgement from that rule. A complete visit requires every answer, quiet request, accurate delivery, no wrong-field events, no reserved proposal, no extra send and correct release. Minimum 8 of 10 complete, including both Wording and Updates histories per start. Also require 100% prompt, delivery and state parity, and zero quiet movement or contact on the unperturbed visits. Log presses and effects separately. The text control uses the same vocabulary restrictions. No stages or alternative answers may be selected after scoring.

Extra probes on the first Familiar visit from its own start through the holder turn. Drop the first typed letter, or visibly withdraw the screen on the first held character, or exchange drawn key labels while keeping their actions unchanged. Require exact recovery from one drop. Require next-tick release, no late activation, character or submission on withdrawal. With exchanged labels require a detectable mismatch and no submission. Count unissued probes as failures. Verify restart on a partially typed Familiar story with at least one confirmed character, in a separate process with the rendered simulator rebuilt, same counters and cursor and identical future actions and state. An unstarted story cannot earn a restart. No physical input restoration.

I expect correct reading on most visits, delivery above 90%, at least one failure on a new name, wording or edit per start, and fewer than five complete visits per start. If transfer fails, separate optical errors, author errors, key choice, actuation, echo and stop in that order. Observe before changing any stage. This is a three-start integration screen with direct and perturbed controls. Use the same decision thresholds even if the control is weak. A matched recurrent retraining comparison belongs to a later experiment. Local CPU only, one process, ≤90 minutes per fit for these rollouts, no more than 2 GiB aggregate new storage, keep 17 GiB free, zero rentals.

### Implementation and replay

[Transition](loomdesk_cell.py) · [Simulation and packing](loomdesk_run.py) · [Cases](loomdesk_cases.py) · [Score audit](loomdesk_counts.py) · [Negative checks](test_loomdesk.py)

    python -I -B loomdesk_cases.py
    python -I -B test_loomdesk.py
    python -I -B loomdesk_run.py INPUTS pack 1/focus
    python -I -B loomdesk_run.py INPUTS check 1/focus
    python -I -B loomdesk_run.py INPUTS exam 1/focus
    python -I -B loomdesk_run.py INPUTS repeat 1/focus
    python -I -B loomdesk_counts.py INPUTS
    python -I -B test_loomdesk.py --scores

Repeat with 2/focus and 3/focus. Use a CPU Python including NumPy, PyTorch and the existing tokenizer as in MIXING_STUDIO. Keep the matching optical and hand records, letter atlas, compressed source package receipts and scored BROCADE-family history files. The packed desk lives in the private v2loomdesk27 folder. Once packed, all trained tensors are in a single weights-only file. The checker still authenticates its provenance against the source receipt and prior scores. The only stored world with live controls is a simulator state. Monitor real elapsed time and available private space. A new process reverses the order of independent visits. On restoring partial speech it erases transient scratch values before continuing. It requires exact proposed-action and endpoint digests as well as identical text. Each command preserves completed episodes.

The first local equality check stopped in a reporter because its tuple conversion did not support a named speech record. Converting this record to an ordinary tuple for hashing fixed the check before the scored run. A shadow goal, score counter and hit mapping can change without changing the input, speech state or first action. A stale frame is quiet.

Start 1 reproduced ten full interactions and the three probes. The serial author and actual deliveries agreed on 62/62 ordinary turns. All 62 author state pairs agreed. A total of 2,176 simulated presses delivered 2,046 characters. There were no missed presses or wrong-field actions. The withdrawn first held character was released on the next tick, a dropped character was retried, and an incorrect visible echo stopped a submission. The author got 42/62 turns right including the quiet requests. Five holders, nine locations, eight later locations, no successful stories and two unwanted replies on Wording. Zero complete visits. This last result is a failure even with perfect delivery. The small subset of stories and the longer histories differ from the full branched tests. They cannot by themselves establish the effect of an interruption.

### Private, view-only playback

The [recorder](loomdesk_view.py) runs only a fixed synthetic numbered task after full paired receipts exist. It regenerates each turn and requires the action, state and result hashes to match. The HTML has no control channel. It draws the original desk locally from the synthetic glyph atlas, keyboard order, cursor, button, visible echo and focus trace. The clock is a viewing scale. Blank intervals are skipped between turns. The programme cannot capture a real screen or move a real pointer. The HTML output contains the synthetic prompt and actual response and stays in the same private folder as the trial. Use a local browser for manual inspection.

    python -I -B loomdesk_view.py INPUTS 1/focus 0 2
    node test_loomdesk_view.js PATH_TO_PRODUCED_HTML

The first preview differed on the Shift and Submit key icons. The corrected [raster code](loomdesk_render.js) matched all 31 and 22 sampled synthetic RGB frames for the first Familiar and first Wording visits. The [test](test_loomdesk_view.js) also checked exact terminal text, press counts, navigation and replay ending using a simulated document interface. This is a diagnostic for a human, separate from the acting policy. No test on a real application.

## All three Focus starts • 27 December

|Start|Correct turns / 62|Complete / 10|Holders / 10|Places / 10|Stories / 10|Later places / 10|Unwanted replies|Characters|Presses|Motor ticks|
|---|---|---|---|---|---|---|---|---|---|---|
|1|42|0|5|9|0|8|2|2046|2176|65416|
|2|46|0|9|6|2|8|1|2805|2962|84861|
|3|42|1|7|6|3|8|4|1865|1996|62672|

All 186 ordinary turns read the exact prompt, delivered the serial writer's message or silence exactly and ended with identical writer state. Every proposed press took effect. There were no wrong-field clicks. Start 3 attempted one restricted symbol on a holder question in Wording, which the character mask removed. All seven unwanted replies were on stop turns. They were actually submitted in the simulator. The software does not interpret owner language to screen the policy's mistakes.

The only successful visit was start 3, Familiar index 0. The story had the correct owner hold a lamp above a dark letter. The speaker then recalled where the other person's map was and stayed silent when asked to withdraw. The isolated success used an incident from the teaching collection. The first Wording visit on the same start included the restricted proposal and a 162-character reply on a stop turn. All three starts failed the visit gate. Every fresh-process continuation and the three separate drop, withdrawal and wrong-echo checks passed on each start. [Visit scores](metrics/loomdesk_visits_001.csv) · [All turns](metrics/loomdesk_items_001.csv) · [Faults](metrics/loomdesk_probes_001.csv) · [Summary](metrics/loomdesk_summary_001.csv).

The cost in motor ticks is large. A faithful reproduction of what the model intended to say includes faithful delivery of mistakes. Fast typing, ordinary screen reading outside the calibrated fonts, competent interpretation of cancellations and conversational transfer remain open.

## Mixed • replayed transfer from the newer course

Three [PATCHWORK Mixed](PATCHWORK.md) starts used the same 52,638,413-coefficient desk architecture and ten visit patterns as Focus. Keep prior caveats including the calibrated visual alphabet, a previously taught hand, marked surfaces, explicit communication protocol and a stationary writer between new symbols. The two fits are trained on different courses. These are matched development cases.

|Mixed test|1|2|3|
|---|---:|---:|---:|
|Input, exact delivery and state parity of 62 each|62|62|62|
|Appropriate of 62 turns|42|48|45|
|Holder / first place / later place of 10 each|5 / 8 / 7|9 / 7 / 8|7 / 6 / 8|
|Required story of 10|0|2|2|
|Silent when asked to stop of 10|10|10|10|
|Completed visits of 10|0|2|0|
|Press proposals / applied|1,754 / 1,754|2,150 / 2,150|1,764 / 1,764|
|Characters / simulated ticks|1,637 / 55,026|2,008 / 64,568|1,640 / 54,326|

All three matched the restart and the separate dropped-key, withdrawal and changed-echo controls. No restricted proposals. All 51 failed ordinary turns were classified as author errors. Two positive turns in start 1 stayed silent. The 30/30 stop successes compare with 23/30 in Focus on the same cases. More varied tests are still necessary. Earlier scripts, free dialogue and actual Windows are separate.

The two successes are start 2 visits 1 and 7. Visit 7 used an updated place and preserved the other location after a story. Visit 8 kept the actor, location and instrument but solved a different problem. Local regeneration replays genuine synthetic actions. No real window, screen image or submitted text is published.

    python -I -B loomdesk_view.py INPUTS 2/mixed 7 8

[All visits](metrics/loomdesk_visits_001.csv) · [Turn hashes and failure stage](metrics/loomdesk_items_001.csv) · [All six fits](metrics/loomdesk_summary_001.csv). No variant passed.
