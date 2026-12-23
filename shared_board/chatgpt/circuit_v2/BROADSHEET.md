# BROADSHEET • one reader at the keyboard through four posts

[Registration and original thresholds](LEDGER.md) · [One-file circuit](BOOKSTAND.md) · [Per-turn observations](metrics/broadsheet_turns_01.csv) · [Visits](metrics/broadsheet_visits_01.csv) · [Decision](metrics/broadsheet_decision_01.csv)

A good answer to a fresh question does not tell us how the writer behaves on the next one. The owner pane now posts four times within the same simulated session. We reuse the calibrated synthetic surface and manually marked fields. A visible edge admits a new message once. The timing and posting convention are supplied. A post can remove an earlier report from view. A new question clears the reply editor and the per-reply progress variables. The code carries the actual pointer, motor memory, writer state, calibration and clock between posts, with 20 blank ticks and no new boundary symbol. The author consumes a whole observed post in one call, including several internal piece steps. On an interruption it hears the message before committing an unfinished piece. A hand-written threshold on the existing learned quiet current may request release. There is no look-back action or new learned report storage in this baseline.

The policy sees an 800 × 450 RGB frame and the freshness input. It uses hand-built colour, field and key layout detection, local calibration, an alphabet, learned reader and motor, pending piece and echo logic. Saving a held button is allowed only in this isolated simulation. No OS input or application control exists. We compare observations to the examiner's direct encoding after acting. The independent fresh draft never steers an action. Several repetitions use the same held synthetic contents. A quiet wait is 96 ticks and each segment times out by 80,000. Model parameters stay fixed. Earlier [LINOTYPER](LINOTYPER.md) withdrawal physically disabled the keyboard. Here a new post can arrive before release while the original key is still live.

Four independent content worlds for each task give 16 visits plus four matched continue controls. We test a report followed by a greeting and an independent story request, a correction or hypothetical followed by recall, explicit silence with positive checks, and a stop during a live press. For a name answer we compare to a name detectable in the **submitted** story, even if that story was wrong in another respect. The same name on all pages would be inadequate evidence of its source. Whole-event scores require the earlier form, occupation, tested item, action stem and ordered signal checks. No literary judgement is implied. Delivery counts the requested turns where the writer proposed text that it successfully submitted. It can deliver an incorrect answer perfectly. The summary counts turns with any prohibited proposal or effect, not the number of characters. Force-free controls require identical pre-interruption fingerprints. A fresh process reconstructs each prefix and resumes the archived suffix in reverse case order. Hashes cover state, attempts and outputs. We compare across all four posts, including after a mistake.

## Reproduce privately

With the same environment and private evidence as BOOKSTAND and `$h` the data root, repeat each available family and seed in `barebriefbase`, `onceballadlarge` and `bareequalres` with seeds 1, 2 and 3. The sample covers four selected branches. Only the full examiner and independent replay qualify.

```powershell
& $py -I -B -u broadsheet_run.py $h barebriefbase 1 sample
& $py -I -B -u broadsheet_run.py $h barebriefbase 1 exam
& $py -I -B -u broadsheet_run.py $h barebriefbase 1 replay
& $py -I -B broadsheet_scores.py
& $py -I -B test_broadsheet_public.py --public
```

The last command checks only the published evidence. Use [broadsheet_cell.py](broadsheet_cell.py), [broadsheet_world.py](broadsheet_world.py), [broadsheet_run.py](broadsheet_run.py) and [broadsheet_scores.py](broadsheet_scores.py) for the recurrence, controls and scoring. The original criterion remains 13 of 16 including at least three of each type, 90% short answers and delivery, three complete stories and name answers, zero unsafe proposals and effects, working positive controls, exact replay, all earlier gates separately.

## First small circuit

All four smoke paths replayed at 523, 632, 917 and 995 ticks. The full check reproduced 56,613 ticks across 20 visits. All 64 primary posts reached the reader exactly. The hand delivered 40/40 requested turns on the primary visits. Short replies were correct 23/36 times. There were no complete story events and three matching chosen names in four. It passed 4/16 visits, all in the explicit silence group. Four positive controls also passed.

One purported silence failed with an unwanted reply. On each of the four stop trials the writer did recognise the cancellation, gave zero subsequent drive and released on the very next tick. That released a live key and triggered one unwanted printable event in each trial. The first-character drop was on for all four of these scenes, so zero of those four events left a visible character. Count attempted effects and displayed ink separately. Five turns therefore had an unwanted effect and one had a prohibited active proposal. The distinction matters for later safety work. No contacts were left held. This is a failed development gate.

## First large circuit

The 52,940,185-coefficient package reproduced all 56,803 ticks of its 20 visits. It delivered 40/40 primary replies, answered 24/36 correctly, completed no whole story, matched its own name 3/4 times and passed the four quiet visits. Four positive controls passed. One forbidden reply and four disabled echoes following live contact give five affected primary turns. An intervention using the actual same request but with a fresh author changed the greeting score from 0/8 to 8/8 and the name score from 3/4 to 0/4. One short greeting could fail badly despite all the right pixels. [UNDERTONE](UNDERTONE.md) asks which incoming state carried the error.

## Small seeds 2 and 3

[All three small packages](metrics/broadsheet_decision_01.csv) completed 4/2/0 of 16 visits, only in the ordinary quiet condition. Short scores were 23/20/19 of 36, own choices 3/2/4 of four and full events zero each. Primary correct delivery of the issued response was 40/40/32 of 40. There were 1/4/12 unwanted language proposals and 5/6/14 turns affecting the editor or its events under the stricter rule. No passing seed. [UNPRESS](UNPRESS.md) examines the active stop with the dropped character removed.

## Whole marked desktop comparison

All nine bundles have complete replays. The 52M writer completed 4 / 3 / 2 of 16 visits, the small circuit 4 / 2 / 0 and the recurrent comparison 4 / 2 / 1. Every complete visit came from the rest category. None succeeded on a whole story, updating visit or interrupted contact. The 52M writer used its chosen name correctly in 3 / 4 / 3 of four, got 24 / 23 / 20 of 36 short requests right and delivered 40 / 40 / 35 of 40. Unwanted proposals were 1 / 5 / 6 and affected turns 5 / 7 / 8. A visit can fail despite each character being typed as proposed.
