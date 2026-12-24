# WRITELINK • Can the two passes guide a sentence?

Registered 2026-12-23 23:48:48 UTC before any new fitting. The first [PAGEKEEP](PAGEKEEP.md) repeat seed produced the same four story texts as the independent [PAGEWIRE](PAGEWIRE.md) double and linked references. All three delivered two of the four requested events under the desk scoring rule. The new circuit answered one of the later character questions with the story's tool. The desk relay starts a spelling at the first piece of the answer. No new impulse starts in the middle of a sentence. [RUSHES](RUSHES.md) found that holding extra currents did little on its own. Test the evidence the circuit can send back while composing each piece.

## Method

* Keep the same 52M linked RATTAN writer and its complete evolving state. Keep the [SECONDPOST](SECONDPOST.md) delayed-loss gate and [KNOTWORK](KNOTWORK.md) recent relationship evidence fixed. Each incoming owner post contributes its own visible characters and ordinary tokenizer contacts. The added persistent field retains up to 131 × 132 values. No self-generated text goes into this field, no examiner roles or requested facts at use time. Internal self-conditioning through the original writer continues. Text fixture only, with no visual keyboard, supplied first-word spelling current, permission override or device. This isolates influence on the author before paying for long desk transcripts.
* From that same clause-by-clause evidence, expose eight first and eight second propagation channels. Learn four normalised mixtures over the channels. Use the original KNOTWORK 131-way mixing and gain, then a distribution for each mixture. Soft, non-binding currents. No word is selected or inserted here. A 64-unit projection gives a bounded, initially zero modulation of the writer's existing 192 currents before they interact with the live proposed next piece. This adjustment persists over the whole reply and can change the verb, device and subsequent meaning. The original writer still learns of the emitted pieces through the ordinary recurrent path.
* Compare the **linked** writer unchanged, **twice** with this path, **once** repeating the first propagation instead of using the second, **current** without carry between posts but with two propagations and **gru** with a recurrent GRU of width 24 instead of the 64-unit projection with the same four distributions. These are controls on the additional path only. Include a matched intervention on twice exchanging its new read current across histories with the same words and opposite ownership. Require a sham exchange to preserve every issued piece. Underlying weights, response channels, practice, full-vocabulary denominator, trials, sampling and initial exposure fixed. Count active trainable weights and retained state. Different compute, GRU adds 24 retained values.
* Train the new projection and mixtures on the exact 128 batches selected for WHETSTONE, 2,048 synthetic histories with 3,968 reply starts and teacher-forced responses. Use all observed posts, including interruptions and other requests. Original 128 × 16 examples repeated eight times in the RUSHES order. One full reply loss per turn, half the weight on its first prediction, half distributed over the whole reply. Adam at .003, global norm clip 1, 1,024 updates, seeds 1, 2, 3. Check identity at zero influence, gradient flow after two updates, label and future perturbations, restart at 100 and repeat the next ten updates exactly. Frozen 52M features cached only during training. No held cases in the loss. No selection of steps. No new rental, 17 GiB local disk reserve. One declared revision at most.

## Frozen tests

* Use the same fixed sampling streams and legal vocabulary as the earlier prose trials. Sampled stories at .8 with 192-piece limit. Greedy non-story branches with 12 pieces. Per seed, four assignment reversals of each of twelve earlier held combinations under common description and request in a single post. Separately use twelve disjoint combinations with the reserved description and request in the same post. Reuse both panels across methods and seeds. **Return** uses a separate interruption on the first twelve. Give the report and ask the occupation, allow the actual reply, exchange a greeting, then request the story without restating the report. Follow the story with a question about the name the writer chose. Replay from the same pre-story snapshot including all prior outputs. Compare changing only the new read current across opposed ownership histories on the return set. Keep the same random draws. Recheck old short requests, 24 each on remembering, changing, talking and stopping. Use familiar combinations 0 through 11, reserved combinations 12 through 23, directions 0 through 3, and the first PAGEKEEP greeting and self-name questions. Repeat in a separate process in reverse panel order. No final sealed cases.
* Primary event test is the existing FORESHADOW event rule, including structure, correct occupation, device, ordered consequence and an action stem compatible with the tool. Report its narrower ordering test, craft, individual facts, completed dialogues, recalls of the name actually written, exact copying and overlap. Fixed synthetic vocabulary, guided checks of nouns and verb stems and four repeated directions per combination greatly limit what this can prove about prose. No claim about long or original fiction from this test.
* For integration require at least 24/48 correct events on return, at least 6 more than linked and at least 4 more than each of current and once. At least 12/48 return histories must also answer the occupation, greeting and name correctly. Require a drop of four or more correct occupations on the exchange. Give up at most one immediate event per 48 on each of the two immediate panels, one correct self-name reply on each panel, one earlier answer per 24 in remembering, changing and conversation, and no additional openings on old stop trials. Require exact replay, report every seed and any worsened draws. Compare GRU without assuming superiority. These are development gates before any promotion to the simulated desk.
* Prediction. Returning evidence may help name the right occupation in interrupted stories, with fewer gains in verbs and consequences. Expect at least four more right occupations on return in two of three fits versus linked, a larger change on return than on common, and a drop under transfer. I expect the full decision to fail through either disruption of ordinary replies or poor connection between facts and actions. A failure would call for locating the first divergent decision before adding more passes or weights.

## Implementation and replay

[Cell](writelink_cell.py), [training](writelink_train.py), [free runs](writelink_run.py), [scoring](writelink_scores.py), [decisions](writelink_totals.py), [public test](test_writelink_public.py). Uses RUSHES, the CPU WHETSTONE collection, full linked RATTAN, the checked PAGEKEEP read dependencies and the original SECONDPOST fit. The retained condition uses the saved field. Current computes the same field update and omits the carried contribution at readout. The one-pass control forms both propagation tables in the shared cache, then uses two copies of the first. Equal allocation removes any incentive to skip expensive operations in this comparison.

First CPU fit used 3,968 turns and 55,774 predicted pieces before repetitions. In all four arms an initially zero final projection preserved original logits, the next step reached the mixture weights and changing future posts and labels left the appropriate earlier outputs untouched. Serial parity of the full writer covered 336 steps. The two-pass, one-pass and current-post heads have 45,952 learned coefficients. GRU has 44,272. The complete packed model contains 53,267,498 coefficients, 1,680 fewer for GRU. That count includes the disabled first-piece spelling and timing controls in the standard package. The linked baseline allocates the inactive projection for comparison. Every model reserves 47,523 state values, including the 17,292 relationship field, 192 response currents and 24 reserved only for GRU use. The clock uses one state throughout a visit. A bracketed intervention changes just those 192 values. No transfer of visible text or the other writer state. The nominal repeated-contact result and sham must coincide at the actual outputs and at the resulting state.

Use the original CPU interpreter and private V2 root. Each phase is a fresh process. Seed one confirmed restart equality of both the recorded ten rows and the resulting parameters. The second and third fits are scheduled. Public tables will use pairs of identical panel proofs and preserve disagreements between seeds. The first selected greeting and self-name question are `lampdesk_cases.INTRO[0]` and `lampdesk_cases.ASK[0]`. Own-name credit requires a finished story, an admissible invented name in the opening and the matching short reply. The more restrictive craft and ordering checks remain visible beside the primary mechanical story score.

```sh
for i in 1 2 3
do
  for part in check pre fit
  do
    "$CPU" -I -B writelink_train.py "$H" "$i" "$part" || exit 1
  done
  for arm in linked twice once current gru
  do
    for part in check exam replay
    do
      "$CPU" -I -B writelink_run.py "$H" "$i" "$arm" "$part" || exit 1
    done
  done
done
"$CPU" -I -B writelink_scores.py
"$CPU" -I -B test_writelink_public.py --public
```

## First matched writers • 24 December UTC

Seed one repeated the unchanged and twice exams in reverse order, 3,124 and 4,150 model calls counted in the timed loops. The latter includes interventions. Each score below uses 48 trials on twelve sets of facts with four assignments. This is one seed and three other comparisons are pending.

| Condition | Event | Job in story | Working device | Signal | Craft | Own name / exact reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar linked | 33 | 38 | 43 | 41 | 17 | 0 |
| Familiar twice | 32 | 39 | 44 | 39 | 15 | 0 |
| Reserved linked | 10 | 22 | 24 | 22 | 7 | 2 |
| Reserved twice | 8 | 21 | 25 | 24 | 8 | 1 |
| Return linked | 13 | 16 | 40 | 41 | 1 | 0 |
| Return twice | 12 | 13 | 38 | 41 | 0 | 0 |
| Return twice with the reader exchanged | 11 | 13 | 38 | 41 | 0 | unasked |

Four return events repaired, five spoiled. Only five drafts identical between ordinary linked and twice, yet exchanging the new current between the opposite jobs preserved 45/48 twice drafts and changed **no** job correctness flags. A pre-story occupation answer was correct 40 and 39 times respectively and every greeting was correct. Neither completed a return including a name. Prior recall, changes, conversation and quiet were 24 / 10 / 5 / 24 and 24 / 11 / 5 / 24 of 24. Below my prediction and insufficient to promote.

A retrospective check found that on return, 36 of 48 linked and 37 of 48 twice replies **began** with the chosen name. Only 11 of 48 ended within 12 pieces on each. Some began another tale. None qualified as an exact reply. This observation is a reason to measure termination separately. It does not change a score. See [reply diagnostics](REPLYFORM.md).

## First generation controls at the 87th cutoff

Linked / two / one / current in seed one, with 48 histories per form. Correct familiar story events 33 / 32 / 30 / 32. New form 10 / 8 / 11 / 12. Return after a job question and greeting 13 / 12 / 5 / 11. Zero complete four-way event groups on the latter two conditions for all four. The second linked reference got 33, 8 and 7 respectively. The last control, fresh fits, and all other outcomes remain in the tables as they arrive. These measurements address event consistency. Reuse of language from the training texts is substantial. For example the first linked return reused 341 of 402 scored lines and the two-pass return 325 of 397. A novel full sequence alone cannot demonstrate creative writing.

## First complete controls • one fit is insufficient

The GRU interaction control on the same first author had 34 / 7 / 15 of 48 correct events in common, far and return conditions, respectively. Zero delayed exact names and zero complete returns. The two-pass connection got seven more event successes on return than one pass and one fewer than the linked parent. It did not beat the GRU. Seed two once got 36 / 6 / 8 and 42 delayed names. Some outcomes are dominated by the starting author. All conditions are retained. The [revision](WRITELINKR.md) completed its twelve fitted checks at this cutoff. The comparison requires the actual generations.

## Second comparison

On common, changed and interrupted stories the second two-pass writer got 36 / 1 / 5 events of 48. Its linked parent had 33 / 8 / 7 and the GRU 33 / 7 / 11. Two complete interrupted returns including the chosen name, against five for the parent and six for the GRU. Transferring the returned state never moved the group count on this particular delayed deck. More returned evidence in itself did not protect the event. See [ROLELENS](ROLELENS.md) and [INRUSH](INRUSH.md) for where some of the information goes.

## All original comparisons • 24 December UTC

[Final gates](metrics/writelink_decision_01.csv). Returning through both passes gave 12 / 5 / 9 events in 48 interrupted stories per seed. The linked reference had 13 / 7 / 10. Both passes completed 0 / 2 / 0 whole interrupted visits. Role changes on return were −3 / −3 / +1, below the predicted four extra jobs in at least two fits. Gains over one pass were 7 / −3 / −1. The GRU return beat the two-pass return by 3 / 6 / 2, still below the promotion threshold of 24 events. The author here receives text, uses a structured bank and a learned lexical return. These results give no evidence for transferring the writing path to an actual keyboard.
