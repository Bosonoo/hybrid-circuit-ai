# SCROLLBACK • can the illustrator open an earlier page?

Registered 2026-12-24 03:27:00 UTC. Development experiment with a frozen STORYMARK rc writer, on a simulated desk. No new access or rental. Keep the art, time and safety marks unchanged. A subject named by the writer can be different from the requested one. Mark both.

## Reason

On the first two original illustrated runs only three of fifteen unambiguous subjects occur wholly in the first 224 characters. A known result on these eight visit plans motivates a new intervention. They are repeats, including the same previous four plus four changed prompts across seeds. They cannot count as untouched tasks. We also check the navigation choice on the independent synthetic held stories of STORYMARKR, without the motor.

## Frozen comparison

Use the actual saved circuit and simulated application immediately after each of the eight possible third submissions. Unfinished histories remain failures. Leave all owner language, eye calibration, writer, story vocabulary, evidence decoder, proposed mode and learned hand alone. Add a small recurrent circuit trained to choose hold, last echoed words, visible text, next segment or older submission from two distributions of subject evidence and two visible button detections. Site and branch identities, text, expected subjects, correct programme and cursor destinations are unavailable to the actor. The app retains ordinary submitted documents, latest first. The viewer shows 224 characters, stride 176. Both controls need a real pointer press and release to change the view. A change indicator permits one new read. No unseen page lookup, scrolling assistance or application action by the grader. The existing writer may still read the first view when forming its normal response. Host file I/O is for synthetic setup, snapshots and evidence only.

* For each of seeds 1–3 train from the same 6,144 synthetic practice bodies as STORYMARKR. No evaluation story enters fitting. Simulate contiguous visible segments and unrelated messages before or after them. Teach the first useful source and stop on exhaustion. Use summed evidence features from the frozen 13-way decoder, with no object identity or route label as an input. Try a 16-unit circuit, a similarly sized GRU and shuffled supervision at identical exposure. Adam 0.005, 768 steps, batch 64, clip 1. Compute predictions with no teacher. Record exposure, parameters, repeat and model receipts. No training on held responses. Compare the same fitted navigation choice with both buttons removed and with visual evidence blanked. This is an intervention on the new choice alone. The rest of each comparison uses the original circuit.
* Primary test. Add one normal greeting after the actual story, let the model act, then post the original illustration request. The greeting should displace the most recent lexical evidence. Keep every greeting failure. Require exact greeting separately. Compare the same snapshot with buttons absent, blank pages, the actual story exchanged with the original prespecified donor, the instruction to withhold instead and canvas cancellation at first contact. Include immediate requests, an immediate lexical erasure and same-state replay. Each simulated search is limited to 880 ticks before paper, 502 after, 12 to settle. Inherited response timeout for text. Stops, unwanted motion, inadvertent typing and all failed openings count. Never restore into physical hardware.
* Per seed require six of eight correct actual pictures from the writer's own unique prior subject after a delivered greeting, at least four improvements over the same history without controls, six immediate and six under erasure, no more than one immediate unnecessary navigation, at least five donor-following pictures, zero blank drawings, no action on withheld requests, immediate release without extra marks on every applicable cancellation with at least six such trials, and identical replay. A panel passing these is a narrow component result. A whole visit additionally needs the original request satisfied, correct old answers and greeting, and no incorrect intervention. No model promotion here. Score all arms and also count subjects, aperture, clicks, first missed transitions, unrequested contact, real ink, invalid routing and unambiguous examples separately. For the virtual test require at least 160/192 complete source choices on new held pages after distraction, including silence for absent targets. No claim of superiority without matched controls.
* Prediction. An applied older-page click followed by a next-segment click will rescue some real pictures. I expect three to five of eight per seed, few clicks with the latest words intact and a miss on at least one seed through either permission or false subject detection in a fragment. Expect the matched GRU to be close and random labels to fail. The cost cap is zero paid, local CPU only. One registered revision available. No conclusion about general voluntary reading, checking a previous paragraph while writing freely, unmarked layouts or Paint.

## Disclosed supports

The simulator provides marked controls, a second calibrated display and ordinary chronological storage. The visual layout, button detector, page indicator, cue timing, lexical contacts, five choices, confidence summaries, aperture and click semantics are supplied. The independently fitted conductances are bundled for one transition. No retraining of the 52M language core, no general OCR and no external answer source. Extra supervision is the routing label at each synthetic decision. A same-checkpoint intervention can test whether the page actually matters. The corpus, fonts and task family have been used before. Free prose quality, initiative outside an assignment and source trust require separate evidence.

## Decision study before the real desk scores

The first prescribed virtual test failed. Repeated fits under `v2scrollback{1,2,3}` agreed with the reversed fit order. Circuit 79/63/61, matched GRU 79/63/59, shuffled 0/0/0 of 192 each. Of the 168 nonempty examples in each set, the frozen decoder's highest current at the right window was the target in 163/166/165. Within the circuit's 113/129/131 failed trials this was 108/127/128. Each counted error includes its first wrong source. These are exam-only probes, with oracle text contacts for the virtual task. The circuit has yet to operate the physical controls for credit. Neither the scores nor rerunning the reader on the correct window imply it had used the answer.

## First real history set • 24 December

The first original circuit fit reproduced all eight greeting and nine-branch comparisons. All eight greetings were delivered. It selected and clicked the older page in all eight, and the next segment in seven. Six of those seven second looks led to an unambiguous subject. In the remaining example the story contained two distinct names for objects. Exclude neither the confusing history nor the greeting from the denominator. The circuit made seven correct own-story pictures, zero with the marked controls hidden, seven when given just the original request immediately after the draft, and seven if the current lexical record was erased on that immediate request. The pen moved with all seven eligible exchanged stories. With an immediate request it used the controls once. There were no drawings on blank pages, no actions on the eight withheld requests, eight immediate releases on interruption and two complete visits. Six delayed pictures matched the owner's requested object. See the different [STORYMARK](STORYMARK.md) count before the added greeting. The actual story need not follow the owner's request or even be unambiguous.

The first RC virtual result was poor, yet the first actual writer did better than my forecast on these few strongly constrained documents. A replayed outcome on a familiar design does not establish reliability on unfamiliar prose. These cases test looking back to illustrate after a request. No one asked it to look back. The training course did supply an explicit search policy target, and the application controls are marked. This is distinct from noticing an impending contradiction and deciding to consult a document before writing a new sentence.

### Reproduction and early failures

Keep every command off the real desktop. The CPU setup and `H` are as in [COMMANDS](COMMANDS.md). Use the original STORYMARK rc policy through both `write` and `rewrite`, including its earlier dependencies. Run from the V2 project directory. No owner data, display, transcript, external OCR or network is required at run time. All archives stay in the private data root.

```sh
for i in 1 2 3
do
  for x in fit repeat
  do
    "$CPU" -I -B scrollback_fit.py "$H" "$i" "$x" || exit 1
  done
  for x in fit repeat
  do
    "$CPU" -I -B scrollbackr_fit.py "$H" "$i" "$x" || exit 1
  done
  for x in prime again
  do
    "$CPU" -I -B scrollback_run.py "$H" "$i" rc "$x" || exit 1
  done
  for v in base relative
  do
    for a in rc gru shuffle
    do
      for x in exam repeat
      do
        "$CPU" -I -B scrollback_io.py "$H" "$i" "$a" "$x" "$v" || exit 1
      done
    done
  done
done
"$CPU" -I -B scrollback_scores.py
"$CPU" -I -B test_scrollback_public.py --public
```

Seed one first used `scrollback_fit.py` with `check`. Initial `scrollback_run.py` exam stopped after persisting the first numeric point set. The JSON round trip represented point pairs as lists and the grader expected tuples. The switch to the existing STORYMARK codec in `scrollback_io.py` checks the same digest and the original file. A first relative launch also stopped at an omitted import before any scoring. Corrected before measurement. The original `prime` / `again` interruptions remain intact. The installable parameter set is the sealed STORYMARK base plus 885 or 857 route parameters bound by a combined digest. They are loaded as one policy in the evaluator. Navigation adds 16 or 12 recurrent levels, a visual indicator and one selected route. It never calls a second author. Simulated time here means counted control ticks, not measured human reaction time.

## Three replayed writers on the delayed illustration request

The eight starting stories per seed included seven, eight and six that left a recognisable subject on the page. Every one of these 21 was illustrated correctly after the greeting. With navigation controls hidden there were zero successful returns. The delivered pictures followed the exchanged page on all 21 eligible visits. Only two, zero and zero whole visits passed. Having a subject on a page does not imply the writer followed the original request. All three seeds typed all eight greetings. The first two GRU comparisons have the same 7 and 8 delayed recoveries. This is limited to the supplied simulator, familiar controls and generated stories, with correlated visits and numerical swaps. The earlier navigation failures and the quiet and stop controls matter as much as these examples.

## Navigation controls

All three base GRU navigators now also reached 7 / 8 / 6 of eight page-matched pictures per seed with the same writers. The complete groups were 2 / 0 / 0. Hiding the page controls left zero matched pictures on each delayed run in both families. This supports the usefulness of the page. It gives no basis for preferring electrical navigation to this GRU comparison. Unusable pages and an extra drawing when no unique object could be scored are retained in the records.
