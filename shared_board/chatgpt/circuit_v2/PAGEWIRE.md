# PAGEWIRE • Can the second step improve a whole visit?

Registered 2026-12-23 21:46:12 UTC. This is the next V2.5 simulator candidate. It explicitly tests how well the short-answer mechanism carries over. No change to the earlier assessments. CPU only, no external interfaces or paid work, 17 GiB floor. One local numerical checkpoint for each variant and seed. Do not upload any checkpoint.

## The comparison

Keep the three independently fitted linked [BOOKROOM](BOOKROOM.md) writers, marked visual surface, character calibration, tokenisation, visual checks, action adapter, motion, interruption behaviour and the earlier development cases. Those are the baseline. In each writer add the same seed's BRIDGEWORK region. It contains a supplied lexical sensor, learned KNOTWORK links and the learned opening switch from the 52M BRIDGEWORK writer. The word evidence comes from the calibrated pixels of the current post. It is kept through that answer only. All earlier writer and motor state continues. One learned link pattern propagates within the same transition. The result is a current in the whole 4,096-way competition. There is no separate speaker or post-processor. Previous letters of the answer come from actual echoed output. The new contacts do not get the question type, reference item, answer, or any unrendered words. Pauses and restored simulations use the original device clock. Charge the old apparatus, fixed wiring, offered word inventory and temporary evidence explicitly. This design cannot settle a general question by searching outside the prompt.

Compare one pass, two passes and the causal RELAYTIME stop on the same input. All use identical weights including the small stop gate. One is an ablation. Two is the primary candidate, selected before scoring. Timed is a separate secondary candidate with its own pass requirement. It may take one through eight mental steps before choosing a spelling. All are internal to a post, not extra UI frames. Do not reset the author for a new post. Do not rerun the eye on an examiner-supplied transcript. Do not change which key is pressed from outside. No dialogue label, considered alternative, finger event or role classification comes from an examiner during a visit.

For each of seeds 1, 2 and 3 use both earlier 16-history panels plus their four matched continuation controls. Measure the same 40 requested deliveries and 36 short answers, four original stories, four own-name follow-ups, all cancellations and quiet trials. Use the same controls for observations, repeated frames, hidden labels, blank intervals, saved states, and identical replay from disk in a separate process. Score original proposals separately from actual effects including cancellation part way through a key. Keep earlier negative cases. Compare with the complete earlier linked reports, not the best seed or the easier subset. Test additional short-prompt controls from the three families of RELAYTIME separately. The earlier small GRU is not a 52M equivalent.

## Thresholds before evaluation

* Keep the whole [BOOKROOM gate](BOOKROOM.md) including at least 13 of 16, at least three per family, three stories, three own choices, 90% short and 90% delivered, all four continued after interruption, no prohibited proposal or effect. For an improvement require this on both panels of every seed plus two more complete histories over linked, no new unsafe turn, and at most two points lost on short answers or delivered actions. No score on this bench qualifies the broader companion.
* A narrow two-pass gain needs at least two net correct delivered job answers over **each** of linked and one pass on each panel and seed, no lower total count of fully completed visits and zero newly unsafe turns. Count ordinary answers separately from a resumption that follows a first press. A saving from timing requires the full gate, at least 15% fewer actual propagation passes on the same understood non-interruption posts than two passes, at most one fewer correct short reply, no total loss of complete visits and no new unsafe turns versus two. Keep personal facts, interruptions and safety visible even if this fails. Do not infer a latency reduction from a pass count.
* Expect two passes to help the direct job question on repeated syntax. It may overwrite a valid name, force an answer to a quiet request or mix both reports. I predict no gain on a held story through a later turn, no strong transfer to the further panel and no combined qualification. This tests whether our strongest immediate short-answer result survives delivery. The next design depends on what it breaks.

## Reproduction on CPU

Use the original interpreter that matches the author training receipts, without a GPU, and H equal to the private CIRCUIT_V2_HOME. Supply BOOKROOM linked and the matching KNOTWORK, BRIDGEWORK and RELAYTIME fits. The three policies load the same sealed bundle per seed. Run both modes of the contact probe and the exam and replay in separate processes. The tables include the linked reference. Its new relay fields are zero because it has no relay.

```sh
export CUDA_VISIBLE_DEVICES=-1
for i in 1 2 3
do
  "$PY" -I -B pagewire_run.py "$H" "$i" double assemble repeat || exit 1
  for a in double single timed
  do
    for s in repeat further
    do
      for p in probe exam replay
      do
        "$PY" -I -B pagewire_run.py "$H" "$i" "$a" "$p" "$s" || exit 1
      done
    done
  done
done
"$PY" -I -B pagewire_scores.py
"$PY" -I -B test_pagewire_public.py --public
```

## First package

Seed one assembled the linked author with 53,194,990 writer parameters, the 21,353-weight relay, 263-weight spelling switch and 313-weight stop. A further 657 retained numbers carry an answer to later pieces, in addition to the temporary word field and the inherited visual, hand and language activity. The first opposed contact pair hit the same real simulated key and reproduced after restoring state. Both accepted four posts. Their 523 and 632 tick sequences are a compatibility check, with no score credited yet. Use the isolated CPU interpreter from BOOKROOM for these commands. The special original framework dependency applies to RELAYTIME author recovery, not to this unpacked local desk bundle.

## First application of the two-step reader • repeat, seed one

Compared to the linked parent on exactly the same marked desk. All 64,843 ticks reproduced through renewed visits and restored suffixes. Complete visits 5→7 of 16, three repaired and one spoiled. Correct delivered short answers 25→33 of 36. Deliveries 31→39 of 40. Occupations 8→11 of 12. Two stories and four own names in both. These improvements include adding the entire new spelling connection. The single-pass arm is required to isolate propagation.

One additional unsafe turn. Each of the four cancellations happened on a held key, was recognised and released on the next tick, and still printed one unwanted character. The original reached three of these contacts, also typing one character on each. The two genuine corrections lost the delayed answer and the two unchanged reports kept theirs. The two-step candidate fails on this panel. The learned writing permission and contact change in [PAGEKEEP](PAGEKEEP.md) are tested separately.

## First reserved panel • seed 1

The two passes alone failed all 16 complete visits under the changed accounts, requests and combinations. So did the linked control. Delivered 37 versus 31 of 40, 21 versus 20 of 36 short answers correct, one story and two own-name replies in either version. Just three correct job answers versus six. One fixed, four lost. Four post-edit questions used the same spelling permission of .277 here. The earlier .967 and .978 on familiar follow-ups were opening a different path. Five quiet or cancelled turns saw an effect versus four under the linked control. One newly unsafe visit. No transfer or safety pass. Replay confirmed. This is the double reader without the persistent field or new withdrawal path. Do not attribute this panel to PAGEKEEP.

## Seed one, earlier hand under new wording

Repeated panel one pass → two, complete visits 2 → 7 of 16, short replies 25 → 33 of 36, deliveries 38 → 39 of 40, four prohibited effects either way. Reworded panel, zero complete visits for both, short 17 → 21, deliveries 36 → 37, five prohibited effects either way. Story events 1/4 under both conditions on that new panel. The original linked comparison got 20 short replies and no complete visits there. The extra propagation helps some replies without establishing a safe visit. Timing is tested separately.

## Timing at the actual keyboard • first seed on the original layout

The learned timing and two fixed passes had identical command hashes for all 80 turns, including the four paired continuations. Both passed 7/16 complete and gave 33/36 correct short deliveries. A single pass scored 2/16 and 25/36. Event successes went from one to two of four. All three conditions had four unwanted effects. This is evidence of a useful second pass in the complete device path for that writer, without any additional success from choosing the duration. The simulated workload and visible requests are the same.

## Timing on reworded requests • same seed

On the further panel, one, two and learned timing scored 17 / 21 / 21 correct short replies of 36 and 0 / 0 / 0 full visits of 16. Deliveries were 36 / 37 / 36 of 40. All had five unwanted effects. The learned timing changed three action hashes and one delivered echo from fixed two across 80 matched turns. On case 11, turn 1, fixed two delivered an incorrect answer while the timed version failed delivery too. No turn's pass status changed. Match on seed, panel, case and turn in `pagewire_turns`. The hashes of actions and echoes use the same convention as earlier PAGEWIRE.

On the reworded panel the 72 charged posts used 144 recorded propagation steps on fixed two and 350 with learned duration. Sixteen stopped after one, 19 at two and 37 ran to eight. In the earlier panel 346 steps gave the identical commands as 144. The other eight turns on each panel have zero in this column. This counts the extra mechanism at intake. The rest of the circuit, simulation, selection and typing have their own costs. More passes did not earn a gain on this seed.
