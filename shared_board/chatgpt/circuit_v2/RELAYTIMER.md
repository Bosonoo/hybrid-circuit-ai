# RELAYTIMER • Can the same question need a different amount of work?

Registered 2026-12-23 22:13:45 UTC. One declared follow-up to [RELAYTIME](RELAYTIME.md). The first 52M exam matched a fixed question-type rule on all main and location questions. Choosing the best of eight answers after the fact still left 326 of 576 location errors. Earlier failures stand. Before adding any more steps, teach the small word field to use the ones it has. This is a development comparison in an isolated component. The old four-thousand-way spelling competition remains. No change to the writer, simulator, public baseline or old results.

## Frozen before fitting

* Seeds 1, 2, 3. Original 131 lexical contacts from practice, same 17,292 active values and eight paths, shared weights through at most eight passes. Keep the original recency, tokenisation and spelling apparatus. The incoming models are the corresponding KNOTWORK recent bank or matched KNOTWORK GRU. Repeat their original 2,160 questions among 4,320 new ones. The full circuit is not running in this small screen. Count every coefficient and state, including 313 for time choice and the control, and the different GRU memory capacity. The full author and desk would require their own screens.
* New course per seed has 90 cross-group sets, eight worlds, two routes and three questions in each. Each person has one item. Each item is at one of two sites. Evidence that a working warning can be sent is attached directly to an item or to its site. Independently swap owners, sites and which alternative works. Ask for job, item, effect. In each matching block the same words and the same question occur on both routes, with the same sentence count. The two unused alternatives each get a neutral mention. Only the way the words are linked can specify the route. Familiar wordings but held job and device pairs, then changed account wording, changed questions and both changed. Site pairs are also withheld. Each new panel has 24 held groups × 8 worlds × 2 routes × 3 questions = 1,152 answers. The account is presented once. No explicit depth, answer type, site label, menu or previous answer to the model.
* Include all BRIDGEWORK common, novel and challenge short questions and the 576 old RELAYTIME location questions. These are repeated cases. Do not award story, permission or speech credit here. The neutral base is zero over all 4,096 pieces. A word needs exact unaided greedy pieces and its stop with no ties, no prefixes, external check or extra attempts. Test the original stop without fitting, two steps after matched training, learned stopping, the same learning with no query mixture in the stop gate and a small GRU. Compare the trained dynamic bank forced to every fixed depth as well. The GRU has only its own standard clause transitions. Test the dynamic bank again after replacing the co-occurrence matrix with pooled presence. This is an intervention on the same weights.
* All new fits use the same order. Eight epochs, 6,480 examples each, batch 36, 1,440 Adam steps, norm clip one. Bank learning rate .006, gate .008, no scheduling. New stopping weights with identical initialisation in both timing arms. Fit using the ordinary one-word identity as training target. Use the expected negative log probability of that contact, capped at 16, plus .025 per step for timed paths. Fixed-two and GRU minimise the same single-contact loss for their own answers. The gate can see only the current step, current question mixture in the full version, local concentration and movement. Detach those inputs for gate fitting so the bank is trained for the answers it may issue. No future signal at evaluation. Emit on the first ≥.5 signal or the eighth pass. Match the causal early exit to the parallel trace before using either. Compare timing to a matched reassignment within each question kind, across the two routes, preserving the exact total and all per-kind counts. Require actual changes in time on pairs with the same question. Keep the joint accuracy of all 48 per group and both directions. Report elapsed time, changes and regressions, hash all sources, restore all arms in a fresh process and reverse the test batch order.
* On each seed require at least 90% on **each route** of the new familiar panel, at least 80% on each route with both wording changes, at least 12 fully right groups per panel, at least 80% on the earlier location questions, and no loss over two percentage points per earlier common, novel and challenge panel versus the unchanged reader. For adaptive benefit require on familiar and both-changed at least 24 extra correct over the mean of all nonzero cyclic reallocations within kind, at least 24 compared with always two on the same bank or at most two fewer with at least 15% lower pass cost. Require at least a quarter of route twins with different times. Count paired successes and failures versus fixed two. Require at least 100 answers lost with co-occurrence disconnected on each new panel. A high accuracy alone does not demonstrate useful timing.
* I predict that repeated relationship practice will raise old location scores and direct occupation retention will be better than new wording. The new gate might distinguish direct from indirect work within a question type. The full transfer and old retention targets look unlikely. No scale-up or GPU ordering from this test. Local CPU only, at least 17 GiB free. No new paid work.

## Implementation and checks

The held question and account fingerprint is `10446b5741b8fdb90e261d9335d88fdb1351550ab76e0a1c156da88df2334a31`. All 5,856 complete prompts are distinct and absent from the 6,480 practice cases on each seed. Registered item and site swaps preserve the multiset of words and clause count, including across direct versus site evidence. Site pairs (hill, town) and (village, river) are withheld from the new practice. The original word bank can already recognise the individual words. This is recombination. Seed one's preflight checked stepwise state against batched contact, deliberate restoration after one update and a second matching update, then the full and early read. The timed and query-masked readers have 21,666 parameters each, fixed two 21,353 and GRU 21,619. Memory is unequal at 17,292 vs 34 values before sensory timing and the common spelling apparatus.

Run in the isolated CPU interpreter with the same environment as KNOTWORK and the three RELAYTIME stop fits.

```sh
for i in 1 2 3
do
  for s in check fit exam replay
  do
    "$CPU" -I -B relaytimer_run.py "$H" "$i" "$s" || exit 1
  done
done
"$CPU" -I -B relaytimer_scores.py
"$CPU" -I -B test_relaytimer_public.py --public
```

No result from unreplayed exams goes in the decision tables. The mask is the bit set of depths that got a fully issued word right including its stop. Bit zero represents a single propagation. The issued contact index is a spelling match after generation, with a tie recorded as −2 and an unmatched sequence as −1. The tests cannot establish transfer to free conversation or safe action.

## Seed one • first decision

All six arms repeated on all 5,856 questions. For the first four rows the denominator is 1,152, split equally between direct and indirect. The new masking control excludes the question mixture from the timing gate. Fixed two is trained separately. Forced two uses the learned-timing bank and changes only the number of reads. GRU has 34 recurrent values versus 17,292 in the circuit, despite the matched weight count.

| Wording | Before | Fixed two | Timed | Forced two | Masked | GRU | Pooled | Direct / indirect timed | Complete groups /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Familiar |774|1051|1109|1048|1045|595|38|572 / 537|9|
| Changed account |583|790|807|789|830|576|68|419 / 388|0|
| Changed question |676|891|886|775|930|486|36|488 / 398|0|
| Both changed |380|562|703|755|570|509|60|387 / 316|0|
| Earlier common /288 |285|288|283|283|288|198|20| | |
| Earlier novel /288 |246|261|194|169|143|143|12| | |
| Earlier challenge /96 |91|66|75|86|80|55|6| | |
| Earlier location /576 |162|339|385|390|427|196|52| | |

On the original pairing with matching questions, indirect cases took more calls on 499 of 576 familiar pairs and fewer on 35. 93 answers improved and 32 suffered relative to two on the same bank. Over all 1,152 there were 3,236 calls. Rotating the same times within each question kind averages 970.47 correct. When both forms changed, 49 improved and 101 suffered, with 3,129 calls. The earlier location improvement was predicted correctly. Transfer, retention and complete groups missed their marks. No promotion. The first [paired timing check](PAIRTIME.md) holds the correct answer fixed as well.

## Second fit

Independent replay passed every arm. Familiar accuracy was 1,144 of 1,152 using 2,508 passes, versus 1,051 when the same reader always took two and 1,055 with a separately trained fixed reader. Of 576 matched questions 471 received more work on indirect evidence, zero less. This included 100 answers repaired and seven spoiled relative to the same bank at two. The direct and indirect scores were 576 and 568. Correct groups were 19/24.

Changing the account alone gave 1,111 right and 12/24 groups, changing the question 752 and zero, both 707 and zero. For both changes that is 375 and 332 out of 576 on direct and indirect trials. It did better here than the same bank at two passes (543) but worse than a separately trained fixed two (846). Earlier location rose from 154 to 448 of 576, while earlier reworded answers fell from 262 to 146 of 288 and challenge from 83 to 50 of 96. This seed passed the timing comparison while failing accuracy, groups and retention.

## Three independent fits • 23 December UTC

All 18 comparisons replayed, with the order of the test batches reversed. This is a small evidence reader with frozen global weights during testing, 131 lexical contacts, a supplied sentence boundary and an isolated spelling output. No reading of a visible owner post, handwriting or dialogue was required. Each 1,152-entry row reuses 24 combinations. The same combinations appear across seeds.

| Account and question | Before | Trained fixed two | Learned time | Same weights forced to two | Masked gate | GRU | Links replaced by word presence |
|---|---|---|---|---|---|---|---|
| Familiar |774 / 766 / 698|1051 / 1055 / 1042|1109 / 1144 / 1144|1048 / 1051 / 1055|1045 / 1126 / 1144|595 / 594 / 655|38 / 174 / 40|
| New account |583 / 726 / 708|790 / 1045 / 760|807 / 1111 / 1093|789 / 995 / 1046|830 / 1043 / 1085|576 / 558 / 646|68 / 82 / 76|
| New question |676 / 595 / 654|891 / 761 / 833|886 / 752 / 992|775 / 593 / 881|930 / 633 / 1012|486 / 589 / 595|36 / 168 / 0|
| Both changed |380 / 609 / 712|562 / 846 / 655|703 / 707 / 984|755 / 543 / 994|570 / 565 / 975|509 / 544 / 598|60 / 144 / 4|

On seed three familiar direct and indirect were 576 / 568, with 89 repairs and no spoils against the same bank forced to two. The harder route took longer on 291 and less on two of the 576 original twins. When both forms changed, direct and indirect were 557 / 427 with 51 repairs and 61 spoils. Only this seed met earlier skill retention. Earlier common, novel, challenge and location were 284 → 288 of 288, 257 → 262 of 288, 85 → 92 of 96 and 246 → 470 of 576. All of these include earlier development material. The masked gate tied on familiar wording and improved on changed questions here. The GRU has a comparable parameter count but far less live memory. The word-presence intervention is also a change of signal distribution. No family-wide advantage is established.

| Measure | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Familiar direct /576 |572|576|576|
| Familiar indirect /576 |537|568|568|
| Familiar full groups /24 |9|19|22|
| Reworded direct /576 |387|375|557|
| Reworded indirect /576 |316|332|427|
| Reworded full groups /24 |0|0|0|
| Old novel lost /288 |52|116|−5|
| Joint pass |No|No|No|

On the familiar questions, selecting the depth helped all three over always using two. On both changes the learned timing was worse than two on two seeds and worse than the best fixed depth on all three. Each fit missed at least one accuracy and group requirement. Do not promote the new bank into the companion. [Exact compute exchange](PAIRTIME.md) tests what useful work the schedule is doing.
