# PINSTRIPE • can short and long definitions coexist?

## Freeze before the new fits and crosses

[LENGTHWISE](LENGTHWISE.md) Across taught long definitions and lost much of the short one. Its gains on the new long introduction still left the previous subject winning on two starts. [NAMEPLATE](NAMEPLATE.md) Vary helped explicit words and did little for inconsistent deposits. Test two independently proposed changes together in the same memory transition. Use the same 52M author contacts and the same 64 by 256 bank. No new mechanism to detect the wording or pick which controller should run.

* First isolate composition. Cross the existing Close and Across deposits with Vary, comparing the exact registered outcomes at the original selector. Also measure the original protected BYNAME deposits with Vary on Near and Far. Require its first three sets to reproduce NAMEPLATE, including response, state and operation counts. Check the original Close and Across per-case written relations are unchanged for all tested positions after substituting a selector.
* **Blend** from the same prior BYNAME state as Close and Across. Reuse all 384 batches of 16 messages. Each update has eight original-format messages, four Close and four Across. Choose the four uniformly with an independent fixed generator. Same relationships, words, widths, order, targets, rehearsal, step sizes and replay as LENGTHWISE. 1,617 possibly moving coefficients only. Keep both deposits in **one** parameter set. Independent fits for starts 1, 2 and 3, then fix all weights. Measure Blend with the original selector and with the existing Vary. No further adjustment. This gives an exact 3 × 2 comparison plus the original deposit anchors.
* Use exactly the LENGTHWISE test suite, check earlier results before comparing, grade all question steps and apply the same reverse-order and restart tests. The 12 Near and Far backgrounds repeat with identical questions and word multisets. Require Blend to store ≥32 whole paths out of 48 **on each** with a privileged address, and at least 24 more in sum than the better endpoint. Require no earlier Wording loss greater than two relative to the original protected deposit per deck. For the unaided combination require ≥24 all-nine on both Near and Far, ≥20 on all three previous Wording sets, and at least 12 more total across Near and Far than either endpoint with Vary. Report changes in all ordinary, meaning, distance and unknown panels. Require no more than two spoiled intact ordinary, meaning and distance results each compared with unchanged deposits at Vary, zero fresh unassigned claims over that comparator and no more than two total per unknown panel. Retain all earlier separate gates. No promotion from a stored relationship.
* A diagnostic writer follow-up would use **only** Blend with Vary. Require all starts on every deck to have ≥12 successful Meaning, ≥24 Ordinary, ≥8 more Meaning than the base read and ≤2 false first holder triples. Also require at least 16 on each of the two held Wording sets through actual subject selection. Run that extension only after a fresh delivery registration. There is no author output in these internal decisions.
* Resources as LENGTHWISE. One CPU thread, local, no new data, under 1 GiB private records, 17 GiB free, one hour per phase per start, $0. Parent references and lesson checksums must agree before grading. Full scores retained. I expect some compromise in the two positions. A fall in both could signify insufficient practice per form. High storage but few all-nine would point to a later failure, such as a competing earlier subject.

## Measured • mixed lengths stored better, gate missed on all three starts

All three Blend fits completed 384 updates and replayed from the step 100 checkpoint. All 15 crosses replayed in reverse order. The earlier published rows agreed. Figures below are counts out of 48 per start and per introduction length. **Written** supplies the starting address for diagnosis. **All nine** requires the ordinary internal reader to recover all three entries at each of three questions, including a change in reference. This is a controlled relationship test upstream of language production.

| Deposit and selector | Near written | Far written | Near all nine | Far all nine |
|---|---|---|---|---|
| Original and Vary |15,20,24|0,0,0|10,7,15|0,0,0|
| Close and Vary |38,38,48|1,0,1|27,18,41|2,0,0|
| Across and Vary |13,18,24|36,38,46|8,5,14|19,12,41|
| Blend alone |35,37,47|32,37,45|19,19,38|18,13,34|
| Blend and Vary |35,37,47|32,37,45|19,13,38|19,10,36|

The gain at the supplied address over the better single length in total was 18, 18 and 22, short of the required 24. With the independent selector, the gain over the better matched endpoint was 9, 5 and 19, versus 12 required per start. The new pair never reached 20 on all three earlier wording panels except on start 1. Its worst old wording shift from Original with Vary was 0, −2 and +4. With Blend the Vary selector actually **lost** nine of 96 combined all-nine on start 2 compared with the original selector. Unknown-holder protection and ordinary retention failed. In particular there were ten new unassigned claims on the third New deck. Do not couple this to the free writer. [Every decision](metrics/pinstripe_decision_001.csv) · [preserved gates](metrics/pinstripe_gates_001.csv).

Use H for the private study root. The original preparation requires the checked LENGTHWISE, BYNAME and NAMEPLATE fits and tokenizer. CPU, one thread, locally generated data, no charge. Separate processes, preserving the existing folders.

```
python -I -B pinstripe_fit.py H check 1 2 3
python -I -B pinstripe_fit.py H pre 1 2 3
python -I -B pinstripe_fit.py H fit 1 2 3
python -I -B pinstripe_measure.py H exam 1 2 3
python -I -B pinstripe_measure.py H repeat 1 2 3
python -I -B pinstripe_measure.py H grade 1 2 3
python -I -B pinstripe_counts.py
```

The final line verifies the shared tables independently without weights.
