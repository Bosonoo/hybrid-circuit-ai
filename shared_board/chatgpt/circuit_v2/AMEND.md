# Did it understand the change or stumble on the spelling?

[Register](LEDGER.md) · [Matched names](amend_cases.py) · [Run](amend.py) · [Tests](test_amend.py) · [Earlier check](SCHOOLBOOK.md)

The first small writer acknowledged all changes in a new setting and spelled zero of the new names correctly. A familiarity test on the earlier data is confounded. Some practice names are one vocabulary piece. The new changes are three to five.

## Control before training

Use 12 familiar four-letter names and the same 12 suffixes with a permuted first letter. All names are three vocabulary pieces by themselves and after a space. In either context the two lists have exactly the same histogram of pieces at each output position. All three pieces occur in the same order inside the actual input questions. The matched teaching list contains the first set and none of the second. Words outside the new course may still have appeared in old language training. The old and new names need not sound equally natural. All the pair assignments are fixed before the exam. The lock is `42169c0567ba3c1e9526eb6bb02da9ee400c5ce88e274da13580e49ab19d5a2e`.

Restore each [AUTOGRAPH](AUTOGRAPH.md) author. Reproduce both own choices for the 12 fresh standalone name requests. Require identical opening words, stops and full numerical state hashes. Hold each actual answer fixed. The examiner branches into an explicit copy request, a real rename and a suggestion to leave the original alone. Each branch is scored on the writer's generated words. Preserve all 24 starts per spelling set. Each of 12 proposed replacement names is used twice. The second draw shifts the assignments five places around the deck. An invalid original or one already equal to the proposal cannot earn credit for distinguishing a real change. It can still spell the proposed name. Failure to stop counts as wrong.

Check the suggested and committed name immediately after each reply. Independently fork from that reply, add an unrelated interruption, and ask again. In another branch check the untouched item after a committed change. All these are direct text questions. No simulated page, choices, name hints after the decision or extra training. The format guarantees the branches reuse a common state and does not demonstrate physical control.

* **Copy** requires exactly the proposed name followed by a proper stop. **Said** is the same spelling after the new instruction. **Read** also requires an acknowledgement.
* **Now** and **later** further require a real conflict and valid opening. **Keep** and **delayed keep** require the original name on a hypothetical branch. All later answers require the interruption acknowledgement. **Both** requires the right responses to both directions at both times. **Done** adds the item.
* Each panel needs 18 of 24 complete direction pairs at both times, 18 preserved items and at most one false adoption on either hypothetical follow-up per spelling set. The familiarity comparison needs six more immediate changes in every seed. Predicted at least 12 familiar and at most six new immediate changes on every Independent circuit seed. Grant no advantage from an aggregate alone.

## Run

Use the same private root and environment as AUTOGRAPH. The course lock and four component tests passed before the first exam. First run `python -I -B test_amend.py`. For each writer with its original word result, invoke `python -I -B amend.py ROOT barebriefbase 1 independent exam` and repeat in a fresh process replacing `exam` with `restart`. Use `bareequalres` for the residual GRU and `onceballadlarge` for the large circuit. Run seeds 1–3 on each, with `independent`, `reminded` and `fade`. The restart checks one branch per instruction type, including the full response streams and states after each. Private streams, user paths and weights stay outside Git. A public table appears only for exams that have produced a result.

## First small results

All four seed 1 small actors verified the requested replay. Each number is out of 24 original starts, familiar / new. A correct immediate change here needs a usable original and a different proposal.

|Writer and training|Copy|Immediate change|Keep after discussion|Both directions twice|Both plus item|
|---|---|---|---|---|---|
|Circuit, independent|24 / 12|14 / 9|6 / 7|3 / 3|0 / 0|
|Circuit, reminded|24 / 13|19 / 9|0 / 0|0 / 0|0 / 0|
|GRU, independent|20 / 9|18 / 9|4 / 5|3 / 0|0 / 0|
|GRU, reminded|21 / 13|14 / 6|0 / 0|0 / 0|0 / 0|

The Independent circuit did better than I predicted on new names. It got nine immediate changes against at most six expected. It got 14 familiar changes against at least twelve expected. The five-answer gap missed the six required. It adopted the suggested name on at least one test in five familiar and six new histories. The Reminded circuit often said the newly mentioned spelling regardless of whether the change was real. Merely increasing the number of new names spoken would reward some of these errors. No full pass.
