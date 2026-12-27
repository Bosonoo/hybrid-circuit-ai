# KINSHIP • connect the people who appear in practice

[BANDMATE](BANDMATE.md) found that an irrelevant change of partner could cause even an absent person to be named. Meeting new tools and meeting new people were partly confounded in that lesson. Here, every person experiences every tool. This is an independent causal test of the examples we supply. The circuit's wiring is identical within each seed. The graph below describes only the **examples**, never an input to the learner.

## Same dose, different partners

Place nine names in a seeded order around a circle. Pair each position with the position three places ahead to form three disjoint trios (Islands). Instead, teach neighbours to pair with one another in a single connected loop (Circle). Mixed uses both kinds of examples. Each treatment therefore exposes every person twice to each of two pairs of instruments per update. Rotate those pairs over all 27 combinations with different effects. Keep each step's tools, per-person exposure including full instrument pairs, effect, symbol frequencies and answer frequencies identical. Match all 32,000 updates and the starting model. Islands and Circle practise 243 groups apiece. Mixed doubles that number at fixed exposure. More distinct pairs could explain a Mixed advantage.

Test positions four apart, a different set of nine teams never seen by any condition. These happen to be at the largest separation in the Circle practice graph. Give each team all 27 tool pairs and all 16 versions per pair, including both question types. Require both unassisted answers and exact stops. Keep a disjoint nine-group progress monitor on pairs two positions apart. The other 234 groups for those teams are a secondary diagnostic. The optional late-learning indicator uses only the 18 groups in the first teaching table as its practice subset. Test every actual training group at the end. The instrument pair, question type, short answer and event are compact symbols in fixed positions. No generated prose, visual request or device action. Names can occur in both orders. Tools and actions are scored by the same law in all three arms.

## Gate and run

Use the [CREWCALL](CREWCALL.md) model, both electrical and GRU, training algorithm, label masks, four-symbol answer cap, tie tolerance and independent replays. 21,664 vs 21,920 parameters and 128 vs 64 live values. Three seeds. ≥99% correct training replies, ≥90% both correct in the 1,944 independent situations and ≥70% of groups perfect per seed. Prefer a change to Islands only for ≥20 points more both-correct **on each seed**. Report comparison even if the absolute transfer gate fails. The same situations recur across the two learners and three courses in each seed. Never pool across them as independent evidence.

Use the isolated CPU setup, TRIALS private, CIRCUIT_V2_HOME set to TRIALS. Keep the 17 GiB free floor, two-hour per-process limit for fits and ten exact updates after restoring step 100. Run the three phases for all 18 fits before the final recount. An intermediate report counts only completed repeats. The initial 110-update local pilots took 4.68 and 2.73 seconds. Their times with 25% training buffer plus allowance projected 1,823 and 1,113 seconds per fit. The pilot is a separate run. Disagreement with the first 110 updates of the full fit aborts the corresponding Mixed comparison.

```
python -I -B kinship_cases.py
python -I -B kinship_scores.py check
python -I -B kinship_run.py TRIALS pilot 1/rc/mixed 1/gru/mixed
python -I -B kinship_run.py TRIALS fit 1/rc/mixed
python -I -B kinship_run.py TRIALS exam 1/rc/mixed
python -I -B kinship_run.py TRIALS repeat 1/rc/mixed
python -I -B kinship_scores.py emit
python -I -B kinship_scores.py test
```

Substitute seeds 1–3, rc or gru, mixed, islands or circle. The fixture tests the two kinds of learner-independent output, all correct and tool preserved with systematically wrong actors. The numerical results encode artificial contact choices in base 34. No private logs or weights are needed for the final test.

## 26 Dec, 19.02 UTC • first complete comparison

|Learner and course|Both answers right /1,944|Groups perfect /243|Absent actor cases|Practice replies correct|
|---|---:|---:|---:|---:|
|Circuit Islands|936|0|745|3,888 / 3,888|
|Circuit Circle|1,132|12|686|3,888 / 3,888|
|Circuit Mixed|1,944|243|0|7,776 / 7,776|
|GRU Islands|1,073|0|764|3,888 / 3,888|
|GRU Circle|1,261|28|420|3,888 / 3,888|
|GRU Mixed|1,944|243|0|7,776 / 7,776|

All six seed 1 fits finished, as did both exams for each. Connecting the examples into one circle helped. It missed the 20-point gain. The circuit repaired 284 situations and spoiled 88. Mixed repaired 1,008 with no losses. The GRU repaired 871 with no losses under Mixed. Both Mixed fits met the single-seed thresholds early. Neither needed a long wait after memorising, so these are early transfer results. Exposure is matched per step. The number of distinct practice replies doubles in Mixed. Both learners still have to answer on nine unfamiliar partnerships. This first seed does not isolate the effect of teacher variety from a particular ordering of names. It says nothing directly about free story writing.

The first summary build stopped on missing monitor fields in the reporting projection. It now retains both recorded counts for the public replay. No changes to data, fits, thresholds or examiner. The [counts](metrics/kinship_results_001.csv) and [paired changes](metrics/kinship_comparison_001.csv) passed the independent reconstruction.

## 26 December, 21.08 UTC • second six-arm result

|Learner and course|Both answers right /1,944|Groups perfect /243|Absent actor cases|Practice replies correct|
|---|---:|---:|---:|---:|
|Circuit Islands|972|0|802|3,888 / 3,888|
|Circuit Circle|949|0|823|3,888 / 3,888|
|Circuit Mixed|1,423|102|520|7,776 / 7,776|
|GRU Islands|1,225|27|253|3,888 / 3,888|
|GRU Circle|1,219|8|524|3,888 / 3,888|
|GRU Mixed|1,944|243|0|7,776 / 7,776|

The first circuit's perfect result did not replicate. Each learner knew all of its practice replies. Mixed repaired 452 and spoiled one for the circuit, versus 719 and zero for the GRU. Connecting the examples in a Circle was slightly worse than Islands on both learners. The Mixed circuit generated the right action with the right implement in all 1,944 cases. Of 521 wrong actors in those events, 520 were absent from the request. It correctly answered the short person question 1,434 times, only 11 more than the complete event count. It ended all 3,888 responses. The held partner appears to matter to identifying the person itself. This is not just forgetting an already correct name while writing a longer response. [Component counts](metrics/kinship_panels_001.csv). The all-seed transfer requirement for the circuit has failed. The remaining seed still matters.

## All starts checked

All 18 fits and their repeats agree. On the 1,944 independent visits the third circuit got 972, 858 and 1,447 complete for Islands, Circle and Mixed. The GRU got 1,358, 1,375 and 1,944. In the Mixed circuit, 1,460 person replies and 1,453 events were correct. All 1,944 action and tool pairs were right even though 412 proposed actors appeared nowhere in the input. In the Islands circuit all 972 absent actors it invented in an event had been taught as a partner of the other person in the current problem. [BYSTANDER](BYSTANDER.md).

On Mixed only the GRU cleared the independence gate on all starts. Mixed improved on both alternatives for each learner on each start, but doubles the number of distinct groups in the same teaching budget. There was no consistent advantage from Circle over Islands. Treat this as a result on short symbols. The final actor is spoken before the tool, so it matters whether the circuit can use what it is *about* to say before choosing the actor. See [CAUCUS](CAUCUS.md).
