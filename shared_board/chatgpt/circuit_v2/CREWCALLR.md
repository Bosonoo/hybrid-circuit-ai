# CREWCALLR • broaden experience at fixed token counts

## Exposure control

* Keep the complete fixed [CREWCALL](CREWCALL.md) network, owners, instrument contacts, original teacher, vocabulary, losses, 32,000 updates, clips, initialisation, arm-specific weight count, questions and stopping rules. Use only its rc and gru starts with the same 0.2 AdamW decay. Keep the earlier inconsistent and zero-decay runs as context only. All new arms train on full batches of 18 groups × 16 replies and exactly 864 scored targets per step. Use one CPU thread per fit. No remote exposure, new permissions or costs.
* Three independent seeds per learner and arm. Match the frequencies of every individual symbol at each of the six observation positions and four output positions **in every update**. Match actor positions exactly. Every arm has the same 54 distinct observed person-tool contacts, the same nine practice teams, the two complete orders, two allocations, both requested effects and both answer types in each group. Never train any of the nine monitored groups, 27 reserved new attachment groups or 27 reserved teams. No new answer slot, identity code, planning time or search at evaluation.
* Fixed permutes the original 18 group rows each step. This controls for a different summation order, which could change a long run. Team also redistributes the original instrument pairs between familiar teams in each band, giving 54 groups. Rich also independently redistributes the individual instruments within each band for 99 distinct groups, keeping each team's two effect alternatives matched to Team. The same people keep their original set of possible instruments. Both broader arms can differ in frequency of individual attachments. They both change example correlations and stochastic gradient noise. No claim of isolating all possible meanings of diversity.
* Use 192 balanced teaching tables once per cycle in a fixed random order, then reshuffle. 166 complete cycles plus 128 steps. Each table occurs 166 or 167 times. The original probes still ask whether the 18 original groups were learned. On the final weights also report practice over **all unique groups** actually presented to each arm. Differences in pass time on the 18 groups therefore cannot by themselves prove a delayed change over the entire course. No held outcomes used to select the tables.
* Before training, the deck checksums from `python -I -B crewcallr_cases.py` are `04567444cf2cefb72739216e008e11a7f101b3db79e61bdc45a48413b8c078b2`, `fe932fdce2fbd9b1c55ea89559533bb5bc5d83599c4fe49b53fb6390a2bf81d3` and `30a7ed82435e6556c76cabdea24d167c7c5147713818a8ea9c167d62fe2eea44` for seeds 1 to 3. The public test replays all miniature outputs. No plot or free conversation is produced here.

## Decision

Keep the original delayed, terminal and transfer marks. Count accurate complete events and who-plus-event together. On **each** of both 216-case panels a general result requires at least 90% complete replies, events and both, and at least 70% of wholly successful groups. Separately call an intervention helpful on one specific panel only for a gain of at least 20 percentage points on both-correct cases on that panel in all three seeds over Fixed, with no regression over two percentage points on the other panel. Compare Rich with Team by the same rule. Also count the actual repairs and spoils. Keep person, action, item and same-answer errors separate. Never choose a best step or learner. Require independent restarts with ten exact updates, two identical examinations, earlier leakage checks and all original checkpoint checks. Keep the original pilot forecast and 17 GiB study floor.

Prediction. More combinations should help with the choice of action. I doubt this alone will teach how to bind a person to an unfamiliar item when a group variable correlated strongly with the answer in practice. I expect fewer than three passing electrical seeds and no clear family advantage. This is the single education revision of CREWCALL.

## All 18 endpoints • 26 December

Successful independent replays, two exams per fit, 39,744 individual held and practice response records checked by the [portable test](test_crewcallr_public.py). The electrical model has 21,664 parameters, GRU 21,920. This is a small symbolic test. Both networks scored every one of the original 288 training questions correctly at the endpoint.

| Learner and course | New attachments, both /216 | New teams, both /216 | Complete groups on each /27 |
|---|---|---|---|
| Circuit Fixed | 134 / 152 / 131 | 102 / 96 / 85 | 5 / 6 / 3 and 0 / 0 / 0 |
| Circuit Team | 174 / 126 / 191 | 98 / 110 / 102 | 13 / 9 / 20 and 0 / 0 / 0 |
| Circuit Rich | 216 / 216 / 214 | 104 / 110 / 115 | 27 / 27 / 25 and 0 / 0 / 0 |
| GRU Fixed | 115 / 45 / 82 | 120 / 135 / 131 | 1 / 0 / 0 and 0 / 0 / 0 |
| GRU Team | 35 / 14 / 83 | 153 / 119 / 122 | 0 / 0 / 1 and 3 / 1 / 5 |
| GRU Rich | 90 / 72 / 101 | 129 / 176 / 171 | 3 / 9 / 6 and 9 / 13 / 10 |

The one narrow gain meeting the [decision rule](metrics/crewcallr_decisions_001.csv) was Circuit Rich over Fixed on unfamiliar attachments. My pessimistic forecast there was wrong. It did not meet the required gain over Team on every seed. The overall gate failed across all fits. The GRU performed better on all three Rich new-team cases. The circuit got the action and tool on 216/216 across unfamiliar teams in each seed but named the wrong actor 112 / 105 / 97 times. The matching count of 144/144 on monitored replies in all six Rich endpoints was a poor guide. See the [complete panels](metrics/crewcallr_panels_001.csv), [matched changes](metrics/crewcallr_comparisons_001.csv) and [dates of learning](metrics/crewcallr_results_001.csv).

Use the existing isolated CPU environment with CIRCUIT_V2_HOME set to TRIALS. Generate and test the decks first. Run the following pilot for 1/rc/rich and 1/gru/rich. Repeat the three subsequent commands with each seed 1–3, rc and gru, fixed, team and rich. Use a new process for each phase. Run the final two commands after the fits.

```
python -I -B crewcallr_cases.py
python -I -B crewcallr_run.py TRIALS pilot 1/rc/rich
python -I -B crewcallr_run.py TRIALS fit 1/rc/rich
python -I -B crewcallr_run.py TRIALS exam 1/rc/rich
python -I -B crewcallr_run.py TRIALS repeat 1/rc/rich
python -I -B crewcallr_scores.py
python -I -B test_crewcallr_public.py
```
