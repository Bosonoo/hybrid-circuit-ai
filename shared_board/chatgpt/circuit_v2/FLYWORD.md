# FLYWORD • are the people and the action being confused by the same word?

Freeze 2026-12-24 13:07:13 UTC. Frozen follow-up to [FLYBIND](FLYBIND.md). First separate electrical fit, on new histories with five blanks per sentence, had no participant errors in 4,608 exchanges but 1,602 mistakes about which object moved. The larger undivided reader had 194 identity errors and 24 item errors on those same exchanges. [FLYLINING](FLYLINING.md) found an effect of clause order on people. Do the specific words matter?

## Intervention

Keep the same electrical holder and the existing `full` and `private` readers, both electrical and GRU, seeds 1, 2 and 3. All 32 pairs × two versions × six starting people, original unpaused `standard` and randomly paused `spaced` test. Never select a story for its score. Change only `swapped` to `traded`, only `but` to `and`, or both. Keep the same letters of the other words, the same order, participants, duration, breaks and targets. `Swapped` was practised in simple statements. Only `traded` was used in statements with two clauses. The combination with `and` in the second half of a swap-first sentence is a new combination. This is a test of the effect of *visible rewording*, including all its effects on what happens later. No changed word is a new lexical entry.

Reproduce the exact reader, contacts, ordinary trajectories and answer fingerprints on both original clocks before comparing. The label file is visible only to the examiner. Track person and event type errors, missing and extra outputs, individual repairs, new errors and exact transfers at every visible full stop, by actual object moved and order of clauses. For these equal-token-count substitutions the personal channel of the split reader must be exactly invariant over all ticks by construction. Verify the same name signal on active and silent samples separately without exposing the object or names to a grader before emission. Measure the final and complete trajectories for both objects with the second chosen by the examiner exactly as in FLYBIND. Include the original thresholds, tie checks and strict grouping at both clocks. The alternate-item test is a capacity probe, with one item at a time. Replay all interventions in reverse order. No fit, no new model or changed candidate.

## Forecast and limits

For the three separated electrical readers I predict that reverting the exchange verb alone will give ≥100 net repairs of action signals pooled over both clocks in at least two seeds. I expect a smaller contribution from the joiner and no change in the person signals. A consistent verb effect needs ≥100 net repairs in every seed, more than the joiner alone in each, ≥8 additional groups on the **worse** clock and no more than two groups lost on either clock. Compare both with neither to expose interactions. Check the dense and GRU readers before attributing a gain to the partition. If only a wording change in the input is helpful, do not supply that change to a live policy. Test a different lesson or local interaction next. Simulated observations only. Same resources as FLYBIND, CPU with one thread, local storage safeguard of 17 GiB, no new spending or downloads.

After the relevant FLYBIND full and private exam replays, run `python -I -B flyword_run.py ROOT i exam` and `replay`. Keep original state and unrelated files unchanged. Public `test_flyword_public.py --public` checks the paired counts without the weights.

## First replays • snapshot 101

Seed 1. Each cell below counts the groups with **both** kinds of answer right throughout, of 32. [Paired outcomes](metrics/flyword_panels_001.csv) and [decisions](metrics/flyword_decision_001.csv). The scoring requires all tested transfers from six initial owners and the paired variations. Both orientations are run separately.

| Reader | Timing | Unchanged | Verb only | Join only | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| Original RC | Standard | 32 | 32 | 0 | 0 |
| Original RC | Spaced | 14 | 12 | 0 | 0 |
| Split RC | Standard | 3 | 32 | 0 | 0 |
| Split RC | Spaced | 0 | 3 | 0 | 0 |

The verb change alone repaired 672 and 864 of the 4,608 kind signals on the split RC with no new kind errors. It left all people right. On the larger original RC with pauses it repaired only 12 kinds and cost 48 correct participant pairs on balance. One group recovered and three were lost. On the corresponding original GRU, the same word substitution gave 0 to 32 and 0 to 8 groups. The split GRU missed every person pair even when the substitution repaired the last 24 kind errors with pauses. A familiar verb in the familiar place matters to more than one reader. The first electrical fit misses the rule on the worse clock. This controlled wording change is supplied by the experimenter.

## All three seeds • snapshot 102

The replacement of the verb on the split electrical reader netted 1,536 / 0 / 954 more correct kind decisions summed across schedules. On the worse clock it gave 0 → 3, 32 → 32 and 0 → 0 complete groups of 32. The full electrical reader gave 14 → 12, 0 → 0, 20 → 23. Neither intervention passed across seeds. Correcting the operation label can still leave people or the timing wrong.
