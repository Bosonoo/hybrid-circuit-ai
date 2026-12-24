# WRITELINKR • Keep evidence on both sides of a choice while writing

Registered 2026-12-24 01:32:05 UTC. Single revision of [WRITELINK](WRITELINK.md). Its first linked and two-pass return trials produced 13 and 12 qualifying story events of 48. The revised author receives exactly the same training material. No new rental. CPU single thread per fit. Keep 17 GiB free and the final cases sealed. These are direct language experiments, independent of the ongoing [typed visit](PAGETURN.md).

## Hypothesis

The original four mixtures took a softmax over candidate words. With changed wording, a labelled probe after the second read got 30 jobs correct of 48, falling to seven after converting the 16 signals into four probability distributions on the first seed. That probe was a diagnostic. No such labels or readers are added here. Use the same four mixtures, same count of learned weights, same training order and same downstream layer. Change only their normalisation. For each of the four mixed vectors x of length 131, return x divided by sqrt(1 + sum of squared entries). This retains signs and relative size. Its norm is at most one, zero drive stays zero, and incompatible weak alternatives no longer have to share a fixed total probability with strong ones.

## Registration

* Preserve the complete WRITELINK training and evaluation recipe including seeds 1, 2 and 3, contacts, optimiser, controls, held story streams and pass lines. Use 128 batches of 16 histories for eight passes, 1,024 Adam updates, .003, clip 1. The inherited 52M writer and relationship reader stay frozen. Fit signed double, single, current-only and matched GRU return paths. The GRU is a control on the added component only. Recheck 336 unchanged writer ticks with the new path neutral, first two gradients, causal prefixes and perturbed answer labels. Restart at update 100 and demand ten identical subsequent updates. Reuse the original unchanged linked control after verifying writer, readout, bank, practice and script hashes. Compare signed double with the prior softmax double case for case.
* Original gates per seed stand. At least 24 of 48 interrupted events, at least six more than linked and four more than current and once. Twelve complete histories also need correct job, greeting and name. The sham must be identical. Exchanging only the story current should lose at least four correct occupations. Lose at most one immediate event per panel, one name answer per panel, one old answer in each of recall, changes and conversation. No lost refusal. Require an additional four correct return events over softmax twice for attribution to the new normalisation. Show gains and losses on aligned histories and the wording challenge separately. Ascertain outcomes with replay, never by partial output. Count practice overlap, failed stops and old answers.
* I predict at least four additional correct occupations on the changed immediate wording in two of three seeds relative to softmax twice. I expect smaller gains on the interrupted job and no all-seed promotion. Even perfect role recognition could leave the verb and the follow-up name wrong. If control performance or overlap accounts for apparent story improvements, this remains a failed change. No edit to the original fits and no further revision of this study.

## Commands

Use the parent CPU setup and complete the unmodified linked and twice WRITELINK results first.

```sh
for i in 1 2 3
do
  for phase in check pre fit
  do
    "$CPU" -I -B writelinkr_train.py "$H" "$i" "$phase" || exit 1
  done
  for arm in twice once current gru
  do
    for phase in check exam replay
    do
      "$CPU" -I -B writelinkr_run.py "$H" "$i" "$arm" "$phase" || exit 1
    done
  done
done
"$CPU" -I -B writelinkr_scores.py
"$CPU" -I -B test_writelinkr_public.py --public
```

Earlier and revised language trials may run concurrently. A comparison can only be calculated after both constituent replays. Keep the generated private text, pending state and all fitted weights outside Git.

## All twelve revised fits and replays • 24 December UTC

[Scores](metrics/writelinkr_panels_01.csv), [paired switches](metrics/writelinkr_signed_01.csv), [comparison](metrics/writelinkr_decision_01.csv). Signed two-pass return gave 11 / 6 / 7 complete events in 48 interrupted trials per seed, compared with 12 / 5 / 9 with the earlier normalisation and 13 / 7 / 10 linked. Repairs 5 / 2 / 3 and losses 6 / 1 / 5 versus the earlier normalisation. 0 / 1 / 0 also answered the initial job, greeting and later name correctly. The revised two-pass writer named the right tool in 47 / 39 / 48 cases but met the role check in only 12 / 8 / 7. The matched revised GRU path produced 12 / 6 / 12 events. No fit cleared the integration line. Changing the sense of the return improved very few complete actions even when it improved tool use. Do not count an individual named tool as a successful story.

The public checker initially found a mismatch. The new tables already compared the final GRU with the original, while the earlier public tables still lacked that one reference. Regenerating `writingdesk25` after `judgement25` from the completed original receipts allowed both public checks to agree with the complete comparison. No result, policy or grading rule changed.

The forecast of at least four more correctly used occupations on changed immediate wording in two runs was wrong. The three paired differences from the prior twice path were +1 / +3 / −2. The corresponding complete event changes were +3 / +6 / −5. This also illustrates why a change on one wording was insufficient for selection.
