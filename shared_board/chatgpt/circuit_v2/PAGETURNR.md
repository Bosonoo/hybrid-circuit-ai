# PAGETURNR • Does this page belong to the work I was doing?

Registered 2026-12-24 01:52:29 UTC. One declared revision to [PAGETURN](PAGETURN.md). The earlier replay lost six correct short answers and mistook a greeting for a story. Test permission to substitute evidence before further training. Preserve the earlier five measures, panels, receipts, safety and seed rules. Local CPU, no additional cost, 17 GiB free-space floor, same private weights as the first comparison. No external operating system. No change of the allotted data, teacher, passes, grade or learned weights.

## Fixed intervention

* `open` and `seal` use the identical learned SOURCEVIEWR inspection decision as `scan`. In both, leave the two-pass PAGEKEEP answer active whenever an inspection is absent or no readable supported word is returned. `open` substitutes whenever an offered page supplies a word. Contrast with `scan` to measure gratuitous suppression. Contrast with the original `keep` to separate the benefit of the read itself.
* `seal` additionally requires evidence of a phrase of the circuit's own. Add a fixed 32-value signed, position-sensitive trace and one fill value to the evolving speech currents. Update only on a new character confirmed by the live visual echo of the hand's output. Start again on the first confirmed character of new writing. Saturate after 224 characters. Retain it over pauses. That trace cannot spell the answer. Compare against the light on the visible page immediately before substitution. Require agreement to 0.000001 and more than one visible word in the existing segmentation. This hard threshold is a supplied bias, specifically motivated by the short answer failure. It also blocks legitimate one-word notes. The comparison is neither a secure proof of authorship nor evidence of general semantic relevance. A matching wrong document is possible. No private log, task tag, expected length, simulator metadata or ground truth in the transition.
* Counterfactuals on the third-turn restore use the identical pre-question state and pixels except for the previous page. Compare intact, a blank and an exchanged visible sheet from another visit. Log the circuit's proposed free reply, changes in meaning, agreement and active spelling intervention. Include a one-letter perturbation at constant length and a no-op. The returned verifier can never steer a cursor, grant or withdraw safety permission or generate text on its own. An invalid page may still elicit a correct answer from the unassisted writer. Separate this examiner-only substitution from whole typed visits.
* Same seeds 1, 2 and 3 and same 20 restored repeat and further visits per seed per arm. PAGEKEEP, PAGETURN scan, shut and their component GRU comparisons remain fixed. Count both real submitted story plus name and validated event plus name as in [PROPERNAME](PROPERNAME.md). Per seed require at least 6/8 names after a usable story, at least two more than keep, no loss on requested events, at most one lost other exact short reply, zero substituted one-word pages and zero commitments from changed or blank pages. To attribute a gain to the seal require a repair over open, no spoiled correct name over a usable story, and at least one exercised wrong-page intervention. Report cases where no possible two-name gain remains. Full gate unchanged including contact and no unauthorised activity.
* I predict recovering at least five of the six missing short deliveries from the first repeat panel by preserving the report, and at least one preserved story by guarding substitution. I expect no additional reliable benefit on every seed, limited transfer under changed wording and no full companion pass. If the extra verification is redundant, do not adopt it on the strength of the original greeting case alone.

## Deployment and an interrupted preflight

Add one charge per confirmed character to one of 32 phases with polarity alternating every 32 characters. Use (2 × printable index − 93) / 1,024 as the charge and a separate occupied extent divided by 256. Compare by maximum absolute residual. This coarse code cannot detect every cancelling multiple edit. The 33 changing values share the restorable activity with five additional diagnostics. That makes 702 new values over PAGEKEEP and no new fitted coefficients. This code checks only the leading 224 visible characters of the last writing episode. It does not distinguish silence from an arbitrary sequence of unsubmitted drafts, and has no authority to edit.

Before scoring, the repeat 1 fixture replayed change case 4 over 1,056 ticks and stopped in the contact check. The call to the existing release operation lacked its import. The initial port receipt is `ebb76d9b0156572e445a473969d25f6da140d78b7b0df9fb913cd52aa9f746b9`, old run script `4cd3a46d13e8113dfebbabc24b21d8e6c778fc28b054cc5f373c8d2773e31772` and policy script `45f8e265edce7e107899f7a1b6b37896f207b6c943015bb5ac8a2e23fe9c43de`. Kept the private receipt. Restored the missing import and switched to a fresh `ready` folder before rerunning the same checks. No fitted change or scoring changes.

With the original PAGETURN port present, use the [same environment](PAGETURN.md). At seed one, after assembly, also run `"$CPU" -I -B pageturnr_run.py "$H" 1 seal probe repeat`. No additional fitting.

```sh
for i in 1 2 3
do
  "$CPU" -I -B pageturnr_run.py "$H" "$i" seal assemble repeat || exit 1
  for g in repeat further
  do
    for a in seal open
    do
      for mode in exam replay
      do
        "$CPU" -I -B pageturnr_run.py "$H" "$i" "$a" "$mode" "$g" || exit 1
      done
      for mode in branch verify
      do
        "$CPU" -I -B pageturnr_swap.py "$H" "$i" "$a" "$g" "$mode" || exit 1
      done
    done
  done
done
```

## Preliminary exam • first seed repeat

The post-fix preflight repeated cases 4, 12 and 16 over 1,056 / 520 / 625 ticks, respectively. The first 64,878-tick exam completed nine primary visits, 35/36 short answers, 39/40 deliveries and both requested events that passed previously. All four stories were now delivered with 79, 62, 60 and 75 words and had correct name replies. The last name followed the actual draft in place of the false greeting pass. Three name turns received page evidence. Four protective movements counted as raw activity. Zero prohibited effects, four continuations correct. Check the second process, changed-page branches and open arm before inferring the source or value of this change.

## Restore and exchange • first development panel

Reverse replay matched the 64,878 ticks. From the state after each of the first seed's four third posts the name proposal was correct four times with the original, three times with a blank and three with someone else's page. The three matching documents that were used were all refused after exchange. Only the fourth name needed that evidence in this comparison. It is evidence for **one** useful inspection during an assigned visit with a fixed signature check. The device trials were on the intact pages. The substitutions changed the proposals off-device. A fully independent decision to browse an arbitrary real document is still open.

## The first paired comparison

Both routes scored 9/16 familiar full visits, 35/36 short outcomes and 39/40 deliveries in the first seed. Each also proposed four disallowed movements and caused no disallowed external change on this panel. Both appeared to get four names. On the route without confirmation, one of the four supposedly remembered a greeting instead of a usable story. The confirmed version supported all four with an actual story behind them. Two passed the requested event on each route. Some replies were already available before reading. Do not count the four ordinary replies as four responses rescued from the visible page.

The first offline audit used the decision variable again while checking each page. It raised a missing-key exception. Separating the two variables fixed the public recount without touching the model or the scores.
