# FAIRWAY • separate confidence about speaking from confidence about distance

## Frozen first study

A writer asked to follow a chain may have good evidence for answering, yet little evidence for choosing the first or the last link. The present 52,775,357 parameter circuit reduces the drive to put a word on the page under either kind of uncertainty. Try factoring only the first part. This is a mechanism test on *previously examined development material*. Interpreting the question remains necessary. More wrong answers would be an important loss.

On the first [TACK](TACK.md) Direct run after the correct internal word including stop, 22 of 57 new active turns did not deliver it. An exploratory join to [HANDOVER](HANDOVER.md) suggested that aggregating both destination currents could materially raise the drive (over 0.05) on eight of those 22. The same increase was possible on 10 of 39 other active misses and 12/91 correctly quiet turns. These are opportunities and risks before generation. The difference cutoff serves only as a description. Use all requests.

### Intervention

* Keep the frozen Returning Joint writer with Coupled, Direct command weights, all 24 TACK states with two short questions before and after the story, and both sets of eight opposed choices and withdrawals from the earlier state per account. Reconstruct all initial states, including generated text. Check the decisions, scores and unassisted responses against TACK, with identical measurements in reversed order. All starts 1–3 as dependencies arrive.
* Let probabilities O, Q, F, L be ordinary, quiet, first and last. Keep the original four-way choice, six read opportunities, stopping decision, ordinary and withdrawal pathways. Change only the two interpolations in MISSORT Both for a previously winning path with a positive-length read. Direct uses the original difference of squared top two probabilities s. Boost is the generic MISSORT control s + s(1−s). Group uses max(s, (F+L)² − max(O,Q)²), bounded to one, at both the returned spelling sites and opening drive. In exact arithmetic max is redundant for an eligible winner. Leave zero and one endpoints alone. Keep s for spelling continuation and report both fractions. Compare Group with Boost as well as the original. This control tests generic strengthening, not exact gain matching.
* No parameter updates, vocabulary changes, extra searches, answer labels, supplied commands or release interventions. Branch only from the actual frozen states. Use the verified shared neutral prefix calculation from TACK within a single account and repeat with the opposite order. Compare the two calibration accounts against a serial execution. Audit all raw starts including invalid attempts and withdrawals, first opening pressure, spelling with stop, and first changed output. A silent error differs from an active mistake. Keep every outcome.

### Decision

Primary is the 96 active unfamiliar requests per start. For useful transfer require at least six additional exact compared with Direct and three compared with Boost, at most one lost exact against Direct, no newly spoken wrong answer and **zero** additional attempts on any withdrawal, including familiar ones. Require at least four net additional complete unfamiliar quartets against Direct, no regression in complete familiar quartets, earlier short pairs or later short pairs. A quartet includes both choices and their withdrawals for one ordering. Keep every earlier failure and require each start to qualify. Report how many additional valid and invalid answers came from a correct internal choice versus a wrong one. All results here are language responses before simulated typing. Any candidate would still need fresh histories, older skills, zero unwanted proposals and complete desktop visits.

Limit each direction to one hour per start on one CPU thread with 128 MiB additional per start, 17 GiB disk reserve, local synthetic stimuli and no device or paid work. Keep partial records and resume at whole verified accounts. An incomplete pass cannot clear a gate.

### Calibration correction before exam

The first serial check stopped on a bad assumption in the measurement code. The signal named baseline in MISSORT is upstream of adding the opening impulse, but is *downstream* of putting the spelling sites into the drive. The word can legitimately change that signal. Check exact equality of all six incoming tensors at the interpolation boundary and preserve both downstream measurements. Continue to require equality of all unaffected responses and exact Direct reproduction. No registered outcomes, weights, cases or comparisons changed. The failed check produced no complete account.

### Local reproduction

Run after verified [TACK](TACK.md) completion for that start on the same local CPU environment. HOME denotes the private root. Run the checks in separate processes, one thread each. Use seeds 2 and 3 as the associated returning writers complete the earlier comparisons. A completed paired proof is required for export.

    python -I -B test_fairway.py
    python -I -B test_fairway_counts.py
    python -I -B fairway_run.py HOME check 1
    python -I -B fairway_run.py HOME exam 1
    python -I -B fairway_run.py HOME repeat 1
    python -I -B fairway_report.py HOME
    python -I -B fairway_counts.py

The counts command only needs anonymised tables. The first 480 reactions per start reproduce the previous Direct rows. Three versions have 1,440 reactions per direction per start, with identical-state controls and unchanged earlier contact readouts. The change index is zero-based, with −1 for no change. Record both the raw vocabulary proposal and the actual spelling. The same account contributes to multiple branches.
