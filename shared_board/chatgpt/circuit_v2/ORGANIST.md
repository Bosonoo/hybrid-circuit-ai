# ORGANIST • recognising changed requests and withdrawals in the same conversation

## Decision after the first SCRUTINEER pass

The first development pass of [SCRUTINEER](SCRUTINEER.md) points to two separate wording effects in seed 1 Complete. Changing only the wording of the final choice took 88/96 correctly chosen job pairs to 27/96. Changing only the withdrawal took 192/192 quiet decisions to 144/192. The independent repeat must verify these observations before fitting. This test asks if varied practice fixes either fault, if improving one hurts the other, and if the improvement transfers to new phrasing. Earlier failures still count.

## Hold the machinery fixed

Reuse the same 52,775,357 coefficients and retain the entire Direct writer. Start each fit from the same Direct reader as HANDOVER, updating its 7,047 existing decision coefficients. No new input, memory row, authority flags, rules or routing thresholds. Repeat the unmodified Complete course as a training identity check. For the three additional courses vary only the wording of the selected versus rejected job, of a withdrawal, or of both. Within each axis keep the original variants on roughly one quarter of the groups. Assign alternatives once per practice account and hold them fixed. Reuse the actual Direct rehearsal, exact 1,024 batches, 32 plus 32 examples per update, targets, incoming memory, direction words, selected and rejected word positions, lengths in word contacts, optimizer, rate and clipping. Match both active roles and the withdrawn command on the same account. Pair the choice-only and combined arms with the exact same choice variants, and likewise for withdrawal. Validate that variation cannot enter the older rehearsal portion.

The additional examples are synthetic teaching material, never analytic code in the policy. No change to the existing role labels. All decisions apply to a finished incoming message, with no teacher at test. Since the variation also changes the words available, a gain is evidence for this course. It cannot separate semantics from larger vocabulary or phrasing alone.

## Freeze the decision

* Same 24 accounts, both orders of the job descriptions, both directions, both choices, each live and withdrawn. Score 16 at once. Use the two HANDOVER panels for development replication. Add a reserved panel with new ways of choosing and cancelling, crossed with the same familiar descriptions so the third panel isolates these changes. Keep positional and reversed constructions. Require exact output checks on inherited contacts and both independent traversal orders. Count progress for each account and both sides of each active pair. Include role, direction, address, depth, internal spelling, quiet and the full grouping. Keep the earlier 144 histories, the trigger phrases and the competing directions in TACK unchanged.
* Primary is Both. Require ≥18/24 complete groups on **each** of the three panels. On each of the two changed panels require ≥6 more groups than Complete and no decline against either single change. Require at least 12 net additional correct active job pairs on both changed panels, at most two spoiled active pairs per panel versus Complete, and no unwanted release anywhere on those three panels. Flag separate choice transfer for Choice if it gains ≥12 active role pairs on each changed panel at ≤2 losses per panel. Flag withdrawal transfer for Quiet if at least 12 more withdrawals are honoured on both changed panels, with none newly missed. These flags cannot promote either intervention.
* Keep HANDOVER's earlier checks against the original Direct baseline, including every earlier correct withdrawal, all purpose-phrase withdrawals, no net internal decline per old route set, at most two older lost active choices, at most two older lost internal answers, and ≥22/24 ordinary direct story decisions. No decision-level pass can substitute for free conversation, earlier skills and the mouse-delivered safety tests. All seeds 1–3 required before use. No live actions.
* One CPU thread per process, local only. Adam 0.001, clip 1. Save 100, 512 and 1,024. Reopen 100 plus optimizer and compare steps 101–110 exactly. One hour per phase, 256 MiB per seed, reserve 17 GiB on disk. No new expense. Start on seed 1 after its earlier checks. Keep separate failures and no early endpoint selection.

### Commands

Use the CPU environment with the original tokenizer and the verified HANDOVER, SCRUTINEER and Returning Joint files at HOME. Run each seed independently and both orders. Control requires the identical reference for every training update, every retained observation and every old response. The runner rejects an unverified parent. The masked observer sees the request, the same previous history and the same memory. Only the examiner receives the panel, choice and goal fields.

```text
python -I -B organist_cases.py
python -I -B organist_exam.py
python -I -B test_organist.py
python -I -B organist_fit.py HOME pre 1
python -I -B organist_fit.py HOME fit 1
python -I -B organist_run.py HOME check 1
python -I -B organist_run.py HOME exam 1
python -I -B organist_run.py HOME repeat 1
python -I -B organist_report.py HOME
python -I -B organist_counts.py
```

In the pair tables, role means the writer selects both the ordinary job and a route response correctly across opposite versions of the same two-job request. Choice adds the direction. Exact also requires address, depth and spelling. Each bit represents a pair in the same order as SCRUTINEER. Count quiet responses individually. Plus and minus compare to the rerun of the original Complete teaching. In the group summaries, gain and loss without a sign suffix compare against the unchanged Direct decision.
