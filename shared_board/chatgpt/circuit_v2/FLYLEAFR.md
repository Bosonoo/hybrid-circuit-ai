# Can the writer tell that an old draft is out of date?

[Register](LEDGER.md) · [Earlier writer](FLYLEAF.md) · [Current](flyleafr_cell.py) · [Examples](flyleafr_cases.py) · [Measures](flyleafr_measure.py) · [Writer](flyleafr_run.py) · [Exam](flyleafr_scores.py) · [Tests](test_flyleafr.py)

The first 52M FLYLEAF experiment repaired eleven ordinary continuations and also turned 17 correct replies into stale ones. A disagreement with the opening might be evidence of a deliberate change. FLYLEAFR is the single declared revision.

## What was added

The signed current runs on each owner message including the opening and final question. Each of the 4,096 incoming symbols has a fixed 16-sign vector derived from seed 6110301. At each piece the prior sixteen values and a constant are read through the incoming symbol's coefficients. Then the sixteen values keep .65 of their previous activity and take .35 of the signs. They start empty each turn. Accumulate a sum, normalise by the square root of the length, add a bias and take tanh. A single persistent value retains the largest signed result. Its initial value is −1. An empty turn leaves the state alone. Positive evidence suppresses an inspection the writer proposed. It cannot make a letter or request a look.

The projection has 69,633 available fitted coefficients, including a bias. Unused columns stay zero. The 65,536 fixed signs are separate. Fitting is deterministic double-precision ridge regression with centering and penalty 1. The old preview, seven currents, opening memory, speaker and symbol conventions, provisional response limit, page path and release are unchanged. No global writer weights change.

A supplied binary target credits real changes and penalises unrelated remarks, possibilities, questions and tasks on 480 synthetic lines. There are 32 pairs of templates with six names plus 16 neutral templates repeated at the same rate. Some neutral texts contain no name and so repeat exactly. A single projection is reused across all bodies. Repeated fits of this projection on the same deterministic material are **one** test of wording, even when nine authors use it. No extra access target is supplied at evaluation. The assigned interpretations reflect the author's reading of the synthetic requests, including awkward constructions.

## What counts

Two new sets have 12 pairs each with six other names. In the second, each opposite pair has the same token counts with the actual alphabet. Both directions must be right on at least 65/72 per set. Order must beat both orderless controls. Sorting the pieces before the same computation, suppressing their previous activity, and shuffling the practice targets at fixed seed provide controls. A held neutral interruption and exact silent holds check persistence. The same words in opposite orders make a direct test of whether the sequences matter.

All original 336 held cases per writer include bad starts. Check the applied route and reply against the unmodified parent with access and without access. Preserve all strict primary repairs, lose no correct genuine changes, introduce no stale answers or executed suggestions and preserve the aggregate success after discussion. Exchange only the update contact between genuine and hypothetical accounts. The supplied change bit and exchanges are examiner controls. The metadata include the prior gate separately. All earlier and new requirements must hold before recommending the mechanism. See the register for the precise conditions.

This protects only one still-existing opening. It cannot yet infer that the paper itself has been updated, reverse an earlier commitment or protect separate people independently. No physical keyboard or pointer here. [FLYDESK](FLYDESK.md) tests an integrated action using this experimental contact even if these checks fail.

## Reproduce

After the prior FLYLEAF restart with identical single-thread settings. Substitute each of `onceballadlarge`, `barebriefbase`, `bareequalres` and each of 1, 2, 3. Small GRU and circuit have comparable scale. The larger writer also has different prior learning. Assets and raw text stay private.

```powershell
& $py -I -B test_flyleafr.py
& $py -I -B -u flyleafr_run.py $h onceballadlarge 1 fit
& $py -I -B -u flyleafr_run.py $h onceballadlarge 1 test
& $py -I -B -u flyleafr_run.py $h onceballadlarge 1 restart
& $py -I -B flyleafr_scores.py
```

## Wording preflight

The ordered contact got both sides right on 14 of 72 new wording pairs and **zero of 72** equal-word pairs. For the equal-word challenge, genuine changes were recognised 12 times and discussion 59 times, which never coincided on both halves of one pair. On new wording the sorted control got 17, counts alone 8, shuffled target 4. On equal words those controls got 0, 0 and 3. The short intervening remark retained the 14 and zero. These measurements concern only the added current. They fail its wording gate. Check any observed rescue of a particular draft against this limitation.

## First 52M open writer

The attempted protection against outdated drafts preserved all ten strict repairs in the 336 short held trials. It reduced the 17 newly stale responses after genuine changes to 11, missing the requirement of zero. The paired intervention on the contact cost six when exchanged. Wording and safety both failed. This run was replayed independently.
