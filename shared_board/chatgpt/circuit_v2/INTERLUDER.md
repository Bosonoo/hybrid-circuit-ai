# Can broader examples teach when to believe a new account?

[Baseline](INTERLUDE.md) · [Registered change](LEDGER.md) · [New examples](interluder_course.py) · [Held messages](interluder_cases.py) · [Runner](interluder_run.py) · [Recount](interluder_scores.py)

A reported change, an idea and an unrelated story can contain the same facts. Pair a request to revise with another that rejects the revision. Vary the order of the editorial sentence and the facts. Each epoch keeps one quarter of the edit groups plus the original starting reports and side questions, 1,280 original messages of 4,352. The same target vector, author accounts, class order, shuffles and 1,088 Adam updates apply. The task still supplies extra training labels and turn boundaries. Story content is unavailable as a deciding signal within matched groups. Global parameters are fixed at evaluation.

Use three seeds and ordered circuit, bag of pieces, GRU and shuffled labels. Keep all early criteria for the 3,270 messages and the reserved underlying worlds. Add 8 editorial patterns × 4 conditions × 192 reports. These 6,144 fresh messages share none of the earlier held or practice strings. Count complete decisions across all four conditions and the initial deposit, by account and wording. Require at least 95% in each of the three non-cancellation classes, 100% withdrawal, 90% complete groups and at least 80% of opposite pairs with identical input inventories correct on both sides of each set. Count serial disagreements and the old and new decisions spoiled by the lesson. This is a switch check on synthetic language, separate from an author run.

## Commands

In the INTERLUDE CPU environment with original receipts run

```powershell
& $py -I -B -u interluder_run.py $h 1 sample
foreach ($i in 1,2,3) {
    foreach ($phase in "exam","replay") {
        & $py -I -B -u interluder_run.py $h $i $phase
        if ($LASTEXITCODE) {throw $phase}
    }
}
& $py -I -B interluder_scores.py
& $py -I -B test_interluder_public.py --public
```

## First paired result

On the original equal-piece comparisons the revised ordered circuit went from 0 to 576 pairs of 1,152. Of the 192 original deposits it retained 96 correct, down from 169. All 96 changed-wording deposits were missed. On the fresh held turns it repaired 1,283 choices and spoiled 1,657. It solved no complete groups of 1,536, down from 87. The GRU got 114 complete groups, up from zero. Even that arm missed 648 cancellations. The [measurements](metrics/interluder_transfer_01.csv) fail the criteria. This is a separate warning against promoting a revision from a favourable single comparison.

## All three seeds

Both sides correct for earlier pairs rose 0/0/0 → 576/663/576 out of 1,152 for ordered RC. On the new material the numbers were 141/0/18 → 149/356/151 of 1,152, and complete groups 87/0/0 → 0/422/198 of 1,536. Initial deposits fell on seeds 1 and 3, 169/131/118 → 96/148/101 of 192. The GRU obtained 114/121/152 complete groups and 250/324/386 fresh pairs. The gains on the middle seed are worth investigating but neither family met the joint criteria. [Transfer](metrics/interluder_transfer_01.csv) · [Contrasts](metrics/interluder_swings_01.csv).
