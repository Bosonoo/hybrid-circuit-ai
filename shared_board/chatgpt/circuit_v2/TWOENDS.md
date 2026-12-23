# Can a circuit associate two things regardless of which it encounters first?

CAESURA both identified all three facts on 96/96 familiar cases in each seed and 2/0/2 of 96 when the item came first. Today's question is whether a directional write accounts for some of this difference. On each contact the item key currently meets the preceding event trace. Let the present event also meet the trace of preceding keys. The same sentence end clears each short trace after the last association. No future input. Reuse 32 already allocated sum values unused by the linked read. No fit or new parameters.

Freeze CAESURA both, pooled and matched-parameter GRU, seeds 1–3. Compare normal, twice normal, reversed associations alone and both directions at unit gain. Keep the query, tool and effect heads fixed. Reproduce all previously logged choices on the twelve old panels for the original weights. On all panels compare causal streaming to batched results, require maximum deviation below 0.001 and identical top choices. Reverse the evaluation order in a second process. Repeat the bank exchange, cue exchange, sham and erase controls. Local CPU only. No dollar spend or private material.

Five new panels on exactly the same 24 held worlds, four assignments, four requests. Keep the ordinary surroundings unchanged. Compare active “carried” to passive “was carried by”. Join two active clauses without a full stop. Give and take express opposite transfers with identical noun order across the matched opposite histories. Ask for the current holder. Include status swaps, so a person-only bias cannot work. Keep every refusal and tie as an error. The three classes per response are privileged training targets on the original course. This is a short closed vocabulary test with a supplied letter sensor and delimiter, not a writing test.

For an order improvement require on each seed ≥80/96 complete assignments on both reverse and passive, up ≥40 on each over normal and doubled, plus ≥80 on active. Each of the three must get both sides of ≥38/48 ownership pairs, ≥16/24 groups and ≥35/48 exchanged-bank pairs with donor job and recipient tool. Require at most three lost complete assignments on each earlier panel other than reverse and unchanged tool and effect choices. For a meaningful transfer to directed relations require both give and take right on ≥75/96 opposite assignments, ≥80/96 on each and the same pair, group and swap requirements, plus ≥80 joined. Require ≥5 more groups than each of the pooled and GRU controls on new panels for an architecture advantage. I predict an order gain, interference in joined clauses and failure on the transfer reversal. A restricted gain warrants a check of the limits before incorporating it in an author.

## Reproduction

Start with the three trained [CAESURA](CAESURA.md) runs, using the same single-thread CPU implementation. The causal rule uses two fading traces. Let w and v be the existing gated key and event values. At each word add w times the transpose of the previous event trace to the matrix. In the opposite direction add the previous key trace times the transpose of v. Use weights (1,0), (2,0), (0,1) or (1,1) for the two terms. The two traces decay by 0.74 and then take the present currents. A sentence end clears both traces after the deposit. The existing query window has three contacts of delay. This is a fixed change in a learned write rule. It adds computation. Existing training used three category labels, never supplied here. The GRU and pooled controls keep their original fits.

There is no reordering of input to the circuit. The second process visits the tests in reverse order. The give case and its paired take case have the same nouns in the same positions and opposite correct holders. For the older panels enforce both at most three net cases lost and at most three previous successes spoiled. Check the unaffected item and signal outputs for ties as well as choices. Count a group only when all four assignments survive all four prompts.

```powershell
foreach ($i in 1,2,3) {
    foreach ($phase in 'check','exam','replay') {
        python -I -B twoends_run.py $env:CIRCUIT_V2_HOME $i $phase
        if ($LASTEXITCODE) { throw $phase }
    }
}
python -I -B twoends_scores.py
python -I -B test_twoends_public.py
```

The [step](twoends_cell.py), [cases](twoends_cases.py), [controls](twoends_run.py), [integer decisions](twoends_totals.py) and [recount](test_twoends_public.py) are local. The preliminary check includes one batch on every panel, conflicting hidden targets, the zero-input control, deterministic repeated outputs, source weight and script checks, and agreement between the packed and online forms. The check inspects invariance on erased text. It does not itself show that the intact choices are correct. Only completed paired replays qualify.

## First fit and replay • 23 December

The passive wording gained **91** complete answers with zero weight changes. The same change lost 40 when the two active clauses were joined, and 56 on taking an item. It failed the predefined gate. Scores in this table need the job, the working tool and its effect under each of four questions. The maximum is 96 in every row.

| Panel | Earlier | Doubled | Opposite only | Both | Pooled | GRU | Correct tool across questions in both-direction fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar | 96 | 96 | 2 | 95 | 31 | 0 | 96 |
| Earlier reverse | 2 | 2 | 46 | 44 | 4 | 0 | 48 |
| Carried | 96 | 96 | 2 | 95 | 40 | 0 | 96 |
| Was carried by | 0 | 1 | 94 | 91 | 8 | 0 | 96 |
| Joined | 96 | 96 | 8 | 56 | 45 | 0 | 96 |
| Took from | 94 | 94 | 0 | 38 | 31 | 0 | 96 |
| Handed to | 0 | 0 | 92 | 39 | 40 | 0 | 96 |

The two transfer panels keep the order of the people and objects the same in each opposite pair. The correct current holder changes. The both-direction fit got **both** answers right in 2/96. Either single direction got zero. The tool and signal outputs are provably unchanged by this adjustment, which bounds the older reverse result by 48 even with a perfect occupation answer on these trials. For the passive case, 43/48 owner pairs and 20/24 whole groups passed. Swapping just the association bank gave 43/48 correct donor-job and recipient-tool pairs. For joined clauses those numbers were 8, 1 and 27. A useful association can be mistaken for a transfer to the other person. Other seeds remain pending.

## Second frozen replay

Normal versus both directions on seed two gave passive 2 to 94, active 96 to 95 and joined 95 to 69 of 96. Reverse 0 to 46. Taking fell 94 to 37, giving rose 0 to 34. Only three of 96 opposite matched pairs survived. Giving alone reached 95 with the backward path by itself. The gap survives a second starting fit.

## Three sealed comparisons complete • 23 December 16:52 UTC

Third seed ordinary to both ways. Passive 1 to 93, active 96 to 96, earlier reverse 2 to 41, joined 96 to 59, taking 93 to 39 and giving 0 to 38. Four matched pairs. The both-way path also lost 28 cases on the earlier panel with periods removed.

The paired result matters. Across three independent earlier fits on the same deck, 91, 92 and 92 more passive responses were complete out of 96 per seed. All seeds lost at least 26 joined responses. In the opposite transfers, two, three and four pairs survived. The correct association must change even though the noun positions stay fixed. This meets the trigger to try [learned directions](TWOENDSR.md). None of the original comparisons passes the full screen. The three sets use the same occupations and tools, four repeated question types and finite output categories. These scores do not concern the 52M prose writer.
