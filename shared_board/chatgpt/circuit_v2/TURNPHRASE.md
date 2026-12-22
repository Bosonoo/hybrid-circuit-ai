# Can the reader tell a suggestion from a change?

[Registration](LEDGER.md) · [Matched readers](LIVEINKR.md) · [Counterfactual cases](turnphrase_cases.py) · [Replay](turnphrase_run.py) · [Results](metrics/turnphrase_summary_01.csv) · [Checks](turnphrase_scores.py)

A writer might see a plausible name and have no reason to use it. The owner may only have suggested it. Even if the writer handled the suggestion correctly, the next question could be asking what was originally there. This distinction matters when using an earlier draft as evidence.

## Frozen test

Take the six separately trained readers after matched practice. Hold the reading policy fixed, including its learned choice to inspect. Give each reader the same earlier request, first three words, then a tentative or accepted change. Ask separately about the original, current decision, most recent proposal, visible text and a turn where it should defer. A pair requires all ten answers across both histories. The format and the five roles come from [PAGECALL](PAGECALL.md). A matched GRU gets the same lessons, controls and optics. These are the small readers used in the writing project. The large prose generator and physical hand do not run here.

An examiner substitutes familiar wording for the edit, the question, both or neither. Only the edit intervention recomputes the event state. Original name, person proposed, text on the page and correct answers stay fixed. The question intervention uses **the same numeric state** as its unaltered counterpart. A rotation substitutes a familiar question from a different role. It tests whether any familiar line will do. A changed-file control gives a different visible name. The strict measure requires both the normal and changed-file answers, including inspection for the visible role. Other answers should survive the substitution.

The intervening examiner knows the meaning of the edit and the purpose of the question, and inserts a practice paraphrase with that meaning. This supplies information the deployed model would have to infer. No examiner supplies a spelling at answer time. Training used synthetic word contacts, role competition, self feedback, channel identity and a separately supervised optical projection. Five decisions use copies of the same state. No free prose, spontaneous real-world behaviour or keyboard control is scored.

## Full pairs out of 128

Each entry is the number correct with original wording, a familiar edit alone, a familiar question alone, then both substitutions. The last column requires a correct changed-file check too, with both substitutions on the extra set. Values, far and extra use the old frozen panels. Fresh uses 128 separately drawn paired scenarios, four new event contrasts, 15 new question variants and a new name pool. Each panel reuses prompts across seeds and conditions.

|Reader|Values|Far|Extra|Fresh|Strict extra|
|---|---|---|---|---|---:|
|Circuit 1|116 / 116 / 116 / 116|0 / 0 / 46 / 119|0 / 0 / 4 / 127|0 / 0 / 44 / 128|126|
|Circuit 2|95 / 96 / 95 / 96|8 / 17 / 28 / 88|0 / 25 / 3 / 104|1 / 5 / 44 / 121|103|
|Circuit 3|124 / 122 / 124 / 122|0 / 0 / 48 / 119|0 / 17 / 0 / 126|1 / 2 / 30 / 126|115|
|GRU 1|115 / 116 / 115 / 116|4 / 10 / 31 / 127|0 / 0 / 5 / 122|0 / 0 / 53 / 127|113|
|GRU 2|123 / 123 / 123 / 123|0 / 0 / 25 / 106|0 / 59 / 0 / 128|1 / 0 / 43 / 128|126|
|GRU 3|127 / 125 / 127 / 125|0 / 0 / 48 / 122|0 / 37 / 1 / 127|0 / 0 / 43 / 124|101|

Both wrong-role controls produced zero complete pairs in all fits. The prediction that familiar questions alone would recover at least 16 pairs on extra failed in all six. The prediction that familiar renderings of both stages would reach 64 held. The expectation of less help from a familiar question on the new set was backwards. All six got at least 30 there.

An all-or-nothing measure hides most of the story. Of 1,280 individual answers on extra, circuit 1 got 617 without help, 807 with an edit change, 1,043 with a question change, 1,279 with both. GRU 2 with familiar edits alone got all four factual answers on both histories in 128 pairs, yet only 59 complete pairs with deferral included. Promoting any of these substitutions into the policy would hide failures in interpretation. This diagnostic shows which part of the conversation needs work. It does not prove general understanding, a single cause or a circuit advantage.

## Replay

Keep the private LIVEINKR actors and calibration results. Both the original and independently restarted processes check the input hash, every original comparison mask where available, and the identity of the state under the question changes. The fresh set adds independent templates, not a sealed test of the deployed companion. No spending.

```powershell
foreach ($i in 1,2,3) {
    foreach ($k in 'rich','grurich') {
        foreach ($phase in 'exam','again') {
            & $cpuOnly -I -B -u turnphrase_run.py $h $i $k $phase
            if ($LASTEXITCODE) { throw 'turnphrase' }
        }
    }
}
& $py -I -B -u turnphrase_scores.py
```

For a public recount, unpack the nine boolean masks from [the first table](metrics/turnphrase_outcomes_01.csv) and [the second](metrics/turnphrase_outcomes_02.csv) MSB first, reshape each into 256 histories by five roles and follow `flags` and `contrast` in [the runner](turnphrase_run.py). See [settings](metrics/turnphrase_settings_01.csv) and [replay status](metrics/turnphrase_test_01.csv). The original response in the deferred role means handing back control to the ordinary writer. It is not a correct free sentence.
