# When the question asks where, does the writer just say the colour?

[Protocol](LEDGER.md) · [Recount](dye_scores.py) · [Tests](test_dye.py) · [Decision](COUNTERSIGN.md) · [Earlier view](READIN.md)

For every verified [GIFTBOX](GIFTBOX.md) recording, take **all** destination questions whether or not the writer requested a look. Compare the reply before a view with the reply if made to read the original page. Confirm the blank late view leaves the direct answer unchanged. Check the same starting state with the other draw's page. The writer's actual decision and the resulting reply remain separate columns. No model was trained or allowed a second attempt.

Each course and fit has twelve requests with two draws each. Two change conditions, two destination assignments and two wordings give 192 destination forks. Both draws share a prompt. The grades keep invalid openings and mark which cases permit comparison. The reference comes from what the writer actually chose. The positive control is the corresponding exercise with supplied colours.

A spoil changes a correct place into a wrong answer. Classify it as the original colour, the other colour, another place or something else, and check the partition. Separately count matches to the present colour. In unchanged histories these categories overlap. Look for at least 80% original-colour replies in ten or more spoils. Where draws differ, check whether swapping the page changes the original-colour reply to match the new page. Require 75% of at least six eligible spoils. Fewer opportunities give no verdict on that check. A stronger test requires **both implied places** for each of sixteen comparisons in a request, for at least six requests.

## First result

On paired 52M seed 1, the direct answer got 94 of 192. A forced late view repaired two and spoiled 82, leaving 14 correct. Eighty spoils were exact copies of the opening colour. Two matched neither a colour nor a destination. Only 8 of 16 eligible spoils followed the other page's colour. Only three requests offered two different valid choices and none passed every destination comparison. The old colour dominated the mistakes. The exchange test supplied weaker evidence about the source of each mistake.

Across the first thirteen free fits 561 of 567 spoils repeated the opening colour. The forks reuse histories. This is a description of the outputs of a readout with a direct spelling path. It gives no evidence that the system deliberately chose to copy.

## Replay

```powershell
python -I -B test_dye.py
python -I -B dye_scores.py
```

Use the verified private GIFTBOX files under `report.DATA`. Tables `dye_signals`, `dye_panels`, `dye_groups` and `dye_items` carry the totals, wording by switch, full groups and individual hashes. Small circuit, residual GRU and 52M circuit, seeds 1–3 and two teaching courses. The GRU is matched to the small circuit. Only the free modes test a self-selected colour.

## Full recount

Both courses and all three seeds for all three parents have now been counted. Each course contributes 192 repeated destination questions per seed. Keep the 96 underlying worlds and 24 opening samples per actor and course separate from the number of questions. [Every condition](metrics/dye_signals_01.csv) has eligibility and control counts. A single saved history may support many probes.

| Who chose the colour | Writer | Place correct without → with a late page | Repaired | Spoiled | Spoils saying original colour | Spoils following a substituted colour |
|---|---|---:|---:|---:|---:|---:|
| Writer | Small | 179→0 | 0 | 179 | 173 | 4/4 |
| Writer | GRU | 40→4 | 0 | 36 | 36 | 0/2 |
| Writer | 52M | 525→90 | 10 | 445 | 439 | 49/57 |
| Supplied | Small | 196→17 | 3 | 182 | 170 | 170/182 |
| Supplied | GRU | 187→24 | 2 | 165 | 165 | 138/165 |
| Supplied | 52M | 563→198 | 17 | 382 | 366 | 190/382 |

Free choices, ordinary then paired practice, exact copied-colour spoils over total spoils for seeds 1/2/3.

* Small circuit 16/16, 75/75, 14/20 and 0/0, 68/68, 0/0.
* GRU 0/0, 7/7, 8/8 and 0/0, 10/10, 11/11.
* Large circuit 69/73, 94/94, 48/48 and 80/82, 94/94, 54/54.

Eleven of the twelve evaluable free fits met the copying criterion. Four of five evaluable fits met the swap criterion. Across the 660 direct-to-page losses, 648 answers were the original colour, four another place, eight neither. This is consistent with an overly direct spelling route. On only 63 of those losses could we substitute a different self-chosen colour. On these, 53 followed the substituted colour. No complete pair of starts met the full location requirement on either deck. The forced late view can be a liability even when it faithfully reads the right word. [Giving the writer time to use the view](READIN.md) is tested separately.
