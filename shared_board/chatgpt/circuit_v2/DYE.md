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
