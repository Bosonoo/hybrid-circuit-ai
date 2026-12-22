# When the name ends, who decides whether to stop?

[Decision and predictions](LEDGER.md) · [First divergence](endmark.py) · [Single release change](marginaliar_release.py) · [Paired results](marginaliar_scores.py) · [Narrative check](lineproof.py)

The writer can answer from its ongoing state or let a rendered excerpt contribute to the answer. [MARGINALIA](MARGINALIA.md) records both possibilities and what it chose. During a continuation an accurate name can still be followed by an immediate stop. This page counts an answer as spoiled when it was right without access and wrong with it. A repair is the reverse.

## What failed

Rebuild each direct, chosen, forced, blank and exchanged response from private simulated outputs. Recheck the printed letters, answer grade, choice and source hash before counting the first different token. Include the stop as its own symbol. The first large actor lost 29 of 33 correct natural responses when forced to look. In 24 losses the page gave just the original name followed by a stop. Those pieces exactly matched the start of the direct response. On genuine changes, 26 of 29 losses returned just the old name. The second large actor had 10/20 and 32/36 respectively. See [all first comparisons](metrics/endmark.csv). Repetitions include the two samples, the same requests across actors and the same names in more than one question.

The earlier page contribution to the mixture at piece t has the following form, where e is the enable strength, s the page's probability of stopping and r the release logit.

```text
remaining(t) = product over earlier t' of (1 - s(t'))
weight(t) = e * remaining(t) * (1 - s(t) * sigmoid(r))
output(t) = (1 - weight(t)) * writer(t) + weight(t) * page(t)
```

The single MARGINALIAR intervention saturates r at +40 in float32. This lets the writer's own next prediction take over where spelling would end. That prediction can still be stop. It does not call a separate language system or give the expected length. All other weights, activation choices, state and inputs are retained. The line about the word's end is a hand-built change to mixing. No additional fit. The gradient-free test repeats the original forced view, spoken response with access chosen freely, swapped page, denied and blank views from the same pre-answer state. Each selected response and its final state must exactly match the appropriate control. The original and revised direct replies and all admission signals must match too.

## First 52M result

|Natural continuation over 48 openings|Earlier release|Saturated release|
|---|---:|---:|
|Page hidden|33|33|
|Writer chooses whether to inspect|31|32|
|Page shown every time|4|34|

After the change, under compulsory access 21 of the 29 losses were repaired. Comparing the new forced answers with no page there were nine gains and eight losses. Five gains survived the different-name and blank checks. It chose to look only twice, with zero gains and one loss compared with no access. On genuine changes 27 of the old 29 losses remain. No evidence here of a general improvement in when to look. The initial result and selected numerical and response repeats verified in a new process.

[LINEPROOF](lineproof.py) is the second audit, temporarily called AFTERWORD in one ledger entry on 21 December, separate from the 19 December experiment. It applies [NEXTLINE](NEXTLINE.md) to the actual first and second lines. Requiring the page on the first 52M writer, 15/24 second lines met the easy criterion, compared with 1/24 earlier. Nine passed the additional check for changed activity and preserved details. No outward event went beyond the known forms. Three repairs followed the character on exchanged paper. Of these, one changed activity or reaction. The other 24 openings gave a name alone before the request.

[Paired conflicts](metrics/lineproof_control_onceballadlarge1.csv) compare the same follow-up after a considered name and an actual change. Among 48 paired starts with the release change the writer answered both correctly 14 times directly, 17 by its own decision and four with the page forced. Selecting using the known outcomes gives 29. Thirteen pairs require the two different actions. An actor never receives those answers.

## Reproduce locally

Use completed MARGINALIA records. Repeat the middle two commands below for each of its three actors and each seed. The first two and last two audit scripts use only private simulated records and generate text-free measurements.

```powershell
& $py -I -B test_endmark.py
& $py -I -B endmark.py $h --build
& $py -I -B endmark.py $h --verify
& $py -I -B test_marginaliar.py
& $py -I -B marginaliar_release.py $h onceballadlarge 1 test
& $py -I -B marginaliar_release.py $h onceballadlarge 1 restart
& $py -I -B marginaliar_scores.py
& $py -I -B lineproof.py $h --build
& $py -I -B lineproof.py $h --verify
```

No screenshots, generated text, machine-specific paths or weights belong in the repository.

## Results after all nine releases

[Full recheck](BYHEART.md) · [Paired counts](metrics/byheartr_summary_01.csv)

On the natural invitation, direct, forced before, forced after, voluntary before and voluntary after give the following numbers out of 48. The three entries in each cell are the training seeds.

| Writer | Direct | Forced earlier | Forced after | Earlier choice | Same choice after |
|---|---|---|---|---|---|
| Small | 4, 7, 12 | 12, 13, 13 | 12, 13, 13 | 8, 7, 12 | 8, 7, 12 |
| Small GRU | 0, 5, 0 | 4, 9, 2 | 4, 9, 2 | 4, 5, 1 | 4, 5, 1 |
| Large | 33, 42, 38 | 4, 22, 35 | 34, 22, 35 | 31, 33, 41 | 32, 33, 41 |

Only the first large fit passed the narrow release check. None passed the general check. The first writer's improvement did not transfer to the next two. The three large fits still lost 27, 36, 29 previously correct answers to genuine corrections under forced access. A voluntary lookup can improve one answer and also revive old text. [WORDEND](WORDEND.md) measures the competing probabilities at the moment emission stops. [PAGEBREAK](PAGEBREAK.md) takes the controlled change to simulated contact and typing.
