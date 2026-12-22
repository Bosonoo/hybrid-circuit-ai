# What made it look again?

[Registration](LEDGER.md) · [Trace intervention](secondglance.py) · [Tests](test_secondglance.py) · [Numerical evidence](metrics/secondglance.csv) · [Ordinary writing](STORYGLASS.md) · [Further wording](STORYGLASSR.md)

A writer can be confident about the first word of its next sentence and still have the wrong person in mind. We can test which numbers actually changed its decision. This is a retrospective calculation on recorded decisions, with the original answers held fixed.

## First restored fit

On the 52M open writer, seed 1, **52 of 59** continuations that would have failed without the page triggered a look. Only **2 of 37** that would have succeeded unaided did. These are 96 questions about 48 generated drafts, two generations for each of two request formats and 12 assignments. A failed continuation might omit a perfectly familiar name, be malformed, or use a pronoun. The measure cannot equate every such failure with forgetting.

|Decision used|Looks|New sentence with right name|Repairs|Spoils|Strict page effects|
|---|---:|---:|---:|---:|---:|
|Writer's decision|54|69|32|0|28|
|Compare forecast to the other draft's memory|94|66|32|3|28|
|Substitute the other forecast's first-piece probabilities|54|69|32|0|28|
|Same budget, look on the lowest first-piece peaks|54|59|24|2|21|
|Same budget, look on the lowest agreement|54|69|32|0|28|
|Always look|96|66|32|3|28|
|Never look|0|37|0|0|0|

Changing the memory comparison affected 40 decisions. Changing five readings of first-piece confidence affected none. The loss of three correct sentences on memory exchange missed the required four. Its grouped one-sided tail was 1,024/4,096. The probability exchange also failed. So we have evidence of what **controls a check**, with insufficient evidence for the registered contribution to correctness. Only six opportunities reached .8 on the next-piece peak and only one of those benefited. No denied response was a fresh sentence mentioning the specific rival instead of the intended person. The prediction about highly confident wrong rival names remains untested.

The lookup comparison uses both eligible readings and failures. Of the 28 stricter interventions, 23 were on stories beyond 1,024 pieces. Each strict case required a repaired response, two different valid opening names, legible files, a switch to the other name when the file changed, and failure on blank. Reading the name from the opening is a strong aid on this task. Here a sentence is checked mechanically for freshness, name and termination. No plot judgement, motor, typing or real file navigation is implied. One hand-designed mechanism gives a large weight to the first emitted word. The display reader was trained to select opening names.

## Audit

Use the published frozen weights for the choice only. For seven evidence values x and agreement m, the drive is a linear projection of x, m, their seven products and a constant. Unthresholded request scores are reconstructed to within 1e-9 of the saved choice levels. All discrete checks, blank outcomes and answer digests must match. The two question readings and the five masked next-piece measures are separate. The five are highest probability, top-two gap, stop probability, sum of squared probabilities and entropy. The forecast uses at most twelve pieces from the same writer. The early memory records its own emitted letters. Only a positive choice can read a page. The new question contact in STORYGLASSR can veto the decision and stays fixed.

The other draft is a second draw from the same prompt. Exchange only the comparison with its opening, only the five output measures, both, only the question readings, or the full choice vector. This changes a final decision signal. No change to the text actually generated, permitted page, sensor or subsequent story dynamics is inferred. The two equal-budget diagnostics sort the recorded panel within question and request format, breaking ties by assignment then draw. They require the final number of checks in advance, so they cannot serve as live baselines.

Count both questions together. Reverse the sign of the success difference independently for each of twelve common assignments, always keeping both draws, request formats and questions together. The table records each contribution and all 4,096 signs. A primary effect needs four changed choices, four fewer correct continuations and one-sided tail at most .025 after the two planned comparisons. Each course and seed gets its own check. No additional independent sample is claimed across courses. The published summaries and the simpler tie motivated this review of the first fit. Future restored evidence is scored identically.

```powershell
& $py -I -B secondglance.py
& $py -I -B test_secondglance.py --public
```

Python 3.10+ standard library. No private model, files, extra training or purchased compute. Rebuild after the public parent tables change by adding `--build` to the first command. Partial parents are excluded until independently replayed.
