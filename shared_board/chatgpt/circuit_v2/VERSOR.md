# Can the same noun do either job?

[Register](LEDGER.md) · [First course](VERSO.md) · [Practice intervention](versor_cases.py) · [Training](versor_fit.py) · [Continuations and replies](versor_run.py) · [Evidence](versor_scores.py) · [Tests](test_versor.py)

One stated revision. In each pair of practice stories, exchange the occupation and object on one side chosen by an independent random stream. This sometimes describes an implausible job. It removes the fixed assignment of a particular word to only one answer type. Try to make context matter without supplying the position. Each changed assignment moves its target word with it.

Before alteration require the entire practice deck to match the prior [lesson](verso_cases.py). Preserve names, formats, question schedule, distractors, release, negatives, batch order and number of training steps. Exactly half of the displayed assignments change. Exactly 960 nonblank spelling targets change, including 480 job targets that now use object words and vice versa. Use the same word input, signed alphabet, simulator lens, supervised examples, fixed older writer, 768 updates and restart check as VERSO. Include the earlier correctly paired checkpoint and fit both the new lesson and its exchanged-page control. This second exchange deliberately breaks the link between page and question target. It differs from the within-sentence role swap.

The first 24 pairs of held scenes now count as a known test. Add 24 new pairs with different unpractised role words, six sentence forms and four question forms per role. Both role queries have to produce the correct internal spelling through stop on both versions of a scene. Require 16/24 and eight more than crossed on both sets, four more than the earlier lesson on the original set and two more on the fresh one. Preserve all VERSO gates for the actual questions. Require no overall loss on the actual elected answers compared with VERSO. Use three seeds and each writer size and course separately. Count earlier drafts as controlled development material.

## First open 52M writer

|Word test|Previous lesson|Counterbalanced|Exchanged pages|
|---|---:|---:|---:|
|Earlier complete pairs out of 24|6|14|0|
|Fresh complete pairs out of 24|4|9|0|
|Earlier raw spellings out of 192|157|180|5|
|Fresh raw spellings out of 192|143|168|2|

The gains favoured the earlier test as predicted. Both absolute marks failed. On the fresh version the reader spelled 41 occupations and 31 items out of 48 each. A high average still leaves many incomplete pairs.

|Actual response|Granted view|Writer chose whether to look|Prior lesson, writer chose|
|---|---:|---:|---:|
|Name|35|33|33|
|Another sentence|17|22|22|
|Object|14|14|13|
|Occupation|9|0|0|
|All|75|69|68|

All four questions came from each of the same 48 existing drafts. Without any inspection the total was 60. With the oldest contact and the same selected looks it was 53. Compared with the first role lesson the revised course fixed five item answers and lost four others. It retained the same counts on the three other questions. The stronger paired evidence fell from seven strict repairs to six. One of the three original strict repairs was lost. A question about the occupation still triggered only one inspection, which failed to give the right word. The known gated answers and the alternate word control were independently reproduced. No physical hand here.

Keep this one comparison even though the combined result fails. Improvements in the word exercise have limited value when the writer does not consult the relevant source. See also the separate [return-to-desk protocol](BOOKEND.md). It uses the earlier reader selected in its registration.

```powershell
& $py -I -B test_versor.py
& $py -I -B -u versor_fit.py $h onceballadlarge 1 open
& $py -I -B -u versor_fit.py $h onceballadlarge 1 open --restart
& $py -I -B -u versor_run.py $h onceballadlarge 1 open
& $py -I -B -u versor_run.py $h onceballadlarge 1 open --restart
& $py -I -B versor_scores.py
```

Use the same six parent and course combinations and three seeds as VERSO. Both earlier fit and response receipts are required. All generated text and weights remain local.
