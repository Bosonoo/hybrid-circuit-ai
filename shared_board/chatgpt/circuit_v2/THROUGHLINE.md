# At what point did the story lose the request?

[Registration](LEDGER.md) · [Earlier prose analysis](PROSELINE.md) · [New count](throughline_scores.py) · [Tests](test_throughline.py) · [All 216 panel summaries](metrics/throughline_counts.csv) · [27 fit comparisons](metrics/throughline_decision.csv)

The first four long [PASTPAGE](PASTPAGE.md) submissions matched their earlier typing tapes. None used both requested words literally. That prompted a larger retrospective audit of existing [SCRIPTORIUM](SCRIPTORIUM.md) language trials. The practical question is whether better recall after 900 words would have helped if the first 100 had already omitted the job or object.

## What the writer actually included

The three 52M writers on the early course each saw 12 held assignments twice in each format. Single means a single long request. Split means a separate initial line followed by a continuation request. Wording, request length and exposure change together. Every start counts, including an empty opening, short reply, failed trial and response truncated by the old limit. The baseline and activities are simulated text generation. No hand is involved in these 2,592 archived trials.

|Seed|Both in first sentence, single|Both by 100, single|Same draft with rotated assignment|Both by 100, split|Item after 900 if both present early, single|Same test, split|
|---|---:|---:|---:|---:|---:|---:|
|1|11/24|13/24|0/24|18/24|4/9|4/16|
|2|12/24|12/24|0/24|16/24|2/11|2/13|
|3|5/24|5/24|0/24|18/24|2/3|5/16|

Both words appearing early was rare for the smaller circuit and comparable GRU on this course. Their three single-request counts were each zero. On the two-turn version the smaller circuit got 2, 0 and 1, the GRU 0, 0 and 0. These controls differ from the large model in scale and training history. The 52M open course produced 13, 12 and 3 single successes and 18, 14 and 19 split successes. These are repeated generations on the same test designs.

The prediction that all three early writers would fall short of 18/24 single starts was correct. The split counts rose on every large seed. The eight-pair difference from rotation failed on the third early seed. So did the prediction that there would be enough eligible examples in every seed to decide the late problem. On the first two, fewer than half of the eligible single starts used the item after 900. A useful next step is to [measure how the request affects the opening](INTENTLINE.md). A model can omit a literal noun and still respect the request. It can also name the item and do nothing sensible with it. This check cannot establish coherent plot, purposeful language or an architecture advantage.

## Recount

Each assignment is also rotated four places while preserving the held prompt template, draw and exact output. Each row is counted twice for this reason. The single first sentence ends at the first completed sentence boundary. For split writing count the submitted opening separately. The first 100 include the opening. For the earlier late test count only the continuing story, from word 901. The conditional denominator requires a story beyond 900 words and both words by the first 100. The choice threshold for late work additionally requires at least six eligible single starts per fit. Report all starts before conditioning. A proposed name has to pass the existing lexical screen. A mention of another job may introduce a second character.

```powershell
& $py -I -B test_throughline.py
& $py -I -B throughline_scores.py --check
```

The public check needs Python and the five detail tables. A private rebuild with `--check` omitted requires the archived drafts, setup and restart evidence. It regrades each draft and checks the original hashes before export. The first public recount parsed index fields as strings. The repaired reader converts them to numbers. Every regenerated table retained its original SHA-256. No credentials, drafts, new weights, personal data or purchased compute.
