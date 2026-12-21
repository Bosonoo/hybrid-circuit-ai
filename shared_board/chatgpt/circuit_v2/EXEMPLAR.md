# Does the long lesson keep the promises in its first sentence?

[Registration](LEDGER.md) · [Evidence](exemplar_scores.py) · [Fixtures](test_exemplar.py) · [How the teaching material is made](scriptorium_lessons.py) · [Scoring](scriptorium_cases.py)

The constructor selects an existing long source with a name and an item. It changes a character's name and adds a new first line. The occupation is sampled independently. That can teach a writer how to put a requested profession in the opening while giving little evidence for how it affects events.

## The teaching answers

Each column includes the two variants of 193 pairs. Some passages recur. A count of 386 represents practice answers. It is neither a count of independent plots nor the accuracy of a model.

|Exact word check|Seed 1|Seed 2|Seed 3|
|---|---:|---:|---:|
|Job anywhere after the constructed line|10|10|14|
|Chosen name in the rest|386|384|386|
|Item in the rest|374|374|384|
|Both name and item after body word 900|358|360|368|
|Name, item and job after body word 900|4|4|6|
|Name in first hundred words of body|234|242|260|
|Long screen given perfect follow-ups, including the opening where applicable|292|292|306|
|Same conditional screen on the 192 continuation requests|110|108|122|

Each long set ends with 48 questions about the occupation, 48 about the item, 242 answered with the initial name and 48 with a changed one. Simply copying a teaching answer would receive credit for an occupation in the first line. Word overlap cannot show whose occupation it is, whether the job is implied elsewhere, or whether a narrative makes sense.

## Method and scope

Verify the packed input and contrast files, generator versions, token alphabet and each row hash. Decode every new complete practice exchange. Check the exact authored first-line form, prompt agreement, pairing, reciprocal teaching signals, alternation of one and two requests, topic counts and answer to the final question. Strip the constructed sentence before the main count. Count whole words with the [original rule](midstream_cases.py). For the separate conditional screen, restore the exact response boundaries and run the original checks with assumed perfect follow-up answers. These assumed answers are examiner-only. The resulting count is a ceiling **for reproducing those texts**. A writer can depart from its practice.

Use `turns=0` for pooled rows in `exemplar_totals`. Rows 1 and 2 are its disjoint one- and two-request subsets. `exemplar_items` uses private stream offsets and digests without prose. `exemplar_sources` counts only the latest pack for each seed. It found zero normalized matches to the 19 new [CREDIT](CREDIT.md) prompts among 69,247, 68,925 and 69,267 owner utterances, and zero owner utterances containing a new role and object pair. The vocabulary and earlier training are shared. The same three packs serve all parents.

```powershell
python -I -B test_exemplar.py
python -I -B exemplar_scores.py
```

Set the same private root as [SCRIPTORIUM](SCRIPTORIUM.md). No network, additional references, active checkpoint, or inference required.
