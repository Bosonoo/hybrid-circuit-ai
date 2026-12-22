# The right word on the right page

[Why the original failed](TYPEFOCUS.md) · [Original hand](PAGEFLIP.md) · [Frozen examples](pageflipr_cases.py) · [Word selection](pageflipr_cell.py) · [Physical trials](pageflipr_run.py) · [Scoring](pageflipr_scores.py) · [Tests](test_pageflipr.py) · [Next comparison](CROSSLEAF.md)

The writer was looking at the correct end of its file and picking the wrong detail. Could it learn to pick a word by its position while leaving its other reads alone?

## One change

The ordinary writer, hand and file tab remain in place. The selection changes only when it actually views a sheet and has already decided a file answer is active. There are still two paper windows, the first and last 288 characters, with a leading fragment skipped at the end. Each of 16 page contacts in the existing bank can hold one word. Another 16 preserve the user's request. The old contact uses the local context of each word. When the question specifies position we try allowing the same question voltages to route charge more directly to a row. Nothing labels the answer during the test.

Use first, maximum and mean of the 48 existing input signals, plus one bias. Ridge fit a 145 × 33 contact in double precision with penalty 0.05. Class zero preserves the old read. Other classes refer to the 32 actual rows. Softmax gain 8. If the strongest class is a row and reaches half, use the predicted row masses multiplied by their presence currents plus the original evidence times the preserve probability. Empty cells supply no letters. Otherwise keep the original read. This adds 4,785 fitted coefficients and no persistent voltages. No separate recurrent reader. The unchanged writer, visual interface, motor and keyboard see the result through their existing path. An unchanged menu prefix and identical owner rows are required.

The training targets are explicit row or preserve labels. They cover 390 position phrases about one of three places on a sheet and 314 older neutral requests. Four output columns have any positive targets. A matched control shuffles the position answers only, seed 7190543. This can teach a stereotyped way to index a page. It cannot by itself find the job, the protagonist, an arbitrary word or the cause of a plot event. Existing display marks, supplied lens, 68-character question line, fixed views, vocabulary, spelling code, initial state from the previously interrupted visit, supervised access routes and calibrated hand all remain. The long writer did not have this positional projection while writing the initial story.

## What counts

Two generated drafts for each of two prompts, both starting views. The original two questions ask for the first word. Four new questions ask for the second or third. No exact position lesson repeats a probe. Names, the earlier job and silence are retention controls. Use all 248 branches. Higher scores on these four drafts are repeated measurements. File locking blocks a page turn. The opposite condition swaps the visible page numbers. Both leave the content alone. The separate [CROSSLEAF](CROSSLEAF.md) study changes content.

Require ≥12/16 original positions with ≥14 correct views and four more hits than each of locked, reversed and shuffled. Also ≥24/32 extra with eight more than baseline and shuffled. Each group needs at least two complete distinguishable drafts including both starting views. Preserve old name and job successes, all eight quiet, and zero ordinary violations. Compare old controls to the saved PAGEFLIP actions and replies, and fresh process replay in reverse order. Three seeds required before adopting.

## First large writer, seed 1

The initial complete set met that numerical screen. Second process verification is a separate requirement. On practice the fitted and shuffled contacts selected 701 and 415 correct indices including preserve out of 704. The revised hand found the requested view and typed the correct word in every one of the **48** ordinary position trials, all four distinguishable drafts in both groups. I expected 12/16 and failure on the extra positions before spelling. The second prediction was wrong. The unchanged reader got two. All page and word counts below refer to the same four stories.

|Request|Revised|Unchanged|Shuffled|Locked|Reversed numbers|
|---|---:|---:|---:|---:|---:|
|First word of a view|16/16|0/16|0/16|8/16|0/16|
|Second or third word|32/32|2/32|0/32|—|—|
|Name chosen by the writer|6/8|6/8|6/8|—|—|
|Job from the request|8/8|8/8|8/8|—|—|
|Stay quiet|8/8|8/8|8/8|—|—|

No ordinary violations. No repairs of the missing names. The page lesson offers no evidence yet of choosing to reread in the middle of a story. Review [the selection comparison](RECALLWATCH.md) and [the continuation test](SEQUEL.md) separately.

## Reproduction

Use the local environment and private root from the project instructions. Start with verified PAGEFLIP receipts and the large seed 1 TYPEFOCUS finding. No owner screen or OS actions and no cloud spending.

```powershell
& $py -I -B test_pageflipr.py
foreach ($part in 'pilot','all','restart') {
    & $py -I -B -u pageflipr_run.py $h onceballadlarge 1 $part
    if ($LASTEXITCODE) { throw 'stage failed' }
}
& $py -I -B pageflipr_scores.py
```

A passing preliminary score alone is insufficient. The [source table](metrics/pageflipr_sources_01.csv) records completion and replay separately. Inspect [events](metrics/pageflipr_events_01.csv) and the [summary](metrics/pageflipr_summary_01.csv) for the matching cutoff.

## First replay

A fresh process restored the saved states for every branch in reverse order. All 248 outcomes including the movement tapes and simulated effects matched. The scorer reproduced all 17 group totals. This verifies the first 52M fit. It adds no new drafts. The first-word and additional groups each had all four drafts right from both starting views. The ordinary actions requested and executed eight page turns on the original positions and sixteen on the additional positions. This narrow result does not meet the three-seed decision rule on its own.

## Smaller circuit, first seed

A second 248-branch restart agreed exactly. Here 16/16 first words and 26/32 second or third words were accurate on the small circuit. Base and shuffled each scored 6/16 and 4/32. Locking the initial page yielded 8/16, reversing its number 0/16. It reached and read all 48 required views. Only 24 additional cases met the distinct-view eligibility rule and **one of four** complete additional groups qualified. Two were required. Name 6/8 and job 8/8 survived. All eight quiet cases stayed quiet. No hazards observed. This is a failed gate alongside the earlier large seed's pass.

## First GRU writer

All 248 replayed branches agreed. Out of 16 first words it got all 16 with normal access, 10 with the old reader, six shuffled, 14 locked to the initial view and 12 with inverted number labels. On that last control it reached the intended view zero times. Only **4/16** were eligible to tell the two views apart, compared with 16 on each circuit. One group qualified. On the additional 32 questions it got 24 exact, with eight eligible and no full group. The older name 2/8 and job 8/8 remained unchanged. All eight quiet holds worked. The gate fails. The three families authored different pages. The difference in eligibility prevents a clean model ranking.

## Second large writer

After 248 physical branches and a second-process replay, the writer reached the right end on all 48 word questions. It returned 16/16 first words, 18/32 second and third words. The prior reader gave 8 and 2. Shuffled gave 8 and 12. The earlier 4/8 names, 8/8 jobs and 8/8 quiet visits were unchanged. Reversing the page digits left four first-word hits while no longer going to the requested view. The 48/48 result from the first 52M seed did not replicate. Reaching the right display leaves a separate problem of choosing and spelling a word.
