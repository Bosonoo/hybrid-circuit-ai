# BOOKFRAME • how much of the story changes when the problem changes?

A writer may solve a task correctly within a familiar plot. Reusing a plot might also hide an inappropriate action in otherwise readable prose. This audit asks how often a long passage survives a change of setting. [Registration](LEDGER.md), 22.06.23 UTC on 26 December. The first examples and earlier grades were known before the analysis. The third start was pending.

## Reading the result

In one first comparison the worker had to use an oven mitt to move hot brass animals. Both writers got that action. The same worker then had a scale in a post office. One writer used the scale to pick up the post office. The other carried it along some tracks. Both produced the requested worker and instrument. Neither had the worker weigh the letters. These are the first test entries, not an estimated failure frequency.

Compare all matched stories with the same people and a different physical problem. The table gives median percentages of eight-word spans in the shorter story that also occur in the other one. Repetition counts. The longest match is the median number of consecutive words shared exactly. The last column counts pairs with the first and last 32 words both identical. Each row covers 24 paired readings of 12 situations, with the two assignments in each.

|Writer, people|Actual %|Independent teaching draws %|Locked frame %|Longest match|Both ends /24|
|---|---:|---:|---:|---:|---:|
|1, familiar|67.76|0.99|85.92|88.5|14|
|1, unfamiliar|56.91|0.99|85.92|89|11|
|2, familiar|26.86|0.83|86.83|62|4|
|2, unfamiliar|51.45|0.83|86.83|81|6|

Each first-start row exceeded independent draws 23 and 22 times. The second start gave 16 each. All four rows also cleared the proposed median difference. Masking names gave 22, 22, 16 and 17. Origin and comparison stories that reached the cap stay in the result. Changing just the people and reversing only the owner are recorded separately.

**Scope.** Normal generation takes the most probable legal next piece. The teaching generator can draw different wordings and a different protagonist at random. Locking its choices makes it even more repetitive than these outputs. These comparisons describe the resulting variation. They cannot isolate the contribution of the decoding procedure, measure exact memorisation of the training deck, or show that using a familiar plot caused a wrong action.

## Reproduce

Use the original public [generator](briar_prose.py) with a separate draw per pair. Take the leading witness and frame uniformly, then draw a 64-bit narration seed. For model seed i and zero-based assignment l use 4693027 + 10007i + 2l for the first item. Use its successor independently or hold the draw constant. This creates paired solutions to the examiner's problems. The same controlled random choices are reused when only familiarity of names changes. The held situations were never in this course. Case tests use [UNDERSTORY](UNDERSTORY.md) scores and archived free drafts only. The lowercase word rule follows [BOOKLENS](BOOKLENS.md). The masked analysis replaces worker names with one symbol and the recognised witness with another.

    python -I -B bookframe.py check
    python -I -B bookframe.py INPUTS TRIALS
    python -I -B bookframe.py test

The last test verifies the [summaries](metrics/bookframe_summary_001.csv), [decisions](metrics/bookframe_decision_001.csv) and all generated controls directly from source. Reconstructing actual story texts requires the local records.

## Private reader

The [comparison script](storycompare.py) creates an offline reader in the local private inputs folder. It checks the matching narrative and follow-up tapes. Only free UNDERSTORY and FIELDKIT stories appear. No text goes back into learning. The page stays outside Git. Choose a fresh filename, substituting an absolute local path for INPUTS and TRIALS.

    python -I -B storycompare.py check
    python -I -B storycompare.py INPUTS TRIALS INPUTS/story-reader-example.html
    python -I -B test_storycompare.py INPUTS INPUTS/story-reader-example.html

The first export held two writers, 576 unique **positions** including repeated identical texts, and 672 pair views. All navigator settings and hidden score controls passed a headless script test. Four long strings of joined letters are hidden in that copy, and scored as originally emitted. No launch, device input, screen capture, upload or server. The script test verifies the choices and text binding. It does not assess browser layout.
