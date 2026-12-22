# Learning which part of a visible opening to read

[Registration](LEDGER.md) · [Display problem](FOLIOEDGE.md) · [Component cases](nearline_cases.py) · [Local projection](nearline_cell.py) · [Training](nearline_run.py) · [Older drafts](nearline_draft.py) · [Tests](test_nearline.py) · [Export](nearline_scores.py)

The original WIDECOURSE display read rarely found a target on a long opening. Restricting the view to the very first word succeeded on every case where that position was guaranteed. To test whether the position can be learned, keep the reader's 16 positions and change one projection. Ask for the opening name, including stories that introduce a few other words first. The contact has no question input, so this study cannot establish selection of different attributes of the same document.

## One signal per word

One local linear readout applies to all occupied words. Mask empty words and normalise across positions. The numerical content comes from the original shared field. A page with no words supplies zero charge. All other weights stay frozen, including the comparisons and the owner memory. Targets are signed letter voltages through a fixed spelling alphabet. No marker identifies the name or its position at inference. No second actor participates.

|Comparison|How the displayed words compete|
|---|---|
|Old|Frozen surface reader|
|First|Same reader with all but the first word masked|
|Three|Same with at most three words|
|Local|Refit 16 frozen local word features|
|Shape|Eight typographic and positional features at the current and previous word|
|Joint|Both sets of features, one 32-weight vector|
|Shuffle|Joint with a fixed permutation of desired spellings in the practice pool|

The shape-only and joint arms can see capitalisation, all capitals, length, following comma and sentence end, initial position, reciprocal position and occupancy. The supplied feature design is a powerful cue. No raw gaze, brain recordings or extra network were used. The inherited local features and the GRU comparison differ by fit. The shape arm has identical inputs and practice between families of the same seed, so a tied score there counts only once.

Each fit uses 4,096 synthetic pages and 480 earlier practice names, with independent wording, punctuation, length, prefix and a second character. Sample 64 pages at each of 600 updates. All four learned comparisons start from zero, use identical examples, Adam 0.03, gradient norm cap 1. Use the squared error of the entire 72-value spelling including its unused positions. The exact answer score accepts only the right letters through the first stop, including signs and minimum absolute magnitude of 0.000001 on every required bit.

## Tests

* Earlier FOLIOEDGE controls must reproduce every old outcome bit. Each of 32 groups contains 96 pairs. At least 90% accuracy in each of the 16 groups with no prefix and 85% with the name moved. These cases are now development.
* The new test has 96 fresh name pairs at each of six offsets, including six words before the name, longer than in practice. Each comparison changes the required name against the same rival and prefix. Require 90% overall, with both replies correct on at least 80% of pairs per offset. These six groups share names across positions.
* Across the 38 groups, require 20 percentage points over both the original and shuffled comparison. The earlier WIDECOURSE screen questions retain their exact original access decisions. No more than two points lost on any prior panel. Report valid past draft names and invalid openings separately. Require every eligible old name for transfer. These are diagnostic text fields. A physical result has to be repeated in the actual simulator.

```powershell
& $py -I -B -u test_nearline.py
foreach ($seed in 1,2,3) {
    foreach ($phase in 'fit','repeat') {
        foreach ($actor in 'rich','grurich') {
            & $cpuOnly -I -B -u nearline_run.py $h $seed $actor $phase
            if ($LASTEXITCODE) { throw 'nearline' }
        }
    }
}
foreach ($phase in 'test','repeat') {
    & $cpuOnly -I -B -u nearline_draft.py $h onceballadlarge 1 $phase
}
& $py -I -B -u nearline_scores.py
```

Use the matching author's earlier FOLIOEDGE draft receipt, including the existing tokenizer for manuscript imports. Change family and seed for each restored writer. No cloud service, paid machine or real input. [Per-condition table](metrics/nearline_cases_01.csv) uses a big-endian bit mask by example. Adjacent rows form a pair for test pages. [Component scores](metrics/nearline_summary_01.csv) exclude transfer and application outcomes. Use [drafts](metrics/nearline_drafts_01.csv) separately. A `restored` flag requires a separate process to repeat the evaluations and verify their exact results.

## What happened

All six readers and their replays completed. Each row uses 1,152 displays. The last two columns use counts of fully correct 96 pairs at the weakest offset and lost earlier questions in the worst group of 256 respectively. The practice and test names are disjoint.

|Reader|Original|First|Three|Local|Shape|Joint|Shuffled|Joint weakest pairs|Joint worst loss|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Circuit 1|90|192|173|275|910|920|0|52|8|
|Circuit 2|64|192|185|271|916|931|0|46|20|
|Circuit 3|103|192|179|185|912|924|1|48|4|
|GRU 1|63|192|171|455|910|938|0|43|2|
|GRU 2|94|192|170|274|916|937|0|38|16|
|GRU 3|92|192|190|504|912|963|0|50|6|

The reader learned a useful skill and missed its pass line in all six fits. The joint circuit at offset zero got 180/188/185 of 192. With six words in front it got 117/103/101. GRU got 187/183/190 and 98/87/106. The typography baseline was close on these fresh cases and stronger on some older tests. No evidence here that the richer or circuit-specific read is necessary.

The first two large writers produced only three and two eligible openings out of four. Joint reading of these older surfaces took exact responses from 1→3 and 0→2. For the small circuit and GRU the changes were 0→3 and 1→1, with three and one eligible drafts. Both the first-only and shape-only controls could already retrieve every eligible opening there. First position was guaranteed for those four-draft replays. An invalid opening stays a miss. This gives an upper bound on one part of [the physical experiment](PAPERKEY.md), with no credit for moving, knowing when to look or using the word in a new sentence.
