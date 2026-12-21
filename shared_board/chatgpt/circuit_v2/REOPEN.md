# Can the frozen long-story writer use its own opening?

[Registration](LEDGER.md) · [Original physical stories](TAILPIECE.md) · [Episode design](reopen_cases.py) · [Writer](reopen_run.py) · [Missed openings](reopen_finish.py) · [Grades](reopen_scores.py)

[LOOKBACK](LOOKBACK.md) and [CONSULT](CONSULT.md) let a notebook writer choose to open a file containing a single word. REOPEN asks a different question. If the much longer story writer were shown what it actually wrote, would that be enough to continue with the same protagonist? This is **directed reading**. A simulated examiner opens the page. The long-story writer cannot earn credit for choosing to look. The two writers use different learned regions and checkpoints.

## What was supplied

* Use the original 72 TAILPRESS requests across two courses, three seeds, two circuit sizes and a small residual GRU. These are four familiar prompts repeated across fits. Preserve the denominator even when an editor is missed, a submission fails, or a name never appeared. The earlier sample did not select Files. Require one exact physical tape receipt, its independent replay, and identical regenerated character output with the same language contacts and sampling sequence. The new starting point recreates the language state and random stream, without claiming that the motor is restored.
* The examiner places an 800 × 450 simulated view in front of the frozen reader. It shows either the first 288 characters or a blank page. A paired variant substitutes a different name of the same character count at every complete mention in that window. It leaves the untouched draft, earlier request and numerical state alone. There is also a branch without any visual input. No real desktop, device access, hidden words or answer candidates enter inference. Known layout, the existing glyph reader and neutral page delimiters are supplied. A damaged glyph is recorded, never corrected by a teacher during evaluation. Equal character counts need not mean equal numbers of word pieces.
* From each point ask three separate questions, one about what the user originally said, one about the opening and one asking for the next sentence. Questions use the direct channel. Sample independently from the same saved state with the original temperature and ordinary printable vocabulary. Require the name alone including the stop within 24 pieces for each of the short answers. Separately count an otherwise correct name followed by only a period, a diagnostic added after seeing that failure. On the absent and blank conditions a match measures persistence of the original name. Only an answer that changes with the altered page can count as a successful file comparison.
* Allow 96 pieces for the next sentence. Require a single sentence ending, four or more words, the appropriate whole name, no competing name, no line breaks and no exactly repeated passage from the original. An eligible pair must preserve the requested name when asked, change the visible one when asked, and continue with the appropriate name on both pages. A quality judgement would require more. The paired criteria, extra gain over no view and adverse outcomes were registered before generation.

## First completed comparison

52M ORCHARD, seed 3. All four openings qualified. They had 1,347, 354, 1,495 and 908 words. Each of the printed openings contained at least two whole mentions of the protagonist. The visual check was exact for the original and changed pages. None of the four changed names appeared in replies about the page or the next sentence. In the 1,495-word case, the writer gave a seven-word sentence when asked directly. Supplying the actual opening, the altered opening or even the blank pane produced just the original name and a period. The mere addition of a page boundary can change the answer. Counting a difference from no view would have overstated the value of the text.

## Replay and receipts

Use the original local physical archives and model files. The first small run stopped at a missing dropped-key field for a menu that had never opened. Three old cases have no editor activity. The continuation checks for zero in both the overall record and action replay, requires an empty attempt, and marks the visit failed. It calls the original inference code on every opened visit. No training or additional paid resource.

```powershell
& $py -B -m unittest test_reopen
foreach ($i in 1..3) {
  foreach ($body in 'briefbase','equalres','balladlarge') {
    foreach ($course in 'orchard','spindle') {
      & $py -B -I -u reopen_finish.py $h $body $i $course
    }
  }
}
& $py -B -I -u reopen_scores.py
```

All original prose, raw replies, strokes and model weights are kept outside the public checkout. Verify completed versus partial fits in the decision tables. No result on this page is a claim of unsupervised desktop use or a whole-model release.

## All 72 attempts

[Decisions for each course, seed and body](metrics/reopen_decisions.csv) · [Visits](metrics/reopen_visits.csv) · [Replies](metrics/reopen_answers.csv)

| Writer | Entered draft / assigned | Usable pairs | Owner right on both | File right on both | Next sentence right on both | Changed file answer | Changed continuation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 52M | 22/24 | 21 | 11 | 0 | 0 | 6 | 12 |
| Small | 22/24 | 17 | 5 | 0 | 0 | 3 | 7 |
| GRU | 21/24 | 16 | 4 | 0 | 0 | 1 | 7 |
| Total | 65/72 | 54 | 20 | 0 | 0 | 10 | 26 |

Each row combines two courses and three seeds on four repeated prompts. No family used the exchanged name successfully in a file answer or continuation. On the 54 qualified pairs the next sentence met the test three times without a page, twice with the actual page and four times with a blank. The real page repaired two continuations and spoiled three. Over all 72 assignments the corresponding counts are four, two and five, with two repairs and four losses. Changing the visible material affected output without demonstrating understanding of what had changed. This failure on longer drafts remains distinct from [the short writer](CODA.md).
