# Learning what a click meant

[Register](LEDGER.md) · [Screens and demonstrations](signpost_world.py) · [One transition](signpost_cell.py) · [Training](signpost_train.py) · [Rollout](signpost_run.py) · [Independent reconstruction](signpost_grade.py) · [Scores](signpost_scores.py) · [Tests](test_signpost.py)

Two unfamiliar drawings appear. One is right, chosen at random. Both are drawn in blue. When the circuit clicks a picture the screen closes. Following a pause it displays a tick or a cross. The same two pictures return at different locations. This time can it choose correctly? In each pair of histories the first display and action are identical and the correct pictures are opposite. Repeat the final test from one saved state with the sides reversed. A successful pair needs all four final choices delivered by the simulated hand and a valid earlier click for each encounter.

This is a reduction of the visual desk to an association problem. No conversation, keyboard, human comparison or Windows interaction is measured here.

## Sensory and electrical contract

One 64 × 36 RGB input. The host accepts three signed or bounded signals. Horizontal and vertical motion round to at most six pixels each per tick. Pressure goes down at 0.65 and remains down through 0.35. Only a single down edge within 2.5 pixels of a centre, followed by a release, counts. The host hides the options after the first press and gives no outcome for a miss. The fourteen choice ticks are followed by a silent tick for release. A miss, timeout or failed release cannot earn successful completion.

The controller knows the two half-fields, square blue borders, fixed place to inspect for feedback and question, and a green cursor whose intensity encodes the actual button level. It extracts the two 5 × 5 interiors and both centres from the visible rims on every relevant frame. There is no supplied centre, image identifier or correct-action input. The simulated channels let it see through the cursor. A visual absence contact suppresses **all** drive without frames around the two options. Report the unmasked voltages as well. This does not show that the motor learned to refuse or wait safely.

Use the existing [COMPASS](COMPASS.md) held hand of the same seed on both sides, 499 active parameters. Only the learned question, motion and pressure layers participate. Geometry, the pairwise competition, a hard first-look tie break to the left and holding the winning side until the options close are designed. All incoming movement comes from the neural hand. The prior six-symbol decoder, other 96 parameters of the hand, and the parent decision circuit are excluded. No independent network supplies a choice.

For each tile the learned key is `e = tanh(P(2 pixels − 1))` with bias. Read preference as 14 times the mean elementwise product of this key with 32 memory currents. On sending a press store the chosen key internally. The action trace lasts through the gap until an outcome arrives. An unsuccessful attempt without feedback cannot teach the circuit. A new choice replaces an unresolved trace. There are 66 live values including the held two-way decision. The marked and unmarked frames have the same transition. Memory changes only on a displayed feedback mark.

Both versions use 8,608 learned parameters. With `x` the 32 selected currents followed by the 15 visible feedback pixels, standard reset and hold gates produce a bounded candidate `u` and replacement rate `a`. All arithmetic below is elementwise.

```text
GRU       m' = (1 − a) m     + a u
Signed    m' = (1 − a |e|) m + a e u
```

The ordinary control's update is tested against the native PyTorch GRU cell. The signed path uses the signed trace for deposition and its magnitude for displacement, as in [the language bank](FILAMENT.md). When the mark is absent both versions hold. The extra silent delay should therefore make no difference. It checks the implementation, without establishing any learnt sense of time.

## Evidence and comparison

* Generate 4,096 practice pictures. Every demonstration shows a selected picture and the outcome of an earlier simulated choice. The compressed visual inputs use the same binary marks and drawing arrays as the renderer. The identity of the selected picture comes from the demonstration. Supervise only the correct side on later displays, never the interpretation of the feedback mark. Each training example contains four separate encounters, a return to the first after three others, and a reversed lesson about that first pair. These are six labelled decisions from five demonstrated choices. Neither the history labels nor the demonstration choices are available at test.
* Equal starting parameters, shuffled demonstrations and optimiser. AdamW at 0.003 with decay 0.01 and betas 0.9 and 0.98. Clip gradients at one. 1,600 steps, 64 histories per step, 614,400 later choices per fit. Verify the checkpoint at 100 against ten continuing updates before completing the fit.
* Test on 1,280 disjoint ordinary images and 256 close images. A near pair moves a single bright pixel. Each panel has 128 pairs of histories. The same initial images recur on the delay, interference, reversal, exchange and omission comparisons. Four other picture pairs intervene in the interference test. In the reversal trial both pictures return for a second actual click and the correct identity changes. Conditions reuse layouts and draws deliberately. Do not add their counts as independent samples.
* Compare no visual outcome, inverted feedback, memory erased, only the 32 committed values exchanged between opposite histories, identity exchange and a serialised state roundtrip against the regular rollout. A fresh simulated environment is used for each independent history. No weight update occurs. Recover the positions, events, releases, quiet behaviour, feedback and final decisions from the raw recorded signals before scoring.
* The gates are at least 115 / 109 / 64 / 96 / 96 complete opposite pairs respectively on single, delayed, close, interference and reversal trials. Inverted and exchanged trials each require 109 complete pairs following the other goal. No success without any feedback, no stuck input or applied blank action, and exact identity replay. The signed variant needs an advantage of at least ten on interference, with no loss larger than three on any other task and no extra unsafe pressure, on all three seeds. Compare individual choices as well. A good movement score can coexist with a wrong decision.

## Reproduction

Start with the private COMPASS checkpoints and predecessor receipts. The simulator has no path to OS input. Settings, full optimizer states and traces live outside Git. The score tables include individual events, training steps, digests, failures and overall comparisons. Only a completed fit has a final score. The hashes of replayed outputs use the original numeric types.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -B -m unittest test_signpost
foreach ($i in 1..3) {
    & $py -I -B -u signpost_train.py $h $i
    & $py -I -B -u signpost_run.py $h $i
}
& $py -I -B signpost_scores.py
```

## First complete decision

| Memory rule | Single | Delay | Close pictures | Four intervening pairs | Reversal |
|---|---|---|---|---|---|
| Signed, seeds 1 / 2 / 3 | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 | 61 / 58 / 58 | 126 / 125 / 125 |
| GRU, seeds 1 / 2 / 3 | 128 / 128 / 128 | 128 / 128 / 128 | 121 / 125 / 124 | 64 / 62 / 56 | 119 / 119 / 114 |

All counts are out of 128 paired histories with four required final clicks per pair. Both rules followed the opposite assignment in 128 / 128 / 128 pairs when the feedback was inverted, and when the committed values alone were exchanged. With no feedback or after memory erasure neither could complete a pair. No stuck press or applied blank motion. All six failed the interference requirement. Neither the original advantage rule nor the full gate was met. The difference on the most similar pictures and the reversed lesson is descriptive. [Full decisions](metrics/signpost_decisions.csv) · [Pairwise comparison](metrics/signpost_effects.csv) · [Panel audit](metrics/signpost_panels.csv)

The [offline player](signpost_view.py) reconstructs each screen from the verified currents and fresh synthetic layouts. The [blank template](signpost_page.html) includes no trace. On a machine with the private simulations, run `python -I -B signpost_view.py $h (Join-Path $h 'private_readings/two_memories.html')` from PowerShell with a new output filename. This version was checked offline on both histories of the first pair, every board of every panel. A browser reproduced all 7,356 RGB frames across 456 board replays. The checks also covered five display widths, selecting cases, marks, layout change and both controls. Only actual positions appear on the canvas. Rounded command labels are for readers. The panel score always refers to the original hidden assignments, even when a diagnostic should invert the answer.

## SIGNPOSTR, one revision

After a press keep half the difference between selected and unselected appearance instead of the selected key alone. It reverses when the choice changes. This is an extra designed operation, a second evaluation of an existing projection on an unchanged frame in the implementation, and zero extra values or trainable coefficients. The demonstrated tiles are recovered as a pair from the two options in the original lessons. Neither the later correct option nor its location enters this difference. Every demonstration is replayed in the original order. Match the hash of the 1,600 training batches, initialisation and held hand. The ordinary and revised readers each get the original questions and a second held deck. Their weights are frozen during evaluation.

The second packet uses 1,280 ordinary and 256 lookalike drawings disjoint from those in the initial experiment and the 4,096 practice tiles. Drawing seed 8147359, layout seed 8147369. The initial attempt to seal the deck exposed a local variable shadowing the new generator. Renamed that function before training. The seal is `40b166e81ebe096255b43722a48f1cd4ad8d307b1dc2f8ab003fa0bee06f3373`. Nine tests passed, including visual transition parity for all six supervised choices and a check that reversing only the selected side reverses just the transient trace.

```powershell
& $py -B -m unittest test_signpost test_signpostr
foreach ($i in 1..3) {
    & $py -I -B -u signpostr_train.py $h $i
    & $py -I -B -u signpostr_run.py $h $i
}
& $py -I -B signpostr_scores.py
```

[Change in wiring and pictures](signpostr_world.py) · [Matched course](signpostr_train.py) · [Test and independent replay](signpostr_run.py) · [Scores](signpostr_scores.py) · [Tests](test_signpostr.py)

## Finished comparison with changed pictures

Each entry is a number of **complete opposite pairs** out of 128 after four other lessons. The mixture is an engineered difference of the two pictured options. It is available only at the time of a choice. The extra pictured features are discarded before subsequent feedback arrives.

| Body and packet | Original trace, seeds 1 / 2 / 3 | Difference trace, seeds 1 / 2 / 3 | Change |
| --- | --- | --- | --- |
| Signed, earlier | 61 / 58 / 58 | 90 / 90 / 91 | +29 / +32 / +33 |
| Signed, fresh | 56 / 69 / 62 | 79 / 87 / 92 | +23 / +18 / +30 |
| GRU, earlier | 64 / 62 / 56 | 86 / 86 / 94 | +22 / +24 / +38 |
| GRU, fresh | 49 / 62 / 59 | 82 / 86 / 87 | +33 / +24 / +28 |

On fresh drawings the revised signed circuit also got 125 / 128 / 128 single-lesson, delayed, near-twin and reversed pairs. Swapping the 32 stored values or inverting the feedback gave 125 / 128 / 128 opposite answers. With no feedback or erased memory it completed zero opposed pairs. The revised GRU had the same fresh single, delay and near-twin counts. Its fresh reversals were 117 / 86 / 107. All comparisons had zero counted unsafe outcomes on this small task.

I expected at least 80 interference successes and at least 20 gained on each fresh signed fit. The first prediction missed by one in seed 1. The gain missed by two in seed 2. All interference counts were below the original 96 threshold. The predicted 10-pair advantage over the GRU failed on every fresh fit. The improvement through representing both alternatives is worth keeping as a lead. No second revision or general capability claim. [Per-fit counts](metrics/signpostr_decisions.csv) · [Gains and losses](metrics/signpostr_change.csv) · [Cross-family comparison](metrics/signpostr_effects.csv).
