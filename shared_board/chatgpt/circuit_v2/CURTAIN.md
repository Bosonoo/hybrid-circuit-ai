# Does an old page change the writer's mind too quickly?

[BACKWASH](BACKWASH.md) found an empty slow group at the registered 32-tick time constant. [CURTAIN](curtain_cell.py) measures how much of the prior voltage would remain under the actual inputs. It then changes the update fraction when reading. [The registration](LEDGER.md) followed the first large fading intervention. This is a frozen diagnostic, on reused stories, with no new training.

## What changes

The default circuit step is `v' = a v + (1 − a) u`. While the text in the simulated file is being sensed, replace the old-state coefficient with `1 − g (1 − a)`. This gives the full step at `g = 1`, a quarter at `1/4`, a sixteenth for the primary experiment and no change of those layer voltages at zero. Each downstream layer sees its predecessor's revised activation in the same tick. Keep the same actual display, measured light, paired input, number of steps, delays, request levels, questions, deployment alphabet and weights. Use ordinary timing again when the owner speaks. This is linear interpolation of a discrete update, not an integration of elapsed physical time.

The smaller recurrent control interpolates its hidden update by exactly the same fractions. Use all three seeds and the two new continuations of all three bodies from [LONGVIEW](LONGVIEW.md). Only the small models are close in parameter count. All models receive an explicit page interval including the two delimiters. The examiner provides these views and opens the simulated file. The writer is never told which material is important. An improved answer may simply reflect ignoring the page. That is why the tests also require answering a question whose correct answer changes with the actual letters.

## What to count

* Measure each layer under ordinary reading of the real page in both branches, including delimiters and excluding left padding. The nominal duration is `1 / softplus(−leak)` in contact steps. The direct multiplier of the old voltage is the product of the measured `a` values on that path. Measure the distribution of coefficients across contacts separately from the distribution of products over 12 histories and all coordinates. Inputs affect future integration and the product describes only the direct linear carry with the measured gates fixed.
* [Run](curtain_run.py) all four gains on the actual page and the partner's opening after both correction and discussion. Check the full ordinary page state and every reply against [FOLDBACK](FOLDBACK.md). Compare updated object and requested name with the direct question. Count losses that the ordinary page introduces on either display and how often the new setting restores them. Score full switches for word and name questions on both versions of each pair. The [independent check](curtain_scores.py) validates private evidence, verifies answers against the alphabet and recomputes the [verdict](metrics/curtain_verdict_01.csv).
* Protection requires at least four lost object answers across the two pages and two histories, three quarters of those repaired and no lost object or name on the writer's own page relative to direct. Useful reading additionally requires three different-first-word pairs or two different-name pairs to follow the display both ways after both histories, with at least three extra correct answers on that question over direct. Score each seed separately. No claim of safe actions or autonomous checking.

## Local verification

Set up the same private tree, actor checkpoints, optical calibration, alphabet, CPU thread counts and completed FOLDBACK restart as for [the previous intervention](BACKWASH.md).

```powershell
$a = 'onceballadlarge'
$i = 1
$v = 'fade'
& $py -B -m unittest -v test_curtain
& $py -I -B -u curtain_run.py $h $a $i $v
& $py -I -B -u curtain_scores.py
```

The [control checks](test_curtain.py) cover both architectures, padding, two extrema, one intermediate step, nominal clocks, zero movement and restoring the ordinary transition after an interruption. Keep raw words, weights and all session state outside Git.

## First test on the fading 52M writer

There were four lost corrections on the writer's own page and three on the exchanged page, out of the same twelve underlying stories. [Quarter, sixteenth and zero](metrics/curtain_verdict_01.csv) all avoided all seven. Joint losses in object or requested name on the original page fell from five to zero. The sixteenth gave one net printed-name gain and **no two-way transfer** for either page question. Every setting failed the reading gate. Complete inhibition also saved the changes. A benefit of the intermediate levels for useful consultation remains unproved.

For this fit the largest nominal duration was only 2.7871 steps. Yet after the original view following a correction, 12,178 of 92,160 direct multipliers were at least 0.50 and 19,678 reached 0.10. After discussion those counts were 11,823 and 19,614. The denominator is twelve sets of 7,680 coordinates, with 773 nonpadding contacts across the twelve views per condition. See the [layer records](metrics/curtain_layers_01.csv). This shows why a nominal time constant by itself was a poor way to decide where to intervene. The numbers describe direct carry under observed gates. They do not establish how much semantic content survived.

## Sustained writer, first large seed

[Second condition](metrics/curtain_verdict_01.csv). Across both paper views four changed answers were lost. The three slower or blocked settings each got those four back. The original page still caused two previously correct object or requested-name answers to be lost at quarter speed and one at a sixteenth. Only full inhibition met the protection threshold. None followed the two versions of a story on either identity or the first word. The first large result cannot be generalised to this course.
