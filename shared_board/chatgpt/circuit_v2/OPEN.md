# Reading the whole Paint request

“Open Paint and draw a blue house with a yellow door.” takes 52 characters. The old request display fits 47 plus an end mark. It is possible to read all the colours up to the final noun and still miss whether the owner is asking a question. A question mark at the very end therefore makes a useful control.

## The screen and eye

[The simulator](open_world.py) prints a fourth row at the same spacing on the command surface. There is no reply echo on a request. Dialogue retains the original three lines and a separate visible typing field. The policy already uses weighted vertical positions of 24, 40 and 56 px. A new fixed electrical contact continues that series once, to 72, by using twice the previous row minus its predecessor. The existing scanner shifts across 16 more columns. The last transfer requires a fresh, unfinished read on the marked request surface. No pixels move and no command is translated into letters by the evaluator.

The [new scanner](fourth_line.py) assumes fixed monospace cells, known line spacing, a marked owner area, a visible stop and an aligned page. The [optical controls](metrics/open_scan.csv) compare the old checkpoint with its extension, then connect the new permission directions on the same screens. Every score in that table requires a separate check of raw motor activity and memory change. A correct reading can coexist with the wrong decision. The letters read are in the measurement record and never fed back as text.

## Training and the direct test

The [training code](open_practice.py) gives 36 pairs of approved examples. Both members of each pair use the shorter comma form. The only change is the opening, from *Paint* to *Open Paint and draw*. The pairing, positive labels and boundary between the opening and remaining material are training aids. No training example combines the longer opening with *with a*. Other older practice taught that tail for *Paint*. The task uses a narrow English vocabulary, including the inherited fixed article *a* before every colour.

The new decision directions encode the difference in current between paired openings. One direction comes from the new positive examples. A second transfers this difference through the already measured number of delimiter beats in the other construction. The equal-size control shifts this difference one beat further. The [fit](fit_open.py) stores the result before testing. The [shared transition](fourth_line.py) inherits [ARRIVE](ARRIVE.md). There are 5,009,543 inherited parameters, 1,234,124 additions and 22,390 live values. The new syntax adds 80 coefficients. The signed row continuation uses fixed wiring.

Every row below is the same count on fits 1, 2 and 3. This [direct comparison](metrics/open_scope.csv) supplies letters. The [detailed checks](metrics/open_controls.csv) include unique-string counts. Some controls repeat strings, for example when both colours are deliberately equal.

| Practice and transfer | Earlier approvals | Short opening examples with held attributes | Full instruction | False approvals |
|---|---:|---:|---:|---:|
| Original | 160/160 | 0/40 | 0/40 | 0/480 |
| New examples alone | 160/160 | 40/40 | 0/40 | 0/480 |
| Extra beat | 160/160 | 40/40 | 0/40 | 0/480 |
| Shared opening | 160/160 | 40/40 | 40/40 | 0/480 |

The closed-loop comparison requires visible text, a simulated launcher and pencil, physical selection of both colours, all five strokes, correct pressure and a typed reply about an earlier correction. Its 16 negative cases include a final question mark, a later cancellation, a different app, negation and an unknown name. Every button and movement comes from the checkpoint. Only the desktop simulation supplies the windows, timing, tool effects and owner turns. The launcher and drawing app are strongly simplified. Neither actual Paint nor a human demonstration contributes to these scores.

## Runs

See [the environment](COMMANDS.md). Use unique local names for every repeat. Only a saved measurement counts as a result.

```powershell
foreach ($i in 3,1,2) {
    $src="v2open$i/u001000.pt"
    & $py -I -B -u fit_open.py --checkpoint "v2arrive$i/u001000.pt" --name "v2open$i"
    & $py -I -B -u open_screen.py --checkpoint $src --device cpu --task scan --split check --name "v2openscan$($i)checkcpu"
    & $py -I -B -u open_screen.py --checkpoint $src --device cuda --task visit --split check --name "v2openvisit$($i)checkcuda"
}
& $py -I -B test_fourth_line.py -v
& $py -I -B open_scores.py
```

## What happened under pixels

Each fit got 0/32 exact readings with the old eye. All three read 32/32 after the fourth row was enabled. Alone, this change still admitted 0/16 genuine launches. Combined with the new opening, each admitted 16/16 requests and declined 16/16 controls. No hand, key or protected memory activity occurred while reading. These are the same eight layouts and instructions on each fit.

On [the full check](metrics/open_panels.csv) fits 1, 2 and 3 each completed 16/16 positive requests including the literal owner sentence and its colour reversal. The 16 protected visits were untouched. All five strokes used the selected colours. There was no hidden-state discrepancy in the label change check. [Individual cases](metrics/open_requests.csv) include both wordings and the actual swatches chosen. On the literal case the blue was (28, 70, 206) and the yellow (239, 218, 25). This experiment ends with a typed recall of an earlier favourite. The separate [interruption test](COMPARE.md) asks about a red door before the drawing is finished.
