# FOURCORNERS | Two independent counts

[Plan](FOURCORNERS.md) · [Frozen decks](FOURCORNERS_DRAWS.md) · [Quantitative supplement](FOURCORNERS_MARGINS.md).

The [first check](fourcorners_scores.py) uses a forced-edge search. A complete rectangle needs a correct pair of sources for both diagonal cells. Those two choices give four edges and already fix the two other pairs. Their crossing answers must also be correct. Enumerate the compatible four-edge sets. For each partial matching verify a completion by augmenting paths before using it. A failure is easier to certify, since one missing corner suffices. Multiple bad corners may describe the same failed rectangle. The search branches on that rectangle once and then removes it, so a witness cannot earn multiple credit for the same rectangle. For every extremum replay the four-corner tests on an actual full matching.

The [second check](fourcorners_enumerate.py) never uses these optimum assignments as inputs. It visits every matching, keeping one bit per matching in a block. For each corner it joins the bits corresponding to successful pairs. Intersect the four bitmaps of one rectangle, then divide the matching set by all six results to obtain counts for each success pattern. Pattern 1 means only the first rectangle is complete. Pattern 63 means all six are complete. The procedure checks common assignments, including repeated failures and alternative working rectangles. It does this for paired decisions, strict decisions and eligibility alone. The last ignores accuracy and counts the opportunities remaining if all cells with a direct-copy opportunity are denied.

Four [tests](test_fourcorners_scores.py) passed. They include 104 binary decision arrays on small graphs of orders 5 to 8, both directions, direct permutation enumeration and a two-matching example. In that example every matching solves one rectangle, but no one rectangle works on both. The tests include explicit ties and a copy opportunity in only one of the two versions. There are no fitted outcomes in this record.

From the study directory, after training, replace WORK with the same absolute scratch path and run the following commands. The test commands need NumPy. The [neural exam](fourcorners_exam.py) needs the same CPU PyTorch version as training. Supply prior elapsed seconds using --elapsed throughout the measurement stage. Use --write on export and on the forward scores and enumerate commands only when creating the archive. Omit it to verify. Use a new process per line.

```text
python -I -B test_fourcorners_scores.py
python -I -B fourcorners_exam.py WORK exam
python -I -B fourcorners_exam.py WORK reverse
python -I -B fourcorners_exam.py WORK export
python -I -B fourcorners_scores.py
python -I -B fourcorners_scores.py --reverse
python -I -B fourcorners_enumerate.py
python -I -B fourcorners_enumerate.py --reverse
```

Only synthetic data are used. The quantitative supplement has a separate command and is secondary to the original gates.
