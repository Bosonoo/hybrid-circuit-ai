# SAMEORDER | The first proof search reached its time limit

31 December 2026 UTC. [Original plan](SAMEORDER.md) • [proof method](SAMEORDER_PROOF.md) • [dependent check](SAMEORDER_PARTIAL.md) • [separate exact computation](SAMEORDER_RESULTS.md)

**Incomplete.** The first attempt reached the prescribed 3,600 second cutoff during the forward traversal. The attempt did not meet the original verification requirement. Its ceiling was left unchanged. We ran the following once with one numerical thread, using the published decision records from the [first cohort](FOURCORNERS_RESULTS.md).

~~~text
python -I -B -u sameorder_run.py --write
~~~

The last three progress records before the timeout are reproduced here. A projection reports table identifier, matching count, number of candidate source pairs (including zero weights) and cumulative elapsed seconds. Bound marks completion of one table's order calculations in memory. The first traversal runs tables in increasing order.

~~~text
Projected 3053555259 5356252 629 103.98
Bound 3053555259 298.71
Projected 3341860640 561695 641 305.46
TimeoutError: SAMEORDER clock
~~~

The proof search [in the last-vertex checker](sameorder_exact.py) reached its next clock check on H. The exception arose in the recursive lower-bound calculation, after checking the cost of a candidate order. Progress did not identify which individual optimization on H. The program [writes the aggregates](sameorder_run.py) only after all tables have returned. It left no files with the factortable_sameorder_ prefix. It did not start I, the reverse pass, or the dependent reduced-graph check, which reads the stored orders and weights. There is no first-attempt order file against which to compare a later solver. We have only the progress information for G.

We had [specified a second computation](SAMEORDER_PROFILES.md) while the first attempt was running, before seeing any of these order costs. It uses the same archived responses and graph objectives, with a different optimization and verification procedure, separate output names and separate timing limits. It finished first. Both traversals of its full and reduced problems passed their checks. It is a second method on the same data, with shared input code. It gives no new neural observation and leaves this attempt incomplete.

## Verified ranges

The following bounds require no optimization by the original run. T counts the paired hits out of 24N and L the complete rectangles (one unavoidable loss each). The four cyclic orders of the groups give S ≤ floor(T/4). Dropping every complete pattern leaves T − 4L hits, so 0 ≤ R ≤ floor(T/4) − L. Thus the two intervals are [L, Smax] and [0, Rmax]. This argument also gives 0 ≤ S − L ≤ Rmax. It applies independently to every fit pair. See the [proof](SAMEORDER_PROOF.md) and [partial calculation](SAMEORDER_PARTIAL.md).

For comparison **the last two columns only** give the exact values certified by the [separately timed program](SAMEORDER_RESULTS.md). They use the same models, data and target quantities. No column gives a completed optimum from the first attempt. Neither set of claims admits replacing one budget with the other.

### Ordinary paired decisions

| Fit | T | L | Smax | Rmax | S-profile | R-profile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 115139617 | 21442877 | 28784904 | 7342027 | 22378437 | 876141 |
| G2 | 116189086 | 21155535 | 29047271 | 7891736 | 22019136 | 863601 |
| G3 | 101009465 | 13261546 | 25252366 | 11990820 | 14779675 | 1453193 |
| H1 | 13239368 | 3134702 | 3309842 | 175140 | 3149652 | 12488 |
| H2 | 12546711 | 2487127 | 3136677 | 649550 | 2498645 | 7453 |
| H3 | 12061092 | 2002929 | 3015273 | 1012344 | 2064199 | 57907 |
| I1 | 17003266 | 3359635 | 4250816 | 891181 | 3427576 | 52893 |
| I2 | 16118648 | 2681717 | 4029662 | 1347945 | 2753473 | 71756 |
| I3 | 16950159 | 3206361 | 4237539 | 1031178 | 3270882 | 64521 |

### Intact winners excluded

| Fit | T | L | Smax | Rmax | S-profile | R-profile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 85200454 | 5235525 | 21300113 | 16064588 | 7200507 | 1964982 |
| G2 | 72646408 | 4137180 | 18161602 | 14024422 | 7125606 | 2988426 |
| G3 | 70893409 | 2121838 | 17723352 | 15601514 | 4159202 | 2037364 |
| H1 | 8432009 | 308049 | 2108002 | 1799953 | 371544 | 63495 |
| H2 | 8376079 | 399037 | 2094019 | 1694982 | 651644 | 252607 |
| H3 | 8273130 | 705474 | 2068282 | 1362808 | 821081 | 115607 |
| I1 | 11417044 | 566901 | 2854261 | 2287360 | 740336 | 173435 |
| I2 | 11947857 | 715286 | 2986964 | 2271678 | 872647 | 157361 |
| I3 | 11201749 | 485738 | 2800437 | 2314699 | 895244 | 409506 |

Recompute both columns of exact values using the [profile checks](SAMEORDER_PROFILE_CHECKS.md). The T and L totals are independently recoverable from the [original intervention distributions](FOURCORNERS_RESULTS.md), with one weight per full assignment. Treat the two scoring rules as repeated measures and the three tables and starts as crossed.
