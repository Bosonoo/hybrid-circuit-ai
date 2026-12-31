# TWOMATCH | Are the other conflicts longer?

31 December 2026 UTC. Exploratory follow-up after the [failed short-witness prediction](TWOMATCH_RESULTS.md). No further network training. The prediction and the [development record](TWOMATCH_DEVELOPMENT.md) stand.

## K1 had no conflict left after removing complete answers

For K1 with ordinary scoring the first four rectangles were always complete, on all 384,180 assignments. Removing the complete occurrences discards every one of their hits. The last two rectangles retained 804,499 and 615,744 individual hits with multiplicity, on 28 and 31 different arcs. Each graph admitted a common order. Thus no choice of three or more assignments could have remedied the failed prediction. The zero concerns the **additional** loss after all complete patterns are removed.

The result differs under copy exclusion. Using that rule before the removal step leaves cycles at the fourth and fifth rectangles. In particular assignment ranks 188,106 and 97,744 at the fourth rectangle have success patterns 1111 and 1111 before exclusion, 1011 and 1101 after. The two residual paths force opposite comparisons of the same row sources. This illustrates why a stricter rule for counting each hit need not reduce the frequency of a conflict between incomplete patterns.

## Audit of all source partitions

On each rectangle, include the directed arc of a hit if at least one local configuration with positive matching count contains this hit in an incomplete pattern. The [shared-order proof](SAMEORDER_PROOF.md) shows why a directed cycle is necessary and sufficient for a positive additional minimum loss on these retained hits. Signs require only the presence of an arc. Its multiplicity matters when computing the size of the loss.

| Tables | Condition | Rule | Positions | Acyclic | Cycle of length 4 | Longer shortest cycle | Conflict from two assignments |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G–I | Main | Ordinary | 54 | 35 | 19 | 0 | 19 |
| G–I | Main | Exclusion | 54 | 13 | 41 | 0 | 41 |
| G–I | Other | Ordinary | 2322 | 2320 | 2 | 0 | 2 |
| G–I | Other | Exclusion | 2322 | 2322 | 0 | 0 | 0 |
| J–L | Main | Ordinary | 54 | 32 | 22 | 0 | 22 |
| J–L | Main | Exclusion | 54 | 19 | 35 | 0 | 35 |
| J–L | Other | Ordinary | 2322 | 2318 | 4 | 0 | 4 |
| J–L | Other | Exclusion | 2322 | 2321 | 1 | 0 | 1 |

There were 124 cyclic records among 9,504 rows, all with two-assignment witnesses. Most rows belong to alternatives. The two scoring rules share sources, and the 44 conditions reuse models. The counts are a census of the calculations on these particular fits. An observed agreement here is not a general implication from the length of a directed cycle to the minimum number of assignments exposing it.

## Reproducible method

[Calculation and small checks](twomatch_cycles.py) • [first 3,200 rows](metrics/factortable_twomatch_cycles_001.csv) • [next 3,200](metrics/factortable_twomatch_cycles_002.csv) • [last 3,104](metrics/factortable_twomatch_cycles_003.csv)

The program reads the saved decisions, confirms their digests and diagonals, reconstructs each pattern and checks the local matching totals, counts of complete patterns and retained multiplicities against TWOMATCH. It uses breadth-first search and independent shortest positive return distances by min-plus closure. The cycle length is zero in the records if the graph is acyclic. In that case a topological order certifies every retained inequality. A nonzero length comes with an actual shortest cycle, without a repeated closing vertex. Field witness lists donor indices separated by dots or a dash for no arcs. Row donors have indices 0–114 in monitor order. Add 115 to column donors. Rectangle block indices are zero-based. The code also checks the earlier exact signs for G–I and the K1 example from its two matching ranks.

With ordinary isolated CPython 3.13.14 and no third-party packages, run from this directory. The original archive creation added the write flag to the second command. The commands here preserve prior files.

~~~text
python -I -B -S twomatch_cycles.py --test
python -I -B -S twomatch_cycles.py
~~~

The two methods agreed on every subgraph of the two-vertices-per-role cyclic orientation. Of 65,536 graphs, 33,151 were acyclic, 32,377 had a shortest cycle of length four and eight had a shortest cycle of length eight. This synthetic graph check tests the algorithms, independent of the network rows. No paid work or private data.
