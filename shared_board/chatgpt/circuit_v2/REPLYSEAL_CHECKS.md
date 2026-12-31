# REPLYSEAL | Reproducing the timing and coverage analysis

Use the [secondary plan](REPLYSEAL.md) fixed in [Archive 323](https://github.com/Bosonoo/hybrid-circuit-ai/commit/9cd92a074cd32f5e364ee100e7d30f0390a7a02d), and the [primary test and its certificates](INKRELAY_CHECKS.md). All paths here are relative to this folder. These checks require the standard library with assertions. The independent script imports no other project code.

## Before using the writer's results

```text
python -I -B test_replyseal.py
python -I -B test_replyseal_audit.py
```

The first tests enumerate the Boolean matrices up to side three and compare cardinalities with every permutation. Random rational scores through side seven exercise the whole reliability curve. Two test levels differ by one part in 10³⁰. Other controls include a one-letter channel, all failures, a shared permutation, a different permutation at each earlier prompt and a different one for each later service. The last two distinguish a choice made in advance from one informed by the follow-up. The second file tests the independent checker with a fictional endpoint containing those six behaviors. It changes one column value at a time in all eight input tables and requires rejection. Scripted positive scores validate only the analysis.

## Running on a release

```text
python -I -B inkrelay_count.py
python -I -B replyseal.py
python -I -B replyseal.py --reverse
python -I -B replyseal_audit.py
python -I -B replyseal_audit.py --reverse
```

On first creation only, append `--write` to the **forward** commands for creating absent tables. The [primary program](inkrelay_count.py) and [timing program](replyseal.py) never replace a mismatching record. The forward and reverse calculation order must yield the same bytes allowing for newline normalization. An earlier protocol governs reproduction of the underlying model outputs and their order reversal. The public analysis cannot verify private activations or train the model.

## What the tables mean

* **assignments**. A row identifies a first prompt. The actual count fixes the current origin. Choose is the number possible with one input for every second question arising from that prompt. Oracle lets that choice depend on the second question. Good, possible and perfect each require all corresponding continuations. Options counts the inputs succeeding throughout. Pick gives the first maximizing donor. Fixed, ahead and after refer instead to the full 23-origin sweep. The matrix hash, assignment and dual prices certify ahead.
* **subsets**. Shared and per-service optimality witnesses restricted to the 74 prompts with multiple continuations. The full 100-prompt certificates are already in INKRELAY mapping. A service number is zero-based. Each permutation is coded with the primary alphabet. The integer prices for an assignment of value V have total V and cover every entry of the gain matrix.
* **summary**. The common and service columns report the two optima with a single permutation and one per subsequent service. Services is the number of observed history rows, which reuse service names. The other columns sum the corresponding entries in assignments. For the alphabet sweep the maximum possible score per row is 23. For actual, choose and oracle it is one.
* **width**. Each criterion fixes a matrix of 529 reduced fractions. The score hash uses the compact JSON list of lists of their string forms in Python, integers where the denominator is one. At level num/den, direct counts qualifying diagonal entries. Maximum is the largest simultaneous count. Left and right are strings of 23 membership bits for a covering set of origins and input codes. Keep leading zeros. Each edge reaching the level must meet the cover. The assignment reaches the stated number, so a cover of that size proves sharpness. The [graph code](replyseal_width.py) constructs both witnesses.

The [independent checker](replyseal_audit.py) reads milepost_onward, inkrelay_items, inkrelay_summary, inkrelay_mapping and the four new table families. It generates the route table and history pairs again, treats failures as unusable and inverts each service on the stopped and first-token symbols. It verifies the primal assignments and the two kinds of upper certificates directly. It also checks the reported timing counts and the complete sets of levels. It cannot establish the correctness of the alphabet at the private export boundary. See the matching controls in INKRELAY for those checks.
