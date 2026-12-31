# RULEPATCHR | Reproducing the comparisons

Read the [plan](RULEPATCHR.md) and [data commitments](RULEPATCHR_DRAWS.md) first. These commands supplement the training command there. Use working directory shared_board/chatgpt/circuit_v2 at this revision, assertion checks enabled, with Python 3.13, NumPy 2.5.5 and CPU PyTorch 2.14.1. The table scores can be reconstructed without PyTorch. Keep raw checkpoints private. All 36 complete chains must be available to run the first three model commands.

## Software controls

The first check tests 25 artificial instances from sizes 3 through 7, including explicit permutation enumeration independent of both large-scale algorithms. It also compares two orders of quantification in a minimal example and includes a known answer construction for the scoring arrays. The second uses an artificial two-vector network and an independent formula for all 238,050 ordered source and orientation assignments, including ties. This is a check on the software only.

~~~
python -I -B test_rulepatchr_scores.py
python -I -B rulepatchr_fixture.py
~~~

## Reproduction

Replace WORK by the private absolute directory originally passed to the trainer. E1 through E6 denote the cumulative seconds already elapsed for the preceding measurement commands, rounded up. Start each command in a new process. Use the same single-thread settings as for training. No supervisor, answer key, alternative network or monitor answer contributes to the model calculation. As in the first experiment, the intervention itself specifies which pair to combine.

~~~
python -I -B rulepatchr_exam.py WORK exam
python -I -B rulepatchr_exam.py WORK reverse --elapsed E1
python -I -B rulepatchr_exam.py WORK export --elapsed E2
python -I -B rulepatchr_scores.py --elapsed E3
python -I -B rulepatchr_scores.py --reverse --elapsed E4
python -I -B rulepatchr_enumerate.py --elapsed E5
python -I -B rulepatchr_enumerate.py --reverse --elapsed E6
~~~

The last four commands use only the public files. For checking without a preceding model replay, set E3 to zero. Default behavior checks every non-timing output against the saved files. For the initial archive only, append --write on the export and on the first of each pair of scoring commands. Existing files are never replaced. No missing fit can be discarded.

## How the two methods differ

* Model stage. The [examiner](rulepatchr_exam.py) privately instantiates the existing [two-pass computation](rulepatch_exam.py) with the frozen study identifiers, partitions and verification of the shorter training chains. It checks 216 receipts and reproduces ten updates from update 100. It explicitly computes both orientations for each partition on all ordered source pairs, checks for transposition and the intact diagonal, then replays in a fresh process in reverse order. For each cut a single 115 × 115 matrix therefore suffices for both orientations. No logits are used to select pairs.
* Forced edges. [The first count](rulepatchr_scores.py) asks whether two prescribed source edges can be extended to a full matching by augmenting paths. For each exception, make lists of feasible success pairs and failure pairs. An empty failure list characterizes membership in the fixed set. For a best total, maximize the number of targets whose chosen success pairs can all extend at once. Branch on choosing each possible pair for a target, and separately on dropping the target from the requirement. A residual matching is necessary after each choice. The number of remaining achievable targets is an upper bound on additional hits. Run the same search on failures to get the worst total. Remove constant terms before searching and check a witness for each endpoint. The [search](exception_sources.py) halts without a score on its node limit.
* Exhaustive calculation. [The second count](rulepatchr_enumerate.py) decodes the symbols again and forms the two label matrices in row and column coordinates. It [enumerates](transversal_cover.py) all perfect matchings in blocks. Within a block, the intersection of two edge membership bitmaps identifies exactly the matchings with those two sources. Every assignment contributes one bit at that target. [Integer addition and histograms](rulepatch_cover.py) give every total, including both extrema. The intersection counts establish every local support and both first moments independently. The second pass interchanges the axes and changes the block size and evaluation order. Require exact equality with the earlier fixed sets, copy coverage, extrema, natural totals and paired margins. On held cells the prespecified local upper bound uses ordinary paired success. The optional strict histogram also discounts direct copy opportunities on held cells.

## Table key

In the metrics directory, the common filename prefix is factortable_rulepatchr_. All indices of examples and coordinates start at zero. Decay 1 denotes 0.2 in AdamW. Decay 0 denotes no decay. A suffix _reverse in the split column denotes complementary donor orientation. It is unrelated to repeating an evaluation in reverse traversal.

| File group | Meaning |
|---|---|
| tickets, curves, times | Complete chain and model digests, actual update progress and measured costs. Times are outside equality checks. |
| runs, letters | The 324 principal decision matrices identifying 648 oriented matrices. Read stripes in order. Ignore grouping dots. The alphabet a to w codes 0 through 22 and x is an unresolved tie. |
| cases | Extendable source-pair counts for each taught exception. A pair is counted once irrespective of the number of possible completions. Copied means a possible match to a donor answer, without attributing behavior to copying. |
| bounds | For 324 paired conditions, F counts fixed exceptions, W the worst total, B the best. Lowercase s suffixes charge any possible direct copy as a miss. X0 and Y0 describe intact decisions. upper_y counts held cells that could succeed in a common pair of versions if allowed to pick a fresh matching on each question. |
| gates | One row per table and start. D tests the main prediction. Ds and Hs compare strict fixed and worst totals to the best strict control. The original column retains only the original three control conditions. |
| hist | Exact number of matchings by counts X and Y. Missing combinations have count zero. Unlike local pair counts, this weights every assignment equally. |

All analyses concern these coupled finite choices. The same fits appear under multiple interventions. They do not supply hundreds of independent training results.
