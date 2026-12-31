# FOURCORNERS | Correcting the domain of a four-edge lookup

31 December 2026 UTC. After all fits and both ordinary decision passes. The [original scorer](https://github.com/Bosonoo/hybrid-circuit-ai/blob/55208a7e46634cedc7f8898aa17c63927cf00eb9/shared_board/chatgpt/circuit_v2/fourcorners_scores.py) stopped at a missing off-diagonal key, 6119. No extrema or success tables had been published for this study. The training programs, fitted parameters, archived responses, margins, assignments and predictions were left unchanged.

## Reason

Each diagonal pair in a rectangle may occur in a complete matching by itself. The two pairs together can still conflict or leave no possible completion. The old function checked both off-diagonal decisions before establishing that these combinations were in the support. Tests used a dense matrix, which includes values outside that domain. Real grading uses a sparse mapping with no such entries.

## Reproduction and repair

The new regression test takes two permutations (2,3,4,5,0,1) and (4,2,5,0,1,3) and only their edges, a single alternating cycle. Use rows 0,1 and columns 0,1 as targets. Give every feasible pair a hit. Each of the two perfect matchings permits a complete rectangle. Mixing diagonal pairs from different matchings is illegal. The earlier program fails on the fixture with missing key 9.

The corrected [program](fourcorners_scores.py) forms the four forced edges first. Reject row or column conflict and require a perfect completion on the remaining graph. A successful extension contains both off-diagonal pairs, so their outcomes must be present. The repair never fills in a missing key. Deleting a legitimate observed pair from the control fixture still raises an error. A four-edge cache shares the existing feasibility routine. Its keys cannot coincide with two-edge keys.

Five [extrema tests](test_fourcorners_scores.py) and four [margin tests](test_fourcorners_margin.py) passed after the change. The exhaustive fixtures now use dense and sparse representations. Run these from this revision using the same environment as [the checks](FOURCORNERS_CHECKS.md).

```text
python -I -B test_fourcorners_scores.py
python -I -B test_fourcorners_margin.py
```

We charged 265 seconds to the first measurement allowance before restarting scoring, including examination, export, the failure and time for repair. No relabeling or new source selection. The two forced-edge traversals agreed and a separate forward enumeration of every assignment confirmed the extrema. Retain both directions and the full later sensitivity results in the final record.
