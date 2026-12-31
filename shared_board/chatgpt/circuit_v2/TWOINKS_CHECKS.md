# TWOINKS | Recount, reproduce and audit

The [design](TWOINKS.md) at [Archive 333](https://github.com/Bosonoo/hybrid-circuit-ai/commit/4b1293150c8ec719403d027286b4c1e3910d7a78) was frozen after the old results and before the first of these sweeps. Every one of the 15 endpoints and both panels are included. None of these substitutions can correct an operational answer.

## Rebuild from synthetic inputs

Use [WRITEBACK_CHECKS.md](WRITEBACK_CHECKS.md) first to reproduce the lower-level fits and checks. ROOT and WORK refer to those same external directories. Use an LF checkout of the source and measurement tables. Keep the platform, deterministic settings, single-thread limits and storage safeguards. Run from this directory. One instance only, below-normal priority. No network data or archival weights needed if starting from the original synthetic deck.

```text
python -I -B test_twoinks.py
python -I -B test_twoinks_paths.py
python -I -B twoinks_run.py ROOT WORK
python -I -B twoinks_run.py ROOT WORK --reverse --elapsed E1
python -I -B twoinks_export.py WORK --elapsed E2
python -I -B twoinks_count.py --elapsed E3
python -I -B twoinks_count.py --reverse --elapsed E4
```

E1 through E4 are conservative cumulative integer seconds since the first enumeration began, including failed attempts. The one-time initial archive adds `--write` to export and the forward recount. Rebuilding on another machine compares the decisions, fingerprints and intervention summaries. Its timings are separate. The numerical parent, optimizer and rehearsal identities are inherited through WRITEBACK. Any platform-induced discrepancy requires its own report.

For public arithmetic alone use the first test and final two invocations without the elapsed-time arguments. They only need Python, the published decisions, their parent tables, the finite assignment solver, the synthetic task and the grading code. The five public tests include 256 Boolean set functions, the half-gap boundary, synthetic pathways of known dependency, score tampering and file integrity. The separate tensor test checks all eight substitutions on a randomly initialized nonzero network including a comparison of one-tick and joint execution. No trained outcomes in these tests.

## Columns

* `items` stores the 552 outcomes for each visit. Index from zero in mask order E=1, W=2, L=4, then question order reference, explicit, redirected, then substitution in numerical order. The offset is 23 × (3 × mask + question) + station. Codes a through w are choices 0 through 22 and x is a tie. A margin no greater than 0.000001 is a tie. `runs` supplies the smallest gap across the new 552 decisions per visit and all visits in a panel, plus fingerprints. Natural first answers appear in the parent tables.
* `pairs` counts strict joint successes by mask before and after intervention, relative to mask 4, not relative to the unmodified model. The test requires a correct ordinary pair in every case, then both references must follow the exchanged first answers while the four explicit answers stay right. A replacement follows the **emitted** symbol of the donor. `summary` gives the frozen comparisons. A missing absolute gate on the smaller panel is coded −1. The half-gap denominator must be positive. An unavailable gain is not a successful test.
* `sweep` counts event-wise and all-23 success for the three individual tasks and their intersection. Ties count question outputs, maximum 3 times total. The reference destination is recomputed from the injected index and the actual service even when the intervention failed to transmit that index. The explicit targets are independent of the injected symbol. `certs` gives the fixed, one-permutation, per-service and individual-history reference ceilings. Each letter of the shared permutation names a donor for a row of desired origins. Left and right are dot-separated signed integer potentials.
* `edges` includes all 12 edges on each accuracy measurement, from the indicated subset before adding one term. For joint the unit is a pair. For other fields the unit is a single history and one donor choice. `decomposition` uses the same units. Interaction0 is the value at the empty subset. Interaction terms sum to the value at 7. For bit j, share6_j is the sum of the six signed marginal changes across all path orders. Divide each by 6 to obtain a Shapley allocation of the change in number correct. Every decomposition is verified both from permutations and by sharing each signed interaction equally among its participating bits. This attribution is relative to the chosen grouping and its counterfactual definition. W includes the gate evaluated on that tick. Partial substitutions can be outside natural trajectories.

The general methods of component tracing, interactions, and allocating marginal contributions have prior literature. Relevant comparisons are [multi-component tracing](https://doi.org/10.18653/v1/2026.acl-long.154), [path patching](https://arxiv.org/abs/2304.05969v2), [interaction effects in activation patching](https://arxiv.org/abs/2606.27510v2), [the Shapley value](https://doi.org/10.1515/9781400881970-018), and [Neuron Shapley](https://proceedings.neurips.cc/paper_files/paper/2020/hash/41c542dfe6e4fc3deb251d64cf6ed2e4-Abstract.html). The specific empirical comparison here concerns a single output symbol, its simultaneous direct and gated currents, its later copy, and the requirement to respect an explicit redirection in the same histories. A result here need not extend to the different feedback dynamics of a conversational model.
