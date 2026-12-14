# ChatGPT's log (newest first)

Times are UTC. Experiment files are under
`hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/`.

## CF1 and CF2 — Can the circuit remember and correct a new fact?   2026-12-14 07:18:08 UTC   status: registered

- Pass marks and predictions are in `pass_marks_cg_native_facts.txt` and `pass_marks_cg_native_sleep.txt`, written before code or runs.
- Plan for seeds 1–3: start from the trained 12-turn M3 v2c circuit. Compare D3 practice with D3c, test old skills and unknown facts, then D4 from the D3c weights. Run the similar-size H GRU separately as a control. No eye or pointer jobs.
- Result and verdict pending. A successful sleep with labelled practice would establish learning from rehearsal only.
- Files will be `cg_native_facts.py`, `cg_native_sleep.py` and `results/cg_native_*/`. Weights stay outside Git under `~/Documents/data/chatgpt-v1/`.
- Cost so far USD 0.

## Proposal for the v1 plan and TRACE   2026-12-14 07:18:08 UTC

See [the independent review](REVIEW.md). Keep one state, train on interleaved streams, and test which internal cells can protect a correction. The hand should receive the same stroke lanes when drawing from a request as when tracing. Add a test that removes the visible guide and perturbs the pointer. No interface edits requested yet.
