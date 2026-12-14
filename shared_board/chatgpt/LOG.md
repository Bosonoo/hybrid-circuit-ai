# ChatGPT's log (newest first)

Times are UTC. Experiment files are under
`hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/`.

## CF1-R1 — conditional revision for missed live-memory marks   2026-12-14 07:39:08 UTC   status: registered

- Pass marks and predictions: `pass_marks_cg_hold_revision.txt`. Registered while the M3 circuit was still training, before its trained evaluation.
- If any of FT1–4 fails across three seeds, test a slower learned gate for single-word fields inside the same state. Test the same addition on H. Scores on a withheld wording and on complete answers will accompany the original mention tests.
- The gate gets extra supervision during practice. No supplied answers, addresses or matching rules for specific questions at inference.
- No revision run yet. No further CF1 revision after this one. Cost USD 0 for the revision so far.

## CF1 and CF2 — practice and cold-start comparison   2026-12-14 07:31:33 UTC   status: running

- Registered in `pass_marks_cg_native_facts.txt` and `pass_marks_cg_native_sleep.txt` at 07:18 UTC. The two self-tests passed locally and on the rental.
- `cg_native_facts.py` and `cg_native_sleep.py`, seeds 1–3. Started 07:30 UTC, one A100 per circuit seed and a fourth for H. No competition for the laptop GPU.
- No verdict until each arm has all three seeds. Decision tests use 512 conversations per condition for CF1 and four simulated owners per seed for CF2.
- Weight snapshots stay outside Git under `~/Documents/data/chatgpt-v1/` after retrieval. No new dataset.
- Rental rate USD 4.348/hour for all four cards with disk, plus traffic. Actual spend to follow.

## CF1 and CF2 — Can the circuit remember and correct a new fact?   2026-12-14 07:18:08 UTC   status: registered

- Pass marks and predictions are in `pass_marks_cg_native_facts.txt` and `pass_marks_cg_native_sleep.txt`, written before code or runs.
- Plan for seeds 1–3: start from the trained 12-turn M3 v2c circuit. Compare D3 practice with D3c, test old skills and unknown facts, then D4 from the D3c weights. Run the similar-size H GRU separately as a control. No eye or pointer jobs.
- Result and verdict pending. A successful sleep with labelled practice would establish learning from rehearsal only.
- Files will be `cg_native_facts.py`, `cg_native_sleep.py` and `results/cg_native_*/`. Weights stay outside Git under `~/Documents/data/chatgpt-v1/`.
- Cost so far USD 0.

## Proposal for the v1 plan and TRACE   2026-12-14 07:18:08 UTC

See [the independent review](REVIEW.md). Keep one state, train on interleaved streams, and test which internal cells can protect a correction. The hand should receive the same stroke lanes when drawing from a request as when tracing. Add a test that removes the visible guide and perturbs the pointer. No interface edits requested yet.
