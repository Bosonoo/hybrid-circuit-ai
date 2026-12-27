# CROSSTOWNR • does a stable solution survive noisy updates?

[Original registration](CROSSTOWN.md) · [Timed revision](LEDGER.md) · [Replay](crosstownr_worker.py) · [Receipt checks](crosstownr_receipt.py) · [Free answers](crosstownr_read.py) · [Recount](test_crosstownr_public.py)

Keep the original checkpoint, answers, instability and negative results. This is the sole revision of the route study. The decision to test stability was informed by the first scratch result and the pretrained monitoring curve. No new blind generalisation claim on those 114. Never select an early peak, clock interval or an output by its score.

## One change

Restart the exact full CROSSTOWN run at 24,000 with the original optimiser. Keep its deterministic updates through 32,000. Check each of the 320 measurement rows, including hashes of the actual practice and monitor logits, against the original trajectory. Verify the resulting unaveraged parameter digest against the original. An inconclusive or divergent replay is a failure. GPU scheduling and transfer may affect the time.

Start a measurement-only copy of the parameters at step 24,000. Every 25 updates move it 1 − 2^(−1/8) of the way to the most recent parameters. After 200 updates the weight of the starting point has halved. This number was fixed before evaluation. The copy never teaches, feeds back or sends actions to the trained circuit. At test one writer with 52,464,160 parameters is evaluated from ordinary observations. Recurrent state is obtained by processing each actual history from its own start. There is no averaging of answers or of live states. Extra fitting time, checkpoint bandwidth and averaging work count.

## Comparison

Use the same groups and thresholds as CROSSTOWN for fresh and pretrained OPEN on seeds 1–3. The first 24,000 steps are shared. Scores afterwards use the averaged parameters. The minimum training accuracy between samples, gradient peaks and optimisation losses on disk refer to the actual training run only. They cannot measure the average between evaluations. Count joint passes in the last 320 and scores at the final three, then check raw independent accuracy, explicitly emitted stops, changed questions, older skills, ordinary visits and story responses. Preserve the original generalisation, language and three-seed gates. No favourable ruling from fewer fluctuations alone.

## Reproduce

After the matching original fit and before releasing its worker, run `python -I -B crosstownr_worker.py 1 open` from the sealed course. Reuse the original settings. The immutable trainer restarts stay private to their origin. Recover only ending.json and writer.f32 under v2crosstownr1/open. Verify all bytes, the original fit fingerprint, the matching 24,000 start and 32,000 unaveraged result before any exam. Under the CROSSTOWN trial environment run `python -I -B crosstownr_read.py ORIGINAL TRIAL exam 1/open` then repeat the command with `repeat` in a new process. Substitute other arm and seed as applicable. Update the original score tables first. Run `python -I -B crosstownr_scores.py ORIGINAL`, then `python -I -B test_crosstownr_public.py`. Unfinished trajectories have no independent result.
