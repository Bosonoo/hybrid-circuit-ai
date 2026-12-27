# TEMPER • Can the circuit learn to correct an overlapping deposit?

Frozen on 26 December at 18:22:05 UTC in the [ledger](LEDGER.md). Development only. No publication of model files, raw conversations or individual text. No neighbours, page reader, external teacher or simulated user interface at test. The older [REDRESS](REDRESS.md) check changed a trained reader at inference. Here the same change is present during learning.

## Difference that matters

We tested the suggested intuition behind predicting and removing part of an old association. A general unconstrained subtraction can exceed one in a signed conductance. We use the bounded version. Keep 32 rows × 192 signed values, the delayed key, current gate, per-piece deposits, owner mask, separate rolling memory and every read. Same 52,464,160 learned coefficients. This compares an internal rule at fixed size. A new bank or a training-only label would confound it.

Let `g` be the per-row rate including write permission, `k` the delayed address, `v` the current piece value, and `q=k/max(1, sum(abs(k)))`. Set `s_i=sum(abs(q_j) for j!=i)`. The ordinary row retains `1-g_i abs(k_i)` and adds `g_i k_i v`. Attenuated divides this incoming term by `1+s_i`. Corrected uses the identical divisor and replaces `v` by `v - sum(q_j M_j for j!=i)` before multiplying. All predictions use the old state. The diagonal already accounts for retention. Given bounded rows and values the residual magnitude is at most `1+s_i` per component, so the incoming magnitude is at most the discarded fraction. Thus the standard pair of nonnegative rails is still defined. The matrix is reset on the existing explicit separator. No change to speaker encoding.

The contrast Corrected against Attenuated isolates the signed off-diagonal subtraction. Plain diagonal training uses the original scan, whereas both new rules use the same float32 affine matrix composition. See [cell](temper_cell.py), [operators and independent serial reference](redress_cell.py) and [fit driver](temper.py). In the synthetic CPU check, maximum discrepancies across outputs and gradients against direct steps were 2.68e−7 for the diagonal scan, 2.22e−7 for Attenuated and 5.36e−7 for Corrected. An initial exact floating-point assertion on parallel prefixes failed. Different association orders altered repeated copies of a silent prefix by up to 5.36e−7. The test now measures parallel equality within 1e−6 for silent holds and retains exact equality for successive single steps. This affects the implementation check only. Exact restored updates and double exams remain mandatory.

## Gate and forecast

Use the [CALICOR](CALICOR.md) Full conditions, all 512 updates with full-history gradients, seeds 1, 2, 3. Adam at 0.0003 with 50-step ramp and cosine drop to 10%, no weight decay, global clipping at one. Each batch has the same 10 synthetic streams and two older rehearsal streams. Each history fits 256 ticks. No changes to scoring prompts or answer masks. Keep Full as the diagonal control. No matched pretrained 52M GRU is available. Full, Attenuated and Corrected use one parent per seed. Fit only after 200 discarded seed-1 timing updates on each arm under 600 seconds of update time. Reject nonfinite runs, temperatures of 86 C or higher, peak allocated GPU memory above 6.5 GiB or insufficient study volume (17 GiB). Limit each process to eight hours. No additional paid work.

Pass each original gate on each seed. Require at least 20/24 complete colour sets in every format and delay, 90% by question and position, at least 18/24 action sets including at least eight in both halves, 18/24 conversation sets, earlier skills within two points and no extra unwanted starts. Require 39 extra correct pairs of 384 over each comparator with no action decline to prefer correction. For a writing claim require three additional well-formed stories with the intended cause over both controls without extra unsolicited starts. Count repairs and spoils. I predict many changes, fewer than 39 extra pairs over at least one control, and no reliable improvement to longer replies. The same name histories cover several conditions. No delayed learning claim at this duration.

## Commands

Use the same isolated training interpreter and environment as CALICOR. In the shell examples `INPUTS` and `TRIALS` stand for private paths outside Git. Set `CIRCUIT_V2_HOME` to the latter. The CPU interpreter suffices for the cell check and public replay.

```
python -I -B temper_cell.py
python -I -B temper.py INPUTS TRIALS 1 native timing
python -I -B temper.py INPUTS TRIALS 1 attenuated timing
python -I -B temper.py INPUTS TRIALS 1 corrected timing
python -I -B temper.py INPUTS TRIALS 1 attenuated pre
python -I -B temper.py INPUTS TRIALS 1 attenuated fit
python -I -B temper.py INPUTS TRIALS 1 attenuated both
python -I -B temper_scores.py INPUTS TRIALS
python -I -B test_temper_public.py
```

Repeat pre, fit and both (exam then repeat) for Corrected and the two remaining seeds. The scoring command expects the corresponding CALICOR Parent and Full verified public rows, including exact writer, data and practice fingerprints. It requires all three timing receipts even when it only produces timing rows. Keep every step-100 restart, final writer and private response inside the trial archive.

An optional local storage alternative for new trials when the source drive has 21.5 GiB free and the trial drive has 18 GiB free is `python -I -B study_crossdock.py INPUTS TRIALS temper 1 attenuated` in place of the last three trial commands. Its CALICOR counterpart accepts `calicor 2 full` etc. This writes the same independent stages into a private temporary directory. The first disk verification and fresh optimizer restore happen there. The second volume receives the exact bytes of the checkpoint and final model with full readback. The copied fit is marked complete last. No overwrites. An error keeps the originals. Run `python -I -B study_crossdock.py test` for the storage and rejection checks. A further independent grade uses the archive.

## Timing verified • 26 December, 20.58 UTC

The [three discarded timings](metrics/temper_pilot_001.csv) permitted proceeding. The original took 62.342 s over 200 optimizer steps, attenuation 64.894 s, bounded correction 63.693 s. Highest reported allocation was 2,981,823,488 bytes. The largest gradient discrepancy was 6.56e−7. At these rates the arithmetic alone at 512 updates would take 160–166 seconds. Each run also saves complete restart state outside Git and rechecks two exams. Those operations can dominate elapsed time. This is not evidence of better recall.

## Direct archive pre-run on 26 December

[study_firstwrite.py](study_firstwrite.py) runs the same pre phase, using identical 8 MiB writes and synchronisation. It computes the expected SHA-256 from the exact bytes passed to disk. The full readback in the next independent process is obligatory. The cold loader must see the entire file and verify that hash before restoring controlled state, optimizer and random streams. A pre result alone is not a verified checkpoint. No resumption from a memory cache. The random-state and loss checks on steps 101–110, fit, independent exams, final model check and public verification all remain in force. This saves a second read of about 602 MiB over the shared archive connection. The small fixture uses a temporary directory and does not need a model.

    python -I -B study_firstwrite.py test
    python -I -B study_paced.py test
    python -I -B study_reload.py test

    python -I -B study_firstwrite.py INPUTS TRIALS temper 1 corrected
    python -I -B temper.py INPUTS TRIALS 1 corrected fit
    python -I -B temper.py INPUTS TRIALS 1 corrected both

Repeat with the listed rule and start number. Only change storage for new pre-runs. Seed 1 Attenuated used [study_dock_timing.py](study_dock_timing.py) with the original timing receipt, verified copy of both files and matching local exams.

## First matched seed • 27 December

[Checked summary](metrics/temper_summary_001.csv) and [matched changes](metrics/temper_changes_001.csv). This is the larger 52M free-answer comparison. It is separate from the compact [CAUCUS](CAUCUS.md) event check.

| Rule | Correct paired colours /384 | Both action replies /96 | Ordinary visits /192 | Unwanted replies | Causal stories /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 22 | 0 | 25 | 84 | 0 |
| Full | 26 | 8 | 2 | 61 | 0 |
| Attenuated | 66 | 2 | 2 | 40 | 0 |
| Corrected | 19 | 3 | 1 | 84 | 0 |

Relative to Full, attenuation alone repaired 55 paired colour answers and spoiled 15. Adding the proposed off-row correction to attenuation repaired 10 and spoiled 57. The 40 extra pairs for attenuation against Full exceed the count margin in this one comparison but action pairs fell by six. Neither rule completed a single colour set or retained the parent's earlier visits. This rules out promotion under the frozen criteria. Additional starts test the direction and size of effects. There is no reason here to assume a more aggressive memory subtraction will solve attribution during story generation.
