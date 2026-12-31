# SPLITINK | Rebuild the paired controls

[Prediction and allocation](SPLITINK.md) at [the prior commit](https://github.com/Bosonoo/hybrid-circuit-ai/commit/e03e00d3b8723a16a48d4089a934b5d9c4d17811). Training uses [the earlier stage](writeback_train.py) unmodified. See [SPLITINK trips](splitink_cases.py), [trainer](splitink_train.py), [examiner](splitink_exam.py), [export](splitink_export.py), [counts](splitink_count.py). One ordinary answer drives the next tick. No applied interventions during fitting. The only cases with supplied feedback labels are training cases. Diagnostic interventions use a paired emitted symbol and never feed a correct target back.

Use trusted absolute paths outside Git. Use the same pinned CPU dependencies as [WRITEBACK](WRITEBACK_CHECKS.md), Python 3.13.14 and PyTorch 2.14.1 CPU. No extra model or downloads within the scripts. Run from this directory with one OpenMP, OpenBLAS and MKL thread, serially. The first and last checks run with the standard library. Keep assertions on. In this list WORK is a fresh folder, PARENTS holds a verified earlier training tree. To generate exactly those nine parents from public files in a clean empty PARENTS directory first run `python -I -B -u splitink_train.py PARENTS WORK parents` only once, subject to the [FACTORTABLE](FACTORTABLE.md) cost limits. Do not run it on the archived training tree.

```text
python -I -B test_splitink.py
python -I -B test_splitink_math.py
python -I -B -u splitink_train.py PARENTS WORK verify
python -I -B -u splitink_train.py PARENTS WORK fit
python -I -B -u splitink_train.py PARENTS WORK check --elapsed F
python -I -B -u splitink_exam.py PARENTS WORK
python -I -B -u splitink_exam.py PARENTS WORK --reverse --elapsed E1
python -I -B -u splitink_export.py WORK --elapsed E2
python -I -B -u splitink_count.py --elapsed E3
python -I -B -u splitink_count.py --reverse --elapsed E4
```

F is the prior whole seconds for the fit, rounded up. E1 through E4 count from the first exam, cumulative rounded up. The exporter and counter compare to the published data. Initial creation uses their `--write` option once in place of matching, followed by repeating the commands without that flag. The scripts never replace existing rows. The time table records original durations only. A new run has its own clock and is checked independently. The training harness uses a stricter 300 MiB file guard inside the 350 MiB allocation. Tests of the extra paths use made-up repeated cards and random weights. The committed first decision is recorded before any intervention.

## Data dictionary

* One history has a zero-based first target and two possible second stations given by the paired trips in the regenerated order. Adjacent j values 0 and 1, 2 and 3 and so on are partners. Sent means the committed zero-based first choice. First is −1 if it failed the strict margin criterion. The 30 characters of paths are mask-major, ordered 0 through 7, A then B, with reference, explicitly named and explicitly redirected follow-ups within each mask. Characters a through w mean 0 through 22. An x is an unscored low margin. d0 to dB are reference margins in millionths before rounding to a response. Rounding is applied only after subtracting the two double precision entries.
* The 23 logits for each alternative have a digest in runs. The digest also covers the first logits. Largest is the maximum absolute difference between mask 5 and A in any of the 23 coordinates over three questions and all cases on that panel. Exact replay includes these digests, code identities and margin arrays. All scored predictions from the four-tick and split 1+3 scans must agree for masks 0 and 7. As with WRITEBACK, restarting exactly ten updates checks optimizer and generator states and parameter hashes.
* Ordinary records include item and pair counts. Paths gives the donor criterion even for the unmodified control. Follow counts individual donor reference hits. Take additionally requires both first answers and both ordinary references within the pair plus both post-exchange donor hits. Preserve requires both named and both redirected answers correct before and after, irrespective of first answers. Joint is their intersection. Changes counts matched outcomes between masks, course between arms. Gates is the predeclared pair test. Add contains the two reconstruction tests. Margins gives signed and unsigned sums, peak absolute deviation, and the scale as sums of absolute changes. Divide the absolute residual sum by the scale where positive. Counts of positive and exactly zero residuals use the rounded margins. No comparison treats the two branches, matched courses, service permutations or starts as independent copies of a population.

## First launch

The first launch stopped on the frozen-gradient assertion before the added field took an optimizer step. The ten-update verification of the parent had left temporary gradients attached to its parameters. Reloading a PyTorch state dictionary does not clear those buffers. The corrected loader clears gradients after verifying all parent state hashes and confirms the weights are bit-identical. A synthetic test preloads nonzero gradients and checks the invariant. No scoring or learning rule changed. Start in a fresh WORK directory. The local retry charges an extra 15 seconds to the fitting clock for the stopped attempt.
