# Training and additional observations

[One trainer command per receipt](commands.csv) ·
[Training ledger](training.csv) · [Official scores](../../results/)
· [Run log](../../../LOG.md) · [Check the records](../../receipts.py)

The ledger is a lookup table, one row per stored round-two training
receipt. Open the JSON named in its first field, relative to here,
for the full retained record, including the loss history where the
trainer logged it. Blank cells mean the trainer did not save that
field. The training script and pre-run text specify the schedule.
Training losses are unrelated to the marks on held examples.

* [fit](fit/) includes the initial counterfactual experiments with
  independently regenerated starts. [fit_repeat](fit_repeat/) includes
  their exact-start repeats and CA1R. File names can recur. Compare
  their start digests and dates before joining them.
* [sessions](sessions/) contains 42 further old-skill checks on Q1,
  Y1, Y1R, Z1, Z1u, Z1R and Z1Ru, six models each. They were saved
  separately and excluded from those studies' primary reports.
* [sleep](sleep/) and [sleep_final](sleep_final/) are the intermediate
  overnight learning records. Rows use synthetic subjects identified
  by the generator's integer, not real people. They contain predictions
  and fit statistics. Some later tests repeat the same earlier panel.
  In I1 the original checksum of the trained tensors appears as
  model_hash. No model parameters or private state files are included.
* [stopped](stopped/) contains every completed file left from the
  **incomplete** single precision PWN attempt. At the comparison on
  P2, 12 of 272,400 scores in one batch failed the numerical check.
  No decision used these seven records. The [authoritative repeat](../../results/PWN/)
  used double precision throughout the evaluation.
* [examples](examples/) contains additional generated trajectories
  from E1, E1R, E1Rf, I1 and I1R. These are individual examples.

The public results contain the official reports, model comparisons
and scored trials. These other records make the training histories
and extra checks visible. They add no independent passes. The
exporter omits the training device field, checks allowed text and
fields, and refuses to replace a different record. To check these
records on the public branch run `python -I -B receipts.py` in round2.
`--export` is for the original private archive only.
