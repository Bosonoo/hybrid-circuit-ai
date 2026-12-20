# How much can one more question displace?

The first 288 direct [SPINDLE](SPINDLE.md) replies always missed the second answer about the job, even after a story that mentioned it. The [read-only experiment](secondask.py) changes which question comes first. It asks the short and full versions on separate copies of exactly the same narrative. A no-draft diagnostic replaces the whole text by an end contact. Each scored continuation generates its own answers.

For each model, reconstruct the original state using its own saved emissions. Replay only live streams. Check that all 24 original replies, including their stops, contact identities and mask counts, match before interpreting the test. The faster replay batches up to 128 contacts. If the replies differ, try the original one-step shape. No answer is corrected and a failed check remains unscored. Paired object variants share the same names and occupations. The reader and direct language inputs come from SPINDLE. No hand score is assigned.

One specific capacity problem is measurable without inspecting the answer. The optional extra bank is 32 rows. Each owner word piece takes a row. With `n` original rows, `q` new writable contacts and no further reset, `min(n, max(0, 32 − q))` original rows survive. The two full questions use 17 and 16 contacts. Either order therefore replaces **every original row** by the end of the second question. This does not delete the original RIVET conductances or the other recurrent currents. An answer can still be right. The test checks the actual surviving tensors against this count.

The two extra interventions suspend new writes at the end of the draft or clear the 32 rows once there. These controls are externally timed. Neither is a deployable selective-write solution. The no-bank model, the smaller plain circuit and the small residual GRU run the same questions in the same orders. The [scorer](secondask_scores.py) checks the original outputs, active piece counts, labels and exact answers. The original [register](LEDGER.md) specifies order, protection and erasure thresholds before scoring.

```powershell
& $py -B -m unittest test_secondask
foreach ($i in 1,2,3) {
  foreach ($phase in 'prior','after') {
    foreach ($f in 'briefbase','equalres','balladlarge') {
      & $py -I -B secondask.py $h $f $i bare $phase
    }
    & $py -I -B secondask.py $h balladlarge $i once $phase
  }
}
& $py -I -B secondask_scores.py
```

The initial unit test mistakenly instantiated GLINT, whose 64 rows retained all three test pieces. The intended REFRAIN network has 32. Correcting the test fixture restored the expected two surviving rows after 30 writes. Six tests passed before measurements. The actual language checkpoints were unchanged.

## Does moving the question help?

[First two trained 52M seeds](metrics/secondask_gates.csv) scored 23 and 24 jobs out of 24 for bare, and 24 and 21 for one read. Each count is identical whether the job came first or second. Both variants previously scored zero for all three seeds in either position. The new training clearly changes this answer. These first comparisons give no evidence for the predicted effect of changing the order. A correct occupation alone cannot qualify a visit.
