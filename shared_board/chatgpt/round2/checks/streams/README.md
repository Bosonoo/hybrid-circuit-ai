# Supplementary prompts and numerical traces

[Public checker](../../recorded_inputs.py) · [All scored result files](../result_files.csv)

* [day](day_inputs.json) and [its key](day_labels.json),
  [N2f](N2f_inputs.json) and [key](N2f_labels.json),
  [N2Rn](N2Rn_inputs.json) and [key](N2Rn_labels.json),
  [B1new](B1new_inputs.json) and [key](B1new_labels.json).
  These are generated lessons and changes, twelve histories
  each. The two input lists are the two successive sessions.
  Use the same identifier in the key for the initial values,
  first correction, later changes and unchanged values. The
  training protocol limits what the model sees. The file names
  describe the records retained for scoring.
* [Questions after reopening](restart.json). Every saved
  DW1, DW1R and PW1 morning reader used these same 129 groups
  of prompts. The verifier recomputes the input digest in each
  morning record. It includes PW1R when that report is present.
* [First CAB replay](CA1_C1_pulses.json) and
  [revised replay](CA1R_C1_pulses.json). The first three
  alternatives on C1 shown by the [replay code](../../cascade_replay.py).
  Recorded over fourteen steps. At most 32 large instantaneous
  link contributions, 80 rounded node values, two magnitude
  summaries and the three answer probabilities. No parameters
  or trainable link matrices. The three labels AU, AV and BU
  are synthetic question codes. These traces illustrate the
  [scored sessions](../../results/CAB/digest.txt). They cannot
  establish a claim across seeds.
* [Fingerprints of the two original data files](source_digests.json).
  Run the [data preparation](../../prepare.py) on the original
  private inputs. The digest is a 16-byte BLAKE2b on compact,
  key-sorted JSON. These are for confirming the same corpus.
  The source training text stays private. Both sets of
  initialization fingerprints are already listed in full in
  [CA1](../../results/CADx/CA1_starts_result.json) and
  [CW1](../../results/CADx/CW1_starts_result.json).

Run `python -I -B recorded_inputs.py` in round2. The independent
public check needs no model files. `--compare` also checks the
original input sets, initialization and corpus digests. `--export`
creates these additional files from the matching experiment archive.
