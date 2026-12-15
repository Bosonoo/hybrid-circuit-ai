# Recorded examples for the handoff

[Every filename, its scored outcome and the full example](index.csv)
· [Independent check](../../example_index.py) · [Study list](../../../RESULTS.md)

The index accounts for all 1,734 generated files ending in
`_examples.json` in the round two experiment archive. These are
sample responses or paths from the runs. The complete outcome
counts stay in the reports. A sample may include many replies.
Do not infer a rate from it. Cases include failures, malformed
words and exercises where the model had help.

There are 1,245 distinct example files after comparing JSON
values. Previously 402 of these were already public. The other
843 are in this directory. Both columns with paths in the index
start at the round2 directory. The first indicates the scored run
and the second shows exactly which saved example to read. The
digest is a 16-byte BLAKE2b over compact JSON with sorted keys.

Some unchanged components gave identical examples across many
studies. This is why a later run can have a different label on its
example file. The **entire** recorded object including every
position and reply must match to share a file. A shared example
does not imply all outcomes or model weights were identical.

## Where to begin

* [O1 ordered plans](../../results/O1/C1_first.json) and
  [O1R after rehearsal](../../results/O1R/C1_first.json).
  [Another set](../../results/O1R/O1Rf_C1_layout_examples.json)
  tests whether the same trouble returns.
* [Q1R conversation](../../results/Q1R/Q1R_C1_social_examples.json)
  and [J2R combining the skills](J2R/J2R_C1_both_examples.json).
* [Click a target](../../results/J2R/C1_first.json) and
  [K2 click and type](../../results/K2/C1_first.json).
* [Early speech](L1/L1_C1_examples.json) and
  [B1x picture examples](../../results/B1x/B1x_C1_pictures_examples.json).

Run `python -I -B example_index.py` from round2 for an offline
check. `--compare` also checks the original private archive. Both
were verified before publication. `--export` is for creating the
index and extra files from that archive, in a separate copy.
No model weights, personal chats, desktop captures or private
training source data are required to inspect these records.
