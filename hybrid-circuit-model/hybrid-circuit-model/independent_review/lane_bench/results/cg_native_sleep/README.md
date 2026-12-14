# CF2 · A correction after one or two nights

Run [CF1](../cg_native_facts/README.md) first. Both architectures start this
experiment from their corresponding fresh-practice snapshots. The earlier
D4 result in the repository started its GRU from longer fixed-pool practice.
That result is historical context, not the control used here.

Each seed has four independent synthetic owners. For each owner, the runner
restores the same post-CF1 weights and trains on the eight final values,
including three corrections, for 300 updates. Each question starts with an
empty state. There are 64 familiar-form answers per seed and 24 answers about
corrections. A sixth question form is held out from rehearsal. The first
owner is also scored after separate 100- and 600-update runs.

Owners 0 and 1 return for a second night. Four of their eight facts change.
One arm rehearses the four changes. The other rewinds to the identical
night-one weights and rehearses all eight current values within the same
number of examples and updates. Each second-night arm has 16 opportunities
per seed to name a changed value and 16 to retain an untouched one.

The training material contains the correct final answers. This measures
whether the circuit can learn from labelled rehearsal. It does not measure
whether it can extract an accurate list from its own conversation. The
first-night old-skill checks compare with CF1 immediately before sleep.

Use the original registration in `../../pass_marks_cg_native_sleep.txt`.
Each run saves aggregate scores only. The trainer keeps its resumable state
and first-night model snapshots outside the repository.

The training machine ran Python 3.11.14. The first laptop check with
Python 3.13.14 found a one-unit difference in the last binary place of
two H seed 1 old-skill means. The digest and offline checker now add the
four owner values explicitly in order, reproducing the saved results
exactly on both machines. The saved JSON, training and decision thresholds
are unchanged.
