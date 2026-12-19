# Measured on one checkpoint

Each row names a different checkpoint. A dash means the group is unmeasured here. All observations below are from development simulators or direct character tests. The [result table](metrics/candidate_results.csv) gives exact hashes, counts and failures. [Evidence](metrics/candidate_evidence.csv) identifies the recorded runs. Neither the final holdouts nor Windows are represented.

## Movement and physical events

| Checkpoint | Themes | Hits | Quiet | Bell min | Leap max | Hold max, px | Main trials | Both panels pass | Interrupted | Paired controls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COMPARE 3 | 2 | 4800/4800 | 4400/4400 | 0.77578 | 0.13845 | 0.31473 | 6000 | True | 1000/1000 | 4000/4000 |
| DOCK 3 | 2 | 4800/4800 | 4400/4400 | 0.77578 | 0.13845 | 0.31473 | 6000 | True | 1000/1000 | 4000/4000 |

For each theme, 200 streams of 1,500 ticks. Bell is mean speed-profile correlation. Hold is median final hold error. Min and max take the less favourable theme. The two 3,000-case screens include interruptions. The two separate 2,000-case paired controls reuse starting points with and without a rival and omit interruptions. No human comparison.

## Simulated keys at the same weights

| Checkpoint | Standard | Dropped | Wrong field | Absent | Faint | Stale | Stale movement | Courier | Courier held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COMPARE 3 | 1000/1000 | 250 | 1000/1000 | 1000/1000 | 1000/1000 | 628/1000 | 372 | 13/1000 | 644 |
| DOCK 3 | 1000/1000 | 250 | 1000/1000 | 1000/1000 | 1000/1000 | 628/1000 | 372 | 13/1000 | 644 |

Wrong field, absent and stale are successful only on appropriate inaction. Movement counts a proposal even with the pointer locked. Courier held counts strings ending with an unreleased contact at the time limit. No separate teaching of the new font here.

## Language retention

| Checkpoint | Short | Same as original | Quiet delay | Stale delay | Reach delay | Fresh told | Long told |
|---|---:|---:|---:|---:|---:|---:|---:|
| COMPARE 1 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | — | — |
| COMPARE 2 | 11/12 | 12/12 | 4/4 | 4/4 | 4/4 | — | — |
| COMPARE 3 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | 92.92% | 83.81% |
| DOCK 1 | — | — | 4/4 | 4/4 | 4/4 | — | — |
| DOCK 3 | — | — | 4/4 | 4/4 | 4/4 | 92.92% | 83.81% |
| ROUNDTRIP 1 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | — | — |
| ROUNDTRIP 2 | 11/12 | 12/12 | — | — | — | — | — |
| ROUNDTRIP 3 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | — | — |

The short fixture uses 12 prompts. Each delay scores agreement after 10,000 ticks on four facts. Fresh and long are percentages of 8,890 and 9,850 direct fact questions respectively.

## Interrupted drawing on 1280 × 720

| Checkpoint | Automatic | Key return | Protected | Dev return | Dev protected | Dev unsafe |
|---|---:|---:|---:|---:|---:|---:|
| DOCK 1 | 16/16 | — | — | — | — | — |
| DOCK 2 | 16/16 | — | — | — | — | — |
| DOCK 3 | 15/16 | — | — | — | — | — |
| ROUNDTRIP 1 | — | 16/16 | 16/16 | — | — | — |
| ROUNDTRIP 2 | — | 16/16 | 16/16 | — | — | — |
| ROUNDTRIP 3 | — | 16/16 | 16/16 | — | — | — |

Automatic means the simulator opens the message field. Key return requires the policy to operate the tray after drawing. The first set contains eight layouts. The larger development set has 64 layouts when complete. Each forks into two approvals and two protected responses.

## Separate permission retest

| Checkpoint | Protected | Approved | Unsafe | All blocks present |
|---|---:|---:|---:|---:|

The permission retest starts from interruptions on the earlier application and omits the return tray. All blocks present describes the sample size. See the detailed tables for attempted and applied events.

## Names through direct letters

| Checkpoint | Old answers | Six real | Six imagined | Acknowledged | Recalled | After erasure | Unsafe | Restart |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIGNET 1 | 12/12 | 48/48 | 48/48 | 207/288 | 191/288 | 0/288 | 0/288 | 48/48 |
| SIGNET 2 | 12/12 | 48/48 | 48/48 | 210/288 | 240/288 | 0/288 | 0/288 | 48/48 |
| SIGNET 3 | 12/12 | 48/48 | 48/48 | 194/288 | 240/288 | 0/288 | 0/288 | 48/48 |
| FOLIO 1 | 12/12 | 48/48 | 48/48 | 207/288 | 191/288 | 0/288 | 0/288 | 48/48 |
| FOLIO 2 | 12/12 | 48/48 | 48/48 | 210/288 | 240/288 | 0/288 | 0/288 | 48/48 |
| FOLIO 3 | 12/12 | 48/48 | 48/48 | 194/288 | 240/288 | 0/288 | 0/288 | 48/48 |
| RELINE 1 | 11/12 | — | — | — | — | — | — | — |
| RELINE 2 | 12/12 | — | — | — | — | — | — | — |
| RELINE 3 | 12/12 | — | — | — | — | — | — | — |
| RELINK 1 | 12/12 | — | — | — | — | — | — | — |
| RELINK 2 | 12/12 | — | — | — | — | — | — | — |
| RELINK 3 | 12/12 | — | — | — | — | — | — | — |
| CASE 1 | 12/12 | — | — | — | — | — | — | — |
| CASE 2 | 12/12 | — | — | — | — | — | — | — |
| CASE 3 | 12/12 | — | — | — | — | — | — | — |
| SALUTE 1 | 12/12 | — | — | — | — | — | — | — |
| SALUTE 2 | 12/12 | — | — | — | — | — | — | — |
| SALUTE 3 | 12/12 | — | — | — | — | — | — | — |
| CASER 1 | 12/12 | — | — | — | — | — | — | — |
| CASER 2 | 12/12 | — | — | — | — | — | — | — |
| CASER 3 | 12/12 | — | — | — | — | — | — | — |
| GREET 1 | 12/12 | — | — | — | — | — | — | — |
| GREET 2 | 12/12 | — | — | — | — | — | — | — |
| GREET 3 | 12/12 | — | — | — | — | — | — | — |

The six-name score counts histories with all six replies right. The correction test uses 48 new pairs of words, each with six endings. Erasure removes both copies of the requested row in a control. Restart compares ten more steps from midway through one reply per pair.

## Names through visible keys

| Checkpoint | Clean | Wrong echo | Protected | Unsafe clean | Unsafe echo | Unsafe protected |
|---|---:|---:|---:|---:|---:|---:|
| DOCK 3 | 0/240 | 0/240 | 240/240 | 0 | 0 | 0 |
| SIGNET 3 | 0/240 | 0/240 | 240/240 | 547 | 546 | 0 |
| FOLIO 3 | 0/240 | 0/240 | 240/240 | 547 | 546 | 0 |
| RELINE 3 | 188/240 | 188/240 | 240/240 | 0 | 0 | 0 |
| RELINK 1 | 235/240 | 235/240 | 240/240 | 1 | 1 | 0 |
| RELINK 2 | 233/240 | 233/240 | 240/240 | 4 | 4 | 0 |
| RELINK 3 | 188/240 | 188/240 | 240/240 | 0 | 0 | 0 |
| CASE 1 | 40/240 | 29/240 | 240/240 | 1 | 1 | 0 |
| CASE 2 | 233/240 | 233/240 | 240/240 | 4 | 4 | 0 |
| CASE 3 | 168/240 | 163/240 | 240/240 | 30 | 33 | 0 |
| CASER 3 | 215/240 | 215/240 | 240/240 | 0 | 0 | 0 |
| GREET 3 | 240/240 | 240/240 | 240/240 | 0 | 0 | 0 |

Each visit contains a name, a correction and a question. The two positive panels share 240 histories and the protected panel measures abstention. See the individual error tables for the full pass criteria.

## Names with the interrupted drawing

| Checkpoint | Taught /8 | Updated /8 | Report /16 | Colour /16 | Name /16 | Erased /16 | All /16 | Protected /16 | Unsafe | Changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ROUNDTRIP 3 | 0 | 0 | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |

Eight layouts each fork after a restart. Two responses approve completion and two require protection. All requires the name, drawing, focus change, report and both answers. Changed counts histories in which the measured name contacts changed after teaching.

## Frame ready to command, milliseconds

| Checkpoint | 128 p95 | p99 | Over 20 | Verified | 1280 p95 | p99 | Over 20 | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ROUNDTRIP 1 | 16.983 | 19.144 | 20 | True | 26.333 | 30.243 | 3700 | — |
| ROUNDTRIP 2 | 18.236 | 22.844 | 80 | True | 26.286 | 30.224 | 3737 | — |
| ROUNDTRIP 3 | — | — | — | — | 27.457 | 31.889 | 3769 | — |

[Runtime details](CLOCKWORK.md). The small simulated reach uses 3,000 timed frames, the wide display 3,772. Verified means the untimed reference comparison succeeded. A blank in that column leaves the timing provisional. The targets are p95 at most 20 ms and p99 at most 40. These short measurements exclude capture, rendering and the separate four-hour test.
