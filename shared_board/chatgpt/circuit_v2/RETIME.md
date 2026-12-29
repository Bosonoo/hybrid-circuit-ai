# RETIME • When does an old association influence a new instruction?

## Stage A • plan before the paired recount

This is a retrospective development test on the existing [COXSWAIN](COXSWAIN.md) exam. Keep all earlier results and gates. Test Direct, the command component used by [PILOTHOUSE](PILOTHOUSE.md). Include all three COXSWAIN starts. The questions and lessons predate this test. This stage needs only standard Python, the synthetic generator and anonymous tables. No fitting, model load, new model output, private text, device control, external data or paid work.

For each start and each of the six panel and route-length combinations, match all 48 cases on the same full generated case, then match each of the four unchanged requests by slot. Validate the complete deck, each prefix digest, case, command, score identities and the per-start public item and query hashes. Verify the original exam against its fresh-process reverse replay where the local receipts are available. Recount independently in reverse case order. Publish only anonymous aggregates and hashes. Treat 1,152 request comparisons per contrast as repeated observations of 288 cases. Four questions about one route are dependent. The experiment also repeats speakers, routes, wording and question forms.

Contrast the route in isolation with the same route preceded by the unrelated two-line account, then with the same route followed by that account. The primary comparison keeps the same lines and exchanges the order of these two blocks, from unrelated account first to unrelated account last. Both are already part of the original exam. No answer is supplied to the model. Comparisons across block orders include different deposits, which can alter the old associations themselves.

In `fairlead_run.anticipate`, the pre-contact bank enters `fairlead_cell.Decide` through one clipped familiarity value per word. It enters `local` and `kind` along with the current message. The later explicit site bonus cannot change that command. The full line and the same batched neighbouring questions are available in each condition. This isolates the historical input to the **command** on a fixed prompt. It does not isolate why that input changed. The site choice uses both routes. The retrieved spelling additionally reads the changed bank. The direct-language writer, RIVET, output mixing, actuators and actual delivered responses are outside this calculation.

Predeclare the following measurements.

* Primary outcome is a change in the four-way command on the same positive request. Count changes to and from the requested command separately, including changes between two wrong commands. Also compare marker correctness, subject correctness, command margin changes in millionths, qualified internal answers and the opposite spellings. Count cases where both opposing requests succeed, in either clause order separately, and all four together.
* Split qualified internal repairs and losses into changes of command, unchanged command with different subject correctness, and unchanged command with unchanged subject correctness. Also count changed examiner-read success and changed answer success when the command and subject stay right. A correct top site can hide a different distribution over sites. The examiner read is diagnostic only.
* Count changes on the withdrawal, unknown and old-task commands. Keep quiet and empty-read outcomes distinct from an explicit quiet command. Opening restraint and whole histories have different requirements across conditions. Do not turn the latter into a comparison of like visits.
* A command flip proves sensitivity on that tested contrast. No flips leaves open continuous changes in margin or evidence. More repairs than losses in an internal measure alone never promotes a change. A timing claim requires a later controlled intervention at identical pre-message states, with fixed deposits, unchanged lookup, separate early feature and site effects, a sham and actual unassisted output. A cut is not a delay.

Limit Stage A to one low-priority CPU thread, under 100 MiB process memory, under one MiB of new code, documentation and count tables combined, and five minutes per recount. No checkpoint or exam writes. Keep the existing 17 GiB floor for live model trials. Record elapsed time separately from the original model cost.

## Stage A • sensitivity of existing command decisions

The pre-count plan above had SHA-256 `0f926efed175f7a0c06bf69bfface3d4014601578b74b2d0a0db37f736a66d4a` as a standalone LF file. [Recount](retime_counts.py) and [counts](metrics/retime_summary_001.csv). Every block exchange changed all 288 recorded bank identities on each start. Here a qualified answer means the correct first or last command, depth and spelling on the internal branch. It need not emerge as speech.

| Contrast | Start | Changed winning command / 1,152 | Changed top-two gap / 1,152 | Qualified before → after | Fixed / spoiled | Empty or quiet on missing queries / 288 |
|---|---:|---:|---:|---:|---:|---:|
| Unrelated first → unrelated last | 1 | 2 | 1,143 | 865 → 863 | 0 / 2 | 267 → 267 |
| Same | 2 | 5 | 1,144 | 699 → 697 | 2 / 4 | 257 → 261 |
| Same | 3 | 9 | 1,151 | 814 → 813 | 4 / 5 | 231 → 230 |
| Route alone → unrelated last | 1 | 29 | 1,138 | 846 → 863 | 21 / 4 | 287 → 267 |
| Same | 2 | 11 | 1,144 | 699 → 697 | 4 / 6 | 283 → 261 |
| Same | 3 | 45 | 1,152 | 805 → 813 | 31 / 23 | 284 → 230 |

The margin changes use the recorded millionths of a log-probability gap. The order swap hardly changed the winning command. On positive requests the qualifying triple changed only 17 times across 3,456 repeated contrasts. On every positive the examiner could still read the requested spelling at the requested depth. The top subject was wrong just once across all three starts in the unrelated-last condition. The [six panel breakdowns](metrics/retime_orders_001.csv) include the route-alone → unrelated-first control.

### Exploratory follow-up • does a spurious read reach the writer?

After seeing the missing-query effect I checked the synthetic words and split the additional failures by command. Of 20 / 25 / 56 newly nonempty cases when adding the account last, 19 / 24 / 52 kept exactly the same command. Five further cases changed only first versus last. Both require a positive quality score on the first read. [The original decision rule](archway_cell.py) therefore switched that test from fail to pass in 100 of 101 newly nonempty cases. One more changed from explicit quiet to a route. The full-bank read, selected address and first quality can change together. This does not establish which operation produced the error.

For the speech comparison, take all overlapping [PILOTHOUSE](PILOTHOUSE.md) Joint route records at the first two starts. Compare matched prompts and opening digests, not just row numbers. Check command, depth, internal spelling, absent-subject location, first proposals, output and restraint separately. Tabulate disagreements. These are separate archived runs of the related components, with different batching, additional state and earlier autonomous speech. Only attribute an actual line to PILOTHOUSE. Do not assume identical numerical state from a matched prompt. Compare a missing subject to an otherwise identical positive when the wording supports an exact replacement. Include every missing case in the unconditional denominator.

### Observed speech

The [missing-query recount](metrics/retime_absent_001.csv) found an exact positive wording twin for every missing question by changing only the subject. The missing word appeared in neither history block. Both checks use alphabetic runs and case folding. In the [Joint speech subset](metrics/retime_speech_001.csv), the subject site was correct on all 24 known twins per start, falling to 14 and 9 on the missing twins. The visible name still has a position even when it has no stored answer.

| Test in 24 repeated mixed histories | Start 1 | Start 2 |
|---|---:|---:|
| Correct internal spellings on positive requests / 96 | 74 | 70 |
| Exact free answers / 96 | 34 | 34 |
| Internal successes lost before exact speech | 40 | 36 |
| Positive exact answers without an internal success | 0 | 0 |
| Quiet withdrawals / 24 | 24 | 24 |
| Missing subjects with positive lookup depth / 24 | 1 | 6 |
| Replies to those positive-depth lookups | 1 | 6 |
| Further replies with zero depth | 0 | 4 |

All 192 positive commands, depths and internal spelling indicators agreed across the two archives. The four commands for the same route share one opening. These are direct synthetic text trials. On the missing subjects all 48 commands agreed. **One lookup differed**. Start 1, mixed record 19 returned no COXSWAIN value, but the integrated writer concentrated on the third word in place of the missing fifth word, passed its first read and spoke. Do not substitute a COXSWAIN absence for a PILOTHOUSE outcome. The recordings do not identify why the boundary changed.

Of the seven accepted missing lookups, five had the wrong top site and two the right site. On four more start-2 cases (records 8 to 11), an explicit quiet decision still produced a first proposal and a delivered reply through branch 0. All seven accepted lookups spoke, although only six used the first spelling relay at branch 7. These [matched rows](metrics/retime_branches_001.csv) record the two decisions and the sender's choice separately. A read-selection fix alone could miss a failure after an appropriate decision. Three-start replication for speech is unavailable. No intervention, release or safety gain follows from this recount.

### Reproduction

Run each line from the study folder in an isolated Python process. The test covers the plan hash, matched forms, rejection of a modified receipt, every count and the reverse recount. The first two scripts can additionally verify the original compact synthetic exam and reverse proofs with `--home HOME`. No external data or checkpoint is needed for the public recount.

    python -I -B retime_counts.py
    python -I -B retime_speech.py
    python -I -B test_retime.py -v

The public tables are checked by default. On a fresh reconstruction only, append `--write` to each recount to create missing RETIME tables. The original verification used 3.8 seconds and about 44 MiB for the order contrasts, 5.3 seconds and about 58 MiB for the speech check including original proof reads. These are analysis costs. No new model training or simulation was involved.
