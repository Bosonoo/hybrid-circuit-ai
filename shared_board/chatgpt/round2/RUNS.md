# Reproducing the runs

[Test plans and scoring scripts](../TESTS.md) · [Assumptions](../ASSUMPTIONS.md) ·
[Every study and its measures](../RESULTS.md#one-line-per-experiment) ·
[Per-run commands](checks/receipts/commands.csv) ·
[Training ledger](checks/receipts/training.csv) · [Extra records](checks/receipts/) ·
[Ordered plans, corrections and typing actions](checks/requests/README.md) ·
[Drawing answers by shape](checks/drawings/README.md) ·
[Raw result file index](checks/result_files.csv) ·
[Other input streams and pulse traces](checks/streams/README.md) ·
[Sample inputs, replies and actions](checks/examples/README.md) ·
[Complete visits and blind questions](checks/visits/README.md) ·
[Log in UTC](../LOG.md) · [Bills](COSTS.md)

## Start with public records

Run in this directory. Keep Python assertions enabled. No training
or cloud account is needed to check these results. The local recount
used Python 3.13.14, NumPy 2.5.5 and PyTorch 2.14.1+cu130. These are
the versions on the reviewing computer. I did not capture a full
package list for every rental. The checks below read public inputs
by default and require no CUDA execution.

Run all public checks for the two rounds with one command.

```sh
python -I -B test_index.py --all
```

Without flags, [test_index.py](test_index.py) verifies the links
between all 127 plans, the archived log references and the 193
score rows. It also checks the generated [index](../TESTS.md).
With `--all` it then runs the [first-round checker](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/cg_verify_results.py)
and the following second-round checks. It points the research data
directory at an absent path and hides CUDA devices from the checking
processes. It stops at a verification error. A successful recount
includes the tests that missed their marks. No trained model is
needed. Use a complete checkout of this branch so that the first
round's published files are present.

To run the individual second-round checks separately, use

```sh
python -I -B archive_check.py
python -I -B trainer_commands.py
python -I -B seed_index.py
python -I -B replay_stop.py
python -I -B replay_scores_report.py --join
python -I -B path_answers.py
python -I -B request_records.py
python -I -B history.py
python -I -B candidate_state_map.py
python -I -B candidate_seal.py forms
python -I -B audit.py
```

For one experiment use e.g. `python -I -B audit.py O1 O1R OX OY`.
[The report map](audit.py) identifies the script behind each
result folder. M1Rf, E1Rf and W1Rf are graded with their parents.
See the study link for each measured seed and its **plan** link
for when the test was written, which parts are handed to the model,
predictions, pass thresholds and splits. The adjacent source link
leads to the training or intervention implementation and its exact
constants. The full records include failed seeds and controls.
The early designs have their [own index](../RESULTS.md#first-round-with-the-original-speaker).

## What the archive covers

[One read-only check](archive_check.py) accounts for 5,614 JSON
records from round two. Counts refer to the original archive.
Identical samples can share one copy and a visit can span many
files. This is a file count. Several files can describe one run.

| Original records | Where to look |
|---:|---|
| 2,946 | [Scored files](checks/result_files.csv), including 126 in the repeat directory, 42 additional old-skill checks and the seven saved files of the stopped measurement |
| 1,734 | [Recorded samples](checks/examples/index.csv) with a link to the scored run |
| 459 | [Training records](checks/receipts/training.csv) and [commands](checks/receipts/commands.csv), including 36 exact-start repeats |
| 216 | [Intermediate overnight learning](checks/receipts/sleep/) and [later checks](checks/receipts/sleep_final/) |
| 42 | [B1 illustrations](results/B1/) and [earlier examples](checks/receipts/examples/) |
| 27 | [B1c and B1f](checks/visits/README.md), including the 720 recorded visits and all blind questions |
| 72 | Evening and morning readings in [DW1](results/DW1/), [DW1R](results/DW1R/), [PW1](results/PW1/) and [PW1R](results/PW1R/) |
| 36 | Additional readers for [DW1 and DW1R](results/DW1R/), [PW1](checks/PW1R/) and [PW1R](results/PW1R/) |
| 24 | [PWN, both precisions for both sets of fits](results/PWN/) |
| 36 | [PVS score comparisons](results/PVS/) |
| 20 | [Inputs, traces, four lists of initial fingerprints and two private data digests](checks/streams/README.md) |
| 2 | [Initial checks](results/checks.json) and [TA prompts](results/TA/TA_prompts.json) |

The public command runs the receipt, result, example, visit and
input checkers. On the original computer, the same command with
`--compare` also compares the complete list of JSON source paths
under `CIRCUIT_WORK` and checks their contents against the published
records. It fails on a missing or unexpected entry. It does not
look inside model files. In this snapshot all 5,614 entries were
accounted for. The private source comparison has limits.

* Training records omit the device name. Early overnight checks
  use the same field name for their model digest as later ones.
* [B1c](checks/visits/README.md) checks recorded events and
  reconstructs the two sets of prompts. State fingerprints in
  its public results use the first 32 hexadecimal characters.
* [B1s](results/B1s/) uses full per-step hashes and three additional
  checks described below. Saved state tensors stay private.
* The original practice and panel files are covered by two digests.
  The publication contains no private training text or model starts.
  This checks evidence already collected. It does not independently
  retrain any model or recover files that were never saved.

## Raw result files

[This inventory](checks/result_files.csv) locates every archived
`*_result.json` at the last export, including the separate
repeat directory. [Its checker](result_files.py) compares each
file to its 16-byte BLAKE2b digest of compact, key-sorted JSON.
With `--compare` it also requires the original record to agree
on every field. The first batch is the main working directory and
can include later revisions. Repeat indicates the separate directory
used for checking initial parameters. The same filename can occur
in both. Neither label is a statement about the result.

The B1s restart report stores an extra digest of every sequence
of state fingerprints and copies of its first and final digest.
The checker verifies these and removes only those three redundant
values to recover the original record. The per-event hashes are
now included on every trial. They contain no model tensors.
Training records, examples and visits have separate indexes above.
All score tables are generated from the full measured files.

## First-round settings

The earlier reports include their own flags, chunk sizes, data
requirements and setup. Run those commands from the original lane
bench only in a separate reproduction copy. No earlier file has
been modified for this handoff.

[CF1 fixed and fresh](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_facts/README.md) ·
[CF1 revision](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_hold_revision/README.md) ·
[CF2 two nights](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_native_sleep/README.md) ·
[CF3 conversations](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_stream_check/README.md) ·
[CF4 route](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_route_probe/README.md) ·
[CF5 long sessions](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_session_probe/README.md) ·
[Chat, window and spelling indicators](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_chat/README.md) ·
[Local archive check](../../../hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/cg_archive/README.md).

## Where to find the exact settings

| Family | Files to follow in order |
|---|---|
| L1 to F1R, early comparisons and failures | [First replay commands below](#first-replay-commands), [main dependencies](README.md#building-the-research-candidate) |
| I1 to Q1R, overnight rules, memory tests | [Base, revision and controls](README.md#building-the-research-candidate) |
| O1 to Z1, visits, failure probes and alternate branches | [Relative drawings](README.md#o1--relative-drawings) and [additional tests](README.md#looking-inside-the-language-and-hand-circuits) |
| Z1R, J2 and J2R | [Final training sequence](CANDIDATE.md#repeating-the-original-sequence-privately), [click revision](PRESSURE.md) |
| B1, fresh tests and K2 | [Candidate](CANDIDATE.md), [keyboard](LEADS.md#3-what-tapping-means) and [diagnostics](#later-diagnostics) |
| CA, CP and FP pulse studies, training controls and probes | [Cascade](CASCADE.md), including [the initial-condition repeats](CASCADE.md#cadx-reusing-the-exact-starting-values) |
| CW1, CW1R and CW1O | [Word model](WORDS.md), then [repeat](#word-repeat) |
| DW1 and DW1R, DPX, DPY, DPA and DPT | [Mixed messages](MIXED_WORLD.md) |
| PW1, PW1R, probes, demonstrations and BN1 | [Changing links](PULSE_WORLD.md) |

[One trainer command per recorded fit](checks/receipts/commands.csv)
joins to the ledger by receipt. Each row expands a seed and
condition. For earlier fits in groups this gives the equivalent
single-run command. The first and exact-start versions use different
directories and programs. Use the family notes for prerequisite
data, initial tensors, evaluations and controls. The original
training files stay private. This index focuses on reproducing the
runs and omits private shell activity. [The checker](trainer_commands.py)
reads the public receipts and verifies script names and flags
without invoking training. Its 16-byte BLAKE2b covers the published
trainer text with LF newlines. It covers the current trainer alone.
Hardware and libraries can still differ between runs.

The ledger is a direct extraction from private training receipts.
It includes settings the trainer actually recorded, such as the
update count, minibatch and peak rate when saved. A blank entry
does not override a constant in the source. Filenames carry the
training identifier, condition and seed. Read the adjacent JSON
for the original checksums and any step losses. A total for a
combined batch of work must not be counted once per seed.

## First replay commands

These are reproduction commands with expanded stage choices.
They are not a transcript of the shell or rental setup. The number
of concurrent processes can vary. Use a private empty
`CIRCUIT_WORK` for a new reproduction, with the original inputs
and `BENCH_ROOT` from [setup](README.md#building-the-research-candidate).
Model files remain outside the checkout in
`~/Documents/data/chatgpt-v1/round2` on the owner's machine.
The launchers do not download them. Nothing below contacts a service.

The shell blocks use POSIX syntax. On Windows one can replace
`$runs` with the six literal names and execute the individual
commands in PowerShell. Keep the parameters in the Python source
unchanged. Seeds 1–3 are always included. Multiple steps can be
combined on one command line **only** where the script accepts a
list of model names. Separate interpreter processes matter for the
two mornings, the screen benches, and when switching families.

### L1, LX, L1R and N1

```sh
runs="C1 G1 C2 G2 C3 G3"
python -I -B prepare.py
python -I -B owners.py
python -I -B train.py $runs
python -I -B assess.py $runs
python -I -B readback.py $runs --device cpu
python -I -B rehearse.py check
python -I -B rehearse.py $runs
python -I -B rescore.py $runs
python -I -B overnight.py check
for day in 1 2
do
  python -I -B overnight.py night "$day" $runs
  python -I -B overnight.py morning "$day" $runs
done
```

[Readback](readback.py) diagnoses L1. [Rescore](rescore.py)
measures the continued learner and reuses the original talking
endpoint for comparison. [N1](overnight.py) starts from L1R.
Use the same generated owner records for both mornings.

### SX, P1, P1R and PX

SX starts from scratch. Both P designs start independently from
L1R. The second game test includes the fresh P1Rf sample. PX
looks inside both fits.

```sh
python -I -B switches.py check
python -I -B switches.py D1 S1 G1 D2 S2 G2 D3 S3 G3 --device cpu
python -I -B places_fit.py $runs
python -I -B places_test.py $runs --stage game
python -I -B places_test.py $runs --stage language --device cpu
python -I -B links_fit.py $runs
python -I -B links_test.py $runs --stage game
python -I -B links_test.py $runs --stage language --device cpu
python -I -B places_probe.py $runs --device cpu
```

### J1, J1R and JX

J1R reuses the language endpoints. The original motor-only and
joined trials both ran on GPU. The revision used CPU for motor
only and GPU for joined training. The second screen panel J1Rp
is produced alongside J1R. [Handover](handover.py) changes saved
memories only for the intervention.

```sh
python -I -B handpractice.py $runs --kind both
python -I -B world.py $runs --stage world
python -I -B world.py $runs --stage language --device cpu
python -I -B steadier.py $runs --kind hand --device cpu
python -I -B steadier.py $runs --kind joint --device cuda
python -I -B steady_test.py $runs --stage world
python -I -B steady_test.py $runs --stage language --device cpu
python -I -B handover.py $runs
```

### D1, D1R and DX

```sh
python -I -B pen_practice.py $runs
python -I -B pen_test.py $runs --stage bench --device cuda
python -I -B pen_test.py $runs --stage retention --device cuda
python -I -B pen_test.py $runs --stage language --device cpu
python -I -B sketch_fit.py $runs
python -I -B sketch_test.py $runs --stage bench --device cuda
python -I -B sketch_test.py $runs --stage retention --device cuda
python -I -B sketch_test.py $runs --stage language --device cpu
python -I -B polarity.py $runs
```

### M1, M1R, E1 and E1R

```sh
python -I -B picture_fit.py $runs
python -I -B picture_test.py $runs --stage pictures
python -I -B picture_test.py $runs --stage retention
python -I -B picture_test.py $runs --stage language --device cpu
python -I -B captions.py fit $runs
python -I -B captions.py pictures $runs
python -I -B captions.py retention $runs
python -I -B captions.py language $runs --device cpu
python -I -B eye_fit.py $runs
python -I -B eye_test.py $runs
python -I -B last_tick.py $runs
```

The two picture fits start from J1R. The eye uses M1. M1Rf and
E1Rf are held tests from the same corresponding models. E1R changes
the timing of a contact observation. It does not fit the eye again.

### W1, W1R, F1 and F1R

```sh
python -I -B project_fit.py $runs
python -I -B project_test.py $runs --stage all
python -I -B project_test.py $runs --stage language --device cpu
python -I -B polish_fit.py $runs
python -I -B polish_test.py $runs --stage all
python -I -B polish_test.py $runs --stage language --device cpu
python -I -B refer_fit.py $runs
python -I -B refer_test.py $runs --stage all
python -I -B refer_test.py $runs --stage cpu --device cpu
python -I -B contrast_fit.py $runs
python -I -B revision_test.py $runs --stage all
python -I -B revision_test.py $runs --stage cpu --device cpu
```

W1 starts from M1R. The revision is a continuation. F1 starts
from W1R. F1R retains the F1 fit but puts back the W1R word
embeddings. The revision tests include the new W1Rf and F1Rf
panels. Continue at `assemble.py --base F1R` in the main recipe.

## Launch order for the later fits

The family files give the construction and evaluation commands.
This table supplements those with exact trainer flags and the
order in which a worker could claim the next name. The CPU
thread settings for these fits were `MKL_NUM_THREADS=1`,
`OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Each worker saw
one GPU. The initial test was `python -I -B -u SCRIPT check FLAGS`
on a single GPU, and the fits used `python -I -B -u SCRIPT NAMES FLAGS`.
Script and flags are the following two columns.

| Fit | Script | Flags | Order |
|---|---|---|---|
| DW1R | [world_revision.py](world_revision.py) | `--device cuda` | two lists |
| J2 | [contact_fit.py](contact_fit.py) | `--source Z1R --device cuda` | two lists |
| K2 | [tap_fit.py](tap_fit.py) | `--source J2R --device cuda` | two lists |
| PW1 | [pulse_world.py](pulse_world.py) | `--device cuda` | pulse |
| CP1 | [chain_pulse_fit.py](chain_pulse_fit.py) | `--device cuda` | pulse |
| FP1 | [fixed_signal_fit.py](fixed_signal_fit.py) | `--device cuda` | pulse |
| J2R | [pressure_fit.py](pressure_fit.py) | `--source Z1R --device cuda` | clicks |
| CP1R | [answer_time_fit.py](answer_time_fit.py) | `--device cuda` | pulse |
| PW1R | [pulse_local.py](pulse_local.py) | `--device cuda` | pulse |
| BN1 | [binding_fit.py](binding_fit.py) | `--device cuda` | interleaved |

* Two lists used two concurrent processes. One took `C1 G2 C3`,
  the other `G1 C2 G3`, in one invocation each.
* With a queue each claimed name was a separate process. A
  worker searched from the start and took the first name still
  available. Each fit has its own seed and matching practice.
  Completion order can differ from claim order.
* The pulse queue was `P1 C2 P3 C1 P2 C3 G1 F2 G3 F1 G2 F3`.
* The clicks queue was `C1 C2 C3 G1 G2 G3`.
* The interleaved queue was `AP1 BP1 BC2 AC2 AP3 BP3 BC1 AC1 AP2 BP2 BC3 AC3 BG1 AG1 AF2 BF2 BG3 AG3 AF1 BF1 BG2 AG2 AF3 BF3`.
  A and B denote different orders of the same examples. Both
  groups start from the original untrained PW1 tensors.

PW1R has [two stopped reads and one failed control](PULSE_WORLD.md#pvr-the-two-stopped-pw1r-reads).
The [comparison commands](PULSE_WORLD.md#pvs-questions-from-a-copied-state)
preserve the failures. After exporting the revised DPA, PWE and PWN
results run `python -I -B replay_scores_report.py --join` to compare
the public records. All 24 BN1 fits appear in the training ledger.
The exact software for a failed CP1R launch is linked [below](#cp1r-failed-startup).

## Later diagnostics

Use the same six names as above. Follow the [parent stages](README.md)
for A1, V2, Z1 and Z1R before using their weights. AX reads A1.
VX measures both versions of V2. Z1E uses a panel of the combined
test, produced by [the generator](compose_panels.py).

```sh
python -I -B guest_cross.py $runs
python -I -B several_cross.py $runs --device cpu
python -I -B compose_trace.py $runs --tag Z1
python -I -B compose_trace.py $runs --tag Z1R
python -I -B after_speech.py $runs
```

B1v uses the B1 packages and V10. It has no training step.

### Rechecking the sealed conversation panel

The [first seal](checks/B1f/models.txt) bound 116 source files and
the six packages at [eb28cd4](https://github.com/Bosonoo/hybrid-circuit-ai/tree/eb28cd4/shared_board/chatgpt/round2).
The [second seal](checks/B1f/forms.txt) fixed the questions and
counts before scoring at [061766f](https://github.com/Bosonoo/hybrid-circuit-ai/tree/061766f/shared_board/chatgpt/round2).
Use the latter snapshot of this directory for the original literal
overlap scan. [The code](candidate_factsets.py) conservatively
counts strings even in unrelated scripts, so a scan of a larger
checkout can find more literals. Never rewrite either seal to fit
a later checkout. Use the current branch for the public check above.

### PWN, including the stopped measurement

[The current code](pulse_names.py) runs the original single
precision calculation for every case and records how the scores
differ from an independent full-history calculation. In the first
attempt the test stopped at the first disagreement outside
`0.0005 + 0.003 × abs(reference)`. The public branch contains the
completed routine with that counter and the stricter rerun. The
temporary fail-fast version was not committed separately. Its
[seven completed outputs](checks/receipts/stopped/) are present.
The receipt checker compares every original field to the single
precision repeat, including the predictions and norms. It then
replays the stop criterion from the comparison counts. It finds
P2, 12 of 272,400 elements in the first offending comparison.
No single precision top choices changed in those checks. The
official evaluation uses double precision, a tolerance of
`1e-8 + 1e-7 × abs(reference)` and exact token agreement.

```sh
all="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
python -I -B pulse_names.py $all --source PW1
python -I -B receipts.py
python -I -B replay_stop.py
python -I -B replay_stop.py --local
```

[Reconstruction](replay_stop.py) · [Observed stopping point](checks/PWN/stop.txt).
The first replay needs only public files. The local version repeats
the calculation on CUDA with the original private PW1 weights.
It raised the expected discrepancy on P2, dog first, correction
condition C, after matching all fields in seven complete files.
The script treats only that exact outcome as a successful replay.
Single precision results may depend on hardware and libraries.

### Word repeat

Use the starting parameters, hashes and inputs described in
[WORDS](WORDS.md). Both conditions start over. CW1O is the
same-duration old practice comparison. Re-evaluate CW1 on both
draws as well.

```sh
all="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
python -I -B word_repeat.py check
python -I -B word_repeat.py CW1R $all --device cuda
python -I -B word_repeat.py CW1O $all --device cuda
python -I -B word_again.py check
python -I -B word_again.py CW1 $all
python -I -B word_again.py CW1R $all
python -I -B word_again.py CW1O $all
```

### CP1R failed startup

The [first script](https://github.com/Bosonoo/hybrid-circuit-ai/blob/5bbde7a/shared_board/chatgpt/round2/answer_time_fit.py)
failed before update 1. All four workers attempted to call the
imported initial-weight factory under the name of a local timer.
[The change](https://github.com/Bosonoo/hybrid-circuit-ai/commit/3f96c48)
renames only the timer. The GPU checks, seed schedule, 18,000
minibatches per run, formulas and all flags stayed
the same. No checkpoint resulted from the first attempt.

## Results versus private reproduction

For these experiments the reporter listed in [audit.py](audit.py)
reads its public evidence by default. For a deliberately separate
reproduction the corresponding reporter with `--export` reads the
generated records and **writes the public output directory**.
For reports covering several sources use the additional switches
shown in the linked family notes. Leave published evidence intact.
Never infer an ability score from a training loss or an intermediate
checkpoint. Numerical differences between devices matter even with
fixed random seeds. The paired-start cases in CADx show why.
