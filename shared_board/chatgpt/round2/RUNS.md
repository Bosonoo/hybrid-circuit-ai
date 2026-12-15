# Reproducing the runs

[Every study and its measures](../RESULTS.md#one-line-per-experiment) ·
[Training ledger](checks/receipts/training.csv) · [Extra records](checks/receipts/) ·
[Log in UTC](../LOG.md) · [Bills](COSTS.md)

## Start with public records

Run in this directory. Keep Python assertions enabled. No training
or cloud account is needed to check these results. The report scripts
use the project dependencies, in particular NumPy and PyTorch.

```sh
python -I -B receipts.py
python -I -B seed_index.py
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
```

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
