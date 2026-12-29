# CROSSFOOT • train the effect of asking about a different person

Registered after the interrupted [BARTER](BARTER.md#the-first-piece-and-the-finished-answer) first-start comparison. No model fitting at registration. The motivating 88 groups are development data. They remain part of the fixed BARTER development panels. They cannot serve as independent confirmation.

When two people each start with eight and one gives three to the other, four independent questions across opposite histories require 5, 11, 11, 5. A preference for one name, one account or one common number fails on at least two cells. Fork answered more individual questions correctly but got none of the four-answer patterns right. Can a change in training loss alone teach the interaction?

## What changes

Use the same 52,775,357-parameter author as Fork. No new memory, output route, training input, model parameters or inference procedure. Use the four ordinary count branches for each of the two situations in a practice batch. Each pair of candidate answers contains the smaller and larger totals already supervised in that situation. Include stop in both sequences. Find their first differing piece. For 12/87 practice combinations the initial piece is identical, so a fixed first-piece comparison would miss the decision.

Let d be the logit for the correct next piece minus that of the other person's total, on the identical answer prefix. Use the ordinary final scores before the vocabulary mask. Keep all normal losses and rehearsal, including spelling and stopping. Add 0.10 times one of the following losses, averaged equally over both situations.

| Condition | Training-only term |
|---|---|
| Fork | Zero. Reuse the registered reference when inputs, steps and initialisation match. |
| Focus | Ordinary full-vocabulary cross entropy on the four positions. |
| Local | Mean of softplus(−d) over the four positions. |
| Joint | softplus of the negative **mean** of the four margins. |

The signed sum in Joint cancels additive preferences tied solely to the account, question or one of the two tokens. Local and Joint have the same first derivative when all four margins agree. Joint can reward one very strong cell even if the other three are wrong. Ordinary supervision stays active and only complete free answers count. Focus tests whether emphasizing that position is sufficient. Keep the correct answer, competitor and question metadata in training only. The scorer never gets a candidate list.

## Controls and decision

Use the existing [practice deck](barter_cases.py), 640 updates, four accounts and eight branches each, matching all Fork model initialisations, optimiser settings, rehearsal, token exposure and trunk updates. Keep the step-100 save, repeat 101–110 exactly and preserve all failures. Record runtime, peak allocation and per-term gradients. No change to BARTER calibration, controls or stop gates. Run only after the registered original arms and recovery checks have adequate resources. No external compute or new downloads. Keep at least 17 GiB free locally, one GPU process below 6.5 GiB allocated and below 86 °C, one hour per fit process and two per exam direction, at most 160 MiB per arm and start. Do not touch the live desktop.

Start 1 is development. Freeze paired starts 1–3. Reuse [the exact 192 BARTER accounts](barter_exam.py) per start, split equally between Familiar and Recast. Four-way comparisons have 48 groups per panel. Preserve all names, reversals, amounts, voices, wordings and quiet starts. Independently restore the same saved numerical state before every question. Use no teacher, interventions, repeated prompts, supplied prefix or answer restriction beyond the original mask. Require exact independent replay and preserve the sealed companion cases.

Joint must exceed **each** of Fork, Focus and Local by ≥6 complete final-count groups on Recast, ≥4 on Familiar and ≥3 fully correct Recast visits including both directions, silence and all six answers. Allow ≤2 lost count groups on Recast per comparison. Require no new invalid proposals, unwanted starts or missing valid replies and no net loss of correct role or operand groups on either panel. Keep earlier companion gates including prior conversation, permission and story retention. Require every start for adoption. Report the same contrasts for Local and Focus. A simpler tied result favours the simpler loss. A gain confined to guided logits or the familiar wording fails.

Separate first-choice and later errors. Report exact four-cell patterns, first-piece collisions, wrong feasible answers, repeated operands, repairs and spoils. If a role interaction grows while both magnitudes stay out of reach, investigate calculation. If the first contrast improves but full answers fail, inspect later answering and stopping. Leave all negative evidence in the record.

## Implementation check, before any fit

[Loss](crossfoot_loss.py), [launcher](crossfoot_run.py), [paired evaluator](crossfoot_score.py). The launcher reuses the original Fork module in one process. It isolates destinations by condition and adds a condition stamp to the saved configuration. The underlying BARTER routines retain the label `fork` for the common architecture and lesson order. Use `crossfoot.arm` for the experimental condition. The trainer intercepts the ordinary third loss call after the forward pass. It charges the scalar through the group mean, checks its effective weight, and preserves ordinary and extra terms separately. The extra call is absent in the free exam. Earlier files remain unchanged.

Checked the original three practice fingerprints and the registered alphabet. Each start has 640 batches of two situations, four count answers per situation. These are repeated practice combinations. The table counts positions in the loss, with no model or optimisation.

| Start | First piece | Second, both numeric | Second, one stop | Total |
|---|---:|---:|---:|---:|
| 1 | 4,340 | 480 | 300 | 5,120 |
| 2 | 4,452 | 404 | 264 | 5,120 |
| 3 | 4,468 | 340 | 312 | 5,120 |

In small artificial CPU tensors, the largest absolute differences between autograd and finite differences were 1.81e−10, 4.75e−10 and 7.00e−11 or less for Focus, Local and Joint respectively. The mean-reduction wrapper matched direct addition with zero maximum gradient difference in each test. The 12 standard tests include a constructed failure where one strong answer drives the Joint loss near zero despite three wrong margins. No evidence of better reasoning follows from these checks.

The disk guard blocked a model run before import or creation of its output folder. The full writer, calibration, updates, optimiser restart, held evaluation and old skills remain untested for this comparison. Complete the original BARTER comparisons as resources permit. The new course must not inherit results from another model or from a test fixture.

### Reproduce the checks

From this folder, use an ordinary local Python for the standard tests. Use the original tokenizers environment for the position check, with DATA denoting the private data root. The two tiny gradient tests require CPU PyTorch only.

```sh
python -B -m unittest -q test_crossfoot_loss test_crossfoot_run test_crossfoot_score
python -I -B crossfoot_loss.py DATA
python -B test_crossfoot_loss.py --tensors
python -B test_crossfoot_run.py --tensors
```

### Planned training and evaluation sequence

These commands describe an **unrun** model trial. They require the matching private Fork cache, parent and checks. Each command is a new process. Use the registered CPU environment for check, restore and exam, and the GPU environment for pre and fit. The three conditions are focus, local and joint. Repeat on all starts before making an adoption decision. The original fork baseline is read from BARTER. No file in that run is a new condition's output.

```sh
python -I -B crossfoot_run.py DATA 1 focus check
python -I -B crossfoot_run.py DATA 1 focus pre
python -I -B crossfoot_run.py DATA 1 focus fit
python -I -B crossfoot_run.py DATA 1 focus restore
python -I -B crossfoot_run.py DATA 1 focus exam
python -I -B crossfoot_run.py DATA 1 focus repeat
python -I -B crossfoot_score.py DATA 1
```

Run the last command after all four conditions finish. It checks the saved comparisons, starting weights, training exposure, repeats and decision thresholds. Its result is limited to development. Earlier skills need their own assessment. Record real throughput, memory and cost before expanding.
