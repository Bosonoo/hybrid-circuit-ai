# STORYPORT • run the 52M story lessons on a second kind of GPU

[Original decision](LEDGER.md) · [BRIAR](BRIAR.md) · [TINKER](TINKER.md) · [SCENECHECK](SCENECHECK.md) · [Costs](COSTS.md)

This is a change of training location. It adds no new method or success criterion. BRIAR 1 uses local training. If admitted, use one procedure for all three BRIAR treatments within seeds 2 and 3 and both TINKER treatments within every seed. Preserve an existing trial even if slow. Do not infer a hardware effect from a comparison between seeds.

## What can go to the worker?

Only the reviewed SEAFOLD package with the separately authorised OPEN parameter export and a supplemental packet per seed. The supplement contains three sets of numerical practice arrays, prepared locally. Each has 1,024 groups of four histories of 1,024 positions, in input, next-piece label and emphasis arrays of signed 16-bit integers. They are synthetic, including the old rehearsal channel. There is no vocabulary file, owner input or raw corpus. The earlier numerical SEAFOLD files are not used as grading material by this trainer. Do not send saved states, optimizers, private workspaces, examples from the Nemotron records, examiner scripts or answer sets.

Use the original three local sources and [these fixed pins](storyport_pins.py) for the model source, array receipts, lesson manifest and compressed supplement. The base must also match its independent certified approval and all 23 entries. The BRIAR and TINKER generators are never installed on the worker. The only substitute module is a constant 1,024 by 1,024 for width and duration. Check that the CUDA source, custom derivative and numerical parity test are unchanged from QUICKSTEP. The portable loader finds the installed runtime. Recheck exact outputs and derivatives on the worker before each fit.

## Reproduction

The commands use private roots INPUTS and TRIALS and new exclusive files S1.tgz to S3.tgz outside the checkout. The local preparation environment includes the original Torch, tokenizer and NumPy. Run the two tests in a separate CPU environment as well. Without arguments they check source or envelope safety only.

```
python -I -B storyport_pack.py INPUTS S1.tgz 1
python -I -B storyport_pack.py INPUTS S2.tgz 2
python -I -B storyport_pack.py INPUTS S3.tgz 3
python -I -B test_storyport.py INPUTS S1.tgz S2.tgz S3.tgz
python -I -B test_storyport_loop.py S1.tgz S2.tgz S3.tgz
```

For seed 2 as an example, place its verified SEAFOLD files including initial.f32 plus the approved supplement together under v2seafoldcourse2. Set CUBLAS_WORKSPACE_CONFIG to :4096:8 and use one thread for BLAS and OpenMP. From the course directory run each step in a separate process. The first two arguments are the independent input and output roots and may both refer to the same parent directory.

```
python -I -B storyport_run.py .. .. 2 whole pilot
python -I -B storyport_run.py .. .. 2 whole pre
python -I -B storyport_run.py .. .. 2 whole fit
python -I -B storyport_run.py .. .. 2 whole pack
```

Time 200 updates and include a 25% allowance. Only continue if setup, fitting, transfer, validation and teardown fit inside the independent wall limit. Repeat from ascending position 1, save the full state at 100, continue to 110. The fit process reloads the exact file, optimiser, RNG, parameters and state, checks through 110 and matches the pilot through 200, ending at 1,024. Successor histories begin with a true boundary. The worker has the step-100 restart only during the rental. Reproducing an earlier update afterwards requires running again from the signed parent. Return exactly the header and members in storyport_pack.NAMES, with raw float32 parameters. Test membership, sizes, bounds, hashes, numerical finiteness, course, settings, optimizer replay and training history locally. A portable receipt records the original step 100 hash and no optimizer file. It is not a local restart from 100. Execution and transfer overhead count against the same study budget.

Run the original examiners, for example

```
python -I -B storyport_read.py INPUTS TRIALS 2/whole 2/short 2/emphasis 2/fixed 2/varied
python -I -B storyport_scores.py INPUTS TRIALS briar
python -I -B storyport_scores.py INPUTS TRIALS tinker
python -I -B scenecheck_scores.py INPUTS TRIALS
python -I -B test_briar_public.py
python -I -B test_tinker_public.py
python -I -B test_scenecheck_public.py
```

The loader checks that no competing local training slot exists. It supplies a single, verified set of parameters to each fresh process for the ordinary exam and the reversed replay. It preserves the standard examination folders so the existing tests can use them. No answer goes into the model. The scoring adapter handles local and returned fits separately and runs the unchanged original word, action, consequence and retention graders. Preserve receipts by device class. Report incomplete arms separately. No tests of physical input or genuine owner material.

## 26 December • preparation

All three independently built supplements passed local source, schedule, rehearsal and digest checks. The compressed supplements contain 5,435,939, 5,429,383 and 5,430,269 bytes. Fresh temporary module sets from certified local sources imported with the reduced constant file. Corrupted array, first boundary, header, seed and replay tests rejected mismatches. Artificial record fixtures and numerical rejection tests in the second command do not establish any trained outcome.
