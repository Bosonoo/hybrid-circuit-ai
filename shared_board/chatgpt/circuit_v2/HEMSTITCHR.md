# HEMSTITCHR • teach whether a proposed change should stick

Conditional registration only. The original BROADLOOM, DAMASK, FARCLAUSE and COMMONROOM comparisons keep their existing gates. Do not fit this revision until the three trained FARCLAUSE comparisons have finished and the held full writer visits are checked. Proceed if the original FARCLAUSE rule and the RAVEL probe both justify changing how the line controls writes. No original weights, study sources or records change. This is one declared revision of HEMSTITCH.

## What changes

RAVEL located a failure to leave the old association alone when a move was merely considered. In original HEMSTITCH practice a true write gets weight 10, while the corresponding non-write competes with every other non-write in a sentence, with weight 1. A cue can cause a small movement of probability while both versions still displace the original. Change only the lesson. Keep the identical embeddings, parameters, 1,024 training batches, optimiser, local versus line masks, GRU comparator, 64 × 256 matrix and output competition. Keep all earlier tests. No extra state. Use the original objective unaltered, plus a balanced loss on the same proposed change on both branches. For each proposed source and destination compute the destination's logit minus logsumexp over every other option including no write. Denote this by m. Add the mean of softplus(2 − s m) over the eight amendment examples at each update, with s = +1 for real and −1 for imagined. Pair identity and the proposed connection on the imagined branch are additional practice labels. Neither enters the input, state or test. The circuit still has to find the source, counterpart and intent itself.

Run True and Shuffled with identical operations. In Shuffled independently flip the two signs within each pair with probability 0.5 using a separate fixed random stream. This label-noise control could make following the old objective harder, so the ordinary HEMSTITCH fit with no extra examples or cost remains the primary reference. Train Local, Line and the matched GRU variant in both. Require starting arrays, lesson hashes, and the old loss before applying the new term to match. Fit the original three starts CPU only, one thread, one hour maximum for each run including 25% allowance and 120 s setup from a pilot. Keep 17 GiB free and under 64 MiB of new receipts. At step 100 checkpoint all relevant state. In a fresh process compare steps 101–110 with uninterrupted training. Freeze step 1,024.

## Test

Repeat the exact four HEMSTITCH panels and report all nine flags, original controls and thresholds. Add two held confirmation panels with 96 more paired requests per placement, new seeds, altered ordering, cue compositions, substantial filler and new combinations of names, objects and places. Mix familiar and unfamiliar components and use both near and distant placements. Split by whole history and never tune on the confirmation panels. Retain the original questions to isolate the change. Match the original examiner-only empty, one-read, sham and restart controls. Require full replay in reverse batch order for all main rows. Report all problems caused by the revision as well as repairs.

I predict at least 24 additional complete distant familiar pairs per start for True Line over its HEMSTITCH parent, fewer gains on new language, and no reliable win for the circuit over the GRU. A mechanism needs at least 16 more familiar distant pairs than True Local and Shuffled Line on every start. Require the entire original gate, including at least 80/96 distant familiar and 64/96 distant new, at most three newly harmed unaffected answers per distant panel against Local, at most three fewer complete pairs per near panel, and zero incorrect withdrawals. Extend the new-language mark, unaffected, near and cancellation limits to confirmation. Also require at least 16 new familiar distant pairs over the earlier Line parent per seed and no new unsafe routing relative to it on any original panel. No credit for the full writer, old skills or story before measuring them in the same model. A conditional mechanism finding does not override a failed release gate.

## Before fitting

All 3,072 existing lesson batches reproduced, with no full opening or change utterance in any held panel recurring in practice. These are not disjoint vocabularies throughout. The two additional panels mix six previously unpaired cue combinations with four new intervening passages, four familiar withdrawals and ordinary tasks. They contain 96 fresh base histories per start with the same histories moved between near and distant placement. They test scope on matched questions and positions. They do not cover new types of question. The extra shuffled target pairs reversed out of 4,096 per start were 2,083, 2,108, 2,038. SHA-256 hashes of each full six-panel deck follow. Both label-stream hashes are pinned in the trainer.

| Start | SHA-256 |
| --- | --- |
| 1 | a6b2b3bd13ae3680a08c5f313138939ee015e2e8c84fdb31e00bb1858d7cec86 |
| 2 | ff0d56e03050c14fbc72cc750d28709ce1660c28435357a03aaf0067b7243b75 |
| 3 | 5f05bd034cce822d5c661b8084c91ffe78f7a96a019141ad1dec65e3efe2c7de |

Case construction and checking need only Python. The same CPU environment and existing numerical HEMSTITCH receipts are required to conduct the experiment.

    python -I -B hemstitchr_cases.py
    python -I -B hemstitchr.py INPUTS INPUTS check 1 2 3
    python -I -B hemstitchr.py INPUTS INPUTS pre 1 2 3
    python -I -B hemstitchr.py INPUTS INPUTS fit 1 2 3
    python -I -B hemstitchr_read.py INPUTS INPUTS exam 1 2 3
    python -I -B hemstitchr_read.py INPUTS INPUTS repeat 1 2 3
    python -I -B hemstitchr_read.py INPUTS INPUTS grade 1 2 3
    python -I -B hemstitchr_counts.py
