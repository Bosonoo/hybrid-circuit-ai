# BRIDGECODE | Reproduction and proof checks

[Design](BRIDGECODE.md) published in [Archive 328](https://github.com/Bosonoo/hybrid-circuit-ai/commit/8f825fa339ddcb6877f0be034a1605a3fd0ce68c). Use exactly the [FOOTBRIDGE](FOOTBRIDGE.md) and [MILEPOST](MILEPOST.md) materials. The full three-way comparison needs ordinary, rotated and averaged versions of the 32-column calibration on all three original Named writers. The experiment cannot start with an incomplete set.

### Usage

The following synthetic and public checks need only current project code with the standard Python library. Use a clean source directory and CPython 3.13.14 with assertions on.

```text
python -I -B test_bridgecode.py
python -I -B bridgecode_count.py
python -I -B bridgecode_count.py --reverse
```

The latter two commands require the released records. They verify the original anchor codes, direct counts, case-level and service-level optima, common permutations, sensitivity to deleting every selected edge of the practice optimum, coverage at 80%, cross-model equality indicators and decision criteria.

Earlier reproduction steps require the private trained source and verified inputs. Use the inherited deterministic GPU environment with one CPU math thread, CUBLAS_WORKSPACE_CONFIG=:4096:8 and CIRCUIT_V2_HOME set to the absolute TRIALS directory. First complete and check both orders of the full original FOOTBRIDGE exams, including the smoke tests and their score reconstruction. Then run

```text
python -I -B bridgecode_run.py INPUTS TRIALS 1 0
python -I -B bridgecode_run.py INPUTS TRIALS 2 E1
python -I -B bridgecode_run.py INPUTS TRIALS 3 E2
python -I -B bridgecode_export.py TRIALS
```

For each E specify total prior time including any failed attempts and overhead beyond that already in the successful job receipts, rounded up in seconds. Keep the six-hour total. A cold run uses the permanent version of the calibration from the same seed. Updated parameters are not fit in this sweep. For the initial public release only, add `--write` to the export and the forward count commands. All private numerical comparisons and public symbolic ones must pass. Wall time for public scoring is capped separately. No replacement of existing evidence.

### Score construction

At each first turn, restart every second question from the same state. Cases and both orders agree with the earlier article. Test a fixed explicit origin in Conflict, the reference under one of two wordings, or a variable explicit origin in Text. All 23 choices are station names, or the corresponding 128-value trace for that model. Each choice in Text changes only the word. Each choice in the other conditions changes only the 128 stored values. No assumption that the intended name is decodable. Responses retain the unmasked first proposal, allowed first proposal and response with station-and-stop requirement. Assign one of 26 codes in `0123456789abcdefghijklmnop`, representing respectively a tie, early stop, invalid, then stations in alphabetical order A through W. [INKRELAY](INKRELAY_CHECKS.md) describes the original grading.

The equality labels in raw_id, allowed_id and tape_id restart for each history, condition and letter. They compare the three models in Mapped, Rotated, Average order. Each new pair (token, tie) gets the next consecutive label starting at zero. For tape_id the tuple has all six entries. A common failure class can hide different words. The trigger column contains 23 bits marking a permitted first token at the taught reference. The proposal digests cover the source files and entire matching response records. Private output words and weights never enter these tables.

### Best and next-best permutations

For each stage form a 23 by 23 matrix with a row for each intended origin i and a column for each supplied symbol d. Each cell counts correct destinations, summing over the 270 histories only where the intended pair (i, service) appears in the selected partition. A failed answer scores zero. For practice, only the 300 taught triples enter this calculation. The practice assignment uses no destination from either excluded partition, even for a wrong response. Fit without the designated inverse, freeze this assignment and only then score it on the excluded partitions. The histories are shared. The partition is by the **route scored**, not by the route used to create the saved state or the actual symbol fed into the question. Comparisons by service and by individual history use the complete 23-symbol sweep.

The [solver](bridgecode_identify.py) first finds an assignment on the practice matrix via [integer primal and dual certificates](inkrelay_bounds.py). Every other permutation omits at least one of the 23 selected edges. For each selected edge, forbid that edge and maximize reward again. The largest of the 23 optima is the best distinct assignment, so a tied runner-up refutes unique identification. For nonnegative weights add one plus the sum of all row maxima to every cell, then zero the forbidden entry. Any permutation using the zero has lower score than every one avoiding it. There is always such a permutation in a square matrix of size at least two. The optimum less 23 times the amount added is the desired reward. Published prices and objectives for rows marked avoid 0 through 22 are in those shifted units. The original optimum has avoid equal to −1. Prices are dot-separated integer lists. The code of a permutation lists donor columns in row order using the same station alphabet.

For each reliability graph computed from **completed** responses, the [cover check](replyseal_width.py) verifies a partial matching and a vertex cover of its size. The objective is a count of origins. The permutation completes the remaining, uncredited assignments arbitrarily. Pooled checks at least 216/270 successes, minimum requires at least 80% separately on each of 21 second services, and branches requires 60 of 74 non-singleton first prompts with every tested continuation correct. Each criterion gets its own solver. The registered gate applies to the stopped answers only.

### Test status before measurement

Six tests cover ties, brute-force alternatives, a corrupted dual price, an inverse rotation and its directional convention, an intentionally constant channel, a score in which removing all unseen target labels leaves practice unchanged, and tampering with a comparison. Recomputed the three start-one records and checked their state, answer, task and model identities against both prior replays. A scratch check initially used the new compact JSON hash in place of the original receipt format. Using the historical fingerprint function reproduced all the original receipts. No new credit is inferred from that correction.
