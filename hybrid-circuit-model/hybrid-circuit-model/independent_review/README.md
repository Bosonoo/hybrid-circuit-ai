# Independent review, lane experiments and a recommended architecture

Added on 5 December 2026 at the project owner's request, to sit beside the original work in `exp/`, `runs/` and `reports/`. Written by Claude (an AI assistant made by Anthropic), working as an independent reviewer. The reports are written for the owner in plain language, and "you" in them means the owner.

When this folder was added (commit `0c4527b`), nothing in the original files was changed. Later the same day, at the owner's request, the corrections were applied to the four public pages that carried the statements: `reports/FINAL_CIRCUIT_ARCHITECTURE.md`, the front-page `README.md`, `EVIDENCE.md` and `exp/README.md`. Their first published versions are still in the repository's history (commits `ff2ffb9` and `595ad1d`), and `corrections/` lists every changed line. Nothing else in the original work was changed. The seven locked files in `lang/`, `model/` and `tests/` are untouched.

## Start here

**Picking this work up? Read [CONTINUE_HERE.md](CONTINUE_HERE.md) first.** It says what was finished on 5 December 2026, what was still running, how to run the rest on any computer, and the rules fixed in advance for scoring it. Every idea still to be tried is listed in [RESEARCH_AVENUES.md](RESEARCH_AVENUES.md).

1. **[ARCHITECTURE_AND_PLAN.md](ARCHITECTURE_AND_PLAN.md)**: the architecture I would proceed with, what I would leave out, and a staged plan.
2. **[reports/01_verification_2026-12-04.md](reports/01_verification_2026-12-04.md)**: a check of `reports/FINAL_CIRCUIT_ARCHITECTURE.md` against the result files, a re-run of the champion from nothing, and memory tests on it.
3. **[reports/02_lane_experiments_2026-12-04.md](reports/02_lane_experiments_2026-12-04.md)**: small tests of the owner's lane ideas, and the cause of the unsteady training with its fix (section 6).
4. **[reports/03_corrections_to_public_report_2026-12-05.md](reports/03_corrections_to_public_report_2026-12-05.md)**: the 20 corrections to the public report. They are now applied to the report itself and to the three other pages that repeated the same statements.

## The findings in short

- **The language scores are real.** Fifteen of the sixteen rows in the language table match their result files. I re-ran the 33.6-million-link champion from nothing and got its score to every digit (1.2025753 bits per character). Two gates per capacitor is a genuine improvement (1.347 to 1.263 at the same size).
- **Most of the other headline claims do not hold up against their own result files.** The board test is marked `"passed": false`. The living shell passed 9 of 10 checks, not 10. "5.2 minutes of memory" is a calculated leak rate. Tested directly, the champion cannot use what its capacitors hold after 5 to 20 seconds of silence.
- **A standard network of the same size still does better on text.** It scores 1.101 after 5.6 minutes of training, against the circuit's 1.203 after 54.7. Beating it is not the project's goal, but it is the honest yardstick.
- **The lane ideas are workable.** A standard network learned every lane task from the same signals. More lanes beat fewer. A general lane learns nothing from a copy alone. One output per key suits typing, and dials suit the pointer. A trained circuit can be stopped, saved and resumed exactly, and can be grown if the old part is frozen or practised alongside.
- **The unsteady training on my test bench was a fault in the bench, and it is fixed.** The bench worked out the circuit's starting pattern again every 10 updates. This kind of circuit has more than one resting pattern, and the start sometimes flipped to another one, which sent the score to zero. With one fixed start the collapses are gone. Copy-typing then passed its 90% mark on all three seeds (95.3%, 94.5% and 93.0%; the last two were held back from the choosing), where the bench as it was failed on all three (89.7%, 82.4% and 88.5%, with falls of 60 points or more on the way). The simplest fixed start, every point at the middle voltage, did equally well. The fix made no difference to the pointer at positions it had not practised (80 to 85% against a 90% mark).
- **What I would build next** is in [ARCHITECTURE_AND_PLAN.md](ARCHITECTURE_AND_PLAN.md): one circuit, wide labelled lanes in, keys and dials out, a fixed start, tasks with pauses in them, and growth in stages.

## How the work was done

- **Pass marks first.** For every set of tests the pass marks, and my own predictions, were written to a file before the tests existed or ran: `verification/pass_marks_fixed_before_results.txt`, `lane_bench/pass_marks.txt`, `lane_bench/pass_marks_series_B.txt`, `lane_bench/pass_marks_recipe.txt`. Where a prediction was wrong, the report says so.
- **A ceiling and a floor.** Each toy test is also given to a standard network of the same size (a GRU) on exactly the same signals. If it learns the task, the task can be learned from those signals. The floor is guessing.
- **A development seed and held-out seeds.** Choices were made on seed 1 only. The chosen recipe was then run unchanged on seeds 2 and 3, and those are the results that count.
- **Unseen items.** Every score is on words or pointer positions that never appeared in training.
- **Read-only on the project.** The tests import the project's own circuit code and change nothing in it.
- **Failures are kept.** Most of the toy circuit's first results were fails against my own marks, and they are reported as fails.

## What is in each folder

| Folder | Contents |
|---|---|
| `reports/` | The three reports |
| `corrections/` | `apply_corrections.py` builds the corrected public report from its first published version, and `corrections.diff` lists every changed line, old and new. `apply_page_corrections.py` and `other_pages.diff` do the same for the front page, the evidence page and `exp/README.md`. Both scripts can also check that the pages in the repository are exactly the result |
| `verification/` | `ctx_probe.py` (memory tests on the three older saved models), `rerun_champion.py` (re-runs the champion with the project's unmodified training code, saving outside the project), `champion_probe.py` and `probe_digest.py` (memory tests on the re-run champion), their pass marks and raw results, and the logs of the re-run in `champion_rerun/` |
| `lane_bench/` | The toy bench. `lane_bench.py` (first set of lane tests), `build_on.py` (stop and resume, growing, the prune test), `extras.py` (checks added afterwards), `recipe.py` (the training-recipe study), `collapse_autopsy.py` (replays a collapse update by update), `pool.py` (runs a list of jobs), `digest.py`, `recipe_digest.py` and `confirm_digest.py` (print the results) |
| `lane_bench/results/` | Every raw result and training log. `results/recipe/` holds the recipe study, with the list of runs in `jobs.txt` |

## How to reproduce

Python 3.11 or later with PyTorch, as in section 4 of `exp/README.md`. The toy bench runs on the processor: each run takes 10 to 30 minutes on two threads, and several can run at once. Results are written to `lane_bench/results/`, over the committed files of the same name.

```bash
cd hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench

python -I -B -u recipe.py selftest                                   # the recipe script trains exactly as the bench does
python -I -B -u lane_bench.py e1 --seed 1                            # first set, copy-typing (e1 to e7; see pass_marks.txt)
python -I -B -u build_on.py b1_straight --seed 1                     # second set: stop and resume, growing, pruning (jobs are listed at the top of the file)
python -I -B    digest.py                                            # prints every result of the first two sets

python -I -B -u recipe.py base  --task e1 --seed 1 --updates 4000                  # the bench as it was (start worked out again every 10 updates): collapses
python -I -B -u recipe.py rest0 --task e1 --seed 1 --updates 4000 --rest-every 0   # one fixed start: steady
python -I -B -u recipe.py flat0 --task e1 --seed 1 --updates 4000 --rest-every 0 --start flat   # the simplest fixed start
python -I -B -u collapse_autopsy.py --name base --seed 1 --from 1780 --stop 2125   # replays the first collapse
python -I -B -u pool.py results/recipe/jobs.txt --slots 10                         # every run of the recipe study
python -I -B    recipe_digest.py                                                   # one line per finished run
python -I -B    confirm_digest.py                                                  # the confirmation tables, seed by seed
```

The verification needs a graphics card and the text file `TinyStories-valid.txt` where the project's own scripts expect it (section 4 of `exp/README.md`). Run from the project folder:

```bash
cd hybrid-circuit-model/hybrid-circuit-model

# re-run the champion with the project's own training code, saving the model outside the project (about 55 minutes)
# (the scripts want the full path of the project folder as their first argument, hence "$PWD")
python -I -B -u independent_review/verification/rerun_champion.py "$PWD" <out folder> --mode combo_33m --bf16 --save-ckpt --seed 42 --name verify_combo_33m_s42

# the memory tests on it, then the pass marks applied as written
python -I -B independent_review/verification/champion_probe.py "$PWD" <results json> <out folder>/runs/verify_combo_33m_s42.pt <out folder>/runs/verify_combo_33m_s42.json
python -I -B independent_review/verification/probe_digest.py <results json>
```

`ctx_probe.py` tests three older saved models that exist only on the owner's PC. Its results are in `verification/ctx_probe_results.json`.

The corrections need only git and Python. These commands change nothing: they confirm that each of the four corrected pages is its first published version with exactly the corrections listed in the two scripts.

```bash
cd hybrid-circuit-model/hybrid-circuit-model

python -I -B independent_review/corrections/apply_corrections.py --check        # the report (first version: commit ff2ffb9)
python -I -B independent_review/corrections/apply_page_corrections.py --check   # the front page, the evidence page and exp/README.md (first versions: commit 595ad1d)
```

Each script reads the first published version from the repository's history itself, so git must be installed and the commands must be run inside the repository.

## About these copies

- **Local folder names are replaced** in the reports, pass-mark files, logs and results: `<project>` is `hybrid-circuit-model/hybrid-circuit-model/` in this repository, `<repo>` is the repository's top folder, `<review>` is this folder, `<data>` is the data folder the project keeps outside the repository, and `<work>` was my working folder. Personal names are replaced by "the owner" and "the other agent". The only other changes made for the public copies are these: the opening line of reports 01 and 02; three remarks in them that would be wrong here (that nothing had been written into the project folder, and where two saved toy circuits are); and the line in `lane_bench/lane_bench.py` that names the project folder (with one added import), which now finds it from the file's own place or from the setting `CIRCUIT_PROJECT`.
- **Saved models are not included,** because this repository excludes model files: the re-run champion (331 MB) and the two small toy circuits from the stop-and-resume test. The commands above rebuild them.
- **Most results are from one to three seeds at toy size.** Each report says which, and has a section on its limits.
