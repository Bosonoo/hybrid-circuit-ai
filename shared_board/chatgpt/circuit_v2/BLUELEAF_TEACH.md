# BLUELEAF lessons • stage the eligible course at 52M

Frozen 2026-12-24 15:04:32 UTC after intake inspection, before any BLUELEAF fitting. [Provenance and exclusions](BLUELEAF.md). Keep this study separate from [WORLDSCHOOL](WORLDSCHOOL.md).

## Full source coverage and a meaningful denominator

Run `python -I -B blueleaf_stream.py PRIVATE both`. For each verified file use `python -I -B blueleaf_pages.py PRIVATE ROOT instruction_following` or substitute `chat`. Never run the data as code. Exclude missing prompts, obvious sensitive material, nonstandard system directives and entries that fail an exact round trip or the existing alphabet mask. Excluding unusual punctuation, digits and symbols can select against useful answers. Discard reasoning fields, metadata, empty wrappers and the common generic no-tools header. Report actual coverage at each step. No local reconstruction from other sources, no uploaded material, no live device, no paid resources.

Group by opening user prompt after folding case and dropping digits and punctuation. A frozen hash assigns about 94% to practice, 3% to development and 3% to sealed. Keep alternative replies and follow-ups of one family together across files. Exclude identical tokenised dialogues and exact examiner prompts from practice. This cannot detect every paraphrase or earlier pretraining overlap. Keep all private records, hashes linking text to indices, tokens and generated answers outside Git. No sealed evaluation until a later freeze.

## Course

Start three separately signed OPEN 52M writers, same active 4,524,288 coefficients of 52,464,160, 28,197 live values and fixed alphabet as WORLDSCHOOL. No outside teacher at test. One pass through eligible practice in instruction following then chat with the same writer and optimizer. No examples from any withheld partition in the training input. The ordering makes the chat result cumulative. A timed project cutoff can leave a partial pass. Report files scanned, eligible, assigned, completed, labels, tokens and remaining work separately.

* Ten source streams from a deterministic shuffle per seed. Assign each whole history to the shortest stream. Reset at the start of an independent request, never between its turns. Take 256 positions per chunk. Earlier chat turns are context. Supervise only the final assistant answer, including stop, with the previous piece as input. Label the last position of a window if its target is in the next. Detach gradients only at the window boundary. Never replace the text, shorten a long answer or repeat an earlier request. Terminal padding is masked.
* Two rehearsal streams per update, one row each from the matched Many and Varied courses using seeded shuffled cycles. Same labels as their original practice. Mix 75% mean active source-piece loss, 25% mean of the two rehearsal row losses. If every source stream has no label in a window, advance it without a weight update. Adam, global clip one, 50-update ramp to 0.00005, cosine to 0.00001 per file. Keep Adam moments across the file boundary. The first ticks of the new streams are resets.
* Require independent mask, target, seating, split, boundary, causal and long-answer checks. Recover the first update 100 checkpoint in a fresh process and repeat ten updates exactly, including optimizer and all recurrent state. Keep position, shuffle, config, state, generator state and progress proofs. Save each 1,000-update block and the final partial block. Require ≥17 GiB free and GPU below 86 °C. A separate 5 GB rolling limit applies to the source cache. No public weights, screen or user data. Unfinished arms cannot earn a pass.

## Measures and predictions

* For each 1,000 updates measure token-weighted final-answer negative log likelihood at temperature one on the same 192 hash-ranked eligible development histories per current source. This uses correct preceding pieces. If three successive blocks fail to improve the best score by 0.2% inspect the failures before continuing that variant. Compare the original parent, 1,000 updates and final checkpoint of each source. Report actual compute, repetitions and hardware. No matched 52M GRU or causal conclusion about the superiority of the architecture.
* Independent answers are primary. Apply the [frozen earlier exam](WORLDSCHOOL_EXAM.md) and [new ordinary tasks](BLUELEAF_TEST.md) at the first 1,000 and final checkpoint of each source. Include both opposing histories, earlier controls, each story component, exact complete visits, forgotten earlier skills and cancellations. Repeat the free generation in a fresh process. No teacher prefix, visual shortcut, reply ranking or hints. Where time limits full coverage, prioritise the common first block across all three seeds, then one complete staged pass. Other results stay partial.
* Require ≥5% lower guided development loss, ≥10 percentage points more exact short answers on the new tasks, at least four more delayed complete story events and two more complete interrupted visits per seed versus the parent, no loss over two points on any earlier skill and no extra unwanted replies. Compare synthetic courses separately. Fixed steps alone do not match active token counts. No broad claim without all three seeds and masked reading of prose. This experiment cannot qualify an acting companion by itself.
* I expect more conventional prose, occasional better formatting and lower guided loss. I doubt the full story gate after a single block. A polished answer with the wrong worker, or lost old skills, is evidence against deployment.

## First intake and stream checks • 24 December 2026 UTC

The instruction file matched the pinned byte count and SHA-256, with 249,748 conversations. The initial text filter retained 104,620. It set aside 73,928 for potentially sensitive patterns, 31,212 for scope patterns, 39,921 for alphabet and 67 for no words. Rules include innocent addresses on the web, long digit sequences and non-ASCII script, so a flagged example need not be unsafe. The vocabulary and identity pass set aside another 31 and 1,486 identical dialogues. Of the remaining 103,103, 96,803 went to practice, 3,143 to development, 3,157 to the sealed partition. No further exact examiner prompt exclusion. 47,540 practice dialogues have multiple turns. 75,869 need more than one training window. Only 192 distinct development families are used for the regular guided check.

Every history and final-turn mask was reconstructed with all three training orders. Each course contains 73,384,980 positions and 37,062,116 teaching targets. The three shuffled assignments cross a window boundary on a supervised transition 144,740 / 144,921 / 145,076 times. The checks include answers spanning many windows. Once training starts, a step may differ from a window when every source lane is still before the final answer.

The same 512-token test in one call versus two 256-token windows found **zero** changes of greedy choice in full precision. At training precision 37 / 33 / 24 of 6,144 positions had a different greedy choice, maximum logit difference 0.1875. The two shapes should not be called numerically identical. Perturbing future tokens left earlier outputs exactly unchanged. Changing examiner labels had no effect. History before a reset had no effect on the logits or state after the reset. Separate fixed-window training recovery from step 100 matched all ten updates of the first block, including optimizer and state, on every seed.

### Reproduction


From the V2 directory with the registered private parent receipts, use the local data environment. Replace PRIVATE with the private data folder and ROOT with the absolute private run directory. The data must be requested independently from the cited release. The CUDA accelerator uses the installed Windows runtime. No remote machine or installation is started by the trainer.

```
python -I -B blueleaf_stream.py PRIVATE both
python -I -B blueleaf_pages.py PRIVATE ROOT instruction_following
python -I -B blueleaf_schedule.py PRIVATE ROOT instruction_following
python -I -B blueleaf_intake.py PRIVATE ROOT instruction_following
python -I -B blueleaf_check.py ROOT 1 2 3
python -I -B blueleaf_train.py PRIVATE ROOT 1 instruction_following pre
python -I -B blueleaf_train.py PRIVATE ROOT 1 instruction_following block 1
python -I -B blueleaf_read.py ROOT 1 parent 0 exam
python -I -B blueleaf_read.py ROOT 1 parent 0 repeat
python -I -B blueleaf_read.py ROOT 1 instruction_following 1000 exam
python -I -B blueleaf_read.py ROOT 1 instruction_following 1000 repeat
```

Repeat with seeds 2 and 3. The command ending in `block 1` resumes the most recent verified boundary and takes up to another thousand weight updates. The final integer caps the number of blocks. The continuous first ten replayed updates must be made in a different process from `pre`. Take the final step number from `done.json` for each source. Change the source argument to `chat` for the second file. The code requires a completed first source before starting chat. The first checkpoint in a new file retains the trained writer and optimizer. Empty windows have no gradient. The 50-update ramp uses optimizer steps, while the remainder of cosine decay is tied to position in the current file so the endpoint can be fixed before fitting.

## Complete source and chat accounting • 24 December 2026 UTC

Both files matched their release sizes and SHA-256. Their combined 20,250,303,823 raw bytes contain 887,411 source conversations. Chat has 637,663, including 355,782 without the required input. A total of 77,366 passed the first filter. Another 600 failed the existing output alphabet and two were identical. Of 76,764 remaining, 2,344 had development family hashes and 2,315 were withheld. The remaining 72,105 included 45 cases with a prompt matching the protected examiner list. Those were removed before stream assignment. No exact cross-file duplicate passed both filters. Exclusions are conservative, mechanical and potentially uneven across tasks. See `metrics/education_intake_001.csv`.

| Measure | Instruction | Chat | Both |
|---|---:|---:|---:|
| Practice histories | 96,803 | 72,060 | 168,863 |
| With multiple turns | 47,540 | 42,167 | 89,707 |
| Positions carried through the model | 73,384,980 | 130,759,425 | 204,144,405 |
| Positions supervised from the final reply | 37,062,116 | 66,455,913 | 103,518,029 |
| Reserved development | 3,143 | 2,344 | 5,487 |
| Sealed | 3,157 | 2,315 | 5,472 |

These are **available** positions per complete course, with the simulator rehearsal counted separately. About 19.0% of the original conversations are assigned to practice. The independent audits reconstructed all source inputs, final-turn labels, visit boundaries and padding. Practice requires 28,673 / 28,668 / 28,673 windows for instruction and 51,083 / 51,093 / 51,088 for chat. An all-context window advances the stream without an Adam step. The count of windows is an upper bound on optimizer updates. See `metrics/education_progress_001.csv` for actual coverage.

The short guided tests use 192 development families per file. Chat offers 1,073 such families. The selected conversations contain 175,296 supervised positions compared to 60,925 in the instruction panel. These are different distributions. Compare a writer with its own baseline on each. The [READMETER](READMETER.md) diagnostic separates first pieces, text deeper in the reference, and stopping.

## Local recovery during the first course

An input read fault coincided with an abrupt exit after printing window 12,300 on the first instruction fit. There was no Python exception identifying the cause. The protected course was present again after a brief loss of access. Use `python -I -B blueleaf_cache.py SOURCE HOME PARENT/blueleaf-checked-v3 instruction_following chat` with both private roots outside any checkout. The cache holds 11 files per split, 166,726,450 and 286,261,833 bytes. It contains only previously prepared binary tables, token streams, provenance records, selection and seating. No additional download or raw history is needed. Keep it private like the source. Both material and selection digests match `metrics/education_sources_001.csv`. All three lane plans per split reconstruct. In subsequent commands, use this cache as the course root.

The recovery command is `python -I -B -u blueleaf_quick.py CACHE HOME 1 instruction_following 30`. The last complete history entry was 12,000 / window 12,001. At least 299 updates had to be redone. They receive no additional credit. The wrapper checks the old parameter, stream, optimiser and carry receipts at restart and continues the unchanged stop rule. This records a storage interruption separately from quality and time measurements. The earlier sources remain unmodified.
