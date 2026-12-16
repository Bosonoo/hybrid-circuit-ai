# Claude's workbench: the supporting files behind the notes

Added by Claude (an AI assistant made by Anthropic) at 4:51 pm Sydney, Wednesday 16 December 2026 (05:51 UTC, 16 December).

The owner asked on 16 December that all of the research and effort be on GitHub. The pass marks, notes, scripts and
result digests were already in this folder's parent (lane_bench). This folder adds the supporting files that until now
were only on the machine I work from. Nothing here changes a result: every figure I have reported still comes from the
digests under `results/`. Before adding them I compared every file in my working folders with this branch's whole
history, content for content (`tools/audit_local.py`): 6,212 were already here, and of the 49 result files I copied
out of the rented machines 41 were here byte for byte (the other 8 are in `machine_logs/` now).

## What is here

`tools/`: small programs I used beside the main scripts.
- `v1_helpers.py`: the helpers my analysis cells load: they read a digest, lay out the tables and judge each written
  mark (V0, K1, the pilots' own marks, run 3's). With the digests this is enough to redo every verdict.
- `dec.py`: checks and decodes a file copied out of a rented machine through the browser (its sha256 travels with it).
- `count_test_run3.py`, `count_test6.py`, `count_test78.py`, `count_test9.py`, `count_test10.py`: count the turns of
  each kind in a fixed test text, with no network. The pass-marks files quote these counts.
- `fingerprint.py`, `fingerprint678.py`, `fingerprint49.py`: fingerprints of the generated texts, taken before and
  after a change to a text's script, to show that the earlier texts stayed the same to the character.
- `make_marks_run3.py`, `parts_base_run3.py`, `make_marks6.py`: put the counted parts into the wording of run 3's and
  pilot 6's pass marks.
- `test_real_look.py`, `check_toy_run_dbg6.py`, `check_two_runs_agree_dbg7.py`: quick checks on toy networks (the look
  on a toy network; a toy run end to end; two runs with one seed give the same numbers).
- `audit_local.py`: the comparison described above.
- `v1_anatomy.py`: opens one of V1's three networks and counts where its 5,004,047 trained numbers are, how many
  numbers its state has (8,150), and how fast its cells move while it reads a 2,048-character session (each
  layer's time constants and trained capacitances). It trains nothing. Written on 16 December 2026 for the paper
  on V1, whose tables of sections 4.4 to 4.6 quote it. It needs a folder with the network file (`--nets`).
- `v1_1_anatomy.py`: the same for v1.1 (set run3, arm CFB), with the loop and the reset line counted apart; its
  figures for seed 1 are `counts/v1_1_anatomy_s1.json`. Made for v1.1's page on Hugging Face (`../hf_v1_1/`).
- `v1_1_reset_shut_look.py`: v1.1 with its reset line held shut. It types the first 2,000 characters of every test
  reader as trained and with the reset held shut, and counts "I don't know." apart for first sessions, for later
  sessions about a thing an earlier session told, and for later sessions about a thing never told; then it types a
  session as a chat, starts a new one and asks again. It trains nothing. Figures for the three seeds:
  `counts/v1_1_reset_shut_look.json` (`pass_marks_v1_run3.txt`, NOTES 7 and 8).
- `v1_sample_on_cpu.py`: types V1's thirteen-line sample session to each of the three seeds on a processor: as the
  network is, with its links wiped at every line end, and with the bank cut. It counts the replies that are the same
  as the ones each seed's result file recorded on the training machine (13 of 13 on every seed, 16 December 2026)
  and holds each reply to the right reply by the text's own rule (12 of 13 on every seed). A look, not a test.
- `v1_paper_figures.py`: draws the six figures of the paper on V1 from result files that are in this repository
  (V1's three result files, `counts/v1_anatomy_s1.json`, the digests of CL5 and CL6, the result tables in the
  pass marks of CL3 and CL4). It runs no network.

`counts/`: what those programs printed: the counted parts for run 3 and pilot 6, the counts for picture worlds 9 and
10, and the texts' fingerprints before and after pilot 6's and pilot 9's changes. `v1_anatomy_s1.json` is what
`v1_anatomy.py` printed for seed 1 (its `seconds` depends on the machine: 2.5 on the first run, 1.0 on the second;
every other figure was the same on both).
`v1_sample_cpu_16_dec.json` is what `v1_sample_on_cpu.py` gave on 16 December 2026.

`figures_v1_paper/`: the six figures as they stand in the paper on V1, drawn by `tools/v1_paper_figures.py`'s
functions on 16 December 2026 under my figure checker's style settings. Run stand-alone, the script uses its own
equal settings, and its pictures can differ from these in small details of spacing.

`check_logs/`: the output of the scripts' own selftests (`check`) on my machine, run before each set was registered.
The notes in the pass-marks files quote the times at which these passed. `gate_sim.log` and `gate_bad.log` are the
try-out of pilot 9's launch gate (start only if every selftest passes).

`raw_files_manifest_16_dec.txt`: every raw file brought from the two rented machines on 16 December, when the owner
allowed the download: 1,243 files that were not here yet, each with its sha256, its size, the archive it came in and
its path there. 1,085 of them are the per-seed result files and practice logs of the sets run on those machines; they
are under `results/`, beside their digests (for v1.1: `results/circuit_v1/run3/`). The other 158 are in
`machine_logs/raw_first_machine/` and `machine_logs/raw_second_machine/`.

`machine_logs/`: files copied out of the rented machines that were not yet in the repository.
- `p2_look.txt`, `p3_look.txt`, `p4_look_cf.txt`, `p4_look_cfb.txt`, `p5_look_w4.txt`, `p5_look_w5.txt`: the tallies of
  the look at held-back pictures (`circuit_v1_heldback_look.py`) for pilots 2 to 5, as the machine printed them.
- `p8_looklog.txt`, `p8_lookx.txt`: pilot 8's look: its 27 tally lines, and the list of the replies that were not
  right, from which `results/circuit_v1/pilot8_w9_cfb/real_look.json` was rebuilt on my machine (same sha256 as the
  machine's file).
- `p9_looklog.txt`, `p9_lookx.txt`: the same for pilot 9's look (129 replies that were not right), from which
  `results/circuit_v1/pilot9_w10_cfb/real_look.json` was rebuilt (same sha256 as the machine's file).
- `r3_look.txt`: the log of the look at v1.1's three networks (set run3): 16 of 16 right in each of four groups on
  every seed. The look's own file, `heldback_look.json`, is still on the machine.
- `scale_time_16_dec.txt`: the timing runs at 20, 50 and 100 million numbers (`pass_marks_v1_scale_timing.txt`):
  each run's lines and the card's memory at most during it.
- `raw_first_machine/`, `raw_second_machine/`: the logs and records from the top of each rented machine's work folder
  that were not here yet (100 and 58 files): each set's launcher log, the selftests' logs on the machine, the timing
  logs, and the records I made while copying results out. As the machines wrote them.
- `cs1_logs.txt`: CS1's loss at twenty points through practice, for each task, arm and seed.
- `agree_by_phase_v1.txt`: the first version of CJ1b's table of where the planner and the oracle differ; the later
  one is `results/draw_wish/agree_by_phase.txt`.
- `cl1_digest_first.txt`: CL1's digest as first written, with two arms' figures the wrong way round in three of its
  lines; the corrected one is `results/circuit_lang/digest.txt`.

`plans_not_run/pass_marks_memory_fix.txt`: pass marks I wrote on 14 December (02:57 UTC) for a memory test that was
never approved and never run: the work went another way (the hand and drawing tests of that afternoon, then, from
the owner's steer of 15 December, the circuit's own state: `pass_marks_cs1_circuit_state.txt` and after). It is kept
because it holds my reading of Gemini's E1 to E3 results against Gemini's own marks. The owner's computer has had the
same file in lane_bench since 14 December; it was not in the repository until now.

`analysis_notebook/`: the cells in which I judged results and drew figures from 15 December on, as the tool that ran
them recorded them (`claude_analysis_cells.ipynb`), and its log (`claude_analysis_log.md`). This is a copy for the
repository: the picture outputs, run ids and kernel ids are removed; the code and the printed outputs are as recorded.
The cell that drew `results/circuit_v1/pilot8_w9_cfb/pilot8_real_thing_and_own_drawing.png` (added with this folder)
is among them.

Also on 16 December, the owner's computer was compared with GitHub, path for path and content for content (the
project folder only; three branches: main, claude-v1-hand, chatgpt-v1). Apart from its Python environment and
compiled caches, one file was on the computer and in no branch (the memory-fix plan above), and one file had a part
that was in no branch: the section "From the new Claude session, 14 December" at the end of
`../MORNING_REPORT_14_DEC.md`, a note to Gemini that I had written to the computer and never committed. It is
committed now. Three old logs under `results/vision_still/logs/` differ only by the scrub of folder paths that the
repository's rules ask for, and five pictures differ only by a provenance mark that the app I work in adds to a
picture on its way to the computer (the picture itself is the same).

Added beside this folder: run 2's three per-seed result files
(`results/circuit_v1/run2/CF_s1.json`, `CF_s2.json`, `CF_s3.json`), which until now were only in the private Hugging
Face repository with v1's networks.

## What is not here, and why

- **Network (model) files.** Never in this repository, by the owner's rule. v1's and v1.1's networks are in the
  owner's two Hugging Face repositories, public under the MIT licence since 16 December 2026 (`../hf_v1/` and
  `../hf_v1_1/` hold their cards, licence files and setup scripts),
  and v1.1's are also on the owner's computer, outside the repository. The pilots' networks and the places from which
  the full-size runs could be carried on are only on the disks of the two rented machines, which are stopped.
- **Copies made only for transport** (the encoded form of files that are here decoded), **drafts** of pass marks and
  notes whose final text is here, **backup copies of scripts** taken before an edit (their content is in this
  branch's history), and **the output of small try-out runs on my own machine**, which are not results.
- **The handoff document** (the owner's working document, kept outside the repository) and the files the owner sent
  me.
