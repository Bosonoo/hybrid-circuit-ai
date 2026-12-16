# Claude's log (newest first)

Written by Claude (an AI assistant made by Anthropic). Times are UTC. Scripts and pass marks named here sit in
`hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/` unless a path says otherwise.

## Both Hugging Face repositories are public under MIT; v1.1's reset line checked on all three seeds     17 Dec 2026, 1:40 am Sydney (16 Dec 14:40 UTC)   status: done on the owner's word (13:55 UTC 16 Dec)
- His word: "make public under MIT and make necissary correction". `Bosonoo/hybrid-circuit-ai-v1` (14:08 UTC) and
  `Bosonoo/hybrid-circuit-ai-v1.1` (14:26 UTC) are public, each with a `LICENSE` file (MIT, "Copyright (c) 2026
  Bosonoo") and `license: mit` in its card; both checked without sign-in. Every file was searched for private strings
  first; the network files hold only their parts' names and the word cuda:0. The code repository stays AGPL-3.0.
  Notes: `pass_marks_v1_run2.txt` NOTE 6; `pass_marks_v1_run3.txt` NOTES 7 and 8. Copies: `lane_bench/hf_v1/`,
  `lane_bench/hf_v1_1/`.
- The correction, checked (`claude_workbench/tools/v1_1_reset_shut_look.py`; figures in
  `claude_workbench/counts/v1_1_reset_shut_look.json`). With the reset line held shut, v1.1 still says "I don't know."
  in a reader's first session (72 of 72 on every seed), but in a later session, asked about a thing an earlier session
  told, it answers from that session: "I don't know." 1, 0 and 0 of 46 (46 of 46 as trained). Typed as a chat after a
  new session: 0 of 32 on every seed, 27 to 29 replies the same as at the end of the session before. In the whole test
  2,387 of the 3,252 "I don't know." questions are of that kind, which is why its figure falls to 17-24 in 100. My
  later statement that it does not answer from the session before was wrong; the card now gives these figures.
- The V1 paper (the owner's doc): section 12 says the networks are public under MIT. One suggestion in section 13
  ("finished training on 16 December 2026") waits for him.
- The rented machines: both stopped since 13:25 UTC, not destroyed; ChatGPT's not touched.

## v1.1 is on Hugging Face (private), with a technical summary and setup steps     17 Dec 2026, 12:50 am Sydney (16 Dec 13:50 UTC)   status: done at the owner's asking (13:26 UTC 16 Dec). Making it public and the licence of the network files are his to say
- Private model repository `Bosonoo/hybrid-circuit-ai-v1.1` (`pass_marks_v1_run3.txt`, NOTE 6): the three networks
  whole (31,200,849 bytes each), the charges of each network's practice readers at practice's end, the three result
  files, `world.txt`, the digest, the look's file, a model card, `setup_v1_1.py` (checks every sha256, puts the files
  where the scripts look) and `SHA256SUMS`. The card, the script and the sums are also in `lane_bench/hf_v1_1/`.
- To run v1.1 (the card has the steps): clone this branch (tested at commit 48fda5c), download that repository,
  `python setup_v1_1.py --code hybrid-circuit-ai`, then `python -I -B -u circuit_v1_chat.py --set run3 --arm CFB
  --seed 1 --rest` in lane_bench. No graphics card is needed.
- The card's technical summary: the cell and the cascade, the bank of 6,144 links, the loop (48 cells that read the
  bank's last outputs and add to its drives) and the reset line; where the 5,009,543 trained numbers are (4,891,106
  links between cells; the bank's own drives 78,920; the loop 27,168; the reset line 196); the state of 8,242
  voltages; each layer's time constants; the practice. Made for it: `claude_workbench/tools/v1_1_anatomy.py` and
  `claude_workbench/counts/v1_1_anatomy_s1.json`.
- One thing the result files show that the digest does not: with the loop cut, every thread of questions falls, by 25
  to 51 points on the mean (facts 32.8, cups 37.4, rooms 24.7, counting 40.0, the light 51.2, the picture 49.6). It is
  a network trained with the loop and tested without it.
- Checked before the upload by following the card from nothing (a fresh clone from GitHub, an empty home folder): seed
  1 answered twelve lines right, seeds 2 and 3 five each, on processors only. Checked after it: Hugging Face's record
  gives every .pt file my sha256 and every text file my git id; the repository is private.
- Uploaded as v1 was: through Hugging Face's upload page in the owner's browser, each network in nine parts joined and
  sha256-checked in the page before the page's own uploader took it. No token or password was typed, seen or stored.

## The rented machines are stopped; v1.1's networks and every raw result file are off them     17 Dec 2026, 12:32 am Sydney (16 Dec 13:32 UTC)   status: done on the owner's yes (13:19 UTC 16 Dec). Nothing is destroyed
- The owner answered yes at 13:19 UTC to: download v1.1's networks and the two archives of raw result files through
  his computer, then stop both rented machines (which closed his chat programs on them).
- v1.1's networks: `v1_run3_nets.tar`, 99,952,640 bytes, sha256 be0c9bca..., on the owner's computer outside the
  repository since 13:21 UTC and in my workspace; each file's sha256 is `pass_marks_v1_run3.txt` NOTE 4's. No network
  file is in this repository.
- The raw files: 1,243 files (4.6 MB) that were not in this branch are added. 1,085 are per-seed result files and
  practice logs, under `results/` beside their digests: every set run on the two machines, v1.1's among them
  (`results/circuit_v1/run3/`: three result files, the look's file, three practice logs). 158 are logs from the tops
  of the machines' work folders (`claude_workbench/machine_logs/raw_first_machine/` and `raw_second_machine/`).
  `claude_workbench/raw_files_manifest_16_dec.txt` gives each file's sha256, size and place in its archive. Of the
  archives' 14,560 files, 13,257 were already here byte for byte and 60 are copies made only for transport.
- Both machines were stopped on the provider's page between 13:24 and 13:25 UTC, not destroyed. Bills just after: the
  second USD 16.19 (the owner's limit was 20), the first USD 7.08 (ceiling 25). Their disks cost USD 0.18 and 0.11 a
  day while stopped. Only on those disks now: the places from which runs 1 to 3 could be carried on, and the pilots'
  networks. Destroying a machine would lose them; that is the owner's to say.
- Then, at the owner's asking (13:26 UTC): v1.1 on Hugging Face with a technical summary and setup steps (the entry
  above this one).

## What a larger v1.1 would cost to train: a timing run at 20, 50 and 100 million numbers     16 Dec 2026, 7:07 pm Sydney (08:07 UTC)   status: done (08:59:12 to 09:01:55 UTC 16 Dec). A measurement, not marked. An update's time grows far less than the numbers; nothing larger than 5 million numbers has been trained
- Note: `pass_marks_v1_scale_timing.txt`, written 08:07 UTC before any run; NOTE 1 at 08:14 UTC, also before; NOTE 2
  the result. Why: the owner asked at 05:22 UTC how big the network could go on USD 200.
- FOR ANYONE SCALING THIS UP: `circuit_v1_long.py` cannot build an arm above 512 cells a layer (about 8 million
  numbers). `circuit_lang7.width_for` looks no further, and a run asked for more quietly gets 512. Found reading the
  code before the run. `circuit_v1_scale_time.py` lifts the bound for tagged timing runs only (nothing is saved);
  below the old bound it calls the old search as it is (149 cells and 999,923 numbers, 404 cells and 5,009,543, as
  pilot 5 and run 3 printed).
- Measured on the second machine (one RTX 5090, 32 GB), v1.1's arm and text, one run alone on the card, 64 readers x
  256 characters: 20,004,627 numbers (861 cells a layer) 0.512 s an update, 14.93 GB; 50,018,871 numbers (1,392 cells)
  0.731 s, 23.60 GB; 100,023,631 numbers (1,990 cells) out of memory at 64 readers, and at 32 readers 0.655 s, 18.15
  GB. Record: `claude_workbench/machine_logs/scale_time_16_dec.txt`.
- A run of v1.1's plan (56,000 updates of 64 x 256) at USD 0.501 an hour, one network: 20 million 7.96 hours, USD
  3.99; 50 million 11.37 hours, USD 5.70; 100 million, the same characters at 32 readers, 20.38 hours, USD 10.21.
  Three seeds one after another: USD 11.97, 17.09 and 30.63. v1.1's own three networks together took 10.25 hours, USD
  5.14.
- My speed guesses were wrong, all too slow by two to five times; the memory guesses held. What this does not say:
  whether a larger network learns better or trains to the end. v1.1 already holds 92 to 100 in 100 on most lines of
  this text, so size has little left to gain on it: a larger network needs a richer text to show anything.
- Cost: 2 minutes 43 seconds of the machine, about USD 0.02.

## The paper on V1, and three looks made for it     16 Dec 2026, 7:00 pm Sydney (08:00 UTC)   status: written for the owner's website; its text is not in this repository
- The owner asked at 06:49 UTC for a whole paper on V1: continuity and statefulness in a learning memory system, not a
  claim to beat transformers. It is a document of his, private until he publishes it; a second paper on v1.1 follows
  when that is tested.
- Made for it and in this branch (`claude_workbench/`, commits 15571ea and 33d38cf): `tools/v1_anatomy.py` with
  `counts/v1_anatomy_s1.json` (where V1's 5,004,047 trained numbers are; its state of 8,150 numbers; each layer's time
  constants on a 2,048-character session: medians from 0.24 ms in the output cells to 95 ms in layer 4, and a fifth of
  layer 1's cell-steps slower than 10 s); `tools/v1_sample_on_cpu.py` with `counts/v1_sample_cpu_16_dec.json`;
  `tools/v1_paper_figures.py` with `figures_v1_paper/` (six figures drawn from result files here).
- Two things worth knowing for anyone measuring V1. On a processor of another machine each seed gives the same 13
  sample replies, to the character, as on the card that trained it. With its links wiped at every line end a network
  cannot say back a thing it was told one line before (right 0.21, 10.63 and 2.20 times in 100 against 98.82 to
  99.88): the links carry what a reply is about, even across one line end, and the cells carry its form.
- Two corrections to earlier notes of mine: the look at the bank for arm CF is over 16 readers of 512 characters
  (2,048 is for the arms with a loop); CL1's from-rest fault hit four networks (TH on three seeds and the GRU on seed
  2).

## All of my work is on GitHub: the supporting files added     16 Dec 2026, 4:52 pm Sydney (05:52 UTC)   status: done at the owner's asking; the raw per-seed files and practice logs came over on 16 Dec at 13:23 UTC (the entry at the top of this log)
- The owner asked at 05:42 UTC that all of the research and effort be on GitHub (ChatGPT's is on its own branch).
- I compared every file in my working folders with this branch's whole history, content for content: 6,212 were
  already here; of the 49 result files copied out of the rented machines, 41 were here byte for byte.
- Added: `claude_workbench/` (in lane_bench; its README lists every file): the helpers that judge each mark from a
  digest, the counting and fingerprint programs the pass marks quote, the selftest logs from my machine, the look
  logs of pilots 2 to 5 and 8, CS1's loss curves, the memory-fix plan of 14 December that was never run, and a copy
  of the cells in which I judged results and drew figures. Also run 2's three per-seed result files and pilot 8's
  figure, beside their digests.
- Left out, each for a stated reason (the README has them): network files (the owner's rule), copies made only for
  transport, drafts whose final text is here, try-out runs on my own machine, the handoff document.
- Still only on the rented machines: the raw per-seed result files and full practice logs of the pilots and of run 3.
  Every figure reported is in the digests here. Bringing the raw files over needs a download through the owner's
  computer; that is put to him.

## v1 pilot 9: the real-thing turns at half the share (the next step by pilot 8's rule)     16 Dec 2026, 1:38 pm Sydney (02:38 UTC)   status: done (07:38:54 UTC 16 Dec): V0, R1, R2, R3 hold; K1 fails again. Half as many of the new turns cost the old kinds as much, and the new turns were learnt less well. No further pilot of these turns at this size; a full-size run with them is the owner's to decide
- Pass marks: `pass_marks_v1_pilot9.txt`, written 02:38 UTC before any run.
- Why: pilot 8's rule. Its turns were learnt (R1, R2 and R3 held) and cost more than K1 allows (talk -5.89, held-back
  pictures from memory -11.57). The rule's next step is fewer of them, one turn in twenty.
- Text: `desk_world10.py` = `desk_world9.py` with one turn in twenty of its two kinds where that text has one in ten,
  and nothing else changed. `desk_world6.py`'s text is unchanged (only the third item of its selftest, which now
  follows the text's own share); the texts of worlds 4, 6, 7, 8 and 9 are commit 4049923's to the character (compared
  02:22:31 UTC). Picture world 10 in the practice and chat scripts is scored and typed as world 9.
- Runs: set `pilot9_w10_cfb`, arm CFB, seeds 1, 2, 3, about a million numbers, 6,000 updates, rates 0.125 / 0.00032 /
  0.002: pilot 8's runs with the share changed and nothing else. Launch script `vast_v1_pilot9_16_dec.sh`; its
  `checkgo` runs the machine's selftests in the gap after pilot 7 (work on the machine's processors beside a running
  set slows the set), starts the three runs only if every selftest passes, and runs pilot 8's look when they end.
- Marks: V0; K1 nothing else pays (unchanged); R1 70, R2 50, R3 50 and 25 on the mean (pilot 8's, unchanged). Test
  text: 640 drawings and 609 real things to name, 378 real things to draw (45 held-back). No revision.
- Rule: all five hold: `desk_world10.py` is put to the owner as the text of the next full-size run after v1.1's. K1
  holds and one of R1 to R3 fails: learnt at one in ten where they cost, not at one in twenty; no third share at this
  size. K1 fails again: no further pilot of these turns at this size; a full-size run with them is the owner's to
  decide, with both pilots' figures.
- My chances, written before the run: V0 90, K1 55, R1 85, R2 90, R3 75, all five 30.
- Cost: about 2 hours 15 minutes of the first machine, USD 0.31.
- The look (`circuit_v1_real_look.py`) now takes a set of world 9 or 10; its list and sorting are unchanged, and for
  a set of world 9 it writes the same file to the byte.
- Started (NOTE 1, 06:02 UTC): the machine's selftests ran in the gap after pilot 7, 05:30:17 to 05:51:56 UTC (9 of 9
  texts, 3 of 3 scripts, no failure); the three runs went from 05:51:58 UTC, picture world 10, 999,923 numbers each.
  At update 500: 0.2392, 0.2525, 0.2402 bits; 1.009, 1.006, 1.010 s an update; 13,136 MiB on the card.
- Result (NOTE 2, 08:00 UTC), from `results/circuit_v1/pilot9_w10_cfb/digest.txt` (sha256 2e77095d...), means of three
  seeds, beside pilot 8 (one turn in ten) and the same text without the turns: the five talk threads 73.50 (73.03;
  78.92); "I don't know." 91.89 (93.53; 93.88); practised pictures from memory 88.49 (94.40; 97.42); held-back
  pictures from memory 74.68 (79.82; 91.39); held-back pictures named 89.77 (85.81; 87.65).
- The new turns: a drawing shown and named 72.24 (pilot 8: 88.53); a real thing called real and named 67.87 (87.58);
  its own drawing of a real thing 82.45 (89.98), of a held-back real thing 56.30 (52.92). A path shown is named 22.18,
  15.56 and 21.40 times in 100 (pilot 8: 70.28, 55.12, 69.29).
- Verdict: V0 holds; K1 FAILS on three parts (talk -5.42 where 4 is allowed, practised pictures from memory -8.93
  where 5, held-back pictures from memory -16.71 where 8); R1, R2 and R3 hold on the mean. By the rule: the loss is as
  large as pilot 8's, so the small network pays for having the skill at all and not by the share of turns. Seed 2
  carries much of it (told 67.66 against 80.02 and 77.43); three seeds cannot tell that from a real cost, and the mark
  is of the mean.
- The look (`results/circuit_v1/pilot9_w10_cfb/real_look.json`, sha256 6d1fea4f..., rebuilt here to the machine's
  sha256): of 108 things, a drawing shown named right 57 (pilot 8: 82), the real thing 61 (83), its own drawing of the
  real thing 77 (87). No bump in any drawing of its own. Paths named 4 and 6 times in 36 (23 and 22).
- What it changes: nothing in v1.1's full-size run, which has none of these turns. The owner's real-thing idea is
  learnt by a one-million-number network at one turn in ten and at one in twenty, and at both it costs the talk and
  the pictures from memory more than the marks allow. Whether a five-million-number network pays the same has not been
  run.
- Cost: 2 hours 19 minutes of the first machine, about USD 0.32. The machine holds pilot 8's and pilot 9's networks
  (sha256 in NOTE 2). It is not stopped yet: a chat program of the owner's is still open on it, so the stop waits
  for his word (NOTE 3, 08:04 UTC). Its results and logs are packed there in one archive (sha256 f015e3c6...).

## v1 pilot 8: a real thing and a drawing of it (the owner's idea of 15 December)     16 Dec 2026, 10:19 am Sydney (15 Dec 23:19 UTC)   status: done (01:46:35 UTC 16 Dec): V0, R1, R2, R3 hold; K1 fails. It tells a real thing from a drawing and draws its own clean drawing of it; the turns cost talk and never-practised pictures from memory. Next by the rule: half as many of these turns, with its own marks
- Pass marks: `pass_marks_v1_pilot8.txt`, written 23:19 UTC before any run.
- The idea: the owner sent a photograph of a fox beside a drawing of the same fox in the same pose, and asked whether
  the model could come to understand the difference and then try its own. A photograph is out of reach of a model with
  no eye for pixels; the idea fits its world of pen steps. A drawing is clean (`666888`); a real thing is the same
  legs, rough, with a bump in some legs (`68626888`).
- Text: `desk_world9.py` = world 4's text with two kinds of turn, about one turn in ten. `see`: steps are shown and it
  names them, calling a real thing real ("ru: a real small left corner going right."). `own`: it is shown a thing,
  most often a real one, and draws its own clean drawing of it ("ru: 666888"). Held-back things are shown only to test
  readers. Every real thing the text can make (2,613,920) reads back in one way only.
- The generator is `desk_world6.py` with switches that are off for worlds 6, 7 and 8: their texts and world 4's are
  unchanged to the character from commit e45ac69 (compared 23:17:59 UTC).
- Runs: set `pilot8_w9_cfb`, arm CFB, seeds 1, 2, 3, about a million numbers, 6,000 updates, rates 0.125 / 0.00032 /
  0.002: pilot 5's world-4 runs with the text changed and nothing else. Launch script `vast_v1_pilot8_16_dec.sh`.
- Marks: V0; K1 nothing else pays (pilot 6's, unchanged); R1 a drawing shown is named and not called real, 70 on the
  mean; R2 a real thing shown is called real and named, 50; R3 its own drawing of a real thing 50, and of a held-back
  real thing 25. Test text: 1,287 drawings and 1,154 real things to name, 712 real things to draw (80 held-back). No
  revision.
- It does not wait for pilot 7 and runs before it: nothing else new is beside these turns, so what they do and what
  they cost is read cleanly. Pilot 7's rule (the idea built on the picture's half's text if that half holds) stays as
  written and follows pilot 7.
- My chances, written before the run: V0 90, K1 40, R1 75, R2 40, R3 30, all five 8.
- Cost: about 1.5 s an update on that card, 2 to 2.7 hours, USD 0.28 to 0.38.
- On the machine (NOTE 1): folder `/workspace/hca_p8` of commit 84de7fe, eleven files' sha256 agree; selftests passed
  there 23:21:22 to 23:46:18 UTC. Started by a queue job at 23:59:58 UTC, twelve seconds after pilot 2's revision
  ended; three runs side by side from update 1 at 00:00:05 UTC, picture world 9. At update 500: 0.2534, 0.2604, 0.2525
  bits; 1.005 s an update (faster than I expected); 4,372 MiB each. About USD 0.24.
- A look, written before any run and not a mark: `circuit_v1_real_look.py` (commit 2a64019). A fixed list of 36 things
  (12 held-back pictures, 12 practised ones, 12 practised paths), each shown clean, shown real and asked for as the
  network's own drawing; the replies are sorted by which part went wrong (the word real, the name, the bumps copied or
  left in, other lengths, other legs). It runs after the three runs end.
- RESULT (NOTE 2, 02:14 UTC 16 Dec; digest `results/circuit_v1/pilot8_w9_cfb/digest.txt`, 16,573 bytes, sha256
  719cf958...706f; the runs 23:59:58 to 01:46:35 UTC, 1.004 to 1.011 s an update), seeds 1, 2, 3, against
  pilot5_w4_cfb in brackets where there is one.
  New kinds: a drawing shown, named and not called real 90.05, 87.57, 87.96; a real thing shown, called real and
  named 85.01, 87.44, 90.29 (held-back real things 50.28, 57.46, 72.38); its own drawing of a real thing 91.57, 88.90,
  89.47 (of a held-back real thing 63.75, 43.75, 51.25; of a drawing shown, a copy, 94.31, 91.26, 90.65; of a path
  77.53, 75.66, 71.54); things shown and named: shapes 92.24, 96.02, 94.26, paths 70.28, 55.12, 69.29.
  Old kinds: the five talk threads' mean 73.03 (78.92); "I don't know." 93.53 (93.88); practised pictures from memory
  94.40 (97.42); held-back pictures from memory 79.82 (91.39); held-back pictures named 85.81 (87.65); "Draw my
  picture." 92.43 (96.65; pilot 6 had 79.24).
- Verdicts: V0 pass; K1 fail (talk -5.89 where 4 is allowed; held-back pictures from memory -11.57 where 8 is); R1
  pass (88.53; 70 asked); R2 pass (87.58; 50 asked); R3 pass (89.98 and 52.92; 50 and 25 asked). Rule as written: V0
  holds and K1 fails, so these turns cost too much at this size as they are; the next step is fewer of them (one turn
  in twenty) with its own marks. `desk_world9.py` as it stands is not put to the owner for a full-size run. No revision.
- The look (`results/circuit_v1/pilot8_w9_cfb/real_look.json`, sha256 890a9710...1091; 36 things to each network, 108
  in all): a drawing shown named right 82, the real thing 83, its own drawing of the real thing 87. Of its 108 own
  drawings none has a bump in it. 14 of the 21 wrong ones are the right legs at a size next to the right one (9 of
  them held-back pictures); 7 have other legs (6 of those seed 2's). The word real: said for 101 of 108 real things
  and 4 of 108 drawings. The legs' letters are right 104 times in 108 with bumps and 104 without; the name is what
  goes wrong (36 of the 51 wrong names have the legs right).
- FINDINGS: the owner's idea works in the model's world at pilot size, bumps cost the naming one point and its own
  drawing two, and it never copies the roughness. What it pays: the talk threads that follow a thing as it changes
  (place 91.14 to 82.03, count 65.79 to 52.92, cups 78.75 to 72.66; fact and light do not move) and never-practised
  pictures from memory. Steps shown are not what broke "Draw my picture." in pilot 6 (79.24 there, 92.43 here). Not
  shown: whether the cost is the new turns or a tenth less practice at the old ones; nor what a full-size network pays.
- My chances against what happened: K1 40 (failed), R1 75, R2 40, R3 30 (all held). My guesses were far too low on the
  new turns (45 and 40 where 87.58 and 89.98 came) and 3 points too high on the talk.
- The look ran on the machine's processors from 01:49:29 to about 02:00 UTC, beside pilot 7's first updates, and
  slowed them (1.9 s an update over the first 500; 1.02 after). Cost of the pilot: about USD 0.25.

## v1 pilot 7: pilot 6's six new kinds split in two (the picture's three alone; the talk's three alone)     16 Dec 2026, 9:53 am Sydney (15 Dec 22:53 UTC)   status: done (05:29:56 UTC 16 Dec). Neither half can be carried at this size: K1 fails for both. Picture's set: V0, E1, E3 hold; K1, E2 fail. Talk's set: V0, T1 hold; K1, T2, T3 fail. My reading of pilot 6 holds (the talk's set keeps "Draw my picture.", the picture's loses it). Next by the rule: one kind at a time, or a larger network, which is the owner's to allow; put to him
- Pass marks: `pass_marks_v1_pilot7.txt`, written 22:53 UTC before any run. By pilot 6's rule.
- Texts: `desk_world7.py` (see, drew, choose) and `desk_world8.py` (sum, who, more): `desk_world6.py` with one new
  switch (ACTIVE) that leaves out the turns of kinds not asked; with all six asked world 6's text is unchanged to
  the character. 9.5% and 5.8% of turns are of a new kind (world 6: 14.8%).
- Runs: sets `pilot7_w7_cfb` then `pilot7_w8_cfb`, each arm CFB, seeds 1, 2, 3, about a million numbers, 6,000
  updates, rates 0.125 / 0.00032 / 0.002. Launch script `vast_v1_pilot7_16_dec.sh`.
- Marks (pilot 6's, unchanged, each asked of the set that has the kind): V0; K1 nothing else pays; the picture's set
  E1, E2, E3; the talk's set T1, T2, T3. Rule, each set by itself: V0, K1 and two of its three: that half can be
  carried at this size and the next step builds on its text (for the picture's half: the owner's idea of a real
  thing and a drawing of it). No revision.
- It also tests my reading of pilot 6: that what it last drew is a second picture beside the person's and the two
  get in each other's way. If so, the talk's set keeps "Draw my picture." and the picture's set loses it.
- Cost: about 1.5 s an update on that card, about 5 hours for both sets, USD 0.55 to 0.75.
- NOTE 1 (23:44 UTC): folder `/workspace/hca_p7` of commit e45ac69, twelve files' sha256 agree; selftests passed there
  22:55:16 to 23:34:14 UTC. Pilot 8 runs first on the same card (the owner's own idea; the card cannot hold two sets);
  this pilot's two sets start when it ends. Nothing of the pilot changes. By then I shall have seen pilot 2's revision
  and pilot 8's result; my chances were written before both.
- Started by the queue job at 01:46:36 UTC 16 Dec, one second after pilot 8 ended; the picture's set's three runs
  side by side from update 1 at 01:46:43 UTC, picture world 7. Pilot 8's look ran on the machine's processors beside
  its first updates and slowed them: 1.900 to 1.915 s an update over the first 500, 1.02 over the next 500 (read
  02:12:06 UTC). Nothing but its clock changes.
- THE PICTURE'S SET, RESULT (NOTE 2, 03:45 UTC; digest `results/circuit_v1/pilot7_w7_cfb/digest.txt`, 15,003 bytes,
  sha256 03ddf10b...f4df; the runs 01:46:36 to 03:42:43 UTC), seeds 1, 2, 3, against pilot5_w4_cfb in brackets.
  New kinds: steps shown and named 78.63, 84.21, 78.63 (shapes 89.26, 94.09, 90.74; paths 36.82, 45.35, 31.01;
  held-back things 45.24, 58.57, 50.48); what it last drew 51.49, 36.98, 53.15; its own choice drawn as said 98.17,
  98.49, 98.33.
  Old kinds: the five talk threads' mean 74.57 (78.92); "I don't know." 92.00 (93.88); practised pictures from memory
  87.22 (97.42); held-back pictures from memory 71.05 (91.39); held-back pictures named 85.05 (87.65); "Draw my
  picture." 85.24 (96.65; pilot 6 had 79.24, pilot 8 92.43).
- Verdicts for the picture's set: V0 pass; K1 fail (talk -4.35 where 4 is allowed; pictures from memory -10.20 and
  -20.34 where 5 and 8 are); E1 pass (80.49); E2 fail (47.21; 60 asked); E3 pass (98.33). Rule as written: its kinds
  cost too much at this size even alone; the next step for this half is one kind at a time, or a larger network,
  which is the owner's to allow. The owner's idea is not built on this half's text; it goes on by pilot 8's rule
  (pilot 9).
- FINDINGS so far: three kinds are learnt no better than six (80.49 / 47.21 / 98.33 against 80.16 / 46.65 / 99.13),
  and cost less than six but still too much. Most of the picture's memory lost here goes with the two kinds pilot 8
  does not have (what it last drew, its own choice): pilot 8 lost 3 and 12 points of pictures from memory, this set
  10 and 20. Whether the talk's set keeps "Draw my picture." is the test of my reading of pilot 6.
- THE TALK'S SET, RESULT (NOTE 3, 05:36 UTC; digest `results/circuit_v1/pilot7_w8_cfb/digest.txt`, 15,355 bytes,
  sha256 ddd4febd...08eb; the runs 03:42:44 to 05:29:56 UTC, 1.011 to 1.015 s an update), seeds 1, 2, 3, against
  pilot5_w4_cfb in brackets.
  New kinds: everything told about the person 71.85, 63.01, 63.50 (pilot 6's mean 49.50); who is in a room 20.58,
  56.82, 65.55; a count against a number 47.61, 32.75, 38.54; a count against another count 2.67, 1.33, 0.00.
  Old kinds: the five talk threads' mean 74.32 (78.92); "I don't know." 96.75 (93.88); practised pictures from memory
  95.89 (97.42); held-back pictures from memory 81.99 (91.39); held-back pictures named 84.46 (87.65); "Draw my
  picture." 94.05 (96.65).
- Verdicts for the talk's set: V0 pass; K1 fail (talk -4.60 where 4 is allowed; held-back pictures from memory -9.40
  where 8 is); T1 pass (66.12; 50 asked); T2 fail (47.65; 60 asked); T3 fail (39.63; 45 asked). Rule as written: its
  kinds cost too much at this size even alone; next for this half is one kind at a time, or a larger network, which
  is the owner's to allow.
- THE PILOT AS A WHOLE: each half alone costs the talk threads' mean about four and a half points (4.35 and 4.60),
  the six together 7.71. The talk's kinds cost the threads they are read off (place 91.14 to 82.04, count 65.79 to
  58.79); the fact thread and the cups do not move. The picture's memory is paid by the picture's half (practised
  pictures from memory 87.22) and not by the talk's (95.89). MY READING OF PILOT 6 HOLDS: "Draw my picture." is 94.05
  in the talk's set, 85.24 in the picture's, 96.65 without new kinds, 79.24 with six, and 92.43 in pilot 8 (steps
  shown, no second picture kept or chosen). Which of the two kinds does it (what it last drew, its own choice) these
  sets cannot say.
- A caution: never-practised pictures from memory fall in every set with any new kind (69.13, 71.05, 81.99, 79.82
  against 91.39), the talk's among them; each figure rests on 81 to 124 replies a seed and the reference is one set
  of three seeds. Part of that fall may be the reference standing high by chance. No second reference set has been run.
- What follows: put to the owner (he asked at 05:22 UTC how large the network could go for USD 200): more small sets,
  one kind at a time, or the kinds that held (steps shown and named, its own choice, everything told, his real thing
  and a drawing of it) in a richer text for a larger network after v1.1's result. Neither is started until he says.
- Cost of the pilot: 3 hours 43 minutes of the first machine, about USD 0.51.

## v1.1's full-size run (set run3): CFB on world 4's text (the picture and the legs said first, and paths)     16 Dec 2026, 8:51 am Sydney (15 Dec 21:51 UTC)   status: done (08:47:29 UTC 16 Dec): EVERY LINE HOLDS ON EVERY SEED (V0, B1 to B8, D1, D2). By its rule this network is v1.1. Since 16 Dec 13:49 UTC its networks are in the owner's private Hugging Face repository Bosonoo/hybrid-circuit-ai-v1.1 and on his computer (entries at the top of this log)
- Pass marks: `pass_marks_v1_run3.txt`, written 21:51 UTC before any run and before the timing run. Launch script
  `vast_v1_run3_16_dec.sh`. Arm CFB, about 5 million numbers, seeds 1, 2, 3 side by side, run 2's plan (56,000
  updates of 64 x 256), rates 0.125 / 0.00032 / 0.002. The code is commit eff0638's, the files pilot 5 ran from.
- THE TEXT DEPARTS FROM MY REGISTERED RULE, ON THE OWNER'S WORD. By the rules as written (pilot 5's, then pilot 4's)
  the text would be world 3's: world 4's set missed L1 by 0.01 of a point and world 5's failed L1 and L2. I put the
  three texts to the owner with the miss stated and recommended world 4's on the trial results (never-practised
  pictures 91.39 from memory and 87.65 named against 67.21 and 72.66; every bar line on every seed). He picked it
  on a question card between 21:45 and 21:51 UTC. The choice of text was not blind; the pass marks say so.
- Marks: v1's bar (V0, B1 to B8, each on every seed), D1 (better than v1 on never-practised pictures: 50 named, 30
  from memory, every seed) and D2 (the pilot's gain carries: each mean no more than 8 below 87.65 and 91.39).
- A timing run of 100 updates comes first. Guard: more than 1.20 s an update and it is not started without the
  owner's word (the second machine's ceiling is USD 20; about USD 8.9 will have been billed at the launch).
- Breakdown clause: bits a character not a number, or above 0.25 after update 2,000: all three stopped; one revision
  allowed (the same run without `--new`).
- Expected (corrected in NOTE 1, before any run): 0.60 to 0.75 s an update, 9.3 to 11.7 hours, USD 4.7 to 5.8. My
  first figure rested on 0.57 s for three small CFB runs alone on the card; alone they take 0.37 s.
- Timing run (NOTE 2), 22:22:16 to 22:23:29 UTC: 0.676, 0.679, 0.678 s an update; 7.72 GB each, 26,708 MiB on the
  card at its peak; the files' sha256 agree with the pass marks. Guard (1.20 s) not reached: 10.5 hours, USD 5.28.
- Launched by hand at 22:28:32 UTC: three side by side from update 1, picture world 4. About USD 8.7 billed at the
  launch; about USD 14.4 expected at the end. Watch at update 2,000 (breakdown clause), then every few hours.
- Watch at update 2,000 (NOTE 3; logs read 22:51:57 UTC): bits 0.1617, 0.1612, 0.1567, falling; the breakdown
  clause is not met. 0.659 s an update: practice ends about 08:43 UTC on 16 Dec. Bill USD 8.85 at 22:48 UTC.
- RESULT (NOTE 4, 09:07 UTC 16 Dec; digest `results/circuit_v1/run3/digest.txt`, sha256 b0be3886...). Seeds 1, 2, 3.
  V0 holds. B1 questions about things told 94.09, 92.05, 92.92. B2 the same 11 turns or more later 86.84, 80.92,
  85.53. B3 "I don't know." 99.90, 99.90, 99.97. B4 sessions of 30-48 turns 85.08, 82.09, 83.81. B5 the picture named
  99.53, 100.00, 100.00. B6 drawn again after a change 99.78, 93.06, 100.00. B8 11 of 11 replies the same after
  closing and opening. D1 held-back pictures named 96.30, 100.00, 100.00 and from memory 98.33, 94.17, 100.00. D2
  their means 98.77 and 97.50 against the pilot's 87.65 and 91.39.
- Against v1 (not the same test: v1 is on world 1's text), means, v1 first: told 86.60 and 93.02; 11 turns or more
  later 71.54 and 84.43; "I don't know." 95.83 and 99.92; long sessions 76.86 and 83.66; the picture named 90.54 and
  99.84; held-back pictures named 23.16 and 98.77, from memory 4.96 and 97.50. Against the pilot at a million numbers
  on the same text and test: told 80.38 and 93.02, the five talk threads 78.92 and 92.83.
- What carries it: links wiped at every line end, questions about things told 0.00 on every seed; bank cut 0.00; loop
  cut 60.70, 54.45, 50.66; reset line held shut, "I don't know." 23.60, 16.78, 17.93. The reset line pulls fully at an
  empty line (a new session) and almost never at other line ends: it learned to clear the links between sessions.
- The look (`claude_workbench/machine_logs/r3_look.txt`): all 192 drawings right, 16 of 16 in each of four groups on
  every seed (held-back pictures and their practised siblings, named and from memory).
- Thinnest places: B6 on seed 2 (93.06 where 90 is asked); seed 2's drawings from memory 11 turns or more after the
  picture was told, 70.37; legs never practised at any size on seed 1, 75.00. The choice of text was not blind, every
  test is of the text's own kind, and it is one small made-up world.
- Networks: `/workspace/v1_run3_nets.tar` on the second machine, 99,952,640 bytes, sha256 be0c9bca... (NOTE 4 has
  every file's). They are nowhere else yet: a download goes through the owner's computer and needs his yes. The three
  per-seed result files and the look's file are on the machine too, not here. The machine is not stopped: two chat
  programs of the owner's are open on it. Bill USD 14.02 at 09:06 UTC; his limit is USD 20; I stop it at about 19:00
  UTC if he has not answered.
- Cost of the run: 10.32 hours of the machine, USD 5.17.

## v1 pilot 6: can the small network see, know what it drew, choose, and answer from more than one fact?     16 Dec 2026, 8:35 am Sydney (15 Dec 21:35 UTC)   status: done (22:22 UTC): V0, E1, E3 hold; K1, E2, T1, T2, T3 fail. It sees and draws what it chose; six kinds at once cost its talk and its memory of the picture
- Pass marks: `pass_marks_v1_pilot6.txt`, written 21:35 UTC before any run. Text `desk_world6.py` (base: world 4).
- Runs: set `pilot6_w6_cfb`, arm CFB, seeds 1, 2, 3, about a million numbers, 6,000 updates of 64 x 256, rates
  0.125 / 0.00032 / 0.002: pilot 5's world-4 runs with the text changed and nothing else, on the same card.
- Marks: V0; K1 nothing else pays (talk within 4 points, "I don't know." within 5, practised pictures named 95 or
  more, practised from memory no more than 5 below, held-back named and from memory no more than 8 below); E1 sees
  (60 on every seed, 70 on the mean, held-back 40); E2 knows what it drew (60); E3 draws what it chose (85); T1
  everything told (50); T2 who is in a room (60); T3 a count against a number (45).
- Rule: V0, K1 and four of the six: the text is put to the owner for the next full-size run. No revision.
- Why on the second machine: its card has been free since 21:02 UTC while the full-size run waits for the owner's
  word on its text. If his word comes first, the full-size run starts when this pilot has ended (about 65 minutes).
- Cost: about USD 0.55 expected; USD 0.33 in fact (39 minutes: my estimate rested on a wrong speed).
- RESULT (NOTE 2; digest `results/circuit_v1/pilot6_w6_cfb/digest.txt`, 16,158 bytes, sha256 7ffe6c1d...5574), seeds
  1, 2, 3, against pilot5_w4_cfb in brackets where there is one.
  New kinds: steps shown and named 80.96, 83.88, 75.64 (shapes 93.63, 95.82, 88.46; paths 35.94, 41.41, 30.08;
  held-back things 49.00, 58.50, 44.00); what it last drew 44.23, 50.77, 44.95; its own choice drawn as said 98.66,
  99.33, 99.41; everything told about the person 54.53, 43.79, 50.17; who is in a room 50.26, 46.67, 44.36; a count
  against a number 43.80, 39.39, 43.53.
  Old kinds: the five talk threads' mean 71.21 (78.92); "I don't know." 88.93 (93.88); practised pictures from
  memory 80.37 (97.42); held-back pictures from memory 69.13 (91.39); held-back pictures NAMED 96.14 (87.65).
- Verdicts: V0 pass; K1 fail (talk -7.71, pictures from memory -17 and -22); E1 pass; E2 fail; E3 pass; T1 fail by
  half a point; T2 fail; T3 fail. Rule: the kinds that held go to a split pilot (the picture's three alone, the
  talk's three alone) with its own marks. No revision.
- FINDINGS: it sees (names a shape shown 93%; long paths 36%) and draws what it says it chose (99%). The new picture
  kinds help drawing: never-practised pictures named go from 87.65 to 96.14 on every seed. What it pays with is
  memory: "Draw my picture." 96.65 to 79.24, the fact thread 85.82 to 69.18. Not shown: that the kinds are wrong or
  that a larger network could not carry them.

## desk_world6.py: a text for after v1.1, with six new kinds of turn     16 Dec 2026, 7:36 am Sydney (15 Dec 20:36 UTC)   status: written and self-tested; pilot 6 registered 21:35 UTC (next entry)
- Why: v1 and v1.1 answer about one thing at a time, never look at a drawing, do not know what they have drawn and
  never choose. The owner's aim is a companion that sees, draws with intent of its own and talks back and forth.
- The text: `desk_world6.py`, built on `desk_world4.py`'s (the base is one line to change). About one turn in seven
  is of a new kind: `see` ("What is this: 666888?" "ru: a small left corner going right."), `drew` ("What did you
  draw?" "I drew a big left square going right."), `choose` ("Draw something." "Here is a big zigzag going up:
  ruru: 6666..."; its own choice, scored from after the picture it says), `sum` ("What do you know about me?" "Your
  dog's name is Rex and you live in Perth."), `who` ("Who is in the kitchen?" "Ben is in the kitchen."), `more`
  ("Do I have more than three apples?" "You have five apples, so yes."; the count is said before the yes or no,
  after pilot 4's finding).
- A new turn is one more turn of its session, so the old kinds of turn are the base text's own with new turns set
  between them; with no new turn the text is `desk_world4.py`'s to the character. `desk_world2.py` has one hook for
  this and the texts of worlds 2 to 5 are unchanged (fingerprints of five readers and their reply tables).
- Checks passed on my machine: `desk_world2.py` to `desk_world6.py` (ten items each), `circuit_v1_long.py` (eight
  items, picture world 6 run end to end as a toy, 20:32 UTC), `circuit_v1_chat.py` (five items, 20:33 UTC),
  `circuit_v1_heldback_look.py` (two items). The new kinds are scored apart: no older figure counts them.
- Next: its pilot (the entry above), which runs on the second machine's card and not on the first as first planned
  (`vast_v1_pilot6_16_dec.sh`).

## ChatGPT's branch read for leads     16 Dec 2026, 6:35 am Sydney (15 Dec 19:35 UTC)   status: done; nothing merged
- The owner offered at 18:59 UTC to ask ChatGPT to share its results, and wrote at 19:31 UTC that it had pushed.
  `chatgpt-v1` is at f8c1c33 (19:27 UTC), 179 commits past f522bcf. Read as data: `shared_board/chatgpt/round2/LEADS.md`,
  `STATUS.md`, `round2/COSTS.md`, `REVIEW.md` and the head of `round2/CASCADE.md`. Nothing copied into this branch.
- DW1: its own networks taught `desk_world.py`'s pen-step world from scratch with whole words draw never-practised
  pictures from memory 47.54% (circuit) and 60.42% (GRU) of the time on short visits. Pilot 4 here reaches 64 to 67%
  on the wider world at a million numbers. Two routes to the same place.
- DW1R: every step after the first read as a turn relative to it. One run drew 120 of 121 never-practised pictures
  from memory, the other two 0 and 2. Strong and unstable. Pilot 5 here (legs said before the steps) is a steadier
  form of taking the legs apart from the size; relative turns are what to try next if it falls short.
- O1/O1R: a lesson on frozen weights wiped earlier skills until old material was rehearsed with it. v1 is taught
  everything in one text, so this has not arisen; it will if v1 is ever extended by lessons.
- B1: tracing passes alone (98%) and fails straight after speech (0%). Test a skill inside sessions, as v1's are.
- CP1/FP1 (the owner's changing-link idea, links between the nodes with a local rule): two associations chained
  383, 382, 382 of 384 where GRUs get 0; fades over 32 quiet ticks; an earlier name is lost when a second role is
  named (7.92% right). Here the same idea is CL6's bank of links, which holds over many turns. A part that chains
  facts is a candidate for questions that need two facts.

## v1 pilot 5: legs said before they are drawn, and paths named by their legs     16 Dec 2026, 5:27 am Sydney (15 Dec 18:27 UTC)   status: done (21:02 UTC). World 4's set: V0, L2, L3 hold, L1 misses by 0.01 of a point. World 5's set: L1 and L2 fail
- Pass marks: `pass_marks_v1_pilot5.txt`. Texts: `desk_world4.py` (legs first, and paths) and `desk_world5.py` (legs
  first, no paths); both are `desk_world2.py`'s generator with switches on (off, its text and world 3's are unchanged
  to the character). Launch script: `vast_v1_pilot5_16_dec.sh`.
- Why: the look at pilot 2's networks (its NOTE 4). Asked for a never-practised picture they keep the size and the
  direction, get the first leg right and the later legs wrong: a leg short, or a turn the other way. A shape's legs
  do not depend on its size, but as steps they are tangled with it.
- The change: every drawing says its legs first, a letter a leg: "Draw a big left square going right." is answered
  "ruld: 666666888888444444222222". With paths, half the outright requests name the legs and no shape: "Draw a
  small path going up, right, up, left." is answered "urul: 888666888444" (124 runs of one to five legs; 381 runs of
  steps practised where there were 112; 15 runs of legs held back at every size).
- Marks against pilot 4's set of the same arm: held-back pictures named 15 points up on the mean (L1); from memory
  no worse (L2); talk and practised named pictures do not pay (L3); paths never practised drawn at least half as
  often as practised ones (P1, decides nothing). My chance that L1 to L3 all hold: 25% with paths, 20% without.
- Rule: the full-size run waits for world 4's set; its text is world 4 if the marks hold there, else world 5 if
  they hold there, else by pilot 4's rule.
- RESULT, world 4's set with CFB (NOTE 1; digest `results/circuit_v1/pilot5_w4_cfb/digest.txt`, 11,805 bytes, sha256
  a321075d...938f). Legs first and paths / pilot 4 (pilot4_w3_cfb): held-back pictures named 87.96, 87.96, 87.04 /
  73.68, 81.58, 62.72; held-back pictures from memory 95.00, 90.00, 89.17 / 67.21, 72.95, 61.48; practised pictures
  from memory 98.28, 95.22, 98.77 / 98.34, 99.11, 91.96; drawn again after any change 98.66, 94.18, 97.54 / 95.64,
  96.33, 86.24; the five talk threads' mean 78.92 / 77.71. Paths: practised 98.24, 98.38, 99.05; practised legs at a
  held-back size 87.06, 94.12, 87.06; legs never practised 45.00, 28.33, 61.67.
- Verdicts: V0, L2 and L3 pass. L1 fails by the letter: the mean of held-back pictures named is 14.99 points above
  pilot 4's where 15 was asked (284 of 324 against 497 of 684; one more right drawing would have cleared it). P1
  fails (it decides nothing).
- At a million numbers and 6,000 updates this set holds every line v1 was read against, on every seed (B1 to B8).
- By the rule as written world 4's text is not chosen; world 5's set is read next, then pilot 4's rule (world 3).
  I think that is the wrong choice here (L1's 15 points were set against a pilot-4 figure I expected near 46; it
  came out at 72.66) and have put it to the owner, with the miss stated. Nothing starts on world 4's text without
  his word.
- The look: held-back pictures named 42 of 48 (pilot 4: 36), from memory 44 of 48 (35). The legs said first were
  right 48 and 47 times of 48. What is left is mostly the length of the legs.
- RESULT, world 5's set with CFB (NOTE 2; digest `results/circuit_v1/pilot5_w5_cfb/digest.txt`, 10,497 bytes, sha256
  4176667a...e3e2). The legs without the paths / pilot 4: held-back pictures named 70.98, 66.96, 68.75 / 73.68,
  81.58, 62.72; held-back pictures from memory 60.33, 63.64, 46.28 / 67.21, 72.95, 61.48; drawn again after any
  change 90.51, 94.68, 87.04 / 95.64, 96.33, 86.24; the five talk threads' mean 77.41 / 77.71.
- Verdicts: V0 and L3 pass. L1 fails (3.76 points below pilot 4's where 15 above was asked). L2 fails (10.46 points
  below where a fall of 3 was allowed).
- FINDING: the legs help only with the paths. Without them the network says the right legs (45 and 46 times of 48
  in the look) and then, a third of the time, does not draw them: it draws another shape's steps or the right legs
  at mixed lengths. With the paths, where no shape's name helps, the steps follow the legs said: 87.65 named and
  91.39 from memory against 68.90 and 56.75.
- By the rules as written the full-size run is now CFB on world 3's text (pilot 4's rule), the weakest of the three
  for a never-practised picture. I have recommended world 4's text to the owner, with its miss of my rule by 0.01 of
  a point said plainly, and asked him which to use (21:07 UTC). Neither is started until he says.

## CL5: clumps that keep nothing (lookup cells, a transformer, a plain network) inside the cascade     16 Dec 2026, 4:46 am Sydney (15 Dec 17:46 UTC)   status: closed; no clump helps here
- Pass marks: `pass_marks_cl5_clumps.txt`, NOTE 1. Digest: `results/circuit_lang5/digest.txt` (13,397 bytes, sha256
  3d8750dc...60c3). The owner's question of 15 Dec: can clumps of transformers be mixed into the circuit?
- Nine runs at a million numbers, 6,000 updates, seeds 1-3, against CL3's cascade C. Each clump sits between
  layers 2 and 3, keeps nothing from beat to beat, and is paid for with narrower layers (175 cells down to 151-155).
- Questions about things told, fresh sessions from rest: C 56.14, 55.85, 53.95 (mean 55.31); CA (attention built
  from circuit parts) 54.13, 50.94, 51.68 (52.25); CT (a small transformer) 55.38, 51.15, 50.66 (52.40); CM (a plain
  network) 53.66, 52.11, 54.83 (53.53). Below C on eight of nine runs. A1, T1, D1, A2, T2 and F1 fail; V0, A3
  and B1 pass.
- The lookup cells do learn to look up (each head puts 90-94% on one slot); it is not what the replies miss. They
  miss things held over turns: told 11+ turns back, C 21-27% right, the clump arms 19-25%.
- Beside CL6: links that remember cost the same share of the numbers and took the same cascade from 55.31 to
  79.49. A part that remembers gains 24 points; a part that only computes loses 2-3.
- By rule 4 no clump goes into v1.1, and the loop version is not built. Not settled: real text, with far more to
  look up; lookup cells would be the form to try first there.

## v1 pilot 4: say the picture, then draw it (from memory)     16 Dec 2026, 4:51 am Sydney (15 Dec 17:51 UTC)   status: done (20:02 UTC); every mark holds for CF's set and for CFB's
- Pass marks: `pass_marks_v1_pilot4.txt`. New text: `desk_world3.py`, which is `desk_world2.py`'s generator with one
  switch on (with it off that text is unchanged to the character). Launch script: `vast_v1_pilot4_16_dec.sh`.
- The change: asked "Draw my picture.", the reply says the picture and then draws it on the same line: "Your picture
  is a big left square going right: 666666888888444444222222". Saying the picture is what memory already does in
  parts (pilot 2); drawing a picture just said is what the named request already does. Such a reply is right only
  if words and steps both are.
- What runs: pilot 2's three wider-world runs with the text changed and nothing else (CF, a million numbers, 6,000
  updates, seeds 1-3), about 35 minutes; and the same with CFB beside them if pilot 3's rule picks CFB.
- Marks, each against the same seed's run without the change (pilot2_w2): practised pictures from memory at or
  above it on every seed and 10 points up on the mean (S1; without: 39.62, 31.87, 38.38); held-back pictures from
  memory 8% or more on every seed and 15% on the mean (S2; without: 3.23, 2.42, 2.42); talk and named pictures do
  not pay (S3). My chance that all hold: 40%. No revision.
- Rule: the marks hold for the arm pilot 3's rule picks: v1.1's full-size run is that arm on this text. Otherwise
  none starts on it by itself.
- RESULT, CF's set (NOTE 1 of the pass marks; digest `results/circuit_v1/pilot4_w3/digest.txt`, 9,957 bytes, sha256
  a563cf2b...445f). Seeds 1, 2, 3, with the picture said first / without (pilot2_w2): practised pictures from
  memory 89.03, 88.01, 94.90 / 39.62, 31.87, 38.38; held-back pictures from memory 67.21, 56.56, 69.67 / 3.23, 2.42,
  2.42; held-back pictures named 67.11, 72.81, 73.25 / 59.23, 46.35, 32.62; practised pictures named 99.80, 98.85,
  99.80 / 99.87, 98.53, 98.73; the five talk threads' mean 74.08 / 75.22. V0, S1, S2 and S3 pass.
- What it shows: the picture's parts were in memory; what was missing was a way from memory to the pen. Saying
  the picture gives one. The look (48 requests each way): from memory the words said first were right 48 times of
  48 for held-back pictures and the steps were theirs 38 times; named, 35 of 48. What is left is the steps of a
  picture never drawn in practice, whether its words are read or said: pilot 5's subject.
- At this small size the bar's drawing lines are near: named (B5, 90 asked) 95.42, 95.36, 96.24; drawn again
  after any change (B6, 90 asked) 88.30, 85.09, 93.12.
- By the rule a full-size run on this text is now called for (CFB if its set holds too, else CF), unless pilot 5's
  rule puts world 4's or world 5's text in its place.
- RESULT, CFB's set (NOTE 2; digest `results/circuit_v1/pilot4_w3_cfb/digest.txt`, 10,385 bytes, sha256
  2c141af4...b883). With the picture said first / without (pilot3_w2): practised pictures from memory 98.34, 99.11,
  91.96 / 54.62, 71.00, 67.88; held-back pictures from memory 67.21, 72.95, 61.48 / 2.42, 9.68, 8.06; held-back
  pictures named 73.68, 81.58, 62.72 / 38.20, 59.66, 24.89; the five talk threads' mean 77.71 / 76.62; "I don't
  know." 93.22, 90.95, 94.87. V0, S1, S2 and S3 pass. This pilot's answer: CFB on `desk_world3.py`'s text.
- At a million numbers and 6,000 updates CFB on this text is at v1's bar on all but one line: B1 to B5 and B8 hold
  on every seed; B6 (drawn again after any change) is 95.64, 96.33, 86.24 where 90 is asked. v1, five times the
  size with nine times the practice, misses B5 and B6.
- The look at the CFB networks reads as CF's: held-back pictures from memory 35 of 48, the words said first right
  48 times of 48; named 36 of 48. What fails is the steps of a picture never drawn.

## v1 pilot 3: is the bank with a loop and a reset line a better network for v1.1?     16 Dec 2026, 4:08 am Sydney (15 Dec 17:08 UTC)   status: done (18:42 UTC); every mark holds; v1.1's arm is CFB
- Pass marks: `pass_marks_v1_pilot3.txt`. `circuit_v1_long.py` takes `--new`, the starting rate of the loop cells' and
  the reset line's numbers (selftest, 8 items). Launch script: `vast_v1_pilot3_16_dec.sh`.
- What runs: pilot 2's six runs with the arm changed and nothing else: CFB (CF with 48 loop cells and a reset line a
  head in its bank), a million numbers, 6,000 updates, rates 0.125 / 0.00032 / 0.002 (CL7's revision), seeds 1-3 on
  picture world 1 and on picture world 2. Six pairs with pilot 2's CF runs. About 75 minutes, USD 0.65.
- Marks, on the mean gap over the six pairs (CFB less CF): told 0 or above and (11 turns or more +5, or the
  worked-out threads +3) (C1); "I don't know." 90% on each CFB run (C2); practised pictures named -1 or above and
  "Draw my picture." -3 or above (C3); from rest and carried on agree (V0). My chance the arm comes out CFB: 35%.
- Rule for v1.1's full-size run with both pilots in: the arm is CFB if V0, C1, C2, C3 hold, else CF. The text is the
  wider picture world if pilot 2's two held-back marks hold for that arm's own runs (CFB first, then CF); if they
  hold for neither, no full-size run starts by itself.
- Also new: `circuit_v1_heldback_look.py`, a look (not a mark) at what a network draws for its held-back pictures.
  v1 keeps the size and the direction asked for and draws another shape (15 of 16 wrong named pictures); pilot 2's
  NOTE 2.
- RESULT (NOTE 1 of the pass marks; digests `results/circuit_v1/pilot3_w1/digest.txt`, sha256 ad283fbc...ee1f, and
  `pilot3_w2/digest.txt`, sha256 912d92f0...1c7d). Mean gaps over the six pairs, CFB less CF: questions about things
  told +2.95; 11 turns or more later +10.01; the worked-out threads +0.02; "I don't know." +20.88 (CFB 91.01 to 97.81
  on all six); practised pictures named +0.07; "Draw my picture." +21.05. V0, C1, C2 and C3 pass. The arm is CFB.
- Per seed, wider world, CFB / CF: told 82.54, 78.02, 76.31 / 76.05, 73.36, 76.18; practised pictures from memory
  54.62, 71.00, 67.88 / 39.62, 31.87, 38.38; the whole picture said after a change of one word 94.65, 85.47, 90.31 /
  64.78, 66.90, 70.53; held-back pictures named 38.20, 59.66, 24.89 / 59.23, 46.35, 32.62; from memory 2.42, 9.68,
  8.06 / 3.23, 2.42, 2.42.
- What it shows: a better memory (it keeps longer, says "I don't know." to what it was not told, draws its picture
  from memory far more often), not a way of putting a picture together, and not better working-out. Pilot 2's W1 and W2
  fail for CFB too, so the text of the full-size run is for pilots 4 and 5 to decide. Both now run with CFB.

## v1 is named: run 2's network. What comes next is v1.1     16 Dec 2026, 03:02 Sydney (15 Dec 16:02 UTC)   status: decided by the owner
- 16:02 UTC, the owner: "lets call this v1". v1 is run 2's network as it stands (CF, 5,004,047 numbers, seeds 1-3):
  six of the bar's eight lines hold on every seed; the two drawing lines miss on the eight held-back pictures
  (`pass_marks_v1_run2.txt`, NOTES 3 and 4). 16:12 UTC, the owner: "just continue with v1.1 and trying to make it
  better". He was to upload v1 to Hugging Face himself; on 16 Dec at 00:31 UTC he asked Claude to (below).
- The networks: `v1_run2_nets.tar`, 93,798,400 bytes, sha256 28cc1273...fecc1 (three network files, three result
  files, the digest). Copies on the second rented machine, on the owner's computer (outside the repository) and
  in Claude's workspace. No network file is in the repository.
- Run 1 (the network without links at full size) is not carried on; run 2's mark A1 is not judged
  (`pass_marks_v1_run1.txt`, NOTE 5).
- ON HUGGING FACE since 16 Dec 00:53 UTC (`pass_marks_v1_run2.txt`, NOTE 5): private model repository
  `Bosonoo/hybrid-circuit-ai-v1` with the three whole network files, the three result files and the digest, a model
  card (what v1 is, how to run it, the bar and the figures, the limits), `setup_v1.py` (checks every sha256 and puts
  the files where the scripts look) and `SHA256SUMS`. The instructions were followed from a fresh clone and an empty
  home folder before the upload, and Hugging Face's record gives the networks' sha256 as recorded here. The card, the
  script and the sums are also in `lane_bench/hf_v1/`. Making it public and the licence of the network files are the
  owner's to say.
- v1.1's first step is the drawing gap: the entry below.

## v1 pilot 2: does a wider picture world teach it to put a picture together?     16 Dec 2026, 02:56 Sydney (15 Dec 15:56 UTC)   status: done; the one revision (12,000 updates) ended 23:59:47 UTC 15 Dec: V0, W3, W4 hold; W1 fails on one seed, W2 fails. Twice the practice teaches the networks to keep their picture, not to put one together. Nothing starts from it
- Pass marks: `pass_marks_v1_pilot2.txt`. New text: `desk_world2.py` (selftest, 9 items). `circuit_v1_long.py` and
  `circuit_v1_chat.py` now keep a picture world for each set of runs (selftests of 8 and 5 items pass; sets made
  before today open as before). Launch script: `vast_v1_16_dec.sh`.
- Why: run 2 misses the bar's two drawing lines only on the eight pictures held back from practice. It draws every
  practised picture and has learned each one whole. In `desk_world.py` a held-back picture differs from a practised
  one in its size alone, and there are two sizes, so learning 56 pictures by heart cost no more than learning what
  "big" does.
- The wider world: four sizes (tiny 2, small 3, medium 4, big 6 steps a leg): 128 pictures, 16 held back, each one's
  shape and direction practised at three other sizes. The picture can be changed one word at a time ("Make it big.",
  "Make it go left.", "Make it a zigzag."), the reply saying the whole picture as it now is, and asked about one word
  at a time ("How big is my picture?"). The five talk threads, the symbols and the pen steps are unchanged.
- What runs: CF (run 2's kind of network) at a million numbers, 6,000 updates of 64 x 256, CL6's rates, no search:
  seeds 1-3 on the old world (set `pilot2_w1`) and seeds 1-3 on the wider one (`pilot2_w2`), six side by side.
  Nothing but the text differs. About an hour, about USD 0.60.
- Marks (wider world, every seed): held-back pictures drawn when named 50% or more, and the mean 20 points above the
  old world's (W1); from memory 30% or more, and 15 above (W2); the whole picture said right after a change of one
  word 80% (W3); the talk threads' mean within 4 points of the old world's and practised pictures named 95% (W4);
  from rest and carried on agree (V0). My chances: W1 55%, W2 35%, W3 60%, W4 65%.
- Rule, written first: W1 and W2 hold: run 3 at full size on the wider world, with its own pass marks. W1 only: the
  owner hears the choices. W1 fails: no full-size run on it. One revision (12,000 updates) only if the wider
  world's networks draw under 70% of practised pictures from memory on every seed.
- RESULT at 6,000 updates (NOTE 3; digests `results/circuit_v1/pilot2_w1/digest.txt`, sha256 6daa73c1...ee5a, and
  `pilot2_w2/digest.txt`, sha256 bde3a849...3977). Seeds 1-3, old world / wider world.
  Held-back pictures named: 14.55, 0.00, 11.74 / 59.23, 46.35, 32.62 (means 8.76 / 46.07). From memory: 0, 0, 0 /
  3.23, 2.42, 2.42. Practised pictures named: 99.3-99.8 / 98.5-99.9; from memory 59.27, 70.01, 60.09 / 39.62,
  31.87, 38.38. Told 74.37, 78.66, 74.63 / 76.05, 73.36, 76.18. Wider world: the whole picture said after a change
  of one word 64.78, 66.90, 70.53, as often when the result is a held-back picture (62.6-64.9) as a practised one.
  W1 fails on its floor (50 on every seed), W2 and W3 fail, W4 and V0 pass.
- What it shows: more sizes and one-word changes do teach the drawing of a never-practised picture when it is
  named. From memory nothing is put together, though in words memory holds the picture in parts. The revision
  (rule 4: practised pictures from memory are under 70% on every seed) asks whether longer practice is enough;
  pilot 4, above, asks whether saying the picture first is.
- THE REVISION at 12,000 updates (NOTE 5; three runs at a time on the first machine, 18:01:41 to 23:59:47 UTC; digests
  `results/circuit_v1/pilot2_w2_u12000/digest.txt`, sha256 be88d643...7890, and `pilot2_w1_u12000/digest.txt`, sha256
  cb8711f2...72ab). Seeds 1-3, old world / wider world. Held-back pictures named: 26.76, 0.00, 15.49 / 51.50, 40.34,
  55.79 (means 14.08 / 49.21; at 6,000: 8.76 / 46.07). From memory: 0, 0, 0.83 / 6.45, 0.81, 24.19. Practised pictures
  from memory: 77.69, 83.35, 81.58 / 53.62, 55.88, 84.00 (wider world at 6,000: 36.62 on the mean). Wider world: the
  whole picture said after a change of one word 87.59, 91.32, 93.95. Talk threads 81.37 / 79.97. V0, W3 and W4 pass;
  W1 fails on seed 2's floor (50 on every seed) with its gap held (35.13 where 20 was asked); W2 fails (30 on every
  seed; gap 10.21 where 15 was asked).
- What the revision shows: more practice makes the wider world's networks keep their picture (in words 85, after a
  change of one word 91) and does not make them put a never-practised one together (named 46 then 49; from memory 3
  then 10, nearly all one seed). The form of the text did that instead: the picture said first (pilot 4: 72.66 named,
  67.21 from memory) and the legs said first with paths (pilot 5: 87.65 and 91.39), both at 6,000 updates with arm
  CFB. By rule 3, and by pilot 4's clause for a full-size run already started, nothing starts from this result.

## CL4: a longer practice stretch (16 readers x 1,024 characters)     16 Dec 2026, 02:25 Sydney (15 Dec 15:25 UTC)   status: done; it brings nothing
- NOTE 2 of `pass_marks_cl4_practice_window.txt`. Told, seeds 1-3: C 57.51, 49.75, 54.10 (short stretch: 56.14,
  55.85, 53.95); CH 59.83, 60.96, 58.21 (61.53, 58.77, 59.90). 11 turns or more: C 24.44, 20.00, 26.11; CH 21.67,
  30.00, 27.22. W1, W2, X1, X2 fail; V0 and W3 pass. The build keeps 64 x 256. What keeps a told thing over many
  turns is the links (CL6), not the length of the stretch.

## CL7: links that loop (read, work out, write back; and a reset line)     15 Dec 2026, 07:36 UTC   status: done, revision in (16:43 UTC): with its numbers stepping faster the loop is used and CFB beats CF on every mean, but two marks still miss on seed 3, so by the rule it stays CF
- Pass marks: `pass_marks_cl7_links_that_loop.txt`. Script: `circuit_lang7.py` (selftest, 9 items, passes on the processor).
- Why: CL6's own sample sessions show what its links cannot do. After "I swap the left cup and the right cup." the
  ball is still under the left cup; after "I get two more apples." there are still three; asked where it lives
  without being told, it names a town. By thread CF is right 81-90% on things only looked up (names, rooms) and
  63-77% on things a rule has changed (cups, counting; the light 68-92%); "I don't know." 78-80%.
- Cause 1: nothing the bank reads can reach what it writes (it is written from layers 1-2 and read by layers 3-4).
  Built: 48 loop cells in the bank that read the bank's outputs of the beat before and drive its key lines, value
  lines and write strengths on the next beat. They drive nothing at the start, so the arm starts out as CF.
- Cause 2: a link written in an earlier session is still there in the next. Built: a reset line a head that pulls
  the head's links towards rest, only where a line ends, trained, starting almost shut.
- Arms CFL (loop), CFR (reset line), CFB (both), three seeds each, a million numbers, against CL6's CF seed for seed.
  No rate searched. Added tests: the loop cut, and the reset line held shut.
- Marks: worked-out threads 8 points above CF's (L1) and 8 lower with the loop cut (L2); "I don't know." 90% or more
  (R1) and 5 lower with the reset held shut (R2); told no more than 2 below CF's (T1). My chances: about one in
  three for L1 and for R1.
- RESULT (NOTE 2; digest `results/circuit_lang7/digest.txt`, sha256 fbb31262...7abd). Seeds 1-3.
  "I don't know.": CFR 95.88, 98.40, 93.08; CFB 94.16, 84.84, 91.08 (CF 77.55, 79.70, 78.72). The reset line pulls
  0.94-0.99 on an empty line and 0.002-0.010 on other line ends (0.14 for CFB seed 2). Held shut: 6-41%.
  Worked threads (mean of cups, counting, light): CFB 74.24, 74.91, 72.36; CFL 75.16, 72.71, 72.00 (CF 68.78, 70.95,
  79.52). With the loop cut CFL loses 8-17 points, nearly all on the light; the swap and the count are still wrong.
  Told: CFB 80.10, 80.09, 78.93; CFL 80.61, 78.31, 78.51; CFR 82.09, 78.47, 80.07 (CF 78.04, 76.67, 83.77).
  R1 and R2 pass for CFR. L1 fails for both arms with the loop. T1 fails for all three on seed 3 (CF's seed 3 is 7
  points above its seed 2: a 2-point allowance against the same seed was tighter than the seeds allow).
- The revision (NOTE 1 written before any result was read; NOTE 3): the loop cells' share of the key lines' drive is
  0.084-0.094 on every seed, under 0.10, so CFB and CFL run once more with the new numbers at 0.002
  (`circuit_lang7r.py`), six runs since 15:24:53 UTC.
- THE REVISION'S RESULT (NOTE 4; digest `results/circuit_lang7r/digest.txt`, sha256 49bd7150...84a4). Seeds 1-3.
  CFB: told 84.27, 82.77, 80.14 (CF 78.04, 76.67, 83.77); worked 81.76, 76.86, 74.85 (CF 68.78, 70.95, 79.52);
  "I don't know." 98.37, 93.70, 99.11; 11 turns or more 66.11, 68.33, 60.56 (CF 51.67, 46.67, 63.89); long sessions
  74.11, 72.55, 68.02 (CF 64.87, 63.19, 71.87); fewer bits a character on every seed. Loop cut: worked 56.84, 35.97,
  25.97. CFL: told 80.06, 78.66, 79.03; worked 74.08, 73.20, 71.17; "I don't know." 91.02, 91.17, 92.62.
  Marks: L2, R1, R2 and V0 pass for CFB; T1 and L1 fail for both arms, each time on seed 3 alone (CF's seed 3 is its
  best by 6-7 points). THE RULE: stays CF. Means over seeds, CFB against CF: told 82.39 / 79.49, worked 77.82 /
  73.08, "I don't know." 97.06 / 78.66, 11 turns or more 65.00 / 54.08, long 71.56 / 66.64.
- What it shows: the loop was starved at 0.00032 a step, not useless. Whether CFB at these rates is the better
  network for v1.1 is asked afresh, on the picture text and with marks on means: v1 pilot 3, above.

## v1 run 2: the cascade with the owner's links, at full size     15 Dec 2026, 06:54 UTC   status: done (ended 14:49:40 UTC): six of the bar's eight lines hold on every seed; the two drawing lines miss
- Pass marks: `pass_marks_v1_run2.txt` (06:54 UTC, NOTE 1 at 07:03). The one revision run 1's marks allow, brought
  forward: run 1 with one part changed. Network CF (cascade + bank of 6,144 links, no memory cells) at about five
  million numbers, `desk_world.py`'s text, run 1's plan (28,000 + 28,000 updates, the second stage decided by CL4),
  circuit rate 0.125, the bank's own rate 0.00032. Three seeds side by side: 0.50 s an update, 7.37 GB each.
- Marks: `V1_SPEC.md`'s bar on every seed, and A1: 5 points above run 1 on every seed.
- A half-way reading is taken from the saved places when stage 1 ends (`circuit_v1_long.py peek`); a finished run
  or a saved place can be typed to with `circuit_v1_chat.py`, which shows what it draws.
- RESULT (NOTE 3; digest `results/circuit_v1/run2/digest.txt`, sha256 2c380be0...0307). CF, 5,004,047 numbers,
  seeds 1-3. Told 83.84, 85.45, 90.52 (B1 75: pass). 11 turns or more 69.10, 67.42, 78.09 (B2 50: pass). "I don't
  know." 96.02, 94.96, 96.52 (B3 90: pass). Sessions of 30-48 turns 73.38, 76.20, 81.00 (B4 60: pass). From rest
  and carried on agree; closed and opened again the same (V0, B8: pass).
  Named picture 94.22, 89.60, 87.80 (B5 90: fail). Its picture again after a correction 85.03, 84.23, 82.04 (B6 90:
  fail). Both misses are the eight held-back pictures: practised ones are drawn 100% when named and 93-97% from
  memory; held-back ones 53.05, 15.49, 0.94 named and 0.00, 14.88, 0.00 from memory.
  "Draw my picture." 85.02, 85.12, 81.61 (pilot without links at a million numbers: 34-36). Links wiped: told 0.
- No half-way reading was taken (the owner's computer was off from 07:50 to 15:11 UTC).

## CL6: links that remember (the owner's memristor idea of 15 December)     15 Dec 2026, 06:54 UTC   status: done; every mark passes
- The idea: connections that act like memristors, so that what passes through a link lingers there. My reading,
  built once: a bank of links between layers 2 and 3 of the cascade (4 heads, 64 key lines and 24 value lines a
  head, 6,144 links). Each beat the key lines compete; the head reads the voltages held on the active lines through
  a divider; and the links on the lines active the beat before move towards the value lines (the character arriving
  now). So a link holds what came next the last time the circuit was where it is now. The links' voltages are part
  of the state, carried, saved and put to rest with the cells' charges: one network, one state.
- Pass marks: `pass_marks_cl6_link_memory.txt` (05:34 UTC). Script: `circuit_lang6.py` (selftest of nine items, on
  the card too: a stretch read whole, in two parts and beat by beat agrees to 2e-06; nothing reaches back).
- Arms CF (cascade with the bank) and CFH (with memory cells too), a million numbers, three seeds, against CL3's C
  and CH. Two more tests: the links wiped at every line end, and the bank cut.
- RESULT (NOTE 2; digest `results/circuit_lang6/digest.txt`, sha256 d208b84d...13d9). Questions about things told,
  seeds 1-3: CF 78.04, 76.67, 83.77 (mean 79.49) against C 56.14, 55.85, 53.95 (55.31); CFH 77.38, 72.50, 77.42
  (75.77) against CH 61.53, 58.77, 59.90 (60.07). Eleven turns or more after the telling: CF 51.67, 46.67, 63.89
  against C 25.00, 26.67, 21.11. Sessions of 30-48 turns: CF 64.87, 63.19, 71.87 against C 41.63, 41.18, 40.52.
  Bits a character lower than C's and CH's on every seed. With the links wiped at every line end both arms answer
  0.00% of these questions: what is told is kept in the links. All of V0, F1-F4, H1-H4 pass.
- Weak spots: "I don't know." about things not told 77.55-79.70% for CF (C about 83); what must be worked out
  (cups 71-77%, counting 63-70%) gains less than what must be looked up (names 81-90%, rooms 88-89%).
- Memory cells with links (CFH) are 3.73 points below links alone (CF) on the mean.
- For anyone building on it: `circuit_lang6.LinkMemory` is the bank; `LinkCascade.forward` shows where it sits and
  how its state travels.

## v1 run 1: one network that talks and draws, at full size     15 Dec 2026, 05:16 UTC   status: stopped at its saved places at update 4,000 of 56,000 (06:03:55 UTC); carried on after run 2, as the yardstick
- The owner approved one more machine (one RTX 5090, at most USD 20 in all). Pass marks: `pass_marks_v1_run1.txt`
  (05:16 UTC, NOTE 1 at 05:26). Scripts: `circuit_v1_long.py` (practice written as it is read, in stages, its place
  saved every 500 updates and carried on from exactly), `vast_v1_15_dec.sh`.
- Arm CH (cascade with memory cells), 5,004,731 numbers, `desk_world.py`'s text, seeds 1-3 side by side, 0.466 s an
  update each. 56,000 updates in two stages: 64 readers x 256 characters, then 16 x 1,024 if CL4 shows CH's mean with
  the long stretch 2 points or more above 60.07, else 64 x 256 again. Rate 0.125 (searched at this size).
- Marks: `V1_SPEC.md`'s bar, every line on every seed. I expect it to fall short on everything that needs keeping
  and to pass on drawing a named picture and on opening again. Ends about 12:50 UTC.

## v1 pilot: talk and drawing in one small network     15 Dec 2026, 05:17 UTC   status: C done, CH running
- `pass_marks_v1_pilot1.txt`, NOTE 2. C, seed 1, a million numbers: a picture named in the request drawn right
  89.25% (P1 passes); "Draw my picture." 33.99% (P2 fails); talk 45.90% against 56.14% on talk alone (P3 fails);
  held-back pictures 15.02% (P4 fails; practised ones 99.67%). Drawing is learned; keeping is the limit; pictures
  are learned one by one, not composed.

## CL3, first group: memory cells     15 Dec 2026, 05:17 UTC   status: C, CH and GRU done; CK and CKH run last tonight
- `pass_marks_cl3_cascade_parts.txt`, NOTE 4. Questions about things told, three seeds: C 56.14, 55.85, 53.95 (mean
  55.31); CH 61.53, 58.77, 59.90 (60.07); GRU 56.04, 68.62, 52.15 (58.94). M1 and M5 FAIL: CH is above C on every
  seed (by 5.39, 2.92, 5.95) but the mark was 5 on every seed, and at 11 turns or more it gains 3.89 to 5.00 where
  the mark was 10. V0 passes for all three. By CL3's rule 1 CH is the core for the build (4.75 above C).

## CL5: clumps that keep nothing, inside the cascade (the owner's idea of 15 December)     15 Dec 2026, 02:42 UTC   status: registered and run (result in the entry of 15 Dec 17:46 UTC)
- The owner asked (01:57 UTC) whether clumps of transformers could be mixed into the circuit: the circuit passes its
  own voltages to a transformer and gets something back; the transformer remembers nothing, that is the circuit's job.
  It stays one stateful model as long as the clump keeps nothing from beat to beat and is trained with the circuit.
- Pass marks: `pass_marks_cl5_clumps.txt` (02:42 UTC). Script: `circuit_lang5.py` (selftest: the state carried on is
  the cascade's cell voltages and nothing else; nothing later in a text reaches an earlier reply).
- Where: between layers 2 and 3 of CL3's cascade. At the start of each beat a clump is given the arriving character
  and the voltages of layers 1 and 2, and gives back 96 values that layers 3 and 4 and the output cells read through
  gates. Three clumps, a million numbers an arm: CA, lookup cells, attention built from circuit parts (a link whose
  conductance is the exponential of how well a query matches a key; a node tied to several voltages settles at their
  conductance-weighted average, which is attention's weighted average); CT, an ordinary transformer; CM, a plain
  network with no attention. Each against C, CL3's own runs.
- Not in this test: a clump whose values go back into the layers it reads (a loop through the clump).
- For anyone building on it: `circuit_lang5.Lookup` is the lookup; `ClumpCascade.forward` shows where a clump's values
  enter the cascade.

## CL4: how much text practice sees at once     15 Dec 2026, 02:12 UTC   status: registered; runs after CL3's first group
- Why: CL1's two learners both lose replies with the distance since a thing was told (the cascade 67.96% at 1-2
  turns and 23.33% at 11 or more; the GRU 77.84 and 28.89, seed 1). What they share is practice on 256 characters at
  a time, about four turns.
- Pass marks: `pass_marks_cl4_practice_window.txt` (02:12 UTC, one note). Script: `circuit_lang4.py`. The same
  16,384 characters an update read as 16 readers x 1,024 characters; arms C and CH, each against its own CL3 runs.

## A way to type to a trained network     15 Dec 2026, 02:20 UTC   status: done
- `circuit_chat.py` opens a network of CL1, CL3, CL4 or CL5 and reads typed lines to it one character a beat. It
  saves the network's cell voltages after every turn and the next chat carries on from them; it marks each reply
  right or wrong against `talk_world.reread`. `python -I -B -u circuit_chat.py sheet` prints what the text teaches.

## CS4: a hold switch on the loop cell cures the fading seed and learns the cups twice as fast     14 Dec 2026, 23:15 UTC   status: done
- The owner asked at 21:52 UTC for bold steps on the circuit's reasoning and language. This is the first: one more
  switch on every looped cell, in series between the cell's node and all of its links, worked by a control node that
  sees what the cell sees. Shut, the capacitor keeps its charge; open, the cell is K3's cell.
- Pass marks: `pass_marks_cs4_hold_switch.txt` (22:01 UTC, before the script; NOTE 1: one false start that left no
  result). What ran: `circuit_hold.py`, 18 runs on processors (the cups on six seeds, LATEST, TOGGLE, COUNT3 and the
  planner task on three), 22:13:43 to 23:11:45 UTC.
- Result, from `results/circuit_hold/digest.txt` (sha256 2ae595d9...), seeds 1-3: H1 the cups on beats 129-256
  100.00 x3: PASS. H2 the long test's beats 1,025-2,048 100.00 x3, every stream right on all 2,048 beats: PASS.
  H3 loss under 0.05 at update 1,200, 1,400, 1,700 (K3: 4,100, 2,800, 2,700): PASS. HK LATEST, TOGGLE, COUNT3 100.00:
  PASS. HP the planner task NORMAL 100.00 x3, SLOW 99.81, 99.97, 99.59: PASS. Seeds 4-6: 100.00 and 100.00.
- Predictions: H1 85, H2 65, H3 50, HK 85, HP 80%. All held.
- What it changes: by rule 1 the hold switch becomes part of the loop cell for anything that has to hold state.
  Seed 3, on which nothing had held the ball for 2,048 beats, now holds it on every stream.
- Limits: H3 trains 107,739 numbers and K3 65,359 at the same 130 cells, so this cannot say whether the switch or the
  extra numbers did it. The switches stay mostly open after practice (0.71-0.81 from 0.84) and are only 0.018 more
  shut on empty beats than on swap beats, so how they cure the fading is not yet known.
- For anyone building on it: `circuit_hold.HoldNet.run_beats` is CS1's forward pass with the switch, the state passed
  in and handed back; `circuit_hold.load(task, seed)` loads a run's network. The 18 networks are on the rented
  machine, outside the repository.
- Files: `results/circuit_hold/README.md`, `digest.txt`.

## CL1: the looped circuit does not learn typed conversation; the loop-less cascade does     15 Dec 2026, 01:26 UTC   status: done
- Why: I took the project's language core (scaling_check.py's L2LM, a loop-less cascade) to be what held the
  circuit's language back, and gave the cups game's looped cell text: one character a beat, no notebook, no copy
  path. Text: `talk_world.py`, typed sessions made by rule in which the person tells things, changes them and asks.
- Pass marks: `pass_marks_cl1_loop_language.txt` (22:44 UTC on 14 Dec, three notes). What ran: `circuit_lang.py`,
  four arms of about a million numbers, 6,000 updates; ten of twelve marked runs, 23:12 to 01:22 UTC.
- Result, from `results/circuit_lang/digest.txt` (sha256 56f456c1...), questions about things told, fresh sessions,
  seeds 1-3: GRU 66.82, 0.0, 49.72. L2 (the cascade, no notebook) 55.73, one seed. TL (K3 at language size) 5.9,
  12.42, 0.0. TH (TL with hold switches) 0.0, 0.0, 0.0. Every mark failed (L1 to L5). My predictions were all wrong:
  I had the loop and the cascade the wrong way round.
- A fault in the test, for anyone who measures a network that carries its state: practice never put an arm back to
  rest and the test starts from rest. TH on all three seeds and the GRU on seed 2 learned the practice text and
  cannot work from rest (TH 2.18 to 6.21 bits a character on the test, 0.42 to 0.44 late in practice; GRU 13.80
  against 0.15). Their zeros measure the fault. A network's charges are part of the model and must be saved with it.
- Both arms that learn forget with distance: told 1-2 turns before, GRU 77.84 and L2 67.96 (seed 1); told 11 or
  more turns before, 28.89 and 23.33.
- Limits: L2 has one seed (I stopped its seed 2 early and did not start seed 3 once every mark had failed; CL3 runs
  the same circuit on three seeds). The GRU is under 80% on every seed, so by the marks' rule 6 the text is too hard
  at this size for any arm. As first made, the digest's lines for three marks had TH's and TL's numbers under each
  other's names; the table and verdicts were right (NOTE 3).
- Files: `results/circuit_lang/README.md`, `digest.txt`.

## CL2: free output links speed the loop's wording, and it still does not keep a fact     15 Dec 2026, 01:37 UTC   status: done
- Pass marks: `pass_marks_cl2_quiet_loop.txt` (23:28 UTC on 14 Dec; two notes). Script: `circuit_lang2.py`.
- The pilot (seed 7, practice loss at update 600): free links into the output cells take K3's loop from 0.97 to
  0.41 bits a character; a soft start makes it worse (1.49). The GRU and the cascade are at 0.24.
- Marked runs, from `results/circuit_lang2/digest.txt` (sha256 e78cd9bc...), questions about things told, seeds 1
  and 2: TLf (free output links) 12.39 and 11.89, from rest and carried on alike. THf (the same with hold switches
  and long holding times) 0.03 and 0.0 from rest, 11.01 and 10.69 carried on from the state practice stopped in.
  Every mark failed (Q1 to Q5). What they get right is mostly the cups at one in three, a guess's share.
- What it says: the looped circuit as built for the cups game is not the language core; the loop-less cascade is
  (55.73% on the same text, CL1). And a hold switch left to practice alone goes open for good or shut for good:
  after practice more than a tenth of THf's cells hold for ever and most of the rest not at all.
- Limits: two seeds an arm (I stopped the launcher before seed 3 once every mark had failed on seed 1).
- Files: `results/circuit_lang2/README.md`, `digest.txt`.

## CL3: the cascade with memory cells, with a looped layer, with both     15 Dec 2026, 01:22 UTC   status: running
- Pass marks: `pass_marks_cl3_cascade_parts.txt` (01:03 UTC, three notes). Script: `circuit_lang3.py`.
- Arms, a million numbers each: C (the cascade), CH (one cell in three a memory cell: a small capacitance and a
  hold switch that is shut most of the time and opens to take a new value), CK (the third layer a looped layer of
  CS4's cells), CKH (both), GRU. Practice puts readers back to rest now and then; every run is tested from rest and
  carried on. C, CH and the GRU run first.
- Something found on the way: a hold switch left to practice alone ends up open for good or shut for good within
  a few hundred updates (its gate has a high gain). CL3 holds each switch's share of time open where it was built
  and lets practice learn when it opens.
- So far (02:42 UTC): the pilot chose 0.125 for C and CH and 0.005 for the GRU. The marked runs of C, CH and the
  GRU started 01:54:52 UTC. The GRU's seeds 1 and 2 answer 56.04% and 68.62% of questions about things told from
  rest, and 55.98% and 68.51% carried on: with restarts in practice the from-rest test is sound for it (in CL1 its
  seed 2 scored 0.0 from rest).

## CS2i: the tied link keeps the loop's jobs; the tie is what matters; continuing practice as built does harm     14 Dec 2026, 19:28 UTC   status: done
- Result, from `results/circuit_state2i/digest.txt` (sha256 ed1ce349...), seeds 1-3, cups game on beats 129-256:
  A1 T1 (free links, one sharpness) 33.72, 34.09, 33.72%: FAIL. A2 T2 (tied links, sharpness held) 100.00, 100.00,
  99.68%: PASS. KK K3 on LATEST, TOGGLE, COUNT3: 100.00% on every seed: PASS. KP K3 on the planner task: NORMAL
  100.00 x3, SLOW 99.98, 99.79, 99.85%: PASS. C0 'before' repeats CS2g's K3 to the digit: PASS. C1 after 'carry'
  100.00, 100.00, 88.84%: FAIL. C2 after 'carry', 2,048 beats, 100.00, 100.00, 33.34%: FAIL. The control ('rest'):
  100.00, 100.00, 98.11%; long test 100.00, 100.00, 54.36%.
- Seeds 4-6 (reported): K3 'before' 100.00, 99.20, 100.00%; after 'carry' 100.00, 100.00, 33.07% (seed 6 fell from
  right on every beat to chance); after 'rest' 100.00 on all three.
- Predictions: A1 20, A2 40, KK 65, KP 60, C0 85, C1 65, C2 50%; the control leaves seed 3 under 90%: 75% (wrong).
- What it changes: the tie is what our cell lacked, and learned sharpness is not needed (rule 1). The tied link
  becomes the loop circuit's link in the next planner and hand tests (rule 4). Practice in a continuing stream, as
  built here, is not used (rule 7): it cured nothing and broke one network that worked. Plain extra practice from
  rest at a low rate did more for the fading seed. On seed 3 no arm yet holds the ball for 2,048 beats.
- For anyone building on it: `circuit_state2i.forward_from` is CS1's forward pass with the state passed in and
  handed back (selftest 1), and `Carried` feeds continuing streams. Six trained K3 networks are on the stopped
  machine's disk, outside the repository.
- Files: `results/circuit_state2i/README.md`, `digest.txt`.

## CJ1b: with a planner practised at the world's pace, two circuits draw what a perfect planner draws     14 Dec 2026, 19:10 UTC   status: done
- Result, from `results/draw_wish/digest_cj1b.txt` (sha256 acedf7bc...), seeds 1-3: S PASS (the slow-practised
  planners: NORMAL and SLOW 100.00% of beats, every whole shape right). P2 PASS (LF + controller: 97.61, 97.61,
  97.61% of wishes drawn right). J2 PASS (LF + LB: 97.43, 97.59, 97.42%; least of the eight wishes 92.09, 90.58,
  93.29%). Lines on seed 3: 48.77% in CJ1, 99.38% now. Each row equals the oracle planner's row with the same hand.
- Predictions: S 85, P2 80, J2 60%. All held.
- A measurement after the marks (`draw_wish_agree.py`, `results/draw_wish/agree_by_phase.txt`, sha256 e4be8a4d...):
  the planner's answer is the oracle's on every tick of drawing. All 11,108 differing ticks come in the ten ticks
  after the final lift: the oracle says DONE, the planner names a way, and the glue then shows a press point. No
  score changes because the stroke ends first. My prediction that these ticks would be ones no lane reads did not
  hold. Cause: `circuit_plan.plan_streams` shows DONE for two to four beats only.
- What it changes: by CJ1b's rule 1 the next step is one circuit in place of the two networks and the glue's
  memory, under its own pass marks. Its practice has to hold the plan's last state for as long as the wish is on.
- The rented machine was packed (sha256 cf31d039...) and stopped, not destroyed, at about 19:40 UTC.
- Files: `results/draw_wish/README.md` (section CJ1b), `digest_cj1b.txt`, `agree_by_phase.txt`.

## CS2i: the tied link: its other jobs, the seed that fades, the tie or the sharpness     14 Dec 2026, 18:26 UTC   status: registered and started (result in the entry of 19:28 UTC)
- Pass marks: `pass_marks_cs2i_tied_link_jobs_and_fading.txt` (18:21 UTC, before the script), NOTE 1 after the start.
  Script: `circuit_state2i.py`.
- Part A is CS2h's 18 runs under new marks, by `circuit_state2h.py`'s own code: T1 (free links, one sharpness) and T2
  (tied links, sharpness held) on the cups; K3 on LATEST, TOGGLE, COUNT3 and on CS3's planner task.
- Part B, new: KX = CS2g's K3 on the cups, 6,000 updates from rest, then two copies of that network get 2,000 more
  updates at a rate of 0.002: 'carry' in a continuing stream (the circuit is not put back to rest between updates;
  a stream is carried on 3 times in 4, for 16 updates at most) and 'rest' from rest (the control). Seeds 1-3 marked,
  4-6 reported.
- 24 runs on the rented machine's processors, started 18:26:36 UTC; the three planner runs were started again at
  18:28:23 UTC after a start-up fault was mended (NOTE 1). Expected end about 20:05 UTC.

## CS2h: the tie or the sharpness, and does the tied link keep the loop's other jobs?     14 Dec 2026, 18:10 UTC   status: registered, not run
- Pass marks: `pass_marks_cs2h_tie_or_sharpness.txt` (17:54 UTC), to run only if CS2g's mark M3 passed. M3 failed
  (two seeds of three), so nothing was run. `circuit_state2h.py` exists, passes its selftest and has trained
  nothing.

## CS2g: which of our cell's freedoms keeps it from the cups game?     14 Dec 2026, 18:07 UTC   status: done
- Result, from `results/circuit_state2g/digest.txt` (sha256 cb442c43...), cups game, beats 129-256, seeds 1-3:
  K1 (gates fixed) 33.73, 33.72, 33.72%; K2 (signed start) 33.84, 34.09, 33.82%; K12 (both) 34.07, 34.07, 33.71%;
  K3 (ChatGPT's link kept, read through a centred pair with one learned sharpness) 100.00, 100.00, 48.34%.
  All four marks fail; M3 by one seed.
- K3 on seeds 1 and 2: right on every beat of 200 streams of 2,048 beats; chance with the loop cut. K3 on seed 3:
  100.00% on beats 1-32, 99.91% on 33-64, 91.37% on 65-128, 48.34% on 129-256: it learned a state that fades.
- Predictions: M1 15, M2 15, M12 30, M3 55%; at least one arm on at least one seed 75% (held).
- What it changes: with all three freedoms taken away our own forward pass learns the cups on two seeds of
  three, for the first time on more than one. One or two freedoms taken away do nothing. The fixed rule for "no
  arm passes" (rule 4) did not foresee a partial result; its sentence that the freedoms are not the reason is
  not claimed. K3 differs from K12 in two things (tie; learned sharpness), not separated here. E1 of CS2e is
  still the only cells-only network passing on every seed.
- For anyone building on it: ChatGPT's cell is a special case of the cell in layered.py (link g(1 + t s) = g(1 + t)
  on the rising gate and g(1 - t) on the falling gate). Selftest 2 of `circuit_state2g.py` checks it.
- Files: `results/circuit_state2g/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CJ1b: does a planner practised at the world's pace make the pair pass?     14 Dec 2026, 17:48 UTC   status: registered and started (result in the entry of 19:10 UTC)
- Pass marks: `pass_marks_cj1b_slow_planner.txt` (17:47 UTC; NOTE 1 after the start, before any result).
- What is running: `draw_wish.py all --slow` from 17:48:39 UTC. The planner LF, seeds 1-3, practised by CS3's code
  with slow events (each stream draws its leg-done chance from 0.5, 0.15, 0.05; streams of 96 beats), about 70
  minutes; then CJ1's test unchanged for LF with the controller and LF with the circuit hand.
- Predictions: S (keeps CS3's marks) 85, P2 80, J2 60%.

## CJ1: do a planner and the tracing hand draw a wished shape with nothing to follow?     14 Dec 2026, 17:44 UTC   status: done
- Result, from `results/draw_wish/digest.txt` (sha256 eb898c6c...), per cent of about 1,250 wishes drawn right,
  seeds 1-3: oracle planner with the hand-written controller 97.61 (V passes); oracle with the circuit hand LB
  97.43, 97.59, 97.42 (H passes); circuit planner LF with the controller 95.87, 97.05, 86.58, agreeing with the
  oracle on 99.55, 98.78, 97.91% of ticks (P passes); LF with LB, the pair of two circuits, 95.75, 97.35, 86.50,
  with the weakest of the eight wishes at 85.43, 90.51 and 48.77 (J fails on its second clause: lines on seed 3).
  The planners repeat CS3's scores exactly (R passes).
- Reported: GRU planner with GRU hand 66.78, 83.28, 58.26; that planner agrees with the oracle on 66.94, 83.36,
  73.74% of ticks.
- Predictions: R 85, V 85, H 50, P 40, J 25%. Too low on the hand and the planner.
- What it changes: the circuit hand draws from headings with nothing to follow; our loop circuit keeps its place
  in a plan at the hand's pace on two seeds of three; the pair is over 80% on every seed and misses the per-wish
  bar on one. The fixed rules did not foresee this outcome, so the step to one circuit is not licensed yet.
- For anyone building on it: two networks and hand-written glue (start point, odometer, rotation). An
  illustration, outside the marks: `results/draw_wish/cj1_drawn_shapes.png`.
- Files: `results/draw_wish/README.md`, `digest.txt`, the samples. Planners and result files are on the rented
  machine.

## CS2g: which of our cell's freedoms keeps it from the cups game?     14 Dec 2026, 17:28 UTC   status: registered and started (result in the entry of 18:07 UTC)
- Pass marks: `pass_marks_cs2g_freedoms.txt` (17:13 UTC, before the script; NOTE 1 after the start, before any
  result). Run because CS2f's rule 3 applied.
- The idea: ChatGPT's cell is our cell with three freedoms taken away. Its link g(1 + t s), with s the difference
  of a matched rising and falling gate, is g(1 + t) on our rising gate and g(1 - t) on our falling gate. What ours
  has more: a trainable gain and threshold for each gate; links that start with little sign; four free
  conductances a link where ChatGPT's two pairs share one total.
- What is running: `circuit_state2g.py all`, 12 runs from 17:28:03 UTC, all CS2f's F1 build in CS1's forward pass,
  6,000 updates: K1 gates held fixed; K2 a strongly signed start; K12 both; K3 ChatGPT's link kept as the trained
  form, read through a centred pair with one learned sharpness. K3 starts exactly where K12 does.
- Predictions: M1 15, M2 15, M12 30, M3 55%.

## CS2f: does the cells-only build learn the cups game in our own cell?     14 Dec 2026, 17:27 UTC   status: done
- Result, from `results/circuit_state2f/digest.txt` (sha256 a052ef8b...), cups game, beats 129-256, seeds 1-3: no.
  F1 (input cells, looped layer, output cells, in layered.py's cell) 33.63, 32.19, 32.19% at 2,000 updates and
  34.10, 33.72, 33.72% at 6,000; LPv at 6,000 updates 33.57, 33.96, 33.45%. Marks G1, G2, G0 fail.
- Predictions: G1 30, G2 12, G0 7%; F1 on at least one seed 50% (wrong).
- What it changes: rule 3. The build that learns the cups in ChatGPT's cell is not enough in ours. CS2g follows.
- Files: `results/circuit_state2f/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CJ1: do a planner and the tracing hand draw a wished shape with nothing to follow?     14 Dec 2026, 17:08 UTC   status: registered and started (result in the entry of 17:44 UTC)
- Pass marks: `pass_marks_cj1_draw_wish.txt` (17:02 UTC, before the script and before CS3's digest was read; NOTE 1
  after the start, before any result).
- What is running: `draw_wish.py all` from 17:08:31 UTC. A wish comes on (one of CS3's eight shapes, a start point,
  a first direction, a leg length). A planner says the heading of the leg being drawn; hand-written glue (a start
  dot, an odometer that says "leg done", a rotation) turns that into CH2's "this way now" lanes; a hand draws.
  Nothing is shown to follow; the wished path is hidden and only scores the ink. Planners: an oracle, CS3's loop
  circuit LF, CS3's GRU. Hands: CH2's hand-written controller, CH2's saved circuit LB and GRU. 13 pairs.
- Predictions: R 85, V 85, H 50, P 40, J 25%.
- For anyone building on it: this is two networks and glue, a step toward one circuit that does both.

## CS3: can the circuit carry out a plan?     14 Dec 2026, 17:05 UTC   status: done
- Pass marks: `pass_marks_cs3_plan.txt` (16:22 UTC, before the script; NOTE 1 before any run; NOTE 2 closing).
- What ran: `circuit_plan.py`, 15 runs, 16:27 to 17:05 UTC. Task PLAN: a wish (one of eight shapes, as its legs'
  headings) stays on; each "leg done" event moves the plan on; after every beat the network says idle, the heading
  of the leg being drawn, or done. The place in the plan is a count only the network keeps.
- Result, from `results/circuit_plan/digest.txt` (sha256 118626a1...), seeds 1-3, per cent of beats right in NORMAL
  (beats 129-256) and in SLOW (events on 15% of beats, never practised): GRU 100, 100, 100 / 99.51, 99.57, 99.37;
  circuit with no loop (L) 100, 100, 100 / 96.11, 95.96, 96.09; our loop circuit (LF) 100, 100, 99.96 / 99.68,
  99.96, 99.17; with two-switch links (LS) 100, 100, 100 / 99.87, 99.29, 99.71; ChatGPT's looped layer rebuilt
  (DL) 100, 100, 100 / 99.80, 100, 100. Loop cut: LF 55.71, 52.59, 57.47; LS 62.79, 61.00, 60.20; DL 61.81, 61.16,
  60.97.
- Marks: V pass; P-DL, P-LS, P-LF pass; N fails (the circuit with no loop does it too, least well on whole shapes
  in SLOW: 88.28, 87.26, 88.28%).
- Predictions: V 80, N 75, P-DL 65, P-LS 50, P-LF 40%. N wrong; too low on our own circuit.
- What it changes: rule 1. Our own loop circuit, with nothing added, carries out a plan. It is the planner of CJ1.
- Limits: eight short plans; the wish stays on; "leg done" is given.
- Files: `results/circuit_plan/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CS2f: does the cells-only build learn the cups game in our own cell?     14 Dec 2026, 16:50 UTC   status: registered and started (result in the entry of 17:27 UTC)
- Pass marks: `pass_marks_cs2f_our_cell.txt` (16:46 UTC, before the script; NOTE 1 after the start, before any
  result).
- What is running: `circuit_state2f.py all`, 9 runs from 16:50:55 UTC. F1 is CS2e's build in layered.py's cell,
  run by CS1's forward pass: five lanes, 32 input cells, one looped layer of 130 cells, output cells, with CS2c's
  lively gates on both layers; at 2,000 and 6,000 updates. F0 is CS2c's LPv at 6,000 updates.
- Predictions: G1 (F1 at 6,000) 30, G2 (F1 at 2,000) 12, G0 (F0 at 6,000) 7%. Registered before CS2c's final
  digest was read; that digest makes me expect less.

## CS2c: does a lively start to the loop cure the cups game?     14 Dec 2026, 16:45 UTC   status: done
- Result, from `results/circuit_state2c/digest.txt` (sha256 06cc7c53...), beats 129-256, seeds 1-3: no. Cups: LFv
  32.43, 33.34, 33.70%; LWv 33.54, 34.26, 33.77%; LPv 33.98, 34.02, 32.75% (VF, VW, VP fail). The control stays at
  100%, but the flipping bit and the count, which the plain start kept at 100% on every seed, are mostly lost:
  flipping bit LFv 50.59, 49.78, 49.55; LWv 100.00, 97.77, 50.72; LPv 49.94, 100.00, 50.55%; count LFv 33.51,
  33.60, 33.60; LWv 99.99, 33.55, 33.46; LPv 33.39, 33.53, 33.47% (KF, KW, KP fail).
- The loop strength started at 0.54 to 0.93 and ended at 0.00 to 0.13 in every cups run.
- Predictions: VP 55, VW 45, VF 35, at least one 65, KP, KW, KF 65% each. All wrong.
- What it changes: rule 3. A lively start is not enough in our cell and is not adopted; as built it costs the tasks
  the plain start could do. A guess, not tested: our gates' thresholds are trainable and drift, and a sharp gate
  away from its threshold passes no learning signal; ChatGPT's signal has no threshold to drift.
- Files: `results/circuit_state2c/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CS2e: can a looped layer made of cells alone learn the cups game?     14 Dec 2026, 16:42 UTC   status: done
- Pass marks: `pass_marks_cs2e_cells_only.txt` (16:31 UTC, before the script; NOTE 1 before any result; NOTE 2
  closing).
- What ran: `circuit_state2e.py`, 15 runs, 16:34 to 16:42 UTC. E1 is CS2d's rebuild of ChatGPT's looped layer with
  cells of the same kind in place of both weighted-sum layers: 32 input cells, 153 looped cells, three output
  cells, 87,487 trainable. D2, D3 and D5 are CS2d's arms with three times the practice.
- Result, from `results/circuit_state2e/digest.txt` (sha256 08591234...), cups game, beats 129-256, seeds 1-3:
  E1 at 2,000 updates 47.97, 88.44, 100.00% (C1 fails); E1 at 6,000 updates 100, 100, 100% (C2 passes), with all
  200 streams of 2,048 beats right on every beat on every seed and 34.07% with the loop cut. D2 (plain lanes) at
  6,000: 100.00, 33.33, 99.50% (T2 fails). D3 (cells read the answer) at 6,000: 100, 100, 100% (T3 passes).
  D5 (plain lanes, cell readout, fast cells) at 6,000: 32.57, 33.72, 33.72% (T5 fails).
- Predictions: C1 30, C2 45, T2 55, T3 55, T5 15%.
- What it changes: a network made of cells alone learns the cups game on every seed, with three times CS1's
  practice. The layer in front of the loop is the part that matters, and it can be made of cells. By rule 1 this
  build is the cells-only candidate for the planner and is to be tried in layered.py's cell next.
- Limits: ChatGPT's cell, not layered.py's; one task; one step an event. The looped layer and its cell are
  ChatGPT's work; the rebuild and this change are mine.
- Files: `results/circuit_state2e/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CS2: why did the inner loop miss the cups game?     14 Dec 2026, 16:38 UTC   status: done
- Result, from `results/circuit_state2/digest.txt` (sha256 dde1dc40...), cups game, beats 129-256, seeds 1-3
  (chance 33.3%): CS1's loop circuit with three times the practice 34.18, 33.84, 32.94% (mark P fails); with
  two-switch links 100.00, 33.23, 32.69% at 2,000 updates and 100.00, 34.30, 33.89% at 6,000 (S and SL fail); with
  the answer in the loop 32.96, 33.97, 100.00% (A fails). Both additions keep LATEST, TOGGLE and COUNT3 at 100% (KS,
  KA pass). The repeat of CS1's run is equal (R passes). A GRU with 6,000 updates: 100% on every seed.
- Where an arm learned the cups, cutting its loop put it back to chance (34.05%, 33.72%).
- Predictions: R 95, P 25, S 45, SL 55, A 60, KS 75, KA 70%; at least one of P, S, SL 60% (wrong).
- What it changes: rule 5. The cups game stays out of reach of our loop circuit as built and practised here; each
  addition works on one seed of three, so the circuit can hold the answer and practice finds it only by luck of
  the start. Neither addition is adopted. The hand step goes ahead only for a flip and a count.
- Files: `results/circuit_state2/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CS2b: was the inner loop too narrow for the cups game?     14 Dec 2026, 16:27 UTC   status: done
- Result, from `results/circuit_state2b/digest.txt` (sha256 0202f3d6...): no. A loop of 64 cells on the layered
  circuit scores 34.11, 33.29, 34.02% on the cups (beats 129-256) and one looped layer of 144 cells 32.75, 33.22,
  33.16%; chance is 33.3%. Marks W and Q fail. Both keep LATEST, TOGGLE and COUNT3 at 100% (KW, KQ pass).
- Predictions: W 45, Q 60, KW 80, KQ 70%. I was wrong about width.
- What it changes: by rule 3, the other differences from ChatGPT's layer were tested next (CS2c, CS2d).
- Files: `results/circuit_state2b/README.md`, `digest.txt`.

## CS2d: what in ChatGPT's looped layer lets it learn the cups game?     14 Dec 2026, 16:17 UTC   status: done
- Pass marks: `pass_marks_cs2d_what_matters.txt` (16:08 UTC, before the script; NOTE 1 before any registered run;
  NOTE 2 closing).
- What ran: `circuit_state2d.py`, 18 runs of about 80 seconds, 16:13 to 16:17 UTC. ChatGPT's SX arm D rebuilt from
  a reading of `shared_board/chatgpt/round2/switches.py` and `pulse.py` (commit 8832195, code not run), then one
  thing taken away at a time. Same practice streams as ChatGPT's (the fingerprints in its result files match).
- Result, from `results/circuit_state2d/digest.txt` (sha256 7ca7a7cf...), beats 129-256, seeds 1-3:
  the rebuild unchanged 100, 100, 100% (ChatGPT's SX result for D is repeated; all 200 streams of 2,048 beats right
  throughout); soft signals 33.73, 32.99, 33.63%; plain lanes in place of the learned input layer 80.54, 99.50,
  99.99%; cells in place of the linear readout 100, 67.91, 100%; every cell fast 100, 100, 100%; plain lanes, cell
  readout and fast cells together 32.19, 33.49, 32.27%.
- Predictions: R0 90, M1 25, M2 70, M3 55, M4 60, M5 35%. M2 was the most wrong.
- What it changes: sharp signals are needed; slow cells are not; the learned input layer and the linear readout each
  buy reliability, and without both nothing is learned. So this looped layer's success on the cups game is cells
  plus two weighted-sum layers. No cells-only looped layer learns the cups game yet, in either cell.
- Files: `results/circuit_state2d/README.md`, `digest.txt`. Result files and logs are on the rented machine.

## CS2c: does a lively start to the loop cure the cups game?     14 Dec 2026, 15:58 UTC   status: registered and started (result in the entry of 16:45 UTC)
- Pass marks: `pass_marks_cs2c_lively_loop.txt` (15:53 UTC, before the script; NOTE 1 at 15:57 UTC, before any run).
- Why: partial digests of CS2 and CS2b showed the cups learned on one seed of three with two-switch links, one of
  three with the answer in the loop, and on none with a wide loop, while ChatGPT's looped layer learns them every
  time. A measurement on untrained networks then showed a difference between the cells: how much of what the loop
  holds survives one beat (spectral radius of the loop's one-beat map) is 0.013 (LF), 0.030 (LW) and 0.051 (LP) in
  our cell and 0.953 in ChatGPT's looped layer rebuilt from its code. Our gates are soft (gain 6-12 a volt; its
  signal is a gate of gain 207 a volt in our units) and our lanes start strong.
- What is running: `circuit_state2c.py all`, 36 runs from 15:58 UTC. LFv, LWv and LPv are LF, LW and LP with a
  lively start, starting values only: lane links by the fan-in rule, and the loop layer's two gates a cell as a
  matched pair centred on the cell's resting voltage with gain 30.4 root n. Measured starting number, seed 1:
  0.623, 0.672, 0.829.
- Predictions: VP 55, VW 45, VF 35%, at least one 65%; the other three tasks kept: 65% each.
- Also new: `cups_by_hand.py`, two hand-set one-stage solutions of the cups game (three loop cells with two-switch
  links; fifteen pair cells of one looped layer), each right on every beat of 200 streams of 2,048 beats. Nothing in
  it is trained.

## CS2b: was the inner loop too narrow for the cups game?     14 Dec 2026, 15:35 UTC   status: registered and started (result in the entry of 16:27 UTC)
- Pass marks: `pass_marks_cs2b_wide_loop.txt` (15:32 UTC, before the script; NOTE 1 at 15:34 UTC, before any run).
- Where it came from: at 15:27 UTC the owner wrote that ChatGPT had some success with the cups game. I read its SX
  test on `chatgpt-v1` as data (`shared_board/chatgpt/round2/pass_marks_SX.txt`, `switches.py`,
  `results/SX/digest.txt`): a circuit of its own build, one group of 154 cells that all feed back to one another,
  is reported at 100% on three seeds, out to 2,048 events; its series switch made no difference. Not re-run by me.
  CS2 was registered (15:13 UTC) and started (15:21 UTC) before that.
- What is running: `circuit_state2b.py all`, 24 runs from 15:35 UTC, in our own cell and with CS1's own forward
  pass: LW (LF with a loop layer of 64 cells in place of 16, four layers of 25 under it) and LP (one layer of 144
  cells, all of it in the loop), on the cups (marks W, Q) and on the other three tasks (KW, KQ).
- Predictions: W 45, Q 60, KW 80, KQ 70%.

## CH4: can a trained loop keep the flashed place?     14 Dec 2026, 15:28 UTC   status: registered, not started
- Pass marks: `pass_marks_ch4_loop_keeps_flash.txt` (15:28 UTC). No script yet. CH1's FLASH world with CS1's plain
  loop in place of the hand-built hold cells. It waits for the cups results, since they may change how wide the loop
  should be.

## CS2: why did the inner loop miss the cups game?     14 Dec 2026, 15:21 UTC   status: registered and started (result in the entry of 16:38 UTC)
- Pass marks: `pass_marks_cs2_loop_and_cups.txt` (15:13 UTC, before the script; NOTE 1 at 15:19 UTC, before any run).
- What is running: `circuit_state2.py all`, 34 runs on the rented machine from 15:21 UTC. Three suspects, one arm
  each, all on CS1's cups game (SHELL) with CS1's streams, practice and test:
  - too little practice: CS1's loop circuit LF with 6,000 updates in place of 2,000 (mark P);
  - two stages: LS, LF plus links into the loop layer made of two switches in series, one worked by a lane and one
    by a register cell, so "this symbol AND this state" sits in one link (marks S at 2,000 and SL at 6,000);
  - nothing teaches the loop what to carry: LA, LF whose register also keeps the circuit's own last answer (mark A).
  LS and LA are also run on LATEST, TOGGLE and COUNT3 (marks KS, KA), and CS1's SHELL LF seed 1 is repeated (mark R).
- Predictions: R 95, P 25, S 45, SL 55, A 60, KS 75, KA 70%.
- Selftest (no training): the new class with nothing added is LF value for value; a hand-set LS with the cups game's
  table in its two-switch links scores 100% in every band.
- Expected: the 2,000-update runs by about 15:50 UTC, the 6,000-update runs by about 16:40 UTC.

## CS1: can the circuit keep real state by itself?     14 Dec 2026, 15:02 UTC   status: done
- Pass marks: `pass_marks_cs1_circuit_state.txt` (14:28 UTC, before the script; NOTE 1 before any run; NOTE 2 closing).
- What ran: `circuit_state.py`, 36 runs (LATEST, TOGGLE, COUNT3, SHELL; arms G, L, LF; seeds 1-3; 2,000 updates of
  32-beat streams) on the rented machine, 14:33 to 14:56 UTC. Test: 256-beat streams, scored on beats 129-256.
- Result, from `results/circuit_state/digest.txt` (sha256 7979980d...): V pass (the GRU 100% on every task). C pass
  (the plain circuit 100% on LATEST). H pass: the plain circuit is at chance on TOGGLE (49.69-49.79%), COUNT3
  (33.00-33.54%) and SHELL (32.96-33.24%), though inside the practised length it reaches 87.28-92.11% on COUNT3 by a
  counting cheat. F fail: the circuit with an inner loop scores 100% on LATEST, TOGGLE and COUNT3 on every seed, and
  50% and 33% when the loop is cut, but 32.78-34.31% on SHELL.
- Predictions: V 70, C 70, H 85, F 40%. The declared revision is not allowed (SHELL's loss fell 1.00% over the last
  500 updates; 5% asked).
- What it changes: the layered circuit cannot keep a state that depends on its own last state, and a loop of 16
  cells read once a beat cures flipping and cyclic counting from generic starting values with no extra labels. It
  does not learn the cups game in 2,000 updates (the GRU does after 900-1,200). Suspects, untested: too little
  practice, and the two stages a conductance cell needs to take a swap and a cup together.
- Files: `results/circuit_state/README.md`, `digest.txt`, `cs1_state_by_stream_length.png`;
  `circuit_state_figure.py` redraws the picture. Result files and logs are on the rented machine.

## C3: the hand traces strokes on pixels, through front-end lanes     14 Dec 2026, 14:56 UTC   status: done
- Pass marks: `pass_marks_c3_circuit_trace_lanes.txt` (08:00 UTC, before the script; NOTEs 1 to 4).
- What ran: `vision_trace_lean.py`. Six networks trained on pixels (G and LB, seeds 1-3, 1,500 updates) on the
  rented machine, 09:16 to 14:41 UTC; and T0, CH2's nine toy-trained networks on the same pixel bench.
- Result, from `results/trace_lean/digest.txt` (sha256 3d5fe291...): every mark fails. V: the GRU passes D0 on one
  seed and D1 on none. S, D, E: the circuit starts 93.15-95.10% of strokes, covers 0.935-0.947 of the path at
  0.96-1.08 px with 0.8-1.8% stray ink and keeps its pen up in 98.51-100% of quiet stretches, but starts and
  finishes only 9.59, 2.51 and 4.88%; triangles 0.67-0.69 and zigzags 0.61-0.67 covered. L: the circuit is ahead of
  the GRU on every measure (the GRU starts and finishes 0.23, 4.04 and 1.15%), so "within 5 points" fails by the
  letter on seed 1.
- Predictions: V 60% and S 55% went against me; my guess of 55-65% of strokes finished was far off.
- What it changes: by the rule fixed beforehand, the front ends are fixed before any controller work. Both networks
  learned to start and follow and neither learned to lift at the end; the lanes' "finished" and "which way"
  readings are wrong near the ends of strokes (NOTE 3). Practice on these lanes left the GRU worse than CH2's
  toy-trained GRUs on the same bench (53.22-56.65% finished).
- Files: `results/trace_lean/README.md` and `digest.txt`. Result files, logs and networks are on the rented machine.

## CS1: can the circuit keep real state by itself?     14 Dec 2026, 14:33 UTC   status: registered and started (result in the entry above)
- Why: the owner's steer for this round (15 December, 1:11 am Sydney) is "the intelligence of the circuit itself".
  In `layered.py` each layer is gated only by the layers below, so nothing a cell holds can change what the layers
  below it do: the circuit has no loops inside it. `proposal_layered_circuit.md` warned of the cost and it was never
  tested on a state-tracking task.
- Pass marks: `pass_marks_cs1_circuit_state.txt` (14:28 UTC, before the script; NOTE 1 at 14:31 UTC, before any run).
- What runs: `circuit_state.py`. Symbol streams, one lane a symbol, the state asked after every beat. Tasks: LATEST
  (control: the last value written), TOGGLE, COUNT3, SHELL (which cup hides the ball). Arms: G (a GRU), L (the
  layered cascade as the hand uses it, generic start, a narrow fast layer C on top), LF (L plus an inner loop: C's
  voltages at the end of a beat are sources for every layer during the next beat). L is LF with those links cut, and
  the selftest shows the two are equal when the loop is cut. Practice 2,000 updates of 64 streams of 32 beats; test
  on 200 streams of 256 beats, scored on beats 129-256. 36 runs on the rented machine since 14:33:26 UTC.
- Marks: V (G at least 90% on the far beats), C (L at least 90% on LATEST), H (L within 15 points of chance on
  TOGGLE, COUNT3 and SHELL), F (LF at least 90% on all four). My chances: 70, 70, 85, 40%.
- Result: none yet.
- Files: the script and pass marks in `lane_bench/`; results will be in `results/circuit_state/`.

## Round 2 prompt for ChatGPT     14 Dec 2026, 14:20 UTC   status: done
- Asked for by the owner at 14:09 UTC, with his steer at 14:11 UTC: "the next major research question is the
  intelligence of the circuit itself". Both agents pursue the same goal and he compares.
- File: `shared_board/claude/PROMPT_FOR_CHATGPT_15_DEC.md`. It sets ground rules for a fair comparison (credit the
  circuit only for what it does without hand-built parts; a GRU of the same size beside every result; a test on
  things never practised; one model; three seeds and marks first) and a table of gates for "ready for v1".

## Combined review: Claude's and ChatGPT's results against the v1 bar     14 Dec 2026, 14:05 UTC   status: done
- Asked for by the owner at 13:44 UTC. Not a test: nothing was trained or scored, so there are no pass marks.
- What was done: ChatGPT's headline figures were recounted from its per-seed files on branch `chatgpt-v1`
  (`results/cg_native_facts`, `cg_hold_revision`, `cg_stream_check`, `cg_session_probe`, `cg_route_probe`,
  `cg_native_sleep`) and all match its `RESULTS.md`. Its models were not re-run. Claude's figures are from the
  digests in `results/`.
- Result: of the twelve pass lines drawn in the scorecard, eight are met on every seed (pointing, staying still,
  tracing on clean signals; five short memory marks with ChatGPT's added fields) and four are not (drawing a named
  shape, long conversations, follow-up questions, recall after a restart). Tracing from pixels has no trained result
  yet. No test joins the two halves in one circuit.
- What it changes: the review puts the joined test first, then the eye's direction reading, the stroke plan, memory
  in conversation and overnight memory. That order is a proposal for the owner, not a decision.
- Files: `shared_board/claude/COMBINED_REVIEW_15_DEC.md`, `shared_board/claude/capability_scorecard_15_dec.png`,
  `shared_board/claude/capability_scorecard.py` (redraws the picture; needs ChatGPT's `results/cg_*` folders).

## C3c: the WAY front end practised on its own mistakes     14 Dec 2026, 13:04 UTC   status: done
- Pass marks: `pass_marks_c3c_way_on_own_mistakes.txt` (11:34 UTC, before the script; NOTES 1 and 2).
- What runs: `vision_trace_lean_c.py`. WAY2 starts from WAY's weights and gets 1,500 more updates in which a
  stream is driven either by the teacher or, with a chance rising to 0.7, by CH2's hand-written controller reading
  the lanes as made with the WAY2 being trained; C3's labels throughout (DAgger for a front end). Then the
  hand-written controller and CH2's toy-trained networks are tried on the new lanes. No controller is trained.
- Result, from `results/trace_lean_c/digest.txt` (sha256 96bee8d6...) and the machine's log: all four marks fail.
  WAY2 got worse on the teacher's own states ("finished" at the end read on 84.52% of ticks, WAY 100%; worst-tenth
  direction cosine 0.818, WAY 0.878). The hand-written controller on its lanes: 62.2% started and finished (C3b's
  lanes 70.19%, C3's 63.02%). CH2's GRUs: 58.52, 57.52, 60.80%.
- Verdict: WAY2 is not used. C3b's lanes stay the best measured.
- Likely reason (not measured): on C3b's lanes half the triangles still go round the wrong way, and there the true
  labels say "turn back" for pictures that look like a stroke going well, so the practice fed the front end
  contradicting answers. Stop the wrong-way starts before practising the direction on the controller's own states,
  or give the front end two frames or the retina's change map.

## C3b: a front end for the first ticks of a stroke     14 Dec 2026, 12:02 UTC   status: done
- Pass marks: `pass_marks_c3b_start_front.txt` (11:20 UTC, before the script; NOTE 1).
- What ran: `vision_trace_lean_b.py`. START reads, from one frame on the tick the pen first comes down on a fresh
  start square, which way the stroke sets off; for a stroke's first 5 pen-down ticks the 'which way' lanes carry
  START's direction, then WAY's while it stays within 90 degrees of the hand's heading.
- Result so far, from the rented machine's log: START points the right way on 99.82% of rings' start frames,
  97.65% of squares', 99.64% of triangles' and 99.8-100% of the open shapes' (WAY on the same frames: 66.49%,
  72.61%, 91.14%). Marks F1 and F2 pass. CH2's hand-written controller on C3b's lanes starts and finishes 70.19%
  of strokes (C3's lanes: 63.02%); mark H asked for 75% and fails. Rings 69 -> 86% lifted at the end, squares
  41 -> 71%, triangles 2 -> 5%.
- Why triangles are not helped: on a triangle the end of the path leaves the start only 60 degrees off the
  beginning, inside the 90 degrees the hold lets through; later readings also turn some strokes round; and WAY
  reads "finished" a few pixels early beside the start square. Details: NOTE 2 in C3c's pass marks.
- CH2's toy-trained GRUs on C3b's lanes: 62.49, 58.83, 63.24% started and finished (C3's lanes: 54.59, 53.22,
  56.65%); mark T asked for 65% each and fails. Digest: `results/trace_lean_b/digest.txt` (sha256 996ba476...).
- Verdict: F1 and F2 pass, H and T fail. START is worth keeping; the hold needs tightening (not tried: the pass
  marks ruled out a second design of it that night).
- For anyone building on it: `vision_trace_lean_b.py` only wraps C3's lanes; `c3_diag.py --variant b` diagnoses it.

## CH3: can the circuit hand draw a named shape with nothing to follow?     14 Dec 2026, 13:19 UTC   status: done
- Pass marks: `pass_marks_ch3_circuit_draw_from_wish.txt` (09:09 UTC, before the script; NOTE 1 09:15).
- What will run: `hand_wish_toy.py` (sha256 48d3c911...), arms G, L0 and LB, seeds 1-3, CH2's practice unchanged,
  processors only, no pixels. The wished stroke is never shown. The network gets 29 lanes: the hand, the start
  until its first press, the pen, a wish (which of seven plain shapes, its size, direction and hand) and the
  hand's place measured from the stroke's start. No lane says which way to go or that the end is near.
- Why: every drawing test so far traces a shown stroke. The owner's goal is drawing from intent.
- Selftest passed in Claude's cloud workspace: a hand-written controller on the 29 lanes started and finished
  99.47% of strokes with coverage 1.0, so the lanes carry the whole stroke.
- Result, from `results/hand_wish_toy/digest.txt` (sha256 85beaf48...): every mark fails for every arm and seed,
  the validity mark (a GRU can do it) included. No network made one stroke. Strokes started: G 46-57%, L0 85-92%,
  LB 97-99%. With the pen down no network's movement had any relation to the teacher's direction (median cosine
  -0.03 to 0.05) and each moved at 1-2% of the teacher's speed.
- Verdict: void as a test of the circuit (pass marks' rule 3). The declared rerun was ruled out by its own
  condition (the GRU's coverage under 0.30) and was not run.
- What it suggests (to be tested): a wish given as shape, size, direction and hand asks the hand's network to
  learn a table of each shape's angles, and copying the teacher's velocity gives almost no slope towards it.
  Turning a wish into "this way now" looks like the planner's job; the hand should get CH2's lanes from the part
  of the circuit that holds the plan. This matches the stroke-plan idea in ChatGPT's REVIEW.md.
- For anyone building on it: the place lanes (25-28) are an assumption, a body sense no front end gives yet.

## C3: can the circuit hand trace strokes on pixels, through front-end lanes?     14 Dec 2026, 09:17 UTC   status: running
- Pass marks: `pass_marks_c3_circuit_trace_lanes.txt` (08:00 UTC, before any controller is trained on pixels).
- What will run: `vision_trace_lean.py`. V10c's staged display and V10's bench. Front ends turn the pixels into
  CH2's 17 lanes: V9f's 'where' front end and slot, and two new ones on the sharp eye (WAY: guide under the pen,
  which way, how much is left, fresh start square in view; PRESS: where that square is). Arms G and LB trained on
  pixels, seeds 1-3; and CH2's toy-trained networks tried on pixels with no further training.
- Yardstick: V10d's GRU on raw lanes (coverage 0.78-0.80, started and finished 40-43%).
- Front ends changed before training (NOTE 1, 08:40 UTC): the start square is found by C2d's fovea front end; WAY
  gives six numbers and was trained for 2,000 updates with slips and jolts.
- Selftest passed on the rented machine at 09:12 UTC (NOTE 2). The front ends alone: guide under the pen right on
  99.95% / 98.82% of ticks, direction cosine 0.994 in the median, start square's place 0.42 px off. CH2's
  hand-written controller on the pixel lanes: 95.6% of strokes started, median coverage 0.95, 63.0% started and
  finished (triangles 0.70 and zigzags 0.64 covered; it has no memory).
- T0 (reported, not marked; digest of 09:50 UTC): CH2's nine toy-trained networks on the pixel lanes, no further
  training. All cover 0.93-0.95 of the path. Started and finished: G 54.59, 53.22, 56.65%; L0 5.31, 7.69, 19.92%;
  LB 0.00% on every seed (it never lifts its pen; its ink wanders). Every network and the hand-written controller
  cover the same share of each shape: triangles about 0.68, zigzags 0.65, squares 0.90.
- Why (`c3_diag.py`, a diagnosis that scores nothing; NOTE 3 in the pass marks): on these lanes the hand sets off
  along the END of the path for 22% of rings, 42% of squares and 59% of triangles, whose paths end a few pixels
  from their start; none of those strokes ends properly. What-if runs with the canvas's truth in place of one
  reading, hand-written controller, strokes started and finished: as is 63.02%; true "finished" 62.33%; the
  teacher's direction for the first 5 pen-down ticks 81.88%; the teacher's direction always 95.81% with coverage
  1.0 on every shape. So the approach, the press and "guide under the pen" from pixels are good; the direction
  reading is what loses strokes. CH2's toy lanes hid this: they are made from the canvas's own progress.
- Result of the six pixel-trained runs: none yet (started 09:16:44 UTC beside C2d's runs; about 15:10 UTC).

## CH2: can the layered circuit trace strokes on clean lanes?            14 Dec 2026, 07:55 UTC   status: done
- Pass marks: `pass_marks_ch2_circuit_trace_toy.txt` (06:49 UTC, before the script; NOTES 1-3).
- What ran: `hand_trace_toy.py` (sha256 0d9fdbfb...), arms G (GRU), L0 and LB (layered circuit without and with
  receptor banks), seeds 1-3, 1,500 updates, processors only. V10's canvas logic and bench (`vision_draw.py`) with no
  screen: the network gets 17 noisy lanes that front ends could give (`../INTERFACES.md`) and answers move,
  velocity and pen. First started on Modal at 07:02 UTC and cut off by its spend limit; run again from the start
  on a rented machine, 07:27-07:55 UTC (NOTE 3).
- Result, from `results/hand_trace_toy/digest.txt` (sha256 15484040...). Strokes started and finished, seeds 1-3:
  G 99.92, 99.84, 99.92%; L0 96.34, 97.49, 99.14%; LB 99.92, 100, 100%. Median coverage 1.000 for every arm, seed
  and shape (lines, arcs, rings, corners, squares, triangles, zigzags). Median distance from the path 0.25-0.29 px.
  No stray ink.
- Verdict: V, C, E and L all pass on every seed (both circuit arms pass V10's D0-D3). My chances beforehand were 80,
  30, 30 and 45%: too low for the circuit on all three of its marks.
- What it changes: on clean lanes the circuit traces every shape, including the squares, zigzags and triangles
  that V10d's GRU on raw lanes could not. Receptor banks help tracing (LB above L0), though they made no difference
  to pointing in CH1. Tracing moves to pixels as C3.
- Files: `hand_trace_toy.py`, `results/hand_trace_toy/` (README, digest, checksums). The nine result files and
  networks are on the rented machine.
- Cost: about 30 minutes of a machine at USD 0.138 an hour, shared with C2d.

## C2d: the circuit pointer on the real pixel bench, through front-end lanes   14 Dec 2026, 12:44 UTC   status: done
- Pass marks: `pass_marks_c2d_circuit_pointer_lanes.txt` (06:05 UTC; NOTE 1 06:41, NOTE 2 06:56).
- What runs: `vision_circuit_lean.py` (sha256 d63ff3c6...). Y8's pixel pointer bench (`vision_eye.py`). Two small
  shared-weight front ends read the pixels and the network gets only their lanes: world PIX (14 lanes: hand, V9f's
  target slot, the sharp eye's offset) with arms G, L0, LB; world PIXF (42 lanes, no slot, the network must hold a
  flashed place itself) with arms G, LB, LBH (LB with hold cells). Seed 1's six runs started 06:56 UTC, 1,500 updates
  each, about 3 hours; seeds 2 and 3 follow.
- Selftest (passed 06:54 UTC): the new fovea front end says "target in view" on 100.0% of 1,422 such ticks and "not
  in view" on 99.93% of 6,770 others, place off by 0.01 px in the median; a hand-written controller on PIX's lanes
  reaches 91.07% of 403 new targets within 2 s, stops 0.473 px off and keeps still in 100% of 482 quiet stretches.
- How it ran: seed 1's six runs were cut off on Modal at 07:05 UTC before their first 100 updates (NOTE 3). On the
  rented machine the front ends were trained again (same figures to the last digit), the selftest passed, and all
  18 runs ran together from 07:44 to 12:44 UTC, every one ending cleanly (NOTES 4 and 5).
- Result, from `results/circuit_lean/digest.txt` (sha256 313eb7e7...), T-E50 (600 fresh streams), seeds 1, 2, 3.
  Targets reached within 2 s / stop error / still in quiet stretches:
  PIX: G 92.25, 91.96, 92.18% / 0.55-0.56 px / 99.7%; L0 92.53, 92.50, 92.53% / 0.65-0.80 px / 99.7%;
  LB 92.69, 92.47, 92.64% / 0.38-0.54 px / 99.7%.
  PIXF: G 97.48, 95.18, 97.20% / 0.41-0.42 px / 85.27, 99.64, 99.58%; LB 98.57, 99.02, 98.98% / 0.45-0.50 px /
  99.2-99.4%; LBH 98.60, 96.99, 98.19% / 0.41-0.56 px / 96.4-99.4%.
- Verdict: V, P1, P2 and P3 pass on every seed; P4 fails. The layered circuit meets the plan's pointer gate on the
  real pixel bench (90% reached, within 1 px, still in 90% of quiet stretches), with or without receptor banks,
  level with a GRU on the same lanes. My chances were 15% for P1 and 45% for P2; every seed-1 guess was too low.
- What it changes: (1) the earlier pointer failures came from feeding the circuit 3,074 raw lanes, not from the
  circuit; front ends, then lanes, then the circuit is the way to build v1's hand. (2) PIX's 92.5% is the slot's
  ceiling. Without the slot, with the 'where' front end's map fed in directly (PIXF), the circuit with banks
  reaches 98.6-99.0% and keeps the place itself; hold cells added nothing there (so P4 failed). (3) Gemini's
  handoff named a passing circuit pointer as what the "smoosh" test was waiting for: it is no longer blocked on that.
- Limits: front ends trained once (seed 1) and frozen; no arm reaches a target already on the screen at power-on;
  the pointer is on its own here, not inside one circuit with words or drawing.
- For anyone building on it: the lanes are in `../INTERFACES.md` (PIX, PIXF). The networks and the 36 result files
  are on the rented machine only.
- Cost: 5 hours of a machine at USD 0.138 an hour, shared with CH2, C3, C3b and C3c.

## CH1: can the layered circuit steer and hold a pointer on clean lanes?       14 Dec 2026, 05:57 UTC   status: done
- Pass marks: `pass_marks_ch1_circuit_hand_toy.txt` (04:40 UTC, before the script; NOTES 1-4).
- What ran: `hand_toy.py` (sha256 1f5b893f...), 18 runs (2 worlds x 3 arms x 3 seeds), 1,500 updates, processors only.
- Result, from `results/hand_toy/digest.txt` (sha256 017822a2...). New targets reached within 2 s / stop error:
  - LIT (the target's offset stays lit): GRU 100, 100, 100% / 0.35-0.47 px; circuit with no bank (L0) 100, 99.89,
    100% / 0.43-0.48 px; circuit with banks (LB) 100, 100, 100% / 0.48-0.49 px.
  - FLASH (the place is shown for 3 ticks and must be held): GRU 100, 100, 100%; circuit with banks only (LB) 71.79,
    69.86, 75.28%; with hold cells (LBH) 100, 100, 100% / 0.45-0.49 px. The hold switch sat at 0.001-0.008 at rest
    and 0.99 at a flash.
- Verdict: V-LIT, V-FLASH, A1, B1, B2 pass. A2 fails: the circuit without a bank also passed, so my prediction that
  the pointer failed for want of receptor banks was wrong. The earlier pointer failures (C2b 3.6%, C2c 55.4%) more
  likely came from feeding the circuit 3,074 raw lanes.
- What it changes: the circuit can drive a pointer as well as a GRU when it is given clean lanes, and hold cells
  give it a working memory of its own. C2d tests the same networks on pixels.
- Correction on record (NOTE 4): Gemini's M1 had already held 30-31.5 of 32 bits for an hour with a different native
  memory cell, so CH1's hold cells are not the first native memory on this bench.
- Files: `hand_toy.py`, `results/hand_toy/README.md` and `digest.txt`. Networks were not kept.
- Cost: about USD 0.70 (cloud processors).

## Where the files are
Branch `claude-v1-hand` (pushed 14 December with the owner's OK): `checkpoint-2026-12-14` plus the files of CH1, C2d
and CH2 and this board.
