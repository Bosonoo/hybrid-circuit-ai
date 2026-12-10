# Checks run during the nights of 10 and 11 December

These are the small scripts behind statements in the pass-mark files and MORNING_REPORT_11_DEC.md. Each one checks a
single thing; none of them trains a network that is kept. They were run from a scratch folder with the lane_bench
folder as their first argument (`python -I <script> <path to lane_bench>`), on the processor unless stated.

| script | what it checks | used in |
|---|---|---|
| cpu_probe.py | where a `--device cpu` run still touches the graphics card | the card wedge of 10 Dec |
| key_check.py | which keys each circuit typist can hit | pass_marks_freq_keyboard.txt |
| session_probe.py | why one unbroken conversation printed only "?" for G (the leading line break) | pass_marks_converse.txt |
| greedy_probe.py | naming the subject at temperature 0.02 against 0.5 (extra measure, not a mark) | pass_marks_converse.txt |
| frame_probe.py | given the teacher's answer up to the subject word, does it name the subject? (extra measure) | pass_marks_converse.txt |
| pad_probe.py | whether the test's left padding changed the answers (it did; the test was corrected) | pass_marks_converse.txt |
| copy_mem_probe.py | the leaner copy path gives the old one's numbers and gradients | remember.py |
| chunk_probe.py | an update done in chunks of rows gives the whole batch's gradient | remember.py |
| init_probe.py | dry run of `--init-from` in a scratch folder | pass_marks_turns.txt |
| window_probe.py | stepping one character at a time equals training's numbers on runs longer than the 256-note ring | pass_marks_turns.txt |
| turns12_probe.py | dry run of the 12-turn practice in a scratch folder | pass_marks_turns.txt |
| stream_diag.py | why the stream network's held-out score is worse than its training score | pass_marks_stream.txt, 5:30 am |
| stream_diag2.py | the score from the state training ended in, and whether a cold start recovers | pass_marks_stream.txt, 5:30 am |
| stream_diag3.py | which held-out rows make the score huge | pass_marks_stream.txt, 5:30 am |
| stream_diag4.py | when a row breaks, answer by answer | pass_marks_stream.txt, 5:30 am |
| warm_check.py | the warm start, tick by tick, equals training's window from the same state | pass_marks_stream.txt |
| e_speed.py | circuit E's update time for 32, 64 and 128 rows: the same time, so the card waits on launches | pass_marks_turns.txt, 7:49 am |
| graph_check.py | `--graph` (replayed updates) and the circuits' 256-note training ring give the same numbers; timings. Its second argument is a folder holding remember.py as it was before that change (remember_before_graph.py) | pass_marks_turns.txt, 7:49 am |
| seg_check.py | `--seg 8` (keep every 8th state, work the rest out again) gives the same loss and gradients, replayed or not; memory and time | pass_marks_turns.txt, 8:08 am |
| piece_check.py | the replay by 64-character pieces gives the loss and gradients of learning through the whole run; time, card and process memory | pass_marks_turns.txt, 8:38 am |
| vision_why.py | per target: does the vision network say move at all, first move towards it, how close, stop short, cursor estimate | pass_marks_vision.txt, 9:07 am |
