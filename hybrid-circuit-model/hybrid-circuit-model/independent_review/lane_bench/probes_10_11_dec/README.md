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
