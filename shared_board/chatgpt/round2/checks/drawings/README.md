# What each model drew

[Explanation](../../LEADS.md#a-missed-stop-or-a-wrong-turn) ·
[Original answers](../../results/DPA/) · [First errors](../../results/DPT/)

Read across one row to compare exactly the same correction and
the same intervening turns. The model was asked three independent
questions from a copy of the same state. What is the picture?
Draw it from memory. Draw it with the full name repeated. No
response helped the next one. All eight triples below were kept
out of practice. There are 16 cases per triple at both delays.

| Drawing | Original | Relative turns | Pulse | Local update |
|---|---|---|---|---|
| Big line up | [DW1](DW1/0.txt) | [DW1R](DW1R/0.txt) | [PW1](PW1/0.txt) | [PW1R](PW1R/0.txt) |
| Small left corner down | [DW1](DW1/1.txt) | [DW1R](DW1R/1.txt) | [PW1](PW1/1.txt) | [PW1R](PW1R/1.txt) |
| Big right corner left | [DW1](DW1/2.txt) | [DW1R](DW1R/2.txt) | [PW1](PW1/2.txt) | [PW1R](PW1R/2.txt) |
| Small left hook right | [DW1](DW1/3.txt) | [DW1R](DW1R/3.txt) | [PW1](PW1/3.txt) | [PW1R](PW1R/3.txt) |
| Big right hook down | [DW1](DW1/4.txt) | [DW1R](DW1R/4.txt) | [PW1](PW1/4.txt) | [PW1R](PW1R/4.txt) |
| Small left square up | [DW1](DW1/5.txt) | [DW1R](DW1R/5.txt) | [PW1](PW1/5.txt) | [PW1R](PW1R/5.txt) |
| Big right square right | [DW1](DW1/6.txt) | [DW1R](DW1R/6.txt) | [PW1](PW1/6.txt) | [PW1R](PW1R/6.txt) |
| Small zigzag left | [DW1](DW1/7.txt) | [DW1R](DW1R/7.txt) | [PW1](PW1/7.txt) | [PW1R](PW1R/7.txt) |

## How to read a row

The [first case](DW1/0.txt#L10) starts with a small left hook
and changes the request to a big line going up. The goal is
`U6.` meaning go up six steps and stop. The first circuit,
C1, said “Your picture is a big line going up.” correctly. It
drew `U6R6.` from memory. Its first error was at position seven,
where it should have stopped. The request with all the words
gave `U6.`. The matched GRU got the drawing right both ways.
The next two circuit seeds made different errors at the same
position. The table shows every case, including failures in
either direction.

Here R, U, L and D stand for right, up, left and down. An
extra period represents the actual stop character. An ending
question mark indicates that no stop was emitted. `7.end` is
the first error's one-based position and what was required
there. An answer that is not a pen path is quoted literally.
The final column is OK if and only if the description matched
in full, including punctuation and stop. Delay 0 asks immediately.
Delay 12 inserts the twelve messages shown. Every family sees
the same text.

These are word and pen-step trials. [O1's two-stroke plans](../../LEADS.md#1-what-960-of-960-actually-tested)
use a different set of shapes, corrections and passing rules.
The records here show the unedited DPA outputs. They include no
observer reconstruction. Run `python -I -B path_answers.py`
from round2 to check all the figures against the DPA and DPT
tables. Add `--export` to regenerate this view from public files.
