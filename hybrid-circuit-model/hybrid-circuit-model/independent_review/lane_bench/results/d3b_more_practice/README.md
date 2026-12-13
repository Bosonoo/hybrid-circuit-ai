# D3b: told facts with four times the practice (13 December 2026)

Written 13 December, 09:00 UTC (8:00 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_d3b_more_practice.txt` (08:02 UTC). Code: `d3b_more_practice.py`
(sha256 f1167d59...), which runs `d3_facts.py` unchanged except for 4,000 updates instead of 1,000. Ran on one Modal
H100, three seeds side by side, 08:04-08:48 UTC. `digest.txt` was made on Modal and copied here with its sha256
checked (22428154..., 2,152 bytes). Results, logs and networks stay on the Modal volume `circuit-results`.

## Result: more practice made told facts worse

| | Before | D3, 1,000 updates | D3b, 4,000 updates |
|---|---|---|---|
| Fact told just before, named | 0-2% | 59-72% | 36-48% |
| After two ordinary turns | 0% | 25-31% | 10-18% |
| Made-up words, one turn later | 0% | 20-34% | 8-17% |
| Correction followed | 0-1% | 48-67% | 31-45% |
| "I don't know" when never told | 0% | 0-0.4% | 9-12% |
| Invents a value instead | 0% | 99% | 88-91% |
| Held-out bits (old skill) | 0.864-0.918 | 0.864-0.894 | 0.913-0.944 |
| Follow-up mark (T1's measure) | 77-78% | 78-79% | 81-82% |

- **D3b1 fails:** the mean over d = 0-2 fell on every seed, where I expected a rise of 10 points (75%).
- FT1-FT4 fail again. FT5 fails on seeds 1 and 3: held-out bits rose by 0.071 and 0.054 (allowed 0.05).
- FT6 passes: a restart that keeps the notebook changes little.

## Why

The training loss kept falling (0.80 to 0.36 bits a character), so the networks learned the practice ever better.
But the test uses names never practised. The examples show the networks answering with other names from memory
("Your best friend is called Dexter." after "Dylan"; "Your sister's name is Rusty." when never told), and the copy
path cutting names short ("Char" for Charlie). Longer practice taught them to recall, not to copy.

## What it means for v1

By the rule fixed before the run: **more practice alone does not help, so fact slots become a required part of
v1's core.** A told fact must be written somewhere it can be read back exactly, by key, rather than left for the
copy path and the GRU's state to carry. Gemini's engram slots are the candidate, and Stage 2 tests them on the GRU
core against D3's marks before anything is scaled up.

A note for the sleep test (D4, running now from these networks): its first owner's facts were all named the next
morning (16 of 16), which suggests that what the notebook fails to hold, sleep can still keep.
