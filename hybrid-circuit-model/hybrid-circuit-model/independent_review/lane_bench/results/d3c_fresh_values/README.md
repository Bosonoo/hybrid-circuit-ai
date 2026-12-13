# D3c: told facts practised with fresh made-up values (13 December 2026)

Written 13 December, 09:45 UTC (8:45 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_d3c_fresh_values.txt` (09:05 UTC). Code: `d3c_fresh_values.py`
(sha256 1df97059...), which runs `d3_facts.py` unchanged except for the practice values. Ran on one Modal H100, three
seeds side by side, 08:57-09:15 UTC; selftest passed (69% of practice values fresh, none a test value).
`digest.txt` was made on Modal and copied here with its sha256 checked (a6addfe3..., 1,575 bytes).

## The change

D3 drew practice values from fixed pools (two thirds of 153 names, 24 colours, 60 foods and 60 towns), so a network
could do well in practice by recalling pool names, and D3b showed that longer practice did exactly that. Here 70% of
practice values are made-up words never seen before or again, so recall cannot work and only copying can. Everything
else is D3's: the same starting networks, 1,000 updates, the same tests on values never practised.

## Result: copying works

| | D3 | D3c |
|---|---|---|
| Fact told just before, named (held-out values) | 59-72% | **86-92%** |
| After one ordinary turn | 48-60% | **83-88%** |
| After two | 25-31% | 48-52% |
| Made-up words, just before / one turn on | 31-40% / 20-34% | **99-100% / 99%** |
| Correction followed | 48-67% | **79-89%** (old value 0.6-1.6%) |
| Other fact kept after a correction (FT3) | 29-36% | 39-53% |
| "I don't know" when never told | 0-0.4% | 0-0.6% |
| Old skills (FT5) | kept | kept |

- **D3c1 passes** on every seed (FT1's mean over d = 0-2 rose by 23-29 points). I gave it 55%.
- FT1 still fails, only because of d = 2 (48-52%; the mark is 85%). Two ordinary turns often push the fact past the
  256 characters the copy path can see, so that part is the ring's size, not learning.
- FT2 fails narrowly (79-89%, mark 90%). FT3 fails. FT4 fails as predicted: nothing here practised "I don't know"
  more often.

## What it means for v1

By the rule fixed before the run: **Stage 2 practises told facts with fresh made-up values, as well as adding fact
slots.** Practising on values that never repeat turned a weak skill into a strong one within a conversation, at no
cost to old skills. What remains is reach (facts more than a turn or two back), corrections at 90%, and "I don't
know"; the fact slots are for the first, and Stage 2's practice must raise the share of untold questions for the last.
