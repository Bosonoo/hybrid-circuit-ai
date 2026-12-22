# What else was on the page?

[Registration](LEDGER.md) · [Ink masks](closeread_cases.py) · [Replay](closeread_run.py) · [Tables](closeread_scores.py) · [Tests](test_closeread.py)

[BOOKEND](BOOKEND.md) repaired names in long drafts but also lost three previously correct ones. All three answers were later words visible on the page. At the verified [end state](ENDPAPER.md), after the choice to look, change the extent of the available text. The same 52M and small circuits and the small GRU participate independently, with seeds 1–3, as earlier trials complete. No fit. These are controlled interventions on a simulated document, with no new motor run. The separate [revision](BOOKENDR.md) keeps the full page.

## Method

Use the first 288 characters and the original VERSO contact for the open course. Use only the independently verified letter images. A mask blanks runs of ASCII letters, preserving length, spaces and punctuation. Test the whole, first 1, 4, 8 and 16 words, and omission of the first word. For the name also use the other document, blank, both reciprocal combinations of the first eight words and the rest of the paired opening, and a fixed random scramble of the remaining letters. Use one separating space when joining two sections. Keep order and occupied positions unchanged for the scramble. Preserve the same stored name decisions and also count the responses with access imposed at every start.

For all roles check the unaltered results against the original record. Compare name choices and delivered text against the actual [simulator visits](BOOKEND.md) including blocked, empty and exchanged comparisons. Preserve the first different piece including termination as a zero-based index. A value of −1 means the same output sequence. The stored score also records the exact image reading and signature per window. A new process replays all 96 whole and eight-word answers to the name question. No credential, model, recorded frame, private answer or story is needed to read the score tables.

## Large open writer, seed 1

The name result matched all 48 earlier ordinary, blocked, blank and exchanged submissions. With its 24 choices fixed, whole gave 33 correct, 1, 4 and 8 each gave 36, and 16 gave 35. Omitting the first word dropped to 25. The eight-word condition restored all three spoils and lost no other answer. Exchanging only the tail gained three and lost two, while scrambling it gained two. The later content can affect the result even with the initial name intact. All 96 replayed answers matched. Await independent seeds before adopting a new reader.

| Imposed view, out of 48 | Name | Next line | Item | Occupation |
|---|---:|---:|---:|---:|
| Whole | 36 | 21 | 13 | 8 |
| First word | 40 | 22 | 11 | 0 |
| First four | 40 | 21 | 6 | 20 |
| First eight | 40 | 22 | 14 | 20 |
| First sixteen | 39 | 22 | 18 | 14 |
| Omit first | 21 | 10 | 12 | 8 |

The best fixed extent depends on the question. The writer elected only one occupation look. The twenty with imposed access are an intervention. On this exam the name is requested first in the story itself. A fixed early emphasis will be especially favoured.

```powershell
& $py -I -B test_closeread.py
& $py -I -B -u closeread_run.py $h onceballadlarge 1
& $py -I -B -u closeread_run.py $h onceballadlarge 1 --restart
& $py -I -B closeread_scores.py
```
