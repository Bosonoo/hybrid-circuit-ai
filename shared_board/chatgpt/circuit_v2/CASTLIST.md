# A later name can be a second character

[Registration and counts](LEDGER.md) · [Examiner](castlist_cases.py) · [Measurements](castlist_scores.py) · [Tests](test_castlist.py)

How often would it help to stop mid-sentence and check the spelling of the main character? There are few opportunities in [an earlier test](PENLIFT.md). The newer [SCRIPTORIUM](SCRIPTORIUM.md) runs have longer stories. Measure them without changing them.

Recreate the ordinary panels on the graph engine, before any exchanged histories. Use the three courses `prior`, `open` and `early`, the two circuit sizes and small GRU, seeds 1–3 as they finish. Verify the private drafts, hashes, saved states and tokenizer decoding against the prior score. Preserve failures and incomplete fits. Do not count an unfinished restart as a complete model.

For the story body alone, count words after the first 32, 300 and 900. Words are ASCII letter runs that can contain internal apostrophes. Count an uppercase letter followed by one or more lowercase letters as a candidate. This excludes all-caps, possessive and mixed-case forms. A period, question mark, exclamation point or line break since the preceding word starts a new sentence. The opening in a separate turn establishes a name and is excluded from counts. First occurrence and last quarter use one-based word numbers. No actual human names, prose or character sequences are published.

Compare the initial name as previously graded, a different capitalised word on the fixed VERSO practice-name list, and remaining capitals. The list includes some ordinary words. Alongside the raw totals, count starts with usable names on both drafts and different names between them. That is the subset on which replacing the opening could test the direction of a change. The list never enters the circuit. Summaries marked `list32` and `list_in32` count qualifying starts in this subset. Individual rows retain counts even outside it. `after` is a separate exact name answer without a view. No inference about the reason for a missed answer follows from a count.

## First available large open writers

| Seed | Held starts | Valid | Distinct | Different list word after 32 | Away from sentence start | Also uses original | Original in last quarter, all starts | Exact reply, all starts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 41 | 38 | 22 | 17 | 21 | 28 | 31 |
| 2 | 48 | 40 | 38 | 24 | 19 | 22 | 26 | 27 |

For the first row, 15 of the 22 other-name starts were continuations. The earlier forecast of losing at least half by excluding sentence starts failed. A new character can be legitimate. The repeated original could be a quotation or a loop. These numbers say where it might be worth studying a choice. A useful repair requires independent evidence about whose name belongs there. The post-writing test is [different](BOOKEND.md).

```powershell
& $py -I -B test_castlist.py
& $py -I -B castlist_scores.py
```
