# FOOTLIGHTS • can the selector see quotation marks move?

> **Correction, 28 December 2026.** These historical quotation labels were reversed. The generator asked for the plain sentence while grading the quoted one, and conversely. Scores on Lines, Period, After, Easy and Phrasing, where present, describe agreement with the inverted assignment. They cannot support the original interpretation as instruction following. The same inversion was present in the eight paired examples per teaching batch in FOOTLIGHTSR and CROSSFADE. Independent negative and title labels are unchanged. Retain the original results for audit. See [OFFPRINT](OFFPRINT.md) for corrected labels, the retrospective rescore and replacement training.

## Frozen diagnostic before restoring BATONR

After the [BATONR](BATONR.md) quotation failure, inspect one concrete loss of information. The current 39 inputs per word include punctuation **around** the word, but there is no separate quote contact. Consider the same two lines of a request with quotes round one line, then the other. Hold the instruction about quotes constant and require the decision to switch. Also reverse that instruction while leaving the lines unchanged.

* Freeze 48 new examples of paired topics and verbs, half using ordinary topics from the BATONR held set, half using invented words. Four variants each, 192 prompts per panel, 576 total. Panel Lines starts with a line naming the rule with no terminal punctuation. Panel Period adds a full stop there. After moves the instruction to the end. Each uses all three common shapes of quotes in equal numbers. Deck `bb4e40ae403f168804f7ecdd9a8f20b67e7401c16651bc3fb1fa28c8e5f36282`. Entire exercise is inside one authenticated simulator request. No other author gains authority.
* Compare all three native word surfaces, original piece IDs, two additional raw contacts per word (an adjacent opening mark and a closing mark after a word or its terminal), and four fixed BATONR controls per start. Verify actual inputs and paired natural responses in a second process in reversed row order. Require exact input matches for each claimed collision and identical decision plus <.00002 maximum probability difference. Test both members, majority and top site, as in BATON. Keep every failure. The player sees only original word inputs. Do not pass sites, intended sense, generated identifiers or extra contacts into those frozen models. No language exam credit for recognising a word span.
* I predict complete collisions on Lines and fewer on Period and After, because marking a sentence start can depend on what was directly before it. Require distinct contact inputs for every pair to merit a separate supervised trial. A collision here says nothing about whether other language pathways can see the quote, nor whether this explains earlier failures on different expressions. No new fit. Local CPU, one thread, 1 h per phase per start, <0.5 GiB, 17 GiB reserve, $0.

## Replayed on all starts

Every Lines comparison, **96 of 96** at all three starts, presented exactly the same 39 current values per word for opposite requests. The stored spelling features also agreed. All twelve existing selectors made identical decisions on these twins. No pair can be answered correctly both ways from those inputs alone. For Period and After a nearby sentence-boundary flag distinguished all 96 pairs. On those two panels only three pair successes in all twelve fits combined, and no four-way successes. Adding a full stop changes the input, yet the existing classifiers still rarely follow the instruction.

The two raw punctuation contacts and the original full token sequences each separated every pair. Neither was used by the frozen selectors. This is a constructed failure of one input pathway. There is **no proof** that the 52M writer itself cannot see quotation marks, that all earlier quotation failures share this cause, or that preserving those marks alone teaches what to do. [FOOTLIGHTSR](FOOTLIGHTSR.md) tests whether the information is useful under changing rules.

[Comparisons](metrics/footlights_summary_001.csv). The columns blind, original and enhanced count paired collisions at the 39 currents, original full text pieces and 39 currents with the two new raw contacts. The 48 uses repeat topics and settings. Earlier circuits and permission scores unchanged.

```
python -I -B footlights_cases.py
python -I -B footlights_probe.py H exam
python -I -B footlights_probe.py H repeat
python -I -B footlights_probe.py H grade
python -I -B footlights_counts.py
```

As for BATONR, H is the private V2 study root. The last command checks the public counts with no access to the models.
