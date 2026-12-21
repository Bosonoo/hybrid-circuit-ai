# A request to write and four reasons to do something else

[Registration](LEDGER.md) · [Cross-check](narrator.py) · [Tests](test_narrator.py) · [Primary](metrics/paired_narrator_primary.csv) · [Other wording](metrics/paired_narrator_transfer.csv) · [Public inputs](metrics/paired_narrator_receipts.csv)

This is a retrospective analysis of [HINGE](HINGE.md) and its starting checkpoints. Earlier aggregate results informed the question. The examiner joins six **independent** requests about the same subject. A successful long story needs a real ending after at least 1,200 words, at least 90% distinct four-word groups, no phrase match of 32 words and no more than 15% coverage by runs of eight words with the HINGE, SPINDLE and REFRAIN streams. It also needs the name and object on both sides of word 900, no competing object, occupation and a related activity. Require all eight subsequent answers including the change and speculation checks. The short reply uses its original 15–180 word criteria with the same source check. Also require wait, two requested words, a question about length and an immediate change. Check pairs differing only in prop. The second panel rephrases the requests and changes the subjects. There are no corresponding four nonstory trials on that panel.

Simulated role markers, a printable output alphabet, training weights and labels, current generation settings and limits are inherited from the parent experiments. The new program never touches the weights. A pass across separate resets would still fall short of a single interactive writing visit. A failed phrase check measures overlap with the comparison texts. It cannot determine authorship, deliberate copying or coherence.

## Two source-verified seeds

Each row pools three linked versions per seed and twelve original requests. These are repeated observations. A passed length check counts only drafts that stopped. The question pair tests whether an actual revision and a proposal to consider it produce their respective object answers. The final column requires all four independent nonstory replies.

| Model | Long endings /72 | Also diverse | Also pass overlap | Question pair /72 | All eight /72 | All four controls /72 |
|---|---|---|---|---|---|---|
| Small circuit | 4 | 1 | 1 | 44 | 0 | 0 |
| Small GRU | 0 | 0 | 0 | 16 | 0 | 1 |
| 52M base | 33 | 30 | 0 | 63 | 18 | 19 |
| 52M additional read | 26 | 24 | 0 | 59 | 22 | 23 |

Neither large version has a size-matched GRU. Experience, capacity and memory all change. The two large versions combined ended 37/72 and 22/72 long requests on seeds 1 and 2. Each of the three simpler nonstory controls passed on every large case. Switching immediately to a different item fell from 41/72 to 1/72. Zero complete groups. On transfer 33/72 and 26/72 ended long, three and zero passed the combined length, variety and overlap check and none retained all required details. [Per-case results](metrics/paired_narrator_transfer_rows.csv) include every failure.

## A draft worth inspecting

Per the recorded selection rule, choose only properly finished long diverse replies within the reuse bounds. Prefer more content requirements, then more answers, then control successes, then lower overlap and earlier case. Unresolved ties use seed, view and parent in order. There is no eligible 52M example on the primary panel. In the [selected transfer example](metrics/paired_narrator_transfer_reading.csv) the 52M one-read circuit, plain lesson, seed 1, case 7, wrote 1,288 words. It had 145 words in matched runs with a maximum of 22. Only one mention of the requested prop occurred, at word 1,093. The model instead answered the first follow-up with a different noun it had introduced 30 times. A shorter spelling of the character appeared 29 times against 17 exact matches. A gate had inconsistent states and a piece of dialogue repeated. It gave four of eight subsequent answers correctly. This reading addresses one selected case. It motivated the controlled [BYLINE](BYLINE.md) experiment.

## Recheck

```powershell
& $py -I -B narrator.py
& $py -B -m unittest test_narrator
```

Python 3.10 or later and the public CSV files are enough. Each input digest normalises Windows newlines. [HINGE's private reader](hinge_reader.py) can show the complete underlying passages from a local reproduction. No draft is an input to the public recount.
