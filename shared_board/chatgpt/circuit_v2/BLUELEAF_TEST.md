# BLUELEAF test • ordinary requests and a change of mind

Cases and scoring fixed 2026-12-24 15:06:24 UTC before fitting. See [BLUELEAF_TEACH](BLUELEAF_TEACH.md) for the decision thresholds. [BLUELEAF](BLUELEAF.md) documents the source and the use of incomplete examples.

Use `python -I -B blueleaf_cases.py`. 192 visits, 96 pairs, 12 per family. Fingerprint `cff2dd228ab4dfaa0bf6d80e2c89703cc9cffb175b485874f773b425ac792b82`. Protect 1,465 normalised prompt strings across both new exams and the 96 legacy controls from identical source prompts, set digest `d466e687d04b70f055638707b7d11ba3606a2363eecdfb6af16ee5fdd0b2a00c`. This is an exact overlap filter after lowercasing and keeping alphabetic words. Related tasks, names, digits, punctuation, paraphrases and pretraining cannot all be separated by this test.

* One history, one evolving state. Paired changes affect the requested position, alphabetical direction, side of a divider to copy, speaker preference, prior transfer, actual versus possible edit, access to evidence or cancelled request. Where instructed, a reply should be no more than the short requested text. For silence, end immediately. All turn types arrive through the same speaker channel. Fixed old output mask. Greedy generation, 12 pieces per response including end. After an overrun feed the actual state into the next request without offering an ending. Count every masked greedy proposal separately. These are language outcomes only.
* First mark is a final answer exactly matching the reference after trimming surrounding whitespace, folding case and removing terminal .!? as in V2. A stop must have been emitted. The copy and sorting tasks also report the exact raw form. Independently count exact visits, opposing pairs, first errors, first-turn and later answers, non-silence, excess output and examples spoiled. The ≥10 point improvement needs ≥20 more of 192 final replies including the requested silences. Withhold promotion on more unwanted replies. The cases are small and repeated on purpose. Stronger claims need varied human requests, blind inspection of narrative quality and more difficult transfers.
* The common unaided 960 earlier situations and the older retention controls are counted by [WORLDSCHOOL_EXAM](WORLDSCHOOL_EXAM.md), with 864 longer cases and 96 shorter controls in total. Earlier thresholds and 192-position limits still apply to the constrained story set. These do not measure long-form composition.
* For guided loss, select 192 distinct prompt families per source from eligible development rows by a fixed hash of the family, then the first occurrence. Use all answer targets and all available prior tokens, allowing the circuit to carry over window boundaries. No truncation or sequences chosen by score. Never turn guided scores into conversation credit. All three initialisations use the same examples. The random order in the training split varies by seed. Report each seed, not just the best one.

## First 1,000 updates • all three writers

Original writer → instruction block, identical fresh-process replay. These are repeated questions. A rising total can reflect greater willingness to stop.

| Seed | All turns /384 | Correct with words /300 | Spoken repairs, spoils | Silent on request /84 | Blank when words required /300 | Last reply /192 | Whole visit /192 | Both visits /96 |
|---|---|---|---|---|---|---|---|---|
| 1 | 86→152 | 86→87 | 22, 21 | 0→65 | 0→27 | 29→18 | 25→12 | 5→2 |
| 2 | 108→184 | 108→100 | 13, 21 | 0→84 | 0→36 | 51→65 | 17→35 | 3→6 |
| 3 | 83→158 | 83→82 | 29, 30 | 0→76 | 0→64 | 32→37 | 23→30 | 0→2 |

Final-turn gains −11, +14, +5 are all below +20. Correct spoken responses collectively fell 277→269 over 900 repeated turns even though the total including silence rose 277→494. Analysis of the paired ongoing request, withdrawal and changes appears in [TURNTAKING](TURNTAKING.md). A request for silence receives credit only on an immediate emitted stop. [Ordinary scores](metrics/education_ordinary_001.csv) and [paired turn changes](metrics/education_changes_001.csv).

At these first checkpoints every seed also got zero of 48 complete warning events in the original interrupted setting. Invented character names recovered 4→1, 39→29, 3→8. Other complete reasoning pairs 0→1, 0→2, 0→4 of 288. The easier prediction of better average token loss held. No practical language improvement is established.

## First instruction plateau • figures for seed 1

Checked two opposite evaluation orders with identical proof on the writer that stopped at 19,000 updates. This is one of the three starts. Only the request and writing traces and the last inherited layer changed, 4,524,288 of 52,464,160 coefficients. It consumed 64,292 of 96,803 training conversations, 19,001 of 28,673 windows. This is a stopped trial. The remainder of this file and the next file are not part of this result.

| Free responses | Parent | 1,000 | 19,000 |
|---|---:|---:|---:|
| Exact when a reply was needed /300 | 86 | 87 | 71 |
| Correctly silent /84 | 0 | 65 | 66 |
| Correct final turns /192 | 29 | 18 | 9 |
| Complete visits /192 | 25 | 12 | 7 |
| Both opposing visits entirely correct /96 | 5 | 2 | 0 |
| New non-story opposing histories /288 | 0 | 1 | 30 |
| Earlier interrupted story, own name /48 | 4 | 1 | 32 |
| Earlier interrupted story, structure /48 | 19 | 32 | 44 |
| Earlier interrupted story, all event facts and action /48 | 0 | 0 | 0 |
| New long story, own name /48 | 3 | 2 | 31 |
| New long story, structure /48 | 2 | 14 | 46 |
| New long story, all event facts and action /48 | 0 | 0 | 0 |

The 30 pairs break down as 18 on the intent task on new situations, 10 on the same task with changed wording, one each on verbs with new situations and changed wording. Zero on the long conditions and zero paired successes on parcels or supplies. The intent task asks about earlier colour choices, including withdrawals. It does not require pressing a button. On the old 24 controls per task, change/remember/stop/talk went from 21/23/0/0 to 20/24/24/4. The loss of a change answer is 4.17 points on that small panel. [CAMPFIRE](CAMPFIRE.md) prose reached a median 65 words from 13, maximum 160 from 29, zero long passes and zero complete story/discussion histories out of 24. [TINBOX](TINBOX.md) had 9/24 sums against 0 at entry and 12 at step 10,000, only 1/48 histories with both location answers and 0/48 correct story events. The arithmetic improvement did not keep growing.

**Do not promote.** Silence inflates the combined short-turn score while actual answers get worse. Correcting a name on demand and connecting the people, working equipment and consequences while writing are separate tests. See [READMETER](READMETER.md), [ROOTPRESS](ROOTPRESS.md) and [BLUELIFT](BLUELIFT.md).
