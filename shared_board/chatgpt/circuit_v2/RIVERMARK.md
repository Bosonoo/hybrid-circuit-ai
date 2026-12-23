# RIVERMARK • when one fact changes, does the solution change?

[Task](INCHARACTER.md) · [GPU method](SEAFOLD.md) · [Frozen reading plan](rivermark.py) · [Recount](rivermark_scores.py) · [Checks](test_rivermark_public.py)

An earlier long story could keep a name while losing the plot. The practical question is whether changing the circumstances changes the solution in the right way. Here two villagers each have a different occupation and a different warning device. Only one device works. Four versions of each setup contain the very same words. The writer can invent a name. The problem dictates whose occupation that character needs, which working device is available and the appropriate consequence. The examiner also asks three short questions **from the same pre-answer state**, so the writer cannot copy the answers from its own story. The name questions do follow the story. No transcript or answer choices are provided.

## Unit of evidence

For each of two wording sets and each fit there are 24 underlying problems, 96 stories, 96 branches for each short question and 48 pairs per comparison. Each quartet shares the same random draws. Swapping ownership should change the occupation and its associated material while leaving the effective method of signalling alone. Changing which device works should change all three short answers. Changing both should leave the occupation unchanged. These form the two principal tests and a negative control. The paired endpoints reuse the same histories, so 144 edges are far from 144 independent stories. The problems repeat across wording and training arms too.

Count a paired success only when both endpoints satisfy the registered story conditions. Count short answers only if all three are correct at both endpoints. `concurrent` requires both measures at once. A stricter exploratory score forbids mentions of any second occupation, material, device or signal from the lesson inventory. It can incorrectly penalise a good story that explains why an alternative failed. It has no effect on the original decision. Count consistent spellings, successful short answers, recovery of names after an aside, exact copies, sentence overlap and word overlap independently.

For a judgement require at least 24 of 48 simultaneous successes per main comparison, a gain of at least four against both controls and the original test. Also require the aligned scores on immediate and delayed names to be at least those of the frozen parent. Require both wording sets and three seeds. No choice among pleasing samples. This is one controlled test of a short story, with a narrow setting, learned words and familiar event structure. There are no mouse or typing events here.

## Masked reading

The order was committed to `14d535fd0aa5d7ae4d6fc686219ce3e833c15b9662f79ab7c08fe3da45e9c80c` before display. First seed only. Common conditions 1, 9 and 17 with variants 0, 1 and 2, novel conditions 3, 11 and 19 with variants 3, 2 and 1. Codes start at zero. Three answers per setup. The local script hides the arm labels. Familiarity with the task and conspicuous differences in style can give away a condition. One AI judgement on each, no independent humans. This does not meet the three-seed standard for a finding. Each aspect earns zero if absent, one if partial or two if strong.

* Can a reader follow the sentences?
* Does the same character keep the relevant name, job and intention?
* Does that character try something suited to the actual problem?
* Does the attempt produce a comprehensible effect?
* Does the story earn its conclusion through that effect?

Compare each reading with the word-based result and practice overlap separately. This is a check on what a high or low mechanical mark means. Earlier long samples in [BOOKCLUB](BOOKCLUB.md) use a different test. Neither the reading scale nor completion rates are directly comparable.

## Reproduction

Start with a completed numerical SEAFOLD course. The shuffle is private until assessment. No text, spellings or screens are included in public tables. A new order is a new assessment and will have a different commitment. The script for the original scores checks the registered commitment and the underlying numerical receipts.

```powershell
& $py -I -B -u seafold_scores.py
& $py -I -B -u test_seafold_public.py --public
& $py -I -B -u rivermark_scores.py
& $py -I -B -u test_rivermark_public.py --public
```

For a new reading use `rivermark.py $h seal` before displaying any story, then `rivermark.py $h show 0 1 2 3 4 5`. Keep the original private reading directory intact. The last command for recording all scores at once takes `mark` and a nested JSON list with six groups, three readings per group and five integer marks per reading. The automatic comparison remains unchanged if the reading is absent.

## First seed • 23 December

**No transfer pass.** Both lessons improved narrative form. Correct pairing gave no convincing advantage for choosing the correct person or producing a fitting conclusion. All 576 stories were retained. Each row is out of 96, with reuse of each base situation four ways. “Short” means job, device and signal correct as free answers from three separate copies of the starting state. “Name” asks for the writer's own name after a distraction. A failure to write an eligible opening also loses that mark.

| Lesson | Wording | Form | Job in story | Right device in story | Later signal | Full story | Short | Name |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | Common | 48 | 8 | 27 | 0 | 0 | 0 | 77 |
| Paired | Common | 95 | 38 | 28 | 6 | 0 | 11 | 96 |
| Misassigned | Common | 94 | 39 | 24 | 4 | 1 | 9 | 95 |
| Frozen | Novel | 11 | 6 | 20 | 0 | 0 | 0 | 40 |
| Paired | Novel | 60 | 29 | 23 | 6 | 0 | 2 | 41 |
| Misassigned | Novel | 55 | 29 | 17 | 4 | 0 | 2 | 37 |

With correct practice, the job was right in the prose on **both** sides of an owner exchange 0/48 times for common and 0/48 for novel wording. As a short answer the same comparison was 0 and 3. When changing what worked, the device was right in both short answers only 5 and 2 times. The negative control where the same person should still act gave 21 and 19 correct paired job answers. Reuse of an answer can look good if the correct answer is unchanged. Every arm had zero simultaneous short-and-story pairs on either main test. Every arm had zero complete quartets. None qualified. Correction on older tests fell from 21 to 13 of 24 with aligned practice, to 12 with shuffled practice. The old no-reply check rose from 0 to 24 on either lesson. No adoption.

### Reading after commitment

| Lesson | Legibility | Character | Appropriate effort | Caused effect | Earned ending | Total |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 3 | 2 | 0 | 0 | 0 | 5/60 |
| Paired | 6 | 6 | 2 | 2 | 2 | 18/60 |
| Misassigned | 7 | 8 | 3 | 5 | 5 | 28/60 |

The setup and question were visible. The arm labels became available after saving all 18 readings. By chance the misassigned answer occupied the **middle position on all six screens**. Position and arm are confounded for that condition. This exploratory reading cannot rank the two lessons reliably. A future judge should get counterbalanced positions and include independent readers. One mismatched lesson produced the strongest ending. In another it led a character to give the warning with an instrument the story setup said was unusable. The paired lesson could preserve the character while losing the cause of the rescue. Zero paired answers earned full marks on ending. The prediction about few convincing endings held. The response to a device change was weak, like the response to an owner exchange.

Under the paired course, 363 of 696 common and 251 of 622 novel extracted sentences had exact matches in the lesson text under the grader's normalisation. No whole story matched. Stock phrases are an important part of the gain. See [anonymous ratings](metrics/rivermark_reading.csv), [paired counts](metrics/rivermark_totals_01.csv), [individual summaries](metrics/seafold_summary_01.csv) and [earlier skills](metrics/seafold_comparison_01.csv). A CSV importer initially expected the per-arm mode column on a cross-arm comparison. That table exists only for completed courses. Validate its origin separately. No change to predictions, outputs or grades.

## Three completed fits • 23 December

Each triplet follows seeds 1, 2 and 3. The same 96 accounts in each condition are repeated across those fits. The held data comprise 24 underlying problems and two wording sets with four versions per problem. The stories were generated freely from the setup. The short questions are separate branches.

| Count out of 96 per fit | Familiar | New wording |
|---|---|---|
| Format before | 48 / 21 / 40 | 11 / 2 / 28 |
| Format after correct pairing | 95 / 91 / 89 | 60 / 88 / 74 |
| Format after wrong pairing control | 94 / 91 / 91 | 55 / 93 / 74 |
| Right occupation without rival after correct pairing | 38 / 34 / 32 | 29 / 16 / 26 |
| Fitting material present | 14 / 5 / 4 | 1 / 5 / 4 |
| Right device without alternative | 28 / 21 / 24 | 23 / 19 / 22 |
| Expected signal late enough without wrong signal | 6 / 7 / 9 | 6 / 4 / 4 |
| All story requirements together | 0 / 0 / 0 | 0 / 0 / 0 |
| All three short answers after correct pairing | 11 / 3 / 5 | 2 / 0 / 0 |
| Same after wrong pairing | 9 / 2 / 4 | 2 / 0 / 0 |
| Name after interruption, before | 77 / 82 / 81 | 40 / 84 / 23 |
| Name after interruption, correct pairing | 96 / 83 / 76 | 41 / 87 / 46 |
| Name after interruption, wrong pairing | 95 / 82 / 82 | 37 / 90 / 47 |

The writer clearly learned the form of a short rescue story. Exchanging the facts in practice produced very similar gains. Format requires a usable opening name, at least 25 words, at least three sentences and a stop. The stricter plot test requires all of that plus the job, appropriate material, usable tool and late identifying signal in the same draft. Its vocabulary is literal and can miss synonyms. The single story passing this rule was from the wrong-pairing control on the first familiar fit. No arm passed a whole group. Masked quality judgements above are on a subset of the first fit only. No human judgement was collected.

Earlier corrections on the 24 retained examples went from 21 to 13, 19 to 22 and 21 to 24 under correct pairing. The first fit lost eight. After training, earlier talk scored 3, 4 and 6 of 24. Stops 24, 24 and 19. The goal remains a conversational author and the course fails retention. The [small spelling study](KNOTWORK.md) is a possible path to getting the information across, with its own separate controls and limitations.
