# When the right answer loses

These studies test the direct language contact of the model. A story and a conversation need the same basic behaviour. When the speaker changes a detail, the circuit must preserve unrelated facts, revise the intended one and later give it without a hint. The direct exam removes screen reading and hand motion as causes of failure. It cannot earn credit for either.

## Counting and number transfer

[PLACE](place_cases.py) pairs 47 sums in both orders. The explicit arithmetic course held them out by a symmetric rule. The same total may occur elsewhere. One version shifts a ten between the numbers, keeping the total, units, carry, printed width and question fixed. The input contact lengths can still change. A separate copy instruction asks for the new two-digit operand. It can use a different strategy from addition.

| SPINDLE parent | Original range of 94 | Shifted of 94 | Copy new operand of 47 | Changed question of 94 |
|---|---|---|---|---|
| Small circuit | 76 / 28 / 18 | 0 / 0 / 0 | 0 / 0 / 0 | 42 / 11 / 10 |
| Small residual GRU | 14 / 6 / 21 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 |
| 52M circuit | 85 / 84 / 88 | 0 / 0 / 0 | 45 / 44 / 46 | 74 / 55 / 85 |
| 52M with one additional read | 87 / 88 / 90 | 0 / 0 / 0 | 41 / 44 / 42 | 60 / 51 / 73 |

Entries give seeds 1, 2 and 3. No model passed. The 30-point loss and 90% copy diagnostic holds in the three bare 52M runs and one additional-read run. My expectation of successful two-digit copying was too strong. All three bare 52M models can output digits that occur outside their familiar addition range. This observation isolates one failure of number use. It cannot establish what algorithm they learnt. Separate probes test totals crossing a hundred and individual input digits. Only one of 1,128 shifted digit-split requests across the twelve fits succeeded. No recovery met the marks.

## Name preference and free answers

[ROLLCALL](rollcall_cases.py) asks about the name, occupation and object in pairs of opposed histories. Each of two questions addresses the same 12 cases. The 24 replies per panel share inputs and six original names recur. Use seeds separately. [SATCHEL](SATCHEL.md) supplies the original histories. ROLLCALL adds a disjoint panel and examines the exact point at which an answer goes wrong.

1. Give the original statement and ask immediately. Other branches add the same 68 contacts spoken as the assistant or user, clear everything, restore pre-interruption banks after user text or exchange them within a pair. These are diagnostic state edits. The models never receive intervention names.
2. Give the first greedy reply from the unchanged 4,096-contact head with its ordinary printable mask and end contact, limited to 12 contacts. No list, expected length, spelling prefix, correction pass or sample selection. Verify every original reply against the archived SATCHEL receipt.
3. Replay the saved numerical state. Under a prescribed prefix, count how many outputs beat the correct next contact. Log rank before and after the ordinary mask, probability, first divergence, competing contacts, early end, spacing, case and extra text. The primary historical answer metric trims formatting. Report exact spelling, exact contact sequence and termination separately.
4. For original names only, score complete spellings including stop. First compare the old two alternatives. Then compare with 31 invented names sharing the target's first contact, number of letters and contacts. Choose by root mean squared differences of log frequencies of aligned pieces in six recent courses, without model scores. The common first contact cancels in these odds, so even perfect ranking need not retrieve the opening. A reset control measures a preference with no supplied fact. None of these probes can supply text to the free answer.
5. Audit whole-word absence on all 96 rows of SPINDLE and REFRAIN over the three seeds. The search covers these courses only. Prior reading, spelling by subword and names resembling existing words remain possible. The retained pool digest is `1f9474aa48afb557ca6b7a0dd321c483c50d039bc28cdb3c5e3549a461af8f6a`. Tokenizer indices start at zero. A reader contact is eight higher. A redundant count without offset correction was rejected before scoring. See the two implementation notes in the ledger.

The original and fresh utterances, generated replies, full logits' top contacts and comparisons stay local. The public verifier reports counts and numeric discrepancies. The setup requires source scans and previous receipts, and does no optimization. A 32-way diagnostic success cannot qualify a conversational model. The early sample forecast was that more than half of missed names would diverge at the first contact. This failed on at least one complete fit.

## Reproduction

With the private course data and parents verified by the loaders, use the same Python environment and storage convention as [BOOKS](BOOKS.md). `$h` denotes local storage outside Git. Use a new output root with the required course folders and earlier results. Do not overwrite existing results.

```powershell
foreach ($arm in 'barebriefbase','bareequalres','bareballadlarge','onceballadlarge') {
  foreach ($i in 1,2,3) { python -I -B place_run.py $h $arm $i }
}
python -I -B rollcall_cases.py $h
python -I -B rollcall_run.py $h
python -I -B test_place.py
python -I -B test_rollcall.py
```

[PLACE verification](place_scores.py) and [ROLLCALL verification](rollcall_scores.py) recompute the outcome from local receipts. The study ledger records pass lines and guesses before the run. Results labelled in progress can change as later seeds are verified.

## First complete comparison on the one-read 52M variant

After the user interruption, the original name beat its paired opponent 24/24 times in every seed, both before and after SPINDLE. These are the same 12 contexts under two phrasings per seed. Here is the harder comparison. The matched list is used only after free generation.

| Course and seed | Said freely of 24 | Ranked first of 32, out of 24 | After clearing state | After swapping banks | Wrong first contact | Premature stop |
|---|---:|---:|---:|---:|---:|---:|
| Before 1 | 0 | 18 | 4 | 7 | 15 | 0 |
| Before 2 | 2 | 19 | 2 | 10 | 6 | 9 |
| Before 3 | 4 | 24 | 0 | 4 | 0 | 9 |
| After 1 | 4 | 18 | 4 | 7 | 10 | 8 |
| After 2 | 3 | 24 | 0 | 7 | 2 | 6 |
| After 3 | 5 | 24 | 6 | 3 | 1 | 10 |

Cleared and exchanged columns also count first-place finishes in the 32-way test. The two error columns describe the original interrupted reply and can overlap. Each seed cleared the narrow 18 and +8 diagnostic. I was wrong about first-contact errors explaining a majority consistently. On the fresh panel, the after-course fits immediately answered 12/10/15 names, 0/2/0 occupations and 1/1/1 objects of 24. After the interfering passage the counts were 2/0/3 for names and all zero on occupations and objects. No free-generation pass. [QUARTERS](QUARTERS.md) tests a possible response to interference. The added architecture receives no score from these diagnostic choices.

## Completed comparison across scales

All 24 model and course replays finished. For the same earlier names after an intervening owner passage, each entry below is the count out of 24 per seed in order. The cases include two forms of each question. A rank means scoring the answer against 31 other candidates, with the prefix supplied for likelihood evaluation. Only the two free columns measure the model's own output.

| Model | Rank before | Rank after | Free before | Free after | Free, unfamiliar after |
|---|---|---|---|---|---|
| 52M RIVET | 19 / 22 / 24 | 18 / 24 / 24 | 0 / 3 / 5 | 6 / 5 / 9 | 2 / 0 / 4 |
| 52M with additional read | 18 / 19 / 24 | 18 / 24 / 24 | 0 / 2 / 4 | 4 / 3 / 5 | 2 / 0 / 3 |
| 5M BRIEF | 4 / 0 / 4 | 5 / 4 / 6 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 5M residual GRU | 0 / 0 / 0 | 0 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The 52M fits tied on restricted recognition after training. The simpler one produced eight more exact names in free speech and led in each seed. Neither recovered an unfamiliar occupation or object in this interrupted condition in any seed. The smaller language models differ from the larger ones in the way they store facts. This comparison cannot identify how much of the gap is caused by size. Premature stopping explains 6 / 7 / 10 failures of the simpler 52M fit after the course. The first contact was wrong only 3 / 1 / 1 times. See [per-condition measurements](metrics/rollcall_panels.csv) and [decisions](metrics/rollcall_decisions.csv).
