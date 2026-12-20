# Can an active word keep its ending?

During a [delivered story](QUARTO_DESK.md) the lead's name lost its final letter. Two later questions about the lead produced the same shortened name. The tokenizer places that final letter on a separate contact. The aim here is to find out if a circuit can learn how a newly encountered word continues while leaving its decision of **what to say** intact.

[Plan and numerical lock](LEDGER.md) · [Held cases](ligature_cases.py) · [Exposure audit](ligature_audit.py) · [Electrical step](ligature_cell.py) · [Examiner](ligature_run.py) · [Scorer](ligature_scores.py) · [Tests](test_ligature.py)

## What is supplied

All global weights stay at the after-SPINDLE endpoints. Test the bare 52M circuit as the primary writer, the 52M one-read variant and a small circuit beside its similarly sized residual GRU. These are the same twelve fits as [ROLLCALL](RECALL_TESTS.md). There is no 52M GRU. The direct turn port supplies tokenization, user and assistant roles, boundaries and a shared mask of printable contacts. No visual keyboard participates in this test. End-of-word writing is a supplied convention. It sees neither labels for who is speaking about whom nor any names, answer options or expected prefixes beyond normal messages. Answers are greedy. The correct answer is available to the examiner only.

Each variant gains 6,144 mutable signed links M, 96 prefix voltages q and one role value. Fixed input and output wiring is generated from seed 7460091. Only ASCII letters, possibly preceded by one space, are active. Preserve case and merge the two space variants for key generation. A fragment beginning with a space starts a new word. A non-letter ends the current one. This deliberately misses many real words containing apostrophes, accented characters or hyphens.

For every active preceding user prefix write its observed continuation v, or an end-of-word pattern, through M ← M + q(v − Mᵀq)ᵀ with v and q columns. The running key is a unit vector made from the new unit key plus 0.85 times the old key rotated by one position within a word. The matrix persists across successive messages until the history boundary. A new question can overwrite a prior association. No matrix writes during a response. Each reply prefix returns its current qᵀM. Compare that current with fixed successor codes. Add 32 times the positive excess above 0.55 for each possible continuation and subtract the same for the end pattern. The return touches unspaced alphabetical continuations only. It cannot help choose a first token or raise the stop contact directly. No spelling corrections after the response.

Use the same storage and inputs throughout. Mute the return, remove the preceding-prefix contribution, use the full prefix, or rotate the read address by 37 positions. In a diagnostic exchange change only M between the two recorded histories just after the lesson. Both still hear their own questions and see the same distraction. The final-cascade language path and all its existing banks remain live. The exchange condition uses the prefix rule. It has no separate control questions on unpaired tasks.

## Examiner

* Check original and fresh ROLLCALL messages about names, occupations and objects. Two questions per 12 histories on each of six panels. Require the muted control to reproduce all 576 archived answers per fit, including termination and blocked contacts. Save the entire state, replay the interrupted short question, require identical outputs and ending state, and check that responses do not change the new bank. The same initial answer current must recur on all treatments.
* Add twelve new pairs ending in different letters after the same multi-contact opening, verified with and without an initial space. Six pairs use previous framing and six new framing. Only the last contact of the lead name changes in each pair. The spelling that motivated the study is excluded. The exposure audit found **zero** whole-name or full-message matches in 6,676,475 decoded parts of the two most recent courses across the three seeds. Parts can recur, and earlier pretraining is outside this claim.
* Test immediate questions, restart from a blank state without the lesson, and equivalent filler spoken by either side. The decisive panel uses a user interruption. The two wordings count separately, giving 48 answers or 24 contrasts for 12 pairs of new people. Record exact text, token match with stop, relaxed whole-word match, premature end, correct start, opposite answers and both directions correct. The previous 12-contact ceiling is unchanged.
* For ordinary skills keep all 48 short SPINDLE controls, 120 giver, 120 recipient, 120 witness and 120 small sum requests. Keep their 24-contact ceiling. These can reveal interference even when no name is requested. Repeated questions or histories across seeds do not make independent new examples.

The prefix return must gain at least eight interrupted new answers and four paired successes over muted and at least four answers over both other controls, while losing at most one old correct per 24, adding at most one opposite per 24 and dropping at most two percentage points on any ordinary task. The exchange should cause at least six more donor answers than the intact condition. Practical performance needs 40 of 48 new and 20 of 24 in each earlier role panel, and at most one reset answer per group. All three primary seeds must qualify. Results with other bodies do not rescue a miss.

## Replay

Same data root, private training streams, ROLLCALL pool and archived answers as in the earlier experiment. No fresh weight fitting or rental.

```powershell
& $py -B -m unittest test_ligature
& $py -I -B -u ligature_audit.py $h
foreach ($i in 1,2,3) {
    foreach ($b in "bareballadlarge","onceballadlarge","barebriefbase","bareequalres") {
        & $py -I -B -u ligature_run.py $h $b $i
    }
}
& $py -I -B -u ligature_scores.py
```

The examiner can resume at completed panels. The summary requires a complete fit before emitting a decision. A comparison with a fresh blank state is different from restoring an interrupted state including all links.

## First writer, interrupted

First partial [per-condition counts](metrics/ligature_panels.csv), bare 52M seed 1. The two sets of new pairs give 48 answers, including two overlapping questions for each name. Figures below use the old relaxed answer criterion. Raw spelling and matching token sequences are separate columns in the data.

| Moment of question | Muted | Last contact | Prefix | Rotated read | Donor bank | Right initial token on all variants |
|---|---|---|---|---|---|---|
| Immediately | 2 | 21 | 25 | 3 | 2 | 42 |
| After assistant filler | 4 | 23 | 27 | 4 | 1 | 42 |
| After user filler | 0 | 0 | 0 | 0 | 0 | 36 |

Eleven of 24 immediate contrasts were correct in both directions under the prefix rule. Seventeen of the 48 answers were identical text. The gains on the two earlier name sets were 17 to 24 and 12 to 18 out of 24 immediately. The same two sets after a user interruption were unchanged at 6 and 2. On the new pairs the first two pieces were right on 30/48 after user distraction and often common to both possible answers. The starting letter alone cannot carry this task. The first primary fit already misses the delayed test. The other fits remain necessary.

[Electrical inspection](ligature_trace.py) supplies the correct beginning **only to a diagnostic** of the added contacts. Read the circuit's return for the last letter and its paired alternative. No answer receives that information. A change in spelling prompted a registered comparison of interruptions attributed to the user and the assistant. Pressures and ordinary tasks are outside this diagnostic. To recreate this measurement use `& $py -I -B -u ligature_trace.py $h` and then the main `visual_snapshot.py` recount.

## Can we measure interference directly?

After seeing the early replies I registered an inspection of the new contacts at the exact prefix preceding the distinctive final letter. These 24 electrical tests are shared by all 12 parents. The tested update does not use their trained weights. The examiner supplies most of the word. An ordinary answer never gets this help.

| What the extra contacts read | Before a question | After the short question | After the longer question |
|---|---|---|---|
| No lesson | 0 | 0 | 0 |
| Lesson alone | 24 | 24 | 22 |
| Then assistant filler | 24 | 24 | 22 |
| Then user filler | 19 | 17 | 5 |
| Skip terminal writes just in user filler | 24 | 24 | 22 |

Count positive support for the right final letter out of 24. The original user filler made 62 writes, 55 of them at word endings. Retaining them reduced mean current from 13.21 to 1.38 before the question, while suppressing just those endings gave 11.04. The assistant version left the complete matrix unchanged. The prediction that a majority of endings would lose support was wrong. Five did. Restoring those five missed my prediction of at least six. The long question itself causes considerable further interference. [Readings](metrics/ligature_trace.csv) and [item-level measurements](metrics/ligature_trace_items.csv).

## Revision • distinguish a whole contact from a continued word

This is the sole change to the write rule. Add two binary voltages to every treatment. One records whether the word needed multiple contacts. The other retains that fact about the previous completed word. Compare always writing endings with writing them only for words that needed several contacts, lagged permission based on the previous word, or never writing endings. Interior contacts remain active. Retain the rotated-address and paired-donor tests on the selective model. [Code](ligaturer_cell.py), [runner](ligaturer_run.py) and [strict comparison](ligaturer_scores.py). Normal trials still supply no prefix. Counts gained on a deck already used to diagnose a problem need independent tests of transfer. Use the full earlier parent receipts before repeating a fit.

```powershell
& $py -B -m unittest test_ligature test_ligaturer
foreach ($i in 1,2,3) {
    foreach ($b in "bareballadlarge","onceballadlarge","barebriefbase","bareequalres") {
        & $py -I -B -u ligaturer_run.py $h $b $i
    }
}
& $py -I -B -u ligaturer_scores.py
```

## What reducing word-end writes changed

[First revision panels](metrics/ligaturer_panels.csv) • [Counts of writes](metrics/ligaturer_writes.csv) • [Individual decisions](metrics/ligaturer_details_01.csv)

First 52M bare seed, after an interruption from the user. Counts include two questions on each example. “Earlier” writes every end. “Selective” keeps ends after words requiring multiple contacts. The lag comparison applies that decision to the following word. The final control writes only interior connections.

| Name set | Earlier | Selective | Lag | No end writes |
|---|---:|---:|---:|---:|
| Original, out of 24 | 6 | 18 | 19 | 21 |
| Fresh, out of 24 | 2 | 11 | 9 | 13 |
| Paired new endings, out of 48 | 0 | 7 | 7 | 9 |

The initial contact stayed correct on exactly 21, 17 and 36 questions respectively. The change helped finish names. It supplied no extra evidence for starting a different answer. The selective rule missed the eight-answer prediction and tied lag on the hard pairs. It finished both members of two pairs, against four for no end writes. On the original immediate test it lost one answer, 24 to 23. This is evidence of interference from terminal writes but does not establish that deleting every end is safe. A distinct shorter name may need exactly the end that was omitted. These cases motivated the revision and do not constitute a blind confirmation. Ordinary controls and remaining seeds were still in progress at this panel cutoff.

## All original tests

The original whole-prefix rule failed on all twelve frozen bodies, including the large bare and one-read circuits, the small circuit and its residual GRU. On the difficult paired endings after interruption, both the muted and active paths scored **0/48 in every fit**. The gains in easier spellings did not carry over. See [all originals](metrics/ligature_decisions.csv). At the next public cutoff [nine selective-write comparisons](metrics/ligaturer_decisions.csv) were complete with zero overall passes. The larger bare circuit got 7, 0 and 10 of 48. The seed spread is substantial despite the same method and cases.

## Final revision counts

All twelve revised arms finished. Whole answers on the 48 paired-ending questions, seeds 1 / 2 / 3, were 7 / 0 / 10 for large bare, 4 / 0 / 11 with one extra read, 0 / 1 / 0 for the small circuit and 1 / 0 / 0 for the residual GRU. Both members of the opposed pair were right in 2 / 0 / 4, 1 / 0 / 4, 0 / 0 / 0 and 0 / 0 / 0 groups of 24 respectively. None passed the overall decision. More complete answers on one seed did not establish that selecting end writes performed better than the timing controls. [All decisions](metrics/ligaturer_decisions.csv).
