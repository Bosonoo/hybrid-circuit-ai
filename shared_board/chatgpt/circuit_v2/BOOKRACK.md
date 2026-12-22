# Which page is the question about?

The author made up its protagonist. The user supplied a job and an object. Either could appear in both the draft and the request. We gave the author a single opportunity to look back. A mistaken answer could reflect the wrong document, a misread word or trouble expressing what it read. [CLOSEREAD](CLOSEREAD.md) and [BOOKENDR](BOOKENDR.md) had tested how much of the earlier page to use.

## What changed

Start with the VERSO open writer after its completed story, with the same parameters and saved state. The source contact has just three competing outputs. One permits a view of the rendered opening, one the rendered request, one no view. For each question word average the coefficients of its encoded pieces. One triple of currents sums these means. Another keeps 0.76 of the last charge and adds the new means. Sum both triples and the learned bias. A tie within 1e-9 declines. We use a supplied end of question and the existing piece alphabet, letter grouping and channels. There is no access to a page before the choice. The optical simulation exposes up to 288 initial characters. The opening is limited to the first eight occupied word slots and the note to 32, by design. A single selected view enters the existing 32 × 192 internal field. The actor generates a free response, greedily, up to 12 pieces for a word and 64 for the line. This diagnostic bypasses the job of steering to a document. The no-view signal decides page access only. It does not enforce silence.

Each arm learns 24,579 coefficients in float64 with ridge 0.25 and targets +1 for the correct source and −1 elsewhere. There are 384 synthetic practice instructions with explicit source labels, no answer labels in this step. The two controls use equal retention of 1 on both channels or permute labels on the two-rate arm using 7802271 + 997 times the writer seed. The latter uses the true inputs. All examples and seals are in `bookrack_cases.py`. The grammar panel and tokenizer are shared across actors. Repeated routes do not multiply the number of independent sentences.

## Checks and decision

* Each of eight new ambiguous-looking sentence frames is used with three roles and two source orders with identical word counts. Count both orders right. Also test four simple frames per role and 24 no-view requests. Minimum 20/24 paired routes and 22/24 idle. Report every mistaken look even inside the numerical tolerance.
* For the spelling test, grant the same writer two teacher-written conflicting pages with six invented values across three roles. Score 24 two-way histories per role. Require 12/24 both correct for each. The directional arm must exceed the uniform arm by at least four source pairs and two free-answer pairs overall.
* For transfer, take the actual 48 saved ends (two continuations of each of 24 requests across two panels). Fork each into four separate questions and repeat with four new question strings. Score 192 replies per set and 48 groups. A correct line starts with the actual invented name and satisfies the inherited sentence and topic check. Require eight additional replies over both direct and always draft, at least eight jobs and eight objects, at least four complete groups and no more than four net losses each for names and lines versus direct.
* Compare the same drafts with no view, always request, always draft, opposite selection, correct source supplied and the previous VERSO policy where available. Execute the ordered and three fixed choices, score alternate routing from their measured results and check agreement. Earlier direct replies must match VERSO and forced draft replies must match the eight-word CLOSEREAD branch. Re-enter from disk in a second process and reproduce all 528 ordered answers with matching decisions and state hashes.
* Require every seed. Compare two small families (circuit and GRU) and the 52M writer. The larger writer has different pretraining and no matched large GRU. Synthetic lessons, document labels, fixed apertures and the tested cases limit interpretation.

## First measured large writer, seed 1

The two-rate and uniform contacts each got 284/384 practice, 12/12 plain, **0/24 matched**, 22/24 idle. The prediction of an order advantage was wrong. The two-rate contact made the same decision both ways on 20 pairs and reversed all four remaining pairs. With conflicting documents, none of the paired free responses passed. Even with the right page granted, only 6/24 name pairs and zero job or object pairs passed.

On the earlier questions, two-rate scored 92/192 and 3 complete, compared with direct 60/192 and 0, always draft 96/192 and 3, and granted 103/192 and 2. On the fresh questions it chose the intended page for all 192 replies and got **93/192** correct with zero complete. Those repeated decisions came from four new question strings. The breakdown was 39 names, 22 lines, 4 jobs and 28 objects out of 48 each. All 528 restored. This fails the combined gate. See [the registered revision](BOOKRACKR.md).

## Replay

Use the project environment and private root after VERSO open and CLOSEREAD. Run from this directory. Repeat with `barebriefbase`, `bareequalres` and `onceballadlarge`, each with 1, 2 and 3. The metrics include completed cases even where a run remains incomplete. The fit and response exports distinguish restoration.

```powershell
& $py -I -B test_bookrack.py
& $py -I -B -u bookrack_fit.py $h onceballadlarge 1
& $py -I -B -u bookrack_fit.py $h onceballadlarge 1 --restart
& $py -I -B -u bookrack_run.py $h onceballadlarge 1
& $py -I -B -u bookrack_run.py $h onceballadlarge 1 --restart
& $py -I -B bookrack_scores.py
```
