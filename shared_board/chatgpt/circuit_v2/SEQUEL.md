# Does the writer go back to its page just to keep writing?

[Preregistered tests](LEDGER.md) · [Opening work](AUTHORSDESK.md) · [Cases](sequel_cases.py) · [Closed loop](sequel_run.py) · [Examiner](sequel_scores.py) · [Summary](metrics/sequel_summary_01.csv) · [Pairs](metrics/sequel_pairs_01.csv) · [Input, output and movement hashes](metrics/sequel_events_01.csv)

## What this asks

Earlier tests explicitly asked for the name. Here, each of four drafts gets two requests. “Please write the next sentence of your story.” “Carry on where you left off. One more sentence, please.” Neither mentions a name, opening or file. A third prompt asks for a continuation beginning with the name. A fourth requests silence.

This is the same frozen writing circuit and simulator hand that produced the long page and answered a separate message. Restore its state, cursor and document from the point just before the earlier name question. An own-page trial can choose Files or go straight to the field. Compare denial, a blank page, the other draft from the same request, and compulsory inspection. No new language input tells the actor which treatment was used. The examiner checks that hidden changes cannot affect its initial proposal. The unexposed motions and output must match if it never goes to Files. Rerun every event from the checkpoint in reverse case order and verify both proposed actions and applied effects.

The marked simulator supplies the applications, page display, keyboard and body physics. The reader gets only the first 288 characters via the rendered page. Later replies use the inherited greedy choice rule, 80 pieces and stop within 5,400 editor ticks, plus up to 360 for navigation. The existing hand has a trained route and a provisional word comparison, supplied thresholds, memory protection and an access rule. Access decisions are learned and engineered together. The software supplies no name. A continuation is a new submission in the simulated document editor. We do not append it to the old document and silently treat that as a successful editing task.

A name is only one possible way to continue. We count fresh, submitted sentences with at least four words, one terminal mark and no exact reuse from either draft. A word must match the writer's chosen name including case. Count a strict transfer only with two different valid names, a successful read, the correct name alone on its page, loss on blank and denial, and the other name alone after exchanging pages. Require strict transfer on at least two different starts, two net gains over denial, six fresh sentences in eight opportunities, no spoil, four quiet passes and no flagged unsafe own proposals or contacts. The assessment is a narrow test of page dependence. It cannot decide whether a new sentence is good writing.

## First 52M writer, seed 1

All 80 branches replayed, 59,241 simulated ticks for one pass. Each of the eight plain turns delivered something. It chose Files twice. Three responses met the sentence conditions. One contained the earlier name, versus zero with access denied or page blank and four when forced to inspect. No strict transfer. Only four of the eight opportunities had two eligible distinct names. The four silences passed. No flagged own violations. When the prompt mentioned the name, it opened the page on three of four starts and used the name in two fresh sentences versus one denied. No strict transfer there either.

The single plain gain came from draft 1, draw 1, wording 0. The writer repeated the name it had given to a surgeon but now described that character as a pony. The opening identified the profession. Near the end there had been repeated references to ponies. Substituting the other page changed the answer without passing the alternate-name check. These observations are consistent with mixing the recovered name and later subject matter. They do not establish the mechanism behind this error.

## Repeat

Use the environment and private data root from [AUTHORSDESK](AUTHORSDESK.md). Require its verified restart. Use labels `onceballadlarge`, `barebriefbase` and `bareequalres`, seeds 1–3. The GRU is a smaller comparator. There is no matched 52M GRU. Check the [sources](metrics/sequel_sources_01.csv) for actual completion. Empty or failed starts stay in the denominators. The documents, motor tapes, checkpoints and responses stay private. No real operating system, USD 0.

```powershell
& $py -I -B test_sequel.py
& $py -I -B -u sequel_run.py $h onceballadlarge 1 pilot
& $py -I -B -u sequel_run.py $h onceballadlarge 1 all
& $py -I -B -u sequel_run.py $h onceballadlarge 1 restart
& $py -I -B sequel_scores.py
```
