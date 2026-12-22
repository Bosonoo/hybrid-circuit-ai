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

## CHECKWHY

[Recorded pressures](metrics/checkwhy_record.csv) · [Policy decisions](metrics/checkwhy_policy.csv) · [Case totals](metrics/checkwhy_recount.csv) · [Reconstruction](checkwhy.py) · [Audit](checkwhy_scores.py) · [Public checks](test_checkwhy.py)

Which part of the writer decided to go back? The first turn contains several distinct currents. The three route levels determine whether to write, answer or stay quiet. If the route is active a positive signal from a learned comparison of the provisional response with the writing trace favours looking. A separate contact can veto it if the page appears obsolete. Another veto applies if the current request seems to supply the proposed word itself. These are specialised contacts and supplied thresholds. The comparison signal is not a probability of being wrong.

For every own choice, compare the actual simulator response against the same start with access compulsory or blocked, including button counts, motion, visible text hashes, application and final state. Require the entire trajectory to agree with the appropriate control. Only then can the examiner recombine these measured results to ask how one different access choice would have played out. This holds only for a single branch from that start. It does not justify bypassing stale information or cancellation in use.

The first large writer had a positive drive eight times. The “carry on” wording activated the obsolete-page veto on all four drafts. Accounting for this veto alone, four more checks would have preserved a name in one more sentence. A different veto blocked the first wording twice. Both of those lost an otherwise helpful read. The two actual checks were on the same wording and the same original request across its twin drafts. No asymmetric choice tested whether it preferred the more useful draft. On the smaller seed 1 circuit, one actual check gave one correct new name in eight attempts. Denying all or forcing all also gave one. Its only asymmetric choice had equal effects. This is retrospective for those two fits.

The paired test exchanges *which draft* received each single check within the same original prompt and follow-up. A comparison with zero such pairs has exactly one allocation and carries no information about discrimination. The extra-check counts across policies overlap. The rerun below restores all numeric decisions including exact gate boundaries. Rebuild the private scorer only when the corresponding SEQUEL rows are refreshed.

```powershell
& $py -I -B sequel_scores.py
& $py -I -B checkwhy_scores.py
& $py -I -B test_checkwhy.py --public
```

## Four verified parents

In eight plain continuation requests per fit, fresh sentences carrying the right name with own, denied and compulsory access respectively were 1, 0 and 4 for large seed 1, 1, 1 and 3 for large seed 2, 1, 1 and 1 for small seed 1, and 1, 0 and 1 for the comparison writer seed 1. They elected to inspect on 2, 0, 1 and 2 of the eight attempts. Ordinary fresh sentence counts were 3, 6, 2 and 4. No plain continuation passed the full strict other-draft control. Each preserved four silent periods. The small circuit and comparison had one and two asymmetric inspection pairs respectively. The small circuit tied. In the comparison writer one of two pairs favoured the actual allocation. Two of the four possible allocations did at least as well. The larger writers had no such pairs. [Recount](metrics/checkwhy_recount.csv) covers all 84 totals for these fits including explicit requests. The controls check against the same 320 archived visits. These are paired repeated measurements on four histories per fit, with no credit for alternative allocation.

## Interpretation

A name can return on a continuation. We cannot yet show consistent choice of a useful moment to turn back when asked only to continue. [PAGEFLIP](PAGEFLIP.md) asks which part of a draft the hand can find. [PROTAGONIST](PROTAGONIST.md) checks if what it found can overrule the owner's original job on a question about the draft.
