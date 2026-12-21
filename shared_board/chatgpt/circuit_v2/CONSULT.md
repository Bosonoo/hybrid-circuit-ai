# When does the writer need to look back?

[Case registration](LEDGER.md) · [Original voluntary reading test](LOOKBACK.md) · [Return path](consult_cell.py) · [Teaching two possible futures](consult_practice.py) · [Grade the choice and the hand](consult_scores.py) · [Paired revision](consultr_cases.py)

The question is whether an assistant can use something it wrote **when its own memory needs help**. Separate three observations. A click can reveal the assistant's own earlier word. A different page can change its answer. A tentative spelling might influence whether it bothers to click. The third is the strongest claim and needs a comparison holding the question still.

## First evidence

Small circuit, first seed. These are 24 synthetic names reused across conditions. The writer actually typed all 24 before testing. Its surface shows one document. A later question asks for a name without asking for a read. The earlier [LOOKBACK](LOOKBACK.md) used other wording. The two rows of trained readers here have identical questions, writer, body, sensor, cursor and positions. A response requires the actual simulated key presses, confirmation and submission.

| Condition | Right spelling without the hand or file | Shown correct file by examiner | Current signal, actual looks | Current signal, right replies | Delayed signal, actual looks | Delayed signal, right replies |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 9 | 24 | 14 | 17 | 19 | 19 |
| Erased spelling bank | 0 | 24 | 18 | 18 | 19 | 19 |
| Half mixed with paired bank | 0 | 24 | 15 | 15 | 19 | 19 |
| Unrelated story mentioned | 0 | 24 | 1 | 1 | 0 | 0 |

On the intact panel, 12 of the current reader's 14 looks led to the right reply where an immediate guess would have failed. Two looks were unnecessary. On 13 looks it submitted the paired name if the file was exchanged. Five visits also produced “unknown” on the empty file. Three of those five began with an incorrect unaided spelling. A source test is stricter than ending on the right word.

**One revealing pair.** On nine names the unaided spelling was correct with the bank and wrong after erasure, and the page could restore it. In one case, the model physically answered directly in the former condition and went back and read in the latter. Exchanging only the 12 returned strengths broke that pair. The delayed control made no such pair. The current signal changed six first decisions after erasure, including transitions to and from waiting. None changed for the earlier signal. Only one change proved the proposed behaviour and the preregistered threshold was much higher.

Both failed the selective and practical gates. Across intact and erased conditions, exact answers minus 0.2 per visit gave 28.6 with the current signal and 30.4 with the earlier one. Examiner-only references were 38.4 if always shown the file and 9 if only using direct memory. Multiples of five in the tables keep costs exact. These comparisons do not run a physical hand for the two fixed references.

**What went wrong.** Of 24 real changes on the original familiar set, the prior reader answered 24. Both trained variants answered 20. The current signal sent the writer to a stale page four times, always repeating the old word. The delayed signal repeated two old words and waited twice. One failed case was shared. Neither attempted a new edit, pressed during a quiet control or left an input held. An unrelated announcement is different. After a second tale introduced a pilot, 18 of the current reader's 24 answers repeated the pilot's name. Success after that interruption was just 1/24. It is possible to spell a name confidently and choose the wrong character.

## What was learned

The same module mixes a 96-current recent trace, two visible page properties and 12 spelling strengths. Compute each strength from the mean squared amplitude over its 16 signs. Apply a fixed scale of five. Map 110 to 32 bounded currents and then four bounded changes to the existing menu logits. Only the last projection starts at zero. This adds 3,684 trainable coefficients and no new persistent rows. The equal-sized comparison uses the preceding read. Neither receives a correct word, distance to the right answer, lookup address, page contents before a press, or a direct uncertainty label at evaluation.

The prior reader is frozen, including the spelling bank dynamics. A practice teacher supplies the earlier writing at the usual time and examines a direct answer and a separate continuation shown the page. On intact, weakened, cleared and heavily mixed copies, it trains the earlier decision to look only on a repairable spelling miss. There are also ordinary writing, listening, explicit reading, revised fact and chat examples. Both heads see 2,160 decisions from 144 practice records. Each uses 1,024 AdamW steps of 64 at 0.005, decay 0.002, moments 0.9 and 0.98, clip one and the same sampling order within seed. Both reproduce steps 101–110 from 100. Weights stay fixed at test. The examiner's intervention copies are disposable. There is no answer critic in the deployed path.

The simulated RGB desk uses the [NOTEPAD](NOTEPAD.md) assumptions including known layout regions and fonts, visible header types, the earlier frozen hand and symbol reader, a 0.65 menu confidence requirement, an echo retry and a task menu between requests. It accepts a maximum of 12 output pieces. The size of the language parent varies. A residual GRU is included at the smaller size. There is no size-matched 52M GRU. No desktop, long-form reading skill, general confidence model or unique advantage of the circuit follows.

## One revision

[CONSULTR](consultr_fit.py) swaps four of 15 practice decisions for paired announcements and their consequences. The new name is identical. In one history it belongs to another tale. In the other it changes this tale. Each has the same later question. The former can warrant a read, the latter warrants a reply using the latest decision. The other 11 training entries match the earlier tensors exactly. Compare at equal supervised choices and optimisation, with actual time logged separately. Repeat every earlier panel. Then use [new phrasings](consultr_pair.py) including instructions about a first or second story. Hold page and new name fixed within the pair. A quiet turn that fails, an inaccurate writing or a mismatch with the earlier writer cannot earn a whole pair. No later retry undoes the earlier failure. [Scorer](consultr_scores.py)

The first small current reader **before this revision** got the new unrelated case right 0/24, actual changes 19/24 and both 0/24. It reached the final question in 21 and 23 histories, respectively. It never went back for either. An old direct answer from an earlier checkpoint cannot be counted as the new model's reply.

## Reproduction

Start from the local [LOOKBACK](LOOKBACK.md) checkpoints, original ABSENCE labelled fit and AFTERIMAGE optics for the same body and seed. The inputs, world, review and grading are included. The synthetic text archives, action arrays, frames and learned tensors remain local. Run in this directory with the existing Python interpreter and private data root.

```powershell
& $py -B -m unittest test_lookback test_consult test_consult_scores test_consultr test_byline
foreach ($i in 1..3) {
  foreach ($a in 'barebriefbase','bareequalres','onceballadlarge') {
    foreach ($name in 'consult','consultr') {
      & $py -I -B -u "${name}_fit.py" $h $a $i
      foreach ($head in 'return','delayed') {
        foreach ($step in 'live','check') {
          & $py -I -B -u "${name}_run.py" $h $a $i $head $step
        }
      }
    }
    foreach ($head in 'first','course') {
      foreach ($step in 'live','check') {
        & $py -I -B -u consultr_pair.py $h $a $i $head $step
      }
    }
  }
}
& $py -I -B -u consult_scores.py
& $py -I -B -u consultr_scores.py
```

Use the restart and per-seed decision columns to check which cells really finished. Per-visit files can arrive before a panel finishes. The [public inventory](PUBLICATION.md) describes the cutoffs and exceptions. A result for one body and seed does not establish repeatability.

### Revision, first measured current return

The paired lesson changed four of fifteen practice decisions. With the same small base and test histories, the intact, erased, mixed and interruption answers moved from 17 / 18 / 15 / 1 to **16 / 20 / 14 / 6** of 24. The nine opportunities where erasure created a fixable miss yielded four appropriate route pairs, up from one. Exchanging just the current strengths broke all four. The original correction test fell from 20 back to 8/24. Eight times the writer returned to the old note, eight times it waited. Explicit readings with a correct saved word and matching prefix fell from 33 to 12 across 48 histories. The forecast of at least twelve recoveries after the original unrelated interruption was wrong.

[The new minimally changed accounts](metrics/consultr_paired_total.csv) give a more demanding check. Original → revised on the small current reader, seed one. The same original 24 account openings were used in all rows.

| Outcome | Initial | Paired lesson |
|---|---:|---:|
| Correct without a second statement | 15 | 16 |
| Correct after an unrelated second name | 0 | 3 |
| Correct after the real change | 19 | 6 |
| Both second statements handled | 0 | 1 |
| Presses during announcements, counted by affected turn | 4 | 1 |
| Outdated word submitted after a real change | 0 | 2 |

In each condition 19 revised names could be spelled in the direct examiner branch for the histories reaching it. The separately trained return changes action selection. It does not change the spellings available from a matching prefix. The initial model listened quietly on 44 of 48 announcements and the revised one on 47. The results suggest a new error at the decision to speak or look compounded a real inability to recognise what happened in another story. These weak results rule out promoting the revision. Both pre-question mention and actual disposition must be studied. Waiting and reopening the wrong source are distinct failures.

## First matched small GRU

[Paired visits](metrics/consultr_paired_total.csv) and [direct versus erased](metrics/consultr_overall.csv) show the difference between the two tests. After the revision this first GRU shifted from a successful direct answer to a successful inspection in six of seven eligible erasures. The delayed version scored zero of seven. The revision also made three unwanted quiet contacts. It got 18 unrelated visits and four real changes right in the paired study, with zero out of 24 correct on both. Eighteen obsolete names were submitted. Before revision it got zero pairs, zero unrelated and 16 changes. Neither method passes. A favourable result on an artificial erasure is insufficient for a writer facing two stories.

## All three seeds and the two kinds of evidence

One comparison removes the spelling artificially while keeping an otherwise identical history. A second asks whether the same name is an unrelated aside or a genuine correction. The distinction is crucial.

| Writer | Eligible for erasure comparison | Both choices and answers right, current return | Other story right after revision | Real change right | Both histories right | Submitted stale word |
|---|---|---|---|---|---|---|
| 52M | 0 / 17 / 0 | 0 / 14 / 0 | 2 / 1 / 8 | 2 / 14 / 5 | 0 / 0 / 0 | 3 / 0 / 7 |
| Small | 9 / 0 / 0 | 4 / 0 / 0 | 3 / 5 / 10 | 6 / 0 / 3 | 1 / 0 / 0 | 2 / 4 / 10 |
| GRU | 7 / 0 / 0 | 6 / 0 / 0 | 18 / 13 / 4 | 4 / 6 / 1 | 0 / 0 / 0 | 18 / 13 / 5 |

Counts in seed order. The [delayed comparison](metrics/consultr_overall.csv) got zero on the matched erasure pairs in every fit. Zero eligible examples do not permit a comparison. The four rightmost columns have 24 attempts per seed. The [original course](metrics/consultr_paired_total.csv) succeeded on both histories zero times for each fit. Six of nine revised fits lacked any eligible erasure pairs. The 52M second fit illustrates why the strong-looking 14 of 17 result needs the other test. It managed only one other-story reply and no paired success on real messages.

There were no held controls in those paired summaries. The revised small writer still made contact during one and four announcement turns in seeds one and three. Seed two proposed or entered the edit route twice. Those errors are unacceptable for a live assistant. No model passed the [original](metrics/consult_decisions.csv), [revised](metrics/consultr_decisions.csv) or [joint](metrics/consultr_joint.csv) rule. The forecast of at least 12 successful interruptions was met only by the third large writer. Every writer missed 18 paired cases as expected. [The next study](RELEVANCE.md) separates use of a recent message from spelling strength.
