# What changes when someone interrupts?

Can a circuit keep a fact usable while it listens to something else? Can it still accept a real correction? This [registered](LEDGER.md) experiment uses a frozen speaker, a direct language port and artificial interventions on two kinds of memory. It does not give the model a choice of answers during generation. It starts from the same histories as [ROLLCALL](metrics/rollcall_panels.csv). The intervention labels belong to the examiner.

## Reference cases

Each of six statements has an opposite differing in only one detail. Follow them with two questions asking for the same detail in different words. There are 24 observations per attribute, including the two wordings of each of twelve statements. Repeat for the name, occupation and object on the earlier set and a fresh set. The one-read 52M circuit carries a signed 32 by 192 matrix and 32 rolling contacts. The bare large circuit lacks the rolling panel. The small circuit and small residual GRU have neither of these banks. They provide ordinary response controls. Compare seeds 1, 2 and 3 before and after the SPINDLE course. No matched large GRU.

The earlier observation concerns **relative preference among 32 spellings**. In the earlier name set, first exclude names the one-read circuit actually said. Of the remaining top-ranked names after an interruption, how many would it say freely after the two earlier banks were restored?

| Original name | Seed 1 | Seed 2 | Seed 3 | Total | Also exact surface |
|---|---|---|---|---|---|
| Before SPINDLE | 5/18 | 11/17 | 19/20 | 35/55 | 20 |
| After SPINDLE | 4/14 | 15/21 | 18/19 | 37/54 | 27 |

This is a selected group with repeated facts and questions. The denominators above are unsuitable for a general recall score. Sources are the [prior ranks](metrics/rollcall_names_prior.csv) and [later ranks](metrics/rollcall_names_after.csv), matching seed, attribute, question form and case index. Use `top32=1` and `correct=0` under user, then read correctness under restore. A normalized answer must end and match after handling case, spaces and final punctuation. Surface requires a character-for-character match. Contact match also needs the exact encoded pieces.

## What is switched

* [Case construction](crosswire_cases.py) keeps the previous inputs and filler. It adds a turn containing a proposed correction and its question together. The paired version asks the circuit to imagine a change but keep the original. The same new value is mentioned in each. Run with and without an interruption.
* [Numerical interventions](crosswire_cell.py) use `keep` for normal writing. `freeze_r` suppresses signed matrix changes, `freeze_p` stops replacement of rolling slots, and `freeze_rp` does both. The left switch applies during the filler, the right while hearing the question. Other state still moves, including speaker history and the current lag code. The assistant then speaks under the ordinary recurrence. This is external timing of freezes. It does not demonstrate a circuit that knows when to do it.
* `from_r` or `from_p` restores only the earlier matrix or rolling contacts on the same delayed carrier. The `give` tests start with both restored. Exchange the signed matrix, rolling address and lag, rolling value alone, the full panel or both banks with the opposite history. Count equal-length histories separately. Exchanging read drives is different. Swap only the signed query or the rolling probe and follower, through the first answer distribution. Do not exchange the answers or subsequent output contacts.
* [Execution](crosswire_run.py) verifies the parent weights, data, all five reference conditions and the activated gates. The chosen speech can use the entire printable vocabulary and stop. Twelve contacts maximum. Raw text stays private. [Analysis](crosswire_scores.py) checks the outputs against their actual encoding, records losses as well as gains, and restores the prior selected-group counts without exposing the passages. Blank, delayed and correction cases keep their own denominators.

## Decision and replay

Require 18 of 24 answers and eight of twelve opposing pairs for each role, each deck, each seed. Also require nine of twelve successful correction and discussion twins for each role and deck, both before and after interruptions. The narrower rescue comparison requires at least four additional original names, at most two lost answers per role and deck and at most one additional opposite intrusion in any. Transfer requires six donor answers and four lost recipient answers per seed compared with the restored recipient. A wrong donor answer still counts as wrong. Keep intervention and ordinary scores separate.

```powershell
& $py -B -m unittest test_crosswire test_crosswire_scores
foreach ($body in 'onceballadlarge','bareballadlarge','barebriefbase','bareequalres') {
  foreach ($phase in 'prior','after') {
    foreach ($i in 1..3) {
      & $py -I -B -u crosswire_run.py $h $body $i $phase
    }
  }
}
& $py -I -B crosswire_scores.py
```

Use the private ROLLCALL inputs, saved decisions and original checkpoints. [Switch tests](test_crosswire.py) and [score tests](test_crosswire_scores.py) check numerical independence, cleanup, exact denominators and the correction condition. The first synthetic scoring example omitted the raw text expected by the scorer. Corrected that example. Eight checks passed. The test programs do not run the trained companion on a real desktop.

## First three frozen one-read parents

Initial fits **before** SPINDLE. Read these as observations on the original 24 name questions per seed, including two wordings of each example. Greedy normalised answer and correct stop required. The table refers to interventions, with no supplementary training.

| Numerical intervention | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Ask immediately | 13 | 21 | 19 |
| Ordinary interruption and question | 0 | 2 | 4 |
| Suppress signed deposits during interruption | 3 | 10 | 18 |
| Suppress rolling deposits during interruption | 1 | 4 | 9 |
| Suppress both during interruption | 7 | 14 | 23 |
| Suppress both only during question | 0 | 3 | 4 |
| Suppress both throughout | 10 | 15 | 24 |
| Restore both at question | 7 | 14 | 23 |
| On restored state exchange only the signed bank | 0 | 0 | 0 |
| On restored state exchange only the query drives | 8 | 14 | 23 |

Preventing deposits for the interruption recovers 44 of 72 original answers, compared with 6 on the ordinary path. On new names the counts are 11/8/13 versus 1/1/1. The same intervention gives only 1/0/0 on original jobs and 3/4/9 on the original objects. On new jobs and objects all six groups have zero. The full criterion already fails. Generic temporary protection can preserve available name information but cannot create an absent skill.

In the swapped signed bank condition the opposite name appears in only 1/0/3 answers. Loss of the initial response does **not** imply successful transplant. With the user correction and question combined, keeping both memories fixed all the way through the question gives zero of twelve real edits on every seed. Freezing only the filler then allowing ordinary updates gives 11/12/11 real edits but 0/0/4 complete correction and discussion pairs on this set. The time of the update matters. The frozen study does not confer an ability to choose it.

## After training on the extra conversations

These are the corresponding [free replies](metrics/crosswire_answers_by_role.csv) on the same one-read body after SPINDLE. Each cell shows correct replies out of 24, seeds 1/2/3. The speaker remains frozen in this diagnostic. The examiner chooses when to block deposits.

| Detail requested | Immediate | Interrupted | Suppress both during interruption | Suppress both only during question | Suppress both throughout |
|---|---|---|---|---|---|
| Earlier name | 19/21/21 | 4/3/5 | 9/18/23 | 4/4/6 | 11/18/24 |
| Earlier occupation | 8/10/10 | 1/9/13 | 7/8/13 | 2/8/14 | 7/8/13 |
| Earlier object | 7/14/9 | 4/0/7 | 5/7/10 | 4/0/7 | 5/7/10 |
| Fresh name | 12/10/15 | 2/0/3 | 11/8/14 | 2/0/4 | 13/9/14 |
| Fresh occupation | 0/2/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/1/0 |
| Fresh object | 1/1/1 | 0/0/0 | 1/1/1 | 0/0/0 | 1/1/1 |

In the original name condition, suppressing only the signed deposits through the interruption recovers 5/12/20, suppressing only the rolling writes gives 4/9/13. On the restored state, exchanging just the signed bank with the opposite history brings accuracy down to 0/2/0. Changing the rolling addresses gives 6/12/21 and changing their values gives 6/12/19. Exchanging the read drives gives 9/18/23. These are selective effects on named facts. The weak **immediate** jobs and objects on fresh vocabulary show why preventing a later overwrite alone cannot suffice. Compare the [learned, supervised decision](ESCROW.md).

## All 24 starting points

All six role and deck panels were recovered for the four arms before and after SPINDLE under three seeds. There are 69,120 scored replies across the interventions. This is not a sample of that many independent conversations.

The bare 52M comparison after SPINDLE answered 17 / 19 / 19 original names immediately and 6 / 5 / 9 after interruption. Blocking signed writes only during the interruption raised the latter to 11 / 15 / 22. Question-only protection left them at 6 / 5 / 9. On fresh names the equivalent sequence was 12 / 7 / 13, 2 / 0 / 4, 11 / 6 / 11 and 2 / 1 / 4. Both small models got zero on immediate and delayed exact names on both panels after SPINDLE. They have no mutable bank to block. This comparison cannot attribute the difference solely to model size.

The prediction of four extra original names on each prior one-read seed from protecting rolling writes was wrong. From 0 / 2 / 4 correct, the effect of that change alone was 1 / 4 / 9. Question-only protection did less as expected. Exchanging either the address or content of just the rolling record yielded zero donor names in every prior and subsequent fit on this set. Changing the entire bank pair gave 2 / 0 / 3 donor names before and 1 / 1 / 4 after. Loss of the usual answer without reliable adoption of its counterpart does not identify a complete representation. None of the 132 [policy and intervention rows](metrics/crosswire_decisions.csv) passed the full mark. These are privileged interventions and a diagnosis, with the actual commit decision tested separately.
