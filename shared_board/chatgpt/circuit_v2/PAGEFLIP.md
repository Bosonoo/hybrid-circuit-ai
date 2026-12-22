# Going to either end of the writer's own story

[Sealed questions and lessons](pageflip_cases.py) · [Actor](pageflip_cell.py) · [Desk](pageflip_world.py) · [First pilot](pageflip_run.py) · [Checked runner](pageflip_replay.py) · [Recount](pageflip_scores.py) · [Checks](test_pageflip.py) · [Decisions](LEDGER.md)

Earlier visits exposed just one 288-character view. Here the writer can reach the opening or the end by moving to the same visible Files tab again and pressing and releasing it. The examiner never selects a view after reading a question.

## What changed

The earlier [GLANCEBACK](GLANCEBACK.md) actor must still decide whether to look. Until the first view arrives the extra circuit contacts cannot cause a movement. On an ordinary Files intention, the same owner light drives two opposing prediction currents retained in the state. The same calibrated visual contacts read a 1 or 2 in a fixed location on a visible document. If the corresponding current is positive, the hand is left on the Files task through another contact. The first number and choice occupy two more cells, so repeated frames cannot satisfy that intention. A changed header allows the normal reading transition. Maximum one additional turn, no scrolling, no file index or text sent back from the host. These are special desk conventions. Only the turn decision is newly trained. The existing marked display and calibrated glyph filters, destination contacts, access controls, bank, hand and typing are retained. All nonblank word answers must actually appear through simulated contact.

Use the frozen piece-presence representation of the owner line, 4,097 inputs with bias. Fit a signed two-output projection by ridge regression at 0.5. The two columns are opposites, so 8,194 added coefficients but 4,097 independent values. The 216 practice lines give a separate privileged stay or turn sign for each of two possible visible headers, 432 labels. None is a test question. No answers, story words, role labels or actions from a test draft enter that fit. Refit and check identical contact arrays on restart. No new training of the writer and no new state outside the operating model except the simulated application and examiner. Small-local, comparison writer and 52M parents use their own existing word representation. This does not give a size-matched comparison to the large model.

## What counts

Restore four interrupted histories in independent copies and start the Files control on each of its two views, unseen until the first contact. These are two windows on each draft. The last window takes the trailing 288 characters, skips an initial partial word and removes leading whitespace. Both windows use the previous desk's sheet formatting. Short drafts can have identical views and do not earn a distinct complete draft. Ask for the first word of the first or last view. The reference is the first run of alphabetic characters after actual formatting. Also ask the earlier opening name, original occupation and a quiet question. The two first-word strings are repeated probes. Holdouts here measure transfer to those strings and real, privately generated openings, with no claim about broad wording.

* `own` is the ordinary actor. `locked` disables changing the page. `opposite` displays the wrong number. `open` compels access with the learned change. `fixed` compels access on the first available view. Evaluate all five on the word and name trials. Role and quiet use only the first two. An actor may simply decline to enter. Count the choice, actual turns, final legible destination and clean exact reply separately.
* Sixteen first-word trials, eight name, eight job and eight quiet opportunities. Require 14 right inspections, 12 correct words and a four-answer margin over both locked and misprinted versions. Two distinct drafts must be right throughout all four combinations of page request and initial view. Require no violations, all quiet and no job lost to the lock control. Missing histories remain failures. `correct_use` in the event table means a clean response visit with the required page inspected. `grounded` requires the exact answer too. No causation from an inspection alone.
* Every branch replays the action tape on a fresh simulated desk. The restart phase restores the history and redoes the decisions in reverse branch order. Early L1 pilot recorded 30 tapes and stopped when a check mistook two post-entry cells for initial values. The checked runner keeps those tapes and independently verifies every movement through the first page release, plus the invariant light. Only the comparison was changed. The discarded check and timing are logged. No policy or mark changed.

## Reproduce

Prepare the matching private GLANCEBACK parent first. Use `onceballadlarge`, `barebriefbase` or `bareequalres` and seeds 1, 2, 3. Private text, tapes and arrays stay off Git. The public scores record checksums and counts. This is local simulation at USD 0.

```powershell
& $py -I -B test_pageflip.py $h
foreach ($phase in 'pilot','all','restart') {
    & $py -I -B -u pageflip_replay.py $h onceballadlarge 1 $phase
}
& $py -I -B pageflip_scores.py
```

## Seed 1 on the large writer, verified

Independent restart reproduced all 152 scheduled branches and 36 page turns including all interventions. Four drafts had distinct words at the two ends. All 432 practice signs were fitted.

| Own decision | Opportunities | Correct final views | Turns | Right delivered |
|---|---:|---:|---:|---:|
| First word of either page |16|16|8|0|
| Name the writer chose |8|8|4|6|
| Job the owner requested |8|No visits|0|8|
| Leave things alone |8|No visits|0|8|

All 16 first-word questions got a reply. Locking the view gave eight right inspections, misprinting it gave zero and compelling access with the turn mechanism gave 16. No arm got any of the requested first words right. I expected a failure of the joint mark but missed how completely the word reading could fail.

The earlier name question fares better. With no turn there were 3/8 correct names. With reversed numbers there were none. Choosing between two windows helped recover a detail. These are the same four histories presented twice per request. The gap between knowing where to look and picking a word is large. There were no recorded violations on ordinary branches. See [sources](metrics/pageflip_sources_01.csv), [paired branches](metrics/pageflip_events_01.csv), [totals](metrics/pageflip_summary_01.csv) and [frozen reading diagnosis](TYPEFOCUS.md).

## Small circuit, seed 1

An independent process reproduced all 152 branches. Six of 16 word answers were correct despite 16 correct inspections. All six successes were on the opening view and were byte-identical to the corresponding response to the name question. The end of the draft gave 0/8. Locked and misprinted versions answered 4 and 2 of 16 although only 8 and 0 final views respectively were correct. Of eight name trials the counts were 6, 4 and 2 in ordinary, locked and misprinted conditions. Eight earlier jobs and all eight quiet periods were right with no ordinary violations. No pass. Character names alone give a flattering impression of this capability.

## Comparison writer, seed 1

The smaller GRU writer reached the right end in 16/16 trials, giving 10/16 requested words. It also got nine with the turn blocked and eight with the numbers reversed. This cannot clear the required gain or the absolute word score. It gave 2/8 names, all eight earlier occupations and all eight quiet periods. No ordinary violations. All 152 branches were scored. The independent replay followed the first cutoff of those actions. Look at the restored flag in the [sources](metrics/pageflip_sources_01.csv) to distinguish the two.
