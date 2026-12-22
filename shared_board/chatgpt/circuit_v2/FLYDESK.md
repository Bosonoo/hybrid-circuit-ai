# Can the hand go back for a name?

[Register](LEDGER.md) · [New task](flydesk_cases.py) · [State](flydesk_cell.py) · [Desk and restart](flydesk_run.py) · [Measures](flydesk_scores.py) · [Tests](test_flydesk.py)

This brings [FLYLEAF](FLYLEAF.md) with its [revision](FLYLEAFR.md) into [SIGHTLINE](SIGHTLINE.md). The earlier access test could admit a page in one operation. Here the hand must find Files, make contact, see a readable page, return to a field and type a second sentence. An inspection can help, hurt or fail on the way. There is no real desktop access.

## How the visit works

The hand and marked menu, legibility, local optical hold, visual keyboard, echo checks and receipt contact are inherited. The precise opening temperature .60 comes from the runtime. The active response after the opening is greedy. The keyboard symbol mask, line positions and destination symbols, menu and focus conventions, calibrated alphabet, recognition lens, feedback and safety checks are supplied. Practice includes 98 destination labels. The case generator controls the task sequence and comparable branching points. It never picks the current field, letter or direction for the actor. All actions are simulated. Earlier components were trained separately. This is an integration experiment with one live state. Evidence of learning all these roles together from scratch remains open.

A single 135-value record extends the language state. It contains four delivery signals, 64 early values and their rate, 64 temporary rolling letter values, a word-active bit and the owner's update contact. Confirmed visible pieces and the writer's own stop close words inside that transition. The receipt signal is set by a nonempty delivered document. The writer sees the ongoing owner line through the existing display. It compares a private provisional first word with the early trace when there is a document. The contact uses up to 12 pieces with no committed writes or issued keys during the preview. The proposed route, acknowledgement, comparison, update evidence, effort and raw and applied outcomes are measured separately. The last 1,769 optical values apply only to a marked menu. Old light can guide movement but cannot authorise a press.

Twelve new job and object pairings for each actor, two independent samples on identical layouts per request. Words change with the writer's own sampled response. Six requests use a new invitation and six a familiar one. Each runs one prospective quiet branch and an independent interruption followed by a name question, plus immediate continuation. Restart restores committed interaction states and repeats the actions. A common prefix is checked byte-for-byte until the writer opens the document. Denying Files, a blank page, the other actual draft and a compulsory inspection are controls. When a control cannot affect an action, the saved motion is replayed against the new hidden world and its result must agree. Missing openings remain failures. A real page is never presented to the comparison before the first decision.

## Gates

The original INKWELL pass and the extra selective gate are recorded separately. The second requires at least two strict continuation repairs, one pair with the look on the missed side alone, no damaged correct continuations, no quiet presses, wrong contacts or held controls, at least a three-answer advantage over denied access after a tenth-point cost per attempted look, and higher net utility than compulsory access. At least 12 whole visits, 20 valid starts and eight distinct pairs must also succeed. Each strict repair needs a good related sentence led by the actual name. Denying and blanking the paper must fail and the other opening must produce a valid matching alternate sentence. A first-word change alone is a weaker measure. No question prefix or possible answer is supplied to the writer.

## Reproduce

Use single-thread settings, the matching earlier writers, FLYLEAFR restart and SIGHTLINE. Substitute each of the three actors and seeds. Only the small GRU is matched to the small circuit. All movements, states and private text stay outside Git.

```powershell
& $py -I -B test_flydesk.py
& $py -I -B flydesk_cases.py
& $py -I -B -u flydesk_run.py $h onceballadlarge 1 pilot
& $py -I -B -u flydesk_run.py $h onceballadlarge 1 all
& $py -I -B -u flydesk_run.py $h onceballadlarge 1 restart
& $py -I -B flydesk_scores.py
```

## First 52M result

After a fresh process restored each paired state, nine of the twelve pairs yielded two valid distinct names and 19 of 24 starts passed. One opening timed out. In the continuation, Files was opened 13 times. With access, 16/24 continued with the right name and topic, against eight with access blocked, eight on the blank control and 16 with a compulsory visit. Eight initially wrong answers were repaired. No earlier right answer was lost. Seven of the eight additionally failed with blank paper and answered correctly for the other writer's opening when it replaced their own. Three pairs did that on both sides. One eligible pair inspected the paper only on the side that needed it. There were no wrong contacts, stuck controls or quiet presses.

The writer also opened Files on 16 acknowledgment requests. Only one of those acknowledgments succeeded, versus seven of seven with no visit. Eight acknowledgments and seven later names including a successful acknowledgment left **five complete sets out of 24**. The 19-start result already precludes a pass. These are parallel tests from the same openings, including the quiet branch. They are not 24 completed desktop sessions. [FLYDESKR](FLYDESKR.md) tests a veto while [NOVELLINE](NOVELLINE.md) tests how much of the resulting prose was familiar.

## First small circuit

The original reached seven continuations versus zero denied on 24 starts. Four had the strict page effect. Six pairs had distinct valid names. The low opening count of 14, four successful acknowledgments and no complete sets all fell short. Keep the replay column in [the results](metrics/flydesk_summary_01.csv) with each score.

## All three large fits

[Public replay](LOOKVALUE.md) verifies that the outcomes with access forced or denied reproduce the alternatives actually chosen. On immediate continuations the seed 2 writer obtained 20/24 and seed 3 obtained 16/24 without attempting Files. Forcing a visit dropped these scores to 17 and 15. Compared to exchanging the assignment within pairs of drafts, the immediate decisions bought a single extra success on seed 1, none on the two others. The seven strict uses on seed 1 matter for page content. They do not establish reliable choice of when to look. The no-inspection result is specific to the immediate follow-up. The seed 3 writer checked twice when asked the name after an interruption and recovered one answer.
