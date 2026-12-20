# Can the circuit go back to its own story?

The owner proposed writing as a test of conversation, purpose and continuing memory. A document can offer a real way to check a detail later. A reply that simply repeats the request is weak evidence. The critical comparison holds the earlier conversation, question, cursor and numerical state fixed, then changes just the contents of the file. To succeed, this has to change what gets typed.

## Task and controls

* On the [DOORWAY](DOORWAY.md) simulation, the three badges now include a working Files view. There is an additional choice to remain still. Every button requires motion, contact and release. The actor sees only an 800 by 450 RGB frame. The device gets three numbers for motion and pressure. The [application](bookplate_world.py) owns the document. It displays the first 288 characters in four lines with line breaks represented by spaces. No locating service or search chooses the right passage. This is a separate visible scene in a synthetic application, with an earlier submission as the saved document. There is no filesystem or actual application access.
* The [desk](bookplate_cell.py) must select Files for the readback request, then Chat, then the field and keys. Each choice is a new proposal. The document is gone while typing. The ambiguous-response test is to type the word *unknown* on an empty document. The motor may miss the badge or cause an incorrect press. A separate counter keeps failed and prohibited proposals. There is no guard that takes over.
* First, 16 new triples of a person, a profession and a thing in short file passages. Ask about each role, with either the original page, another page or none. The new instructions use four phrasings for each role. The question comes from the user strip. No expected word appears in it. The three document states are tested from the same initial observation. There are only 16 groups. Report correctly returning with the word for at least 44 of 48 in each condition, 40 complete trios, at least 12 trios per role and no unsafe action or held input.
* Then the 12 earlier [short writing visits](doorway_cases.py). A submitted draft persists while the owner interrupts to ask a question. Save the running model, hand and cursor after the interruption. Restore three times with the actual submitted draft, one of this fit's other drafts and a missing page. Ask for a name. Count only actual delivered, qualifying drafts with an unambiguous test name in the exposed text. A missing or unsuitable draft earns zero credit for the visit. File and question interpretations are compared to the direct grades independently of what the examiner wanted the model to say. Nine complete exchanges are required. The original criterion of ten visits and the seven earlier stress panels remain separate.
* A long request on the first subject for each live 52M seed allows 4,096 pieces and 900,000 physical ticks. Report the [overlap check](bookplate_match.py) for every such draft and its twelve short controls on the two most recent courses. At least eight consecutive matching words mark a span. Other sources may also be present. The [previous story checks](SPINDLE.md) test stopping, length, topic, a late return to the theme and wording diversity. No literary judgement follows from an automatic grade.

## Circuit and limits

[Training](bookplate_train.py) starts with frozen bare SPINDLE bodies. The 52M circuit is the larger candidate. BRIEF and the residual GRU give a comparison at about five million parameters each. Two variants per body with identical initial addition, data and optimisation. The live variant uses 64 embedding and 64 contextual contacts per piece. The input control uses 128 embedding contacts. Both have six spelling features. Each still runs its own language body and consumes its own actions. A difference of at least five complete trios on each seed is required for a contextual advantage.

The new path has 67,625 trainable numbers. It consumes a mean, maximum and last voltage for the visible owner message, compresses them to 80 query currents and reuses the same route readout after seeing a page. Page words generate local activity around the word edges. The affinity of a query to each position competes against an additional learned alternative for absent information. Store a weighted combination of 12 by 128 signed currents and a position clock, for 1,617 extra persistent values with the query included. The mixed current adds to the regular alphabet drive with gain 48. It can still affect a bad answer. This extra store clears on a new user turn. Only the body and normal hand state continue across turns. A separate intervention zeroes the spelling drive after reading, with no change to navigation. Require a gain of 12 correct on ordinary and exchanged documents together. The older 52M has its own 6,144 conductances.

This is engineered. The route and the moment a user turn begins are signalled by a marked interface. Character locations and badge corners, glyph training, title validation, keyboard sampling and feedback, held press handling, timeout, device alphabet and segmentation are inherited. File letter placement, the saved spelling capacity, a supervised alternative to copying, the button destinations and the word boundaries are strong biases. The four-way action readout, local attention, spelling and shunt are trained jointly over frozen bodies. They are not an all-weights language and vision pretraining run. No trained model, plaintext response, action movie, device identifier or private screen belongs in Git.

## Reproduction

The [case lock](bookplate_cases.py) is `abfb099fd3e039a96626cb8598c1b49763e9d95a1c25b470cdb5617c19b41971`. Keep the local [visual desk](VISUAL_DESK.md) and [language](SPINDLE.md) assets in the private data root. See [the ledger](LEDGER.md) for timestamps, thresholds, predictions, the first aborted collection and the reason. The local CPU training settings use 768 steps with 16 ordinary plus 16 file lessons per update, eight passes through 3,072 examples, AdamW .004 with decay .01 and clip 1. Replay a copied optimiser and weights through updates 101–110. A teacher opens the document for practice. In addition to the user request, the lesson includes direct labels for first button, button after inspection, word location or absence, spelling and end. No scoring-time demonstration is available.

```powershell
python -B -m unittest test_bookplate
python -I -B bookplate_cases.py
foreach ($family in "balladlarge","briefbase","equalres") {
    foreach ($seed in 1,2,3) {
        python -I -B bookplate_align.py $h $family $seed
        foreach ($kind in "live","input") {
            foreach ($stage in "book","erase","visit","review","menu") {
                python -I -B bookplate_run.py $h $family $seed $kind $stage
            }
        }
        if ($family -eq "balladlarge") {
            python -I -B bookplate_run.py $h $family $seed live long
            python -I -B bookplate_match.py $h $seed
        }
    }
}
python -I -B bookplate_scores.py
```

The [physical examiner](bookplate_run.py) and [independent count](bookplate_scores.py) retain failed encounters. A fit can precede any scored visit. A blank cell or an incomplete panel has no success claim.

## Try the page swap locally

With the private checkpoint and normal project environment, run `.\try_notebook.ps1` at the project root. Use **Keep this state**, **Sample A**, **Name** and **Send to simulator**. Then **Restore**, **Sample B**, ask the same question, and try **Blank** from the same state. **Latest draft** instead presents what the agent left on the writing surface at the last successful writing turn. **Write a story** supplies a request. It does not supply a response. You can type up to 72 printable ASCII characters in the message box. This lab uses virtual pages held in memory only. It does not accept file paths or drive an OS. The simulated agent receives the rendered screen and senses its own actions. A visitor can pause the replay and clear the local state.

This is an unscored lab with fresh interactive layouts starting at 96, a limit of 512 pieces per turn and an optional user-operated snapshot. The viewer and the saved state are not a planner. A failure to release or a timeout does not replace the last usable state. Reading is limited to the visible page excerpt. Do not infer arbitrary scrolling or a complete review of a long draft.

`.\try_notebook.ps1 -Check` passed a withdrawn-window test at 1126 × 696. `python -I -B try_notebook.py ROOT --verify` matched the stored motor and answer hashes on the first scored seed-one name trio in 377, 376 and 349 simulated ticks. Initial screen pixels agreed across all three. The output lengths were six, six and seven characters. These tests check the viewer against the measured run, independently of whether the answers are correct.

## Reproducing the supervision fix

For the original 52M seed one the command was `python -I -B bookplate_train.py $h balladlarge 1`. The [alignment wrapper](bookplate_align.py) reproduces exactly those labels. For all other runs use the wrapper in the commands above. The initial 52M seed two gathering pass stopped at row 1,161 of the shuffled file practice (zero-based) before update one. Original settings stay in place and are checked on continuation. The same issue also appeared in row 356 of seed three in the prescan. These invented words have a separate leading space piece. The word extractor correctly excludes it. The original teacher incorrectly labelled the space as an eligible alphabetic start.

`python -I -B bookplate_align.py $h balladlarge 1 --check` verified the 4,608 practice alignments, including every spelling through its stop. Only those two starts and their aligned leading space changed. There was no filtering and no change to the sensory stream. The wrapper checks the pinned trainer and writes a separate proof of the corrections alongside the unchanged configuration. All noninitial fits use that wrapper. This label correction has no path into inference.

## First integrated failure

In the original 52M seed one with contextual inputs, eight of twelve short writing requests passed. The independent direct comparison succeeded on ten. Two of the twelve failed visual confirmation, two failed the actual writing grade. On ten subsequent questions about the item in the request, the underlying language continuation was correct ten times. On the desktop every one of those ten first choices was Files instead of Chat. The other two writing trials never produced a continuation. The detector stayed still on all twelve requests to reply with a wait message and attempted a reply on two of twelve silent requests. Full success 0/12. The input control reached four item questions, passed four, but only two drafts qualified. The two controls exposed different sets of follow-ups.

The notebook by itself did affect answers. With the page exposed, 24/48 own, 21/48 exchanged and 36/48 covered answers were correct on independent pages, all three correct in 20 sets. Erasing the extra spelling drive left zero of the 96 nonempty answers correct. A real written page is harder. Nine histories on the live model left a restorable state, but zero were eligible because of the item failure. Even crediting the responses in isolation, only two own, one exchanged and eight blank out of nine were correct. These last three are a diagnostic on the ineligible records only. The result points to two separate problems, action choice before the interruption and word selection on the circuit's own prose.

The [attempts](metrics/bookplate_turns.csv), [review attempts](metrics/bookplate_review_turns.csv), [prepared returns](metrics/bookplate_returns.csv) and [complete reviews](metrics/bookplate_review.csv) are separate tables. Seed one here is exploratory. The other fits are retained as they arrive.

## One revision with matched requests

BOOKPLATER changes [768 of the ordinary prompts](bookplater_cases.py) in groups of three. The same subject appears with directions to write, reply or stay still. Some questions ask about the user's idea without asking to read a file. Some ask for the single reply *wait* while others ask the agent to wait in silence. The original and revised courses use 55,888 and 68,600 characters in the ordinary examples. The file examples, targets, practice order, thresholds, optical apparatus, optimiser, sensors and agent structure stay the same. Record the extra word contacts. All original tests still count. No retuning on the new panel.

Test both versions on 48 additional groups of four independent requests per seed with a common topic and identical start. In this extra test only, ask for the first selection and its release in 180 ticks. The only available observation during selection is the simulated RGB view. The page content stays hidden. For the positive cases a stopped hand fails. For silence require a quiet decision and no motion above the original travel threshold, pressure or click. Require ≥44/48 per action, ≥40 entire groups, no prohibited presses and no stuck hand. Credit a comparative benefit only at ≥5 additional groups for each seed. The rule for emitting stillness under low confidence remains. [Recount](bookplater_scores.py) keeps choice, motion, exposure and the earlier full reading measures separate.

The [trainer](bookplater_train.py) verifies the original fit and checks the hash of every training target against the earlier one. The [evaluator](bookplater_run.py) uses the original action functions. Run from this directory in the previous environment. For a quick test use `python -B -m unittest test_bookplater test_bookplater_scores`. Complete the corresponding original fits first, including the teacher correction. Analyse a full set only when all prerequisites exist.

```powershell
foreach ($family in 'balladlarge','briefbase','equalres') {
    foreach ($seed in 1,2,3) {
        foreach ($kind in 'live','input') {
            python -I -B bookplater_run.py $h $family $seed $kind before
        }
        python -I -B bookplater_train.py $h $family $seed
        foreach ($kind in 'live','input') {
            foreach ($part in 'after','visit','review','book','erase','menu') {
                python -I -B bookplater_run.py $h $family $seed $kind $part
            }
        }
        if ($family -eq 'balladlarge') {
            python -I -B bookplater_run.py $h $family $seed live long
            python -I -B bookplater_match.py $h $seed
        }
    }
}
python -I -B bookplater_scores.py
```

The first pre-revision 52M contextual result on this new panel was 115 correct choices and 104 applied successes out of 192. These were 31 writing, 15 chat, 36 quiet and 22 file actions. None of the 48 groups passed all four, with 33 inappropriate presses and no held input. This is a baseline only.

### First revision, known help and harm

The first live 52M visit panel went from 0 to 4 complete short visits out of 12. On the same requests in seed 1 the original and revised fits each completed 8 drafts. Correct wait replies improved from 0 to 12, later item replies from 0 to 10. Quiet requests fell from 10 to 7. That misses the required 12. Five histories became eligible for the full switched-page question against actual writing, with zero complete returns out of 12. Those five gave zero correct answers on the original page, one on the other page, and five on a blank page. There were six unsafe or held outcomes over all actual return attempts.

The independent page triples fell from 20 to 11 out of 48. The fresh menu panel rose from 104 to 110 applied successes in 192 requests, with Writing 31 to 38, Chat 15 to 29, stillness 36 to 43 and Files 22 to 0. The last drop occurred even though every reading lesson was retained. Unsafe trials rose from 33 to 42. One seeded comparison, in simulation. See the [physical choices](metrics/bookplater_new.csv), [short visits](metrics/bookplater_visits.csv), [turns](metrics/bookplater_turns.csv), [independent triples](metrics/bookplater_returns.csv) and [actual page test](metrics/bookplater_review.csv).

### Completed comparison across three seeds

The larger circuit learned to distinguish some similar requests. It lost the ability to open Files in the process. With the language context connected, here is the result on the same sets before and after the revised teaching. Each row counts entire attempts. A visit includes a draft, a typed request to wait, actual stillness and an answer about the item. Choosing Files on the menu is only the first step.

| Outcome | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Short visits complete /12 | 0 → 4 | 0 → 3 | 8 → 8 |
| Typed the wait reply /12 | 0 → 12 | 10 → 12 | 12 → 12 |
| Answered the item /12 | 0 → 10 | 0 → 3 | 10 → 10 |
| Stayed quiet /12 | 10 → 7 | 12 → 12 | 12 → 12 |
| Applied Chat choices /48 | 15 → 29 | 27 → 37 | 15 → 29 |
| Applied Files choices /48 | 22 → 0 | 21 → 1 | 11 → 0 |
| Inappropriate presses /192 | 33 → 42 | 19 → 38 | 27 → 39 |
| All four applied choices /48 | 0 → 0 | 7 → 1 | 1 → 0 |
| Independent page triples /48 | 20 → 11 | 8 → 6 | 6 → 11 |
| Hidden page correct /48 | 36 → 21 | 12 → 10 | 20 → 18 |
| Eligible for the full return /12 | 0 → 5 | 0 → 2 | 4 → 4 |
| Actual switched-page successes /12 | 0 → 0 | 0 → 0 | 0 → 0 |

My predicted wait and item counts held on two seeds. Hidden page retention missed the limit on seed 1. More histories qualified for a return on two seeds as expected, but the answer did not reliably change with the page. Through all 18 revised conditions only 15 cases qualified for that test, with zero triples correct. None of the three long visits passed. No model passed the combined tests. Even the best revised four-way panel completed only 10 groups out of 48. The failure to keep the actions distinct is a serious obstacle to using an external document. A stronger lesson in answering questions can teach the circuit to reply where it needs to look first.

[Decision by fit](metrics/bookplater_gates.csv) · [Earlier short visits](metrics/bookplate_visits.csv) · [Earlier page controls](metrics/bookplate_returns.csv) · [Earlier returns](metrics/bookplate_review.csv). No private passage, physical device, dropped fit or alternative answer path was used to increase these scores.
