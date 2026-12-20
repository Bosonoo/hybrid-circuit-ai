# Answering and acting on one printed request

**Original three-seed study complete.** A person gives something to a second person while a third person keeps a different object. The printed account disappears. On separate continuations from the same state the user asks who gave, received or retained the object, then requests a typed answer or a pointer selection. Repeat with only the first two people exchanged. Six correct decisions with complete names count as one reversal. The model also sees requests to open Write, answer in Chat and leave the screen alone. It can make the right spelling and still fail the request.

[Time-stamped decisions](LEDGER.md) • [Messages and holdouts](dovetail_cases.py) • [Sensory conversion](dovetail_sense.py) • [Electrical update](dovetail_cell.py) • [Practice](dovetail_train.py) • [Interventions](dovetail_run.py) • [Scoring](dovetail_scores.py) • [Tests](test_dovetail.py)

## What reaches the circuit

* Keep the three after-SPINDLE bodies and marked 800 × 450 RGB desk used in [DOORWAY](DOORWAY.md). These are the larger 51,851,552 and smaller 4,983,808 coefficient circuits and the 4,965,376 coefficient residual GRU. There is no large matched GRU. Earlier glyph labels, location of the owner band, known pixel spacing, BPE alphabet, stable message boundaries, timing and owner role are supplied. A discrepancy in the rendered reading halts the exam. No scorer corrects the actor.
* Use one stream of numerical activity per history. The inherited language part evolves with every input contact. The new region uses one step per line, with four internal electrical updates per line. Its inputs are up to 18 contiguous alphabetic words in order. Each word gets 64 normalised input and 64 final language values at its final piece, plus 192 spelling properties. These have seven groups of 27 contacts, one for each of six lower-case letters and a stop, the initial capital flag, a length signal and final punctuation. The fixed widths, alphabet splitting and positional spelling are built in. There is no supplied list of people or objects, target position, grammatical label or line number.
* Each site has 48 voltages. Compare self drive with drive from immediate neighbours. Compare simultaneous positive currents competing with a fixed hold on each of 32 rows with a sequential independent charge at every word. The simultaneous version normalises the shifted address logits jointly with a zero-logit hold. The sequential control replaces a fraction given by each shifted sigmoid in order. Both subtract three. The 32 × 192 bank carries 6,144 numbers forward, without fixed role locations. The same write rule applies to the question. There is no write confirmation or manual slot protection.
* A mean and maximum over sites produce five choice levels and 32 read weights. Each answer letter comes from the read charge, gain 12, ending at the first stop. The model must produce the spelling without alternatives. It can combine letters of more than one word. The five-choice output can see the earlier language state through the current word voltages but has no separate read of the added bank. Swapping that bank can change spelling without changing the requested mode. This is a test of a specialised pathway jointly optimised for choice and spelling. The old weights stay frozen. No keyboard, hand success, writing quality or general conversational ability is credited here.

## Practice and controls

Use the 3,072 histories and 2,752 distinct lines registered before fitting. They include 192 reversal sets of six, 1,536 earlier menu messages, 192 contrasting app requests and 192 simple copies. Labels are the requested action on each line, including quiet on the original account, and the seven character outputs when applicable. Use AdamW, learning rate 0.003, decay 0.002, global norm cap 1 and equally weighted action and spelling means. Each of 16 passes shuffles 128 batches of 24. Keep the final 2,048th update. Save step 100 and reproduce the next ten losses and parameter hashes exactly. Match initialisation, practice order, exposure, parameters and memory across four variants. The arithmetic of the two write rules differs.

The frozen parent can be evaluated in advance because the new region has no return path into its voltages. The batch is an acceleration for training and evaluation. Each individual sequence still has only its own previous state. Every panel includes a numerical check against single-history exposure and an independent serial optical check on a subset. Serial restarts require exact equality. The repeated queries use one shared bank per account. We also record tiny batch differences and any changed contact. No externally saved intermediate or control can decide the next answer.

At test use 48 paired reversals per new condition, each with three same-length names withheld from new practice. Contrast familiar form, altered description, passive voice, new question, changed description and question together, one intervening line, sixth letter and lower-case names. There are 64 earlier [TURNABOUT](turnabout_cases.py) reversals with a mode added. The same new people, layouts and questions recur between conditions. These do not constitute independent replications. Check 288 earlier holdout menu requests, 96 pairs of opposed choices, 16 previous writer requests and 96 new copies. The course audit does not cover all earlier pretraining. Every group shares layout within a comparison. Opposite directions retain the same query images.

The primary is neighbouring sites and simultaneous competition. Compare the actual bank to an exact round trip, an exchange of only the bank before the question, a blank bank and reading before the question changed it. Reuse the trained weights with one and two internal updates instead of four. For all six, demand the correct five-way choice with confidence at least 0.65 on every line, and exact stopped spelling at the end. Report default silence separately. An unsolicited action during the account fails even if the later question can still be measured. Count a transferred pair only if both names follow the exchange and the keeper stays correct in both directions. Never include interventions in ordinary scores.

## Frozen marks

Per seed and body, require 40/48 familiar, 36/48 changed descriptions, 36/48 changed questions, 30/48 both changed, 30/48 delayed and 48/64 earlier reversals. Also require 36/48 transferred and at most 2/48 with no bank on familiar form. For a combined-mechanism claim require four extra changed-both sets over each single factor and two over one cycle. Delivery eligibility requires zero unwanted proposals anywhere, at least 90% on each ordinary active menu class, 16/16 writer choices, 90/96 isolated copies and 24/48 on each other transfer panel. A single good seed does not decide the comparison. The full result also requires matching controls.

## Reproduce

Use the private DOORWAY assets and SPINDLE endpoints verified by the earlier scripts. No paid compute. Start in this directory with the same environment as [QUARTODESK](QUARTO_DESK.md).

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -I -B -u dovetail_cases.py
& $py -I -B -u -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_dovetail','-v'])"
foreach ($i in 1,2,3) {
    foreach ($f in "briefbase","equalres","balladlarge") {
        & $py -I -B -u dovetail_train.py $h $f $i
        & $py -I -B -u dovetail_run.py $h $f $i
    }
}
& $py -I -B -u dovetail_scores.py
```

The private root keeps settings, two optimiser checkpoints per variant, all step records, sensor digests and the numeric trial arrays. Those arrays contain spelling and are excluded. Public pair masks use bits 0–2 in first-direction question order then 3–5 in the reverse direction. A value of 63 means all six. The word-contribution report is an after-the-fact diagnostic. Each contribution is its actual write fraction multiplied by subsequent retention and the final query weight. The sum must reproduce the pre-choice letter voltages.

## First comparison on fresh scenes

[Per-fit outcomes](metrics/dovetail_decisions.csv) • [Memory checks](metrics/dovetail_memory.csv) • [Moving and typing](FERRY.md)

The first small circuit with both neighbouring currents and simultaneous competition completed 48/48 ordinary groups, 44/48 after changing descriptions, 14/48 in passive voice, 2/48 on new questions, 0/48 with both changes, 0/48 after an extra message and 0/64 on earlier questions. The bank alone transferred all 48 familiar sets across opposites. Clearing the bank left 0/48. The local-only comparison also reached 48/48 ordinary groups and 4/48 with both changes. No evidence for a joint benefit on this seed.

This is a meaningful distinction for the companion. In the simplest setting the stored answer determines which person it selects. A different question or an extra message can defeat that skill. 177 earlier lesson responses in the primary condition included an unsolicited choice. Across all panels the unwanted count was 213. Only eight of the sixteen earlier writing menu choices and 78 of 96 copy requests qualified. No readiness claim. A separate intervention must preserve the hard-to-earn spelling skill while testing intent.

## Holding the answer through an interruption

[DOVETAILR practice](dovetailr_cases.py) • [Fit and replay](dovetailr_fit.py) • [Comparison](dovetailr_scores.py)

The first small fit correctly selected the action class on all 288 delayed questions. It got just 26 names right. There were 174 histories with an unsolicited action on an earlier line. New question forms alone led to 251/288 correct actions and 82/288 names. This makes a mechanical failure of the final button an insufficient explanation.

Teach the same primary architecture in four new courses. In every course the first task is still to wait during the account. Add a single irrelevant line to half of the event lessons. The comparison group sees it just before the account. The intervention sees exactly the same line between the account and request. Independently, replace half the requests with more varied paraphrases. No additional labels. All arms keep the original menu, opposition and copy requests. Same frozen body, teaching targets, initial coefficients, steps, batch order and checks after a restart. Wording changes the number of subwords. Course sizes are 3,072 histories, 4,800 visible messages each. The four arms are `before`, `between`, `broad` and `joint`. Both of the latter use the varied questions. Both `between` and `joint` include practice retaining an account over a subsequent interruption.

Repeat all old development panels. Also check the previously held combined questions after two completely new silent intervening sentences, using the delay screen geometry. All new practice lines are checked against all evaluation panels before fitting. Repeated questions are correlated across these conditions. The prior familiarity checks continue to apply. This tests a new course, with the earlier disappointing results in view. It is a study of model proposals without button movement.

For a new timing effect require `joint` to beat `broad` by 8/48 delayed groups and reach 30. For a wording effect require `joint` to beat `between` by 4/48 both on changed questions alone and the combined change, with at least 30 combined. Neither comparison may cost more than two familiar groups or increase unsolicited action. Keep old task, memory exchange, prior skill and safety gates and require 24/48 complete groups on the two-interruption test without early action. The original four architectural comparisons are unchanged. No fresh GRU at 52M. All arms use existing equipment.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -I -B dovetailr_cases.py
& $py -B -m unittest test_dovetailr
foreach ($i in 1..3) {
    foreach ($f in 'briefbase','equalres','balladlarge') {
        & $py -I -B -u dovetailr_fit.py $h $f $i
    }
}
& $py -I -B dovetailr_scores.py
```

Each command needs the original DOVETAIL fit for that body and seed. A repeat validates earlier results and resumes from any complete control and its protected hundredth update. The private weights, labelled lesson arrays and letter predictions stay out of this repository. Completed receipts are listed separately from planned trials.

## First seed at all three sizes and controls

The joint neighbouring-word and competing-write version (`both`) scored 48/48 original groups on each circuit size and 47/48 on the residual GRU. Reversing just the stored matrix transferred the appropriate answers in 48 / 48 / 47 groups respectively. Erasing it gave 0 / 0 / 0. On changed questions the figures were 0 / 2 / 3 for the large circuit, small circuit and GRU. With interruption they were **0 / 0 / 0**. None of the twelve seed-1 settings passed all requirements. [Decisions](metrics/dovetail_decisions.csv) report all four versions for all bodies. The independent motor trials are separate. Lending a correct spelling to the hand is not sufficient to show that the whole task survived.

## All three seeds

Count all six answers with correct name, request and earlier silence for each printed account pair. The same 48 pairs underlie each main column. These are decisions before movement. [The physical follow-up](FERRY.md) scores the resulting hand separately.

| Both mechanisms | Familiar | Reworded account | Reworded question | Both changed | After one interruption | Exchanged bank | Erased bank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 52M | 48 / 48 / 48 | 46 / 48 / 34 | 0 / 3 / 0 | 0 / 3 / 0 | 0 / 0 / 0 | 48 / 48 / 48 | 0 / 0 / 0 |
| Small circuit | 48 / 48 / 0 | 44 / 48 / 0 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 48 / 48 / 0 | 0 / 0 / 0 |
| Residual GRU | 47 / 18 / 48 | 44 / 10 / 48 | 3 / 0 / 4 | 3 / 0 / 5 | 0 / 0 / 0 | 47 / 18 / 48 | 0 / 0 / 0 |

[All 36 original comparisons](metrics/dovetail_decisions.csv) failed the full gate. Complete failure of the small circuit's third seed and weaker second GRU fit are included. The familiar result survived across the three large fits. The expected general contribution of extra local propagation failed the controlled comparison. The predicted weakness on wording and silence was borne out. The [frozen bank bound](FOOTHOLD.md) explains why changing the address alone is unlikely to rescue the interrupted task. [DOVETAILR](metrics/dovetailr_decisions.csv) is a distinct lesson revision.
