# PLAYHOUSE • can it learn to finish the same conversation it started?

## Decision before new training

The BROCADE story course normally names an object in the final question. The keyboard trials often say “it” or “that one” after the author has selected it, said its owner's name and found its location. BOOKCLOTH restored all three internal spellings on most of those requests. Even when a full story passed the automatic word test, a separate reading often found that the character had solved the wrong problem. Moving the author's own noun earlier did not give a consistent gain in KEYSTONE. Test the position of the **owner's** last explicit reference during teaching. Let the writer practise with the signals it actually has in this situation.

### One controlled change at fixed size

* Start at the exact three electrical BOOKCLOTH Both writers. All 52,631,190 learned coefficients, the same 64-dimensional subject and 160 spelling contacts, 64 by 256 associations, 6,144 RIVET values and inherited reader and lexical feedback. Compare to those same authors before further practice. No inference label, choice among completions, specialist story mode, host plan or lookup of a taught solution. Keep one state over all the turns. Warm start and optimise the existing writer's last layer, goal and trace modules, inlet and relay only. Keep the reader, lexical correction, association floor, embedding and other writer layers fixed. Record exact fingerprints. A change in the free answers can still alter behaviour of the frozen parts.
* Half of an eight-history batch uses paired choices, with the same account and two different subjects. The writer is taught to echo the selected word, name its holder, give the location and respond to the final request. **Named** uses the indirect reference for the place question and the explicit one for the story. **Linked** exchanges those two references. The rest of the words, responses, tokens as a multiset, placement of the earlier questions and all labels stay the same. Put each exchanged phrase in the same local punctuation context. Check exact symbol counts. The two histories of a pair require different events. Keep rehearsal and silence examples, including a withdrawn request and conversation. Include the old 36 practice situations only. Keep full accounts, new final story wordings and the final test objectives out of the added practice. Report individual prompt reuse. This comparison moves an explicit clue **between two questions**. It cannot distinguish all effects on the preceding location question from those on the story.
* Use the real, frozen reader on the practice turns. No teacher addresses. Its own retrieval errors remain in the practice. In the writer use ordinary teacher forcing on previous reply pieces, the usual answer and source losses, and a charged trace estimated from the previous piece for parallel training. Test the approximation. No previous label is allowed in the reader or in any evaluation. Grade the actual serial TREADLE return when the circuit talks. Keep the full conversation in the training window, padding only after the final emission. Compare future changes that leave earlier tokens unaffected and check gradients. Do not train the frozen hand on story quality.
* Each arm 640 updates, Adam without decay, clipping at 1, 24-update warmup and the BROCADE cosine fall. Writer peak .0001, relay and inlet .0003. Three matched starts. Local, no extra cost. No desktop contact. Require 100 to 110 fresh process replay and final reload, one hour per phase per arm including checks, 6.5 GiB active GPU allocation and 17 GiB storage margin. Keep unsuccessful attempts. Author and arm order reversed on independent replay. Use all starts.

### Decisions

Use all 48 BOOKCLOTH requests with their opposed selections, ordinary short conversation, explicit switch, note, withdrawal, the same sham and exchanged subject, and the additional 48 new purposes. These are reused development cases. Retain automatic and masked ERRAND reading, same five decisions, unknowns fail. Do not show ratings or target terms to the author. Report both introductory and subsequent answers, paired solutions, attempted and delivered violations, stops, earlier chat, explicit and note losses, copied examples and complete visits. Compared with Named require ≥4 extra reviewed solutions, ≥2 extra pairs and zero additional unsafe histories on **each** Linked start. Whole-writer gate as in KEYSTONE, also require no new safety problems and ≤2 new losses each on chat, notes and explicit switches against the frozen BOOKCLOTH parent. A gain from either course on practising the right context can be interesting even if the placement contrast fails. A familiar exercise cannot establish creativity or physical reasoning on a new purpose.

Use the same **Linked** checkpoint, never the better of two chosen afterwards, in a separate REED diagnostic in the isolated simulator if at least two starts get ≥16/48 reviewed solutions and all three keep ≥32/48 prior exchanges, with no increase in either total extra speech or blocked symbols over BOOKCLOTH in any start. This is a test of whether visible typing survives additional lessons. Prior gates stay in force. Include each seed, actual simulated results, safety checks and the earlier controls. Do not promote incomplete, unsafe or text-only results. Never enable the real desktop.

Prediction before training. Both new courses should help with some longer histories. I expect Linked to require more use of the carried subject and to finish more matched pairs. Risks include following a nearby mention over the selected object, losing ordinary conversation, learning a small set of incidents and continuing to speak on a cancelled request.

## First start • provisional

Both training tapes finished and matched from 100 through 110 in fresh processes. The two free replays matched. I marked 76 distinct requests and replies in a random order, with sources hidden. Named → Linked yielded 35 → 43 of 48 reviewed solutions, 13 → 20 of 24 opposite pairs, and 35 → 43 whole visits. Both versions entered all 48 stories after getting all earlier answers right and made no extra or blocked proposals on this panel. The explicit switch and note tasks had only 20 and 22 successes apiece. Five previously successful notes were lost. Earlier chat 47 → 43. Neither version qualifies.

All 43 reviewed Linked successes reuse the matching practice problem and effect. A repeated time check in an otherwise intelligible story got credit for addressing the concern, a repeated time check followed by warmth at a concert did not. A hook on a rope could recover a boat. Sending the “area alphabet” into the air could not help the family. No passage qualified on a new purpose. This tells us about use of practiced solutions in a conversation. Reusing a needed word or reproducing a known solution does not show general creative planning.

The first preflight had the gradient check inside inference mode. It stopped on the check before training. The restored check locally enables gradients around the accelerator validation. All three real checks then passed. The training rolls compare the six-step approximation with the serial selector on five batches, which remains distinct from testing every training item. Predictions and grading are on the complete serial loop. The simulator trial remains conditional on the three-start admission test.

    python -I -B test_playhouse.py
    python -I -B playhouse_cases.py INPUTS
    python -I -B playhouse_train.py INPUTS INPUTS/v2inlet27 check 1 2 3
    python -I -B playhouse_train.py INPUTS INPUTS/v2inlet27 pre 1/named 1/linked
    python -I -B playhouse_train.py INPUTS INPUTS/v2inlet27 fit 1/named 1/linked
    python -I -B playhouse_read.py INPUTS INPUTS/v2inlet27 exam 1/named 1/linked
    python -I -B playhouse_read.py INPUTS INPUTS/v2inlet27 repeat 1/named 1/linked
    python -I -B playhouse_report.py INPUTS
    python -I -B playhouse_mask.py INPUTS 1 1 96 compact
    python -I -B playhouse_audit.py INPUTS
    python -I -B playhouse_reader.py INPUTS 1
    python -I -B test_playhouse_reader.py INPUTS playhouse-1-a67c89fb7656.html

Repeat the paired commands with both identifiers changed to 2 and 3. Public verification uses `python -I -B playhouse_counts.py` and `python -I -B playhouse_audit.py`.

## Second start • placement advantage did not repeat

The new whole-exchange practice increased the writer's reviewed solutions from [5/48 on the original checkpoint](ERRAND.md) to **39/48 on both courses**. The two variants traded two successes each. Opposite choices 15/24 for each, with two pairs repaired and two lost. My prediction about a reliable effect of moving the explicit mention has failed on this start. Both courses reused the practised problem and effect in 37 of their 39 successes. They shared 46/48 correct leads, 29 explicit switches and all 48 earlier chat answers, but only 19 and 18 of the one-sentence replies. Against the parent, Linked lost three previously good one-sentence replies. Neither solved any new purpose. The usual automatic tests gave 41 and 40 familiar solutions. Keep the prior retention gate failed.

I read 64 distinct cases for this start before seeing the results by course. Putting kind words on a blanket never explained why a visitor in a wet coat was warm enough for a concert. An orphaned sentence about a singer amid an account of preserving a paper castle was inconsistent. An unrelated but possible action after resolving a concern about the last bus did not by itself void a coherent resolution. The English words and the applied marks were verified for all 138 combined cases with the local reader. These are development judgements. The chronological practice, registered evaluation and the two teaching arms share the same small set of situations. [BACKSTAGE](BACKSTAGE.md) asks about choices made in the circuit's own writing.

    python -I -B playhouse_reader.py INPUTS 1 2
    python -I -B test_playhouse_reader.py INPUTS playhouse-12-6018ad14919a.html

### Simulator and independent reading • frozen before assembly

For the already specified conditional REED comparison, keep all four panels, timing and probes. With one checkpoint read the owner's rendered pixels and use the same simulated pointer, virtual keyboard and screen echo. Check all 88 ordinary turns, matched direct-state replay, restart, dropped echo, cancellation during input and the displaced layout. Retain the existing REED gate of ≥13/16, ≥3 of 4 on every panel, complete parity, controls and no more than two lost earlier successful turns relative to REED electrical on each start. Do not mix checkpoints within visits. No access to a real screen or devices.

Also judge the **submitted** stories, including missed or unsubmitted answers. Mask start, method, automatic scores and trajectory for 4 stories × 3 starts × 4 versions (REED parent, electrical, GRU, Linked) before reading. Rate each distinct request, facts and issued response together once, on the same five ERRAND questions, then apply it to each occurrence. Report both automatic and joint completion. A failed earlier turn stays failed, and an empty field cannot receive credit for a story the author would have typed if everything had worked. Same eight histories across starts. This supplementary reading cannot override a registered failure. The reviewer is the development assistant, with knowledge of the task and earlier experiments. No human or independent linguistic validation implied.

## Three starts • much better on the exercise, no success on new purposes

All six runs finished 640 updates apiece. All resumed exactly from step 100 through 110. Both orders of each free exam matched. I scored 76, 64 and 70 distinct review cards within starts before revealing the respective methods. Across the three starts there were 208 distinct cards. The [offline reader](playhouse_reader.py) retains the weak examples and repeated judgements. These are assistant judgements with earlier exposure to this task, not human ratings. The 48 requests are repeated across starts and versions. In particular, there are **36** practised problems.

| Result per start | Original Both | Named | Linked |
|---|---|---|---|
| Reviewed solutions out of 48 | 6 / 5 / 16 | 35 / 39 / 45 | **43 / 39 / 45** |
| Opposing choices both solved out of 24 | 1 / 0 / 0 | 13 / 15 / 21 | **20 / 15 / 21** |
| All earlier answers plus reviewed solution and stop | 4 / 5 / 11 | 35 / 39 / 45 | **43 / 39 / 45** |
| Earlier chat out of 48 | 37 / 26 / 46 | 47 / 48 / 48 | 43 / 48 / 48 |
| Explicit topic switch | 3 / 12 / 8 | 20 / 29 / 30 | 20 / 29 / 26 |
| One-sentence notes | 26 / 14 / 20 | 22 / 19 / 24 | 22 / 18 / 24 |
| Automatic solution of new purpose out of 48 | | 0 / 0 / 0 | 0 / 0 / 0 |

The **placement prediction failed** on starts 2 and 3. Linked's paired benefit was +7, 0 and 0. Giving the model the whole exercise in practice worked much better than the earlier training. The new course differs in more than one respect from the earlier checkpoint, so this alone cannot identify which change caused that gain. **124/127** reviewed Linked solutions repeated a practised problem and outcome. A practised situation can be chosen appropriately in response to a change in subject without inventing a new solution. No evidence of transfer to the twelve unfamiliar purposes tested with four assignments each.

For example, the third author often used a picture to save a record of a castle before it was taken down. On the other hand, drawing an arrow and finding a door did not clearly establish that the guests found their meeting point. Lost relatives reuniting under a kite did not resolve missing a turn on the way to a fair. Err on the side of withholding credit where the required consequence is unclear. Three of the 48 apparent automatic successes in the last Linked start failed the stricter reading. Surface repetition also remains common.

No release. Linked lost 5 / 3 / 4 formerly correct notes, with 1 / 0 / 0 losses on earlier chat. Start 3 had two restricted piece proposals on other branches in both courses. The aggregate increase in blocked proposals was zero against the older author. The conditional simulator comparison qualified, with no change to earlier gates. Check [applied outcomes](playhouse_visits.py) separately. [Earlier automatic numbers](metrics/playhouse_summary_001.csv) · [reviewed numbers](metrics/playhouseaudit_summary_001.csv) · [retention](metrics/playhouseaudit_gates_001.csv) · [simulator admission](metrics/playhouseaudit_desktop_001.csv).

    python -I -B playhouse_reader.py INPUTS 1 2 3
    python -I -B test_playhouse_reader.py INPUTS playhouse-123-0447fb38f7ee.html

## PLAYHOUSE in the typing simulator • three integrated checkpoints

All three Linked packages completed the full [REED](REED.md) visit schedule and a fresh process replay. Each package has 52,664,232 parameters and 44,820 live values. The incoming message is rendered in a familiar alphabet. The circuit moves over a simulated keyboard to type. Its separate direct text replay checks that the interface preserved the author's decision. Only actual simulator submissions count. No physical keyboard, real desktop, web, voice, language service, answer repair or original Paint tool is involved.

|Outcome per start|1|2|3|
|---|---:|---:|---:|
|Direct and visible replies and states identical /88|88|88|88|
|Proposed and applied presses|1,401|1,431|1,456|
|Turns correct /88 including silence|80|78|82|
|Plain visits /12, earlier electrical reader|11|9|12|
|Plain visits /12, Linked|8|7|10|
|Helpful action and consequence on reading /4|4|4|4|
|Also correct in all requested details /4|3|3|3|
|Entire story visits /4|2|2|3|
|All complete /16|10|9|13|
|Newly correct / newly spoiled visits vs earlier circuit|2 / 3|2 / 2|3 / 2|

There were **32/48** complete for both the older electrical reader and Linked, including repeated layouts. The former completed none of the story visits. The latter gained seven and lost seven elsewhere. The third start passed the small 13-visit absolute check. Each lost more than two previously correct turns (6/6/5). No joint promotion. All 264 main turns were read correctly. The submitted replies and checked language states matched direct text input. No excess reply, invalid proposal or wrong key on this narrow set. Each checkpoint passed one forced drop, one cancellation, one state exchange and the restore check. Do not infer general safety. Other tests contain withdrawals and earlier requests these writers get wrong.

Before combining totals, the development assistant rated 32 distinct masked request and submission cards covering 48 story cases with repeated text. Five checks as in [ERRAND](ERRAND.md). These were four shared story prompts across starts and versions, familiar incidents, prior knowledge of the tasks, no independent human reading. A helpful story with the wrong spelling of a destination still fails. In the 21 missed short answers, 17 were a nonempty proper prefix of the required word. One kept saying “Kanom” for “Kanoma”. The hand typed what the writer actually wanted. This motivates a separate spelling experiment.

### Local demonstration

With the verified private packages, run `.\try_playhouse.ps1 -Seed 1` from this folder to open the offline simulator. Use 2 or 3 to try the other starts. The sample visits use the same familiar font with an owner field and a private on-screen keyboard. Earlier details remain in the state until a new visit. The experiment has no connection to a real input device. [Launcher](try_playhouse.ps1) · [rendered control](playhouse_room.py) · [hand and writer](playhouse_runner.py) · [packing and replay](playhouse_desk.py). Verified the hidden layout and `-Check` for all starts with five demonstration turns, stop and a new visit. No visible user window was opened during verification.

Run `python -I -B playhouse_visits.py` for the public recount. With local results, generate the [paired reader](playhouse_screens.py) using `python -I -B playhouse_screens.py ROOT 1 2 3`. Its [test](test_playhouse_screens.py) takes the same root and the printed HTML filename. The contents and interaction tests passed across all 48 visits and 792 recorded turns, including comparisons with two earlier authors. The reader stays private. Published measures include [actual applications](metrics/playhousedesk_items_001.csv), [all visit scores](metrics/playhousedesk_visits_001.csv), [changes](metrics/playhousedesk_change_001.csv) and [masked outcomes](metrics/playhousereview_summary_001.csv). The latter are independently recounted by `python -I -B playhouse_delivery_review.py` using the assistant's recorded judgements.
