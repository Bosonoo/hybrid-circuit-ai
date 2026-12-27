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
