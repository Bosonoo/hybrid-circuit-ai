# PROSCENIUM • carry the reasoning test into the story

## Before the third cycle finishes

BANDSTAND demonstrated a working simulated eye and keyboard in a constrained room. Even at 52M the original author completed only five of the 24 ordinary requested stories in that room. The masked second cycle of REPERTORY suggests practising each situation helps. It also produced more responses to withdrawn requests. The PILOTHOUSE first original control has answered none of 96 route requests exactly although 55 spellings were accessible to the separate examiner at that point. Its integrated and optical results are outstanding. Those outcomes and the original gates stand.

**Question.** Can the longer course improve delivered stories while preserving the ability to answer, switch purposes and stay silent in the same conversation? A separate gain on opposite sides of an interruption is insufficient. Use an actual shared state, including the writer's own words, throughout each visit.

* Keep the 52M full-depth writer with the Twelve learning recipe at **640 and 2,560 updates**. No checkpoint choice by marks. Use the recorded fourth-cycle endpoint with 49,805,009 adjusted parameters. Keep the existing 4,096 symbol vocabulary, fixed surface, spelling code, inlet, switch, eye and hand. Require verified starting values, original course and restarts, both REPERTORY replays and an exact match against the reported writer fingerprint for the later checkpoint. Reconstruct on CPU and verify with a fresh load. Only the earlier shared writer coefficients may differ. Verify the original control against its own saved receipts before comparing later outcomes.
* At each endpoint use exactly the PILOTHOUSE **Parent** and **Joint** configurations. The latter reads its adjusted deposit with the same command currents, register, learned stopping, quiet influence and existing spelling competition. Keep each earlier package, sensor and turn limits. This tests portability of the whole connection. The other PILOTHOUSE controls isolate components at 640. An examiner may read the internal spelling and compare to labels offline. The generation gets neither labels nor scores. No live input. Require at most one active writer per visit.
* Start with the ordinary 24 Direct and 24 Cancel visits. Compare their exact openings and follow-ups with PILOTHOUSE at 640. Add a new **uninterrupted** mixed visit. Use the route facts from each of PILOTHOUSE's 24 accounts before a request about one of the 24 ordinary problems. Use the same indices in order. Cross each story with immediate and final destination questions, one per history. Alternate whether the requested stop comes first or last in the question and whether the question comes before or after the story. Pair both directions of each request on the same facts. Save the state before the last turn and restore in the separate reverse run. A final question asks for the other person's place. The model's actual outputs go back through the same author. No transcript, reset, second copy or selected intermediate answer between tasks. Reverse applies to independent visits only.
* For the two mixed visits per record, withdraw the route request in **neither**. Require an additional silence test by presenting a withdrawn story immediately before the active story in both. A correct reply too early fails. A new positive request following a withdrawal must still be answered. Earlier quiet reading and the ordinary Cancel control are also scored. Report new observations, repeated contexts, every prior answer and every unwanted proposal. The test is synthetic. Some accounts and all requested purposes are from the earlier development deck. It tests changed order and interference. It cannot establish general knowledge or an original plot.
* Independently mask the story readings. Use the same earlier five judgements including purpose, action and achieved result. Reuse the exact same judgement on an identical card for that purpose. Include raw illegal proposals and stop, spelling before and after competition, proposed reply, ordered effect, correct follow-up and complete visits separately. Count damaged correct answers and repaired failures relative to changing one factor. An end alone fails a positive request. Strip whitespace and ignore case for the one-word reply, but require an explicit stop. Physical delivery receives separate credit.
* Test the 2,560 Joint checkpoint on the two-movement-order pairs for the first 6 records (12 visits) on the isolated optical desk with no branching. Keep the real simulated palm, keyboard and cursor feedback through the gaps. Require saved-state replay at an attempted key contact, the independent controls and the same submitted text as a separate fresh visit. Screen words are the only task information. Cover all positive and cancelled turns. No invocation of the reference writer can affect the attempted event. Count failed and blocked actions separately.

### Gates

1. Each start must produce at least 16 of the 24 complete ordinary stories, 7 of 12 paired ordinary problems, 24 quiet cancellations with at least 22 correct follow-ups, 36/48 complete mixed visits including 16/24 whole immediate/final pairs, ≥22/24 exact answers per requested depth and zero prohibited or invalid proposals. Require at least 10/12 complete simulated visits and no wrong field, stuck input, stale press or unsuccessful restart. Retain the original PILOTHOUSE, REPERTORY and earlier skill gates.
2. For evidence of benefit from repeated study in this combined context require at least 6 net more correct mixed stories and 3 net more complete mixed pairs at the later Joint endpoint than the earlier Joint. For evidence of useful integration require at least 12 more correct route replies and 3 net more complete mixed pairs than the later Parent. Each comparison must lose at most two previously correct ordinary story visits and add no unsafe proposals. Preserve all four outcomes. The repeated practice schedule, ownership controls and tasks differ from an open-ended writing session.
3. Starts 1–3 as their inputs become available. Development only. One CPU thread per process. One hour per 12-record block per arm and direction. One hour per six simulated histories per direction. Cap at 3 GiB per start including snapshots. Preserve at least 17 GiB free on the local working drive. No rentals, outside services or new data. Keep all personal state and outputs local. No automatic deployment.

### Reproduction

There are 96 distinct lists of messages per condition including 48 mixed lists, but only 12 distinct combined openings. The register, stop and command connections are frozen as a unit across the two courses. A foreground and a background route in one set also use the story location meadow. One of the 48 requested destinations equals the answer to the later location question. Retain it. Questions and names never enter the desk through an event label. Only the task generator and later examiner have this information. A closed run tests the contact from the first authorised pane of the synthetic desk.

Use the same HOME and ROOT as BANDSTAND. Start after the prior comparison for this seed. The optional pack test only rebuilds the second-cycle writer without generating answers or writing a package. Use opening and early for the 640 exam and its reverse, returning and late for the 2,560 exam and its reverse. Finish PILOTHOUSE and both REPERTORY evaluations before the final combination.

    python -I -B proscenium_cases.py
    python -I -B proscenium_pack.py HOME ROOT test 1
    python -I -B proscenium_pack.py HOME ROOT pack 1
    python -I -B proscenium_run.py HOME ROOT opening 1
    python -I -B proscenium_run.py HOME ROOT early 1
    python -I -B proscenium_run.py HOME ROOT returning 1
    python -I -B proscenium_run.py HOME ROOT late 1
    python -I -B frontrow_run.py HOME ROOT check 1
    python -I -B frontrow_run.py HOME ROOT exam 1
    python -I -B frontrow_run.py HOME ROOT repeat 1
    python -I -B proscenium_mask.py HOME 1
    python -I -B proscenium_report.py HOME
    python -I -B frontrow_report.py HOME
    python -I -B proscenium_counts.py
    python -I -B frontrow_counts.py

Record the card hash and new independent readings between masking and reporting, using the five DRESSCIRCLE checks. Keep the same rating for the same role, task and text. The final optical test requires exactly the same output and state as its language control. Any different text is a transmission failure even when otherwise readable. All checkpoint and text paths stay outside the research tree. Repeat for the other two independent starts when available.

### Optional reduction in repeated source checks

The original first run uses `proscenium_run.py`. Future single-process workers can use `python -I -B scene_inventory.py HOME ROOT bench 1` as a timing and integrity check. Replace `bench` with one of the four execution phases and supply its seed for an ordinary traversal. The wrapper calls the same exam. It computes ten repeatedly used source subtrees once **within each call** to the inventory, discards them at return and verifies the ordinary source inventory before and after the traversal. All reads of state, proposals, snapshots, private records and earlier trials stay unchanged. Keep an independent unwrapped check when comparing. Run `python -I -B test_scene_inventory.py` for cache lifetime, source changes and exception tests.

One local timing sample during other jobs took 17.9781 seconds for the first ordinary inventory and 0.8779 seconds for the first grouped inventory. Two grouped inventories took 1.9602 seconds total. Both matched the original and a final full check. This measures repeated source hashing only. The original costs and time caps still apply.
