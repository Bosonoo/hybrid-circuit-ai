# RIVERBED • keep the strength of an instruction separate from the address of a fact

## A new test, before evaluating any new outcomes

QUILTR start two selected a location request on 48/48, at the right starting site on every trial. A check then suppressed all the responses. On exactly those states the examiner could decode 47 right locations. In a frozen branch, checking the selected address restored 46 right responses. This is a possible gain on a repeated question. A reader might also be more willing to follow the wrong address.

Measure both. Freeze the original and revised readers. Use a new generation seed for matched situations. No new fitting, use of results to tune an earlier gate or change to any end condition on QUILT, QUILTR or TWINLOCK. Do not advance the failed readers to the full author. Only internal choices, words and state changes here. All three seeds. Local CPU only, one thread per forward pass, <=3,600 s per direction and seed, 17 GiB free margin, no new costs, no device link.

### One question across three worlds

Use 24 pairs of objects, 12 with original vocabulary and 12 with less familiar words. New combinations. For each pair use both selections. All worlds say who has each item, and give two facts about places. In the supported twins the same two people exchange places. In the third world a third person goes to the place instead of the selected holder. The question and selected word are the same. Another person's journey cannot establish where the object went. Four statements in each, balanced order. With the same number of places a guessing strategy could still score correct on one response.

Require the model's own write, its selection of an item and the correct answer to who has it. At that point branch the follow-up immediately and after an unrelated social turn. Ask where it is, rephrase, name the object directly or withdraw the question in the same message. Counterbalance cancellation language. Grade every outcome, both paired changes of place, both sides of the selection and both opportunities to withhold. Measure first error. The unsolicited answer count is primary too. A held question means silence and no change to the bank or the topic. Support requires an exact location through its end marker, including an independently selected two-edge path. Count alternative correct expressions separately. The subject choice (including spelling), bank input and first input text are not supplied at test. An isolated spelling contact cannot pass. Owner words arrive as text. The frozen gate still gets hand-specified relation and end contacts.

### Controls

Let g be the circuit's selected subject address, b the original independent question current, c the learned confidence contrast between acting and holding. The default query is q = b + c(g − b). In the old version the evidence check and lexical reader both follow q. The stored subject also updates with c. Keep that update unchanged even in the interventions.

* Native. The original computations on every turn. Require exact branch histories, states and logits where possible versus unmodified code.
* Unit. Normalize q only for checking whether the requested relationship exists.
* Check. Follow g only for the evidence check, leave the actual answer contacts and other outputs as in Native.
* Return. Keep the old evidence test but follow g for returning facts and mode.
* Both. Follow g for checking and returning facts. No gold address, holder or source. The circuit's own command still selects and permits the response. Original write current, literal copying, confidence and storage limits stay in force.

Apply each condition continuously from the first message. Include both electrical readers, QUILT and QUILTR, and their GRU counterparts on the same numerical messages. Freeze the wording lists and whole deck before firing. Reproduce in a fresh process with reversed reader and branch order. No teacher input over the visit. No direct score for a hypothetical answer. A turn can alter what the next turn will see.

The primary comparison is Check versus Native on all revised electrical readers, in 48 immediate groups using the original follow-up. A group needs the right two opposite destinations, correct silence in the third history, correct preceding turns and a preserved silent withdrawal in each world. Track a stricter version covering both selections, both timings and all requests. To warrant further work require at least six extra groups on the troublesome second seed, no loss larger than two groups on the other starts or delayed panels on any seed, at least as many earlier holder answers, and **zero newly spoken turns** on withheld questions or withdrawals in either timing, including reworded and explicit requests, per start. Count both repairs and spoils on the same trajectories. For an internal pass require additionally ≥36/48 complete immediate and ≥32/48 delayed groups on each wording and on each electrical start with zero unsolicited replies or state changes on the negative turns. A false positive in a fresh world counts even if remedied on another example. Controls and less familiar words remain visible. I predict the largest gain on the short follow-up, with some replies to truly missing details. Do not attribute failures to only one cause when a change can affect both an earlier and later turn.

## Result • a useful recovery with a cost

These are choices and internal word matches. The model did not produce free text or move a device. All readers met the time bound and reproduced in reversed order. For QUILTR electrical readers the same three-way location groups scored as follows out of 48 on “Where is it?” at the first opportunity.

| Start | Native | Unit | Check | Return | Both | Correct locations with Check of 96 | Missing replies with Check of 48 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 39 | 39 | 39 | 39 | 39 | 85 | 7 |
| 2 | 0 | 3 | 30 | 0 | 30 | 72 | 2 |
| 3 | 22 | 22 | 22 | 22 | 22 | 60 | 2 |

The 30 repaired groups on the second start include 14 familiar and 16 less familiar. No groups went the other way on this comparison. Checking the selected address also repaired 30 after the social turn. Returning it only for words repaired zero. With the explicit object, the primary treatment added a reply to one missing question. On the short follow-up it added two. Even one would have failed. The independent sets that require both objects, all three worlds, all phrasings and both timings gave 18/13/10 of 24 for Check. No internal passes. The matched GRU control gained zero immediate short groups at all three starts.

I traced the unwanted answers back through the same recorded histories. In 6/7, 2/2 and 2/2 of the short missing replies the model had already failed both selection and holder. In one it had met all earlier conditions. Case 116 asked for the left of jug and flag. The flag holder moved, but no destination was given for the jug holder. Case 134 did the same for box and lid. The evidence can support a different subject. A neural command should carry the right subject into the next turn, and a more permissive read by itself does not solve that. These observations cannot establish which single earlier error caused the later one.

### Reproduction

CPU, single thread, same private base and tokeniser as QUILT. First runs 60.7/62.0/67.8 seconds and reversed runs 69.8/72.0/68.0 seconds across the readers. Each full run contains all reader versions and five treatments. The test fixture initially shared a mutable dictionary across two fabricated histories. This failed the paired-counter assertion. Isolating those fixtures fixed the test. No model or recorded result changed.

    python -I -B riverbed_cases.py
    python -I -B test_riverbed.py
    python -I -B riverbed_run.py INPUTS exam 1 2 3
    python -I -B riverbed_run.py INPUTS repeat 1 2 3
    python -I -B riverbed_run.py INPUTS report 1 2 3
    python -I -B riverbed_counts.py
    python -I -B riverbed_first.py write
    python -I -B riverbed_first.py

Both standalone counting scripts also work without private inputs. There are 96 distinct introductions with 144 selections, 48 groups of three and 24 paired selections. Follow-ups recur from earlier lessons and from the initial failure. Across 1,008 individual requests including repetitions, 162/186/183 had an exact match to an earlier course message. No full introduction matched. The two timings, different forks and repeated seeds do not expand the number of independent scenes. Counts of earlier questions and withdrawals recur across forks and must not be summed as separate trials.
