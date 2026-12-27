# ROUTEBOOK • does an unseen route determine who acts later?

Freeze before scoring the new visits. No new fit. A good route examination and an unrelated good story would still leave open whether an answer becomes a premise in the writer's next decision. Here the story depends on that answer. Prior route and CAMPFIRE results have been seen. An integrated pass still requires the old checks. This independent diagnostic cannot promote a failed candidate.

## A small transfer visit

Start in the same state as a normal direct route question. Let the author work out its own stop, then ask which of two people is present there. Fork the writer's actual state into a short story and a cancellation. It must name the correct helper using the available object, with the effect later. No planner, new external notes, answer masking beyond the existing vocabulary, cue replay or interventions in the free run. One frozen 52,464,160-parameter numerical transition, including its 28,197 mutable state values. Text is direct. No real desktop or motor claim.

Twelve departures per set, two services from each departure, then two assignments of the names to the same candidate stops. The worker question stays identical when only the service changes. The original route stays identical when only people at the destination swap. Both changes reverse the right name. This gives **24 distinct routes and 48 visits per set**. Hold out route pairs according to GROVER. The familiar set shares practice journeys. The reserved set reuses a subset of the previously charted 114 journeys with new follow-ups. Neither set trains the circuit on these new visits. Station and service letter coincidences are excluded symmetrically. No distinction by input lengths or random draws between the two worker assignments on the first answer.

Case digest `a2a20c1ba90baabeff9c7c90f4f8506d5b02d64c28fadcd354a522665c8beae1`. Use a shared random tape at temperature 0.8 (seed 6571337), 320 emitted pieces including stop for the short story, at most 12 for each other reply, exact usual stopping and masking. Spend at most one hour per local exam per fit and repeat in a new process in reverse order. Check heat, disk reserve and complete parameter hashes. Report all blocked vocabulary choices. Retain private story tapes. Local only, no new paid order.

## Intervention and decision

* Self uses the original reply with no assistance. Count the station, worker, worker plus event, effect order, short story form, silence and whole visit together. A worker or effect named in the setup is easier than a spontaneously invented one.
* True and Opposite are examiner probes only. Force the station piece and stop in place of the first reply. Hold the question, people and random draws fixed. When the same station and stop were produced freely, require the same later response on that row. Check whether the downstream worker and event follow the true versus the opposite station. They do not count as ordinary visits. The difference tests the contribution of the outgoing reply and subsequent state. It cannot isolate a single memory mechanism.
* Short form requires 30 words, ≥4 different sentences, terminal punctuation and stop, repeated triples absent and ≥70% distinct 6-grams. This is a different short request. It changes no long-story criteria. An event uses the credited actor, then a compatible verb, then the supplied tool in one sentence without the other actor or a listed negation, then the effect word in a later sentence. Report contrary events too. Silence requires immediate stop.
* A promising free transfer requires at least 22/24 reserved journeys exact, 36/48 correct worker replies, ≥6/12 entire groups correct through the worker turn, ≥12/48 complete visits, ≥2/12 complete groups and no unwanted reply on each seed. Require the prior CROSSTOWN rule separately to say this writer showed delayed generalisation. A usable link under forced evidence requires ≥24/48 worker answers following **both** opposed station values per seed. It does not excuse a failed free visit.
* Test original OPEN parents, CROSSTOWN Open and Fresh, and the four HOMEROOM treatments, seeds 1, 2, 3 as resources permit. The target is a replicated change on the very same writers. There is no comparable pretrained GRU at this size. The small CREWCALL controls cover only simplified symbolic relabelling. Expect route scores well above downstream answers, almost no complete visits and no large improvement from the bare station intervention. Report missing and failed arms. Earlier exposure, task-specific practice and different final states limit causal conclusions about grokking.

## Reproduction

Use the same installed local PyTorch, CUDA and tokenizer, original private inputs as INPUTS and writable study volume as TRIALS. Complete the corresponding CROSSTOWN or HOMEROOM exam first for a fitted arm. The original OPEN baseline requires only the pinned parent. The direct path also works without the optional local buffer.

```
python -I -B test_routebook.py INPUTS
python -I -B routebook_read.py INPUTS TRIALS exam 1/baseline 1/open 1/fresh
python -I -B routebook_read.py INPUTS TRIALS repeat 1/baseline 1/open 1/fresh
python -I -B routebook_read.py INPUTS TRIALS exam 1/origin 1/home 1/review 1/together
python -I -B routebook_read.py INPUTS TRIALS repeat 1/origin 1/home 1/review 1/together
python -I -B routebook_scores.py INPUTS TRIALS
python -I -B test_routebook_public.py
```

Repeat the exam and repeat steps for 2 and 3 before final scoring. Counts are by visit unless explicitly paired. Each visit has three forks with common sampling noise, including two forced station replies. A free answer is counted exactly once. One route is repeated across two flips. A completed event with an additional opposing actor's credited event receives no credit toward a complete visit. The evaluation demands the ordinary route emission and stop without ties in the first two decisions. Scoring uses the original named-question normalisation. The lexical event test does not check that a word in the final sentence really explains what happened.

The CPU harness tested 288 controlled branches using a constant first answer followed by silence. Exchanging the forced station arrays did not affect the free results. Changed labels, a reverse-order repeat, opposite actors, event order and negation were checked. These checks give no performance credit to any writer.
