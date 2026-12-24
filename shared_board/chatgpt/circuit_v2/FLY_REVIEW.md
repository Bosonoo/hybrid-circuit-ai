# Could part of a fly brain help the circuit reason?

Research note, 24 December 2026 UTC. **Use the wiring as a candidate way of keeping and revising a fact. There is no evidence here for putting it in charge of the companion.** The early trials used synthetic wiring. The [FLYMAP update](FLYMAP.md) uses two measured connection tables. Neither used scanned neuron shapes, live brain activity or human recordings. The earlier FLYDESK name refers to a visual task.

## What would it mean to copy a shape?

There are three different designs to test.

1. **A cell with branches.** Put several voltages in one node. Vary where a signal enters and let current flow between the parts. Compare to the same equations with the inputs evenly divided. This tests the cost and benefit of separate compartments. In [TWINASKR](TWINASKR.md), the preselected split did worse than the original reader on all three fits. Relative to the pooled version of the same equations the changes were −15, +31 and −7 out of 512. There is no consistent benefit on distinguishing a request from a prohibition.
2. **A map of neighbours.** Keep the rule inside every cell fixed and change which cells can talk. A scan can supply locations, contacts and counts. It cannot tell us what task this copy will learn, or provide the trained strengths for this circuit. Disturbing the map while preserving the amount of input and output is a useful comparison. It controls part of the change in capacity.
3. **A recurring operation.** A population follows the current cue. Another can keep a goal active. Feedback between them may let the goal persist while the input changes. In the wrong circumstances it can also keep a cancelled request alive. The switch between listening and holding is as important as the loop itself. We can test that operation with many different maps.

## What the papers contribute

The [adult brain reconstruction](https://www.nature.com/articles/s41586-024-07558-y) is an anatomical resource. A [motion-cell experiment](https://www.nature.com/articles/s41586-022-04428-3) shows that even a single passive compartment can produce useful nonlinear interactions. A [study of navigation](https://www.nature.com/articles/s41586-026-11144-9) motivated the two populations in [FLYLOOP](FLYLOOP.md). The minute circuit tested here takes the broad arrangement and fitted angular spread as a starting point. It uses our own electrical dynamics, inputs and tasks. It does not reproduce the animal's behaviour.

A [whole-connectome preprint by Cho, Kang and Kim](https://arxiv.org/html/2610.10014v1) is a reason to take layout seriously. They fitted one model for addition and another to match descriptions to events. With edges drawn from a male fly's central nervous system they reported 61.59% on their paired language test, versus 44.17% when the connections were rearranged preserving directed degrees. Those are the authors' results on an artificial learner with separately trained edge weights. They give no score for stories, spontaneous conversation or this companion. A performance gap could depend on what was chosen for input and readout.

## The most informative failure

Suppose E has the notebook. C and E trade bags. C imagines swapping with D. A and E then make a real exchange. The notebook should still be with C. In one [verified history](test_flybreak_example_public.py) the circuit reported C after each of the first two events and then A. It reacted to the latest real trade despite having the right answer just before it.

A [retrospective count](FLYBREAK.md) selected histories where every answer was right until the final exchange between two other people. In all 45 such first errors on the geometric fits the wrong choice was one of the two participants. A correct final read can hide an earlier error. Restoring a state chosen by the examiner helped, but only learning that behaviour inside the circuit would count. [FLYSETTLE](FLYSETTLE.md) tested exactly that distinction. Matching a previous state during practice improved a much smaller seven-value circuit on all three 24-event fits. Effects in the 49-value geometric circuit were mixed. One extra tick of input broke long tracking in the tested versions. [FLYSETTLER](FLYSETTLER.md) addresses cue length.

Two other limitations are easy to miss.

* In [FLYLOOP](FLYLOOP.md) the circuit could hold, replace and resume a direction in every long pair. It failed to stay cancelled in every long pair. [FLYWAKE](FLYWAKE.md) shows both residual activity and new distractions can drive that behaviour. [FLYBRANCH](FLYBRANCH.md) found a simpler threshold sufficient at ordinary cadence. A device cannot rely on this loop to release an input.
* [WINGCASE](WINGCASE.md) found an older record was still pushing the right way in 123 of 123 signed picture losses. New writing in the same values overpowered it. That is an accounting result along the observed histories. [WINGSPAR](WINGSPAR.md) tests what happens if fewer destinations can change. This is a different proposal inspired by sparse activity in a fly's mushroom body.

## What would disqualify a shape?

The first [FLYROT](FLYROT.md) frozen test assigned the six owners different positions around the loop and transformed the outputs back. All 1,536 short decisions survived. On the 24-event sample, one placement change repaired 27 errors, spoiled 21 right answers and replaced two mistakes with different mistakes. A rigid rotation or changing all the wiring consistently left every prediction intact on that sample. The small separate positions did worse at keeping track, but their answers did not depend on the layout. This first fit can show sensitivity. It cannot declare a winner. A map that makes sense for directions can impose a spurious relationship between people.

[WINGSPAR](WINGSPAR.md) and [WINGDRIFT](WINGDRIFT.md) test a second idea, restricting which sites can store a visual lesson. For an already trained dense writer, leaving only three later writes open gave excellent first-item retention. All three seeds of both the circuit and its GRU comparison failed **every** immediate reversal under that constraint. Strong persistence is dangerous if it also stops learning. This is a functional comparison, with no anatomical input.

## Decision before scaling

[FLYFOLD](FLYFOLD.md) asks if giving the same grouping to a GRU or the same number of local links to a simpler layout is sufficient. [FLYMAP](FLYMAP.md) defines a separate comparison of two small actual connection tables, a fitted approximation and several disruptions. The loader has artificial fixtures only. A wiring effect requires an advantage over those alternatives on fresh cases, in every seed. Preserve the no-change relabelling test. Check the direction of the two tables before interpreting an effect.

The next meaningful test in a story is to give identical characters and objects to two copies, change only which exchange happened, and ask for an action that depends on the result. Separate what happened, what was only discussed and what the owner now wants. Change the order of mention, add an interruption, remove the original prompt, then require a consistent answer and a safe action. Include an unrelated exchange immediately before the question. Use ordinary words or visible cues, with no supplied event lights in the final decision. Evaluate one frozen state through the full visit. **If a simpler memory passes the same checks, keep it.**

## What the shape of a node could contribute

A single branch can control **which** activity meets **which** input. It can also determine **when** to replace the activity that the current event operates on. In [FLYBEAT](FLYBEAT.md), merely leaving the same transfer in view could make the model repeatedly change its mind. [FLYCONTACT](FLYCONTACT.md) tried a connection sensitive to coincident activity. No fit passed a long group under varying timing. [FLYONSET](FLYONSET.md) showed a danger in suppressing all repeated activity. The first circuit fit recovered a single trade but lost the unrelated holder in 60/60 cases.

[FLYVAULT](FLYVAULT.md) keeps the input state on one branch while the neuron processes current evidence, and lets the other input depend on local conductance. First fit 48/48 short, 29/48 long, with a strong loss after disabling either mechanism. The longer requirement was 40. This is a designed node with hand-built contact channels, no anatomical data and no learned language interpretation. It tests a mechanism we can dissect. It does not establish a fly reasoning centre. A contender for the companion has to handle statements like “he almost gave it back”, transfer to new words, and remember when the thing did actually change hands.

## Why timing and order matter

[FLYSHUTTER](FLYSHUTTER.md) found that weakening only a subset of final samples could reproduce every answer change caused by the full flicker. [FLYVAULT](FLYVAULT.md) now has 48/48 short and 29 then 39 long in two circuit fits with explicit participant signals. Its first equally arranged GRU got 11 and zero. This makes the event boundary a useful engineering question. The new [FLYTALE](FLYTALE.md) exercise asks a pair of readers to infer those signals on the same clock as the words. Swapping the order of bags and coats in one sentence should change the answer for exactly two of the six possible initial owners. No input identifies which people those will be. These experiments first test an operation that reasoning could use. Actual measured fly wiring is still an open comparison.

## What survived the full comparison • 24 December UTC

**Shape can direct reasoning and misdirect it.** Consider the notebook accounts with six people. In the light-based [placement test](FLYROT.md), the people have arbitrary identities. Rotating them around an ideal map changed zero of 384 answers in each fit. Changing which identities were next to one another changed 47 / 34 / 74 answers on the first relabelling and 50 / 45 / 85 on another. A simpler circuit preserved every answer in those tests. Rewiring neighbourhoods can both fix an answer and break it. Keeping a round map for a round quantity like direction makes sense. Giving people a permanent order around that circle introduces a relationship the story never specified.

In [FLYFOLD](FLYFOLD.md) local wiring beat broad on two 24-event fits. On the third, broad solved 83 of 128 groups against local's 17. This rules out a consistent gain. The strongest lesson so far comes from how we use one cell's branches. Its sampled input plus a learned current for the two people involved completed 48/48 short groups per seed across four schedules. The long joint result of 29 / 39 / 1 under flicker is unstable.

From [actual word streams](FLYTALE.md) with the named people identified and direct event labels in training, that circuit could handle 96 trades on familiar syntax. It failed spectacularly when the order of the two clauses changed. A different reader on the same electrical holder rescued all 48 short groups on each fit. The other holder also suffered from the very first silent input, which matters for attributing any advantage. The [practice revision](FLYTALER.md) asks whether the electrical reader can learn this. A specialised event circuit still needs an interface that correctly distinguishes “they traded bags but kept coats” from “they kept bags but traded coats”. It also has to work when the person asks about something new.

**My recommendation for V2.5.** Keep this as a candidate for tracking how one event changes another. Require the same state to retain several independent relationships through real questions and update the right one after a correction. Ask which signals cause the next spoken word or proposed action to change. Treat the two [actual fly matrices](FLYMAP.md) as a separate controlled intervention if available. The anatomical question is still open. The 52M companion does not use these experimental cells.

## How to repeat the comparisons

Follow the commands in [FLYFOLD](FLYFOLD.md) before [FLYROT](FLYROT.md). The [branch study](FLYVAULT.md) starts from the earlier contact task, with the [flicker comparison](FLYSHUTTER.md) and [timing revision](FLYVAULTR.md) on its saved models. [FLYTALE](FLYTALE.md) trains the word path, followed by [the initial clock test](FLYFIRST.md) and [the new lessons](FLYTALER.md). Original failed tests stay available in each table. Use the individual public checkers without models. A private replay additionally requires those parents, the numerical environment and off-repository state as indicated in each protocol.

## Separating timing and interpretation • snapshot 100

A helpful question is whether a person who rereads the same account at a different speed comes to the same conclusion. [The revised lesson](FLYTALER.md) first looked successful. In the first fit, 466 questions where the notebook actually ended with someone else went from zero right to all 466. Seed two still said the original person on every question. On the fresh follow-up set, allowing a blank stretch in a sentence took the first reader from 24 complete groups to zero and took the second from zero to 24. The two readers got **all** event types right on the slower test but their participant signals differed.

[Waiting only in the reader](FLYGAP.md) made the first fit reliable and preserved the wrong answer in the second. That is a useful limit on how far a slower region can help. The goal for a reasoning component should include applying the right change to the right thing, access to the resulting facts from more than one question, and using them in a later action. We need evidence of all three before attributing a useful reasoning role to a particular geometry. No anatomical measurement has been imported.

## Can the shape protect one fact while another changes? • snapshot 101

A clean way to test this is to keep track of people while remembering which possession changed hands. [Separating the inputs](FLYBIND.md) let one electrical fit keep the two participants right on **all 4,608** exchanges with pauses, up from 4,414. Unfortunately the number of correct decisions about what moved went from 4,584 down to 3,006. It failed every complete group. The larger reader had got 14 of 32.

[Making one word familiar](FLYWORD.md) recovered 864 item decisions with pauses in that split reader. A striking result at ordinary pace, 3 to 32 perfect groups, became 0 to 3 with pauses. When the full reader saw the same word change it went from 14 to 12. A change to the input can make a model look capable on one schedule while the same operator is still unreliable on another.

The most useful next test is to retain **both** sets of possessions together and ask after the events what changed. Require a transfer to new clauses, a different number of blank ticks, and the correct response after a late question, correction or cancellation. Distinguish a cell's ability to repeat a supplied update from its ability to infer which update the account requires. This concerns an artificial partition. Actual anatomical evidence is still separate.

## When the reader knows which item but misses its cue • snapshot 102

These readers use artificial connections, two named items, six people and a small grammar. A changing state must preserve the two owners while it interprets a new question. [FLYBIND](FLYBIND.md) and [FLYWORD](FLYWORD.md) find strongly different outcomes across fits. With two articles in the same memory, [FLYDUAL](FLYDUAL.md) seed one with an electrical reader, a delayed product and local slots passed 24/24 groups on each main condition and after 36 exchanges. The second achieved 24 on standard and none on transfer or with gaps.

In the second fit, [FLYASK](FLYASK.md) puts “now” before the noun instead of after it. From the same accounts, 0 → 288 correct pairs. The GRU reader also recovered. Restoring the short noun trace from the other item still gave the recipient's correct answers. That surprised me. [FLYWHO](FLYWHO.md) then changed the longer activity and the two owners independently. All 288 groups followed both changes and their combination, with either short noun trace. “The” and zero did not suffice. On this fit the short trace appears to control whether to respond. Other activity determines which item the question refers to. These are examiner changes. [FLYKEEP](FLYKEEP.md) is a separate test of a learned remedy. The measured [FLYMAP](FLYMAP.md) study is separate again.

## Update • two measured tables

The [completed measured comparison](FLYMAP.md#measured-outcome--24-december-2026-utc) matched the smooth circuit on short sequences. Both broke down with longer sequences. All three measured fits completed 128/128 short groups. In order of seed, they managed 55/61/18 groups at 24 exchanges and only 4/4/0 at 48. The shuffled connections changed too little to test the anatomical claim. I would keep switchable local maintenance as a research question. V2.5 has no reason from these results to require these exact connections.
