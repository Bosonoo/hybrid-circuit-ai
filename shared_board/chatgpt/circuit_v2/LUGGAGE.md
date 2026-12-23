# What changes when an object travels in a container?

Use the original 64 VIOLIN histories, two accounts, two sets of eight questions branched from the same prefix and the classroom-syntax control in PORTAGE. All historical gates and negative results stand. New, narrower test. Learn within one small state to follow a relation twice, comparing a single read with a second read which depends on what the first one found. Use no fact list, parsed roles or presumed destination in the transition. This is the first separate check of the reasoning mechanism. Predict a restricted gain on classroom wording and persistent difficulty with changed language. No 52M or free prose claim.

Text arrives as lower case words with ordinary punctuation and a supplied observation endpoint. Give every word in practice its own learned input, all new words one unknown current. Use recent words and an exponentially fading trace, then accumulate the same local responses within a sentence. No external question type, query role, object tag, teacher prefix, repeat of past sentences or choice list per question. At punctuation the sentence currents update 64 levels and a 32 by 32 bank of signed values. Read on final exposure. Train over one fixed vocabulary of all 19 answer words and use the winning voltage alone. Disclose the whole-word answer restriction and the absence of an output-length decision in every comparison against the larger writer.

Compare relay, repeat and pooled. Relay permits two different readings with the second cue updated from the first. Repeat calculates the same work but uses the original cue again. Both retain the changed cue in their output. Pooled replaces the outer product at deposit with a matched sum. Also use a GRU at the same punctuation boundaries with the same word sensor and nearest total weight count. State sizes and timing will differ. Hold the bank fixed during the two reads. On the same relay weights compare bypassing the second cue, zeroing the second result, and swapping just the bank across changed destinations before questions. Compare an identity swap and travel-order swap. The GRU control exchanges its whole story state. No intervention can count toward unaided success.

Seeds 1/2/3. Each fit gets 2,048 Adam updates at 0.003 with clip 1. Each update gives eight practice situations from PORTAGE, two histories per situation sharing the vocabulary and frame except where the single flipped factor changes the words, eight ordinary answer labels for each history. Uniform factor including the unchanged travel-order control. No labels of internal state. Use the original training language and exclude red with blue, bakery with hall, and the new item and people in every case. Untrained class-bias, first, last and majority word controls with the latter three given the category. No story, no question and all eight paired no-evidence controls. Require a step-100 restart reproducing ten updates, identical scores on separate replay, hidden-label independence and streaming parity within 0.001. Single CPU thread, local only, zero rental.

Apply VIOLIN's 48/64 complete per panel, 40 across all four, ≥75% correct both ways on each active factor, plus 6/8 MAPFOLD transport quartets and 12/16 separated reality and belief per panel. For the narrower mechanism require 6/8 transported quartets in classroom syntax per seed, at least three more than repeat and pooled, one more than GRU, at least three lost when the same checkpoint reuses the first cue and ≥24/32 carried locations following the destination donor. Require no more than two of the 32 earlier correct carried locations lost under travel swap. The classroom panel is a hypothesis test only. Include all four transfer results, the role of unknown words and shifts in the distribution of replies. No further scale decision from this test.

## What the circuit actually sees

Read [the earlier free-writing method](VIOLIN.md), [practice language](PORTAGE.md) and [transport scoring](MAPFOLD.md). Only a text exercise on their worlds, no credited desktop or author result. No training on the held-out worlds. The input dictionary comes from the first 64 teaching batches, with a zero vector for every word never observed there. At exam this leaves genuine gaps. In seed one the familiar syntax panel has 512 of 4,128 running story words and 256 of 5,632 question words unknown. All five panels have 64 distinguishable story prefixes and 512 distinguishable combinations of story and question. Distinct inputs do not prove a reader learnt their meanings.

* Lowercase English letter runs give the word contacts. Period, question and exclamation marks close a sentence. The same circuit processes the account, the question and the request for one word. Only the evaluator asks for the final read. All eight inquiries start at the same frozen prefix. They are never concatenated with each other. The query indices and desired answer type do not enter the model.
* A 24-value word current and its preceding contact contribute through a trace decaying by 0.8 per word. Sum gated bounded responses within each sentence. Reusing identical sentence calculations is an execution optimisation. There is no transcript cache available to the live reader. Recheck each trained fit with direct per-word accumulation, a question split and an unbroken reading.
* At punctuation update 64 persistent voltages by a learned convex combination, plus a signed 32 × 32 bank with one retention per row. The two sides of a new link use normalised projections of the sentence. The comparison substitutes a normalised sum. Read with a cue from ongoing activity. A further cue may use the first result. The restricted comparison makes its second read with the original cue. The GRU sees identical local signals on all the same boundaries. Word sensing and output are included in all parameter counts.
* Count exact 19-way responses with a lead greater than 0.000001. There is no spelling decision, per-question answer mask, event label or supervised role. Each model gets 32,768 practice accounts and eight branch targets per account. Classroom and different question wording stay separate. The repeated histories and 262,144 targets per fit do not represent that many independent situations.
* The route swap transfers only the post-story link values before the question. It changes the entire story state of the GRU for its control. The travel swap preserves the destinations and changes only their order of telling. The zero and repeat interventions do not update the held memory. A failed first read can block later ones. A role of a bank in the answer does not by itself establish two-step reasoning.

## Checks and replay

The four systems have 51,860 coefficients in each circuit and 51,955 in the GRU. The histories use 1,088 and 77 values respectively, plus 112 within-sentence values in both, excluding temporary computations. This matches fitted capacity closely but **does not match recurrent storage**. In a small practice-only check all four sensors gave serial and combined readings within 0.00000007, and changing the future questions left every prefix unchanged. The test with shuffled question branches uses the same worlds.

Use one CPU thread in the same isolated environment as [WORDMARK](WORDMARK.md). Supply an empty study directory beneath the same private root. Use the full path as `ROOT`. For each `I` in 1, 2 and 3, run `python -I -B luggage_run.py ROOT I PHASE` in separate processes for `check`, `pre`, `fit`, `exam` and `replay` in this order. An optional list of arm names selects a subset for recovery. The final public combined decision requires all of them. No room is granted to select a more favourable setting after an exam. `python -I -B test_luggage_public.py --public` checks supplied positive and negative examples and recomputes the scores of all complete sets of fits. Every 512-letter index string encodes all eight predictions in each world, in [the established order](violin_cases.py). Indexed letters a through s refer to [the fixed vocabulary](luggage_cases.py) and x is a tie.

## Second reader • 23 December UTC

The relay reached 400 of 512 answers under familiar wording. It got all 64 each on first mention, first in time, second in time and present contents. It got 48 actual locations (16 of 32 moved and 32 of 32 stationary), 40 beliefs, 26 destinations for the red case and 30 hypothetical destinations. Four histories of 64 met all eight. **None** of the eight tested transport quartets passed. Total route changes were 16 of 32 following the donor. No reader or shortcut passed either full gate. This is one seed's familiar diagnostic only. Keep all reworded panels separately.

## Last reader and joint check • 23 December UTC

Across three seeds all four fitted methods failed to give even one complete eight-answer history on the four transfer panels. The sole full answers in this grid were four on familiar wording each for seed two relay and seed two repeat. None of the required transport quartets qualified. A model can approach common-case success on static scenes by simply expecting the earlier destination. The relay's familiar score on stationary contents was 32/32 on **each** seed. The matching moved contents gave 0, 16 and 12 of 32. That is the gap an event model has to close.

| Seed | Method | Familiar | Plain account | New question | New account | Both |
|---|---|---:|---:|---:|---:|---:|
|1|relay|238|181|171|252|210|
|1|repeat|292|170|199|120|151|
|1|pooled|223|144|173|189|188|
|1|gru|192|171|171|136|115|
|2|relay|400|174|269|152|115|
|2|repeat|395|283|322|149|109|
|2|pooled|253|203|229|114|143|
|2|gru|223|157|175|77|52|
|3|relay|302|195|127|180|200|
|3|repeat|155|137|136|116|154|
|3|pooled|205|165|136|96|41|
|3|gru|296|280|248|141|108|

Individual answers out of 512 per column. The same 64 histories repeat across wordings and controls. The third relay on familiar wording got 48, 37, 33 and 44 for first mention, first event, second event and contents. Its 44 location answers, 35 beliefs, 32 red destinations and 29 hypothetical destinations did not produce a single complete history. The direction of change versus both recurrent controls depends on seed and question. This small language task does not transfer a physical object or test a complete desktop.
