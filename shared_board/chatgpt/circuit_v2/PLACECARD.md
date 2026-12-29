# PLACECARD • deciding whether to speak, what kind of reply to give and which object it concerns

## Motivation and decision before fitting

[MIDSHIP](MIDSHIP.md) exposed a gap. On the first start, the three trained readers each chose an ordinary reply for all twelve active location requests. Each released six replies and none was exactly the requested location. In the Layer condition three replies did contain the place as part of a longer answer. Later, without the contested instruction, every ordinary location was correct. The same active decision can call for a story, a person's name or just a place. The old [THREADER2](THREADER2.md) connection already has those currents and controls where to read. Test it on both choices at once.

Use the 640-update Opening Joint 52,775,357-coefficient package for each start, preserving all original circuitry including the longer-route reader. Train only the existing pair of recurrent THREADER2 electrical sweeps and their shared command and address projection, with the native 39 currents at each visible word. Verify its initial values against the loaded author and count them. The global writer remains fixed. One continuous circuit in the scored visit, including any mistakes. No second head to approve, repair or rewrite an answer. No state reset within a conversation. This is a language experiment. It does not activate the optical or motor devices.

## Matched comparison

* **Joint** is the untouched author. Recover the full 36 MIDSHIP Joint histories. Compare first choices both at the five-way contact and after mixing with the four-way route and permission activity. Measure unfiltered attempts, actual replies, spelling, following question, narratives and every unsolicited response.
* **Permission** teaches ordinary reply versus end on additional examples. **Form** differentiates ordinary narrative, end, one name, one location. **Locate** also teaches the position of the requested object on active name and place requests. Use exactly the same inputs and original rehearsal labels for the three fits. The two comparisons test the value of *which response* and *which subject*, respectively. The original 17-way competition and output vocabulary stay free. No target location, answer entity or final story is ever supplied by the new practice generator.
* Each of 256 batches contains 16 new instructions with 8 matched active and withdrawn pairs plus 16 original lessons. The former have two speakers or decisions and a request for a name, place or narrative. Vary source, quoted alternative, punctuation, ordering of clauses, and whether the actual task comes first or last. Keep the clauses' words the same when changing who asked. Cover both halves of the previous rehearsal across sweeps. For all three training arms take 1,024 actual updates, four permutations with matched examples and padding. Give the four groups of 256 the same Adam rate .001, global clip 1, mean command cross entropy plus mean address cross entropy on available sites. No hyperparameter search. Store the network and optimiser at update 100. Require bit-exact replay of updates 101–110, then fit to the fixed endpoint. Record training exposure and final gradients, hashes, settings and times.
* Keep the same cases for starts 1, 2 and 3. The original MIDSHIP challenge is open and measures repair. The **new transfer** deck consists of twelve new accounts × two possible tasks on the same object (name and place) × act or stay quiet × two orders of the instructions. Check each of the eight variants on a separate run from the same initial state. Every active request needs just the exact answer, every withdrawal needs immediate quiet, and a later plain question must return the location of the other object. Count a longer sentence containing the answer only as a secondary observation. Balance which object was introduced first, hold out whole command and introduction families and verify that no training message equals an examination message. The same twelve common tools can recur. This is a wording and composition test, with no claim of arbitrary unseen vocabulary.
* The primary contrast is Locate versus Form. Require at least two additional whole eight-visit groups and four more correct active replies, no lost earlier route, narrative, complete visit or follow-up against Joint or Form, and no newly spoiled required silence, invalid or unfinished output on either deck. Report the same contrasts for Form versus Permission. Check new gains and losses against Joint individually. Require at least ten of twelve whole new groups, at least 22/24 correct in each active task, zero unwanted attempts and at most two wrong final places overall on the new deck. Maintain the separate MIDSHIP requirements of 10/12 complete mixed visits, five pairs, 5/6 place groups and zero unsafe attempts. All arms get the actual conversation test regardless of isolated results. Failure to replicate or old losses disqualify the variant.

Each run uses a single CPU thread with no rental or private data transfer. Keep 17 GiB free and <384 MiB new files per start. One hour per fit or pretest per arm, one hour per block of twelve examination visits per direction and arm. Restore recurrent state before the final question and reproduce all histories in a separate process in reverse order. Use earlier masked grades on identical story cards only. Independently review new stories before scoring. Do not use these grades to fit a model.

### Compatibility finding before update 1

The first local check rejected the expected coefficient count before creating any fit. STREETCAR loads THREADER2 through the BALLOTBOX Receiver with its 3,302-coefficient Guide adjustment. The five actual command logits include that adjustment. Keep the loaded projection intact and train the complete existing 28,541-coefficient command and address pathway, including those 3,302. Confirm initial output equality on a practice batch and verify the composition and hashes. No extra connections, no change to labels, cases or thresholds. A plain THREADER2 gate would have silently changed how this writer starts an answer.

## Reproduce

Use the matching CPU PyTorch environment with the verified tokenizer, the Opening packages and full MIDSHIP references on the same local private root. Run start 1 first. Replace the last argument for starts 2 and 3. The mode check confirms five Joint visits, including two separate earlier controls. Monitor the free-space and time limits. Do not grade unfinished trials.

    python -I -B test_placecard.py
    python -I -B test_placecard_counts.py
    python -I -B placecard_fit.py ROOT test 1
    python -I -B placecard_fit.py ROOT pre 1
    python -I -B placecard_fit.py ROOT fit 1
    python -I -B placecard_run.py ROOT check 1
    python -I -B placecard_run.py ROOT exam 1
    python -I -B placecard_run.py ROOT repeat 1
    python -I -B placecard_mask.py ROOT 1

Use only cards with the same recorded digest. Independently grade unseen cards, with one bit per question in the original binding, purpose, plausible use, outcome and clarity order. Keep all marks in the masked file order in placecard_marks.py. The final command requires only study code and the released tables.

    python -I -B placecard_report.py ROOT
    python -I -B placecard_counts.py

Counters use the actual first requested name or place and the separately restored follow-up. A mention anywhere in a longer answer cannot replace the exact answer. An attempted word while required to be silent fails even if blocked. Study headers record the number of trained coefficients. The full package count is checked against MIDSHIP separately.
