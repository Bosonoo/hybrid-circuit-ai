# HEMSTITCH • trainable control of what gets written

## Narrow experiment before changing any companion

CASTON shows the two-person contacts can handle an exact correction. FARCLAUSE shows the current direct word pairing cannot respond to a distant instruction. Keep BROADLOOM, COMMONROOM, DAMASK and their gates intact. This is a small separately initialised mechanism study during the drive pause. No method change or promotion until the original trained FARCLAUSE conditions and the same-checkpoint tests are evaluated.

Use all three verified 52,464,160-parameter OPEN parent embeddings, fresh local weights and the existing signed contacts, residual update, two-pass read, spelling and three-way output control. Training is factored at the end of each owner message. The question is whether learning a single extra no-write current for each source word can use the rest of the line. Preserve the 64 × 256 association matrix and its time evolution. The existing cold start adjustment of route from memory remains neutral in this screening fit. The full writer and device are excluded from the primary score.

1. **Local**. Source, mean and max over the source's local five-word window of activations, 16 hidden units and one signed current.
2. **Line**. Same coefficients and operations. Only the pooling mask changes, to all words of the current utterance. No access to future input.
3. **GRU control**. Replace the extra current generator with a two-direction, six-unit GRU over the same completed message with padding excluded. The rest is the same. No held state across messages, a comparator only. Record parameter and timing differences.

Start all final extra-current weights and biases at zero. Require bit parity to the unmodified residual mixer on a matched input, then a gradient to the extra internal parameters. No user data or external recordings. For a fast screen use explicit teachers at practice only. Mark the destination position for each written word and the no-write choice elsewhere. Mark the word being asked about, the route to retrieve, stay quiet or let ordinary generation through, and the number of reads on questions. These are substantial extra labels. No parsing of questions, markers, meaning, teaching signals or list of answers at test. Any improvements over DAMASK might reflect supervision. Compare only the three matched fits to judge message scope.

## Cases and cost

At each update sample four two-person accounts with four explicitly supervised connections, four matched pairs of real versus imagined updates, eight questions, two cancellations and two ordinary requests. All traces use the current line only during practice. Randomise the order of facts and the choice of person. Vary the cue placement and amount of intervening material. Use the same draws across arms. Sum the average route, question-word, question-depth and per-line write cross-entropies. Weight positions requiring a real write ten times. Use fresh Adam at 0.003, clip 1, 1,024 updates. Store weights and optimiser at 100. Restart with recomputed practice from the same seeds, verify the next ten updates exactly. No checkpoint selection. A timed 110-update pilot with 25% overhead and two minutes for checks must fit one CPU hour per arm. Maintain at least 17 GiB free and limit active local trial storage to 24 MiB total. No rental. Keep only numerical fit states and short receipts locally. Move the closed study to the trial archive when available.

For each start use 96 pairs of histories per panel. Two people have different objects and go to different places. Ask who carries the first item and its implied location. Change who carries it or where the person is, either actually or hypothetically. Ask who, where and where the second item is, then ask a withdrawn question. Branch an ordinary prompt before the withdrawal. Require correct response mode throughout, the five complete factual spellings with stop and quiet on both statements and on the withdrawal. Read one continuing bank. This is the mixer's route and full-vocabulary spelling proposal, with no writer blending or device output. Check a save and restore between turns, empty-bank, one-read and identical-copy controls.

* **Locality**. Retain FARCLAUSE's 96 two-branch histories per seed and placement, interposing identical untrained filler in different locations. Hold out each complete cue sentence and account. Some syntax and cue words recur.
* **New**. Apply the same task with different values and a different marker family to both placements. All four panels and all labels are generated before fitting. Repeated histories at two placements do not represent independent training examples.

Compare Line with Local on full pairs. Predict a gain of at least 16/96 on each distant familiar panel with a loss of at most three on each near panel. I expect poorer transfer to new cues and no guaranteed lead over the GRU. To take this mechanism forward require at least 80/96 distant familiar pairs, 64/96 distant new pairs, no wrong route on cancellations and at most three newly damaged unaffected answers relative to Local on every distant panel. A check under the full writer including old skills, refusals and ordinary story requests must still follow, even on a pass. Count suppressed valid questions separately. A zero-output condition cannot pass.

### Before the pilot

All 3,072 lesson batches were generated and checked before training. Opening and change sentences for this exam are absent as full practice inputs. The 96 cases in each placement have the same people and wording as the other placement, with position of the cue and filler interchanged. The new panel also changes opening clause order. It is a combined test. New means outside this extra course, not necessarily the parent. The eight main messages contain two quiet statements, five factual questions and one withdrawal. Ordinary is a separate ninth branch. At scoring use the inferred route and the entire spelling proposal for all five answers. Require the ordinary route on that branch as well. Use the same pre-change memory on both histories, without supplying a write label. Match the frozen original and updated state after textbook sham copying and an independent numerical serialization between turns. Check for speech proposals by route on both statements and the withdrawal. No actual key events or claims about raw core silence here.

Local and Line each add 1,569 coefficients. The GRU adds 1,453. The full mixer counts are 14,059 and 13,943 with 276 fixed, respectively. A five-word pooling mask is the direct current control. The adjustment to route based on prior evidence stays zero in this comparison. All three starts agreed exactly with the residual parent for the initial output in each arm. The second practice update sent gradients to the inner projection. A fixture first failed because the name of a mapping type was included in the digest comparing initial parameters. Normalising both containers before comparing gave matching arrays. The fixture also caught ambiguous practice labels when a name appeared twice. Labels now refer to the training clause containing both words. No study fit preceded these fixes.

| Seed | Held deck | Practice stream |
| --- | --- | --- |
| 1 | 48dfe30bfc89008a872a4c9e694231d80e2011e23a3c71230cc340950578f320 | 5eba189e180fc56f3c687dc0b256343565a5d6e43dd394dc9d025938785755a4 |
| 2 | d1a4e008b0e77207e08a87463fd4dda97410a79badb564f3a9ecd987680d8218 | 6ebc2a8da7280e95a1193069561261b40e20a5070eeaf7186a96913d62f71f46 |
| 3 | d25f461d511680164a23ba73a91e50c46dbf73c94192b432569772a8d494f34e | 633269b9c275ac393a1452e22cca9d5b70e25f8a4164a8980b43f6431282e222 |

## Result on the proposed answers

The line-wide read did not qualify in any start. The two people and their belongings were usually encoded correctly before the change. At distance, the important distinction between a suggestion and a real event rarely survived. Only the second start met the predicted gain on familiar distant requests. That same start lost nine near pairs with new values and wording. The third start also mishandled withdrawal and spoiled six previously correct answers about an unaffected item on new distant visits. More access helped on some examples, with no reliable gain over the recurrent control.

| Complete pairs out of 96 | Local 1/2/3 | Line 1/2/3 | GRU 1/2/3 |
| --- | --- | --- | --- |
| Familiar near | 51/68/32 | 54/72/37 | 60/43/30 |
| Familiar far | 0/0/0 | 0/29/0 | 0/36/0 |
| New near | 28/41/44 | 29/32/46 | 28/29/50 |
| New far | 0/0/0 | 0/2/1 | 0/13/0 |

On distant familiar histories, Line changed the exact word-to-word write by more than 1e-7 in 71, 96 and 96 pairs. Its implied destination after a confirmed change was correct on 95, 84 and 96 out of 96. After an imaginary change it was right on only 1, 37 and 0. Responding to the marker alone did not establish correct control. On all 36 panels, reducing to a single read or deleting the memory gave zero complete pairs. These are word and routing proposals from a heavily supervised mixer. The 52M parent supplied the embeddings. No new writer, conversation or device score.

All nine training replays across updates 101–110 matched. All 6,912 examined histories had identical receipts under reversed batch order. Private JSON serialisation sorted dictionary keys. The first grade failed because the digest of the CSV is column-order sensitive. The audit restores the original capture column order, requires equality of every value and recomputes the original digest before running the unchanged grader. No test, score or checkpoint was replaced. The public recount checks row identities and results. Run each line in a fresh isolated CPU process with the original tokenizer available. INPUTS holds the OPEN models and active study receipts.

    python -I -B hemstitch_cases.py
    python -I -B hemstitch.py INPUTS INPUTS check 1 2 3
    python -I -B hemstitch.py INPUTS INPUTS pre 1 2 3
    python -I -B hemstitch.py INPUTS INPUTS fit 1 2 3
    python -I -B hemstitch_read.py INPUTS INPUTS exam 1 2 3
    python -I -B hemstitch_read.py INPUTS INPUTS repeat 1 2 3
    python -I -B hemstitch_audit.py INPUTS
    python -I -B hemstitch_counts.py
