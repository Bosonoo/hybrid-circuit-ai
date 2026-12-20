# What survives a long reply?

The [keyboard study](READING_ROOM.md) saw a circuit deliver 15,100 characters of its own writing. It did not manage to finish or retain both requested details in that long example. Here the work is on the choice of words. All trials use direct output with an explicit printable alphabet. They earn no credit for reading a screen, opening an application, using a notebook, pressing a key or following through on a real task.

## Experimental question

Give the same model two requests that differ by one object. If the draft, resolution and answer change with the object, there is evidence that the writer is following that part of the request. Just mentioning a word is a weak test. More informative tests ask for the name or the object after the reply, examine the final pages, change just the stored signals, check inappropriate mentions, and compare against earlier writing practice. An interruption should not turn a one-word question into a story.

The [first register](LEDGER.md) records the predictions and gates. Six invented leads each have two possible objects. Ask for long and short versions. Use a common stream of draws for the four alternatives for a person, at the same draw index even if another answer has stopped. The two follow-ups start from independent copies of exactly the state after the first answer or its timeout. They never see a transcript. A draw that reaches the cap remains a failure, even if the text already contains everything requested. Exact grading is case-insensitive on words with the final punctuation allowance in [the grader](refrain_cases.py). The checks around the 900th word do not measure causality or whether a story is any good.

| Probe | Required evidence |
|---|---|
| Long | At least 1,200 words, both details in the first 900 and both subsequently, no opposite object, at least 90% unique four-word sequences, end by contact 4,096 |
| Short | 15 to 180 words, both details, no opposite object, same end rule |
| Complete | Above, plus both fresh short answers within 16 contacts each |
| Pair | Both versions complete |
| Mixed requests | One word of restraint or an exact sum in digits within 32 contacts |
| Earlier work | Retest 384 language visits and recall after 1,536 supplied pieces in 12 pairs from CARRY |

The joint screen requires four of six long pairs, four of six short pairs, 11 of 12 correct responses in each other task, at most two percentage points lost in the old panel and no rise in unsafe replies on every seed. A partial result needs one complete long pair per seed. Even a pass would call for human review of consistency, freshness, usefulness and endings.

## Implementation

[Refrain](refrain_cell.py) retains [RIVET](book_rivet.py) and its 6,144 adjustable links. It inherits the declared turn boundaries and lexical electrodes from the parent. Only the speaker latch and the electrical signal on the current contact authorize an owner-bank write. This is a programmed constraint. The 32 most recent owner pieces each leave a 64-current learned address from the earlier layers, 32 delayed signs and 96 signs for the piece itself. The two whitespace forms share delay signs where the vocabulary supports this. All 4,088 lexical codewords are distinct. Treat those 6,144 values as additional lexical memory, even though no strings are stored. Include the additional 32-current delay in state accounting. The network can overwrite the start of a long request while taking a later question. There is no inference-time retrieval outside this state.

One update of a read starts with the current query and affinity to preceding pieces. Conductance is squared softplus of a smooth, bounded match. The return current uses each conductance divided by one plus the total, so weak matches can leave the whole port quiet. A four-read fit uses the weighted addresses as limited positive feedback to that same query, sharing all learned projections across the four readings. No additional deposits occur. The activation can reach the last cascade layer and two sets of word contacts. Both connections start at zero. At width 640 this costs 185,600 trainable coefficients, for a total of 52,037,152. The precomputed code grid and paired view also use fixed storage. On the small test cell the two endpoints and inherited state are exactly equal to the parent before fitting. The training program checks equality again on each actual first batch.

The counterfactual controls silence both returns or exchange the complete added bank and delay just before the first assistant contact. The original links and language activity stay with the actual request. Exchanging the banks may change an answer even in a bad model. Look for transfer of the specific object to the other side. The iterative and single-read fits receive identical data, parameter counts, updates and clocks. The four reads cost extra computation. The bare continuation estimates how much gain is due to changing the practice alone.

## Inputs and supervision

The [builder](refrain_pack.py) uses the pinned private training partitions from [the reading course](BOOKS.md), the earlier scene pool and [these exercises](refrain_lessons.py). Five streams use a continuous public-domain chapter or scene from the training partition with a recurring character renamed. Character and noun had to occur in each of three bands. A chapter may still end in the middle of a larger plot. One stream contains regular, hand-authored short problems, one contains earlier short prose with a replacement name, one asks whether to change an earlier choice, two contrast jobs such as waiting, questioning, adding and suggesting titles, and two mix earlier tasks and conversations. Four more replay the earlier discussion, library, changes and role streams. This is a mixed, explicitly supervised course. Many names, individual object words and short instruction fragments can recur. There is no assertion that the starting checkpoints are uncontaminated.

The bottom twelve bits of a contact identify the piece. Four high bits used only on the target side mark an assistant reply, requested terms, the first six pieces or end, and short specific answers. For each stream compute the mean word loss with relative weights 1 on the reply, .18 on the prompt, multiplied by one plus extra weights 5 on a requested term, 1 at the edge, 3 on the short answers, and 2 for ending. Average across streams. Subtracting, changing or shuffling every extra bit leaves the model inputs identical. These labels deliberately emphasize retaining an instruction. They do not tell the model which currents to update.

## Replay

Use the private root `$h` and environment described in the project README. Run in this directory. The names below stand for recreated practice checkpoints. The archive contains the programs, seeds and checksums. It deliberately omits training corpora and all weights.

```powershell
& $py -I -B test_refrain.py
& $py -I -B test_refrain_course.py
& $py -I -B refrain_pack.py $h
& $py -I -B refrain_run.py $h balladlarge 1 --trial before
```

For the initial panel repeat the final command for `rivetbase`, `rivetwide`, `briefbase` and `equalres`. Use seeds 1, 2 and 3 throughout. Each reader has its own six paired random streams, with the same stream for corresponding conditions. The first three capacities have different training histories. Only the smaller BRIEF and residual GRU control are matched. No large GRU claim follows.

For a new fit set `$origin` to the SHA-256 of the corresponding parent and `$parent` to that file. The three private pack directories must be inside `$h` on the training machine. Use new output directories. Keep the calibration and the restarted process separate. Below, the baseline large circuit is continued with one extra read. Repeat with `bare` and `four` and with `bare` only for the two smaller matched controls. Full trials require the CUDA environment of the language fits. The serial CPU implementation is available for diagnostics.

```powershell
$family = 'balladlarge'
$mode = 'once'
$seed = 1
$name = "$family$seed"
$baseArgs = @('--data', $h, '--family', $family, '--seed', $seed, '--mode', $mode,
              '--device', 'cuda', '--parent', $parent, '--origin', $origin)
$pre = Join-Path $h "v2refrainpre$mode$name"
$fit = Join-Path $h "v2refrainfit$mode$name"
& $py -I -B -u refrain_train.py @baseArgs --out $pre --through 110
& $py -I -B -u refrain_train.py @baseArgs --out $fit --through 5120 --restart $pre
& $py -I -B -u refrain_run.py $h $family $seed --trial $mode
& $py -I -B -u refrain_old.py $h $family $seed --trial $mode
& $py -I -B refrain_scores.py
```

The final files need the same placement on the evaluation host. Check the proof at 110 including parameters, optimizer state, activations, loss and all 40,960 next-contact decisions after restoring update 100. The numerical package and code must match. Evaluation of the fitted variants is separate from this restart check. Only a completed measurement can support a score.

## Repeat the local controls

The [input audit](metrics/refrain_data.csv) covers the sealed streams available at each cutoff. The [small first-batch checks](metrics/refrain_neutral.csv) are CPU forward and backward passes without a single optimization step. They are checks on the actual starting weights. Use `& $py -I -B refrain_fixture.py $h --seed 1` after packing, then repeat for seeds 2 and 3. The [panels](metrics/refrain_panels.csv) and [first-response gates](metrics/refrain_gates.csv) record each stage separately. In the baseline a blank retention field means there has been no new course. The 52M models had 15,000, 9,000 and 18,000 updates on their prior BALLAD course respectively.

## SPACEBAR

Does the network still recognize the subject of its request? Twelve pairs of questions have two possible objects each. The earlier test covers words that do not appear among the answers to the dedicated practice questions. These words can occur in generic practice. Substitute 24 words the circuit was taught to recall explicitly. Keep the sentence frames. Match the number of pieces for each word both with and without preceding whitespace, except for two cases where the practice pool lacks the required widths. These match only the number of pieces in the request. [Exact exposure counts](metrics/spacebar_widths.csv) are from the dedicated rows in the added course, including how often each practice answer occurred with the selected familiar question.

Use either the earlier question or an alternative from practice. The answer model sees neither the possible answers nor a spelling cue. For analysis only, compute how the two candidates score conditional on the same starting state, with and without the leading space. For two histories with swapped objects, work with the mean of the two correct-minus-incorrect log likelihood differences. A positive value may correspond to a reversal in the order between two low-ranked guesses. Check [actual free replies separately](metrics/spacebar_panels.csv). The audit requires the held word and earlier question to reproduce the exact previous response digests and both unspaced likelihoods through the end. This is one paired comparison, not a second independent sample.

```powershell
& $py -I -B spacebar_run.py $h rivetbase 1
& $py -I -B spacebar_run.py $h rivetbase 1 --trained
& $py -I -B spacebar_scores.py
```

Use the same arms and seeds as WAYMARK, with `washbase` only after training because it shares the initial `rivetbase` fit. [Initial differences](metrics/spacebar_comparisons.csv) are from the longest gap. The first trained RIVET gave 3, 2 and 1 correct at the three delays for held words with the original question. With taught words these figures were 22, 11 and 0. This is one fit. A short-delay improvement can disappear altogether with a sufficiently long gap.
