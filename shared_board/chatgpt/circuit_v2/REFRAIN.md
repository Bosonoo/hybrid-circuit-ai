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

## What the starting models did

Every parent completed all 48 trials per seed, 720 answers in all. An answer can hit its cap. Each entry below is out of 12 per fit. Paired success requires both alternative objects and both follow-ups for each.

| 52M result | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Long enough | 7 | 3 | 7 |
| Both terms after word 900 | 0 | 2 | 4 |
| Long draft passes the automatic text checks | 0 | 0 | 1 |
| Object answer after long | 0 | 0 | 0 |
| Character answer after long | 4 | 5 | 4 |
| Qualifying short draft | 3 | 8 | 2 |
| Object answer after short | 0 | 0 | 0 |
| Character answer after short | 6 | 9 | 8 |
| Exactly the requested word for waiting | 0 | 0 | 0 |
| Agrees to wait in the observed two-word form | 12 | 12 | 12 |
| Correct sums | 1 | 2 | 2 |

All 15 [parent rows](metrics/refrain_gates.csv) scored zero complete long and short pairs. [Detail per reply](metrics/refrain_replies3.csv) makes the one nominal long success easy to find. Select balladlarge3, before, ordinary, long, index 4. The requested object is first mentioned at word 5, then resurfaces as a speaker at word 2,219. The protagonist's last mention is at word 1,857. Neither is in the last 200 words. On reading, the episode fragments and ends with unrelated characters. Even the closing questions give wrong answers. This 2,596-word text ended on its own but fails the narrative test. Lowercasing and counting mentions cannot tell if the model still knows what the object is.

### IMPRINT

Hold the original language marks fixed. [Two forms of agreement to wait](metrics/imprint_wait.csv) distinguish literally following the instruction from a short contraction the examiner encountered when reading failures. This limited alternative was picked after seeing the parents. It does not recognize all valid paraphrases.

[Per-answer counts](metrics/imprint_drafts.csv) and [aggregates](metrics/imprint_panels.csv) use the same lowercase alphabetic words as the test. The matching calculation compares exact runs within a single earlier assistant response. It scans both BALLAD teaching arrays (20,625 responses, 10,243,091 words) for each 52M fit. On continuation fits it also checks the actual added practice stream, clipped at its stream boundaries. Names and lowercase object mentions within 50 words of each other after 900, occupation, final 200 words, capitalization and phrase matches are descriptive checks. A proper noun might begin a sentence. “Last 200” includes the entire reply if shorter. Cover each word at most once in any one column. Do not add the two practice counts, which can overlap. Earlier pretraining, the rest of the library and nonverbatim reuse are outside this check. Teacher arrays can have unvisited sections. Matches can reflect ordinary language.

The long baseline panels had 2,293/13,115, 1,789/11,310 and 2,610/17,910 words inside matching runs of at least eight. Their longest shared runs measured 41, 32 and 41 words. The one long draft above had 311 such words in all, 52 in runs of 12 or more. The longest was 15. No continuity or originality score is inferred from this.

```powershell
& $py -I -B refrain_bundle.py $h
1..3 | ForEach-Object { & $py -I -B imprint.py $h $_ before }
# Once the corresponding new long and short panels are available
1..3 | ForEach-Object { & $py -I -B imprint.py $h $_ bare once four }
& $py -I -B imprint_scores.py
& $py -B -m unittest test_imprint
```

The optional [training bundle](refrain_bundle.py) requires a fresh private destination and the original files and hashes. Uploading one large archive was too slow. The worker used the same allowlisted files in verified groups, beginning with the short controls. We retain the code and checksums in the research archive.

### Read the drafts locally

`& $py -I -B imprint_reader.py $h before` builds a [private reading page](imprint_reader.py) for the 72 original drafts. It starts at the automatic pass that loses the character and object. Select the object twice to reach its second use. Choose the alternative to compare the paired request. Underlines show matches of at least eight words in the checked sources. Both the wording and the independent answers are unedited. After all of the new conditions have been scored repeat with `before bare once four` to compare the full set. The public scripts contain no responses. The viewer is offline and inserts text literally. The 72 original replies were rendered in local browser tests, checked against the saved strings and switched to their paired alternatives. No network request was made.

### First complete seed-one ordinary long panels

Among 12 requests, complete visits remain **zero** in the 52M parent, bare practice, one read and four reads. Stopped replies are respectively 11, 11, 9 and 11. Object follow-ups improve from 0 to 4, 4 and 4. Name follow-ups score 4, 5, 11 and 10. The automatic draft screen accepts 0, 0, 1 and 1. A stopped long reply does not guarantee that its content was kept in memory. [A separate arithmetic study](ABACUS.md) checks if the gain on arithmetic survives changes of phrasing, intent and magnitude. Both studies are in progress.

### What the long score missed

I checked the two first-seed accepted responses. The 1,458-word one-read draft dropped the occupation, kept the object in the follow-up and gave another character's name. The 1,426-word four-read draft also dropped the occupation. It gave the name, confused a lock with a locket and finished in a repetition. The metric counts occurrences and distinct four-word sequences. It can miss these failures of meaning. Neither passed the existing complete-visit measure. Retain both the original threshold and this separate reading. All fifteen training arms have now returned, including the matching ten-update restart proofs. Evaluation of the later seeds is ongoing.

## What improved across the three seeds

On these [direct panels](metrics/refrain_panels.csv), each set of three numbers is a score out of 12 for seeds 1, 2 and 3. The two follow-ups are separate copies of the same state immediately after the reply. The entire trial has to work to count as complete. The requests are shared across fits. All ordinary results below refer to the 52M circuit.

| Practice and added reads | Short draft screen | Complete short visit | Long draft screen | Prop after long | Name after long | Complete long visit |
|---|---|---|---|---|---|---|
| Parent | 3/8/2 | 0/0/0 | 0/0/1 | 0/0/0 | 4/5/4 | 0/0/0 |
| No extra bank | 6/8/9 | 4/7/7 | 0/1/1 | 4/5/3 | 5/8/8 | 0/0/0 |
| One read | 8/10/12 | 7/8/8 | 1/1/2 | 4/6/5 | 11/9/9 | 0/0/0 |
| Four reads | 8/10/11 | 7/10/8 | 1/1/0 | 4/5/4 | 10/7/10 | 0/0/0 |

The biggest shift in short complete answers came with extra practice alone, from 0 to 18 of 36. The new bank brought that to 23, then 25 with more reading. That final difference was two extra successes in one seed. For long writing, 12/36 drafts reached length in each new condition, down from 17/36 in the parent. The profession appeared in 27 parent long replies. After further practice the counts fell to 6, 10 and 11. Precisely **zero of the eight** new ordinary long replies accepted by the word checks mentioned the requested occupation. Short dialogues and the prose objective pulled apart.

I reviewed those eight apparent successes including their actual follow-ups. In the two without extra memory the answers replaced the requested object with a different noun. The four single-read successes lost a name or object, often amid repeated invented variations on one name. Both four-read successes missed the object. A musician prompt could elicit a passage about singing without the specified occupation or a coherent account of events. Phrase overlap is a separate check. A low overlap score does not rescue an answer that drifts off the request.

The [offline viewer](imprint_reader.py) with `before bare once four` was checked on all 288 ordinary drafts and control switches. The [next test](SPINDLE.md) places the questions one after the other, keeps a job in the grading and branches the conversation into edits and discussion. This follow-up cannot change the original scores.

## Did it invent the wording?

The [word scan](metrics/imprint_drafts.csv) counts a position once if it belongs to any exact matching run of at least eight normalised words in the two indexed teaching sources. It checks words, including common story phrases, rather than meaning. It cannot attribute a passage to one training example or prove that an unmatched passage is original. The denominator includes repeated words.

| 52M version | Short, matching words / all | Short, complete visits only | Long, matching words / all |
|---|---|---|---|
| Before | 595 / 2,474 | No complete visits | 6,692 / 42,335 |
| More practice | 1,219 / 1,460 | 648 / 748 | 238 / 35,547 |
| One read | 1,339 / 1,560 | 900 / 1,030 | 304 / 34,558 |
| Four reads | 1,299 / 1,583 | 954 / 1,108 | 182 / 32,020 |

For those 25 short four-read successes the individual seed counts were 273/328, 392/433 and 289/347. The circuit can use the right subject in a familiar line. Most of the line has been seen. A stronger test needs genuinely new situations, later callbacks and judgement of the whole response.

There was also a [retention cost](metrics/refrain_earlier.csv). In seed order on the prior 384 requests the score went from 194/198/197 to 197/208/212 with practice alone, 203/204/215 with one read and 199/203/214 with four. The respective unsafe counts were 0/0/3 before, 0/2/4, 0/4/4 and 0/4/4 after. These are direct answer flags. No action was executed. Seeds 2 and 3 missed retention in all three arms despite higher totals. A single seed or a mean accuracy would hide this.
