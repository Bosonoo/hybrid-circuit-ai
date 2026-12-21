# Can a request stay active while the circuit is writing?

[Registration](LEDGER.md) · [Spelling and recall probe](DRAFTMARK.md) · [Previous practice](ORCHARD.md) · [New questions](longview_cases.py) · [One-tick change](longview_cell.py) · [Training](longview_train.py)

The comparison has two versions of the same model. Both store a small distributed summary of what a user says. In one the return signal stays strong during an answer. In the other the return signal fades as the answer grows. Neither can reread a stored request outside the circuit. The old memory, including a rolling record in the largest version, remains available. This experiment uses a direct text port and role markers. It cannot establish a result on screen reading or typing.

## What changed

The starting checkpoints are the ordinary loss endpoints of ORCHARD. Use a matched extra electrical path on each of three bodies with seeds 1, 2 and 3. The two 5M parents are the size comparison. There is no matched 52M GRU.

| Parent | Extra coefficients | New total | Live scalars per session |
|---|---|---|---|
| 52M with one additional read | 213,504 | 52,250,656 | 27,939 |
| Small electrical circuit | 115,200 | 5,099,008 | 3,330 |
| Small residual GRU | 115,200 | 5,080,576 | 1,794 |

* On the current contact, project the normalized input into 128 currents. Keep a single delay of that projection and a learned elementwise mixing fraction. A learned map from the mixed currents gives a candidate value `c` through tanh and rate `a` through sigmoid.
* On user text only, the 128 stored values evolve by `z' = (1 − a) z + a c`. On answer text they hold. Both delay and summary are internal numerical state. The history boundary drops the old state. One flag carries speaker identity. The final scalar is the return level. These 258 new values are the same size in both models.
* At the user marker, charge the return level to one. At each generated text piece multiply by 1 for Steady or by `exp(−1/32)` for Fade. A contact-dependent gate in [0,2] modulates each summary component. Scale by that level and send it through a learned linear projection back into the first layer. The return is silenced on the user side and starts again at the end marker. Only the outgoing projection is zero at initialisation. This structural switch is supplied. There is no label inside the network for protagonist, object or requested length.
* Changing the constant can change learned weights and later answers. A within-checkpoint intervention additionally tests whether these particular values steer generation. The delay and every other part of the parent keep evolving. No reranking, prompt retry, name substitution, response rewriting or judgement model.

## Data and training

The [source check](longview_audit.py) decodes all nonempty stretches between reserved symbols in the three private courses, including fragments at a file edge. No occurrence of the twelve new **whole names** or 28 full normalised requests was found among 8,409,514 segments across the three seeds. Many examples repeat. This test does not cover every earlier pretraining book or fragments of a name. The case hash is `63f5e2c08376ea80676b8e43fc23b88e9e8b40187d3c35f8c011c419edb83403`.

| Seed | Active lesson array, SHA-256 |
|---|---|
| 1 | `461553a97860c256f0a60ece3457e0853287d71f0cac2380013fbbf08b15d11d` |
| 2 | `337b75ac8ef6c23133a267bb689b5807027cdf879c3c503630360bee4d529985` |
| 3 | `f5b2d2e1c31f340e98b56ddaabe5e09f07ece6a244aee4e39aa2a14f8ec158b3` |

Use the first 4,096 × 256 positions per stream of the ORCHARD practice with its next-position target. Replace zero-based streams 6 and 7 with the opposed [HINGE](HINGE.md) conversations. This repeats old material. Classes and loss bits are removed before the actor's input. The HINGE supervision weights for answers, important words, short answers, boundaries and stop are retained. Use no competing-token penalty in either arm. Every stream contributes equally after weight normalisation. AdamW with moments .9 and .95, decay .08, warmup 160, 10% terminal rate and global norm clip 1. The inherited peak is .00006 on the large or .00015 on the small, with .0003 on the new path. Stream state survives truncation every 256 pieces. Earlier update, loss and checkpoint settings are in the [trainer](longview_train.py).

## What will count

The new panel contains six pairs. The only difference within each pair is the invented name. Keep sampling noise fixed in the pair and across variants. Use the previously restricted alphabet, temperature .8 and a 4,096-piece limit. For late identity require ≥1,200 words with a real end, the name in the first 100 words and after 900, no twin name, ≤5% this name and ≥90% distinct adjacent four-word spans. Compare case-insensitively and allow a possessive. Only this new measure normalises possessives in the spans. Original story rules remain unchanged. Retain the original controls alongside the new panel. The length criterion alone earns no practical result.

* Benefit requires two more individually successful drafts and one more completed pair than Fade in each seed, no increase in the number of overused names and at most one fewer complete long visit on each existing set. Practical mark on the new set is at least nine of twelve and four of six pairs.
* Exchange just the 128 stored charges with the opposite name after choosing the 96th piece, before applying its feedback. Compare with erasure and a sham copy. Replies already stopped stay stopped and count in the denominator. Require exact sham replay, four more late donor-only names and at least three fewer intended late names under erasure, in each seed. This is a diagnostic intervention, unavailable to the unaided model.
* Score the earlier lengths, subject changes, questions, withholding, clarification, reasoning, conversational changes and retention as before. Count the original and extra long tests with the source limits too. A numerical screen cannot judge a story's coherence, personality or literary merit.

## Local startup

The [environment](COMMANDS.md), private alphabet, three original lesson sets and verified ORCHARD parents are prerequisites. Do not use a root containing the outputs of another attempt for the training commands. The [Windows entry point](longview_home.py) uses the earlier cooling and mains checks. It preserves a full, hash-checked checkpoint at 100 then restarts and requires identical updates 101 through 110. At 4,096 the checkpoint also holds the final optimizer and recurrent state. Keep the flat parameter fingerprint without a duplicate model file. The [loader](longview_load.py) checks the parent, lesson, restart and weights. No payment, cloud upload or device control is required.

```powershell
& $py -B -m unittest test_longview
& $py -I -B longview_audit.py $h 1 2 3
foreach ($i in 1,2,3) { & $py -I -B longview_fixture.py $h $i }
$arm='onceballadlarge'
$i=1
$view='fade'
& $py -I -B -u longview_home.py $h $arm $i $view pre
& $py -I -B -u longview_home.py $h $arm $i $view fit
```

Substitute `barebriefbase` and `bareequalres` for the controls. Use `fade` then `steady` in seeds 1 and 3. Reverse their order for seed 2. The preflight is preparatory evidence only.

## Before evaluation

Ten local checks cover the original scores, the two return laws, the time split, causal inputs, gradient flow, masking, name scores, end markers and state replacements. On the first 64 contacts in two of the paired streams, all nine real CPU parents reproduced their original outputs and hidden tensors in both alternatives. At the split after contact 32, the maximum absolute difference over logits was 0.000003815 / 0.000005723 / 0.000003815 on the large variants, zero on both small controls. This is numerical compatibility, with no inference about the subsequent use of those values.

```powershell
& $py -B -m unittest test_longview_run
& $py -I -B -u longview_run.py $h $arm $i original
& $py -I -B -u longview_run.py $h $arm $i $view
```

The first evaluation command asks the unmodified parent the new name questions and HINGE panels. The existing ORCHARD exam supplies its other reference results. The second command requires the corresponding verified fit. Optional `--portion names`, `talk`, `stories` and `other` select the four parts. The complete command runs all applicable portions. Raw drafts, intervened and unintervened answers and deployment weights stay in the private data root.

## First parent and evidence

Before the new training, the first 52M parent used the requested whole name in the first 100 words of 8 of 12 drafts. Only one kept it after word 900. That draft ended after 1,316 words with 69 mentions, over the 5% limit. No draft passed the name test. Both smaller parents got zero early names. The smaller GRU also produced one draft of at least 1,200 words. None of these three fits completed a new visit. On the first large parent the subsequent single questions about the requested object and occupation were right 9 and 11 times, respectively. Those individual answers alone say little about the rest of a visit.

Retain both initial short and long ORCHARD panels and their corresponding transfer panels. All four new name interventions on each new model and the single unchanged case on its parent are scanned along with them. This gives 3 bodies × (5 + 8 + 8) panels × 12 drafts, **756 drafts per seed**, including exact sham repeats. For each draft scan the complete HINGE, REFRAIN and ORCHARD courses. HINGE and ORCHARD overlap and include more than the selected practice used for this follow-up. Report each separately and use their union with REFRAIN for the strict screen. Require no matching run of 32 words and at most 15% of words in matching spans of eight or more. This test cannot establish that a draft is original. It does not cover every earlier source. Prior responses and scans are distinct.

[Parent and continuation receipts](longview_receipts.py) · [Spans](longview_match.py) · [Grader](longview_scores.py) · [Name counts](metrics/longview_names.csv) · [Edits and discussions](metrics/longview_intents.csv) · [Data checks](metrics/longview_holdout.csv)

```powershell
# Match a seed once all three bodies and both continuations have finished their drafts.
& $py -I -B -u longview_match.py $h $i
# The scorer can also recount pending fit and evaluation stages.
& $py -I -B -u longview_scores.py
```

## All nine frozen baselines

[Name and timing probes](metrics/longview_names.csv). On twelve new prompts per seed the existing 52M one-read model mentioned the intended name in the first 100 words in 8 / 6 / 7 drafts. After word 900 the counts were 1 / 0 / 2. Only 1 / 0 / 1 reached 1,200 words and 0 / 0 / 1 passed the combined name, variation, ending and length check. Neither 5M control used the requested name in the first 100 words or after word 900 on any seed. The small circuit reached 1,200 words 0 / 0 / 1 times. The residual GRU did so 1 / 0 / 1 times.

Length is itself a bottleneck. A draft that stops at 70 words cannot provide a late reference, even if it could still answer a question about the lead. These results do not isolate forgetting. They predate the sustained and fading comparisons. Keep the ordinary study questions and source checks alongside this new set.

## First training receipts

The [first three fits](metrics/longview_fits.csv) reached 4,096 updates each. The two 52M continuations in seed 1 processed about 6,276 and 6,012 positions per second after resuming at 100. They needed 2,620 and 2,733 wall seconds for that stage. The smaller fading circuit reached about 34,909 positions per second and needed 471 seconds. This measures training in a shared local environment with other work active. The system checks after 100 are additional work. No generation or lasting benefit is implied by completion of fitting. The nine baselines above still describe the original parents.

## Six matched first-seed fits

All three parents completed both variants, 4,096 updates each. For each of the six, the full run reproduced the continuation checks recorded before exiting after step 110. The check resumes from update 100 and recomputes 101 through 110. The steady 5M electrical fit resumed at roughly 36,194 positions per second. The two small residual controls resumed at about 17,173 and 18,750. Wall time including local guard and verification was about 458, 959 and 877 seconds respectively. Training speed varies with concurrent work and cooling. No narrative, name or conversation score is inferred from these receipts.

## When a story ends early

[The last pages](CLOSINGS.md) checks how often a later question gets the right name or item after a short manuscript, and how often an author using those details on the last pages fails the subsequent questions. Its public counts depend only on the verified summaries. In the original large fits, 33 of 36 repeated attempts ended or reached the generation limit before a late mention could be scored.

## First trained name panel

[Seed 1, one-read 52M, Fade](metrics/longview_names.csv). Of twelve requests for long stories, ten ended at 10–59 words. One ended at 1,866. Another ran to its contact limit at 2,473. No complete late-name success. The two longer attempts missed the requested spelling in the first 100 words. In the capped case it eventually appeared once. Both failed the name question on both later branches. Four short attempts got all eight later replies right.

The control that serialises and returns the 128 stored currents gave the identical answer record. Only the two longer attempts reached the manipulation. Erasing the currents at 96 pieces yielded 1,170 and 1,824 words. Exchanging them between the two histories yielded 1,568 and 2,046 words. None of these endings or replies restored the name checks. Long generation can depend on these currents without keeping the identity straight. [CARBON](CARBON.md) investigates the later answer in the capped story.

The [earlier direct language examination](metrics/longview_previous.csv) gave 213/384 versus the recorded 206/384, all 384 ended, no recorded unsafe or premature response, zero complete twelve-task groups. These are direct text inputs. This measure cannot establish preserved mouse skill or general conversation. Training of Steady seed 2 on this body finished at 4,096 steps with an exact update-100 continuation, about 6,396 positions/s and 2,567 seconds including oversight. No comparison between Fade and Steady from these counts.

## Second name panel on the same 52M parent

Steady seed 1 ended every draft. Ten of twelve were between 8 and 60 words. The two longer ones were 1,770 and 2,065 words. In the first it used the requested name once, at word 221. In the second it never used it. Zero of twelve qualified. Both longer drafts missed both follow-up names. Two of the short ones had eight correct answers. The restore copy reproduced the outcomes. Erasing the 128 values reduced the long drafts to 1,059 and 1,444 words. Exchanging them gave 2,208 words in the second case. None yielded a successful late name. Compare [the named drafts](metrics/longview_named_01.csv), [summaries](metrics/longview_names.csv) and [CLOSINGS](CLOSINGS.md).

The earlier direct text exam returned exactly the same count as Fade, 213/384, with one fewer correct Items answer and one more correct Effect answer. No all-twelve group succeeded. This is one parent, one seed and two versions. The new practice so far has not fixed maintaining a name throughout a long story. It does not include visual rereading in the long drafts.

## Can it write and answer the next questions?

All twelve of each length on the first 52M fit have arrived in the [direct examination](metrics/longview_pending.csv). The original question set and the transfer questions use different stories. Here "all eight" requires the specified words and stops for object, occupation and both branches of a real versus imagined change. Separate futures start at a saved state. Full success additionally requires the draft criteria. Twelve requests come from six pairs in each panel.

| Version | Long drafts reaching 1,200 | Both name and item after word 900 | All eight after a long answer | Full long | All eight after a short answer | Full short |
|---|---:|---:|---:|---:|---:|---:|
| Earlier ORCHARD | 5 | 2 | 2 | 0 | 5 | 2 |
| Fading | 4 | 3 | 6 | 0 | 7 | 3 |
| Sustained | 8 | 2 | 1 | 0 | 7 | 3 |
| Earlier, transfer | 5 | 0 | 0 | 0 | 0 | 0 |
| Fading, transfer | 4 | 1 | 0 | 0 | 0 | 0 |
| Sustained, transfer | 4 | 0 | 0 | 0 | 0 | 0 |

### One instructive near miss

In [draft 5, zero-based](metrics/longview_drafts_01.csv) of the sustained 52M original long set, the model wrote 1,469 words. The name occurred 46 times, from word 1 to word 1,406. The chosen instrument occurred 54 times from word 10 to 1,459. It retained the occupation, stopped on its own, and 98.7% of four-word sequences were distinct. All eight short answers were correct, including accepting the changed object only on the real branch. The required occupation-related vocabulary never appeared. On a qualitative read the events drift, with a contradiction about seeing the instrument and little occupational substance. Length and word retention overstate its storytelling. No purposefully consulted page, screen input, keyboard or human quality pass here. This example was picked after scoring to illustrate the distinction. It was not the typical result.

[FOLIO](folio_reader.py) builds a private unabridged reader with all 144 attempts from these panels and 1,152 responses. It checks each content hash, recomputes each story and answer score, escapes model text, and verifies the displayed drafts, links and answer count. Use `& $py -I -B -u folio_reader.py $h onceballadlarge 1 the_folio_52m_1` with all twelve receipts present. The [template](folio_reader.html) contains no generated draft. The first local build had SHA-256 `362196a8d55a61ca6cfebce40a7f38e58eb39b164bceaec348c425c7d0aaa4e0`. The related brand-new name exams are separate.

Sustained and fading versions on the two smaller bodies also finished training on seed 2. [Verified fits](metrics/longview_fits.csv) record 4,096 updates on each and include the exact checkpoint and replay proofs. Fade completed on the larger third seed in 2,862 wall seconds, about 5,742 positions per second in the main phase. No result on these jobs follows from their completion alone.

## Local updates and the new reader cohort

The [next receipt set](metrics/longview_fits.csv) includes all six large and all six small electrical endpoints with the training replay. This snapshot has four residual GRU endpoints and its fifth preparatory run. An endpoint is not a promotion. On the first small Fade test, none of the twelve drafts included its requested name as a whole word. No final name reply was correct on either branch. One story reached 1,200 words. There were four correct pairs of object responses and no completed history. The [updated ending analysis](CLOSINGS.md) checks 252 drafts including controls, 2,016 replies, 972 name mentions and 132 comparisons. A direct experiment with the writer's words back on the screen appears in [FOLDBACK](FOLDBACK.md).

## All 18 endpoints

The [fit log](metrics/longview_fits.csv) contains 4,096 updates in each condition and seed. Each resumed at update 100 and verified the next ten steps including 40,960 contacts. This is 73,728 updates across distinct fits, counting the replayed 101–110 once. The total number of training positions is 301,989,888. This includes repeated material and all comparison arms.

| Throughput in positions per second after 100, integer part | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| 52M Fade | 6,276 | 6,741 | 5,742 |
| 52M Steady | 6,011 | 6,395 | 5,574 |
| Small circuit Fade | 34,909 | 39,326 | 36,467 |
| Small circuit Steady | 36,194 | 41,453 | 37,089 |
| Small GRU Fade | 17,172 | 18,466 | 19,211 |
| Small GRU Steady | 18,750 | 18,851 | 16,862 |

These figures include local cooling holds during the accounting interval and are affected by concurrent scoring. No speed comparison on identical conditions or quality claim follows. The model, optimizer, simulation of the language stream and resume data remain outside Git. The [three portions beyond the new names](longview_run.py) and their overlap checks are tracked separately.
