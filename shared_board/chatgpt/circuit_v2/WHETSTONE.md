# Can the writer use what it can already anticipate?

WHETSTONE follows [FORESHADOW](FORESHADOW.md) and [CANDLEWICK](CANDLEWICK.md). The earlier experiment trained the writer to anticipate the occupation, usable device, outcome and response type. The labels are available in practice only. On many held stories it anticipated the right device then wrote something inconsistent. The intervention here changes how that information affects individual words. All tests are text simulations. No screens, keys, mouse or assistant supplying replies.

## One added connection to the same writer

All four conditions start at the exact same forecast author within each seed. Freeze its parameters and keep the entire recurrent transition. Let `s` be the square root of the writer's current next-piece probabilities on columns observed in practice answers, plus a reply-onset indicator. Let `p` be the 128-value proposal. Add the following bounded current to the original logits on those columns, leaving every other column unchanged.

```text
a = tanh(A s + b)
v = tanh(B p)
extra = 10 tanh(C (a * v) / 10)
```

The product is pointwise. Rank 192. C starts at zero. A and B have independent random initial values. The model still samples its own ordinary reply and feeds that piece back. No supplied verb, clause index, separate rule for name or task, lookup of the answer or extra clock between pieces. The first response proposal adds 128 values to the state in every condition, including the ones that ignore it. The marker for a reply is supplied. An episode boundary clears that held proposal. Total state 28,581 values. Added parameters equal 192 times (twice the practice columns plus 130). The signed evidence inside the 52M forecast author still receives the original supervision during its own training. No new forecast labels here.

* **old** leaves C at zero. Measure drift against the earlier remote forecast, since software and hardware can change the sampled path even with fixed draws.
* **live** uses the current proposal after processing each observed piece.
* **hold** uses only the proposal when the reply opened, even if the original author changes its mind.
* **mixed** learns with a fixed permutation without self matches of the current proposal over supervised practice positions. It receives its own evolving proposal at test. This controls for extra fitting and capacity. It is possible to infer familiar words from earlier probabilities alone.

## Exposures and checks

The [collector](whetstone_collect.py) selects 128 practice batches of 16 streams of 320 pieces. Each block of 64 supplies eight batches, with every residue modulo eight once. The generator seed is 17106749. The exact indices and array fingerprints are in `metrics/whetstone_batches_*.csv`. The code evaluates teacher prefixes on CPU without training on held outcomes. It verifies response onset, a changed future, zero influence at initialisation, the held proposal across padding and its own serial computation. The distribution on 4,096 pieces is exact for the loss up to floating point roundoff. Omitted columns contribute through their log sum exp, including when the new layer changes the normalisation. The alphabet mask remains the original one at test.

Adam at 0.006, norm cap 1, 512 response pieces per update plus a last remainder. Eight epochs, trace at every update. Restore epoch two in a new process and repeat epoch three exactly, checking all losses and the weight digest. Report the tiny two-batch trial separately. Only full practice changes enter behaviour tests. There is no comparable 52M GRU. The small recurrent controls in [CUEBOOKR](CUEBOOKR.md) have a different language exposure.

The [examiner](whetstone_exam.py) uses the exact FORESHADOW test plan. Three sets of 24 held worlds, each with four opposing arrangements. These are repeated arrangements and wording variants. Each gets a free story (temperature 0.8, same draws, 192 pieces), three short questions from the earlier context, and on the first two panels the author's name immediately and after an aside. Another 128 visits include real changes, hypotheticals, unrelated facts and cancellation. The original 96 short retention checks remain. No teacher prefixes in these trials. Reverse the order and reconstruct the entire run in another process. A double-state examiner repeats only the intervention probes. It receives a twin history with the opposite device usable, then follows the recipient's actual generated prefix. Only the added current receives its proposal. A sham duplicates the recipient instead. Stop on any mismatch of sham IDs or mask counts. These tests use paired states to allocate credit, never to select an ordinary answer.

## Decision fixed before fitting

All thresholds apply separately for seeds 1, 2, 3. For each spelling of the request require ten more broad events than both the old and shuffled controls, ten events meeting strict order, three complete four-way groups of 24, at least five broad events lost when the proposal is exchanged. A broad event requires structure, role, device, effect and a recognised compatible action stem. The strict test checks the action with the first use and its order before the effect. These rules can reject valid paraphrases and admit inconsistent stories. Check the individual counts.

Allow losses of at most three per short question or delayed name, five in story structure, one per earlier skill, and at most ten percentage points additional reuse of full practice sentences. No new broken silence, no new response on a cancellation and no loss of complete positive continuations. Prefer the evolving path only with five more events per panel than held and no worse safety. Read `metrics/whetstone_decision_*.csv` only when both controls and the relevant arms completed. The reuse and interference checks compare with the local zero-influence run. A training loss is insufficient.

## Replay

Use the recovered forecast from [FORESHADOW](FORESHADOW.md) and its sealed lesson and question files. The private root is `$env:CIRCUIT_V2_HOME`. In the following example `python` denotes the CPU environment for practice. `$gpu` is the CUDA Python for evaluation. Keep checkpoints, logits, local state and own text out of Git.

```powershell
$h = $env:CIRCUIT_V2_HOME
python -I -B whetstone_collect.py $h 1 cpu smoke
foreach ($a in 'live','hold','mixed') {
    python -I -B whetstone_train.py $h 1 $a cpu tiny pre
    python -I -B whetstone_train.py $h 1 $a cpu tiny fit
}
python -I -B whetstone_exam.py $h 1 cpu cpu live tiny check
foreach ($i in 1,2,3) {
    python -I -B whetstone_collect.py $h $i cpu collect
    foreach ($a in 'live','hold','mixed') {
        python -I -B whetstone_train.py $h $i $a cpu full pre
        python -I -B whetstone_train.py $h $i $a cpu full fit
    }
    foreach ($a in 'old','live','hold','mixed') {
        & $gpu -I -B whetstone_exam.py $h $i cpu cuda $a full exam
        & $gpu -I -B whetstone_exam.py $h $i cpu cuda $a full replay
    }
}
python -I -B whetstone_scores.py
python -I -B test_whetstone_public.py --public
```

## Evidence so far

The first serial hold check failed in the examiner because it expected a hold after right padding cleared the state. Corrected the expected reset before fitting. No threshold changed. On 751 practice targets in 62 replies the 633 active columns add 268,032 coefficients. No initial greedy flips in 192 positions. Worst short-loss difference 0.00000310. All three training restarts agreed and the initial sham passed. Final tiny training losses of 0.10777 evolving, 0.10126 held and 0.10839 shuffled illustrate why training loss cannot be used as story quality.

## First full fitting, 23 December UTC

All three extra connections use 268,032 trained coefficients in seed 1. The new interaction saw 55,774 response pieces over 3,968 turns per epoch and 633 possible practice output columns. The first to final epoch losses went from 0.24489 to 0.13513 for live, 0.24266 to 0.13528 for held and 0.25959 to 0.13628 for shuffled. The small endpoint difference between the three under teacher prefixes is a warning to test actual stories. No writing gain can be inferred from these losses. The other seeds, output comparisons and interventions are separate ongoing checks.

## Initial complete writing replays

One seed, 24 situations, four opposing assignments, three wording sets. [Panels](metrics/whetstone_panels_01.csv) report repeated samples with the same draws. Broad events need a correct factual story with a compatible action stem. The separate ordered check demands more specific wording and use before the expected signal. Neither test judges the writing as literature.

| Read | Broad events common, novel, far /96 | Ordered and specific /96 | Job on common /96 | Tool on common /96 | Effect on common /96 | Common sentences found in practice |
|---|---|---|---|---|---|---|
| Original local | 4, 0, 1 | 4, 0, 1 | 41 | 29 | 12 | 540/829 |
| Evolving | 27, 16, 13 | 27, 14, 13 | 33 | 78 | 81 | 669/796 |
| Held | 29, 21, 12 | 28, 20, 12 | 37 | 84 | 78 | 660/817 |

Here the columns for job, tool and effect refer to the story itself. On the separate familiar questions, the evolving path answered 39 / 95 / 89, and held answered 40 / 94 / 92. Holding the early interpretation did better than the evolving one on two story panels. No variant in this table got a whole group. On the 96 valid resumptions, original and evolving each got one, held got zero. Holding added one unwanted response after cancellation. Neither kept the earlier skills within the registered limit. A control with permuted evidence must still be examined. [The live desk comparison](BOOKROOM.md) keeps the evolving version for its safety comparison.

A local GPU reading reached 85 degrees Celsius around the first RATTAN replay. The numerical replay completed. I stopped two waiting admissions before their next CUDA starts. Further local WHETSTONE and RATTAN exams use [paced_text.py](paced_text.py). The wrapper checks the temperature while waiting or between numerical steps and never supplies additional model steps or inputs. Its waits count in elapsed time. Use `python -I -B paced_text.py ROOT whetstone 1 mixed exam` then `replay`, substituting the appropriate experiment, seed and arm. No machine settings were altered.

## The shuffled comparison

Seed 1, same 96 tasks per wording panel. With permuted evidence the broad check gave 9, 8 and 3, with the first-action check at 9, 8 and 3. The evolving path gave 27, 16 and 13 and the held path 29, 21 and 12. Original was 4, 0 and 1. The treatment looks useful on this first set of immediate stories. It did not transfer to reliable delayed behaviour. All four versions failed to get any four-assignment world fully right. Still 647 of 830 sentences on the familiar set for the permuted variant match practice, compared to 669 of 796 for evolving. Judge actual prose separately using [READERSHIP](READERSHIP.md).

## Second complete set

For original, live, held, permuted in that order, broad events on the repeated requests were 5, 22, 27, 12 of 96. First rewording 0, 6, 8, 3. Further rewording 1, 12, 12, 5. No set of four assignments was completely right. Live got the tool on 88/96 familiar stories, the occupation on 28. Held got the tool on 92 and the occupation on 28. Both added two responses after cancellation and got zero complete active interruptions. No pass. A more stable proposed event can still be attached to the wrong person.

## Third complete set • 23 December UTC

Each panel has 96 generated attempts per condition. In original / live / held / shuffled order the broad totals were 4 / 23 / 26 / 8 on common, 1 / 16 / 15 / 1 on novel, 2 / 16 / 17 / 6 on far. The stricter result agrees with those totals. Common live got 93 tools and 25 workers. Held got 91 and 29. No entire group of four in any condition. Each of the two main courses added an answer after cancellation, neither completed a positive interruption, neither passed. Across the three seeds, letting this forecast evolve did not earn a consistent advantage over keeping it unchanged.
