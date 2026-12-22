# Can the same writer answer a question or start a story?

[Registration](LEDGER.md) · [Motivating failure](TWINCLAUSE.md) · [Practice](crossorder_lesson.py) · [Trainer](crossorder_fit.py) · [Exam](crossorder_exam.py) · [Cases](crossorder_cases.py) · [Receipts](crossorder_scores.py) · [Tests](test_crossorder.py) · [Public recount](test_crossorder_public.py)

## Decision

In the first [52M order test](TWINCLAUSE.md) zero of 192 occupation questions were answered exactly, even after ignoring case and punctuation. Twenty replies contained the word. Story use was higher, with large changes on moving a detail forward or changing wording. Try expanding how the same actor learns to use an assignment, holding everything but its existing 128-value request circuit fixed. A comparison between two lessons asks a narrower question. Does training both orders improve transfer beyond the benefit of extra examples? The cost of changing a contact used by other tasks is part of that comparison.

The inherited SCRIPTORIUM early writers each supply their own starting point. Three independent fits per small circuit, comparable small GRU, and large circuit. These parents differ in training histories and architecture. No 52M GRU. Both small models retain the same request circuit. The large writer gives 213,504 adjustable parameters out of 52,464,160, the two smaller versions 115,200 adjustable each. No added parameters, answer options, list of names or decision logic. Tests use the writer on language contacts, without simulated hand or vision. One shared reading of each account, then three separate continuations from it. The long test uses one request and one uninterrupted generation followed by diagnostic questions.

## Practice

Freeze the response and exposure deck under `0a8eeff9539304da0d884d97d2786c023d4e542d432f426de82cf03e5dea3989` and the examiner under `2bce242fdb641a6d19c545db01e80044f61101f5b95f6a5fb88852a51e1959cd`. Use the private local Book edition 1 alphabet and prior training checkpoints. No new corpus. Seed is 81103927 plus the fit number.

* **Frozen** repeats the unmodified parent with the same prompts and output settings as the fitted actors.
* **Front** always places the occupation first. **Either** reverses half the accounts. Each step has four sampled assignments of distinct jobs and objects. Each assignment yields two different names with story openings under the identical prompt and one short question per attribute. Two assignments per step are reversed in Either. We compare all 3,840 inputs of each course and require pairwise equality of the full multiset of token IDs, labels and every input from the response marker onward. Held facts do not occur in these new lessons. They may have occurred during earlier learning.
* Each independent history begins with a reset and owner markers. Train the next piece with the previous correct prefix, never the next target as an input to its own prediction. Only the response contributes loss. Short targets include the end marker. The story target is the beginning of a longer answer, without a forced end. Mean negative log likelihood per active sequence then mean across 16. No credit for padding.
* Use 240 updates of 96 ticks, AdamW on the original request weights, betas .9 and .95, decay .01, clip 1, linear rise to .0005 at 20 then cosine fall to .00005. bfloat16 autocast, deterministic setup. Verify that other coefficients never change and the learned input and output have nonzero gradients at the checked steps.
* First process saves at 60 and continues to 70. Second resumes from 60 with all recurrent tensors, random state and optimizer. Compare all ten losses, masked greedy actions, model, optimizer and final state at 70. The extra ten verification steps are reported twice, once per process. They do not add ten more updates to the delivered checkpoint. The inherited base, fitting settings and training tensors are locked by digest. Keep private files in the `v2crossorder*` groups in the V2 data root.
* Run only with AC power and the local resource guards. Cool from 79°C to 74°C. Stop at 82°C, below 12 GiB free or at the time limit. The initial and following phases have 720 and 4,200 seconds respectively. Use the original thresholds on every attempt. A stopped fit does not select a preferred step.

## Examination

Each writer has 864 short or opening responses and 24 long attempts per condition. Six formulations, twelve assignments, two orders, three questions and two paired samples. The four earlier formulations are for diagnosis. The two held frames use notes and a riverside scene, each crossed with both orders and a different cyclic offset of the original set of twelve jobs and objects. These are repeated assignments. The response draws at temperature .8 use the same mask, vocabulary and common random numbers across conditions. At most 160 pieces for the opening, 16 for a short response, and 4,096 for retention. The short response must match the whole requested word including case after stripping outer spaces, and stop. Count ignoring case, punctuation, extra words and wrong role separately.

The registered minimum on **each** new frame is 18/24 openings with both details in the first 100 words in each order, ≤2 net losses and ≤4 spoiled pairs on reversal, 20/24 for each short question in each order and 14/24 matched sets with all six successes. Require ≤2 percentage points lost on each long score, i.e. no lost count in a panel of 24. Track 1,200-word ended, name, object, job and the original ready test. Report the stricter content score as well. Mentions alone do not demonstrate coherence. Only claim an extra effect for balanced order with the full pass, four additional complete matches over Front on each held frame, and no loss relative to Front in the pooled development set on any response type. The frozen long baseline must match the original archive exactly. All repetitions rerun from private parents in new processes.

## Replay

Run the public checker on the checked-in tables with Python alone. Its synthetic tests include a one-story retention loss and a four-pair order benefit. Tables represent the available evidence at export. Pending arms have no result. The `closed` and `replayed` flags distinguish first scores and fresh-process confirmation. `comparison` is present only for complete trios. Full training needs the earlier private material, the same Python environment and a compatible GPU. In the commands `$h` denotes that local root, `$py` the V2 interpreter. The trainer and evaluator will refuse a reused attempt slot. If an attempt stops, retain it and use the next integer only for that stage.

```powershell
python -I -B test_crossorder_public.py --public
& $py -I -B test_crossorder.py $h
& $py -I -B test_crossorder.py $h onceballadlarge 1
foreach ($i in 1,2,3) {
  foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
    foreach ($v in 'frozen','front','either') {
      if ($v -ne 'frozen') {
        foreach ($k in 'pre','fit') {
          & $py -I -B -u crossorder_fit.py $h $a $i $v $k 1
          if ($LASTEXITCODE) { throw 'fit' }
        }
      }
      if ($v -eq 'frozen' -and $i -eq 1 -and $a -eq 'onceballadlarge') {
        & $py -I -B -u crossorder_exam.py $h $a $i $v smoke 1
        if ($LASTEXITCODE) { throw 'first' }
      }
      foreach ($k in 'all','repeat') {
        & $py -I -B -u crossorder_exam.py $h $a $i $v $k 1
        if ($LASTEXITCODE) { throw 'exam' }
      }
    }
  }
}
& $py -I -B -u crossorder_scores.py
```

Independent stages can run in different order. The first three tokenizer fixtures found 35,982, 35,903 and 35,938 scored response positions in each lesson. Before fitting, the large writer gave identical outputs when the existing request weights were made trainable and they received a gradient. Those checks alone say nothing about learning.
