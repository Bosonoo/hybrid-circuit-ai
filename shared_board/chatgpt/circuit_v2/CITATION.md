# Teaching the circuit which earlier word contributed to an answer

[WORDTRACE](WORDTRACE.md) reconstructed the signed voltages behind each spelling. The first 52M local fit answered 31/72 original delayed questions about new terms. Of the 41 wrong replies, 28 lacked even one row with more than half its contents coming from the right earlier word immediately after hearing it. The half threshold is a sufficient signal for the unopposed bit code. A low value alone cannot prove the answer was unreachable.

## One proposed change

In [WHOLEWORD](WHOLEWORD.md) the speaker already had a loss for spelling the reply and a binary label for whether to use this memory. Keep the same forward transition and the same settings. In [CITATION](citation_fit.py), add a training term for credit given to the correct source. Use all original practice examples in exactly the same order. No extra learned coefficients or trial labels at inference. The trainer can tell which earlier spellings equal the answer. This is extra supervision even though it can be derived from the answer key.

For a deposit from word `s` into row `r` at turn `t`, multiply its written fraction by each subsequent hold for that row, then by the final read weight. Sum over all matching sites before the question, including the end symbol in the spelling match. Penalise the negative log of the resulting total with floor `1e-12`, averaged over requested spellings, with weight 0.25. Rebuild the actual signed read from every word including the question in double precision. Require maximum error at most 0.00002. Hooks only observe ordinary linear outputs. They do not inform the bank what to store.

Keep both existing settings. In the local version, the write prior competes with words and the no-write choice. In the protected version, a separate permission scales the allocation after competition. Check each against its own unchanged WHOLEWORD reference. The primary comparison was fixed to the 52M one-read local version. There are three training seeds each for that body, the small circuit and the residual GRU. A small GRU provides a recurrent control. The larger body has no matched 52M GRU here.

## What would count

Reuse [the 672 earlier challenges](wholeword_cases.py). Also freeze [12 new pairs](citation_cases.py). The two accounts in a pair differ by one fact. Ask about name, occupation and object after a distraction. Then compare a genuine and an imagined change, asking both for the relevant answer and for an untouched detail under each history. Score each of seven answers with exact spelling and stop, all seven together and both sides together. The model uses its own free output. Swapping banks on the first three questions gives only 24 trials where the desired answer actually changes. Include sham swaps. These tests measure answers to controlled messages. They do not exercise physical typing or long conversation.

The first split failed the overlap test for one generated term. The next seed 8341080 has 60 invented terms and 64 distinct messages absent from the added lessons and earlier probes. The [register](LEDGER.md) gives the seal. Pretraining could still contain words and fragments. All fits use the same 24 new accounts. Six model settings times three seeds do not create additional unique accounts.

* Forecast at least six net gains on 72 delayed fresh queries and four more deposits above half per primary seed. For attribution allow a tie band of one part per million. The earlier bank controls must also reproduce the same parent answers.
* Require at least six net new original answers and two more seven-answer groups on the new set. Allow at most one earlier complete correction group lost and at most one unchanged unrelated response lost. No increase in accepting imagined changes. Record repairs and newly spoiled answers separately.
* For an ability claim retain the existing WHOLEWORD criteria and add 18/24 new groups, 9/12 pairs and at least 18/24 genuinely switched replies following the exchanged memory. Require independent restarts and all three seeds. A positive learning comparison may still leave the task unsolved.

## Reproduction

Use the same inputs as WHOLEWORD and WORDTRACE. The private fit saves a checkpoint at update 100 and verifies ten more steps. Check both histories following a separate process restore. Only the examiner loads reference outputs.

```powershell
foreach ($i in 1..3) {
  foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u citation_fit.py $h $a $i
    & $py -I -B -u citation_run.py $h $a $i generate
    & $py -I -B -u citation_run.py $h $a $i verify
  }
}
& $py -I -B -u citation_scores.py
```

The [scorer](citation_scores.py) records numerical comparisons and digests. Private weights, checkpoints, token streams and raw answers stay outside the repository.

## First observations

[Paired changes](metrics/citation_comparison.csv) • [Individual sites](metrics/citation_sites.csv)

In the first large local fit the number of deposits with a majority row rose from 44 to 48 of 72. Delayed answers fell from 31 to 20. The loss repaired none and spoiled 11. On the separate new material, 10 repairs and 21 losses moved 33 to 22. These moved in the opposite direction to the proposed improvement in recall. With protection the corresponding delayed scores moved from 17 to 19 and the separate set from 10 to 16.

The small circuit lost 39 of 39 previously correct local answers, ending at zero. The protected version went from 72 to 27. Its two complete new groups fell to zero. These first-seed figures leave little reason to assume teaching the right place to write also teaches the right time or way to speak. The remaining fits and controls are open.

## Completed fits and matched histories

The [decision rows](metrics/citation_decisions.csv) now include each seed and each body under both lesson variants. The 52M local model recalled 20 / 50 / 32 of the 72 delayed words against 31 / 18 / 30 before adding supervision. With protected writes this was 19 / 28 / 28 against 17 / 42 / 43. On the smaller circuit local recall was 0 / 0 / 12 against 39 / 27 / 24, protected 27 / 0 / 10 against 72 / 18 / 15. The 52M local improvement on seed two did not recur across all three. The 52M protected seed two lost two complete blind groups. None of the paired comparisons currently scored qualified on the combined criteria. Separate [WORDTRACE](WORDTRACE.md) checks must be complete to report an individual paired change. A fitted model alone supplies no missing comparison.
