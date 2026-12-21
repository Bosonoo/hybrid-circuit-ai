# Which word survives a change of subject?

[Purpose and locked predictions](LEDGER.md) • [The earlier lesson](WHOLEWORD.md) • [Speech and source code](wordtrace_run.py) • [Independent recount](wordtrace_scores.py)

The earlier circuit put an entire spelling into its state. It could still make four different mistakes. It could write the wrong thing, let something else replace it, look in the wrong place or give too little influence to the retrieved word. This follow-up uses frozen weights to tell those apart. It reuses existing questions and is an explanatory study after seeing the first results. It supplies no independent new performance test.

## What the currents tell us

On each word site `s` in turn `i`, the circuit computes an amount `a[i,s,r]` to deposit in row `r`. It keeps a fraction `h[i,r]` of that row. Each site has a signed spelling vector `v[i,s]`. All start with an empty bank. At time `T` the word's remaining amount and its share of the read are

```text
w[i,s,r,T] = a[i,s,r] × product of h[u,r] for i < u ≤ T
b[i,s,T]   = sum over r of query[T,r] × w[i,s,r,T]
read[T]    = sum over i,s of b[i,s,T] × v[i,s]
```

The network uses 32 × 192 bank currents and 12 signed 16-contact positions in one read. The examiner uses the actual gate outputs and an independent double precision sum to reconstruct **all** entries of the bank and read after each turn. The tolerance is 0.00002 maximum absolute error. The programme checks every original reply, including its probabilities, end marker, mask count and opening level. No observed or candidate word is fed into the intervention. The examiner finds the requested word at a single source site after generating the reply.

A target amount above 0.5 in one row implies it would determine the sign of all its own nonzero bits with that row isolated. Every other word combined has less weight. The stop is also represented. This sufficient condition can miss usable words below 0.5. It does not mean the actual query selects the row, or that the fused decoder will say the word. A tie band of ±0.000001 is reported independently. Rows with a poor deposit and those overtaken later are separated. The largest contributing site can be a function word. Track the actual erroneous reply as coming from a particular line only for an exact match of a whole word through stop, using the earliest occurrence for repeated spellings. An output outside every line can include truncated words, blends and responses from the ordinary speaker.

## The controlled replay

Take all 72 delayed fresh questions per fit. Each has an immediate mate with the same first utterance and final question. Hold the interrupted parent's full state and scores fixed, and let it generate freely after each change. The ordinary path uses the live bank, query and opening gate. The other five diagnostic continuations are as follows.

|Condition|Change at the start of the answer|
|---|---|
|early|Replace only the extra bank with the one just after the first line.|
|query|Replace only the query with the one from the immediate mate.|
|joint|Use that early bank and immediate query together.|
|gate|Replace only the mixture gate with the immediate one.|
|before|Use the interrupted bank just before processing the question. Keep the ordinary question's effect on the parent, query and gate.|

The immediate mate and stored state are examiner resources. There is no answering assistant outside the policy. The frozen models are the 52M one-read circuit, the smaller circuit and the small residual GRU. Each has the two earlier fitted writing variants. The GRU has the same new word region. Only the small bodies are matched in size. All the inherited markers, alphabet and supplied segmentation in [WHOLEWORD](WHOLEWORD.md) remain.

The two 12-account question forms per field have 24 responses, not 24 independent accounts. Use every seed. Also measure the three other-wording panels and all four questions in the 48 change groups without a clean mate. This gives 408 ordinary questions per fit, 72 with the six branches above. Locked predictions apply to the local writing 52M. See the ledger for the eight-net-repair criterion and the majority availability prediction. Ordinary scores remain independent of the examiner changes.

## Reproduction

Use the V2 Python and earlier private inputs, after all WHOLEWORD generation and verification files exist. Use one CPU thread per process. Keep raw inputs, generated words, weights and states outside Git.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B -m unittest test_wordtrace test_wordtrace_scores
foreach ($i in 1..3) {
    foreach ($f in 'onceballadlarge','barebriefbase','bareequalres') {
        & $py -I -B -u wordtrace_run.py $h $f $i
    }
}
& $py -I -B -u wordtrace_scores.py
```

## First two seeds

[Decision table](metrics/wordtrace_decisions.csv) • [Delayed retrieval](metrics/wordtrace_delayed.csv)

The first 52M local circuit got 31 and 18 delayed words right out of 72. Of 41 and 54 errors, 28 and 24 lacked a majority for the target in any row at the time of the deposit. Another 0 and 10 lost a majority later. The remaining 13 and 20 retained one. A row holding a word does not tell the circuit when to use it. Restoring the early bank changed the total correct by 0 and +1. The second seed casts doubt on a single diagnosis based on poor initial storage. An explicit teaching test follows in [CITATION](CITATION.md).

With protection the same two large parents had 17 and 42 right. The small protected circuit had 72 then only 18. Of the latter's 54 misses, 29 lost a majority later. Returning its early bank yielded 12 additional successes on balance. The corresponding small GRU got 38 and 18 on its protected runs. Keep the missing third seed open. The early bank is available only to this examiner.
