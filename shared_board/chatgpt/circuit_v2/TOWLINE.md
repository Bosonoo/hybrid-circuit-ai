# How two electrical steps can follow a relationship

A story gives two people different tools. One tool works. Who could send a warning, which tool could they use, and what would the neighbours notice? Exchange the tools, change which works, then change both. All four versions contain the same words. One complete group requires all twelve one-word answers. We used 24 held groups with each wording. Repetitions between panels and fits are paired observations.

**The small circuit used its second step.** It found the working tool in all 96 familiar cases on each seed even with that step disconnected. With the second step it also found the right person's occupation in 96, 96 and 96 cases, up from 22, 0 and 26. All three seeds still failed the transfer requirement. This is a test of a possible connection inside a future writer. The current 52M writer received none of these answers or weights.

## Evidence by training seed

| Study and condition | 1 | 2 | 3 |
|---|---:|---:|---:|
| TOWLINE complete groups on familiar language | 24 | 24 | 22 |
| Same, either the whole-message control, misassigned practice, or GRU | 0 | 0 | 0 |
| Same, disconnect the second step | 0 | 0 | 0 |
| TOWPATH change just the description | 17 | 22 | 24 |
| TOWPATH change just the question | 0 | 0 | 0 |
| Both changes | 0 | 0 | 0 |
| TOWLINER same wider alphabet, old teaching, familiar | 24 | 20 | 22 |
| Teach varied requests, familiar | 19 | 24 | 22 |
| Teach varied requests, question changes | 4 | 8 | 21 |
| Teach varied requests, both changes | 1 | 6 | 16 |
| Added explicit question frame A | 10 | 7 | 21 |
| Added explicit question frame B | 17 | 1 | 6 |
| Added indirect questions | 0 | 0 | 2 |

On just the question change in the original model, 72, 93 and 21 of the 96 occupation answers were tools. This made the question the first teaching priority. In the one revision we changed exactly half of 2,160 practice questions. Each category had four possible names and twelve frames. On the original question switch we predicted at least eight extra groups per seed. The first seed gained four. It also lost five familiar groups, over our limit of two. The extra frames failed the minimum of 16 on every seed. Neither study qualified. The new practice followed inspection of earlier development wording. The new questions probe transfer within a narrow grammar. Each independent frame uses one question per task repeatedly.

The old tests also required 16 complete groups on each of the two wording panels including reversed possession sentences, eight above pooling and misassignment, and 12 job and tool switches on familiar language when transferring the other history's connections. The original fitted circuit switched both answers together on all 24 familiar groups on every seed. This is a check that connections mattered. The other part of its state, word presence, is identical by construction. Reversing two independent sentences **must** give an identical result for this memory. It also sees “give the job instead of the device” and the opposite as the same. It failed the opposed requests.

## What it was given

[Messages](towline_cases.py) come from the synthetic [INCHARACTER lessons](incharacter_lesson.py) and [reserved problems](incharacter_cases.py). No screen or pen here. Split on sentence punctuation, lowercase alphabetic words, skip unseen vocabulary, activate the distinct words of each sentence simultaneously. Start from zero for each request. The model gets all question words like any other sentence. There is no supplied job/tool selector. The only label is one word, and the examiner supplies when to answer. It does not have to spell, decide when to stop, or write a consequence as prose.

In [the circuit](towline_cell.py) word presence x charges a symmetric matrix M by adding xxᵀ on each beat, saturating at 16, alongside a list of all active words. Ignore the diagonal for reading. Eight learned drives are propagated once via M, with bounded activation, and again with learned signed relay strength. A softmax over all observed words' query contributions weights the sixteen channels. Output has an identity path and a learned cross-word mixing matrix, with fixed gain 9. The structure encourages a copy. The pooling control instead forms a single outer product of all words. Misassigned training pairs preserve the overall word counts. The GRU receives the same sequence and has a comparable number of fitted coefficients.

* Original 103 words, 13,905 fitted numbers and 10,712 live values, compared with GRU 14,159 and 28. Revision 131 words, 21,353 and 17,292, compared with GRU 21,619 and 34. The very large state difference and built-in coactivity are part of the advantage. Quadratic full-word storage is a scaling problem.
* Seeds 1–3, four passes, batch 24, 360 Adam updates at 0.02, gradient norm clipped to 1. No selection during fitting. CPU only, USD 0. TOWPATH replays frozen predictions. An initial comparison against a shorter padded array stopped, then the original padding was restored. All 12 original and 15 revised fits replayed in separate processes.

[Original gate](metrics/towline_gates_01.csv) · [Ablations](metrics/towline_totals_01.csv) · [Question and description diagnostic](metrics/towpath_totals_01.csv) · [Revision gate](metrics/towliner_gates_01.csv) · [Revision methods](towliner_cases.py) · [Clock and predictions](LEDGER.md). Per-case patterns, seeds, timing, settings, hashes and progress are included under the same prefixes in `metrics`.

## Reproduction

Start here with the recorded CPU PyTorch environment, `$py` pointing to Python and `$h` to an empty private data directory. Only the numeric summaries and checks are public. Each test with `--public` can also be run on the tables without fitting.

```powershell
$env:CIRCUIT_V2_HOME = $h
foreach ($study in 'towline','towpath','towliner') {
    if ($study -eq 'towpath') {
        foreach ($phase in 'run','replay') {
            & $py -I -B -u towpath_run.py $phase
            if ($LASTEXITCODE) { throw 'diagnostic' }
        }
    } else {
        foreach ($phase in 'check','fit','replay') {
            & $py -I -B -u ($study+'_run.py') $h $phase 1 2 3
            if ($LASTEXITCODE) { throw 'course' }
        }
    }
    & $py -I -B -u ($study+'_scores.py')
    if ($LASTEXITCODE) { throw 'grade' }
    & $py -I -B -u ('test_'+$study+'_public.py') --public
    if ($LASTEXITCODE) { throw 'public check' }
}
```
