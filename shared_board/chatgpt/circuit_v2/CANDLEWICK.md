# What did the author expect just before writing it?

One useful check on the owner's unfinished-thought hypothesis is whether the circuit already has the evidence at the right time. A separate question and a story can elicit different answers from the very same starting state. [FORESHADOW](FORESHADOW.md) trained one projection to predict the job, usable device and its warning from the proposed interpretation. The projection has no direct steering role at test time. Here it measures the writer **as it produced its own story**.

## Reading the records

Each seed, treatment and wording has 24 worlds with four combinations of who received which tool and which one works. [Stories](metrics/candlewick_stories_01.csv) carry a fingerprint of the actual generated pieces without their end marker. Match this to `fingerprint` in the [author records](metrics/foreshadow_items_01.csv) by seed, arm, form, world j and change. The words stay private. The integer codes are in the order of the public synthetic [jobs and devices](incharacter_cases.py). The wrong tool is always the paired rival. There are also ten other possible classes. A missing first mention has code −1.

[Prefix measurements](metrics/candlewick_positions_01.csv) include a prediction at response onset, after 4, 12, 24 and 48 emitted pieces if available, and immediately before each first known occupation, item, warning and classifiable action leading to that first item. The marker is the start of its first subword, possibly including a space. A grammar can miss other ways of referring to an action. The only previous answer provided to the author is its own exact sampled prefix. The index −1 means no measurement was possible. Its placeholder rank and scores are zero. `confidence` is the model's largest probability, `score` the correct class probability, `loss` its negative natural logarithm and `lead` the log odds of that class over the rival. The four-way comparison uses all cases, including the ones that said nothing relevant. `ask` is a separate free answer from the same earlier account. Only the unchanged sampled story supplied the prefix.

[Comparison panels](metrics/candlewick_panels_01.csv) report all 96 at onset, alongside the subset in which a later marker existed. Compare `correct_at_start`, `correct_before` and `said_right` with exactly the same denominator `present`. Missing, unmentioned and other-group counts help identify selection effects. `audited` counts cases where the carried prefix exists and the newly measured onset class also matched the original GPU exam. [Proofs](metrics/candlewick_proofs_01.csv) give replay fingerprints and three one-at-a-time comparisons. Roles trained at onset are off their supervised time after writing begins. The `persist` projection received no class training. It is a negative control. A diagnostic read can miss an answer the model knows and can predict a fact that never affects a sentence.

## Decision and replay

[Registered thresholds](LEDGER.md) require onset agreement with the first machine of at least 99% per role. Assess the trajectory at a first mention with at least 48 observed uses, and require all three seeds before treating a pattern as a lead. [Leads](metrics/candlewick_leads_01.csv) report weak initial prediction below 70%, loss of at least 20 points from a start of 80% or better, and a gap of at least 20 points from at least 80% at use to the written first mention. A lead earns no promotion. The tests are repeated development cases. Keep any causal intervention separate.

Use the private restored 52M trials and the edition 1 alphabet for the measurement. Repeat for seeds 1–3 and persist, forecast and renew. Local CPU, one thread, groups of four, float32, no training or paid increment. The second process reads the batches in reverse order and requires equality for every prefix result. The last check uses the public tables alone.

```powershell
foreach ($part in "check","run","again") {
  & $py -I -B -u candlewick_trace.py $h 1 forecast $part
}
& $py -I -B candlewick_scores.py
& $py -I -B test_candlewick_public.py --public
```

## First forecast seed

All 864 onset class choices agreed with the GPU. All 60 audited prefix classifications agreed with serial updates. The maximum difference in the corresponding internal voltages was 0.00000287 rounded up. Of 96 familiar cases the correct occupation was initially predicted on 3, yet 43 named the right job first. On 71 attempts at a known item the model predicted the right one at the start on 60 and just before writing on 66. It wrote the right one first on 27. For the signal the respective figures were 58, 62 and 11 out of 67. The item forecast **improved** by six in the matched comparison, contrary to the forecast that it would fade. Only 29 of the 96 altered accounts included any known item. Do not extrapolate from that subset to general ability.

## All three forecast authors

On the familiar wording the 96 proposals at the start predicted the correct job 3 / 2 / 0 times, the tool 80 / 92 / 96 and the signal 82 / 94 / 96. The writers actually gave the right first job 43 / 36 / 38 times. The matching [position counts](metrics/candlewick_panels_01.csv) for the first recognised tool and signal are below. Before refers to the final internal prediction before that mention, not the beginning of the sentence or the verb.

| Seed | Tool attempts | Right at start | Right before | Wrote right | Signal attempts | Right at start | Right before | Wrote right |
|---|---|---|---|---|---|---|---|---|
| 1 | 71 | 60 | 66 | 27 | 67 | 58 | 62 | 11 |
| 2 | 66 | 63 | 63 | 27 | 68 | 67 | 59 | 14 |
| 3 | 72 | 72 | 72 | 27 | 77 | 77 | 77 | 18 |

Across 288 familiar stories, 79 had no recognised tool. In the 209 with an attempt, the device projection was right just before writing on 201. The writer named the right tool first on 81. These are separate counts among the same attempts. The hypothesis that a correct prediction usually fades before use was wrong for tools. The evidence supports investigating the strength and timing of the path into language as well as cases with no attempt. A predictive training readout is privileged and can disagree with the part of the circuit actually choosing words. These are repeated stories across seeds, no independent evidence of awareness.
