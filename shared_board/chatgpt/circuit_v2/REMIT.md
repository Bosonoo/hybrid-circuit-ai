# REMIT • When should the writer trust its own page?

A table of contents can give the right spelling and still answer the wrong question. [VERB](VERB.md) found a failure on the first larger writer. On seeing its own draft the writer began giving people's names even in response to a question about an object. Turning off the printed information restored all of those previously correct object responses. Can the same writer learn when to use that information without switching it off altogether?

## One change

Keep the frozen [INSETR](INSETR.md) Mixed reader and the exact same page, character recovery, language body, candidate letters and release control. Replace only its use voltage by a learned bias plus the sum of a learned current for each observed word piece divided by the square root of its count. Reserve 4,097 parameters, including eight never-driven entries. Each piece comes from the existing alphabet with the existing 32 word by 10 contact limits. Sorting merely fixes the order of floating-point addition. This change has no way to distinguish two statements with the same words in opposite orders. No list of names, rule for deciding which request is a correction, query label, article ID or desired reply enters the actor.

The optical path in this study is compulsory. The main copy deposits what it sees into the page field while leaving the previous answer state unchanged. This is the insulated branch of INSETR. The examiner shows the first 288 characters of each writer's own earlier draft, another writer sample from the same fit with a different intended name, or a blank in the sentence test. The owner questions enter through simulated character contacts. This does not establish that the policy could seek the right page, choose to look, read the rest, or type the reply on a desktop. A GRU comparison uses the same trained page mechanism on a smaller body. It is unmatched for the larger model's size.

## Practice and controls

* [remit_cases.py](remit_cases.py) fixes existing questions, a new paired course and the same new questions with nonblank approvals shuffled in intact twins. Each course has 4,096 requests and the same presentation order within seed. The loss is binary cross entropy on the explicit source label for the 3,712 nonblank cases. The empty document has no driving current. Its 384 records enter the batch and make no contribution to the loss. There are 2,688 positives. Use no language loss and no steps on parent weights.
* [remit_fit.py](remit_fit.py) starts the added currents at zero. Use AdamW at 0.03, weight decay 0.002, moments 0.9 and 0.98, clipping norm 1, 768 updates of 64 for each of seeds 1–3. The restored optimizer, decisions, gradients and losses on steps 101–110 from step 100 have to agree exactly. Reload final weights in a separate process. The identical contact path and approved alphabet allow one fit per course and seed, reused across bodies.
* [remit_cell.py](remit_cell.py) adds the current to a single writer transition. [remit_exam.py](remit_exam.py) first checks nine crossed groups of real page reads, then takes one generated answer at a time. Each opening is paired with a different printed name. The underlying owner and question are unchanged. Ask about the current object and then the requested person. Branch from the earlier state for printed first word and printed person, and separately continue from the unedited history. Use the original INSET strict paired scores and retain the actual earlier shuffled and live controls unchanged. The four question batches per version cover two histories and two views, 12 drafts each. Blank continuations must reproduce the old uninspected copy exactly.
* [remit_scores.py](remit_scores.py) checks checkpoint provenance, optical inputs, decoded output and all comparisons. Only numbers, identifiers for synthetic conditions and fingerprints leave the measurement root. See `metrics/remit_*`, the preregistration in [LEDGER](LEDGER.md) and the private exclusions in [PUBLICATION](PUBLICATION.md). A missing body or restart receipt is still pending. No rental.

## Reproduce

From this directory with the earlier [VERB](VERB.md) receipts and original private alphabet. `$h` denotes the private V2 root. On a new run, keep private material in a separate directory. Do not overwrite an earlier measurement.

```powershell
python -I -B test_remit.py
python -I -B remit_cases.py
python -I -B remit_fit.py $h 1 2 3
python -I -B remit_fit.py $h 1 2 3 --verify
foreach ($seed in 1,2,3) {
    foreach ($body in 'onceballadlarge','barebriefbase','bareequalres') {
        python -I -B remit_exam.py $h $body $seed
        python -I -B remit_exam.py $h $body $seed --restart
    }
}
python -I -B remit_scores.py
```

## Decisions

Require both directions on 112/128 held pairs, 120/128 on each side and a lead of 24 pairs over shuffled practice on every seed. These are 16 core contrasts with eight endings each. The separate 33/36 minimum in each VERB cell repeats three phrasings across 12 pages. Compare actual first-piece use with the preliminary question-only vote. An always-print shortcut makes 24 unnecessary contacts on the requested-person questions alone.

In the optical test require at least 20 of 24 correct original-view objects, eight more than Mixed, zero previously correct objects or requested names lost versus the original direct response, at least two printed name pairs, at most one pair lost on either first words or printed names versus Mixed, and report all old strict gates. Require exact termination in the answer tests. The continuation rules include a relevant detail, the right printed name, one finished sentence and an exchanged-page and blank control. These are necessary tests on a narrow synthetic world.

The initial source-only test failed. The original course got both directions on 87/85/84 pairs, the matched course on 84/83/85 and reassigned practice on 0/0/0. The matched course scored 36/36 in even the weakest VERB group before mixture. That success was specific to the phrasings. Equal-word reversals failed by design. No upgrade follows from a vote.

## What reached the first large writer

On seed 1 both versions trained on meaningful approvals recovered 21 of 24 current objects on the original display, up from zero in Mixed. Reassigned practice reached 18/24 but lost three previously correct responses. With correct labels each had two paired printed names and five paired opening words. The continuation score was zero complete pairs in every version. Only two pairs even began with the correct people in all four copies after either genuine lesson. Four pairs were eligible on their original writing.

Changing the displayed page is a stronger warning. The matched course reached 12/24 on the requested person with the original page and only 6/24 with the exchanged page. It enabled the page on all 24 requests about whom the owner had specified. The old course with the simpler current remained at 10/24 in both and kept page use off there. So the narrower object repair was real on one fit. The extra contrasts did not cause the recovery and the new examples could encourage copying the wrong version. Neither passes the earlier strict checks. Optical replay verified the exchanged change questions in all three versions and one group of 12 sentence continuations from a new process.
