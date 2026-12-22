# Learning to ask the same memory a different question

[Original reading test](SPOTREAD.md) · [Question sets](inquiry_cases.py) · [Training](inquiry_run.py) · [Transfer](inquiry_transfer.py) · [Scoring](inquiry_scores.py) · [Tests](test_inquiry.py) · [Registrations](LEDGER.md)

In SPOTREAD, substituting a familiar question sometimes recovered the desired word. Can the reader learn that behaviour and dispense with the substitute? This is a component trial after a document has been accessed. It does not train when to open a page or how to type.

## One change

Start from the spelling-only [UNDERLINE](UNDERLINE.md) reader. Learn just the existing 144-to-32 topic projection and bias, 4,640 coefficients. Words and consecutive contacts in each 16-row half, the spelling alphabet, all keys and values, the switch that writes one side at a time, the visual encoding and all language weights are frozen. No additional state. The controlled practice sheets supply one request and one story, each with a name, occupation and object. The examiner supplies six correct spellings during practice. Neither source nor role is sent separately with a question at evaluation. The components include word boundaries, case, position, length and terminal flags, source signs, a local five-word neighbourhood and a supplied stop symbol. The six queries run separately on identical copies of one bank. The full visit is a different task.

* `fixed` is unchanged. `answer` trains on the correct spelling through stop. `paired` also matches the row shares used when the frozen reader answers a familiar version correctly. `shuffle` assigns those same successful targets to different queries within the history. The paired versions use privileged paraphrase equivalence only for practice. The temporary target branch is gone at test.
* 128 practice pairs with both assignments, 16 passes of 16 histories per update, six queries per history, 256 Adam updates at 0.001, clip 1. The shared loss is the mean signed spelling error over real positions plus, where active, twice the mean squared Euclidean difference of evidence shares with failed teacher trials zeroed. Same example schedule and legal words on all fitted arms. Seed 1/2/3 plus 1,682,197 after multiplying seed by 101. Restart repeats fitting in reverse arm order and checks parameter and score hashes. Every score uses the last update.
* New names, job and object lists, four new frame types and four new question families. Each of 64 histories swaps two triples of values between request and draft and asks all six questions on each assignment. These are 768 spellings, 64 complete groups and 24 distinct forms. Three pairs in the second family have equal sorted words across opposite requests. None of the 21 resulting word lists are in the practice phrases. The other two panels replay UNDERLINE style and regular. The six bits in [history](metrics/inquiry_history_01.csv) run from least significant to most significant in order of request name, job, object, then draft name, job, object. `set0` to `set3` refer to wording on the new panel only.
* On [physical memories](metrics/inquiry_desk_01.csv), restore the bank after the writer returned. Recheck the observed state and original reading, then change only the topic projection. Compare the original and rephrased orders separately. The same draft appears several times. No motor events are attributed to this diagnostic. A simulated hand does not get a supplied page here because there is no hand acting in this test.

Require at least 615/768 spellings and 32/64 complete pairs per fit, plus eight complete pairs above fixed and four above both other lessons. At most 15 earlier style answers may be newly wrong. For each stored order require at least 40/48 new probes, three net gains and no lost names, with at most one newly missed earlier answer. Compare local and GRU key encoders on the small electrical writer in addition to the three writing families. These comparisons do not supply a same-size recurrent control for the large writer. See [fit receipts](metrics/inquiry_fits_01.csv), [training](metrics/inquiry_training_01.csv), [sources](metrics/inquiry_sources_01.csv), [summary](metrics/inquiry_summary_01.csv) and [read decisions](metrics/inquiry_reading_01.csv).

## First result

Seed 1, 52M parent. Fixed, answer, paired and shuffled got 393, 321, 319 and 134 of 768. Complete groups were 0, 4, 4 and 0 of 64. All 1,536 familiar teaching responses were right. Paired repaired 50 and spoiled 124. It lost 89 earlier style answers and fell from 768 to 680 on regular. On the four actual stored pages, the scores were 35, 27, 27 and 8 of 48 for either order. The paired reader now produces 9 correct valid names, 10 occupations and 8 items, with four newly missed questions on the earlier panel. The fit memorised the lessons well enough to reduce practice loss. It did not transfer. Leave the original untouched. One preflight caught a mismatched serialization convention before transfer and was rerun with the upstream signature. Repeated fitting, frozen transfers, baseline parity and the public recount passed.

## TRACEQUERY

[Examiner](tracequery_run.py) · [Recount](tracequery_scores.py) · [Centres](metrics/tracequery_centres_01.csv) · [Reversal counts](metrics/tracequery_summary_01.csv) · [Answers](metrics/tracequery_answers_01.csv) · [Fits](metrics/tracequery_fits_01.csv)

Where did the loss occur? Measure nearest familiar topic centre in the 32 currents for each of 24 questions. Centres are means of the four original familiar wordings within that reader. Reproduce every earlier raw decision before restricting the readable side or changing the query. `teacher` uses the original frozen projection and the first familiar question per true role and source. `reverse` uses its opposite. `both` also keeps only the correct surface. The examiner has information that a real writer lacks. The thresholds for a lead are 64 net repairs with at most 16 losses and at most eight exact answers from the other side alone.

For the first large writer, 47 of 124 losses moved the strongest surface to the wrong side. The remaining 77 were wrong within the correct side. The nearest centre matched the role 16→18 times out of 24, but the source 24→20 and the full identifier 16→16. Restricting the side alone recovered 7 fixed and 42 paired answers with no losses. The other side alone scored zero. With the supplied familiar question and original reader both reached 565. That repaired 197 and spoiled 25 against fixed, repaired 266 and spoiled 20 against paired. Reversing the source scored zero. Combining the right side and question still gave 565. A privileged correct query helps substantially but the collateral errors still exceed the gate. Topic proximity alone is insufficient.

## Reproduction

Follow the root and writer setup for UNDERLINE. Transfer additionally requires the same verified SERIALDESK and SPOTREAD run. Vary the writer and seed as there. The small `barebriefbase` can also use `gru` in place of `local` for the measured key comparison. Transfer is local-key only. Weights and physical events remain private. Local USD 0.

```powershell
& $py -I -B test_inquiry.py
& $py -I -B inquiry_run.py $h onceballadlarge 1 local
& $py -I -B inquiry_run.py $h onceballadlarge 1 local --restart
& $py -I -B tracequery_run.py $h onceballadlarge 1 local
& $py -I -B tracequery_run.py $h onceballadlarge 1 local --restart
& $py -I -B inquiry_transfer.py $h onceballadlarge 1 local
& $py -I -B inquiry_transfer.py $h onceballadlarge 1 local --restart
& $py -I -B inquiry_scores.py
& $py -I -B tracequery_scores.py
```

## INQUIRYR • move the keys too

[Additional wording](inquiryr_cases.py) · [Training](inquiryr_run.py) · [Scoring](inquiryr_scores.py) · [Test](test_inquiryr.py) · [Summary](metrics/inquiryr_summary_01.csv) · [Learning curves](metrics/inquiryr_training_01.csv)

One revision. Recompute deposits on each step and let the existing key projection move with the topic. Train 12,352 local or 12,512 with the GRU key, instead of just 4,640. Keep the same spelling alphabet, observations, lessons, teacher, shuffle, rate and batch order. No parameters added. Repeat the earlier fixed and query-only tests exactly. The extra panel adds four sets of question wording and four sentence frames on 64 new value assignments, both source orders, six answers each. The words being asked about come from the same held lists. No added practice. The paired arm must meet the original thresholds on both wording panels. Also require at least four more complete fresh groups than training the query alone. No inference about a trained hand from changing the deposit rule.

First large writer, restored and retrained. On the original held questions, 393 fixed, 319 query pair, 295 joint pair. I expected to get some of that loss back. It grew. On the extra panel the counts were 485, 498 and 449 out of 768, complete paired histories 7, 6 and 0 of 64. Joint answer-only and shuffled practice got 457 and 202, no complete groups. Joint pairing lost 106 previously right style answers and 130 regular. The learning signal for matching did reach the keys but the experiment failed. No adoption. Re-run after INQUIRY using the same identifiers and private root.

```powershell
& $py -I -B test_inquiryr.py
& $py -I -B inquiryr_run.py $h onceballadlarge 1 local
& $py -I -B inquiryr_run.py $h onceballadlarge 1 local --restart
& $py -I -B inquiryr_scores.py
```

## Additional frozen seed 1 comparisons

Fixed, answer, paired and shuffled, out of 768. Small circuit with local contacts 321, 322, 327, 114 and with GRU contacts 282, 257, 254, 66. Comparison writer with local contacts 429, 383, 383, 220. Paired spoiled 41, 15 and 53 earlier readings respectively. The small positive result on one contact does not qualify. Keep the distinction between the GRU key comparison and the GRU writing parent.

## Further wording and retention

The first joint-key revision on the extra 768-answer set got 479 versus 426 unchanged for the small circuit with local keys, 465 versus 459 with GRU keys, and 510 versus 531 for the GRU writer with local keys. Complete groups were 8, 6 and 14 of 64. On 52M seed 2 the same further panel gave 475 paired, 495 answer, 134 shuffled and 593 unchanged. The query-only pair got 413. On the older unseen questions the fixed 52M seed 2 got 257/768 and the query pair got 251. Joints that helped one setting did not clear the transfer gate. See the [revised panels](metrics/inquiryr_summary_01.csv).
