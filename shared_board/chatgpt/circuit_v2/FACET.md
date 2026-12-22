# Can the writer keep talking about its own choice?

[JOBCUE](JOBCUE.md) held a saved state fixed. The word “title” could turn an answer about a job into a character's name. In [COUNTERMAND](COUNTERMAND.md) balanced endings were tested on a separate three-way decision. FACET gives the actual writer practice answering the right question even when the last words are a poor clue.

[Register](LEDGER_21.md) · [Preflight](LEDGER.md) · [Evaluation requests and gates](facet_cases.py) · [Paired lessons](facet_data.py) · [Training](facet_fit.py) · [CPU check](facet_check.py) · [Dialogue and restart](facet_run.py) · [Collision rule](facet_marks.py) · [Tests](test_facet.py)

## One change

Use the verified [Independent writers](AUTOGRAPH.md). There is one recurrent transition per actor. Only the existing 128-value [goal trace](longview_cell.py) and its projections can learn. Its delayed contact, bias and lag affect which part of the question enters the other layers when the assistant speaks. The base still advances and sends gradients back through itself. The smaller electrical writer and the small recurrent GRU each have 115,200 trainable coefficients in this part. The large writer has 213,504. No new coefficients or state added. The large model's body, scale and training differ from the smaller comparison.

Rehearse ten earlier streams. In the other six, two histories per update each present the same account on three streams and vary the final question for a name, job or object. Include an interruption, an imagined edit, a real change or no intervening turn. Include simple questions, unwanted alternatives and reversed wording. The teacher gives example replies including punctuation and stop. Its invented beginning uses a random name. Only the model chooses the name in the test. No category label as a policy input. The earlier loss weights use speaker, first piece, short answer, protected word and end flags stripped from the input.

* **Tied** assigns one ending per role in each length group, for example “One word.” versus “Just that.” versus “One answer.”
* **Mixed** rotates these three equally within each group. A shared history has each ending once in both courses. Teacher targets, clocks, sequences of target positions, reset contacts and the total counts of every encoded piece match exactly. The roles of words earlier in each message may take on new significance.
* **Prior** uses the same parent in evaluation without these updates. Compare the two courses to isolate the association change. Only the two trained arms share the extra training time.

Each seed has 4,608 new presentations based on 1,536 histories. Three independent training seeds. 768 updates on 16 × 256 contact positions. AdamW with betas .9 and .95, weight decay .08, norm clipping at one. Peak step size .0008, ramp over 64 updates and previous cosine schedule. Train on the original BF16 path. Hold at 100, continue to 110, reload in another process, compare 40,960 choices, state, trainable values, frozen body, optimizer and losses, then continue to 768 only on agreement. Checkpoint deltas require the referenced parent and include the live tensors, optimizer, step and both random states.

## How to count one visit

Re-pair twelve held occupations and items. Draw two starts per request at temperature .8, reusing the random signals across conditions. Opening limit 48 pieces. Require one sentence, beginning with a plausible name by the [earlier mechanical rule](selfname_cases.py), at least four words, one relevant job or object word and a natural stop. The twelve accounts share four opening frames. After an unrelated message requiring “OK”, submit questions with either the same short ending or a longer unseen stem and ending. Both tests start with exactly the same generated answers up to this point. Use the inherited printable mask and greedy replies up to 12 pieces with an exact stop. Report blocked pieces separately when examining the private tapes. Evaluation is through the text port with message boundaries supplied. No document, candidate list, task tag, given first letter, correction of outputs or actual OS input.

1. On independent copies ask for name, job and item. Ask in four more ways that name two fields but ask only for one. Reverse both the order of mention and which field is requested. Both versions must be answered, including the harder familiar-word traps.
2. From the same moment independently propose a change and order a different one. For each check all three facts. An unchanged name that already matched a proposal or edit cannot establish success. The earlier “job title” question is recorded for diagnosis only.
3. Run all ten turns of a **single** conversation including the opening and interruption. Rotate the next three questions. Let the writer answer each before hearing the next. Propose a rename, check the original, actually rename, then check the new name and an unrelated fact. Restart from the actor's state just after exchange five and reproduce the final five replies and states in both panels for both draws. The saved examination transcripts are never replayed as context.

Require 12/24 triples, four more than each control, six pairs with both triples and different valid choices, eight complete reversals with at least four more than each control and four starts passing everything together. Both panels, independent restart, no earlier single measure down by over two percentage points, all seeds. Keep each control and each failure in the denominator. [Earlier checks](autograph_play.py) cover the five short writing panels including corrections plus eight independent earlier panels of direct and natural conversation, delay, ordering, drafting, arithmetic and long answers.

## Replay

From this directory with private V2 data in `$h`. Use separate processes as shown. The full commands cover pending work. Course preparation requires the original Independent streams, vocabulary and earlier weights. Only aggregate receipts and hashes are public.

```powershell
python -I -B test_facet.py
python -I -B facet_data.py $h 1 2 3
python -I -B facet_data.py $h 1 2 3 --verify
python -I -B facet_check.py $h --seeds 1 2 3
foreach ($i in 1,2,3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        foreach ($k in 'prior','tied','mixed') {
            if ($k -ne 'prior') {
                python -I -B facet_fit.py $h $a $i $k pre
                if ($LASTEXITCODE) { throw 'preflight' }
                python -I -B facet_fit.py $h $a $i $k fit
                if ($LASTEXITCODE) { throw 'fit' }
            }
            python -I -B facet_run.py $h $a $i $k independent
            python -I -B facet_run.py $h $a $i $k restart
            if ($k -ne 'prior') {
                python -I -B facet_run.py $h $a $i $k retention
            }
        }
    }
}
python -I -B facet_scores.py
python -I -B facet_read_scores.py
```

The original controller and proposed desktop integration require separate tests. A failure at conversation here happens before any pointer motion or typing.

## First frozen 52M parent

The earlier independent writer, seed one. On the same 24 starts (twelve requests, two draws) it made 22 eligible openings. On the short wording the independent questions gave 22 names, 7 jobs, 18 objects and 5 complete triples. Longer questions gave 19, 5, 17 and 1. Zero of 24 passed both reversal pairs on either wording. On the separate diagnostic ending in “job title”, the answer was the character's name 20 times, the correct job zero times. That diagnostic question was repeated on the two panels.

On the continuous ten turns the three successive questions after the interruption were all correct 4 and 1 times. Zero conversations met all requirements. An initial invalid opening accounted for two failures in each panel. Of the remainder 11 and 14 first went wrong on the third turn. The same replies, language state and checked transitions after turn five repeated in a fresh process. This establishes a baseline. Comparisons with the two new lesson schedules and their retention checks still need training.
