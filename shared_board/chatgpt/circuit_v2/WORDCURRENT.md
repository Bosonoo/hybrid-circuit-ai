# Reading new wording while keeping earlier skills

[Registration](LEDGER.md) · [What an examiner could fix](TURNPHRASE.md) · [Practice and tests](wordcurrent_cases.py) · [Transition](wordcurrent_cell.py) · [Training and restarts](wordcurrent_run.py) · [Assertions](test_wordcurrent.py) · [Export](wordcurrent_scores.py)

## The question

The writer chose a name. I suggested another. Did I actually commit to the change? When I ask for a name now, do I want the old one, the agreed one, the proposal or what is visible on the page? And if I ask for something else, can the name reader leave the response alone?

In TURNPHRASE, an examiner who understood both messages could recover almost all the answers by substituting familiar wording. Here the reader itself gets the original questions. This tests the small shared spelling and decision pathway. The 52M prose generator, simulated mouse and real applications do not participate.

## What changed

Start with the six verified matched-course [LIVEINKR](LIVEINKR.md) readers, three electrical circuits and three comparable GRUs. All see up to 16 words per turn. Each word supplies 32 fixed spelling signs plus case, length, punctuation, position and validity. A separate fixed letter encoding supplies up to 11 letters and a stop. Source identity, word segmentation, the four-row memory layout and the older training loss encouraging distinct uses of the reading contacts are supplied. The reader must choose which words to deposit and when to use them. Retain the same learned voluntary check and the same display weights. The first name on a deliberately legible rendered line is a substantial simplification.

Compare four versions.

* Frozen keeps the earlier reader.
* Pulse continues training the existing weights on the new lessons.
* Dense adds a bounded signal into the 48 sensed values. It mixes the 32 signs of each recognised practice word through a fixed dense frame before a trainable matrix. Rank is at most 32.
* Word gives each of 345 practice words its own row of the same matrix. Each added drive is the sum over recognised words divided by the square root of their count and passed through tanh. Unknown spellings contribute no new signal. The initial matrix is zero. The previous reader still sees the line in order. The new contribution alone cannot distinguish two sentences with identical word counts.

Both extensions use 16,560 additional learned coefficients and different fixed matrices. Equal nominal parameter count does not imply equal rank. Keep the old local projection and display-only location row fixed. Initial states, answers and old display weights must match. Each fitted comparison uses 600 Adam steps at .001, norm limit one, 32 histories per update, including paired opposites. Half the pairs use extra practice phrasing at both the edit and question. The old conditioning on whether an owner request preceded writing is retained. Repeated names, a previous edit and intervening owner turns occur in practice. Per-100-step cumulative exposure hashes must match across the three trained arms. Keep the prior joint answer targets and auxiliary structure. No role labels, compulsory paraphrases, target lists or rehearsal transcripts enter a scored reply.

## Scoring

Every panel has 128 paired visits, each with two opposite decisions and five separate questions from a common numerical state. Ten correct answers earn one pair. The original and visible names can coincide. Strict scoring also requires a separate exchanged file with a different name and access to answer the visible question. The final role tests deferral by the name pathway. A deferral earns no claim of answering the underlying request.

Clean and values share the same simpler cases. Clean uses the entire first line. Values gives the owner request and the first three words of writing. Far, extra and unseen come from earlier studies. Window adds 96 held names, four decision contrasts, three unseen formulations per role and four story frames. Order tests equal word counts under opposite meanings with familiar questions. The panels, including older results that motivated the experiment, are development evidence. The 1,280 answers per panel share messages and histories. They are not independent people.

For every circuit seed require at least 64/128 pairs on extra, unseen and window, with at least 16 more than each fitted control on each panel. Lose at most three pairs on clean or values and add at most three false adoptions and three false rejections there. Across the three transfer panels together, bypassing the new path, exchanging only its decision signal between opposite edits, or rotating only its question signal across the five roles must each reduce correct pairs. Also report switching it off only for the edit or only for the question. None of those examiner interventions helps the scored actor.

## Reproduce

Use the earlier matched LIVEINKR and TURNPHRASE evidence for each reader. Specify the private data directory in `$h` as in the project readme. The training used the CPU environment, single thread, no GPU or rental. A repeat reopens the saved weights and repeats every measurement in a new process. Generated masks and receipts must agree. The `wordcurrent_masks` fields are packed outcomes in visit-major order, as decoded by `turnphrase_run.flags`. No answer text or checkpoints are included.

```powershell
& $py -I -B -u test_wordcurrent.py
foreach ($i in 1,2,3) {
    foreach ($k in 'rich','grurich') {
        foreach ($phase in 'fit','repeat') {
            & $py -I -B -u wordcurrent_run.py $h $i $k $phase
            if ($LASTEXITCODE) { throw 'wordcurrent' }
        }
    }
}
& $py -I -B -u wordcurrent_scores.py
```

## Six completed comparisons

On extra wording the circuit went from 617 to 913, 785 to 931 and 750 to 1,003 correct single answers of 1,280. The GRU went from 621 to 1,046, 935 to 1,049 and 962 to 1,019. Yet a 10-answer paired history almost never succeeded. These are repeated questions from 128 pairs of opposed versions per deck.

| Panel | Circuit word, seeds 1 / 2 / 3 | GRU word, seeds 1 / 2 / 3 |
|---|---|---|
| Earlier clean | 98 / 105 / 119 | 115 / 93 / 110 |
| Earlier values | 116 / 112 / 128 | 125 / 119 / 124 |
| Far | 0 / 29 / 20 | 14 / 3 / 0 |
| Extra | 3 / 2 / 1 | 9 / 8 / 0 |
| Unseen | 19 / 11 / 9 | 3 / 24 / 3 |
| Window | 0 / 24 / 11 | 28 / 16 / 22 |
| Equal words reordered | 12 / 10 / 4 | 8 / 6 / 0 |

All six independently reproduced their measurements. Switching off or swapping the new currents hurt. Every fit still failed the full transfer gate. On window, circuit 1 gave 256/256 originals and 256/256 visible names yet ceded **zero** of 256 unrelated turns to the writer. Earlier clean losses reached 13/6/4 pairs for circuits and 1/14/4 for GRUs. The sensory current carried useful information, but relying on it here would break some older conversations. The version with training-only evidence from familiar paraphrases has its own preregistration and fresh test.

[Summary including controls](metrics/wordcurrent_summary_01.csv) · [Decision](metrics/wordcurrent_decision_01.csv)
