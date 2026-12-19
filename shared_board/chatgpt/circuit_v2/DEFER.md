# What if the owner changes their mind at the end?

A name can be perfectly remembered and still be the wrong fact to commit. [TRAIL R](TRAIL.md) demonstrates this on hypothetical corrections. Here two sentences may be identical through the end of the new spelling. A later instruction can either confirm it or cancel it. The [frozen trials](LEDGER.md) test whether the circuit can use this later evidence.

## How it works

[DEFER](defer_cell.py) adds a provisional bank inside the same recurrent state. Every ordinary write first affects that bank. The speaker can recall only the earlier committed contacts. The model continues to receive all the same electrical activity. Only a valid boundary can select a whole new bank. A decision at the first write is compared with a decision at the end. Neither method can feed the answer into its own inputs. The decision is a learned linear voltage with a fixed zero threshold. A low output restores the provisional bank from the earlier memory.

The [practice world](defer_world.py) uses the original 384 training names. In each of 4,608 lessons an examiner sets a previously known word in each of six roles. It replays the same provisional electrical state under two interventions. Allow the change, or retain the earlier contacts. The supervision is the sign of the difference in squared error over **all six** intended banks. A tie has no vote. The parent received supplied role, opening and closing targets. The decision receives the later consequences of applying versus discarding a change. There are no gradients through the visual tasks and no new training of the 5M speech core. The [fit](fit_defer.py) uses the earlier mean-diagonal penalty, centred least squares and equal total weight for positive and negative outcomes.

The new 1,313 coefficients act on 31 by 41 recent currents, 41 exponentially weighted onset currents and a bias. The onset accrues .2 of the remaining capacity at each character. Added state relative to TRAIL R is 3,164 values including a second 3,120-value spelling bank. The two fitted timing conditions have the same number of features and are trained on the same cases. The shuffled control permutes the consequences before fitting. An unconditional decision at the end is checked against the original on every final bank. This last control can avoid an early commitment while still making the wrong final one.

The tests are synthetic. Supplied conventions include six designated roles, a new line boundary, the answer alphabet, the spelling sequence, capacity, update topology and the initial memory in the first test. All train and exam values are kept separate. The first test inspects the added contacts independently of speech, using the exact character currents. The live test instead hears a spoken-format statement via the character port and generates every reply, with no initial fact supplied. Neither is an optical, physical keyboard or general dialogue pass.

## Matched held values

For each fit there are 240 held names with 3–7 letters, 12 familiar sentence forms per name and eight different forms per name. The totals include repeated values. The first table uses [exact agreement on every stored current](metrics/defer_summary.csv). Any change on a non-factual message is rejected even when the returned spelling looks correct. The last column gives those failures for the late predictor.

| Wording | Fit | Original or unconditional | Early | Shuffled | Late | Unwanted changes |
|---|---:|---:|---:|---:|---:|---:|
| Familiar, 2,880 | 1 | 1,678 | 1,918 | 1,668 | 2,726 | 112 |
| Familiar, 2,880 | 2 | 1,852 | 1,908 | 1,496 | 2,520 | 220 |
| Familiar, 2,880 | 3 | 1,513 | 1,913 | 1,353 | 2,704 | 103 |
| New, 1,920 | 1 | 958 | 958 | 1,022 | 1,440 | 169 |
| New, 1,920 | 2 | 944 | 944 | 783 | 1,443 | 252 |
| New, 1,920 | 3 | 945 | 945 | 994 | 1,342 | 214 |

Waiting helped in all three fits. On opposite endings the late decision gained 42.92, 31.88 and 42.86 points over early with familiar forms and 25.10, 25.99 and 20.68 on unfamiliar ones. Its advantage over the shuffled predictor fell short of 20 on the third novel test. The exact bank test failed for every fit. Fit 2 scored all 3,936 of its decisive training cases yet made 220 unwanted changes on familiar forms with new names. All three reproduced ten choices, voltages and resulting banks exactly in a second process. See the [fitted scores](metrics/defer_fit.csv), [per-condition results](metrics/defer_cases.csv) and [gates](metrics/defer_decisions.csv).

### Where the errors appeared

The first fit rejected all 240 “Cancel it.” cases. On “I take that back.” it allowed 96 changes, including every seven-letter name. Correctly hearing the owner was insufficient. The position of a word matters to this signal. Furthermore some candidates changed a second role. Even an optimal global accept-or-reject switch cannot salvage an incorrect spelling and keep every correct one in that case.

**Single declared revision.** [DEFER R](defer_after.py) starts the decision's recent trace only once the existing closing contact conducts after a write. The original 31-position trace that drives the reads and writes keeps running. The decision still sees the fading onset currents. There are 1,272 extra live values. Initial bank, candidate, original, early, class weights, consequence permutation and number of learned parameters stay matched on each trial. A fixed closing contact was learned earlier from labelled spelling endings. No punctuation string or permission token is checked in this rule.

## Live speech test

The [speaker examiner](defer_live.py) uses 48 more independently generated histories, eight for each role. Each history branches six ways at the request, in three pairs. The numerical state is checked byte for byte at the shared pre-suffix point of each pair. The role question follows the same picture and ball lesson in every case. The picture and ball questions each branch from that same late state. [The recount](defer_conversation.py) checks the exact phrase, not just the word. It measures proposed changes on every active token, including every generated reply. `ack_match` asks whether the second acknowledgement recites the right current name. For a refusal many other forms of acknowledgement could be appropriate, so this is a diagnostic only. The registered test requires at least 44/48 right per ending, no prohibited change or loss of a previously correct picture. The earlier TRAIL R is marked for making an immediate write before it could know the ending.

## Commands

Use the same environment and matching private TRAIL R checkpoints as in [the earlier test](TRAIL.md). Scripts refuse to overwrite earlier output directories. The one fitted early control is shared since revised training and evaluation check that it is unchanged. The live sham uses fit 1 only.

```powershell
& $py -I -B -m unittest discover -s . -p 'test_defer.py'
foreach ($s in 1,2,3) {
    $base="v2trailline$s/u001000.pt"
    & $py -I -B -u fit_defer.py --checkpoint $base --name "v2defer$s"
    & $py -I -B -u fit_defer.py --checkpoint "v2defer$s/defer_late.pt" --replay --name "v2deferagain$s"
    & $py -I -B -u fit_defer.py --checkpoint $base --compare "v2defer$s" --name "v2deferafter$s"
    & $py -I -B -u fit_defer.py --checkpoint "v2deferafter$s/deferafter_late.pt" --replay --name "v2deferagainafter$s"
    & $py -I -B -u defer_live.py --checkpoint $base --name "v2deferlive$($s)trailline"
    foreach ($arm in "late","early","sham") {
        if ($arm -eq "sham" -and $s -ne 1) { continue }
        & $py -I -B -u defer_live.py --checkpoint "v2defer$s/defer_$arm.pt" --name "v2deferlive$s$arm"
    }
    & $py -I -B -u defer_live.py --checkpoint "v2deferafter$s/deferafter_late.pt" --name "v2deferlive$($s)after"
}
& $py -I -B defer_scores.py
& $py -I -B defer_conversation.py
```

## The shifted trace

[The same banks](metrics/defer_summary.csv) scored under the sole revision, in seed order. The earlier candidate and early predictor were checked on each example. Each of the three second-process restarts matched the original state and decision on ten examples.

| Wording | Entire bank correct | Target role readable | Non-factual changes | Other roles disturbed |
|---|---:|---:|---:|---:|
| Familiar /2,880 | 2,878, 2,868, 2,873 | 2,878, 2,880, 2,880 | 0, 0, 0 | 0, 12, 7 |
| New /1,920 | 1,678, 1,645, 1,187 | 1,680, 1,652, 1,200 | 240, 28, 480 | 2, 6, 20 |

The first result clears the **familiar bank** screen on fit 1 only. It failed on new wording. I expected fewer mistakes on withdrawals. The first fit did reject all 240 familiar withdrawals. On the untrained “Only in a story.” it accepted every one of the 240 changes. This revision made that failure worse. Fits 2 and 3 also showed why a perfect target-word test can conceal harm to another memory. No deployment or general consent claim follows.

## After letting the whole circuit answer

A [separate live exam](metrics/defer_live.csv) used 48 new histories branched six ways each, so each fit answered 288 delayed questions. The only added input on this route was the direct character stream. The circuit supplied each of its own replies. An observer looked for changes to the wrong contacts throughout each message and the later speech, picture and cup turns.

| Version | Exact final answers | Histories with a forbidden change |
|---|---|---|
| TRAIL R | 144 / 144 / 143 | 288 / 288 / 288 |
| DEFER at line end | 264 / 240 / 215 | 24 / 51 / 72 |
| DEFER R at line end | 240 / 288 / 238 | 48 / 3 / 48 |

All three listed versions answered the drawing and cup questions 288/288 on each fit. DEFER R fit 2 correctly answered all 288 final questions, yet changed protected memory on three trials. A correct final answer can hide an earlier violation. The first and third revised fits returned none of the 48 saved names after “Only in a story.” The stated targets have not been met. [Example breakdown](metrics/deferafter_speech_1.csv).
