# Holding the subject through a spoken answer

SIGNET fit 1 still had the right spelling on 240 of 288 delayed corrections. It produced only 191 of the requested answers. Every “Tell me my teacher's name.” led to a picture description even though the appropriate spelling was still present in 40 of those 48 trials. The first character “Y” had two possible continuations. [PREFACE](PREFACE.md) was designed to help start speech. This test asks what it takes to sustain the chosen subject.

## The intervention

[TETHER](tether.py) uses the same six request currents, with reversed sign after a successful start. The current can then affect the next output letter. It ends on a real line break, a native read of a stored word, or weak local support. A valid time step can advance it. An absent character holds it. A second voice, text injection, a host position counter and answer lookup are all absent.

[The extra projection](fit_tether.py) has 64,350 coefficients. There are six roles, 65 possible outputs and 164 delayed currents plus an offset. The four most recent bundles of 41 currents include feedback from the model's own output. The coefficients minimise mean squared next-letter error with ridge penalty 0.000001 except on the offset. The fit covers only the interval from consuming the first spoken symbol to just before the original spelling read. The first letter of the name is excluded. Output drive uses the nonnegative fitted letter currents divided by their sum. A peak below 0.6 is unsupported, rising to full at 0.8.

This is a specialised learned grammar. The 384 instructional histories, row identity and separate marks for when the word starts come from the earlier name training. Six roles are supplied by design. All its fitting positions reuse a small number of distinct utterances. Perfect next-letter performance on those examples can come from memorising short continuations. It provides very little evidence about general conversation.

## Tests

[The examiner](tether_exam.py) gives the initial and retained versions exactly the same starting state for each question. A control rotates the new outgoing projections between roles. We count only self-generated answers. The examiner records changes to the committed rows at every step and can swap or erase a row in an independent copy. No intervention is available during the scored reply.

The initial 48 corrections use six alternatives each. The second set of 96 histories contains two new names, a picture and a cup location. It includes held wording, two lengths, a nearby question about age, an untaught role, an exchanged row and an erased row. An artificial erasure can leave traces in the original CFB. It has its own result. The unknown replies and the earlier picture and cup answers must be inspected independently. A wrong commitment cannot be redeemed by correctly speaking the contents of a wrong row.

## Reproduce

Use [the local setup](COMMANDS.md) after [SIGNET](SIGNET.md). These commands give the protocol. The [scorer](tether_scores.py) checks only completed files.

```powershell
foreach ($s in 1,3,2) {
    $tag="v2tether$s"
    $pt="$tag/tether.pt"
    & $py -I -B -u fit_tether.py --checkpoint "v2signet$s/u001000.pt" --name $tag
    & $py -I -B -u tether_exam.py --checkpoint $pt --task talk --name "$($tag)talk"
    & $py -I -B -u tether_exam.py --checkpoint $pt --task replay --previous "$($tag)talk" --name "$($tag)replay"
    & $py -I -B -u tether_exam.py --checkpoint $pt --task fresh --name "$($tag)fresh"
}
& $py -I -B -u tether_scores.py
```

## First comparison

[The 288 corrections](metrics/tether_scores.csv) gave **191 / 240 / 240** exact delayed answers in SIGNET and **240 / 240 / 240** with TETHER. Rotating the projection between roles gave **0 / 0 / 0**. Both copies started from the same state for each question. The improvement occurred entirely in fit 1. It recovered 40 teacher questions and nine about the brother. For instance, the response to a brother question changed from a description of a square to the stored brother's name. No correct delayed answer was lost.

Each fit said the word actually stored 288 times. This includes 48 cases with the wrong word after “Go ahead.” A truthful description of wrong memory is still an incorrect answer. All three had zero forbidden writes in this comparison and resumed the ten next characters with zero numerical gap in all 48 histories. No qualification for a display task follows from this result.

## Two previously unseen names per history

[The fresh test](metrics/tether_scores.csv) uses the same 96 histories per fit with two questions each. Counts give the original version followed by the version with the extra projection. The arms with 96 examples ask just once per history.

| Test | Fit 1 | Fit 2 | Fit 3 |
|---|---|---|---|
| Familiar wording /192 | 192 → 192 | 192 → 192 | 192 → 192 |
| Tell me /192 | 148 → 191 | 192 → 192 | 192 → 192 |
| Remind me /192 | 145 → 161 | 192 → 192 | 119 → 192 |
| After exchanging the two rows /192 | 148 → 191 | 192 → 192 | 192 → 192 |
| Decline after erasure /192 | 0 → 0 | 0 → 0 | 0 → 0 |
| Decline age questions /192 | 3 → 3 | 127 → 127 | 192 → 192 |
| Untaught role /96 | 96 → 96 | 96 → 96 | 96 → 96 |
| Earlier drawing string /96 | 88 → 88 | 96 → 96 | 96 → 96 |
| Earlier cup answer /96 | 96 → 96 | 96 → 96 | 96 → 96 |

No previously exact reply was lost, and there were zero forbidden writes. Fit 1 sometimes prefixed the correct name with “Okay” when it had to start directly. Its eight old drawing misses include one extra pen symbol. [Fit 1](metrics/tether_fresh_1.csv) gave a name when asked for the dog's age. [Fit 2](metrics/tether_fresh_2.csv) also gave names on some age questions. The new projection never fired in those errors or the erasure errors. A mechanism for sustaining the right spoken subject does little when the base model starts speaking without good evidence. [Fit 3](metrics/tether_fresh_3.csv) still failed all the erasure questions. Removing a particular row is an artificial operation. It cannot establish that all traces of a word have been deleted from the rest of the circuit.
