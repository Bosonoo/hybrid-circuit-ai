# When the name is available but the response never starts

[ACCORD](ACCORD.md) retained the six name rows and stopped an unrelated drawing answer from being interrupted. On 96 delayed name questions, fit 3 still failed five times. Supplying the first letter of the expected answer recovered all five. Clearing the stored role removed this effect. [INITIATE](metrics/initiate_summary.csv) is a diagnostic with a teacher. A scored answer has to start by itself.

## The change

[PREFACE](preface.py) adds six live currents and 8,228 coefficients. In [the 384-history training course](fit_preface.py) only, the six role labels and turn boundaries tell the circuit which question has been asked and which observation starts the answer. The onset projection learns from 229,600 observations including 3,456 starts. The question projection sees 6,912 boundaries including 128 positive cases per role. Both use a ridge penalty of one millionth. A separate learned distribution of the first answer symbol for each role comes from those positive examples.

At a valid newline the learned question contacts inspect the 31 by 41 delayed currents. The first five positions provide start evidence. Both need an occupied first letter in the selected committed word. The smallest of these three levels ramps from zero at 0.60 to full at 0.80. The prior circuit continues to choose later symbols. This still relies on a controlled line format, explicit training labels and six hand-assigned roles. There is no look-up of a whole reply or incoming answer. This experiment does not use a screen.

[PREFACE R](preface_once.py) keeps every coefficient and spends the stored request on first use. The original version could reopen while spelling. For example, one response ended in “AsjYourive.” instead of “Asj.”. The correction clears the request and keeps the stored name.

## What is measured

Each fit has the original 96 histories, then 96 new names at lengths four and seven, a picture interleaved before the question, two held forms, a different untaught role, a different attribute, an empty history and a word deliberately erased after it was told. The erase intervention leaves the other old language state intact. A guessed name after an artificial erasure and one given on a genuinely empty history have different causes. Keep both visible.

[Answer counts](metrics/preface_answer.csv) include the parent, the revised model and a control that ignores contact occupancy. The [failure rows](metrics/preface_misses.csv) list wrong responses and out-of-place activations. [Fit measurements](metrics/preface_fit.csv) include the ten-step fresh-process replay after the question and before the answer. [Six-role histories](metrics/preface_six.csv) test interference on the real and imagined branches. All measurements are separate from physical typing. [SIGNET](SIGNET.md) tests whether the same contacts still help after the keyboard and hand are joined.

## Reproduce

Use the [command environment](COMMANDS.md), [ACCORD](ACCORD.md) and the earlier speech controls. Every run name must be new.

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u fit_preface.py --checkpoint "v2accord$s/accord_all.pt" --name "v2preface$s"
    & $py -I -B -u preface_once.py --checkpoint "v2preface$s/preface.pt" --name "v2prefacer$s"
    foreach ($p in "preface","prefacer") {
        $base="v2$p"
        $pt="$base$s/$p.pt"
        & $py -I -B -u preface_exam.py --checkpoint $pt --task original --name "$($base)original$s"
        & $py -I -B -u preface_exam.py --checkpoint $pt --task replay --previous "$($base)original$s" --name "$($base)replay$s"
        foreach ($t in "fresh","six") {
            & $py -I -B -u preface_exam.py --checkpoint $pt --task $t --name "$base$t$s"
        }
    }
}
& $py -I -B -u preface_scores.py
```

## Earlier names and drawings across fits

The [forced-letter diagnostic](metrics/initiate_summary.csv) had 96, 96 and 91 of 96 complete name replies before intervention. With the expected first letter supplied during the exam, or with the correct leading words, the same scenarios reached 96 in all three fits. Erasing the designated name contacts left 0/96 correct with either amount of prompting on every fit.

The [single-use initiation](metrics/preface_answer.csv) gave 96/96 on each fit for those questions, plus 96/96 on each for the older picture. It supplied its own first letter. Both the initial and revised versions also retained all 12 short answers and [passed the ten-step restart](metrics/preface_fit.csv). The wider question panel gave an early warning. On “Tell me” with new names the revised scores were 69/96, 96/96 and 96/96. When asked about age, the expected decline scored 0/96, 50/96 and 96/96, despite no inappropriate initiation pulse. All three declined all 96 questions about a genuinely untaught role. Artificial erasure after teaching elicited a decline just 0, 1 and 2 times, exactly as in the parent. Errors from the original language layers still reach speech. A declaration that the companion knows when to say it does not know would be premature.
