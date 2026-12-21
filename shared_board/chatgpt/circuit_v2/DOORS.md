# Can better permission decisions be enough?

[The fitted writer](INVITE.md) · [Registration](LEDGER.md) · [Totals](metrics/doors_totals.csv) · [Question breakdown](metrics/doors_forms.csv) · [Recount](doors.py)

A user can ask for the right name and also use almost the same words when asking the assistant to wait. Knowing it should respond still leaves an important choice. Does the writer already know the name or should it first check the file?

## A limitation we can calculate without another fit

The acting circuit sends four nonnegative currents to Write, Chat, Wait and Files. Call them `w, c, q, f`. INVITE leaves `w` fixed and moves some of `q` to or from the sum of `c` and `f`. It preserves the ratio of Chat to Files. Therefore, if that sum has support, perfect permission alone could at most give Chat `(c+q+f) × c/(c+f)` and Files `(c+q+f) × f/(c+f)`. If the sum is below 10⁻³⁰ both levels remain unchanged. Above that cutoff allow the limiting gate values even if they would need infinite logits.

Use those limits and the 0.65 action threshold. The examiner knows separately whether a correct spelling and stop are available from the direct state and after an offered page. Give credit if a good source can reach the threshold. A more generous second examiner may reassign all the available mass between those two sources. For a paired refusal require the fixed Write level to allow silence and the denial to be observed. The calculation gives a 0.00001 allowance at the boundary. Missing positive records are failures. The formulas are ceilings **on the recorded proposal test at the same state**. They give no credit for reading a different document, moving the hand, typing or carrying out a command. The policy never has this examiner.

## First small writer

Of 288 requested answers, all 288 offered pages could supply a correct word in a copy of the spelling circuit. Only 28 direct forecasts were right. Perfectly adjusting willingness to answer could at most give **122** right on these states. The required 80% takes 231. All 288 denials could in principle stay silent. There was no threshold case inside the allowance.

| Version | Projected correct | Correct with a quiet denial | Best with preserved ratio | Best with separate source choice | Scheduled physical pairs |
|---|---:|---:|---:|---:|---:|
| Before invitation lesson | 73 | 55 | 122 | 288 | 10 of 48 |
| Invitation lesson | 95 | 49 | 122 | 288 | 10 of 48 |
| Reassigned lesson | 0 | 0 | 122 | 288 | 0 of 48 |

The fitted model missed 193 positive responses. At most 27 of these could be fixed by permission alone. Another 166 are inaccessible with that split. In 163 of those the offered page could repair a wrong direct spelling. Both predictions held on this fit. Controls and subsequent seeds must be read separately. Opening a file indiscriminately can look excellent on this set, where it is accurate. [Stale pages](PAPERTRAIL.md) show why such a strategy would be unsafe.

Run `python -I -B doors.py` to check the tables or add `--build` to refresh them after grading INVITE. Then use `python -I -B test_doors.py`. These are public records, including every scheduled trial. In-progress versions enter this ceiling only once all paired screens and their totals agree.
