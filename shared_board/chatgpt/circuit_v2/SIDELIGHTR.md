# Can the writer recognise the right moment from what it expects to say?

[Registration and outcomes](LEDGER.md) · [Three contacts](sidelightr_cell.py) · [Fit and repeat](sidelightr_fit.py) · [Free writing](sidelightr_open.py) · [Restart](sidelightr_run.py) · [Lesson results](sidelightr_scores.py) · [Free results](sidelightr_read_scores.py) · [Word-boundary audit](PENLIFT.md)

One revision to [SIDELIGHT](SIDELIGHT.md). A model can be equally uncertain about the next name or about the end of a verb. Its first fourteen summary signals have little information about *which* words are likely. From the writer's own 4,096-piece embedding take the first 64 coordinates, normalise each row, and take their mean weighted by the masked temperature-one word distribution. Add those 64 values to the timing contact. Keep the old fourteen inputs. Test a second 79-coefficient fit with a fixed permutation of the allowed rows, salt 8017415. Random codes can still identify words. This control tests the association to the trained coordinates. Reproduce the previous fifteen-coefficient result separately, including hashes of all practice features. All fits use the same frozen writers.

Keep the extra teaching signals, paragraph counts, cost of one per wrong request and conservative tie break in SIDELIGHT. Compare the first 48 guided checks and 48 variants with new subject and distractor contexts. These share histories. A hit means the *first* threshold crossing was exactly before the specified word. Require 12 of 24 in both, with at most two false alarms per set. An advantage also needs four additional hits relative to both alternatives, with no more false looks, on each seed. Neither supplied paragraph is evidence of autonomous checking.

For actual writing preserve both [MIDSTREAM](MIDSTREAM.md) requests and random streams. One requested view can arrive during the response without any owner signal then. Only the first 288 characters of the writer's own document at the request are rendered. The contents of the comparison draft never reach the active run. Compare immediate word completions from a saved pre-view state. For longer-term effects compare the actual complete response to the same no-view start. Require exact repetition of the short branches after a fresh-process restore. A learned threshold of one means mathematical abstention. Cite its original response and hashes instead of presenting it as new writing. The apparatus supplies a simulated light port, fixed view extent, spelling and release mechanism and device service. No hand control, desktop or independent navigation in this test.

## First readout

First large seed, 24 positive sites per guided condition. Original, scrambled and expected-word contacts chose thresholds 1, .35, .55. Hits and false alarms were 0 and 0, 2 and 3, 1 and 0. On the alternate contexts, 0 and 0, 0 and 4, 0 and 0. Average precision on the original set went from .0221 to .1908, below the scrambled .2281. The first small circuit made 2 hits and 13 false looks, then 0 and 5. Predicted improvement on at least one large fit observed. All these gates failed.

The large writer using expected-word signals checked 5 of 24 two-turn continuations and 12 of 24 one-turn stories. It changed every one of those 17 replies. In the one-turn set three new local mentions of the original word appeared, and the follow-up on the name improved by one, from 8 to 9. The object dropped by two, from 16 to 14. The strict check and whole story scores were zero in both sets. Prefix replay matched. One check reused a name the writer gave to an object in its first sentence. The opening began with an article, so this illustration falls outside the name test. The writer later supplied a different character's name. A word can influence a passage without surviving the rest of that passage.

## Reproduction

See [SIDELIGHT](SIDELIGHT.md) for prerequisites. Repeat with the three Independent actors and seeds 1 to 3. Only the small circuit has a comparable GRU. On mathematical abstention the restart command checks the reference again.

```powershell
python -I -B test_sidelightr.py
python -I -B sidelightr_fit.py $h onceballadlarge 1
python -I -B sidelightr_fit.py $h onceballadlarge 1 --restart
foreach ($arm in 'lexical','scramble') {
    foreach ($part in 'carry','fresh') {
        python -I -B sidelightr_run.py $h onceballadlarge 1 $arm $part
        python -I -B sidelightr_run.py $h onceballadlarge 1 $arm $part --restart
    }
}
```

## Control with word coordinates permuted

On the first large actor it made four checks on the continuations, two apparent word gains, one strict local transfer, 21/24 name and 18/24 object follow-ups. After 155 emitted pieces one of these checks changed a pronoun to the first name. Switching the page changed it to the second name. The writer remembered the original at the end even without access. The job had changed at the start. It stopped far short of 1,200 words. The scrambled map leaves identities at distinct locations and is no guarantee of no usable word signal.

With a single request the same scrambled contact made 13 checks in 1,140 eligible positions, two apparent word gains, no strict transfer, 9/24 name and 14/24 item follow-ups. All 48 attempts failed the full test. Both saved branches checked in another process. [MOMENT](MOMENT.md) looks at the reason for consulting the page and [PENLIFT](PENLIFT.md) checks whether an inspection interrupted a word. The control's private reading copy uses the stem `when_the_writer_checks_control_52_1` and last argument `scramble`. Its 48 starts include all 17 checks.
