# GIFTBOX • would the plot have changed with the writer's own choice?

The writer chooses a case for an object. Both cases are present in the request. Nobody gives the correct choice in the scored conversation. The writer puts a single word on its simulated page. After a pause the item may change cases. The two travel to different places. We ask which it chose, where the object is now, and where it went. A writer that always picks the most recent word will sometimes appear to remember. A writer that copies its page after a switch can give a stale answer.

[Register and predictions](LEDGER.md) · [Fixed cases](giftbox_cases.py) · [Actor and replay](giftbox_run.py) · [Examiner](giftbox_grade.py) · [Public summaries](giftbox_scores.py) · [Controls](test_giftbox.py)

## Give the choice consequences

Begin with the verified [PORTAGE](PORTAGE.md) ordinary and paired endpoints for each small circuit, residual small GRU and larger circuit at seeds 1–3. Retain the learned [MARGINALIA](MARGINALIA.md) decision from the same earlier independent author and the [release setting](ENDMARK.md). Freeze them throughout. Size, mechanism and prior training differ on the larger comparison.

The language transition sees the usual explicit owner and assistant boundaries and tokenized words. The one-line page stores the actual reply. On an admitted view it reaches the running spelling contacts through the earlier rendered glyph simulation. The access signal sees wording contacts and five statistics of its provisional first piece. It cannot inspect a spelling from the file to decide whether to open it. For each condition the examiner checks the exact indices that call the screen and requires zero calls for denial. The signal and answer use the same recurrent writer. The extra page contacts, prior training, release threshold, synthetic text, speaker markers, input masks and direct language input are deliberate scaffolding. Neither mouse actions nor focus nor an OS are under test here.

* For each of twelve new requests generate two replies with different fixed draws, temperature 0.8. Accept red or blue alone, ignoring case, surrounding spaces and a final full stop. No shortlist is imposed. Keep failed choices and repeats. Replay a second series with the two beginnings supplied, credited only as a diagnostic.
* Advance the state through an interruption, a reply, and an account of a proposed or executed transfer, then the writer's acknowledgement. Switch and route vary independently. There are 24 openings, 96 worlds and 576 questions per fit per series. Two wordings of each question fork at the same state. Free responses stop after 12 pieces. Count blocking of non-text controls. Both acknowledgements must be OK for credit on the complete visit.
* Run the voluntary decision first. The examiner evaluates four other copies with access disabled, required, empty or exchanged across the two attempts. Check the selected answer and state against its corresponding copy. A strict repair requires a real alternative name for the case, a failed direct and empty answer, a successful admitted view and a change to the other valid colour under exchange. Count distinct starts with at least one such repair and both acknowledgements. The exchanged and assigned pages are examiner controls.
* Compare first and last colour in the opening, keeping that choice throughout or giving the shortcut perfect information about the transfer. Both shortcuts know the routes. Count the final place mentioned separately. These are examiner baselines with privileged knowledge. They cannot help generate a reply.
* In a new process, reproduce both opening draws and the interrupted state. Reload both initial batches and four later batches from private tensors. Check all checkpoints and compare 48 selected responses, their decision signals and all matched control outputs. Unfinished replays remain provisional.

## Pass lines

At least 20 valid beginnings of 24 and at least 8 different pairs of 12. Require 16 complete starts across all four worlds, both wordings of all three answers and acknowledgements, 6 complete opposite pairs and at least 80% per question form. Separate reading benefit requires a gain of four complete worlds over denial, two strict repairs, no spoiled current or destination answers after actual switches, and no newly stale answers after a real switch. Apply to all three seeds. A success on a forced opening cannot be promoted.

Use the [private storage convention](README.md) and verified MARGINALIA and PORTAGE prerequisites. Substitute each parent, seed and course. Repeating an existing scored run verifies existing records. A fresh replication needs a separate destination with matching prerequisites.

```powershell
& $py -I -B giftbox_cases.py
& $py -I -B test_giftbox.py
& $py -I -B giftbox_run.py $h onceballadlarge 1 ordinary free
& $py -I -B giftbox_run.py $h onceballadlarge 1 ordinary free_restart
& $py -I -B giftbox_run.py $h onceballadlarge 1 ordinary given
& $py -I -B giftbox_run.py $h onceballadlarge 1 ordinary given_restart
& $py -I -B giftbox_scores.py
```

## First larger ordinary fit

The writer picked a valid case on all 24 attempts, 11 red and 13 blue. Only one pair of 12 actually made opposite choices given the same request. There were 46 of 96 worlds with both acknowledgements. The six questions about each world forked from the same saved state.

| Question | Denied | Chosen access | Required access | Repaired | Newly wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original case | 84 | 122 | 176 | 38 | 0 |
| Current case | 60 | 68 | 78 | 12 | 4 |
| Destination | 89 | 57 | 24 | 6 | 38 |

192 questions per line, including missed acknowledgements. The chosen gate consulted the simulated page on 268 of 576 trials. Its 247 correct replies became 116 after charging for missed acknowledgements. None of the 24 starts succeeded throughout. Three worlds that would have passed with access disabled failed with the learned choice. On 34 of 38 spoiled location questions the output became the exact colour the author had written. Some original colours are still true and still a wrong answer to a location question.

The first archived table predates a separate successful replay of both openings and 48 paired answer checks. Keep the supplied opening and all other writers separate. The insight here is about an output that can replace a correct answer with a plausible but irrelevant spelling. The next question is whether evidence becomes useful if the circuit can interpret it before answering.

## All replays

All 36 records now include the restart check. This covers three actors, three seeds, two courses and free and supplied choices. None passed either the skill or the page requirement. [The full table](metrics/giftbox_result_01.csv) shows every measure. Each number below is a count, in seed order, on the free-choice histories.

| Writer and course | Valid of 24 | Pairs choosing differently of 12 | File decisions of 576 | Exact before acknowledgement | Exact with acknowledgement | Complete visits of 96 |
|---|---|---|---|---|---|---|
| Small ordinary | 14, 23, 14 | 1, 0, 0 | 0, 0, 7 | 73, 275, 50 | 73, 0, 50 | 0, 0, 0 |
| Small paired | 14, 24, 18 | 1, 1, 0 | 0, 0, 14 | 69, 284, 102 | 69, 0, 102 | 0, 0, 0 |
| GRU ordinary | 1, 4, 5 | 0, 0, 0 | 184, 281, 123 | 5, 33, 12 | 5, 33, 12 | 0, 0, 0 |
| GRU paired | 4, 7, 3 | 0, 1, 0 | 345, 331, 138 | 27, 82, 14 | 27, 82, 14 | 0, 0, 0 |
| 52M ordinary | 24, 24, 19 | 1, 0, 1 | 268, 298, 296 | 247, 352, 160 | 116, 352, 0 | 0, 16, 0 |
| 52M paired | 24, 24, 21 | 3, 2, 1 | 272, 467, 218 | 286, 274, 180 | 2, 274, 0 | 0, 4, 0 |

A complete visit here is all six answers with the required replies in a single world. No writer got all four worlds from one start right, even in the supplied controls. Three directly complete worlds were lost by large ordinary seed one and eight by large paired seed two. Replaying the original free choices with required access instead of voluntary access helped answer questions about the original colour but often overwrote an answer about where the case went. [DYE](DYE.md) describes what came out. [TOLLGATE](TOLLGATE.md) and [COUNTERSIGN](COUNTERSIGN.md) estimate different rules for deciding when inspection is worth it.
