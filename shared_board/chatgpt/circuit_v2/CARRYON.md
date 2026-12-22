# Can the same writer resume after a conversation?

In [FLYDESKR](FLYDESKR.md) we had two histories from the same opening. In one the writer received a request to continue. In another the owner interrupted, asking for a short acknowledgment before asking about the name. Joining the visible conversation to the continuation directly tests resumption.

[Register](LEDGER.md) · [Hand and restored simulator](carryon_run.py) · [Outcome tests](test_carryon.py) · [Counting](carryon_scores.py) · [Earlier paired scenes](flydesk_cases.py)

## A single visit

1. Verify the actual earlier start and the owner's comment about tomorrow's weather. Recover the saved author, electrical contacts, keyboard, pen, screen document and cursor after the actual reply. An unanswered or failed start remains in the denominator.
2. Present the same one-sentence continuation request as in the uninterrupted comparison. No one supplies the name or asks the writer to look. Let the writer choose whether to approach Files. A correct answer starts with its chosen name, contains a related sentence and avoids the rival name.
3. After the writer types the continuation, ask for the name. This particular simulated editor replaces the old document when the writer submits a line. The only document available is the one the writer really left there. Save and independently restore the state after continuing. After the name reply ask for quiet.
4. Replay every movement in a fresh simulator and compare physical consequences. Verify every original segment and stored state by digest. Reproduce the visit independently from the saved earlier state. The initial position of the hand may differ after an interruption. This can affect motion, while the desire to inspect is measured before it.

Only the ordinary branch counts for a full visit. At the same question, deny the file, show blank paper, substitute the other author's draft or require an inspection. An action tape is reused only when access cannot distinguish the two conditions and the examination verifies the same consequences. The examiner sees successful deliveries and identifies the two choices. The actor sees a marked simulator with a calibrated alphabet, a visible keyboard and ordinary application controls. No key injection, physical desktop or real file is involved.

## Separate promises

**Initiative.** Four strict recoveries, at least two after opening with a sentence, one on both paired drafts, at most one lost answer and two units of benefit over both constant policies at a cost of 0.1 per call. Strict requires a successful view, correct name and related sentence, failure when denied and on blank, and the opposite valid name and related sentence with the exchanged opening.

**Selectivity.** Keep the same draft, request, correct interruption reply and unchanged paper. Compare the benefit of a view before and after interruption. Where it helps on only one side, does the model request it on just that side? Require four such contrasts, choosing well in at least half and at least two more helpful than wrong choices.

**End to end.** All 24 starts count. Require 20 openings, eight distinct pairs, 20 acknowledgments, 20 continuations, 20 subsequent names and 20 whole histories, silence when requested and no wrong destinations, wrong contacts, double or early submissions or stuck inputs. Separately apply [the novelty screen](NOVELLINE.md) to both versions of a strict continuation. Require two passing examples including a full-sentence opening. Word novelty does not establish a good story. The same authors and requests recur. No new training or large matched GRU.

```powershell
& $py -I -B test_carryon.py
& $py -I -B -u carryon_run.py $h onceballadlarge 1 pilot
& $py -I -B -u carryon_run.py $h onceballadlarge 1 all
& $py -I -B -u carryon_run.py $h onceballadlarge 1 restart
& $py -I -B carryon_scores.py
```

## First full visit from the large writer

All 12 pairs repeated from saved states. Of 24 starts, 19 opening choices were valid and nine pairs had two distinct valid choices. One opening failed to reach the interruption. All 23 writers reaching it supplied the requested acknowledgment. The page was the same on return.

On these same 24 starts, 16 delivered an appropriate next sentence immediately. After the interruption only three did. Two succeeded with access denied, two with a blank document and twelve under compulsory inspection. The writer proposed and executed just three inspections. One strict repair survived the blank, swapped and denied controls. It followed a full-sentence opening. It produced no strict pair of unfamiliar sentences. One of four changes in the usefulness of looking produced the right change in choice.

It later delivered 19 correct names and stayed quiet on all 23 opportunities. Only **3 of 24 whole visits** passed. No wrong target or contact was recorded on those ordinary paths. That is 1,580 attempted contacts and 57,907 ticks across the assignment, including incomplete visits. The display still uses the supplied marked layout, lettering conventions and separately taught components. See [POSTLUDE](POSTLUDE.md) for what the current lost and [CARRYONR](CARRYONR.md) for the one revision.
