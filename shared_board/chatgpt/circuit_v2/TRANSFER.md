# Does a familiar word work in a new sentence?

The first WIDTH circuit could read “Paint red hall, green entry with pencil.” from pixels. It still refused every tool request with that construction. It had practised *Draw* in that construction. It had seen *Paint* in other instructions. The different opening mattered to its permission decision.

## The change

The previous circuit compresses the instruction to 40 numbers. When a word ends, its electrical contribution is added to the prior trace, rotated by nine positions and decayed by a factor of .99. A colour takes a common role in this phrase trace and keeps its actual value in another part of the same state. This lets the model recognise the same instruction with a different paint. Two small learned subspaces encode which requests authorise using the pencil or the brush.

The [practice procedure](verb_transfer.py) groups previously approved **two-colour** examples by the circuit's encoding of everything after the opening word. There were three different encodings. Only one pair of different opening words shared the rest of an instruction. These were *Draw* and *Paint*. The training program gives the model the boundary after the first word. It does not label those two words as interchangeable.

Given the difference between the opening currents, the known recurrent rule predicts its effect at the end of the request. Both relevant **tool** constructions left seven separator pulses. The propagated difference is one direction among the 40 currents. A fourth basis vector in each approved space lets a new request differ in that direction. There is no word replacement, special case for either spelling or extra scan at runtime. The whole paired training set supplies positive examples. Transferring the substitution to every example with the same delay is a design assumption. A different pair of same-length requests could exploit that assumption.

## Isolated decision

[Direct tests](transfer_test.py) use perfect symbols. All three fits use the same held combinations of shape nouns, pigment pair, order and requested tool. The two comparison models received the same examples. The second control propagated the difference through one extra separator. It has the same number of added coefficients as the candidate. The third column counts actual unauthorised decisions, so lower is better there.

| Transition | New openings correct, of 160 | Familiar forms correct, of 240 | Wrong permission, of 640 | Other new constructions correct, of 160 |
|---|---:|---:|---:|---:|
| Original, fits 1 / 2 / 3 | 0 / 0 / 0 | 240 / 240 / 240 | 0 / 0 / 0 | 0 / 0 / 0 |
| Extra rotation | 0 / 0 / 0 | 240 / 240 / 240 | 0 / 0 / 0 | 0 / 0 / 0 |
| Shared opening | 160 / 160 / 160 | 240 / 240 / 240 | 0 / 0 / 0 | 0 / 0 / 0 |

Both held patterns scored 80/80 with the new direction. One uses “and … in” and the other uses “with”. Questions, missing or repeated tools, negation, imagined actions, unknown tools, incorrect order, one pigment instead of two and an unsupported opening all stayed off. **Both** a new verb, *Make*, and dropping the conjunction were beyond this change. See the [full classes](metrics/verb_classes.csv) and [totals](metrics/verb_totals.csv). This direct test supplies letters to the language trace and grades the decision with a usable pair of tools assumed. A real movement requires a separate physical trial.

[RELATED](related.py) adds 80 stored coefficients and zero state. Its [packaging check](fit_related.py) repeats the solve using the old practice lists and matches its tensor digest. The new model has 5,009,543 active CFB parameters, 1,234,042 additions and 22,390 live values. Only the tool subspace tensor differs from DISTINGUISH, as recorded in [the comparison](metrics/verb_sources.csv). The [tool exam](WIDTH.md) runs with pixels and the full arm. Never substitute the table above for its [behavioural scores](metrics/width_panels.csv).

## Commands

Use [the local environment](COMMANDS.md) and distinct new private names for a repeat. The first two invocations reconstruct the internal projection test. The last two request paired simulator measurements. A command is not evidence of a completed panel.

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B -u transfer_test.py --checkpoint "v2distinguish$i/u001000.pt" --name "v2verbstudy$i"
    & $py -I -B -u fit_related.py --checkpoint "v2distinguish$i/u001000.pt" --fit "v2verbstudy$i" --name "v2related$i"
    foreach ($stage in 'distinguish','related') {
        & $py -I -B -u width_trials.py --checkpoint "v2$stage$i/u001000.pt" --split check --candidate $stage --device cuda --tests transfer --name "v2widthtrial$stage${i}checktransfer"
    }
}
& $py -I -B decision_scores.py
& $py -I -B width_scores.py
```

## Realised action on the same rendered request

In the [measured hand comparison](metrics/tool_transfer.csv) DISTINGUISH read 16/16 positive requests per fit and granted 0/16. RELATED read and completed 16/16 on each of 1, 2 and 3. That includes eight pencil and eight brush drawings with the demonstrated symbols and both pigments. Each produced 80 stable stroke starts. Both models declined the other 16 requests per fit. No guard supplied a positive event. My predicted residual movement error did not appear on this assignment. The failure on the reversed lesson remains separately recorded in [ARRIVE](ARRIVE.md).

Each pair shares all screen pixels, background, teaching chart, physical symbols, earlier questions and task roles. The [matched differences](metrics/tool_effects.csv) therefore isolate the added opening directions on these eight layouts. All three fits used the same cases. The result concerns a familiar word used in a different request. It says nothing about an arbitrary new verb or a new application. The next [longer instruction](OPEN.md) is assessed separately.
