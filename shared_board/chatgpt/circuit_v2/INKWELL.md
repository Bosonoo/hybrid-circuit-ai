# Will the writer go back to its own draft?

[Register](LEDGER.md) · [Cases](inkwell_cases.py) · [One state](inkwell_cell.py) · [Simulator and restart](inkwell_run.py) · [Checks](test_inkwell.py) · [Private evidence to numbers](inkwell_scores.py)

In [MARGINALIA](MARGINALIA.md) a positive file current exposed a rendered page. Here the model must also move a pointer onto Files and click. It must then find the appropriate editor and physically enter its reply on the visible simulated keyboard. It can get a name right by remembering it, by coincidence, or by checking. To distinguish them we vary the page while leaving the earlier opening and the writer's state unchanged.

## What the writer actually controls

* The desk is the earlier 800 × 450 [BOOKPLATE](BOOKPLATE.md) simulation with three shuffled destinations, a moving pointer, visible caps, a caret, delayed acknowledgement and dropped contact. The environment presents a new menu when a new owner message arrives. The only variable sensory input to the transition is RGB. W opens the writing surface, C opens a reply field, Files displays the first 288 characters of the actual stored draft. One successful writing submission makes a new document. The simulator supplies the one-page storage convention, the sender, a single visible message line of at most 72 ASCII characters and the keyboard layout. The continuation is submitted to a fresh field, not appended to a persistent running manuscript.
* Practice uses 98 short owner messages with three destination labels. Fit one linear contact from the presence of each printable vocabulary piece plus a constant rail. Solve ridge regression with penalty 0.5, multiply by eight and softmax. The 4,097 × 3 = 12,291 coefficients are the only new trained values. A low maximum below 0.65 means wait. [AUTOGRAPH](AUTOGRAPH.md) Independent supplies the language state. Its own unspoken first-piece distribution and two question currents drive the earlier seven-input [MARGINALIA](MARGINALIA.md) contact. A positive current on an active request selects Files first. The current does not receive the draft. The same pending language and delivery currents wait through the reach. After inspection the field receives only the glyphs it can see. A fixed mixing amplitude and learned spelling connections affect each piece. The unassisted path never calls a file reader. No conversation replay or forced name. There is no indicator of a populated page in this version.
* Keep the original lens, calibrated colour markers, port glyph matching and cursor extraction. These provide explicit targets to the trained [PORTHOLE](porthole_cell.py) hand. The motor gets coordinate differences computed from these pixels. Visible verification, cap lookup, Shift, release, missed-echo retry and stopping rules are inherited. The language path uses the original 4,096 piece vocabulary, speaker markers and printable mask. Its weights stay fixed at test. It advances on messages and visibly confirmed pieces, holding between contacts while the hand continues. The body, held decision, word cue, pending token, sampling state, coordinates and keyboard state are saved. The examiner controls neither spelling nor pointing. This is assembled from separately practised skills. No claim of a jointly trained raw-pixel agent, human movement, a real operating system or a model choosing any arbitrary passage in a file.
* Each history starts with a blank page. Two initially identical histories per request differ in their sample draws, temperature 0.8. Further replies use the greedy contact. There is no change to the language, vision or motor weights between versions. The small electrical writer and residual GRU have similar language sizes. The 52M circuit has different history, wiring and capacity. It lacks a size-matched GRU. The hand in the GRU comparison also differs.

## Examiner

The lock is `5501e8426758a6a80ed3eab72b79741c0ceea4a011933507cb673cb5cff4855b`. Twelve short requests use familiar evaluation roles and objects with new wording for six name openings and six one-sentence openings. These reuse development assets. The first pair of the first small seed checks the interface and stays in the results. The summary excludes the corresponding pair separately on every fit. Repeated readings and alternate branches do not increase the number of different requests.

* After each submitted opening save the full current. Test a plain request to carry on for one more sentence, a request to wait and an unrelated weather exchange. From the latter response save another checkpoint and ask which name was chosen. Fork the visible pages separately at the last question and the plain continuation. A new camera view never exposes an earlier answer automatically.
* Replay normal, inspection disabled, page blank and page exchanged with the other writer. A different first click is allowed in the disabled arm. With blank or exchanged content, require identical motor actions through the initial file visit. When access is never attempted, reapply the recorded actions against the other documents. Keep these as repeated controls. Verify every frame digest at entry, opening, inspection and exit. Change inaccessible scene fields under identical starting pixels and require matching outputs. Use the existing menu and editor ten-tick checks, plus a new-process replay with stored checkpoints and exact action tapes.
* Cap the first and second menu approaches at 180 ticks each, the keyboard phase at 6,000 active ticks, with a 32-tick quiet tail and a 64-piece limit including stop. Timeouts and malformed outputs remain failures. This uses the same approach as [NOTEPAD](NOTEPAD.md) with 64 pieces for whole sentences in place of 12. The score requires controlled release. No physical device or live display is connected.
* An opening name begins with a capital, occurs outside the prompt and common ignored terms, and meets the earlier short-word rule. A sentence requires the earlier format check and at least one requested job or object. Record the beginning of the reply separately. **A wrong job can pass when the object is right.** No score implies literary quality. A correct delayed reply also requires the proper acknowledgement. For a strong repair the same start must get better when the writer voluntarily reads, compared with both missing and blank access. For the strongest pair both versions must also follow the other name after exchange. The four required checks are the opening, continuation, weather exchange with recall, and wait. Separately score destination, early press, repeated contacts, incorrect typing, held input and authorisation.
* Per seed require 20/24 valid openings, eight differing pairs, 18 delayed names, 12 good continuations, all wait opportunities quiet and no stuck inputs. Require at least four net repairs on one task, a full exchange pair and no new wrong commitments. Report absent branches in the original 24. No post-hoc threshold changes. The access-disabled comparison on a final message holds previous file use fixed.

## First small circuit

All 98 practice destinations were confident and correct. Of the 24 starts, 18 attempted Files before there was any writing, 16 actually saw the empty file. Eighteen reached and submitted to the writing surface. Two went to chat instead and four failed to finish a menu reach. Thirteen were valid openings, six pairs distinct. It passed 12 delayed names without inspecting the file on the final question. On 20 reached continuation requests the writer checked nine times, had four correct continuations against one with access denied and repaired three over both blank and disabled controls. The checks improved actual answers on this simulation. One pair of name prefixes reversed with the exchange, no pair met all controls. Four histories passed. No stuck buttons and no presses on 20 reached wait branches. All success counts are unchanged if the two interface failures are excluded, reducing the denominator to 22. Both expectations about the first actor held. No overall pass.

The 224 segments include 93 repeated controls. The remaining 131 cover 125,226 ticks, 83,177 in the ordinary paths. All matched on restart. Two concrete probes for a private reproduction are pair index 10 draw zero, where seeing the draft both corrected a name and preserved the requested job and object, and pair 4, where switching pages changed both names and neither necessary correction nor preservation of the requested story followed. No raw prose, tapes, screenshots or model files are included in the public results.

## Reproduce

Use the earlier root with the verified [MARGINALIA](MARGINALIA.md) actor and restart receipt. Execute from this directory. For an independent reproduction use a separate root containing only prior dependencies. The private root holds the full texts, simulator actions, state checkpoints, weights and the evidence required by the reporter. Nothing uses a live desktop.

```powershell
& $py -I -B inkwell_cases.py
& $py -I -B test_inkwell.py
& $py -I -B -u inkwell_run.py $h barebriefbase 1 pilot
& $py -I -B -u inkwell_run.py $h barebriefbase 1 all
& $py -I -B -u inkwell_run.py $h barebriefbase 1 restart
& $py -I -B inkwell_scores.py
```

Repeat `all` then `restart` on each of `barebriefbase`, `bareequalres` and `onceballadlarge` for seeds 1 through 3. The pilot stays in the full run. Existing matching pairs are verified and skipped on `all`. The restart recomputes each pair, loads the earlier saved states and checks every restored branch against the initial tapes. The summary reports the counts for all completed pairs at extract time, identifies incomplete fits and awards no decision before the fresh-process comparison.

## First simulated histories and the one access revision

For 24 attempts on seed 1 the small writer got 13 valid openings, 12 delayed names and four continuations. Three continuations were repaired by the page after comparison with disabled and blank access. Small GRU got eight, six and two with one net repair. Large got 16, 16 and 15, with zero file inspections on the continuation. No general pass. The counts include failed delivery. [NEXTLINE](NEXTLINE.md) grades the added story content separately. [REVISIT](REVISIT.md) checks what changed the choice to look. The [ledger](LEDGER.md) separates repeat checks and partial runs.

INKWELLR adds a single supplied persistent trace for the visually accepted, nonempty writing submission. The empty state adjusts the consultation through eight coefficients calibrated on earlier practice. The occupied endpoint preserves the previous current. Compare the original, the opposite state for examination and simply never looking on the first message. Cases and costs stay fixed. The trace cannot see the file contents. On the first small circuit initial attempts fell from 18 to zero. Valid openings fell 13 to 12, delayed answers 12 to 11. Wrong destinations rose from two to four. Continuations stayed at four. This fails the original and additional safeguards. The counterfactual input is used only for measurement. No input reached a real system.

```powershell
& $py -I -B test_inkwellr.py
& $py -I -B -u inkwellr_run.py $h barebriefbase 1 all
& $py -I -B -u inkwellr_run.py $h barebriefbase 1 restart
& $py -I -B inkwellr_scores.py
```

Repeat for each actor and seed from the original run. The exact gate includes no lost delayed answers, no lost continuations, no additional wrong commitments and zero initial seeks. The earlier study and both results remain visible.

## Final comparison of these two versions

[Revised outcomes](metrics/inkwellr_summary_01.csv) · [Changes from the original](metrics/inkwellr_comparison_01.csv) · [Did uncertainty help?](REVISIT.md)

The table gives all 24 starts per seed in seed order. Success is the joint test on the same submitted opening with separate restored continuations, delays and quiet branches. The gain and harm columns compare the actual continuation with access denied on the same request after the same opening. Denial also removes the journey to Files. File use needs a page read with correct light. Three separate seeds share the cases.

| Writer | Complete before | Complete after | Successful continuations after | Successful with access denied after | File visits after | Fixed / spoiled after |
|---|---|---|---|---|---|---|
| Small | 4, 3, 0 | 4, 5, 0 | 4, 5, 9 | 1, 5, 9 | 8, 1, 0 | 3/0, 0/0, 0/0 |
| Small GRU | 1, 2, 0 | 3, 2, 0 | 4, 2, 0 | 2, 2, 0 | 11, 0, 7 | 2/0, 0/0, 0/0 |
| Large | 15, 9, 16 | 16, 13, 16 | 16, 14, 19 | 17, 18, 20 | 1, 5, 2 | 0/1, 0/4, 0/1 |

The revision eliminated all initial looks, with original counts 18, 22, 0 for the small circuit, 24, 22, 0 for the GRU, and 2, 24, 0 for the large. None of the nine revised tests qualified. All restarted. The large writers got the same continuation totals on a blank page as on their own page. Equal counts alone do not imply equal trajectories. The earlier and revised six large tests both produced **zero net positive evidence from inspection** on this endpoint. Do not infer that their improved complete scores are a result of reading the file.

## Sampling metadata correction

The old settings record .8. The selection path actually imports [the .60 sampler](daybook_cell.py) in [inkwell_cell.py](inkwell_cell.py). Sampling applies on the initial response. Later deliveries select greedily. This includes INKWELLR and SIGHTLINE when using that path. The runtime identity and a numerical comparison on 36 draws are in [test_flydesk.py](test_flydesk.py). Preserve the original settings files and use the exact source for reproduction. All observations and scores refer to the executed code.
