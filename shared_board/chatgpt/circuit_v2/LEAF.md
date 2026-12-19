# A correction beyond the first 48 cells

A person can withdraw one of two changes before a companion replies. [The direct-language comparison](CLAUSE.md) addressed the tentative state. Here both the eye and keyboard have to work. The old display held 47 characters plus a mark saying when it was time to reply. A longer statement could not fit.

## The two factors

All four configurations have the exact weights of [FOLIO](FOLIO.md). They run one recurrent transition. All three fits retained the 12 short old questions, and the two neutral steps had zero difference on the original state.

| Version | Stop at the empty scanner | Hold reversible changes |
|---|---|---|
| FOLIO | No | No |
| PAGESTOP | Yes | No |
| ROLLBACK | No | Yes |
| LEAF | Yes | Yes |

[The end-of-sheet contact](leaf.py) uses the same finished-page charge used after a reply. If the ordinary scanner shifts beyond the last cell, reading stops until the page disappears. It can still observe the scene. There is no string comparison, page number, external cursor adjustment or new parameter. [The second change](clause.py) adds 693 live values. It holds the prior tentative name and uses the existing learned eligibility signal to withdraw a change. Neither variant sees the simulator's plan, desired words or time of page change. [Build records](metrics/leaf_fit.csv) compare the exact parent. Fit is used here to identify the original training seed. These derived versions have no gradient updates.

## How it is measured

[The simulator](leaf_world.py) gives 48 independent histories per fit. In each, the eye reads two ordinary marked messages and the keyboard should acknowledge both. From that same state it can receive four further messages, with a second assertion, a withdrawal of the first, or a withdrawal of the second that affects either a different role or the same role. A fifth branch repeats the first request outside the designated field. There should be no action or committed change on that request. Those alternatives are paired and do not count as new starts.

The first screen shows exactly 48 glyphs, with no answer marker. It lasts 72 ticks. The page changes on schedule even if the model missed a letter. The remaining glyphs and the answer cue use the next 160 ticks. The input surface is briefly blank as it changes. Physical body levels, entered letters, the pending draft and all model state continue. Two further questions follow on the same state, with identical question pixels for different desired answers. Earlier turns and both answers require native down and up events in the simulator.

The display uses the earlier known two-font cells, alignment marks, a fixed focus indicator and a stationary simulated body. A guard can refuse unauthorised events. Motion, buttons and wheel attempts are violations. The application clears its entry field for each new message. It does not clear the field during a page change. The examiner changes hidden validity and fault fields on a copy to check that identical observations give identical proposals and state. It checks row changes on every tick after the model runs, including before the first page turns. The committed name cannot change until the actual newline is read. There is no operating system input, cloud work or live visitor.

[Counts](leaf_scores.py) distinguish valid reads, the requested committed names, exact echoes in the application and acknowledgements. Acknowledging either newly accepted final fact is sufficient if both were accepted. An incorrect acknowledgement still fails the complete visit. A complete score requires the introductions too. An answer after a wrong or premature change cannot erase that incident. The registered marks and contrasts are in [the ledger](LEDGER.md). These are development cases.

## Commands

Use [the local environment](COMMANDS.md). These commands describe the test and require prepared donor files. Private output directories are exclusive.

```powershell
foreach ($s in 3,1,2) {
    $pt="v2folio$s/u001000.pt"
    & $py -I -B -u join_leaf.py --checkpoint $pt --name "v2leaves$s"
    foreach ($k in "folio","pagestop","rollback","leaf") {
        $source=if ($k -eq "folio") { $pt } else { "v2leaves$s/$k.pt" }
        & $py -I -B -u leaf_exam.py --device cuda --checkpoint $source --name "v2leafpanel$s$k"
    }
}
& $py -I -B -u leaf_scores.py
```
