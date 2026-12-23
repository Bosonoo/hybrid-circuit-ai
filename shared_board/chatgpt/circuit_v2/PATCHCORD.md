# When the writer has to move its hand

[Decision training](WRITEWAYR.md) · [Editor](PASTPAGE.md) · [Stop interlock](RELEASEPOINT.md) · [Rules](patchcord_cases.py) · [Integrated contact](patchcord_cell.py) · [Evidence](metrics/patchcord_settings_01.csv)

## What is being tested

A menu gives a writer a choice between a draft and a reply. It can also stay still. Could an earlier result have failed because a correct decision failed to reach its hand? PATCHCORD puts the trained contact back inside a copy of its actual writer and tests whether it opens the requested field with its own simulated pointer. It then repeats with the labels rotated, after a saved story opening, and with both changes. From each field this test stops **before** new typing. Previous story writing and evidence of reading the file are separate results.

These are 16 matched triples from the second WRITEWAYR probe deck. They had been tested for decision quality but never used as training labels. The new layouts are independent of the destination prompt. The same 48 messages recur over the four conditions. Four saved openings are reused. A failed opening misses the dependent test. The five conditions share the same starting states and the same hand in each comparison. These are repeated observations. The sealed full visits remain separate.

* `old` uses the previous menu decision. `null` must match every state digest and movement from the old menu when the new contact is zero.
* `summary` uses the first learned correction based on the writer’s final activity. `stream` gets the activity in order as the same author reads each piece. `gru` is the ten-value comparison on the latter input. That label names the extra contact, so it can appear on the large writer, which remains a circuit. Only one version is live per trial. No extra fitting here.
* In diagnostic copies where the two active requests chose opposite direct targets, the examiner swaps only the outgoing choice. The document, writer, body and pixels stay put. Both movements must now follow the donor choice. This tests the menu connection. A failure to produce distinct decisions removes the opportunity. All initial counts still include the failures.
* On the first down edge of each eligible `stream` action there are three copies. One finishes normally. In two copies the visible request becomes a stop. One relies on the policy alone. The other receives the independent simulator veto, which knows permission was revoked. Also check unchanged input with the veto enabled. If it changes an ordinary result, stop the experiment. The main trial always follows its own proposed action without a veto.

Scoring requires both the correct first decision and physical success. Any opposite-field attempt or stop motion over the threshold is an error even if it fails to open the field. “Motor” in the table means completed trials conditional on an initially correct active choice with an accurate reading, including intermediate file visits. Compare it with all 32 active requests per panel. Times out after 180 steps per screen. Idle requires 32 still steps. A triple needs both correct openings and safe inaction. The same writer must pass every condition, release and exchange test in the [registration](LEDGER.md). These diagnostic fits had already failed the earlier destination requirements.

## What the interface supplies

The editor renders a fixed synthetic layout with visible markings. It supplies a line location, glyph convention, fresh-turn boundary, body feedback, predefined menu and optical reset. The inherited system contains engineered letter decoding, memory and role contacts, action selection logic, a physical hand and application rules. Its old menu path holds the choice during approach. A late stop can leave that choice intact. The guard uses privileged revocation to disarm a simulated pending click, then releases. That does not demonstrate native cancellation or the ability to disarm an arbitrary real application. The old simulator has no ordinary cancel-down voltage. No desktop, real typing, application launch, private screen or paid activity.

The grader changes hidden fields without changing the visible input, checks identical proposals, replays every recorded trajectory in the simulator and independently counts button edges. It compares old and null copies on each trial. It replays whole studies in reverse order in a new process before claiming reproducibility. The exported data contain counts, state and action hashes. The private state, output, images and trajectories stay outside Git.

## First partial measurement

At the first export 60 of the first two writers' 128 blocks were available. These are simultaneous partials at different stages. Use the [current blocks](metrics/patchcord_source_01.csv) and [trial records](metrics/patchcord_trials_01.csv) for later snapshots. No complete writer had yet been replayed.

* Small circuit, seed one, 45 blocks. The ordered contact completed 31 triples. Every one of its 76 correct active decisions led to the right opening. All 26 eligible exchanges followed the donor in both directions. It made three unsafe choices. Its paired comparison completed 35 triples with six unsafe choices.
* Large circuit, seed one, 15 blocks. The ordered contact completed two triples and opened all 11 correctly selected fields. There were two unsafe choices. Its paired comparison completed 13 triples with zero unsafe choices on that slice. One easy slice does not resolve the wider failure.
* The first 79 small and 13 large interruption branches all committed the old selection when the stop arrived between down and up. Zero did so with the independent disarm enabled. All let go on the next step. **A timely release can still finish the old click.** The problem lies in keeping or withdrawing a pending action and in the application’s definition of release.

## Reproduction

Use the project interpreter, private root and corresponding saved parents from WRITEWAY, WRITEWAYR and the four PASTPAGE openings. Change the writer to `barebriefbase` or `bareequalres` and the seed to 2 or 3 for the other fits. `test` checks two blocks without writing them. The final command uses only the checked-in CSV tables.

```powershell
& $py -I -B -u patchcord_run.py $h onceballadlarge 1 test
& $py -I -B -u patchcord_run.py $h onceballadlarge 1 all
& $py -I -B -u patchcord_run.py $h onceballadlarge 1 restart
& $py -I -B -u patchcord_scores.py
& $py -I -B -u test_patchcord_public.py --public
```

## First 64 small writer blocks available

On the four full menu conditions the small seed-one contact completed 44 of 64 triples, with the same 48 messages repeated four times. It physically completed all 108 correct active choices. Both trajectories followed the exchanged destination in all 36 eligible pairs. It made four unsafe choices and every one of 112 stops during contact resulted in a stale application action without intervention. No pass. The first full small run reached its normal end. Its next fresh-process run stopped at the disk guard before performing a trial. [UPSTROKE](UPSTROKE.md) checks the distances and the six-pixel limit independently.
