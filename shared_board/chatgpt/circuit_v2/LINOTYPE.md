# Typing the author's own answer, one visible glyph at a time

The desk is a simulation. A single visit begins with a marked request. A mouse press opens the field and removes the original message. Any answer must emerge from the author through motion, contact, release and the resulting pixels. In this test there is no caller setting for whether to write a story, answer briefly or refrain.

The [slower state](linotype_cell.py) receives the marked panel once, then receives just the pieces whose characters have appeared in the editor. Between these updates it holds, while the [motor cells](keyway_cell.py) and the observed display advance. The actor retains one proposed piece and a 72-character tail to check the rolling text. An unchanged display postpones the writer, with a retry after the echo limit. A mismatched echo or stale frame stops this attempt. A completely uniform tail that would remain identical after a keystroke cannot be used as evidence of a new character. The full text belongs to the simulated environment and the grader. The companion cannot read their logs. No real operating system controls are included.

## Scope and shortcuts

* Same frozen [CUEBOOK](CUEBOOK.md) writer and gate as [MARQUEE](MARQUEE.md), one lane on CPU. A simulated 800 by 450 panel. The observer provides a calibration opportunity between a known font and a new one. The 95 visible glyph pairings stay in the actor's state. This is the [FOLDOUTR](FOLDOUTR.md) condition.
* The layout convention, line and key segmentation, markers for owner, focus, Shift and submit, keyboard character matching and confirmation protocol are engineered. The motor law comes from PORTHOLE. The actor receives RGB and age. The [simulator](linotype_world.py) supplies neither desired movements nor correct responses. The keys shuffle. Each printable character must be typed. A repeated character requires another contact.
* The original writer, language contacts and hand have separate training histories. The combined transition coordinates them at test time. This experiment cannot show that the coordination emerged from learning or that this same build can draw. No previous pen command is converted to an input. The simulator's submit control changes a local flag only.
* Each message starts an independent visit. Four writing requests and twelve related questions, eight old requests including silence. Compare ordinary delivery with first-contact loss and withdrawal while held on eight requests. Score the answer itself separately. The action check is a narrow match to stems from training. A successful stem can still occur in an implausible sentence.

## Reproduce

Use [the private research root](COMMANDS.md) with the paired CUEBOOK and PORTHOLE parents. Set `$a` to `barebriefbase`, `onceballadlarge` or `bareequalres` and `$i` to a seed in 1 through 3. The [examiner](linotype_run.py) records only to a local synthetic workspace, never to a window. Sample is an unscored compatibility check. Run exam and replay in separate processes, keeping snapshots private. Replay checks identical numerical actions and applied events from the start and after recovery, the state at ten subsequent ticks, final state and effect. Simulated button levels stay within the simulator.

```powershell
foreach ($phase in "sample","exam","replay") {
    & $py -I -B -u linotype_run.py $h $a $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
```

The pass marks and predictions are in [the preregistration](LEDGER.md). This is an ongoing study.
