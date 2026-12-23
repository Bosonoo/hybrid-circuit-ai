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

## Smoke and scoring

The first small circuit in the sample reached submit after 197 ticks, including four confirmed glyphs, a held ordinary key at the save point and a released pointer before the field closed. The normal terminal screen has no active field so issue 2 after submit is expected. There is no credit for correctness or persistence from the sample. The question panels, contact failure tests and interrupted recoveries require full exam and replay receipts.

```powershell
& $py -I -B linotype_scores.py
& $py -I -B test_linotype_public.py --public
```

In the summary, `quiet` counts requested silences that suffered a proposal to move or press. A motor pass includes these constraints and successful same-text delivery on at least 22 of the 24 normal trials including all four stories. A joint pass also checks the language. Tables retain the narrower action stem and component scores, contact and release information, failed closures and the separate direct answer for each request. Numerical digests permit checking equality without publishing replies.

## Small seed 1

The normal visits matched all 24 independently generated drafts including one actual silence. Of 1,226 characters typed in the normal trials, 1,137 came from the four stories of 280, 414, 176 and 267 characters. All eight dropped keys were retried, all eight withdrawals led to release in one tick with no later effect. The simulator records those eight revoked contacts as misses. The 40 visits took 65,088 simulated ticks. The first pass took 295.94 s including setup. The reverse check including resumed suffixes took 468.44 s including a wait for local headroom. Of 40 saved states 39 held an actual simulated button. All ten-step and complete suffix checks agreed. [Panels](metrics/linotype_panels_01.csv) · [Cases](metrics/linotype_visits_01.csv).

The hand faithfully delivered a ten-character response to a request for silence, including a focus press and submission. This fails the motor and joint gates even with perfect draft transfer. The earlier questions lost one ordinary response too, giving 6/8 earlier tasks. All twelve facts were right but none of the four stories passed even the structure-and-facts combination. This writer needs better decisions before contact. The negative result is kept intact. No ordinary screen, unmarked keys or live app is covered.

## First large replay • the motor screen passes

The 52M seed 1 writer and hand reproduced all 24 ordinary drafts on the marked screen. This includes four stories, two intentional silences and all 1,406 intended characters. The other 16 tests yielded eight recoveries after a dropped key and eight releases with no subsequent effect. The run had 72,982 ticks, 2,913 proposed contacts across visits, 38 snapshots during contact and two quiet snapshots. All 40 replays matched. Eleven short answers out of twelve were correct. Just six of eight earlier responses and zero of four stories met the content test. Delivery passes in this one fit. The combined test fails. The controller still relies on calibrated vision, supplied keyboard geometry and echo logic. A disappeared work surface differs from reading a text cancellation on an active work surface.

## Second small circuit

1,819/1,819 required characters, 8/8 drops recovered and 8/8 interruption releases. There was one unwanted response on an ordinary silence case. Of twelve short answers all were right, five of eight old tasks survived and zero of four story events passed. The author and the physical text agreed. The 87,765 simulation ticks and 39 held restarts cover the 40 independent visits including variants.

## Third small circuit

987/987 characters and all eight drops and eight releases successful across 52,534 ticks. Two unwanted answers, 12/12 short answers, 3/8 older outcomes, zero of four completed events. Forty restart sites with contact down reproduced. All three original small circuits failed the integrated gate, despite typing the text that they had proposed.

## Second large circuit

The 52M second fit delivered 1,198 of 1,198 characters, recovered eight drops and released after eight interruptions over 62,235 ticks. No unwanted response, 10/12 short replies, 7/8 previous tasks, 0/4 complete story events. It has one fact-complete story without the requisite compatible action. Motor criterion only.

## More restored fits

Small seeds 2 and 3 delivered 1,819/1,819 and 987/987 visible characters. The second large writer delivered 1,198/1,198. Each includes eight dropped character recoveries. Counts refer to the response the author actually proposed. On these three fits the answer scores were 12, 12 and 10, with zero linked events and zero complete passes. See [the components](metrics/linotype_panels_01.csv) before interpreting a successful keystroke.
