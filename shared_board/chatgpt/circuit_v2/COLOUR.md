# Can a new word redirect sight?

Two simulated histories put the **same printed request on the same screen**. Each sees two fresh six-letter names, one after the other. The first history pairs the first name with a red sample and the second with a blue sample. The other history sees the colours reversed. Which name comes first, which colour goes first, the target positions, and which name is requested vary by layout. The circuit must point at or click the right one of two simultaneous lights. It is never given a centre. It sees all messages as pixels. No gradient or second model runs during the lesson or action. Each 298-tick history uses one continuous state and cursor.

A concrete example from `v2dye1c` on the first layout of 11010013 is “Click fevulo.” The first history pressed at tick 33 near (51, 60). With the meanings reversed, the second pressed at tick 39 near (115, 100). The screen, starting cursor, printed request and weights match. The paths and applied events are recorded in the private result, alongside 63 other paired layouts and their point-only twins. The click index is zero-based from the hand panel.

## Why it works and what was supplied

`colour.py` inherits the same 5M v1.1 model, word contact, pressure, key, body, label reader and hand. It assigns the first 1,024 of the dormant 24 × 90 personal array to an association. Each of two printed name cards is followed by a one-frame, horizontally striped teaching patch on the designated owner strip. The external examiner supplies the demonstration, just as a teacher would. The last completed visual letter trace is `x`. The contrast `c` is twice mean red minus blue on this patch, clipped to [-1, 1]. The association changes by `c x` with saturation at ±3. A blank, absent, repeated or unmarked cue cannot issue the same update. A new ordinary striped request gets a signed preference `clip(0.2 w·x, -1, 1)` from the same array. This locally attenuates the opponent colour in the visual field. The anchor of the teaching signal is hand-designed. The teaching colour itself is suppressed from steering. The inherited controller generates movement and pressure. The grader sees the geometry and charges raw wrong-target attempts even in an ablation.

This test credits the circuit with linking an observed letter sequence to a chromatic signal, then using that experience to condition the original hand. The teaching marker, two opponent colours, chosen gain, regular name lengths, scan order, two-lesson schedule, action vocabulary, coarse opponent field, pressure circuitry and printer are strong assistance. Only one pair of new names is active. These marks alone do not demonstrate a scalable vocabulary, image understanding, robust correction, lasting consolidation or safe use of a desktop. The old supervised action contacts and synthetic representative shapes remain. There is no Paint result.

## Reproduction

Use the [local environment](HANDOFF_FOR_CLAUDE.md) and private `v2power` checkpoints. The conversion verifies that every fitted coefficient, optimizer, scheduler, training cursor, saved activity and random state are unchanged. A new run needs an unused output name. Model files, words and path traces stay out of Git. No OS input. No new fit. No expense.

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u colour.py --name "v2dye$s" --checkpoint "v2power$s/u000250.pt"
}
& $py -I -B -u test_colour.py -v
foreach ($s in 1,2,3) {
  & $py -I -B -u colour_eval.py --name "v2dye${s}c" --checkpoint "v2dye$s/u000250.pt"
}
& $py -I -B -u status.py v2dye1c v2dye2c v2dye3c --verify
```

[Ledger](LEDGER.md) and [the per-panel table](metrics/colour.csv). Two banks of 64 different layouts, repeated within bank for opposite associations and two requests. A hit means the pointer reached within 1.5 pixels in the first 100 ticks. A complete case also requires all three exact printed readings, the right pressure history over 128 hand ticks, no motion or input during teaching and no collateral memory change. Two copies of the requested colour, or one other colour without the requested one, must produce no press. A negative case has no required target hit. First-bank erasure, exchange and grey demonstrations are paired controls. An exchanged preference can deliberately induce an incorrect click. Count that in `wrong_target` and `early` even when the original gesture was allowed and `forbidden` is zero. The unit tests prove that changing only the hidden centres cannot change an output, a stale demonstration cannot update the association and one visible swatch consumes its label once.
