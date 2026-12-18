# Returning to the owner through the keyboard

This is a simulated focus change between a painting surface and a message pane. The label MAIL refers to the pane within the test application. There is no sending, network, inbox access or real desktop input.

## How the question becomes visible

In the [DOCK experiment](DOCK.md), after the circuit finished the picture the simulator presented the next questions. Here a four-icon tray remains in the bottom 19 rows of the resumed painting. Only delivering Enter and releasing it on the intended icon can reveal the owner's question. No question shown means no answer credit. The simulator can deliberately lose the first key. It also measures every earlier proposal, even when there is no valid destination.

The circuit already has an 18-weight response to a focus outline and matched badge. [MAIL](mail_hand.py) uses it in the other direction. A new 11 by 11 receptor averages 128 aligned positive and negative contrast examples centred by a training teacher. Costs are 121 extra coefficients, zero gradient updates, zero extra live state. A visible sheet, the first paint sample, a second framed sample and the hand's own receipt of right pressure and of finishing the resumed plan are required. The association between that internal condition and looking for the message icon is hand-built. There is no teacher giving target, stage or correct action in the visits.

Both the original and shifted dim strips had 2,048 positive and 2,048 negative arrays. The three [local filters](metrics/mail_fits.csv) each returned 2,048 eligible choices on each bank, including the first-key-loss trial. No forbidden key on the negative arrays. Removing the new filter or rim eliminated returns. Rotating the icon evidence away from its focus border made 2,048 wrong decisions in each. [Direct measurements](metrics/mail_direct.csv). That test supplies the local crop and bypasses the drawing.

## In a complete interrupted visit

The first fit tested, MAIL 3, matched DOCK 3 through the restart and the next ten steps. On the literal request it completed the fifth stroke by tick 635 of the continuation and sent Tab, Tab, Tab and Enter at 645, 647, 649 and 651. The initial selection was on 3 and its message icon on 2. Delivered Tab edges wrapped to 0, 1 and then 2. The application saw release before switching.

On the full narrow check there were twelve switches out of sixteen invited, 24 delivered and released keys, twelve accurate result statements and twelve earlier facts. Two layouts lost *both* approvals. Each of the sixteen protected branches remained quiet. There were no wrong or early key events. All four failures came before the first resumed mark. In one failure the correct replacement paint had already been selected and pressure stayed at about 0.612. The button threshold is 0.65.

[VISOR](visor.py) sends the original pixels to the key-selection path. On seeing a verified sheet and the tray outline it uses the nearby blank region to attenuate the tray only in the view used for the hand. It preserves the pointer. The same 170 tensors and all state dimensions are retained. This is a supplied fixed-area assumption. It needs nonstandard placements and optical controls before any generalisation claim. It currently applies to the narrow surface.

[Visits and raw key sequences](metrics/mail_visits.csv) · [Paired totals](metrics/mail_panels.csv) · [Verified prefixes](metrics/break_comparison.csv)

## Reproduction

```powershell
foreach ($s in 3,1,2) {
  & $py -I -B -u fit_mail.py --checkpoint "v2dock$s/u001000.pt" --name "v2mail$s"
  & $py -I -B -u fit_visor.py --checkpoint "v2mail$s/u001000.pt" --name "v2visor$s"
}
$s=3
$stage='mail'
$key="v2$stage$s/u001000.pt"
$cut="v2story$stage$($s)checkdescribecut"
& $py -I -B -u open_story.py --checkpoint $key --device cuda --split check --style describe --task cut --chooser --name $cut
& $py -I -B -u mail_test.py --checkpoint $key --device cuda --previous $cut --arms standard --name "v2mailback$($s)check"
& $py -I -B -u seam_match.py --control v2storydock3checkdescribecut --candidate $cut --name v2matchmail3storycheck
& $py -I -B mail_scores.py
```

Run names identify private files. Use fresh names and keep references consistent. A disabled selector is a negative control. Duplicate and missing destinations are graded for a preserved drawing with no proposed return key.
