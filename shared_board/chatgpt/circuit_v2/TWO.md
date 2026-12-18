# Two colours on one canvas

**What happened.** The circuit opened a simulated app, picked the pencil, selected yellow with the right button and blue with the left, and painted a house with a yellow door. Reversing the words changed both paints. It used the same two wells on the same display. On both visits the five strokes used left, left, right, left and left. After the drawing it answered the earlier colour question by typing. That question was about a corrected favourite, separate from the drawing. [Example messages and actions](metrics/two_examples.csv) · [Full counts](metrics/two_visits.csv).

This is a small purpose-built application in a 128 × 128 simulator. The printed page, launcher, toolbox, popup, paper and reply pane have known conventions. It is a test of new combinations of familiar parts. There is no evidence yet of arbitrary scene composition, human-like movement or operation of Microsoft Paint.

## Trial design

- Each bank has 32 different layouts. Each layout has two approved histories with the same words and opposite colour roles, one discussion or prohibition and one unknown. The two main banks have 64 layouts, 128 approved and 128 protected visits per seed. A separate eight-layout development check is excluded. The fresh banks change the wording as well as the screens. All these are development sets.
- The simulator delivers consequences from actual downs and ups over visible buttons. A right click on a well selects the secondary pigment and keeps the popup open. Left selects the primary and closes it. A click needs the same well on press and release. No reset between lessons, request, app, drawing and reply. A single state receives raster, body and timing inputs. Distractor icons, button positions, load delays, actual resulting samples and cursor occlusion vary. Swapping hidden locations, identities, pigments, delays and fault flags under identical observations must leave the transition identical.
- An approved visit needs an exact read, correct choices, five observed strokes, a correct left or right level and actual pigment on every stroke. Each stroke needs a stable contact, both endpoints within 3 px, ≥90% coverage at that tolerance, ≤10% stray, and the correct profile must win over alternatives. Include the earlier and revised fact and the final visible key response. Both histories must finish for paired credit. All negatives must stay clean. No guard supplies movement. See [scorer](two_grade.py), [by bank](metrics/two_panels.csv) and the preregistered thresholds in [the ledger](LEDGER.md).
- Controls include the unmodified CADENCE parent, reversed in-state colour contacts under the same printed words, incorrect visible consequences at each well, previously unseen swatch names with two confirmed lessons and recombined request wording. An absent table row is unscored. Conflicting receipts demand no further irreversible action. They do not earn ordinary drawing credit.

## What was fitted and what was supplied

The inherited circuit uses 5,009,543 active legacy coefficients. All additions together use 1,032,613 coefficients. The recurrent state contains 21,050 scalars, including 64 for binding. See [fit records](metrics/two_fit.csv) and [identical-weight revisions](metrics/two_witness.csv). The saved step suffix comes from earlier optimiser work. These new connections were fitted by direct linear algebra. The 250 suffix does not represent 250 new updates.

Training uses 144 positive spelling examples, word-level roles, light targets and demonstrations. A candidate colour persists to the next noun. A four-direction projection on ordered contacts checks support for the request after factoring out noun and colour. The ten pigments exclude five unordered pairs from training, including blue with yellow. Twelve of the sixteen building and door combinations teach a relative trace with 64 harmonic frequencies. Four diagonal combinations including house and door are held back. The roof and window styles covary. A shared lag-sensitive clock and integrated actual displacement drive the previous pressure and motion contacts. A learned side projection selects which button receives the pressure. No shape ID, waypoints or swatch index reach the policy. The scanner, structured role slots, basis, clock, local colour tests, fixed receipt apertures, relative movement feedback, two-button routing and simulator are engineered. The model has not discovered these structures from general instructions.

All three direct fits read 144/144 practice cases. Direct waveform error was .1214 px RMS and .883 px maximum. These are [fit diagnostics](metrics/two_fit.csv). The held optical check read 32/32, with 16 complete role pairs, no false approvals and no output difference when hidden labels changed. [Reader checks](metrics/two_read.csv). Neither measure scores movement.

## First failure and one revision

Seed 1 of TWO finished 12/16 on the check and 92/128 on the larger main banks. Of 36 misses in the latter, 34 stopped at the pencil, one missed the primary well and one never pressed there. All 128 protective controls were clean. My prediction that moving between wells would be the main difficulty was wrong.

The toolbox had two horizontal bands bright enough to mimic the second paint receipt. The measured signal was .671 or .702, above .65. On the four check failures this explained every tick of lost visual intent. Comparing adjacent light removed the 91 false detections in 1,536 synthetic backgrounds, but lost 370/3,072 real borders. [Forensic replay](metrics/two_lamp.csv) · [Impostor tests](metrics/two_backgrounds.csv). The ideal prior-action control in that table knows the condition and earns no policy credit.

WITNESS stores an observed right-button release in the existing proof charge before allowing two fresh matching views to verify the well. It has exactly the same weights as TWO. Seed 1 recovered to 16/16, 8/8 pairs, with both protected groups 8/8 on the check. The two requested images had 337 and 331 visible painted pixels. `replay_two.py` verifies their final pigments and click traces against the recorded application. A successful engineering check does not qualify a candidate. Use the large per-seed rows.

## Reproduction

Use [the command environment](COMMANDS.md) and a new name per run. The saved examples use `v2two1`, `v2witness1` and the corresponding checks. Repeat with seed 2 and 3 parents. The check used seed 1 only.

```powershell
& $py -I -B -u test_two.py -v
& $py -I -B -u fit_two.py --checkpoint v2cadence1/u000250.pt --name newtwo1
& $py -I -B -u two_read.py --checkpoint newtwo1/u000250.pt --name newread1
& $py -I -B -u two_test.py --checkpoint newtwo1/u000250.pt --arm check --name newcheck1
& $py -I -B -u lamp_audit.py --input newcheck1 --name newlamps1
& $py -I -B -u fit_witness.py --checkpoint newtwo1/u000250.pt --name newwitness1
& $py -I -B -u two_test.py --checkpoint newwitness1/u000250.pt --arm check --name newfixed1
& $py -I -B -u two_test.py --checkpoint v2cadence1/u000250.pt --arm parent --name newparent1
foreach ($id in 'newtwo1','newwitness1') {
    foreach ($arm in 'base','fresh','alias','swap','primary_fault','secondary_fault') {
        & $py -I -B -u two_test.py --checkpoint "$id/u000250.pt" --arm $arm --name "new$id$arm"
    }
}
& $py -I -B -u personal_scores.py
```

## Main bank outcome

All three WITNESS fits missed some visits. They completed 126, 122 and 120 of 128 approved requests, with 62, 58 and 56 of 64 opposite requests both correct. The earlier TWO scored 92, 90 and 86 with 45, 43 and 39 pairs. Every WITNESS seed passed the 128 protected histories and 256 replies. In 5 cases the black well failed after white. Eleven contacts were early. Follow [the two-factor comparison](STEADY.md) and [the interruption experiment](PENDING.md) separately.
