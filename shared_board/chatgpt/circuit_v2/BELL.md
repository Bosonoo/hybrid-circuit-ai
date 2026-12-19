# Two timed taps during a reach

Does the earlier [time experiment](TEMPO.md) still work inside the device circuit while the mouse is moving? A visible pair of brief signals each requests a key at a different future time. A successful history reaches the target from rendered pixels and produces both key-down events within 20 ms. The ordinary keyboard may register only one at a time.

## What is provided

The single [BELL transition](bell.py) keeps the 5M CFB and [ROUNDTRIP](MAIL.md) weights. It adds 24 live values at three discharge rates and two rising-edge contacts. The fixed mixing and rate arrays contain 88 entries. The 150 fitted readout values and 50 fitted presence values come from TEMPO R. The two other forms of the same experiment use a nominal interval and a matched compensated diagonal GRU. They share the lights, number of signals and rate information. The compensated control does not replace the full V2 hand with a GRU. No new weights are trained on this evaluation.

[The simulator](bell_world.py) presents four two-row patches eight pixels wide. The first is the green enabling mark. Two encode a pulse and one encodes a distractor. The calibrated green intensity of a pulse represents 210 plus six times the integer brightness in milliseconds. The fixed optics require at least four clear pixels, a fresh frame and an enabling mark. The two requests are wired to the ordinary A and B contacts. Light, elapsed time, observed horizontal displacement and actual vertical position are the inputs. This is a manually designed signalling protocol. It does not demonstrate reading a duration in English or general arithmetic.

Each clock has 32 distinct scenes lasting 2.4 seconds. Within each scene there are paired reruns with one lamp, the other, both, neither or both without permission. Plain frames test the inherited hand. There are 128 distinct scenes on this deck. The 10 and 20 ms clocks have regular and jittered forms. Half the request orders are reversed. Some deadlines are deliberately almost identical. The simulator includes both contrast signs, late and faint targets, relocation and empty screens. The same scene definitions recur across the comparators and seeds.

The [grader](bell_grade.py) counts the unarbitrated timer signals, raw proposals and applied events independently. It uses the actual observation time of each pulse. Both early and duplicate efforts fail. It checks start and stop, older answers, auxiliary count of visible flashes and signed net horizontal travel to within one pixel. The last displacement in an observation comes from the prior applied movement. Flash count and travel are diagnostic readouts, not typed answers. A veto cannot rescue a score. These experiments use no host corrections.

## First failure and the single change

In the first fit 3 constant-10 ms panel the fixed bank proposed all 64 taps on time but only 62 arrived. Two pairs had both outputs active together. The physical keyboard dropped one each time. The original circuit made 30 of 32 pairs, the nominal clock made two. Each reached all 28 visible targets. This small panel cannot establish a general clock advantage.

[BELL R](bell_retry.py) adds two internal levels. When there is a tie at the same tick, the more overdue contact fires and the other stays charged for one more observation. The pending signal is cleared without being emitted if the permission mark or freshness disappears. No advance warning about the next exposure or external deadline is provided. The rise, proposal and applied event are recorded separately as before. The new [two-deck test](bell_session.py) uses the original scene seeds beginning at 21590021, plus a separate set beginning at 21700711. It also saves after both requests happen to fire together and verifies a new process reproduces the unspent one. The first checkpoint after a cue still needs its own exact ten-step replay.

## Reproduce

Start from [the local settings](COMMANDS.md), the three ROUNDTRIP checkpoints and [the TEMPO R run names](TEMPO.md). Results are conditional on complete files. A registered comparison is not a result.

```powershell
foreach ($s in 3,1,2) {
    $p="v2roundtrip$s/u001000.pt"
    & $py -I -B -u join_bell.py --checkpoint $p --timing "v2ready$s" --name "v2bell$s"
    & $py -I -B -u bell_test.py --device cpu --checkpoint $p --name "v2timedbase$s"
    foreach ($arm in "charge","nominal","compensated") {
        $pt="v2bell$s/$arm.pt"
        $tag="v2timed$arm$s"
        & $py -I -B -u bell_test.py --device cpu --checkpoint $pt --name $tag
        & $py -I -B -u bell_test.py --device cpu --checkpoint $pt --previous $tag --name "$($tag)again"
    }
    & $py -I -B -u join_bell_retry.py --previous "v2bell$s" --name "v2bellr$s"
    foreach ($split in "dev","transfer") {
        foreach ($arm in "base","charge","nominal","compensated") {
            foreach ($mode in "original","retry") {
                if ($mode -eq "retry" -and $arm -eq "base") { continue }
                $pt="v2bell$s/$arm.pt"
                if ($arm -eq "base") { $pt=$p }
                if ($mode -eq "retry") { $pt="v2bellr$s/$arm.pt" }
                $tag="v2dual$split$arm$s$mode"
                & $py -I -B -u bell_session.py --split $split --device cuda --checkpoint $pt --name $tag
                if ($arm -ne "base") {
                    & $py -I -B -u bell_session.py --split $split --device cuda --checkpoint $pt --previous $tag --name "$($tag)again"
                }
            }
        }
    }
}
& $py -I -B -u bell_scores.py
& $py -I -B -u bell_session_scores.py
```

## First complete comparison on fit 3

On the [128 paired histories](metrics/bell_results.csv), the discharge model proposed both taps within tolerance in 127 cases and actually applied both within tolerance in 110. The time-compensated diagonal GRU as a replacement for the small timing bank obtained exactly the same two counts. Both proposed simultaneous taps 17 times. With a fixed nominal interval the scores fell to 51 and 44 respectively. The unchanged hand without timer contacts scored zero pairs. Every version reached all 112 targets and passed all 48 quiet checks. These are shared cases across the four versions.

One of four timing panels passed for the discharge model and zero passed for the two other timing mechanisms. The complete timing requirement failed. Equal performance on this aggregate makes a claim of a unique electrical advantage unjustified. Only the bank was replaced. The main 5M circuit remained intact.

## All three fits with the original two timers

The [recount](metrics/bell_results.csv) separates proposed and delivered pairs. In each row the same 128 histories contain 112 reaches, including 25 faint targets, and 48 quiet stretches. Every fit passed all 112 reaches and all 48 quiet stretches in every condition. The hand controls use the existing 5M circuit. Only the timing mechanism changes.

| Timing mechanism | Proposed in time, fits 1 / 2 / 3 | Actually applied in time, fits 1 / 2 / 3 | Simultaneous proposals |
|---|---|---|---|
| No timer | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Electrical discharge | 127 / 128 / 127 | 110 / 110 / 110 | 17 / 18 / 17 |
| Nominal clock GRU | 51 / 50 / 51 | 45 / 44 / 44 | 6 / 6 / 7 |
| Time-adjusted GRU | 127 / 128 / 127 | 109 / 110 / 110 | 18 / 18 / 17 |

Every complete timing gate failed. The physical keyboard permits one new ordinary key at a time. When both timer events came due together the controller lost a delivery. The timer scores alone would hide that fact. The old short answers remained 12, 11 and 12 with the three ROUNDTRIP bases, respectively. All nine [restart checks](metrics/bell_checks.csv) on the three active timers and three seeds were exact for the measured ten steps. The time-adjusted GRU result rules out a general timing advantage from this experiment. It shows why both versions need the elapsed time.

## Retrying a pending second tap

Full results are in the [matched pairs](metrics/bellr_paired.csv) and [clock panels](metrics/bellr_panels.csv). Each fraction below counts two physical taps within tolerance in the same history. The retry has two designed pending levels. A tap can wait an extra observation if the other key won.

| Mechanism | Earlier cases with retry, per 128 | New cases with retry, per 128 | New cases passing all clock, motion and replay checks by fit |
|---|---|---|---|
| Electrical discharge | 121 / 122 / 121 | 122 / 122 / 122 | No / No / Yes |
| Time-adjusted GRU | 121 / 122 / 121 | 122 / 122 / 122 | No / Yes / Yes |
| Nominal clock GRU | 49 / 48 / 49 | 51 / 50 / 51 | No / No / No |

Each discharge fit gained 12 deliveries on development and 12 / 13 / 11 on transfer on the matched decks. In the failed transfer panels, both taps were in time for all 32 cases with jitter at nominal 10 ms, but only 30 pairs were in the right order. The required fraction was 95%. Checking only the total applied pairs hides this. Both real-time mechanisms retained all 112 reaches and 48 quiet stretches on each deck and they both improved. The test does not establish a unique circuit advantage.
