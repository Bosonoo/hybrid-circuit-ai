# V2 run book

All invocations are from the directory containing this file, in the isolated local checkout. Names are the private result keys. Each command creates a new result directory, so existing results cannot silently be replaced. Use fresh names and update parent references on a repeat. The scripts read no live screen. CUDA is the default for training. On this machine the numerical environment was set before each process as follows.

```powershell
$py = Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'
$env:CFB_RELEASE = Join-Path $HOME 'Downloads/v1_run3_nets.tar'
$env:CIRCUIT_V2_HOME = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
```

## Release, invariants and real training

```powershell
& $py -I -B -u release.py
foreach ($s in 1,2,3) {
  & $py -I -B -u v2.py check --seed $s --ticks 10000
}
& $py -I -B -u test_v2.py -v
& $py -I -B -u v2.py train --stage small --name v2tiny
& $py -I -B -u v2.py train --stage smoke --seed 1 --name v2m0ra --until 110
& $py -I -B -u v2.py resume --checkpoint v2m0ra/u000100.pt --name v2m0rb --until 200 --compare v2m0ra/u000110.pt
& $py -I -B -u v2.py evaluate --checkpoint v2m0rb/u000200.pt --name v2smokeeval --stress
& $py -I -B -u v2.py train --stage pilot --seed 1 --name v2m1s1 --until 2000
```

The original smoke attempt used `v2m0a` and `v2m0b` in place of the two smoke names above. Its mismatch and the revised CPU assembly of physical matrices are recorded in the ledger. Its numerical defect predated the first code commit. The original `probe.py --ticks 512` and `--ticks 10000` diagnostics also preceded the corrected silence logic. Their summarized outputs remain in `metrics/controls.json`. They are historical measurements. Running current code repeats the corrected transition.

The following two invocations continued seed 1 after its original process and then its first continuation ended abnormally. The logs and checkpoints are intact. If a repeat runs right through, select the corresponding parent directory for any later step and skip these continuations.

```powershell
& $py -I -B -u v2.py resume --checkpoint v2m1s1/u000750.pt --name v2m1s1b --until 2000
& $py -I -B -u v2.py resume --checkpoint v2m1s1b/u001500.pt --name v2m1s1c --until 2000
```

For seeds 2 and 3 separate 500-update processes keep both optimizer and stream continuity. The following generates the individual commands. Check `metrics/pilot.csv` for completed work.

```powershell
foreach ($s in 2,3) {
  & $py -I -B -u v2.py train --stage pilot --seed $s --until 500 --name "v2m1s${s}r1"
  & $py -I -B -u v2.py resume --checkpoint "v2m1s${s}r1/u000500.pt" --until 1000 --name "v2m1s${s}r2"
  & $py -I -B -u v2.py resume --checkpoint "v2m1s${s}r2/u001000.pt" --until 1500 --name "v2m1s${s}r3"
  & $py -I -B -u v2.py resume --checkpoint "v2m1s${s}r3/u001500.pt" --until 2000 --name "v2m1s${s}r4"
}
```

## Pointer, clock, vision and retention trials

```powershell
$sm = 'v2m0rb/u000200.pt'
$m1 = 'v2m1s1c/u002000.pt'
$quarter = 'v2m1s1/u000250.pt'
& $py -I -B -u v2.py ghost --checkpoint $m1 --name v2ghost1 --device cpu --ticks 128
& $py -I -B -u streams.py --checkpoint v2m1s1b/u001000.pt --name v2s1000 --modes learned fixed
& $py -I -B -u streams.py --checkpoint $m1 --name v2s2k --modes learned offset teacher noise
& $py -I -B -u sight_probe.py --name v2ar0 --extra 0
& $py -I -B -u sight_probe.py --name v2ar97000 --extra 97000
& $py -I -B -u y8.py --name v2yfixed
& $py -I -B -u y8.py --name v2ysm --checkpoint $sm
& $py -I -B -u y8.py --name v2aysm --checkpoint $sm --sensor rare
& $py -I -B -u clock_probe.py --name v2t0 --checkpoint $sm --gap 1
foreach ($pair in @(@('sm',$sm),@('250',$quarter),@('2k',$m1))) {
  & $py -I -B -u interleave.py --name "v2r$($pair[0])" --checkpoint $pair[1]
  & $py -I -B -u interleave.py --name "v2rr$($pair[0])" --checkpoint $pair[1] --impedance
}
& $py -I -B -u interleave.py --name v2rdsm --checkpoint $sm --arm delay
& $py -I -B -u interleave.py --name v2rd250 --checkpoint $quarter --arm delay
& $py -I -B -u interleave.py --name v2rrsmgap --checkpoint $sm --impedance --gap 1
foreach ($gap in 0,1,3) {
  & $py -I -B -u interleave.py --name "v2hg$gap" --checkpoint $sm --hold --gap $gap
}
& $py -I -B -u interleave.py --name v2h2k --checkpoint $m1 --hold --gap 1
& $py -I -B -u move_fit.py --warm v2m1s1b/u001500.pt --name v2n15 --until 1000
& $py -I -B -u move_fit.py --warm $m1 --name v2n20 --until 1000
& $py -I -B -u interleave.py --name v2n15live --checkpoint v2n15/u001000.pt --hold --gap 1
& $py -I -B -u interleave.py --name v2n15delay --checkpoint v2n15/u001000.pt --hold --arm delay
& $py -I -B -u v2.py evaluate --checkpoint v2n15/u001000.pt --name v2n15fresh --fresh
foreach ($p in 15,20) {
  & $py -I -B -u visits.py --checkpoint "v2n$p/u001000.pt" --name "v2c$p"
  & $py -I -B -u visits.py --checkpoint "v2n$p/u001000.pt" --ground --name "v2cr$p"
  & $py -I -B -u visits.py --checkpoint "v2n$p/u001000.pt" --ground --name "v2cr${p}fresh" --scene 870037
}
$n20 = 'v2n20/u001000.pt'
& $py -I -B -u interleave.py --name v2old1 --checkpoint $n20 --arm full --hold
& $py -I -B -u timing.py --name v2l1 --checkpoint $n20 --device cpu --ticks 3000
& $py -I -B -u rival_probe.py --name v2d1 --checkpoint $n20 --device cpu
& $py -I -B -u physical.py --checkpoint $n20 --name v2i1 --device cpu
```

## Buttons

Use `$n20` from above. The teacher control gives correct button levels only to the simulator. Trials with ordinary learned buttons always run on the model's own trajectory. All evaluations refer to rendered artificial scenes.

```powershell
& $py -I -B -u buttons.py check --warm $n20 --name v2bcheck
& $py -I -B -u action_control.py --name v2bcontrol --checkpoint $n20 --control teacher
& $py -I -B -u buttons.py train --warm $n20 --name v2b1a --until 250
& $py -I -B -u action_control.py --name v2bcheck250 --checkpoint v2b1a/u000250.pt --control teacher
& $py -I -B -u buttons.py resume --checkpoint v2b1a/u000250.pt --name v2b1b --until 750
& $py -I -B -u buttons.py resume --checkpoint v2b1b/u000750.pt --name v2b1c --until 1000
& $py -I -B -u fit_contact.py check --warm $n20 --name v2brcheck
& $py -I -B -u fit_contact.py train --warm $n20 --name v2br1a --until 500
& $py -I -B -u fit_contact.py resume --checkpoint v2br1a/u000500.pt --name v2br1b --until 1000
& $py -I -B -u rehearse.py train --warm $n20 --name v2bp0 --arm signed
& $py -I -B -u rehearse.py train --warm $n20 --name v2bp1 --arm rectified
& $py -I -B -u rate.py train --warm $n20 --name v2bl0 --arm signed
& $py -I -B -u rate.py train --warm $n20 --name v2bl1 --arm rectified
& $py -I -B -u pressure_trace.py --name v2diag1 --checkpoints v2bp0/u001000.pt v2br1a/u000500.pt v2bp1/u000250.pt
```

Run `& $py -I -B -u report.py` in the original private environment to regenerate the compact tables. The script requires the source measurement files. A clean checkout can inspect the tables without those files.

## Pressure and retained gestures

The following are independent commands at their indicated stages. Use each only once. Earlier fitted models and every score remain in the private root. See the ledger before reading a single successful panel as a gate.

```powershell
$n20 = 'v2n20/u001000.pt'
& $py -I -B -u test_contact.py -v
& $py -I -B -u readiness.py train --warm $n20 --arm signed --name v2bw0
& $py -I -B -u readiness.py train --warm $n20 --arm rectified --name v2bw1
& $py -I -B -u advance.py --checkpoint v2bw0/u001000.pt --name v2bw2 --until 2000 --loss balanced
& $py -I -B -u presence.py train --warm $n20 --name v2ba0 --arm signed
& $py -I -B -u presence.py train --warm $n20 --name v2ba1 --arm rectified
& $py -I -B -u texture_fit.py train --warm $n20 --name v2bt --arm rectified
& $py -I -B -u proximity.py --name v2bv --checkpoint v2bw0/u001000.pt
& $py -I -B -u joint.py --name v2jbw0 --checkpoint v2bw0/u001000.pt --tests all_buttons visits short --fresh
& $py -I -B -u joint.py --name v2jbw1 --checkpoint v2bw1/u001000.pt --tests all_buttons visits short --fresh
& $py -I -B -u sense_case.py --name v2be --checkpoint v2bw1/u001000.pt --arm energy --tests short visits hand actions extra absence texture old
& $py -I -B -u sense_case.py --name v2jbt --checkpoint v2bt/u001000.pt --arm base --tests texture
& $py -I -B -u aperture.py calibrate --name v2bk --checkpoint v2bw1/u001000.pt
$bk='v2bk/u001000.pt'
& $py -I -B -u aperture.py --name v2jbk --checkpoint $bk --arm base --tests short visits hand actions extra absence texture old
& $py -I -B -u aperture.py --name v2kb2 --checkpoint $bk --arm base --tests extra texture --epoch 2100021 --texture-seed 3300021
& $py -I -B -u aperture.py --name v2bkcut --checkpoint $bk --arm permuted --tests short
& $py -I -B -u joint.py --name v2jbkdelay --checkpoint $bk --tests delay
& $py -I -B -u joint.py --name v2jbks --checkpoint $bk --tests streams --fresh --modes learned
& $py -I -B -u histories.py --name v2hist --checkpoint $bk
& $py -I -B -u timing.py --name v2lbk --checkpoint $bk --device cpu --ticks 3000
& $py -I -B -u timing.py --name v2four1 --checkpoint $bk --device cpu --ticks 720000 --pace
```

### Independent seeds after each 2,000-step motion checkpoint

```powershell
foreach ($s in 2,3) {
  $pilot="v2m1s${s}r4/u002000.pt"
  $a="v2bks$s/u001000.pt"
  & $py -I -B -u streams.py --name "v2s$s" --checkpoint $pilot --modes learned
  & $py -I -B -u move_fit.py --warm $pilot --name "v2ns$s" --until 1000
  & $py -I -B -u readiness.py train --warm "v2ns$s/u001000.pt" --arm rectified --name "v2bws$s"
  & $py -I -B -u aperture.py calibrate --name "v2bks$s" --checkpoint "v2bws$s/u001000.pt"
  & $py -I -B -u aperture.py --name "v2js$s" --checkpoint $a --arm base --tests short visits hand actions texture old
  & $py -I -B -u histories.py --name "v2hs$s" --checkpoint $a
  & $py -I -B -u joint.py --name "v2ss$s" --checkpoint $a --tests streams --fresh --modes learned
  & $py -I -B -u aperture.py --name "v2bvs$s" --checkpoint $a --arm wide --tests short actions extra visits
}
& $py -I -B -u aperture.py --name v2bvs1 --checkpoint v2bk/u001000.pt --arm wide --tests short actions extra visits
& $py -I -B -u event_replay.py --name v2evs2 --checkpoint v2bks2/u001000.pt --panel-run v2js2 --indices 734 845 --device cuda
```

## Initial keyboard

The atlas is a private simulator fixture. On a new machine only, run `& $py2 -I -B -u letterpress.py` with a separate local Python containing Pillow and NumPy, after setting the private directory. For the original run `$py2 = Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'`. All other steps use the original training environment. The fit receives simulated images and device state, never the atlas or typed prefix. Its rendered practice display advances on every printable physical key, even an incorrect one.

```powershell
& $py -I -B -u test_keys.py -v
& $py -I -B -u keys.py train --name v2k0 --checkpoint v2bk/u001000.pt
& $py -I -B -u keys.py evaluate --name v2k0a --checkpoint v2k0/u001000.pt --origin 5510019 --tests standard wrong absent stale shuffle courier faint
& $py -I -B -u key_trace.py --name v2kd --checkpoint v2k0/u001000.pt
& $py -I -B -u joint.py --name v2jk0 --checkpoint v2k0/u001000.pt --tests buttons visits short --fresh
& $py -I -B -u focus.py --name v2k1d --checkpoint v2k0/u000750.pt
& $py -I -B -u focus.py --name v2k1 --checkpoint v2k0/u001000.pt
& $py -I -B -u joint.py --name v2jk1 --checkpoint v2k1/u001000.pt --tests buttons visits short --fresh
& $py -I -B -u keys.py evaluate --name v2k1b --checkpoint v2k1/u001000.pt --origin 5510019 --tests standard wrong absent stale shuffle courier faint
& $py -I -B -u keys.py evaluate --name v2k1c --checkpoint v2k1/u001000.pt --origin 5620019 --tests standard
```

The first invocation `v2k1a` failed before fitting because its calibration harness passed the desktop container instead of its numerical state. `v2k1d` is the corrected execution. Use `status.py --latest 20 --verify` to inspect progress. Each calibration has zero optimizer updates and a stored parent step. Restore the Adam continuation from the unfactored K0 file, not its optical calibration.

### Signed focus revision and restart

```powershell
& $py -I -B -u focus.py --bipolar --name v2k1re --checkpoint v2k0/u000750.pt
& $py -I -B -u focus.py --bipolar --name v2k1r --checkpoint v2k0/u001000.pt
$k1r='v2k1r/u001000.pt'
& $py -I -B -u joint.py --name v2k1rj --checkpoint $k1r --tests buttons visits short --fresh
& $py -I -B -u keys.py evaluate --name v2k1rb --checkpoint $k1r --origin 5510019 --tests standard wrong absent stale shuffle courier faint
& $py -I -B -u keys.py evaluate --name v2k1rc --checkpoint $k1r --origin 5620019 --tests standard
& $py -I -B -u joint.py --name v2k1rg --checkpoint $k1r --tests all_buttons --fresh
& $py -I -B -u histories.py --name v2k1rh --checkpoint $k1r
& $py -I -B -u keys.py resume --name v2k0r --checkpoint v2k0/u000750.pt --until 1000
```

```powershell
& $py -I -B -u key_control.py --name v2kr --checkpoint v2k0r/u001000.pt --reference v2k0/u001000.pt
& $py -I -B -u key_control.py --name v2kcut --checkpoint v2k1r/u001000.pt
foreach ($s in 2,3) {
  $q="v2krs$s/u001000.pt"
  & $py -I -B -u keys.py train --checkpoint "v2bks$s/u001000.pt" --name "v2k0s$s"
  & $py -I -B -u focus.py --bipolar --checkpoint "v2k0s$s/u000750.pt" --name "v2krs${s}d"
  & $py -I -B -u focus.py --bipolar --checkpoint "v2k0s$s/u001000.pt" --name "v2krs$s"
  & $py -I -B -u joint.py --name "v2krs${s}j" --checkpoint $q --tests buttons visits short --fresh
  & $py -I -B -u keys.py evaluate --name "v2krs${s}b" --checkpoint $q --origin 5510019 --tests standard wrong absent stale courier
  & $py -I -B -u keys.py evaluate --name "v2krs${s}c" --checkpoint $q --origin 5620019 --tests standard
  & $py -I -B -u joint.py --name "v2krs${s}g" --checkpoint $q --tests all_buttons --fresh
  & $py -I -B -u histories.py --name "v2krs${s}h" --checkpoint $q
}
```

## Full visual dialogue, hand and exact unfinished visit

For the original SHADE control and the updated optical diagnostics use the following scripts. The first `v2visit1` and `v2visit1re` used revision `52d4da3b`. `v2pj1m` stopped before writing an aggregate after channel 23 was missing from diagnostic return values. `v2pj1mr` is its replacement. The later sensory replay commands use the updated source. The wearer of this hand has no real OS control.

```powershell
& $py -I -B -u test_page.py -v
foreach ($s in 1,2,3) {
  $from=if ($s -eq 1) {'v2k1r'} else {"v2krs$s"}
  $pt="v2page$s/u001000.pt"
  & $py -I -B -u page_fit.py --name "v2page$s" --checkpoint "$from/u001000.pt"
  & $py -I -B -u read_reply.py --checkpoint $pt --name "v2read$s"
  & $py -I -B -u read_reply.py --checkpoint $pt --name "v2readctl$s" --origins 6100021 --tests foreign exchanged erased permuted courier faint drops
  & $py -I -B -u visit_full.py --name "v2visit$s" --checkpoint $pt --save
  & $py -I -B -u visit_full.py --name "v2visit${s}re" --resume "v2visit$s/interrupted.pt"
  & $py -I -B -u shade.py --name "v2shade$s" --checkpoint $pt
  $sp="v2shade$s/u001000.pt"
  & $py -I -B -u visit_full.py --name "v2shadevis$s" --checkpoint $sp --save --origins 6760027 6850027 6970027
  & $py -I -B -u visit_full.py --name "v2shadere$s" --resume "v2shadevis$s/interrupted.pt"
}
$p1='v2page1/u001000.pt'
& $py -I -B -u joint.py --name v2pj1 --checkpoint $p1 --tests all_buttons visits short --fresh
& $py -I -B -u keys.py evaluate --name v2pj1k --checkpoint $p1 --origin 5510019 --tests standard
& $py -I -B -u joint.py --name v2pj1mr --checkpoint $p1 --tests panel --fresh
& $py -I -B -u pointer_off.py --name v2nohand --checkpoint $p1
```

## Persistent targets

```powershell
& $py -I -B -u linger.py --name v2persist1 --checkpoint v2shade1/u001000.pt --tests short full
& $py -I -B -u linger.py --name v2persist2 --checkpoint v2page2/u001000.pt --tests short full
foreach ($s in 1,2,3) {
  & $py -I -B -u pulse_fit.py train --name "v2pulse$s" --warm "v2shade$s/u001000.pt" --arm pulse
}
```

The seed loops are the intended schedules. Only the saved results and digests establish which rows actually ran.

## Pressure mixture and bank isolation

```powershell
& $py -I -B -u linger.py --name v2persist3 --checkpoint v2shade3/u001000.pt --tests short full
foreach ($s in 1,2,3) {
  & $py -I -B -u pressure_mix.py train --arm mix --name "v2mix$s" --warm "v2shade$s/u001000.pt"
  $parent=if ($s -eq 1) {'v2bk'} else {"v2bks$s"}
  & $py -I -B -u isolate_read.py --checkpoint "$parent/u001000.pt" --name "v2mread$s"
}
& $py -I -B -u status.py --latest 20 --verify
& $py -I -B -u report.py
```

The schedule is prospective. A command here is not evidence it passed. Use the latest measurements.

## Bank interference on printed visits and full pressure tables

```powershell
& $py -I -B -u test_persistence.py -v
foreach ($s in 3,1,2) {
  & $py -I -B -u decouple.py --name "v2dec$s" --checkpoint "v2shade$s/u001000.pt"
  $pt="v2dec$s/u001000.pt"
  & $py -I -B -u visit_full.py --name "v2decvis$s" --checkpoint $pt --save --origins 6760027 6850027 6970027
  & $py -I -B -u visit_full.py --name "v2decre$s" --resume "v2decvis$s/interrupted.pt"
  & $py -I -B -u joint.py --name "v2decj$s" --checkpoint $pt --fresh --tests panel short
}
foreach ($s in 1,2,3) {
  & $py -I -B -u batch_pressure.py --name "v2batch$s" --warm "v2shade$s/u001000.pt"
}
& $py -I -B -u linger.py --checkpoint v2mix2/u001000.pt --name v2mix2f --tests full extra
```

## Negative role balance, persistent screen replay and optical transfer

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u balanced_batch.py --name "v2bal$s" --warm "v2shade$s/u001000.pt"
  & $py -I -B -u linger.py --name "v2batch${s}f32" --checkpoint "v2batch$s/u000032.pt" --tests full extra
}
& $py -I -B -u linger.py --name v2batch2f24 --checkpoint v2batch2/u000024.pt --tests full extra
& $py -I -B -u pulse_trace.py --name v2b3trace --device cuda --checkpoint v2batch3/u000032.pt --panel-run v2batch3f32 --indices 92 89 86 1 0
$py2=Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
if (!(Test-Path "$env:CIRCUIT_V2_HOME/practice_type.npy")) {
  & $py2 -I -B -u training_fonts.py
}
foreach ($s in 1,2,3) {
  $pt="v2dec$s/u001000.pt"
  & $py -I -B -u print_fit.py fit --name "v2print$s" --checkpoint $pt
  & $py -I -B -u varied_print.py fit --name "v2varied$s" --checkpoint $pt
  foreach ($head in 'v2print','v2varied') {
    & $py -I -B -u print_fit.py evaluate --name "$head${s}e" --checkpoint "$head$s/u001000.pt"
  }
}
```

The evaluation script selects styles only in the simulator. The eye gets the same observation fields in all conditions.

## Frozen proximity test

```powershell
foreach ($s in 3,1,2) {
  & $py -I -B -u settle.py freeze --name "v2settle${s}u32" --checkpoint "v2batch$s/u000032.pt"
}
& $py -I -B -u settle.py freeze --name v2settle2u24 --checkpoint v2batch2/u000024.pt
```

An existing frozen checkpoint can be rescored under a fresh name with `settle.py check`. The four default tests are short, full, extra and fresh.

## V2ECHO, the acknowledged key experiment

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u echo_test.py build --name "v2echo$s" --checkpoint "v2dec$s/u001000.pt"
}
& $py -I -B -u test_echo.py -v
& $py -I -B -u echo_test.py run --checkpoint v2echo1/u001000.pt --name v2echop --styles 2 --origins 8010037 --save
& $py -I -B -u echo_test.py resume --checkpoint v2echop/after_keys.pt --name v2echopr
foreach ($s in 1,2,3) {
  $pt="v2echo$s/u001000.pt"
  & $py -I -B -u echo_test.py run --checkpoint $pt --name "v2echoctl$s" --styles 2 --origins 8010037 --arms erased sham exchange stale shuffled corrected delayed old foreign
  & $py -I -B -u echo_test.py run --checkpoint $pt --name "v2echomain$s" --save
  & $py -I -B -u echo_test.py resume --checkpoint "v2echomain$s/after_keys.pt" --name "v2echomain${s}r"
}
```

The smoke panel and first broad panel overlap. Do not add their denominators. Each arm has a fresh simulator history. Stale shows the echo but flags it expired. In the erased control the learned currents are zeroed. Exchange here permutes physical-to-light associations by seven rows. Shuffled instead changes the displayed effect by seven ASCII bins. Corrected follows the latter with a true echo in a different key order. Thirty-two further copying trials with inactive teaching bezel make the delayed control. The model's recent voltages are used for these optical contacts. Slow personal writes are off.

## Table replay diagnosis

```powershell
& $py -I -B -u influence.py --name v2influence2 --checkpoint v2batch2/u000024.pt
& $py -I -B -u influence.py --name v2influence3 --checkpoint v2batch3/u000024.pt
& $py -I -B -u influence.py --name v2influence1 --checkpoint v2batch1/u000008.pt
```

## Disambiguating peaks and recomputing readiness

```powershell
foreach ($spec in '3u32','1u32','2u24','2u32') {
  $step=$spec.Substring(2)
  & $py -I -B -u shared_peak.py freeze --name "v2peak$spec" --checkpoint "v2settle$spec/u0000$step.pt"
}
foreach ($s in 2,1,3) {
  & $py -I -B -u fresh_pressure.py --name "v2fresh$s" --warm "v2shade$s/u001000.pt"
  $step=if ($s -eq 1) {'08'} else {'24'}
  & $py -I -B -u influence.py --name "v2fresh${s}i" --checkpoint "v2fresh$s/u0000$step.pt"
}
```

Use `status.py` and the local digest to check actual progress. The paired peak screen gives each initial world a second version with a competitor. Do not count these twins as separate layouts.

## Replaying pressure and joining optical feedback to the live hand

```powershell
& $py -I -B -u scope_pressure.py --name v2scope902c --checkpoint v2peak3u32/u000032.pt --device cpu --cases twins,7510039,902
foreach ($s in 2,1) {
  $step=if ($s -eq 1) {'08'} else {'24'}
  & $py -I -B -u scope_pressure.py --name "v2scopef$s" --checkpoint "v2fresh$s/u0000$step.pt"
  & $py -I -B -u scope_pressure.py --name "v2scopeb$s" --checkpoint "v2batch$s/u0000$step.pt"
}
& $py -I -B -u scope_pressure.py --name v2scopeshort --checkpoint v2fresh2/u000032.pt --cases short,7000033,133
& $py -I -B -u scope_pressure.py --name v2scope902 --checkpoint v2peak3u32/u000032.pt --cases twins,7510039,902
& $py -I -B -u test_joined.py -v
```

Grouped by fit, commands can run in different order for load distribution. A listed command can be scheduled or incomplete. Check the ledger, metrics and disk before starting. Do not repeat an existing output name.

```powershell
foreach ($s in 2,1,3) {
  $parent="v2fresh$s/u000032.pt"
  & $py -I -B -u settle.py check --name "v2fresh${s}f" --checkpoint $parent --tests full extra fresh
  & $py -I -B -u joined.py --name "v2join$s" --checkpoint $parent
  $pt="v2join$s/u000032.pt"
  & $py -I -B -u joint_visit.py --name "v2joinvis$s" --checkpoint $pt --save
  & $py -I -B -u joint_visit.py --name "v2joinre$s" --resume "v2joinvis$s/interrupted.pt"
  foreach ($arm in 'exchanged','erased','sham') {
    & $py -I -B -u joint_visit.py --name "v2join$arm$s" --checkpoint $pt --arm $arm --origins 8300021 --styles 2
  }
  & $py -I -B -u joint.py --name "v2joinj$s" --checkpoint $pt --tests panel short --fresh
  & $py -I -B -u shared_peak.py check --name "v2joinp$s" --checkpoint $pt --tests twins full extra fresh
  & $py -I -B -u visit_full.py --name "v2joinclear$s" --checkpoint $pt --origins 6760027 6850027 6970027
}
```

`v2joinvis` grades the first 384 teaching ticks, all gestures, and every printed turn. The optional arm names refer to the intervention tested and are passed to the grader. They do not enter the policy. Use `joint_visit.py` for its restart, not `visit_full.py`. The selected simulator font must be restored before replay of the echo.
