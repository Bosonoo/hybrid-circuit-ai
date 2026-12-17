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
