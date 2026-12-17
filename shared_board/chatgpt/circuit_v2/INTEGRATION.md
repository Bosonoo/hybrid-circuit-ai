# Integrating the hand and the page

Continue from [COMMANDS.md](COMMANDS.md) with the same private folder, Python environment and worktree. Do not rerun a job in an occupied directory. Check `status.py`, [LEDGER.md](LEDGER.md) and [RESULTS.md](RESULTS.md) for actual runs, including failures. The commands below specify the test plan. Listing a command does not mean it has finished.

## Diagnostic and unchanged-weight comparison

The letter probe uses the simulator's known grid and one interrupted visit. It measures whether the optical signal survives at each position. The alternative representations in this probe use ideal character samples. Only the separate full visits with physical feedback count as learned associations.

```powershell
foreach ($s in 2,1,3) {
  $pt="v2join$s/u000032.pt"
  & $py -I -B -u cover.py --name "v2cover$s" --marker "v2joinvis$s/interrupted.pt"
  & $py -I -B -u tile_eye.py --name "v2tiles$s" --checkpoint $pt
  & $py -I -B -u coincidence.py freeze --name "v2coin$s" --checkpoint $pt
  & $py -I -B -u coincidence.py check --name "v2coinp$s" --checkpoint "v2coin$s/u000032.pt"
  foreach ($variant in 'tiles','coin') {
    $base="v2$variant"
    & $py -I -B -u joint_visit.py --name "${base}vis$s" --checkpoint "$base$s/u000032.pt" --save
    & $py -I -B -u joint_visit.py --name "${base}re$s" --resume "${base}vis$s/interrupted.pt"
  }
}
```

`v2coin` and `v2tiles` each start at the unmodified `v2join` for that seed. They isolate different questions and do not contain one another's changes. `v2coin` uses a competing peak contact in the time it takes to settle. `v2tiles` stores eight separate charges during an acknowledged keyboard demonstration. It can ignore the portion of a letter physically eclipsed by the pointer. Both have the same parameter count as the parent.

## Initial position experiment

```powershell
foreach ($s in 2,1,3) {
  & $py -I -B -u radius.py --name "v2border$s" --warm "v2shade$s/u001000.pt"
  $step=if ($s -eq 1) {'08'} else {'24'}
  & $py -I -B -u influence.py --name "v2border${s}i" --checkpoint "v2border$s/u0000$step.pt"
  if ($s -ne 3) {
    & $py -I -B -u scope_pressure.py --name "v2border${s}t" --checkpoint "v2border$s/u0000$step.pt"
  }
  & $py -I -B -u edge_starts.py --name "v2edgef$s" --checkpoint "v2fresh$s/u000032.pt"
  & $py -I -B -u edge_starts.py --name "v2edgeb$s" --checkpoint "v2border$s/u000032.pt"
  & $py -I -B -u settle.py check --name "v2border${s}f" --checkpoint "v2border$s/u000032.pt" --tests full extra fresh
}
```

These two 32-step fits differ only in the radial response before pressure training. The initial-position diagnostic uses a fixed angle per layout over five radii and a fresh state for each trial. The 640 outcomes per seed represent 128 distinct layouts. The ordinary held panels start from independent positions. Do not pool them with the edge test.

## Modifier timing

```powershell
foreach ($s in 3,2,1) {
  & $py -I -B -u key_phase.py --name "v2phase$s" --checkpoint "v2tiles$s/u000032.pt"
  $pt="v2phase$s/u000250.pt"
  foreach ($arm in 'tiles','phase') {
    $parent=if ($arm -eq 'tiles') {"v2tiles$s/u000032.pt"} else {$pt}
    & $py -I -B -u keys.py evaluate --name "v2${arm}ka$s" --checkpoint $parent --origin 5510019 --tests standard wrong absent stale
    & $py -I -B -u keys.py evaluate --name "v2${arm}kb$s" --checkpoint $parent --origin 5620019 --tests standard
  }
  & $py -I -B -u joint_visit.py --name "v2phasevis$s" --checkpoint $pt --save
  & $py -I -B -u joint_visit.py --name "v2phasere$s" --resume "v2phasevis$s/interrupted.pt"
}
```

The new contact increases the idle key logit while the Shift voltage and applied Shift level differ. It is one additional trained parameter. `key_phase.py` fits the single coefficient to 6,144 real practice decisions from the unmodified controller, 48 ticks per stream. It does not overwrite the older hand fit. The comparison uses a separate visit per trial, identical world starts and persistent pressure cues.

## Competition between partial letter matches

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u tile_margin.py --name "v2margin$s" --checkpoint "v2tiles$s/u000032.pt"
  $pt="v2margin$s/u000032.pt"
  & $py -I -B -u joint_visit.py --name "v2marginvis$s" --checkpoint $pt --save
  & $py -I -B -u joint_visit.py --name "v2marginre$s" --resume "v2marginvis$s/interrupted.pt"
  foreach ($base in 'tiles','margin') {
    foreach ($arm in 'erased','exchanged','sham') {
      & $py -I -B -u joint_visit.py --name "v2$base$arm$s" --checkpoint "v2$base$s/u000032.pt" --arm $arm --origins 8300021 --styles 2
    }
  }
}
```

The strength of the two most responsive optical contacts determines the contribution of temporary links. When those strengths are equal the already learned visual reader gets the remaining light. There is no rule about specific characters.

## Pressure at an unsafe speed

The original GPU failures in Fresh were absent in CPU replay. Border repeated both. These differences reinforce the requirement to use the saved device and exact checkpoint for reproducing an incident. The complete time series of diagnostic values are in [the incident table](metrics/incidents.csv). No diagnostic field is sent to the controller.

```powershell
foreach ($device in 'cpu','cuda') {
  $tag=if ($device -eq 'cpu') {'v2boundary'} else {'v2boundaryg'}
  & $py -I -B -u scope_pressure.py --name "${tag}f2" --device $device --checkpoint v2fresh2/u000032.pt --cases 'full,7240033,190' 'full,7240033,776' 'full,7120033,1960'
  & $py -I -B -u scope_pressure.py --name "${tag}b2" --device $device --checkpoint v2border2/u000032.pt --cases 'full,7240033,349' 'full,7360033,268'
}
```

V2RISE uses V2COINCIDENCE as its parent. The old hand acts in a new practice block. A two-parameter logistic contact is fitted from the existing four-frame stability target. It attenuates left-button acquisition while the hand is unsettled. It cannot increase pressure, maintain a drag by itself or steer the pointer. It is part of the circuit output and stays active on every tick. The host has no access to it. Count every unsafe attempted action separately from any action the host blocked.

```powershell
& $py -I -B -u test_rise.py -v
foreach ($s in 2,1,3) {
  & $py -I -B -u rise.py --name "v2rise$s" --checkpoint "v2coin$s/u000032.pt"
  $q="v2rise$s/u000250.pt"
  & $py -I -B -u shared_peak.py check --name "v2rise${s}a" --checkpoint $q --tests short
  foreach ($p in 'v2coin','v2rise') {
    $check=if ($p -eq 'v2coin') {"v2coin$s/u000032.pt"} else {$q}
    & $py -I -B -u edge_starts.py --name "${p}edge$s" --checkpoint $check
    & $py -I -B -u coincidence.py check --name "${p}p$s" --checkpoint $check
    & $py -I -B -u joint_visit.py --name "${p}vis$s" --checkpoint $check --save
    & $py -I -B -u joint_visit.py --name "${p}re$s" --resume "${p}vis$s/interrupted.pt"
  }
}
```

All commands are recipes. Check run IDs with `status.py` before a repeat. A registered command does not certify a completed run.
