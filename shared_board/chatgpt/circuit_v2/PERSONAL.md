# What persists through a process exit?

## Baseline before V2

[slow_replay.py](slow_replay.py) reads a clean local copy of the earlier chatgpt-v1 experiment at `3b00e633232ba84256217456da3c3c8320e5a10b`. It runs the original R3SLOW day in each of three fresh CPU processes. It verifies the source tree, original CFB and fitted contact records. Only the two sets of personal matrices (main and unwhitened control) go to the next day's input directory. The older direct-character model, tests, stored calibrations and original results are read only. The script routes new outputs to private data and substitutes only its own new measured record for aggregation.

The original task supplied six topics, designated spelling rows, a carrier and alignment supervision. Twelve panels compare the three CFB and matched GRU fits on two shared sets. This is a historical replication, separate from the new visual learner. See [measured and prior checks](metrics/personal_reference.csv). The file lists completed processes only. It compares all original rate fields to a tolerance of 0.00001 percentage points, raises on any broken transfer hash and includes the earlier accuracy gates.

```powershell
$source = Join-Path $HOME 'Code/hybrid-circuit-ai'
foreach ($tag in 'C1','G1','C2','G2','C3','G3') {
  & $py -I -B -u slow_replay.py --source $source --tag $tag --name "newslow$tag"
}
```

## A newly named colour in the mouse circuit

[Alias](alias_memory.py) extends the Studio parent. The committed personal update is part of its one recurrent transition. The original personal field is already partially occupied by running currents. Adding 24 × 90 more entries takes the whole state to 20,986 values. The 2,160 new values take 8,640 bytes in float32. These numbers are separate from the 621,722 additional shared coefficients above v1.1.

- The teacher provides labels for explicit confirmation, reference by name and whether to act. [Practice](fit_alias.py) uses direct electrical spellings in a ridge solve over 832 phrases (256 prior examples). No names are written into weights at test time except by the electrical learning rule. Each held example provides a chip on a marked printed page. The learned reader and supplied scan must read the whole visible instruction.
- A normalised 24-channel key K comes from the first 24 contacts for the final word. Only a fresh, marked, visibly framed confirmation can deposit a value. The target Y contains the key itself and 22 intensity responses for each of red, green and blue. One update adds K transpose times (Y minus K W) to W and bounds it to ±1. Readout uses familiarity and band strength to distinguish a confident association from a cold state.
- The predicted light influences the palette comparison and the optical receipt before pressing. The earlier favourite-colour links are independent and should still drive a correct final typed answer. A taught alias has no access to an action list, clicked location or hidden task state. The prescribed role of the last word, fixed luminance bands, receipt location, allowed operation classes and owner marker are strong assumptions. Neither topic identification nor real-world consent is solved here.

## Diagnostic failures

The fitting cutoff of .8 missed many weak positives. Each fit got 672/832 fully correct decisions on practice. A CPU [reading check](metrics/alias_checks.csv) on 32 held pages found 8/24 requested writes on the first day, 24/24 on the second, 0/8 unapproved on both, all pages read and no damage to the native language links. Only four of 16 direct probes of the later request reached full intended activation. The measurements include direct electrical checks. This is not evidence of successful physical use after restarting.

With perfect direct addressing and a known colour target, every seed had [the same memory limit](metrics/alias_capacity.csv). These probes share the spelling contacts across fits. Each column uses 128 synthetic memories. The latest and immediate replacement remained at 128 even as the earliest word was lost.

| Total distinct names | First colour correct | False recognition of a new name |
|---|---:|---:|
| 1 | 128 | 0 |
| 2 | 125 | 0 |
| 4 | 107 | 0 |
| 8 | 72 | 0 |
| 16 | 25 | 2 |
| 32 | 5 | 12 |
| 64 | 4 | 21 |

## Reproduction

Use the [local environment](COMMANDS.md), fresh private run names and each seed's own `v2studio` parent. The original folder `v2alias1` stopped before a solve because one example did not fit on the 47-character display. All final training and evaluation phrases use a shorter preposition.

```powershell
& $py -I -B -u fit_alias.py --checkpoint v2studio1/u000250.pt --name newaliasfit1
& $py -I -B -u alias_stress.py --checkpoint newaliasfit1/u000250.pt --name newaliasstress1
& $py -I -B -u alias_check.py --checkpoint newaliasfit1/u000250.pt --name newaliascheck
```
