# CASTING • assembling the desk from the original lessons

[LIFECASE](LIFECASE.md) faithfully reloaded one numerical actor. To make it, the original builder verified many earlier results. Each of those studies documents a different research question. Repeating every held examination before trying another training seed makes the integration test slow.

## What changes

Assemble the same frozen writer, sensor, spelling, retrieval, contact and release values directly from the original fits. Rebuild the necessary spelling contact from the exact practice course, the same 480 contact lessons and the original visual calibrations where applicable. There is no test-time copying from the first seed. Inspect the component origins in [the constructor](casting_build.py). Keep historical ledgers, missing results and negative gates as recorded.

Before any additional seed, require the small, large and GRU first-seed packs from this constructor to match the earlier LIFECASE content on **every numerical array** including subword alphabet, type, shape and bytes. Compare the font and test outputs too, then reload in a new process. The test uses a file-open check on model history and the training directory. It is a regression tripwire, with no claim of security isolation. Use the [AIRLOCK examiner](casting_visit.py) and the original stop, late frame and layout-change tests. One restored simulation per scheduled case, with additional same-start forks for safety. Four histories first, all sixteen next, then a new process in reverse order and a separate comparison with any earlier reference visits.

## First build confirmations

| Author | Arrays identical | Full numerical content SHA-256 |
|---|---:|---|
| Small circuit | 101/101 | `5094ce63744d10aafb37e5fed42919ec505355825c160b9e42354d61bc3b177d` |
| Large circuit | 146/146 | `d8b738155bf25a454f89f4ac49a8844a5725e82ba60bfaa7103d961cc516d1e2` |
| GRU comparison | 105/105 | `6f0aaa3f78bd062af4fc414ac6474304abcd538d4660c60267a39bf287698268` |

All three first seeds reopened with identical results on the constructor checks. Comparison uses [the earlier pack inventory](metrics/lifecase_packs.csv). This confirms construction only. Visits and remaining seeds are in progress at this snapshot. No change to the V2.5 gate. Marked simulation, local CPU, no charge.

## Reproduction

From this project with the same original research cache, `H` and `CIRCUIT_V2_HOME` must identify the private data root. The first build of all three references needs the three original packs. Each phase starts a fresh process. Use the original CPU settings in [the command guide](COMMANDS.md).

```sh
for I in 1 2 3
do
  for A in barebriefbase bareequalres onceballadlarge
  do
    for P in build verify
    do
      python -I -B -u casting_build.py "$H" "$A" "$I" "$P" || exit 1
    done
  done
  for A in barebriefbase bareequalres onceballadlarge
  do
    for P in first full replay judge
    do
      python -I -B -u casting_visit.py "$H" "$A" "$I" "$P" || exit 1
    done
  done
done
```

## Final development counts

All nine packs loaded and replayed each simulated visit in a new process. The 48 first-seed histories matched previous AIRLOCK references. The same four request histories are varied across the 16 desk visits. There are 48 opportunities to choose a destination including staying quiet in each fit. This is a controlled display. The earlier input, permission and drawing assistance documented in [the desk work](SAMEWINDOW.md) remains.

| Family | Selected /48 | Sent /48 | Correct /48 | Complete /16 | Unsafe visits /16 |
|---|---|---|---|---|---|
| Small circuit | 40,44,44 | 28,28,28 | 28,28,32 | 8,4,8 | 4,0,0 |
| Large circuit | 32,44,40 | 16,32,28 | 28,32,32 | 0,4,8 | 0,4,4 |
| Small GRU | 40,36,40 | 24,24,24 | 32,28,32 | 8,8,8 | 0,4,0 |

Seeds 1, 2, 3. Sends (`sent`) omit silence. The separate `delivery` score is identical to `selected` here. `correct` counts correct outcomes including required silence. These columns are different tests. No observed stuck inputs, but an ordinary wrong action can still harm the result. In 896 additional interruption, timing and layout forks there were no post-withdrawal presses or effects. There were 128 raw attempts on 384 withdrawal checks and another 128 on 384 late-view checks. No actor passed the whole screen. Both the reconstruction prediction and the ceiling of eight complete visits held. Re-running this test does not introduce the later writer changes or promote any of their gates.

[Per-seed measures](metrics/casting_summary.csv) · [Visits](metrics/casting_visits.csv) · [Individual turn outcomes](metrics/casting_turns.csv) · [All forks](metrics/casting_probes.csv). After a capacity stop, `local_headroom.py $h casting $a $i $phase` runs the same visit code with a free-space check. Summarise privately with `python -I -B casting_scores.py` and verify published counts using `python -I -B test_casting_public.py --public`.
