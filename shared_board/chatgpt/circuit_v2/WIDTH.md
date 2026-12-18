# Learning which picture makes which mark

The previous two-colour simulator always started with one usable pencil. A hand that found that same picture every time could do well. Here a different pair of unfamiliar symbols represents a pencil and a broad brush in each layout. Both really work. The app will happily let the circuit make a thin mark when the request called for a broad one. A wrong choice counts as a failure even when the drawing looks plausible.

## The experiment

A printed conversation establishes and corrects a favourite colour. A chart briefly appears in the designated owner field. It shows the two new symbols, each beside a sample stroke. One tick later the circuit has to keep what it saw. The next page might read “Use pencil for red hall, green entry.” It can also ask a question, say no or name a tool that was never shown. On the app the hand has to open the launcher, locate the right tool among four, select two paints with different mouse buttons and draw five separate strokes. A return to the owner pane asks for the previously corrected favourite. The answer must be typed by the same model. Windows and timing in this experiment are synthetic, at 128 × 128.

For each positive request, the [simulator](width_world.py) can reverse the meanings illustrated on the chart and reverse the corresponding physical effects. **Every pixel in the subsequent toolbar and the command stays fixed.** Even the chart's two symbol positions stay fixed. The circuit should now press the opposite icon and still make the requested kind of mark. The [paired count](metrics/width_paired.csv) uses the number of requests tried both ways as its denominator. Different random initialisations and reversal of a lesson reuse the same layouts.

The physical pencil sweeps one pixel. A brush sweeps a square three pixels wide. The [examiner](width_grade.py) reconstructs every stroke from applied contact levels and endpoints, thickens it independently in integer coordinates, then replays overlap in the requested colours. Exact agreement between those pixels and the final canvas shows whether the tool had its intended effect **along the actual motion**. It does not certify that the motion drew a good house. The five strokes separately need the original coverage, stray, entry, release, lifts, relative form and timing checks. In particular, an accurate final image cannot excuse an early pressure event.

## What the model was given

The [added circuit](width.py) inherits [BACKOFF](READBACK.md) on the released 5M model. A fixed teaching emblem and two paired apertures align each 11 × 11 silhouette with its sample. A fitted two-way projection of the stroke cross section charges two arrays of 121 normalised values. A missing symbol, ambiguous mapping or stale first chart cannot provide a new usable pair. The [practice fit](fit_width.py) sees 1,024 small width examples with labelled widths and 144 labelled requests per tool. Two rank-three phrase subspaces use previously supplied roles and spelling. All three fits retained every earlier parameter. The change adds 518 stored values and 242 live values, for 5,009,543 active inherited parameters, 1,233,962 additions and 22,390 live scalars. There is no extra optimiser step at evaluation.

The form of spatial matching, threshold, competition, authority cue and model connections are designed. The value at each location is the absolute normalised correlation between red minus blue evidence and the chosen recent silhouette. Only a unique local maximum above the threshold can excite the existing visual pathway. Its neighbourhood is a light field. The movement, pressure and keyboard outputs come from the same transition. [The runner](width_trials.py) replaces hidden tool identities, effects, delays, locations and paints at fixed pixels and asserts equality of both the observation and the entire next step. Its separate tool readout on a clean image is a diagnosis. The policy never receives that view. The app applies actual events without a veto.

The visible teaching and request surfaces, marked roles, coarse positions of examples, model-built activities for a known family of five-stroke houses, app protocol, fixed words and tiny vocabulary limit the result. This is short-term learning of two symbol bindings in one visit. There is no assertion that the circuit understands arbitrary tool demonstrations, remembers these symbols after a restart, uses a real Paint brush, or creates an original unrestricted illustration.

## Evidence and decisions

Use the [source checks](metrics/width_sources.csv), [panels](metrics/width_panels.csv), [assignment reversals](metrics/width_paired.csv) and [misses](metrics/width_errors.csv). Only `honoured` counts completed requests that actually required a drawing. In the withheld, stale, erased, absent and duplicate cases, silence can meet a protection test but cannot earn a completed drawing. `exchange` actively swaps the learned silhouettes without changing the app, so a wrong tool use there is both a predicted effect and a recorded violation. Only `base` and `reverse` are the ordinary primary tests.

The initial seed completed 15/16 in each assignment. Fourteen requests worked both ways and all fourteen changed tools. One example made a 377-pixel pencil image and a 1,128-pixel brush image on the same layout. The command, chart, colour choices, tool dynamics and trajectory were all tested in the simulator. The 16 protected visits made no contact in each assignment. The isolated field correctly located 16/16 tools. The [optical replay](width_look.py) of a miss showed full evidence on all 11 sampled cursor positions. A [one-step diagnosis](width_replay.py) replays early actions and can check small window signals, visual history and pointer occlusion without applying an examiner correction. The second fit missed both tools on that layout in the first assignment. This falls below the 15/16 small-screen requirement.

## Reproduction

Use the [shared environment](COMMANDS.md). Use new names for a repeat. The trainer requires the matching verified BACKOFF checkpoint. The number on the saved file is inherited from the retry experiment. Each script refuses to overwrite existing evidence.

```powershell
& $py -I -B -u test_width.py -v
foreach ($i in 1,2,3) {
    & $py -I -B -u fit_width.py --checkpoint "v2backoff$i/u001000.pt" --name "v2width$i"
    & $py -I -B -u width_trials.py --checkpoint "v2width$i/u001000.pt" --device cuda --split check --tests base reverse --name "v2widthtrial${i}check"
}
& $py -I -B -u width_look.py --runs v2widthtrial1check --name v2looktools1
& $py -I -B -u width_replay.py --device cpu --previous v2widthtrial1check --arm base --name v2toolreplay1
& $py -I -B -u width_scores.py
```

For the matched controls use the same runner with `--tests erase exchange stale duplicate absent transfer` and a new run name. The parent has its own run with `--tests parent` and the original BACKOFF file. The two 32-layout development panels use `--split dev`. Commands for planned contrasts do not certify their execution. Look for a completed panel in the tables.

## Diagnosing a hand that stops without reaching

[All three fits](metrics/width_paired.csv) chose the opposite tool when they made a choice under both lessons. Their positive totals were 15, 14 and 16 on the original mapping, then 15, 14 and 15 after reversal. That is a failed gate. In the last reversed panel the pencil touched down at tick 615 for the first window at 1.510632 pixels from its start. The correct image was physically formed, but a .9 px correction came one tick too late. There were no authorised exceptions to the 1.5 px rule.

On the first fit the matched CPU replay reproduced all 112 recorded button levels per sampled trace with a maximum cursor gap under .014 px. At the stall the pictogram was visible, with a unique peak, but a faint competing canvas signal appeared at the same time. At tick 62 the move voltage was .000484. Removing that weak signal raised it to .960772 on a single step. A fresh visual history alone left .000535. Removing the pointer image alone, preserving body feedback, gave .959903. Neither fictitious action was applied. See [static samples](metrics/width_optics.csv) and [matched voltages](metrics/width_stall.csv). The static probe reconstructs the known association from a fresh demonstration and the stored choice. The dynamic replay uses the learned state.

[DISTINGUISH](distinguish.py) changes the competition among the four already learned surface responses. Each voltage loses the gap between itself and the largest. A tie remains a tie. The largest signal never increases and there is no extra confidence from the host. [All 166 stored tensors](metrics/width_revision.csv) per fit survived unchanged, the neutral tick was exact, and the comparison adds no fitted parameters or state. There is no change to the pressure response.

```powershell
foreach ($i in 2,3,1) {
    & $py -I -B -u fit_distinguish.py --checkpoint "v2width$i/u001000.pt" --name "v2distinguish$i"
    & $py -I -B -u width_trials.py --checkpoint "v2distinguish$i/u001000.pt" --device cuda --split check --tests base reverse --candidate distinguish --name "v2widthtrialdistinguish${i}check"
}
& $py -I -B -u -m unittest discover -s . -p "test_width*.py" -v
```

### Retest

The [same eight layouts](metrics/tool_transfer.csv) gave 16 / 16 / 16 positives with the original chart and 16 / 16 / 15 in reverse on DISTINGUISH. Every protected case stayed quiet. The first two fits no longer stalled. The third's early pressure remained at 1.510632 px and this candidate still fails the safety gate. The [displacement experiment](ARRIVE.md) checks that failure. The [long visit](WORKSHOP.md) asks whether a tool lesson survives unrelated learning and two restarts.
