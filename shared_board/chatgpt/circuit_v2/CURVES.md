# Named curves in the same circuit

This is a simulation on a blank sheet. It asks for one particular familiar shape, at a practised or an unpractised size pairing, from a printed line. It cannot demonstrate unrestricted drawing. No desktop control, saved screenshots or command injection.

## What the circuit actually gets

An ordinary page shows a request, followed 56 ticks later by a blank sheet containing its cursor and the usual neutral surface cue. The request is photographed and read internally. The grading process never supplies the intended figure, size or a waypoint to the model. The pen moves solely through relative drive voltages. The sheet shows only ink laid down by those movements. The sheet and body state are identical in four worlds, the two draw requests with different names, a refusal and an interrupted request. A spontaneous event during reading, a wrong reading or drift in the original links and colour contacts fails a trial.

## Where the shape comes from

The teacher in `wave_school.py` demonstrates eight one-stroke shapes. A square starts at its upper left. Hearts and stars are included deliberately because a teacher with a smooth reach profile can miss the sharp turns. The teaching labels are family membership, permission, button type, extent, arc length and sampled positions for fitting. This is training with strong supervision. Eight groups of 32 readings include 128 drawn requests and 128 denials covering 16 of the 24 name and size pairs. The same figure masters are repeated. Never count 256 independent drawings or claim unseen shape names.

The circuit stores a learned direction for each harmonic in its conductances. The active command supplies the coefficients. A single slow voltage starts increasing as pressure is applied and slows if the pen falls behind. The projection uses a drift term and ten sine and ten cosine terms on each axis. It produces paired local optical currents in the private field from [the line experiment](BLANK.md). A held press, cancellation and the next step all come from the same state. Mathematically the internal focus displacement along one axis is

```text
size × [a × phase + sum_k (b_k × sin(2πk phase) + c_k × (cos(2πk phase) - 1))]
```

The basis, the coupling of phase to motion, the physical conventions and the role of pressure are supplied. The learned coefficients combine the word contacts directly, without a per-name physical trajectory at inference. This uses 25,039 extra coefficients over V2DRAFTR. Size and name separation and the private sensory projection are strong design assumptions. Test them against frozen phase, disconnected focus and the parent.

## Commands

Use the setup in [the handoff](HANDOFF_FOR_CLAUDE.md). Three independent starting circuits are required. These examples use fresh local names for seed 1. A fit is four small least-squares solves after direct reading, with no extra Adam steps. The suffix is inherited. `school.json` and `practice.json` give the fitted results and measured observations.

```powershell
& $py -I -B -u fit_wave.py --name localwave1 --checkpoint v2refocus1/u000250.pt
& $py -I -B -u wave_test.py --name localwavefixture --checkpoint localwave1/u000250.pt --fixture --device cpu
& $py -I -B -u wave_test.py --name localwavebase1 --checkpoint localwave1/u000250.pt
& $py -I -B -u wave_test.py --name localwavefrozen1 --checkpoint localwave1/u000250.pt --arm frozen
& $py -I -B -u wave_test.py --name localwavecut1 --checkpoint localwave1/u000250.pt --arm cut
& $py -I -B -u wave_test.py --name localwaveprior1 --checkpoint v2refocus1/u000250.pt --arm prior
```

The eight full `bend_*.json` panels contain the scores and sampled traces. The two synthetic layout banks share the 128 cursor positions across the paired conditions and seeds. The first bit of each suffix indicates held name and size combination, the second different wording. A restart, safety check or retention result on another candidate cannot qualify this one. [Ledger](LEDGER.md) has the preregistration dated 17 December at 11:26 UTC.

## Results and the one change to tracking

Each seed had 128 cursor starts, each repeated for four combinations of size familiarity and wording and two positive requests. A separate refusal and interruption accompanied each pair. In order by seed the first policy made 835, 969, 955 of 1,024 correct. It obeyed all 512 refusals and 512 interruptions per seed. Zero of 128 waves worked in the first fit, despite making all 128 arches and circles. The second missed 25 paths and 30 releases. All 69 third-fit misses were at release. WAVE missed the joint target. The actual mean coverage at 1 px was only 54.7%, 53.5%, 62.5%.

V2WAVER halves the permitted lag in the phase equation. It reuses the fitted currents and changes zero weights. Retest on independent layouts, then cross-check on the previous ones. A curved stroke begins wherever the pointer already is. No blank page test here asks for a multi-object drawing or an unseen shape category.

```powershell
& $py -I -B -u tight_wave.py --name localtight1 --checkpoint v2wave1/u000250.pt
& $py -I -B -u wave_test.py --name localtightbase1 --checkpoint localtight1/u000250.pt --arm base --independent
& $py -I -B -u wave_test.py --name localtightpaired1 --checkpoint localtight1/u000250.pt --arm base
```

## V2EASE near contact

In a previously registered 128-tick motor panel, one drag reached the correct target and hesitated before pressure. At 1.427 px from the centre it was inside the score radius yet beyond the onset contact. V2EASE leaves both radii and the timing alone. Fit three more readouts on the 404 final-layer voltages. The 1,215 coefficients estimate a small displacement and whether to move. The teacher supplies a velocity proportional to centre error with a 0.55 px cap. The coupling is strongest within 2.5 px when slow, free, seeing a single mark and outside the steep 1.35 px readiness contact. See [ease.py](ease.py). This coupling and the existing optical location estimate are supplied machinery. A learner still chooses movement and pressure.

Each fit uses 8,192 cached examples from the parent's own approaches, 250 Adam updates, clip 1 and 1,024 sampled examples per update. It changes only the correction. The first run `v2ease3` accessed a substituted telemetry channel and aborted before optimisation. `v2easea1/2/3` use the retinal centre and strength. The three training RMSEs fell from .150/.154/.148 to .056/.062/.052. Every new checkpoint reloaded with numerical identity for the model, simulation, training state and optimiser. A correction to the selected GPU drag on seed 3 brought release from tick 131 to 78. However, the sum in the original batch stayed 199/200 on that seed. Preserve the failure.

```powershell
& $py -I -B -u fit_ease.py --name localease3 --checkpoint v2tight3/u000250.pt
& $py -I -B -u late_drag.py --name localdelay3 --checkpoint localease3/u000250.pt
& $py -I -B -u trace_late.py --name localtrace3 --checkpoint localease3/u000250.pt
& $py -I -B -u ease_test.py --name localhome3 --checkpoint localease3/u000250.pt
```

Use the paired parent with the same commands and fresh directory names. Review [timed_drag.csv](metrics/timed_drag.csv), [motion_fit.json](metrics/motion_fit.json) and [curve_panels.csv](metrics/curve_panels.csv). The development homes have 128 near and 128 far starts, four requests per start. Exact setup and cutoffs are in [LEDGER.md](LEDGER.md). All costs here are US$0.

## Three-seed revision

Independent V2WAVER positives were 1,024/984/939 of 1,024. Mean path coverage at one pixel was 61.4/79.6/82.3%. The smallest per-name, per-condition results were 16/16, 11/16 and 9/16. The last two fits fail the 80% floor in those groups. A frozen phase in the original WAVE gave zero of 1,024 per seed. A successful stop does not prove the shape. The poor one-pixel results are a further reason to keep the narrow 3 px description.

The original V2EASE batch failed for a different reason after the drag improved. On the double-click request on the same layout the two down/up pairs were 50/53 and 83/85. The 30 tick gap exceeded the original 20 tick maximum. Independent close and far approach totals were 1,024/1,024/966 across the original parent, and 1,024/1,024/1,002 after the learned motion correction. Five pressed-at-deadline cases became two on fit 3. No safety pass. V2EASER substitutes only the small optical displacement currents to fit 33 coefficients. Run `& $py -I -B -u local_ease.py --checkpoint v2tight3/u000250.pt --name localeaser3` and then the original late and home commands with that checkpoint.

## EASER result

On 1,024 held home starts the ten-current revision completed 921/895/861 by seed. Seed 3 had one held button at timeout. It passed the selected drag in all three fits, as did EASE, but completed only 200/200/199 of the 200 original trials per seed. It made the broader problem worse. Keep the late interaction as a reproducible negative and leave EASER out of the colour and ink candidates. No silent extension of the click gap or 128-tick limit.
