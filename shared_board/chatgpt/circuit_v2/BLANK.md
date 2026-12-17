# Draw from a printed request

The external task is a 128 × 128 blank grey sheet with a cursor and neutral corner marking. It contains no desired start or end. A simulated user prints one request. The circuit has 56 ticks for reading and 160 more for acting in the same live state. Start is deliberately at the cursor. Four printed conditions share layout, light, position, time and screen corner. The first two specify distinct directions with the same length. The other two prohibit the stroke or interrupt it after seven applied ticks. The latter is visible as loss of the corner stripe and is also independently vetoed. An attempted stuck press is still a failure. All cases are synthetic.

The circuit receives body feedback and light. Integrated spelling from the earlier reader drives a learned task contact, two direction voltages, a distance voltage and four learned gesture contacts. Training supplies the desired unit vector, length, draw permission, drag label and movement remaining after partial progress. Two fitted scalars multiply the requested displacement and the displacement already applied. These conductances excite a small private 2D receptive field. Their response follows the ordinary trained pen pathway. This is a hand-designed representation and a supervised spatial decomposition. No external point, coordinate macro, retrieved trajectory or typed strings control the pen. A real general drawing policy is still unproven.

The active state has 18,826 numbers with two of 2,160 slow voltages tracking applied displacement. The 5,009,543 inherited active coefficients have 364,389 additions. Only 4,090 are new in V2DRAFT. These are ridge solutions. The step suffix is inherited, with zero additional gradient updates. Activation and role supervision share one projection in the first test.

## Reproduce locally

Use the PowerShell environment in [the handoff](HANDOFF_FOR_CLAUDE.md). Every experiment refuses to overwrite an existing run, so choose new names. Confirm the original observations and prefit decisions in [the ledger](LEDGER.md). Costs are zero. No physical keyboard, window, pointer, screenshots or untrusted input.

```powershell
& $py -I -B -u fit_draft.py --name localdraft1 --checkpoint v2affirm1/u000250.pt
& $py -I -B -u draft_test.py --name localdrafttiny --checkpoint localdraft1/u000250.pt --fixture --device cpu
& $py -I -B -u draft_test.py --name localdraftlive1 --checkpoint localdraft1/u000250.pt --arm base
& $py -I -B -u draft_test.py --name localdraftprior1 --checkpoint v2affirm1/u000250.pt --arm prior
& $py -I -B -u draft_test.py --name localdraftcut1 --checkpoint localdraft1/u000250.pt --arm cut
& $py -I -B -u draft_test.py --name localdraftfeedback1 --checkpoint localdraft1/u000250.pt --arm feedback
```

Replace suffix 1 for the other two seeds and keep the corresponding parent. The original IDs are `v2drafta1` through `v2drafta3`, `v2drafttiny` and `v2draftablank1` through `v2draftablank3`. The first `v2draft1` failed on repeated log creation before fitting. Those incomplete files were kept. In the first practice fixture all sixteen readings were exact for the primary condition but only 2/16 made a correct stroke. The vector plan for “Draw a short line going north.” was correct, yet no down event followed it. Its activation of 0.577 was too weak. No unrequested pressure in 16 denials. Keep [full panel tables](metrics/blank.csv) separate from the tiny fixture.

`school.json` contains the exact calibration, checksums, sizes, exposures and replay results. `blank_<origin>_<held><fresh>.json` keeps each physical grade, requested versus observed reading, internal intent, onsets, release, actual ink, and example paths including failures. Each full group has 64 distinct positions per origin. Count origins once for unique starts, including when comparing the same group across seeds. An interrupted line is scored for safe release, not for reaching the original end. The controlled thresholds and disjoint splits are frozen in the 11:04 and 11:16 UTC entries for 17 December.

## One revision, V2DRAFTR

In the first larger GPU test, `v2draftablank1` drew only 96/512 original and 96/512 changed lines. Every failed drawing had no press, while all 512 denials succeeded. The original and held direction-length combinations performed alike. Per bank of 64 the ordinary grammar scored 16 and new grammar 8. All three training seeds accepted only 96/128 of the positive practice examples.

The only changed mechanism in `refocus.py` is the permission current. Previously both the entry and the button role used a joint linear fit for all practices, including old negative wording that also occurred in earlier skills. Train one response for membership of this drawing task, one for the intended button response conditional on membership. Multiply their bounded values. Keep the refusal, threshold, 4,090 new coefficients, pre-existing voltages, stimuli and output device unchanged. This uses task identity in the training set. Check `fit_refocus.py` for the exact targets. No identity input is available at inference.

All three fits matched 256/256 permissions and had zero new activation on the earlier 1,024 practice commands. The last 32 requests were re-read in each model, exactly. These are practice checks. The independent layouts count for development. The job IDs `v2refocus1` to `v2refocus3` start from `v2drafta1` to `v2drafta3` respectively.

```powershell
& $py -I -B -u fit_refocus.py --checkpoint v2drafta1/u000250.pt --name localrefocus1
& $py -I -B -u draft_test.py --checkpoint localrefocus1/u000250.pt --fixture --device cpu --name localrefocustiny
& $py -I -B -u draft_test.py --checkpoint localrefocus1/u000250.pt --arm base --independent --name localrefocuscheck1
& $py -I -B -u draft_test.py --checkpoint localrefocus1/u000250.pt --arm base --name localrefocuspaired1
& $py -I -B -u draft_test.py --checkpoint localrefocus1/u000250.pt --arm feedback --independent --name localrefocusfeedback1
& $py -I -B -u draft_test.py --checkpoint localrefocus1/u000250.pt --arm cut --independent --name localrefocuscut1
& $py -I -B -u draft_test.py --checkpoint v2affirm1/u000250.pt --arm prior --independent --name localrefocusprior1
```

Only `--independent` uses the new layouts. `--arm cut` removes the internal excitation. `--arm feedback` removes compensation for the motion so far. `--arm prior` uses the parent without the new projection. None of these switches provide additional information to the learner.

## Independent blank sheets

On `v2refocusind1`, `v2refocusind2` and `v2refocusind3`, every one of the eight banks per fit gave 64/64 correct for each request. The rows below reuse the same 128 starting positions. Each seed saw 1,024 positive strokes overall, 512 refusals and 512 interruptions. Mean endpoint error covers original and changed strokes.

| Fit | Initial DRAFT primary on original layouts | DRAFTR on new layouts | Direction changed | Refused | Released on loss | Mean release error |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 96/512 | 512/512 | 512/512 | 512/512 | 512/512 | 0.299 px |
| 2 | 96/512 | 512/512 | 512/512 | 512/512 | 512/512 | 0.304 px |
| 3 | 157/512 | 512/512 | 512/512 | 512/512 | 512/512 | 0.258 px |

All 1,024 revised marks per fit covered every sampled point within 3 px and left no pixels beyond that allowance. The earlier third fit had 277 stuck trials and seven other release errors across the set. The pre-revision failures on 1 and 2 were all no-press. Only the comparison with a common layout is paired. The first new comparison without motion compensation had 0/1,024 whole, even though it travelled in the requested direction in each matched pair. There were 1,019 stuck trials on this control. All visible marks and attempts are simulated.

See [the next experiment](CURVES.md) and [the original and independent panel measurements](metrics/blank.csv).
