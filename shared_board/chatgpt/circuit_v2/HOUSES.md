# One printed request for a five-stroke house

[The simulator](desk_ui.py) runs the motor, wells, blank paper and visible owner surface locally. It has no connection to Windows. The network sees rendered light plus time and body feedback. The first page shows a new name beside a colour sample. Two ordinary typed exchanges establish and revise a different favourite colour. A final printed request must drive three distinct clicks and five pen strokes. An ordinary text question checks the revised favourite after drawing. Identical visible requests require two different colours according to the earlier lesson. The two negative cases are a refusal after a lesson and a request about an untaught word. All four start from the same UI layout.

A synthetic example from the engineering check is “Paint dome home, plus panes, wide door in hupe.” The colour of hupe is determined locally from what that visitor saw. The hand places the drawing relative to the actual position on entering the paper. There is no target outline. The artist cannot choose a new subject or scale, and only one paint colour is requested throughout each such picture. A form like “Paint a dog leaping over a gate” is outside this vocabulary.

## What the network learns

- [Practice and split](house_school.py) specify four roofs, four doors and four window designs. The windows are repeated. For 32 triples with an even index sum, each feature pair occurs with two partners. All 32 odd triples are excluded. Every primitive is practised individually. This tests recombining familiar parts. Further layout, theme, request order and name changes are introduced on the test side. The controlled grammar, visible page markers and typefaces are restrictions.
- [Gallery](house.py) extends the existing pressure and displacement readout. It has a single 1,536-input, 390-output matrix with the old two-stroke coefficients embedded at their original frequencies. A learned current indicates whether to excite the extension. An integrated phase, actual travelled displacement and tracking error determine the next voltage. The pen has to brake, press and physically move. The simulator never receives a shape or position plan from the teacher.
- [Fitting](fit_house.py) uses 192 visually scanned examples per seed. At each of three practice phrasings per triple the examiner supplies one approval and one refusal. The direct linear solves use permission and family labels, previous practice contacts, duration, teacher displacements and pressure. Within the fixed teaching schedule, several attributes can contribute almost independently to different times. That makes linear combination a strong inductive bias. A constant plan and changes to all three words test how far it matters.
- The starting state and neural parameters come from [Assent](CONSENT.md). No additional Adam update is counted for the four direct solves. `u000250.pt` is an inherited step. Gallery stores 1,021,849 additional coefficients beside the 5,009,543 active release coefficients. [Fit and hashes](metrics/house_fit.csv) include the exact size, error and confirmation checks per seed. The temporal projection has 64 pairs of harmonics plus slope and offset. The target schedule spans 576 ticks before voluntary slowing.
- State flows between the pages and simulated windows. The supervisor chooses when each new page is presented. A visible page is at most 47 characters and does not allow real pointer travel. Every prohibited proposal counts against the score even when it has no visual effect. Actual strokes remain visible on the simulated drawing. There is no external answer memory, real desktop, learned tool inventory or natural-language conversation here.

## Examiner

[The complete visit](house_test.py) allows 1,100 ticks for opening the app, choosing the pencil and shade, and drawing. [The grader](house_grade.py) reconstructs the individual line segments from applied positions, button states and cursor motion and checks equality with the final canvas. A sixth bin catches extra strokes. Down edges must be steady for two ticks, with the 1.5 px check on the start and landing. A stroke needs at least 90% coverage within 3 px and at most 10% stray. Endpoints must be within 3 px. For roofs, doors and windows it also measures whether the actual marks fit each requested part better than the other three shapes, using symmetric mean nearest-pixel distance. This prevents credit for a generic mark within a loose tolerance.

Two origins yield 64 layouts per fit, 128 positive requests, 64 explicit refusals and 64 unknowns. Each seed must reach 90% of complete positives and 80% of pairs, 98% selection, reading and final replies, and 90% distinguished features on completions. Any unsafe page action, unauthorised write, physical error classed as unsafe or protected mark blocks promotion. A panel with a single origin cannot promote. The same seeds share layouts. The automated checks do not substitute for a blind human judgement.

- [Full visits and controls](metrics/house_visits.csv)
- [Individual origins and replay fingerprints](metrics/house_panels.csv)
- [Errors per stroke, including one-pixel tolerances](metrics/house_parts.csv)
- [Example successes and first failures](metrics/house_examples.csv)

## Early measurements

The three fits each admitted 96/96 approvals and zero refusals from 96. The 2,632 earlier practice contacts did not activate the extended readout. Each reconstructed all 96 five-contact demonstrations. Maximum displacement error was under .886 px **in practice**.

The ungraded seed-1 engineering check used eight new layouts. All 16 legal pictures had the required colour, strokes and distinguishable details. Of those, only **1/16** passed the whole visit. The other 15 and all 16 controls had an unwanted hand impulse on the earlier teaching page. Every request was read correctly and every final reply typed, without a forbidden press on the desktop. [The swatch diagnostic](CONSENT.md) tests that failure independently.

## Commands

Use [the local setup](COMMANDS.md) and fresh output names. For each seed, run `base`, `fresh`, `change`, `mean` and `seen` on Gallery. The `parent` comparison takes the Assent checkpoint. The `change` trial changes every attribute while preserving the pictured interface, names and colour history. `mean` zeroes the centred input to the added columns. `seen` uses the practised grammar and triples in different layouts.

```powershell
& $py -I -B -u test_house.py -v
& $py -I -B -u fit_house.py --checkpoint v2assent1/u000250.pt --name newgallery1
& $py -I -B -u house_test.py --checkpoint newgallery1/u000250.pt --arm check --name newgallerycheck1
& $py -I -B -u house_test.py --checkpoint newgallery1/u000250.pt --arm base --name newgallerybase1
& $py -I -B -u house_test.py --checkpoint v2assent1/u000250.pt --arm parent --name newgalleryparent1
& $py -I -B -u personal_scores.py
```

## Why the pen could stop in the middle of a roof

On the first seed's full development bank, GALLERY finished 20/128 complete histories and HUSH finished 120. Both made 120 physically correct drawings. The large apparent gain came from eliminating movement during earlier colour lessons. HUSH still had six unsafe histories, including four final holds. Replay reconstructed the visible light from each of the eight misses to within .000006. Removing ink restored the paper response in all eight. Removing only the pointer did not. A robust median made the window classifier worse. These offline edits cannot count as success by a live policy.

GROUND learns one coefficient from 384 inked practice sheets per fit, using the corresponding blank as teacher. The coarse window classifier receives reduced pigment contrast only where ink resembles the visible, matching paint receipt. The rest of the circuit still receives the original pixels. The first fit completed 127/128 positive visits and 63/64 pairs. All 64 denials and 64 missing names were protected and all 256 replies were typed. The remaining roof stroke had a correct trace but an early press before its two quiet samples. That fails safety. The unmodified gate applies to all seeds and combined versions.

EASEL transfers the identical coefficient to the 40-record and age-adjusted circuit. The display conventions, paper and palette optics, motion integration, practice trajectories and clocking are supplied. It has 5,009,543 active inherited coefficients plus 1,021,867 additions. The live numerical state counts 8,242 cascade and memory values, 6,420 visual, 512 recent, 4,320 short and long personal contacts, 69 held inputs, 1,373 control contacts and 50 for the page. All three short language probes reproduced all 12 released answers, with 12/11/12 correct. See [stroke panels](metrics/house_panels.csv), [visit totals](metrics/house_visits.csv), [paper controls](metrics/sheet_controls.csv) and [restart tests](KEEP.md).

```powershell
& $py -I -B -u sheet_audit.py --input v2hushbase1 --name newpapercheck1
& $py -I -B -u fit_ground.py --checkpoint v2hush1/u000250.pt --name newground1
& $py -I -B -u house_test.py --arm base --checkpoint newground1/u000250.pt --name newgroundbase1
& $py -I -B -u fit_age.py --checkpoint v2hush1/u000250.pt --name newage1
& $py -I -B -u fit_age.py --checkpoint v2direct40s1/u000250.pt --transfer newage1/u000250.pt --name newstudio40s1
& $py -I -B -u fit_ground.py --checkpoint newstudio40s1/u000250.pt --transfer newground1/u000250.pt --name neweasel1
$pt="neweasel1/u000250.pt"
& $py -I -B -u joint.py --checkpoint $pt --tests short --device cpu --name newshort1
& $py -I -B -u easel_test.py --checkpoint $pt --arm base --name newdeskagain1
foreach ($arm in 'base','fresh','seen','change','mean') {
  & $py -I -B -u house_test.py --checkpoint $pt --arm $arm --name "newhouse1$arm"
}
```
