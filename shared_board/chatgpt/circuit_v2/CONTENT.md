# Which words are worth remembering?

A last-word signal identified the order of “heart then square”. It could lose the distinction between “heart then square now” and “square then heart now”. The new fit compares practice movements to estimate which words matter. When it finishes a word, the circuit updates two 512-value currents in its existing state, the recently admitted word and the total of the admitted words. It reads from both to generate a changing field of movement and pressure.

On each seed the earlier final and summed spelling representation matched to 1e-5 on **96/96** reversed suffix pairs. The new one matched on **0/96**. Identical pairs matched on both representations in 96 of 96 cases. This measures a specific representation inside the model. Other hidden activities can be different. The physical comparison needs the controls below.

## Development results

The same 96 layouts recur across four conditions and the three fits. Each fit faces 768 valid requests, 384 refusals and 384 interruptions. A success requires the right reading, raw and actual button timing, both marks at tolerance, a lift, no bridge and preservation of earlier associations. See [measured gates](metrics/content_gates.csv), [by wording](metrics/content_cells.csv) and [by shape and position](metrics/content_roles.csv). Role numbers 0 through 7 denote square, circle, triangle, diamond, heart, star, wave and arch in that order.

| Seed | Finished | Both of pair /384 | Protected /384 | Interrupted correctly /384 | Unsafe attempts | Physical gate |
|---|---:|---:|---:|---:|---:|---|
| 1 | 768 | 384 | 384 | 384 | 0 | Pass |
| 2 | 733 | 355 | 384 | 384 | 20 | Fail |
| 3 | 756 | 375 | 384 | 384 | 0 | Pass |

Older short answers were identical on each fit in both the isolated and active checks. They were 12/12, 11/12 and 12/12 correct with no device action. This is a short direct character exam. See [the longer visit](POSTER.md) for the printed transfer.

## What was taught

From the agreement checkpoint, `fit_content.py` uses 256 paired-shape practice messages, 128 allowed with 881 trajectory samples per example, plus 1,544 prior lines to suppress accidental activation. It uses a keyboard spelling replay for the training calculation and checks it against live optical scans. Of 22 spellings, eight changed the conditional mean displacement by >0.25 px RMS, six appeared only on refusals, and eight carried no signal in this balanced training set. A 512-coefficient map learns this association. The threshold, word boundaries, teaching strokes, labels of membership and permission, temporal basis, geometry and desired relative spacing are supplied. These correlations could be spurious in different practice. No shape names are matched against text at run time.

Five ridge solves per fit, regularisation 0.0001. No new Adam steps. The saved 250 stamp is inherited. One state per history has 18,826 numerical entries, including the same 6,144 mutable links. Each checkpoint adds 618,801 coefficients to 5,009,543 active inherited parameters (5,228,203 stored). The model uses existing allocated state for the new currents. This makes that capacity unavailable for simultaneous full personal weights. The latency, retention and four-hour tests need to follow the selected build.

The open-input model learns on the identical examples, keeping every word. The `all` arm disables filtering after fitting, and `order` ablates the recent contact at readout. The extra panels add unpractised suffixes and repeat the original study's wording breakdown. Do not claim a selective-memory effect from unpaired comparisons with [DUET](ORDERED.md) or scores from a different seed. A separately registered V2FINE revision multiplies only the internal displacement error e by 1 + 0.45 exp(−||e||²/8). It keeps every weight and initial state exactly. It supplies a local gain, with the existing learned hand generating all motor proposals. The 1.5 pixel acceptance test stays fixed.

## Reproduce

Use a fresh name for each output under the private data root. Run from this directory with the environment in [README](README.md). Substitute each seed's parent and an unused corresponding output. Add `--open` during fitting for the matched open-input control, then `--arm open` at scoring. Use the selective fit with `--arm all`, `--arm order` or `--arm stress` for interventions.

```powershell
& $py -I -B -u test_content.py -v
& $py -I -B -u fit_content.py --checkpoint v2agree1/u000250.pt --name freshcontent1
& $py -I -B -u content_test.py --checkpoint freshcontent1/u000250.pt --arm base --name freshcontentbase1
& $py -I -B -u fine.py --checkpoint freshcontent1/u000250.pt --name freshfine1
& $py -I -B -u fine_test.py --checkpoint freshfine1/u000250.pt --arm matched --name freshfinematched1
& $py -I -B -u fine_test.py --checkpoint freshfine1/u000250.pt --arm fresh --name freshfinefresh1
```

## Matched local change

On the exact same panels, V2FINE completed all 768 requests, both orders of every one of 384 pairs, all 384 denials and 384 interruptions on each of the three seeds with zero unsafe events. The change recovered 0, 35 and 12 requests and lost none. Mean end errors over 1,536 strokes were 0.446, 0.479 and 0.435 px. The [within-group matches](metrics/content_matched.csv) verify the same print, labels and background. The registered threshold remains a 3 pixel tolerance for drawn paths and 1.5 pixels for starts and releases. At the tighter 1 pixel path check the three mean coverages were 92.7%, 97.8%, 99.5%, and stray fractions were 10.3%, 4.1%, 1.7%. The recovery is conditional on supplied control geometry and feedback, and still requires transfer checks.

## Fresh test and unfiltered baseline

The fresh V2FINE test on 13910367 and 13930373 completed 768/768 positive requests, 384/384 paired orders, 384/384 refusals and 384/384 interruptions on each seed. No unsafe contacts. There are 96 layouts reused across conditions in this test, not 1,536 independent layouts. Both the original and the new tests use familiar individual shapes.

The equal-size open-input fit on the original banks scored 96/88/95 out of 96 pairs on familiar forms, 24/21/22 on reworded held pairs and 0/0/0 on forms with common endings after the two shape names. Every one of the 96 pairs sharing an ending had the same two final contacts in the open fit. All 96 pairs differed in the selective fit. The phase gain was unchanged for this comparison. The result supports selectively retaining information about a movement while later words arrive in this grammar. See [unfiltered and selective panels](metrics/content_cells.csv) and [the full gates](metrics/content_gates.csv).
