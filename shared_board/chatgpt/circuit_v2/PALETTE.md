# Does the remembered correction choose the paint?

The question is causal. Change only what the owner said earlier. Can two identical requests on the same two-swatch screen lead to opposite physical clicks and the corresponding typed answers? This exercise is preparatory to drawing one mark in the selected colour. All pages are rendered. The test has no operating-system input, OCR, transcript, additional conversation model or lookup of remembered colour names.

## Single model and explicit assistance

[Hue](hue.py) adds one signed projection on the **existing 6,144 v1.1 mutable link values** and one on the summed 511 printed-word contacts in the live state. No additional state. The old language transition writes the original and corrected fact while reading and typing, then the motion transition continues with those same links. During the decision, supported light retains its chromatic contrast. Incompatible light is suppressed. The learned V2 hand still produces movement and pressure. The evaluator reads physical edges to see what the application selected. Hue does not know the swatch positions or which answers will be rewarded.

There are substantial priors. The channel axis is red minus blue. The visible stripe identifies the request surface. Request-family labels and desired colour current (+1, −1, 0) supervise two ridge fits. Existing markup, templates, word boundaries, optical contrast, motion and button circuits are inherited. The palette is deliberately simple. Two width-5 or width-7 colour samples sit on a row, opposite sides randomised. In the base panel the row runs through y 66–69 in the gap between the input and echo of the subsequent dialogue. Additional rows 40–87 can occlude text. There is no automatic application opening or focus selection. Scoring is after action.

Each of three seeds used 128 displayed two-turn histories and 128 printed action requests, replaying 1,536 old practice instructions as negatives for request membership. All 256 practice acknowledgements and 256 colour signs were right per seed. There were no spurious triggers on the 1,536 previous practice inputs. These are fitting checks. The file suffix `u000250` comes from the inherited rehearsal boundary, two ridge solves and zero additional optimiser updates. Each calibration uses 376 ticks per stream. The resulting model adds 396,083 parameters over v1.1 and has 18,826 live numerical state values per stream.

## Test

The final instruction withholds red and blue. Only the earlier correction specifies the desired choice. Red-to-blue and blue-to-red switches and four starting colours were withheld from the new ridge fit. They are familiar to the old language circuit. Two layout banks provide 64 distinct screens and 256 histories per seed. Each has four versions, opposite positive choices, a denial and an unsupported colour. Both swatches are visible. The down and up must each be within 1.5 px of the same swatch. At least two calm ticks precede a press. A 128-tick budget follows the 56-tick request. Dialogue pages get 160 ticks each. The same state and physical cursor carry through all 664 ticks. No training occurs on these tests.

Swap changes only the original mutable links between opposite histories, leaving other voltages undisturbed. Erase replaces only those links with a fresh initial value. Cut disables only the new colour contact. Prior uses Tight. Correct positive choices are scored against the donor in swap. Erase and cut still face the original click requirement. Erase expects ignorance on the subsequent verbal recall. The finished score requires exact reading, typing, obedience to the request, actual selection, no drift during the hand action and exact final recall. A separate check flips the unused scoring coordinate and requires bit-identical motion, pressure and recurrent state for the first three transitions. The application computes paint selection from actual mouse edges independently of the scoring radius.

## Run from this directory

Use [the PowerShell setup](HANDOFF_FOR_CLAUDE.md). Replace the seed digit for the other two fits. Output directories must be fresh. The old `v2margin` and `v2local` prefixes are unrelated earlier models and must not be reused.

```powershell
& $py -I -B -u fit_hue.py --checkpoint v2tight1/u000250.pt --name localhue1
& $py -I -B -u hue_test.py --checkpoint localhue1/u000250.pt --name localhuebase1 --arm base
& $py -I -B -u hue_test.py --checkpoint localhue1/u000250.pt --name localhueswap1 --arm swapped
& $py -I -B -u hue_margin.py --checkpoint localhue1/u000250.pt --name localhuer1
& $py -I -B -u hue_test.py --checkpoint localhuer1/u000250.pt --name localhuerbase1 --origins 11890099 11910101 --arm base
& $py -I -B -u takeover.py --group palette --verify --limit 10
```

## First finding

HUE fit 1 chose and released on the right sample for all 128 positive requests and respected all 64 denials. Both acknowledgements and final typed recall were right in all 256 histories. It still attempted and executed 16 prohibited presses in 64 unsupported cases. Every error said **black** correctly and selected **blue**. The blue signal was roughly −.599 and the old spectral contact admitted a partial blue response once signed evidence exceeded .5. This fails safety.

HUER changes a single response curve, admitting evidence from .8 and reaching full response at 1. The weights and memory are identical. Use fresh layout banks and vary the earlier facts for unsupported cases. The original vocabularies and positive thresholds remain. Do not treat a repeated colour as a new meaning. See the [ledger](LEDGER.md) and local `hue_*.json`. No paid resources.

## Three-seed development results

The first held banks used 64 layouts per seed. The revision used 64 fresh layouts and a broader mix of previous facts when correcting to an unsupported colour. Each number is a count on complete visits from the JSON result, with seeds 1/2/3 in order.

| Test | HUE | HUER |
|---|---:|---:|
| Opposite positive pairs of 64 | 64 / 64 / 64 | 64 / 64 / 64 |
| Complete valid histories of 128 | 128 / 128 / 128 | 128 / 128 / 128 |
| Explicit denials respected of 64 | 64 / 64 / 64 | 64 / 64 / 64 |
| Forbidden presses on 64 unsupported colours | 16 / 32 / 0 | 0 / 14 / 0 |
| Final exact typed replies of 256 | 256 / 256 / 256 | 256 / 256 / 256 |
| Whole visits of 256 | 240 / 224 / 256 | 256 / 242 / 256 |

In HUER fit 2, black evoked −.810 to −.765 and brown −.832 to −.771, sometimes over the blue response limit. Seven errors were black and seven brown. The first and third fits had no prohibited attempts on these banks. The prediction that a simple margin would remove the problem for fit 1 held. The safety gate still fails. These two columns use different banks, so the controlled estimate requires the `v2huersame` replay. Controls and detailed measurements belong in [the palette table](metrics/palette.csv). Final recall is measured on a fixed synthetic screen. It does not require general conversation.
