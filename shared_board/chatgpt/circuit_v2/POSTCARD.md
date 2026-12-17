# A single visit with coloured ink

The same v1.1-derived circuit reads an owner statement, types the answer, reads a correction and types its acknowledgement. The owner requests a click on the favourite colour without naming it. Two paint samples are visible. The application selects a colour from actual button edges. A shape request appears, then an empty sheet. Every movement under pressure draws with the selected pigment. The final question asks the original favourite colour and the network replies by ordinary keyboard events. There is no reset inside this visit.

This is a small synthetic application. It advances the pages every 160 dialogue ticks, 56 request ticks, 128 palette ticks and 320 drawing ticks, 1,040 ticks per visit. The app supplies focus and panel changes. The problem excludes window search, independent tool choice, file operations and real Paint. The marks start at the hand with a continuous cursor across pages. No reference geometry is visible. The eight shape names were practised. Test pairs of name and size and the print wordings were held out from the new drawing fit. The paired colour correction changes the desired pigment with the same subsequent requests. A denial and an unsupported colour each lead to a request to leave the paper blank. The latter can fail before the drawing starts.

## Physical measurement

- See [the palette study](PALETTE.md) for the two-colour decision and [the curve study](CURVES.md) for the drawing teacher, internal projection, posture and lag. Dialogue still uses the original 6,144 mutable links. No separate history store exists.
- [swatch.py](swatch.py) selects on a physical press and release on the same visible square. A missed click leaves neutral paint. [coloured_canvas.py](coloured_canvas.py) rasterises only the actual swept segment between successive pointer observations during pressure. It returns the marked paper to the eye. The physical ink colour is decoded independently from the final RGB values.
- [postcard.py](postcard.py) checks both acknowledgements, each printed request, colour choice, mark, protected blanks and final keys. The two fresh banks have 64 independent layouts and 256 histories per fit. Repeated histories share layouts. Each positive shape has 16 examples. Whole drawing requires one press, a settled start, one release within 1.5 px, at least 90% coverage and at most 10% stray at 3 px. The 1 px diagnostics remain important.
- The original observation can make a pen follow its own ink. A matched control presents the emitted marks in grey only to the circuit, holding luminance and the actual painted result fixed. This is a diagnostic, excluded from the colour claim.
- [ink_current.py](ink_current.py) implements the one registered revision. The already learned language contact estimates pigment sign. During a drawing request the degree of agreement with each local pixel attenuates its red-minus-blue response before the planned movement current enters. The red and blue average and green are unchanged. This is an engineered spectral mechanism, not a learned discovery. No canvas mask or previous tick's intended output is supplied. It may ignore unrelated objects of the same colour. The model weights are identical to the matched parent.
- At the simulation break, the running process saves only the current board, body, numerical state, RNG, prefix, configuration identity and the rendered next question. It stores the uninterrupted answer in a separate file. Replay opens the reference only after completing the remaining actions. Physical devices are never armed. A held simulated pen in a snapshot cannot be exported as a real device level.

## Commands

Use [the environment setup](HANDOFF_FOR_CLAUDE.md) and new directory names for repeats. The examples are seed 1. See `takeover.py --group postcard` for each seed. For the implementation check add `--device cpu --count 8 --origins 12070079` and restore on CPU. Restore a GPU checkpoint on the same setup.

```powershell
& $py -I -B -u postcard.py --name localcard1 --checkpoint v2huer1/u000250.pt --arm base --save
& $py -I -B -u postcard.py --name localcardre1 --resume localcard1/interrupted.pt
& $py -I -B -u postcard.py --name localgrey1 --checkpoint v2huer1/u000250.pt --arm grey
& $py -I -B -u ink_current.py --name localpigment1 --checkpoint v2huer1/u000250.pt
& $py -I -B -u postcard.py --name localrevised1 --checkpoint localpigment1/u000250.pt --arm base --save --origins 12110107 12130109
& $py -I -B -u postcard.py --name localreplay1 --resume localrevised1/interrupted.pt
& $py -I -B -u postcard.py --name localpaired1 --checkpoint v2huer1/u000250.pt --arm base --origins 12110107 12130109
& $py -I -B -u postcard.py --name localswap1 --checkpoint localpigment1/u000250.pt --arm swapped --origins 12110107 12130109
```

## First measured comparison

| Seed 1, 128 physical strokes each | Correct | Mean held ticks | Mean release error | Coverage at 3 px | Coverage at 1 px |
|---|---:|---:|---:|---:|---:|
| Coloured ink in view | 0 | 18.1 | 8.35 px | 23.9% | 16.0% |
| Same layouts, grey return | 128 | 62.1 | 0.56 px | 100% | 65.9% |
| Internal attenuation, fresh layouts | 128 | 62.0 | 0.57 px | 100% | 67.0% |

In the revised first seed there were 64/64 whole opposite pairs, 128/128 complete protected histories, 256/256 final replies and no safety intervention. The fresh layouts need a paired comparison. At one pixel the stray rate was still 34.9%. This is a limited outline test, no evidence of human-like motion or original composition.

The first GPU restart on the revision restored 64 pens in mid-stroke at tick 578. All 128 streams, 462 remaining ticks, first ten, final ink, key tape, body, random state and numerical activity agreed exactly in a fresh process. The initial uncorrected GPU fit 1 also restored exactly, including its wrong endpoints. Fit 2 restored exactly too but all 128 original strokes failed, with 79 extra edge failures and 49 endpoint misses. It incorrectly chose an absent colour on 17 histories. Replay cannot certify the quality of an action. Use [the measurements](metrics/postcards.csv), [restart table](metrics/restart.csv) and [the registrations](LEDGER.md) for later results.
