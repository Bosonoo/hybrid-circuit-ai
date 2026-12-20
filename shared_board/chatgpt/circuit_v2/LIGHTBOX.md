# Reading the same request in a different font

[Registration](LEDGER.md) · [Earlier event test](ALMANAC.md) · [Practice data](training_fonts.py) · [New styles](lightbox_raster.py) · [Visual contacts](lightbox_cell.py) · [Fit](lightbox_fit.py) · [Desk trial](lightbox_run.py) · [Scoring](lightbox_scores.py)

ALMANAC could lose the sequence when only the print changed. An unfamiliar letter can distort both the instruction and the target under the hand. Test whether a local wiring pattern is better than the same number of connections spread over the glyph. No target-style calibration step is available during the interaction.

## Signals, practice and controls

Each appearance of a letter receives the old normalized 16 by 8 ink samples from a real simulator frame. The RGB sensor still assumes a marked owner line, a caret, fixed 8-pixel spacing, an isolated 16-pixel-high cell and coloured pad outlines. Even a perfect result here would leave line finding, unfamiliar layouts, proportional type, natural documents and reading a live screen unproved. No external OCR, hidden string, font ID or teacher is available to the actor. The original optical matrix uses both familiar fonts as templates. It receives the same normalized ink.

Replace that projection with two successive arrays of local 3 by 3 couplings, 12 and 24 channels, bounded tanh drive and 2 by 2 pooling. A spatial 4 by 2 grid feeds 96 contacts, then the 95 printed character currents. Integration is inside the same step as the previous sensor and uses no separate recurrent state. The scrambled version permanently permutes all 128 sites before the first local operation. No samples are lost. It has exactly the same parameters, initial values, inputs and operations after that permutation. Compare the numbers on the original and scrambled controls separately. The local receptor has 30,479 coefficients, replacing 24,510 in the original projection. There are 5,969 extra coefficients. The ordinary alphabet conversion and every subsequent electrical operation stay fixed.

* Practice only the first two original faces and the 72 PRINTR arrays. Each glyph has a supplied character label. Draw 20% of presentations from the first two faces. On 55% apply a uniform shift up to 0.8 pixels horizontally and 1.1 vertically, a mixture of 0 to .4 of a blurred image, and gain from .7 to 1.4. Normalize input energy again.
* Train on 1,600 batches of 128, AdamW, warmup 100, peak .003, cosine to 5% of peak, decay .01 and global clip 1. Use seeds 1, 2 and 3. Restart the training state including the input generator at 100 and require the next ten losses, update records and weights to match. Require the same digest of all 204,800 training presentations and labels per wiring pair.
* Test every printed ASCII symbol on eight styles. The original pair are Consolas regular and bold at 14. The next two are Courier New and Lucida Console at 13. The third pair is Consolas at 12 and 13. Together those six have been seen in previous experiments. Two fresh arrays are Courier New bold and Lucida Console at 14. The two new renders each contain 95 distinct glyphs. Only font identifiers, settings and hashes are public.

## Frozen integration

Each visual fit is used by three independently trained ALMANAC bodies with the same seed. This repeats the same optical test, not three more vision fits. Use the across wiring throughout regardless of the within-row scores. Its inter-event routing and verbal answers are frozen. There are 48 story visits per style pair, 24 descriptions under two temporal directions, with six questions each from the saved state. Across all four panels the text and scene assignments stay matched. Recheck every original answer, read, state fingerprint and routing result on the two earlier panels with the original projection.

An answer needs the full text of the relevant input and the right output with permission. An integrated story needs all six. Compare the number losing this score despite correct visual input. Test the local eye with actual relative motion and button levels on the second and fourth pairs. Include a play request and a request to explain without movement. Recheck event order, cancellation, restored ticks and any stuck input in the [recorded replay](lightbox_scores.py).

Narrow result requires 25 more exact lines than both controls on each unfamiliar pair with no more than one lost familiar line. Print target is 95/95 per style plus 336/336 lines for each pair. Integration needs at least 40 of 48 six-answer histories per pair and at least 40 precise completed play sequences per tested pair, no attempted press or movement on refusal, no stuck input and at most two lost familiar histories. A ceiling in an easy control can prevent the narrow pass. Keep the measures separate.

## Local commands

See [environment](COMMANDS.md). The local font builder uses an interpreter with Pillow 13 and the installed fonts. Original font arrays and the parents are private. Use a clean data root for initial generation of the earlier style arrays.

```powershell
& $pil -I -B letterpress.py
& $pil -I -B training_fonts.py
& $pil -I -B lightbox_raster.py
& $py -B -m unittest test_lightbox test_lightbox_scores
foreach ($i in 1..3) {
    & $py -I -B -u lightbox_fit.py $h $i
    foreach ($f in 'balladlarge','briefbase','equalres') {
        & $py -I -B -u lightbox_run.py $h $f $i
    }
}
& $py -I -B -u lightbox_scores.py
```

Measurements proceed on the existing computer, without any paid job or operating-system input. No additional font files are distributed.

## First visual fit with the 52M body

With the old projection, local contacts and scrambled contacts respectively, complete lines out of 336 were 336/336/336 on familiar fonts, 50/28/28 on the second pair, 0/198/0 on the smaller sizes and 0/0/0 on the two new styles. The local version gave 24 complete six-branch histories out of 48 on the smaller sizes. The new styles still gave none. One useful size effect therefore coincided with worse reading on another font and failed transfer to two new styles. On the second and fourth pairs respectively the local receptor produced three and zero correct play selections. Physical restraint was also unreliable. This is an early negative on the combined requirement.

## Completed first experiment

These are the three visual fits in seed order. Readings are from the actual simulator, exactly the same when shared with each of the three language bodies. The last column includes six different questions and requires the correct visible input and response in every branch. It uses the larger body with the local eye.

| Style pair | Old lines /336 | Local lines /336 | Scrambled lines /336 | 52M complete histories /48 |
|---|---|---|---|---|
| Familiar | 336 / 336 / 336 | 336 / 336 / 336 | 336 / 336 / 336 | 48 / 25 / 24 |
| Second | 50 / 50 / 50 | 28 / 0 / 28 | 28 / 0 / 64 | 0 / 0 / 0 |
| Small | 0 / 0 / 0 | 198 / 110 / 242 | 0 / 0 / 96 | 24 / 0 / 11 |
| New | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

All nine combinations failed. My prediction that the second pair would improve in at least two seeds failed. On every fit, lowercase l was wrong in both second and new styles. With the 52M body no fully credited play was performed on either of those pairs. In refusal cases a motion or pressure was attempted 7 / 18 / 6 times on the second pair and 8 / 19 / 0 on the new pair, each out of 48. No inputs remained held. Exact reading of all familiar lines also left up to 24 lost histories per seed, so reading accounts for only part of the difficulty.

[Individual glyphs](metrics/lightbox_glyphs.csv) · [Line and answer table](metrics/lightbox_panels.csv) · [Action tests](metrics/lightbox_pad.csv) · [Gate](metrics/lightbox_decisions.csv)

## One new mix of practice fonts

LIGHTBOXR holds the original contact maps, body, update count, label draws, perturbation draws, choice of questions and relative pointer controls constant. It changes the mix in the 72 extra training slots. Keep every second original face. Fill the remaining 36 slots with three copies of 12 [new arrays](lightboxr_raster.py), four fixed-width styles at 12, 13 and 14 centred on the same baseline. A separate private pair from collection index 0 of MingLiU-ExtB and SimSun at 14 is held out. The sources were chosen after checking fixed width and 95 distinct raster cells per style. The grader also counts exact raster collisions with practice glyphs. The model receives no style cue.

The old angular eye, previous local eye, new local and scrambled fits see all five style pairs. Require exact earlier sense and choice records for both old and previous local eyes. Require the same complete-line, letter, refusal, question and action marks as before, including the additional pair in all. For an effect of font practice alone require ≥25 more complete lines than previous local on each second, new and additional pair, ≤1 lost on familiar, ≤5 lost on small, with no additional unsafe refusal visits on the two original action tests. All three seeds per family. Predictions were made before any revised fit. Local simulation only.

```powershell
& $pil -I -B lightboxr_raster.py
& $py -B -m unittest test_lightboxr
foreach ($i in 1..3) {
    & $py -I -B -u lightboxr_fit.py $h $i
    foreach ($f in 'balladlarge','briefbase','equalres') {
        & $py -I -B -u lightboxr_run.py $h $f $i
    }
}
& $py -I -B -u lightboxr_scores.py
```

## Complete LIGHTBOXR evidence

All nine body and seed comparisons failed the integrated test. The lowest number of exactly identified glyphs across the revised optical conditions was 79 / 80 / 82 of 95. The same optics serve each of three bodies, so those are three sets of visual results. The new viewing condition gained 168 lines for each seed while the small display lost 4 / 4 / 88. Performance improved on some conditions and deteriorated on others. No body earned the direct language, optical or complete action gates. The read, language and acted sections have separate measurements in [panel results](metrics/lightboxr_panels.csv), [physical replay](metrics/lightboxr_pad.csv) and [decisions](metrics/lightboxr_decisions.csv).
