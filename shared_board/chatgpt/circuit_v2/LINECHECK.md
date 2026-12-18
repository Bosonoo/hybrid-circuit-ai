# How much should the circuit trust a keyboard lesson?

Learning to [check a reply](READBACK.md) let a circuit correct errors in an unfamiliar typeface. But a dishonest lesson led it to try typing and deleting characters in a message it had misread. Limiting repeated attempts left the first mistakes in place.

## Does the lesson resemble earlier ones?

The [optical comparison](linecheck.py) uses the 95 sets of eight measurements from the earlier personal key effect exercise. Each of the eight channels measures a different region of a character. Subtract the mean across letters separately in each region. Compare that centred pattern with the two familiar patterns, using their normalised inner product. A correct lesson can change the weight of the ink but usually keeps some relation between the shapes. A complete reassignment of the keys breaks that relation. The energy control uses only the root mean square over all measurements. A permutation preserves this quantity.

The [calibration](fit_linecheck.py) learns a bias and slope for each method. Each fit uses 2,048 examples of correct assignment on the two familiar faces with random gain, channel offset and noise. It also uses 2,048 damaged examples with cleared, permuted or cyclically shifted rows. These are supervised training labels. Each fit uses 24 Newton steps, regularisation .0001, then a probability cut of .5. No images of typefaces 2 to 5 enter that fit. The program stores both calibrations before constructing those test cases. A second run checks the exact fitting result before [assembling](fit_credible.py) the checkpoint.

| Direct optical test | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Alignment threshold | .43689 | .43542 | .43102 |
| Correct calibration examples, of 4,096 | 4,096 | 4,096 | 4,096 |
| Held faces 2 and 3 accepted, of 2 | 2 | 2 | 2 |
| Random permutations rejected on each held face, of 256 | 256 | 256 | 256 |
| Accepted after shifting all keys by seven, of 2 | 0 | 0 | 0 |
| Accepted after moving only lower-case keys, of 2 | 2 | 2 | 2 |
| Accepted after exchanging a and b, of 2 | 2 | 2 | 2 |

The [saved calibrations](metrics/linecheck.csv) and [all faces and controls](metrics/linecheck_faces.csv) include the less reassuring results. The energy control rejected the real face 2 and all its permutations. It accepted the real face 3 and all its permutations. It did worse on genuine faces than expected. On faces 4 and 5 the alignment method repeated the narrow success and the partial failure. A large number of permutations gives precise evidence about extensive scrambling on a few given alphabets. It does not add any new typefaces. This global check cannot certify the individual keys.

## What happens to a real reply?

[CREDIBLE](credible.py) gives the circuit a single inhibitory charge. On each new read of a marked page the circuit compares the eight optical values with familiar forms and personal key measurements. A personal match counts only if the fitted voltage supports the lesson. A missing match adds half the remaining charge. At .65 a charge suppresses the keyboard voltages before the guard. One cell obscured by the cursor can pass. Leaving the page clears the charge. The assumed alignment, contact precision, time constant and charge threshold are supplied. This is an experimental electrical inhibition. It neither repairs the unreliable lesson nor prevents a mistaken read changing the ongoing language activity.

The model retains the BACKOFF network and all its previous tensors. The [source check](metrics/verb_sources.csv) counts 1,233,446 added coefficients and 22,149 live values on the 5,009,543 active inherited coefficients. No practice on the test dialogues or external safety action contributes to the new connection. Physical results require the [same READBACK exam](metrics/readback_panels.csv). For the three damaged lessons an untouched keyboard counts only toward abstention. A wrong reply, a stuck key or a single attempted edit cannot earn that credit.

## Reproduction

Use [the run book](COMMANDS.md) with unique names for any repetition. Command examples cover controls and candidates. The scores tell which have run.

```powershell
& $py -I -B -u test_linecheck.py -v
foreach ($i in 1,2,3) {
    $src="v2backoff$i/u001000.pt"
    & $py -I -B -u fit_linecheck.py --checkpoint $src --name "v2linecheck$i"
    & $py -I -B -u fit_credible.py --checkpoint $src --fit "v2linecheck$i" --name "v2credible$i"
    foreach ($face in 2,3) {
        & $py -I -B -u readback_batch.py --checkpoint "v2credible$i/u001000.pt" --name "v2readbackcredible${i}checkf$face" --face $face
    }
}
& $py -I -B arrival_scores.py
& $py -I -B decision_scores.py
```
