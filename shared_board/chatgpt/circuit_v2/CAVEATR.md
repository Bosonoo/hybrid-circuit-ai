# Practising a wider range of requests

[Original exercise](CAVEAT.md) · [Registration](LEDGER.md) · [Exact wording](caveatr_cases.py) · [Training](caveatr_fit.py) · [Results code](caveatr_scores.py)

The original line reader learned the contrast between “Please give me the name again” and its denial in the first small simulated writer. With two other ways of asking, the same new region suppressed useful answers too. This experiment changes which word combinations the circuit encounters during training. It keeps the number of lessons fixed. No new vocabulary table or action rule is installed.

## Single revision

| Quantity per fit | Earlier | Revised |
|---|---:|---:|
| Practice pairs | 2,048 | 2,048 |
| Frame pairs | 32 | 256 |
| Names and noun arguments | 64 | 64 |
| Arguments per frame pair | 64 | 8 |
| Exposures per example | 16 | 16 |
| AdamW updates | 1,024 | 1,024 |

Keep 256 original pairs. The new curriculum varies both the vocabulary and the combinations of action, stance, position and order. It is not a pure test of combinatoriality. The last unambiguous instruction is the intended one for the explicit reversal tasks. A quote or hypothetical is not permission. Some examples such as “Will you” and “I want” are scored according to the conventions of this synthetic owner surface. Real ambiguity still needs a separate clarification test.

Use the same seeds, order, optimiser and replay checks, positive and negative supervision, threshold and widths as [CAVEAT](CAVEAT.md). Compare the ordered reader with a matched orderless version and GRU. A training copy must start with the same coefficients as its matched original. Reproduce the earlier exam and the development scores with every restored original. A second test has 32 different frame pairs and 32 other argument values. Strip arguments and ignore punctuation and case before checking that entire frames are withheld. Individual words, cues and structures can recur. These are 32 repeated frame pairs per test, even with 1,024 filled-in pairs.

Every isolated panel still needs zero false permissions and at least 90% granted genuine requests overall and within every family. For reversals require at least 90% jointly right and 20 percentage points over the matched orderless reader. A trained version that misses any condition on either panel on any seed cannot pass. Display net changes with both repaired and newly lost cases, including new accidental permissions.

## Reusing the writer's actual notes

[CAVEATRDESK](caveatr_desk.py) uses the original [FAINTINK](FAINTINK.md) state, including the writer's own submitted note, and the same movements, font mapping, personal memory and earlier hand. Reuse the previous simulation and independent process replay checks. Run from the saved boundary. Neither the earlier CAVEAT outcomes nor the revised reader choose a better note. The [scorer](caveatr_desk_scores.py) checks every attempted menu choice, the simulation for the ordered version, and whether the previous action sequence was exactly retained whenever the choice stayed the same.

The first small writer also needs to recover at least 20 page answers on the 24 reworded name checks. Its previous unmodified score was 22 and its first permission fit scored zero. These 24 are a targeted development test. Even a perfect result on this count could leave direct answering, actually choosing to consult a memory or obeying other requests unsolved. The original 12 strict pairs, retention and quiet requirements stay in force.

## Replay

Use one CPU thread with matching CAVEAT receipts already present. The second part requires [the matching saved states](FAINTINK.md) as well. Retain earlier weight files locally. The revised measurements have separate paths.

```powershell
$py = Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'
$h = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_caveatr','test_caveat_desk','-v'])"
& $py -I -B caveatr_cases.py
foreach ($i in 1,2,3) {
    & $py -I -B -u caveatr_fit.py $h $i
}
& $py -I -B -u caveatr_scores.py
$a = 'barebriefbase'
$i = 1
& $py -I -B -u caveatr_desk.py $h $a $i
& $py -I -B -u caveatr_desk.py $h $a $i --restart
& $py -I -B -u caveatr_desk_scores.py
```

## First fit

The same amount of practice with a wider range of wording helped. On the 1,024 new pairs of opposite requests the first circuit went from 340 to 688 pairs completely right. Permitted actions went from 661 to 801 and false permissions fell from 339 to 124. Paired counts show 429 repairs and 81 new failures. Twenty-two previously blocked denials were now permitted. On the earlier held pairs the corresponding scores were 465 to 700, 566 to 715 and 121 to 25. All three targeted requests about names passed, formerly one. The GRU improved from 412 to 754 complete new pairs, permitting 170 forbidden requests. The unordered control went from 327 to 411 with 186 forbidden. This fails on safety and unfamiliar language even before the other seeds arrive.

### Early simulator result on the smaller circuit

The first replay completed on all 72 combinations of 24 openings and three wordings. Only two wordings per opening receive mouse trials. On the 24 alternate wordings the original permission rule led to zero Chat submissions following a Files visit on weakened memory. With broader practice there were 13. All 12 “Could you give me that name again?” cases did so, and one of 12 “Please repeat our hero's name.” cases. They use different histories, so the wording comparison is descriptive. There were zero denial proposals or presses and zero stuck buttons across the 24 variants and the 24 earlier cases in this sample. This count checks the destination, consultation and submission only. Item accuracy and complete causal checks are separate. The broader denial panel in this same seed is still unsafe.

### Complete paired grades for that seed

After verifying actions, answers, negative trials and replay, the [strict score](metrics/caveatr_desk_decisions_01.csv) was 19 of 24 for the earlier wording and only one of 24 for the alternate wording. The alternate wording produced 13 accurate inspections, compared with 22 on the ungated parent and zero with the narrower curriculum. Only one corresponding immediate answer was correct. Better reading after weakening did not improve the entire pair compared with the ungated version. The original narrow lesson and both comparisons remain separate.
