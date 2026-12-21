# Separating word recognition from the final reply

On the first [LEAFMARK](LEAFMARK.md) ORCHARD transfer panel, the larger writer separated the person named by the owner from the person on the page on zero of twelve pairs. The small circuit and the GRU each scored twelve. The larger model changes training and recurrence as well as size. This is a reason to isolate possible sources of the gap. It cannot establish a scaling effect.

## What changes

Using the same generated paper and optical path of the 52M host, try ten combinations inside the original spelling region. Hold the existing word segmentation, device mask, spelling alphabet and page-permission convention constant. The first 64 embedding components of the first and last piece of each printed word supply its learned lexical features. The first of these features is overridden with the source contact. The other inputs include the word's whole spelling and four formatting signals. After reading, the 32 × 192 memory supplies twelve sets of 16 signed contacts. The ordinary narrator later competes with them. This diagnostic ends before that competition.

* For each of the three writers pair its frozen projection with its own spelling weights, and again with the weights from reassigned practice. The latter fits got the same exposures with the page identity exchanged in practice.
* Separately substitute just the projection or just the spelling weights of the smaller circuit into the large model's readout. Repeat for the GRU comparison.
* The copied projection, if needed, has 4,096 × 64 fixed coefficients. The same 37,490 other coefficients and 6,144 memory values are in use for each condition. There is no borrowed recurrent state. The evaluator keeps independent parameters for comparison only. It verifies the coding and device alphabet and uses the host's own encoder. The host screen and examiner-selected gaze remain fixed. An examiner positions the page. This cannot demonstrate that the writer decided to look at it.

## Measures

Use both actual and changed pages on four prior drafts, twelve known transfers and twelve new examples with another person on the page. Check the old gate and terminal values against the real measurements. Count the first piece and the entire greedy spelling including the terminal under the actual alphabet mask before narration. For a word request require the first mixing weight above one half and a completion signal above one half. A sentence request needs the right spelling but a completion signal below one half so the rest of the sentence can come from the writer. For unrelated questions require zero spelling influence. Treat a tie as failure. No generated text is credited by this probe.

Requiring both views, take the joint score for owner and printed names. For the native transfer require three or more new pairs above the original and above each isolated substitution, an advantage over reassigned practice, nine or more new pairs, three or more old draft pairs and at least eleven of twelve unrelated pairs unaffected. Count ineligible and unreadable examples against these thresholds. Require three seeds for the same course. A successful measurement would still require testing full generated answers and their physical use.

## Replay

Use the three verified LEAFMARK fits and the original large examination for the same seed and course. The initial command uses seed 1. Also run seeds 2 and 3 and the `spindle` course.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_booklight'])"
& $py -I -B -u booklight_run.py $h 1 orchard
& $py -I -B -u booklight_scores.py
```

[New examples](booklight_cases.py) · [Measurements](booklight_run.py) · [Grading](booklight_scores.py)

## ORCHARD, first seed

The [original transfer](metrics/booklight_panels_01.csv) gap was reproducible at the spelling readout. The host distinguished owner and page in zero of twelve pairs. The complete small circuit substitution reached twelve, but changing only its lexical projection or only its spelling weights gave zero. The full small GRU substitution also reached twelve, its projection alone zero, its spelling weights alone one. This is compatible with a learned interaction between the incoming description and its reader.

The [fresh test](metrics/booklight_decisions_01.csv) gave three correct source pairs for each complete substitution and three for the original host. Only four of twelve unrelated question pairs met the no-intrusion requirement for the small circuit and zero for the GRU. The strong original transfer result did not extend to the new panel. The forecast of gains on the old transfer and failure on the new material held. These are tests on a spelling output, without credit for any actual reply, click or story.
