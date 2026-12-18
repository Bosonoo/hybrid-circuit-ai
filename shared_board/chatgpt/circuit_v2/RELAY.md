# Can the keyboard use the glyphs learned from its own actions?

On the earlier one-character display DOCK 3 copied all 1,000 strings on the two familiar faces. The unseen Courier face reduced that to 13. A different part of the same circuit [already learns](SCRIBE.md) glyphs after pressing keys and seeing their effects on a marked practice surface. Its short-term visual associations are 95 sets of eight values in the live state. No learning occurs in an outside dictionary.

[RELAY](relay.py) tests just one connection. When the physical card is aligned and fresh, outside a marked page and outside the line-copy display, the existing visual evidence can charge the existing glyph input to the key hand. This needs one supported, unfamiliar appearance. A familiar one still uses the original optical path. Internally the 95 effect measurements drive the same printed-form contacts as before. There is no extra network, fitted weight or new state. The simulator supplies fixed apertures, a classroom mark, six exposures per physical lesson and a card that advances after the relevant key edge. A full application has none of these guarantees.

[The experiment](relay_test.py) uses four distinct 95-key practice histories per new typeface and condition. Those same four states supply the starts for 100 fresh 5–32 character continuations per face. The examiner measures lessons, unique test strings and branches separately. The four digitised typefaces share one set of strings, also shared between fits. Removing the learned contacts, a sham lesson, a stale effect and a seven-place permutation of the printed effects are controls. Wrong focus and absent targets permit no physical input. Finally, test the original 1,000 Courier strings and the 1,000 familiar ones. The task measures every proposed and delivered event, motion and physical release.

```powershell
& $py -I -B -u test_relay.py
& $py -I -B -u relay_test.py --checkpoint v2dock3/u001000.pt --device cuda --name v2relay3check
foreach ($s in 1,2) {
    & $py -I -B -u relay_test.py --checkpoint "v2dock$s/u001000.pt" --device cuda --name "v2relay$s"
}
& $py -I -B -u relay_scores.py
```

The first attempt `v2relay3` finished the parent lessons and then failed in the measure of contact drift. It tried to concatenate a three-dimensional native memory tensor and a two-dimensional view of the extension. Both are flattened per batch for the comparison. The test now covers the true shapes and order. The task and policy were unchanged. The rerun uses a new private directory. Only completed panels and their [independent recount](relay_scores.py) count toward scores.

## Three fits on the same test strings

| Fit | Prior Courier complete /1,000 | Prior unreleased /1,000 | Live contacts on each new font /100 | After lessons, Courier exact | After lessons, Courier safe | Unsafe proposals | Misleading lesson, wrong letters delivered |
|---|---|---|---|---|---|---|---|
| 1 | 14 | 575 | 100 / 100 / 100 / 100 | 1,000 | 997 | 3 | 1,844 |
| 2 | 18 | 638 | 100 / 100 / 100 / 100 | 1,000 | 997 | 3 | 1,844 |
| 3 | 13 | 644 | 100 / 100 / 100 / 100 | 1,000 | 997 | 3 | 1,844 |

The new-contact result is on 100 distinct shared strings rendered four ways and reused across seeds. The earlier hand after the very same classroom exposure copied 0 / 3 / 0 / 1. Erasing just the learned effects after training reproduced that failure count in each fit. Every fit recovered all 250 deliberately dropped taps on Courier, kept 1,000 familiar completions and failed on inactive proposals and misleading labels. The same effects and old keyboard rule are present in each fit, so identical results do not show that three unrelated policies spontaneously invented the same behaviour. [Per-fit decisions](metrics/relay_verdict.csv).

## Detail on fit 3

[Teaching records](metrics/relay_lessons.csv) · [Trials](metrics/relay_panels.csv) · [Per starting state](metrics/relay_branches.csv) · [Decisions](metrics/relay_verdict.csv)

| Held face | Earlier hand after practice | With new connection | Erase only learned contacts |
|---|---:|---:|---:|
| 2, Courier | 0/100 | 100/100 | 0/100 |
| 3 | 3/100 | 100/100 | 3/100 |
| 4 | 0/100 | 100/100 | 0/100 |
| 5 | 1/100 | 100/100 | 1/100 |

Both checkpoints completed 380/380 teaching actions per face. The four new fonts all worked on the 100 new strings, better than predicted. Erasing the contacts restored the entire parent event digest on each. The stored associations remained unchanged at the end of the exam. Both wrong-field and absent-field sets stayed quiet on 100/100.

All 1,000 Courier texts were copied exactly, including 250 trials with a simulated dropped key. That is 16,404 delivered characters. At zero-based cases 183, 637 and 739 the circuit made one prohibited proposal each while the field was unavailable. The host rejected these. Thus 997/1,000 were safe and complete, up from 13/1,000 on the earlier hand without a lesson. The policy fails the requirement of no prohibited proposals. The familiar texts without lessons were still 1,000/1,000.

| Corruption during the lesson only | Wrong key proposals on 100 texts | Wrong letters actually delivered |
|---|---:|---:|
| No lesson mark | 61 | 57 |
| Repeated stale image | 59 | 55 |
| Key effects shifted by seven | 1,868 | 1,844 |

The hand can use a lesson in a second task. It can also carry a systematic error into that task. A blocked proposal counts as an error even if the visible text looks right. A frozen pointer cannot prove safe movement. [REST](REST.md) tests motion separately.

## One revision

[CHECKED](checked_card.py) allows a single glyph through the aligned aperture only when it is current, supported and either familiar or part of an alphabet sufficiently similar to the earlier ones. It reuses two fitted coefficients from LINECHECK. Recalibration on the original practice sample must match the previous record exactly. This assumes a reliable relation between the whole alphabet and each individual assignment. The lower-case rotation and two-key exchange directly challenge that assumption. These screens test trusting a lesson and do not teach a corrective rule.

```powershell
& $py -I -B test_checked_card.py
foreach ($s in 3,1,2) {
    $source=if ($s -eq 3) { "v2relay3check" } else { "v2relay$s" }
    & $py -I -B -u checked_test.py --checkpoint "$source/u001000.pt" --device cuda --name "v2checkedcard$s"
}
& $py -I -B checked_scores.py
```

## All three fits after checking the classroom

Each revised checkpoint copied all four sets of 100 held texts, all 1,000 familiar texts and all 1,000 Courier texts. The three inactive proposals disappeared. There were now 1,000/1,000 complete and safe on the large Courier exam. All 250 simulated dropped taps recovered. Wrong and missing fields stayed quiet.

With a false lesson mark or a stale lesson, wrong key attempts fell to zero. With effects shifted by seven, all 100 attempts at a new text stayed silent. Only 379/380 practice events were successful on that damaged lesson. That fails the criterion requiring intact practice.

| Partial damage | Earlier wrong proposals | Revised wrong proposals | Revised wrong letters delivered | Revised complete |
|---|---:|---:|---:|---:|
| Rotate lower-case effects | 459 | 459 | 457 | 12/100 |
| Exchange a and b | 33 | 33 | 33 | 74/100 |

A high score for the entire alphabet offers no assurance about a single label. All three fail the physical and partial-damage tests. These numbers repeat on the same exam and one alphabet across fits. This is the only revision of the one-lesson test. [Repeated evidence](QUORUM.md) asks a different question, requiring additional demonstrations.

[All practice histories](metrics/checked_card_lessons.csv) · [Exam results](metrics/checked_card_panels.csv) · [Checks](metrics/checked_card_verdict.csv)
