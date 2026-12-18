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
