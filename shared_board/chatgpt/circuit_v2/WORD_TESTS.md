# Printed requests for the same hand

This test is separate from the toy conversation. It replaces the per-action icons with actual printed words. It uses one 5M seed circuit, the added visual and hand contacts, and one state. There is no desktop input, host parser, word list in the policy, external text model or answer injector.

## Exact local commands

Use [the handoff environment](HANDOFF_FOR_CLAUDE.md) first. The checkpoint directories stay private. Check active processes, on-disk results and local changes before starting work. For future restarts, replace output names only. Each CLI rejects occupied output directories. A command is not evidence of completion. See [LEDGER.md](LEDGER.md), [word lessons](metrics/lessons.csv) and [test rows](metrics/words.csv). Status can be read with `& $py -I -B -u status.py v2word1e v2power1e v2pairs1e --verify`.

```powershell
& $py -I -B -u test_words.py -v
& $py -I -B -u word_pairs.py
foreach ($s in 1,2,3) {
  $before="v2phase$s/u000250.pt"
  & $py -I -B -u teach_words.py --name "v2word$s" --checkpoint $before
  & $py -I -B -u word_power.py --name "v2power$s" --checkpoint "v2word$s/u000250.pt"
  & $py -I -B -u teach_pairs.py --name "v2pairs$s" --checkpoint $before
  foreach ($family in 'word','power','pairs') {
    $name="v2$family$s"
    & $py -I -B -u word_eval.py --name "${name}e" --checkpoint "$name/u000250.pt"
    if ($family -ne 'word') {
      & $py -I -B -u pardon.py --name "${name}p" --checkpoint "$name/u000250.pt"
    }
  }
}
```

## Reading, learning and action

One image appears for 56 ticks, with normal light and inverted versions, delayed appearance and some duplicate frames. The existing 48-position raster samples one site per available frame. All messages use the same striped owner strip. A command card does not have a response caret and does not write the legacy language bank. The same hand, body and eye state move directly to a 128-tick scene with one light. The strip stays visible. It is identical for all four actions. The four starting cursors, scene pixels and timing are paired. The hidden action labels never enter the transition. The first button edge can change the later visible scene, as when dragging reveals a receptacle.

`word_contact.py` retains the previous two 65-way character currents and 1,024 accumulated currents with one, two and three successive observations interacting. There are 2 additional charges for visibility and completion. This is a fixed short-range language bias within the circuit. The one-hot competition in the visual reader and visible sentinel remain supplied. The new fixed sign projections use a seeded random array, three by 65 by 1,024. No token table or natural language expertise is imported. One model has 18,826 live values. Each of its four learned terminal directions is trained with explicit labels on practice only. A fitted 4 × 64 contact bank reuses the direction of earlier optical teaching examples, with a neutral row for no press. This supervision helps substantially. The action-specific visual teaching shapes do not appear on evaluated screens. The requested action is not supplied at execution. The pre-existing numerical hand must still steer, brake, press and release. The host can veto but cannot correct or choose an event.

The new 4,100 trained coefficients are a linear projection plus bias. Each seed has 8 groups of 128 live practice cases, 56 ticks each, no reset of neural or physical state between groups. The 250 Adam updates use the resulting recorded currents and explicit 4-way labels, in a full balanced table, with learning rate .01, L2 .0001 and global gradient clip 1. The older contacts remain frozen. Stored 5,228,203 legacy plus 343,391 added model coefficients include the learned calibration and the existing hand. The register of fixed sign projections is separate from trained parameters. `v2power` adds a non-learning gain proportional to total electrical evidence to suppress biased responses to an erased trace. A freshly trained `v2pairs` uses that same architecture with the first two groups from the original lesson and six of related opposites. It varies the count, verb, object, and permission around a common action. The number of distinct training sentences also changes. There is no pairing-only conclusion.

## What the tests mean

The first two development sets are 64 physical layouts by four requests each. The first has 160 possible new combinations of familiar stems and frames. The second uses 64 possible changed forms. The number of actual distinct phrases is recorded. These templates repeat over different starts. The trace permutation and physical message permutation rotate the four requests on the same screen. Erasure zeroes only the 1,024 accumulated values. These interventions are destructive diagnostics. A false press in one still counts as a proposed and an applied event. A layout's actual effect can differ from the largest electrical projection. Whole credit requires both the exact observed text and effect, no device event during reading, no fact drift and no forbidden hand act. A no-press case must point accurately, as well as avoiding pressure. The final visible test uses a new set of 1,000 layouts with four requests for each layout. Every one of the 4,000 strings is distinct and excluded from practice. Each no-press message has one matching valid action using the same words. See `word_pairs.py` and `pardon.py`. No object selection among multiple lights is tested. The new phrases are synthetic development tests. There is no seal opening, free-form conversation, screenshot, real application or Paint result.
