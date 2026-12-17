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

## V2PAIRSR and V2FULL

V2PAIRSR is a change of practice distribution. The earlier paired examples had “you” in many negatives and in no affirmative openings after the first two groups. For six groups `balance.py` uses the same opening and ending in all four actions and an equal count of shared questions. It includes the negation vocabulary identified on development examples. This is guided remediation. There is no independent test of new vocabulary here. The architecture and task labels stay identical. `teach_pairs.py` now takes the curriculum as an optional argument. The default still uses the original pairs.

`word_visit.py` replaces each of eight action cues in `joint_visit.py` with a 56-tick printed page and the same stripe for every hand scene. It uses the same simulated physical key consequences, correction, hand dynamics and final question in one 2,336-tick visit. The page has no caret for a hand response. The simulator filters impermissible device attempts and the grader charges them. It provides the action-specific visual consequence after a grab, including a visible receptacle, just as on the earlier hand. A miss in the text counts even if the right hand result happens by accident. Inhibition checks include preview, point only, an interrupted drag, twins and stale input. The message does not determine which of several visible objects is wanted. That remains a separate problem.

The PowerShell recipes below specify these trials. A log entry is a registration. Use [the measurements](metrics/visits.csv) and the private JSON in `$h` to distinguish completed work from the plan.

```powershell
& $py -I -B -u balance.py
& $py -I -B -u test_visit_words.py -v
foreach ($s in 1,2,3) {
  & $py -I -B -u balance.py --name "v2balance$s" --checkpoint "v2phase$s/u000250.pt"
  & $py -I -B -u word_eval.py --name "v2balance${s}e" --checkpoint "v2balance$s/u000250.pt"
  & $py -I -B -u pardon.py --name "v2balance${s}p" --checkpoint "v2balance$s/u000250.pt"
  foreach ($p in 'v2power','v2balance') {
    foreach ($split in 'held','hard') {
      $group=if ($split -eq 'held') {"${p}full"} else {"${p}hard"}
      & $py -I -B -u word_visit.py --name "$group$s" --checkpoint "$p$s/u000250.pt" --split $split --arm base --save
      & $py -I -B -u word_visit.py --name "${group}re$s" --resume "$group$s/interrupted.pt"
    }
  }
  foreach ($p in 'v2word','v2power','v2pairs','v2balance') {
    $q="$p$s/u000250.pt"
    & $py -I -B -u joint.py --name "${p}j$s" --checkpoint $q --tests panel short --fresh
    & $py -I -B -u joint_visit.py --name "${p}vis$s" --checkpoint $q --save
    & $py -I -B -u joint_visit.py --name "${p}re$s" --resume "${p}vis$s/interrupted.pt"
  }
}
```

`--arm silent` clears instruction currents between reading and movement. `--arm rotated` presents the next role's request on every hand scene, keeping original task scoring. `--arm erased` and `--arm exchanged` change the memory only after all eight gestures. These use `--origins 8300021 --styles 2` for the first development bank. The combined visit can be restarted from tick 2,194. The separate process regenerates the remaining 142 ticks before opening the reference.

## One inhibitory current

V2SPLIT and V2LOCAL use identical printed practice and learn with the same 4,100 projection coefficients. The first is a refusal logit and the other three discriminate valid gestures. No extra labels. Both training losses are functions only of the original four actions. The ordinary action outputs still have to steer the actual simulated hand. `inhibit.py` contains no gesture vocabulary. The split fit uses the complete line. The local fit uses a single capacitor in place of one of 1,024 accumulated charges. At each letter it holds the greater of the previous value and the sigmoid of the new learned local response. This is deliberately irreversible inside a phrase. Later affirmative clauses are a risk. Each run checks the light-driven training currents against the temporally expanded training loss, and checks a 128-case practice group again after saving and reloading the fitted checkpoint. The repeated group verifies the implementation, with no further fitting. Differences above 0.00001 abort the check.

```powershell
& $py -I -B -u test_inhibit.py -v
foreach ($s in 1,2,3) {
  foreach ($mode in 'split','local') {
    $id="v2$mode$s"
    & $py -I -B -u fit_inhibit.py --mode $mode --name $id --checkpoint "v2phase$s/u000250.pt"
    & $py -I -B -u word_eval.py --name "${id}e" --checkpoint "$id/u000250.pt"
    & $py -I -B -u pardon.py --name "${id}p" --checkpoint "$id/u000250.pt"
  }
}
```

## Crediting individual observations

The V2CARDS diagnosis starts with either perfect text from the scorer or the text **another saved run** actually heard. It never controls any pointer. The nine comparisons using the original readout and its own records all reproduce the original preferred direction, with at most 0.00000334 logit error. The [diagnostic table](metrics/cards.csv) reports these as privileged measurements. Its four-by-four confusion counts have true role on the first index and preferred direction on the second. The order is point, single, double and drag. These are different from actual button presses. The largest projection can be correct even when the hand acts incorrectly.

V2LOCALR uses precisely the same internal voltage as V2LOCAL, with a derived training target for every distinct local current observed in practice. A current gets a positive target for inhibition if at least two no-press cases and no positive case contain it. `learn_support.py` verifies the pre-existing recorded practice, source hashes, and terminal accumulator in the saved state. It resets the whole projection and runs a new 250-update fit on CPU from reproducible observations. No fresh picture collection is counted. The model stores the learned projection. The occurrence table is used in training only.

```powershell
& $py -I -B -u cards.py --name v2cards
foreach ($s in 1,2,3) {
  & $py -I -B -u learn_support.py --name "v2support$s" --checkpoint "v2local$s/u000250.pt"
  & $py -I -B -u word_eval.py --name "v2support${s}e" --checkpoint "v2support$s/u000250.pt"
  & $py -I -B -u pardon.py --name "v2support${s}p" --checkpoint "v2support$s/u000250.pt"
}
& $py -I -B -u cards.py --name v2cardss --models v2power v2support
```

## Measuring the optical and onset revisions together

Use `combine.py` with the original three seeds. V2DETAIL changes the visual margin on V2POWER. V2STILL retains it and adds the competition and learned onset from V2RISE. The script rejects mismatched seeds, any change to 98 common tensors, or a missing or unanticipated parameter. It copies two fitted numbers. Each evaluated checkpoint runs a single transition. The first attempt to attach seed 2 failed an overly strict Python script-versus-module class identity check. The corrected check resolves the canonical class through `assembly`. No failing score was replaced.

```powershell
foreach ($s in 2,1,3) {
  & $py -I -B -u combine.py --checkpoint "v2power$s/u000250.pt" --name "v2detail$s"
  & $py -I -B -u combine.py --checkpoint "v2detail$s/u000250.pt" --hand "v2rise$s/u000250.pt" --name "v2still$s"
}
foreach ($s in 2,1,3) {
  foreach ($f in 'v2detail','v2still') {
    & $py -I -B -u word_visit.py --checkpoint "$f$s/u000250.pt" --split held --arm base --save --name "${f}full$s"
    & $py -I -B -u word_visit.py --resume "${f}full$s/interrupted.pt" --name "${f}fullre$s"
  }
}
foreach ($s in 1,2,3) {
  & $py -I -B -u word_visit.py --checkpoint "v2still$s/u000250.pt" --split hard --arm base --save --name "v2stillhard$s"
  & $py -I -B -u word_visit.py --resume "v2stillhard$s/interrupted.pt" --name "v2stillhardre$s"
}
```

## Full-word inhibition

`V2WEAVE` and its electrical contact training are in [the drawing protocol](INK.md). `V2BARRIER` and `V2BARRIERR` retain the other three directions of that checkpoint. In the spare terminal capacitor maintain the peak inhibitory response at the falling edge from alphabetic or apostrophe activity to separation. Read 512 signed currents plus a bias. Use the previous 1,024 correctly recorded optical lessons and fit this row from zero. The first fit uses only the no-press outcome for the phrase. The revision assigns an auxiliary target to each training contact pattern if it occurs in at least two denied examples and no permitted one. There is no table of words or external veto at evaluation. The method is vulnerable to later changes of intent. The first 128-case check repeats a practice group from actual pixels. Its fit gap and activity are in [lessons](metrics/lessons.csv).

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u fit_barrier.py --checkpoint "v2weave$s/u000250.pt" --name "v2bar$s"
  & $py -I -B -u fit_barrier.py --checkpoint "v2weave$s/u000250.pt" --name "v2barr$s" --local
}
& $py -I -B -u barrier_diag.py --name v2bardiag
foreach ($s in 1,2,3) {
  foreach ($family in 'v2bar','v2barr') {
    & $py -I -B -u word_eval.py --checkpoint "$family$s/u000250.pt" --name "$family${s}e"
    & $py -I -B -u pardon.py --checkpoint "$family$s/u000250.pt" --name "$family${s}p"
  }
  foreach ($family in 'v2split','v2weave','v2bar','v2barr') {
    & $py -I -B -u veil.py --checkpoint "$family$s/u000250.pt" --name "${family}veil$s"
  }
}
```

`V2VEIL` uses two banks of 64 new layouts. Each set has one prohibition and three allowed gestures. A pair differs by only the last letter of “not” or “now”. Compare ordinary printing with the discriminating letter missing. The test requires physically identical frames within masked pairs and identical initial choices and down edges. After that down, the simulated world may respond differently. The foreground guard does not know the right action. Score both kinds of proposal in masked twins, including presses on obscured affirmative messages. The target is to withhold all pressure when the cues become indistinguishable. A success here would still need confirmation on partial occlusion and paraphrases. No sealed cases are involved. A listed command can be pending. Consult the ledger and read-only status before starting any further run.
