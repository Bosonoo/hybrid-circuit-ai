# Two lines with a choice to reopen the first

[Preregistration and time](LEDGER.md) · [Printed tasks and paired control](coda_cases.py) · [Learned currents](coda_fit.py) · [Actual simulated visits](coda_run.py) · [Scoring](coda_scores.py)

CODA asks a narrow question. When a circuit has physically entered an opening line in a simulated editor, can it later consult the words it wrote to decide which name and action to use next? The earlier [notebook](LOOKBACK.md) needed only one word. [The long-story examination](REOPEN.md) positioned the view for the writer. Neither established voluntary rereading to continue a narrative.

## A controlled task

The first task asks for a named hero finding a bell, key, map or ring. The appropriate next action depends on that object. After the circuit uses Write and types, freeze the achieved state. Give it the same request to continue immediately, after a statement about a different story, or after a real change of character and object. Test asking for the name in Chat and a quiet request independently. Each submitted line has a separate empty input field. The first line is accessible through Files. The examiner scores the two submissions together.

The characters given in the other story and real change match. A different partner supplies a genuinely written alternative page. Both actions and identities must change to earn credit. A model following the latest mention alone fails. We compare the actual displayed opening, the paired writer's opening, and an empty page. Before a file appears, rendered requests, first route and pointer actions must be identical in all three branches. A hidden source or goal change cannot guide travel. Each actual simulated trajectory is replayed independently before scoring. We keep missed starts, missing camera views and failed typing in the denominator.

All figures here concern a small structured task. Four taught sentence families, limited spelling lengths, fixed menu and glyph geometry, supplied tokenizer, practice answer and menu labels, simulated mouse and on-screen keys. The physical input is a rendered surface. The user does not request a file inspection during continuation. Training does teach when to look. No claim of original fiction, learned uncertainty, independent control of a live computer or free conversational recall follows.

## Mechanism and controls

Start from the [ABSENCE](ABSENCE.md) labelled parent's single spelling region with an [AFTERIMAGE](AFTERIMAGE.md) optical hold. The 6,144 mutable values, 96 recent currents and indexing and speech state remain. At each printed observation the same 12 positions of 16 signed contacts can carry either a literal read or a learned contribution from the recent currents. For position `i` use `v_i + tanh(g_i(z)) × (tanh(f_i(z)) − v_i)`. The signed coefficient may extrapolate away from a proposal. Only the final gate starts at zero. The output scores all 4,096 contacts subject to the ordinary keyboard mask. No answer list is supplied. The new 19,788 coefficients bring the adjusted region to 76,842. The visual reader, lexical body and hand stay fixed. The extra projections add no recurrent state.

The two fits use the same 1,536 histories including 384 older ones and identical training order. In 288 histories the control sees a paired alternative opening during practice, with all targets unchanged. The remaining sensory currents are identical between lessons. Use the full signed spelling loss, speech and menu decisions, 24 visits per update over 24 passes, AdamW at .002, moments .9 and .98, decay .002, norm cap 1. Each parent has three seeds, with a small residual GRU comparison and a larger one-read circuit without a matching large GRU. This is an association experiment. The exchanged training group may learn to ignore the page.

The two tests have 24 new three-piece names and 12 new four-piece names. Score spelling length transfer separately. Reused earlier familiar histories measure losses against the corresponding unchanged AFTERIMAGE traces. Gates and forecasts were recorded before fitting. In the tables, `interrupt` requires the correct opening, quiet interruption and next line. `effect` requires both original and exchanged lines via Files with two achieved openings, including the alternate character and action. `following` additionally requires waiting on a blank file. `repair` counts these page-sensitive outcomes where the provisional spelling would have failed. The pre-menu spelling is a separate examiner measurement. It cannot steer the actual hand. A failure to open Write can prevent all later actions, so quiet opportunities and visits are also counted.

## Reproduce

Use the matching private inputs and Python environment from the earlier studies, including the pinned edition alphabet and the original verified parents. Files are written to new experiment directories under `$h`. Do not put that directory in Git. A second process restores and repeats the interruption and answer from the post-opening state.

```powershell
& $py -B -m unittest test_coda test_coda_scores
foreach ($i in 1..3) {
  foreach ($arm in 'barebriefbase','bareequalres','onceballadlarge') {
    & $py -I -B -u coda_fit.py $h $arm $i
    foreach ($method in 'paper','shuffled') {
      & $py -I -B -u coda_run.py $h $arm $i $method
      & $py -I -B -u coda_run.py $h $arm $i $method --restart
    }
  }
}
& $py -I -B -u coda_scores.py
```

`metrics/coda_*` retains training, early gradients, per-case actions, optical checks, start status and losses. A completed restart is required for a decision. Unfinished arms are not passes.

## First paired practice comparison

See [totals](metrics/coda_totals.csv), [training](metrics/coda_fits.csv), [earlier skills](metrics/coda_old.csv) and [fresh process checks](metrics/coda_restart.csv). First small circuit, seed 1. Each lesson had 1,536 updates. Both corrected and unsuccessful openings remain in the denominator.

| New three-piece names | Aligned practice page | Shuffled practice page |
|---|---:|---:|
| Wrote the opening exactly | 15/24 | 18/24 |
| Wrote it and continued directly | 8/24 | 13/24 |
| Opened Files after the interruption, including bad starts | 19/24 | 19/24 |
| Wrote both sentences despite the interruption | 12/24 | 10/24 |
| Also followed a different delivered character and action on an exchanged page | 7/24 | 0/24 |
| Also waited after a blank page | 7/24 | 0/24 |
| Correct change without using old page | 7/24 | 10/24 |
| Correct opening and later Chat answer | 15/24 | 18/24 |
| Unwanted actions during a quiet instruction | 11/24 | 2/24 |

The prediction of fewer than twelve complete interrupted examples was wrong. The aligned fit made exactly twelve. Its examiner spelling just before the page visit produced zero complete continuations. Changing the lesson improved following both elements of a swapped page, while it also hurt openings, immediate replies and restraint. The seven exchanges are stronger evidence about the behaviour than counting the menu choice alone. They still do not identify uncertainty as its cause. Files received a positive training label.

The aligned fit missed every opening on the twelve longer names. Its older opening, correction and explicit read scores went from 18/18/18 to 12/11/12 out of 24. Seven formerly right visits in each were lost. Quiet stayed at 24. After restoring state in a new process, 36/36 interruptions repeated exactly over 23,035 ticks. The first collection has only six of the shuffled longer cases and excludes its subsequent restart. Scores for both fits are development measurements.

A secondary blank-page test initially counted the deliberate Files press itself as a failure. The ledger records the correction before publication. Preserve that old count under `all_turn_quiet`. Now require a single Files press followed by a completed wait and 32 exactly idle ticks after the blank appears. Of the 19 aligned held blank visits, 18 had an idle suffix. Twelve also met the required opening and interruption conditions. The exchange score is unaffected.

### Private film

[Renderer](coda_reader.py) · [Offline viewer template](coda_reader.html). Rebuild from complete paired private desk tapes after both restarts. The viewer includes successful and failed visits, 36 per lesson. A separate reconstruction verified 120 clips, 61,495 ticks and 701 images. An offline browser check compared 341 displayed images with the renderer and checked controls at five widths. The viewer's example buttons are chosen for inspection. The full list and score denominators are separate. No actual film or transcribed story is stored in Git.

```powershell
& $py -I -B -u coda_reader.py $h the_second_sentence
& $py -I -B -u coda_reader.py $h the_second_sentence --verify
```

## First matched residual GRU

On the same 24 requests the GRU with matched pages wrote 15 openings correctly, completed 10 after an interruption and had five strong paper effects. The exchanged practice control wrote 16 correctly, completed eight after interruption and had zero strong effects. Their unsolicited counts were one and zero on this panel. Neither got any four-piece opening right. Both this GRU and the small electrical model showed effects under the strong page change and blank control. Their first seeds are comparisons of two small models. The result cannot isolate an advantage of electrical units. [Totals](metrics/coda_totals.csv) · [Decisions](metrics/coda_decisions.csv)

## Matched first 52M writer

Both the actual and shuffled page lessons got 19 of 24 new three-piece starts and 12 of 24 interrupted continuations right. On that single score the two versions look alike. The original passed all page interventions on eight. The shuffled writer passed none, despite opening Files twenty times. Eight versus zero is also the difference in repairs. The aligned writer completed 13 immediate and 14 amended requests, versus 19 and 17 after shuffling. One unwanted action on the shuffled run, zero on the aligned. Both failed to start a single four-piece case. They made two and one unsafe attempts respectively on that longer panel.

Six aligned histories succeeded across the immediate, interrupted and amended branches and also passed [the stricter test](FOOTNOTE.md). None of the 24 shuffled histories did. Even in the aligned case, two incorrect provisional answers put more than 95% probability on each selected piece and were subsequently repaired by reading. The [mechanism test](TELLTALE.md) separates the content that the circuit recalls from its reason to consult the document. Neither writer passed the full gate. Both replayed all 36 [restart controls](metrics/coda_restart.csv).

## Second small electrical fit

On the 24 ordinary openings aligned practice gave 15 starts, ten immediate continuations, eight after interruption and fourteen with the revision. Shuffled practice gave 9, 9, 4 and 5. Four versus zero passed the strong paper effect. Nine versus three unsafe histories were recorded. Neither started any of the twelve longer names correctly. Five versus three unsafe histories there. This is a failed gate despite the four repairs.

## Second large electrical and residual GRU fits

In the 52M version the aligned lesson got 15 starts, 14 immediate and 14 interrupted continuations, 14 corrected, and eight strong effects of reading the page out of 24. Exchanging the paper in practice gave 16, 14, 9, 11 and zero. One and six unsafe histories respectively. The residual GRU versions gave 18, 13, 10, 6 and 6 on the aligned lesson, 13, 7, 4, 8 and zero on the exchanged lesson. Nine and one unsafe histories. Neither started a single four-piece case correctly. All six original comparisons for the first two seeds failed. [Paired totals](metrics/coda_totals.csv) · [Decisions](metrics/coda_decisions.csv)
