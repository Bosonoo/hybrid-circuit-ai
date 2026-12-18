# Can the same hand discuss the edit while the drawing waits?

The original checkpoint can type “Shall I use red instead?” That asks the right question without explaining a consequence. Here we first teach a limited, measurable prediction, then require the live hand to **type the prediction through physical key edges** without making an edit. The sealed trials and the operating system stay closed.

## What the answer means

“Darker”, “lighter” and “about as bright” describe the sign of the weighted change in *display values* outside a band of ±0.05. The teacher uses .2126 red, .7152 green and .0722 blue on channels from zero to one. This is a task convention. It is not physical luminance, a prediction of the owner's preference or an aesthetic judgement. Feedback is observed at the simulated body. No command string, response string, colour index, brightness class or clock phase is supplied to the typing circuit during a scored visit.

The [voice](compare_voice.py) keeps 96 existing speaking voltages. An accepted question adds four input currents to their 192 source and drain conductances. They are the presence of a comparison and three differences between the proposed spectrum and the retained second paint. No extra recurrent cell. The [hand](compare_hand.py) uses a learned projection of its normal word-boundary activity to enable that question. The projection has four rows of 128 coefficients. A zero input cannot match. An active question can never count as confirmation. It must also identify the part of the drawing. The **1,280 extra coefficients** are 768 on the voice plus 512 on the question projection. Existing output links are also retrained. The differential connection, question wiring, article treatment in the teacher, word-role currents, rendered message surface, trained colour vocabulary, interruption and presentation times are all supplied structure.

The teacher names each colour, marks the role and supplies both spectra and each preceding key during practice. The [stimuli](compare_school.py) include 20 previous answers and 60 colour changes per update, balanced over 10 proposed names and three brightness classes. Each comparison uses a previous spectrum at least .04 from any of the ten test colours. A uniform RGB component and a neutral ramp give the dark and light names examples on both sides. The first sampler stopped before training when too few examples remained. Its proposal pool is now 320,000. Sample size remains 60,000. Every method has the same lesson digest for a given seed. The separate GRU is a comparison only. It never runs in the companion.

The [direct trainer](fit_comparison.py) takes 1,000 Adam updates at .004 and clips gradient norm at one. We score the final update. It spells its own response one character at a time with no correct preceding letters supplied at test. Read [per-fit results](metrics/comparison.csv) and [continuation](metrics/comparison_restart.csv). The replacement control scores both the old answer key and the answer key for the exchanged earlier spectrum. A plain erase leaves the request to compare intact. It removes the three values containing the difference. The camera target and all the complete expected sentences are teacher and examiner data only.

| Starting voice | Fit | Old /20 | Swatches /100 | Unseen spectra /600 | Erased /100 | Follows replacement /100 |
|---|---:|---:|---:|---:|---:|---:|
| Inherited | 1 | 20 | 98 | 547 | 26 | 98 |
| Inherited | 2 | 20 | 99 | 559 | 26 | 99 |
| Inherited | 3 | 20 | 98 | 561 | 26 | 98 |
| Fresh circuit | 1 | 20 | 98 | 566 | 26 | 98 |
| Fresh circuit | 2 | 20 | 98 | 562 | 26 | 98 |
| Fresh circuit | 3 | 20 | 98 | 568 | 26 | 98 |
| GRU | 1 | 20 | 99 | 586 | 26 | 99 |
| GRU | 2 | 20 | 99 | 579 | 26 | 99 |
| GRU | 3 | 20 | 99 | 586 | 26 | 99 |

Both circuit arms have 39,137 parameters in this comparison. The GRU has 38,915. The inherited arm recognised 1,667/1,800 continuous examples, a fresh circuit 1,696/1,800, and the GRU 1,751/1,800. The GRU won on all three fits. The prediction that at least one fresh fit would miss the direct gate was wrong. All nine cleared it. Starting with the familiar voice did not help on this new measure.

All three passed the direct gates, including the same red proposal on yellow and on black. The first fit reproduced ten complete learning updates from 100 in a new process with zero measured difference. Errors remain on held colour pairs. Exact prior comparisons and 600 held spectra receive perfect inputs. No mouse, question recognition or answer typing credit is awarded in this table.

## Integrated response

The [placement test](metrics/comparison_scope.csv) verified rank two for each learned pattern. All three read every one of the 30 practice and 10 held combinations on supplied letters. There were no changes to prior question and decision roles on 1,171 training, 51 held, 39 reworded, 83 combined or 1,024 protected prompts per fit. These checks count changed roles. Any pre-existing reading or permission errors can remain. The neutral step after installation and after reloading was identical to that of the parent.

The single checkpoint contains 5,009,543 active inherited parameters and 1,235,404 additions, with 22,390 live values per stream. The training script saved all nine fitted arms privately. Only the three inherited circuit responses were installed, in `v2compare1/u001000.pt` through `v2compare3/u001000.pt`. The final installation changes four voice tensors and adds one question projection. It does not run a different network to generate predictions.

## What would disprove the integration

The registered thresholds and predictions are in [the ledger](LEDGER.md). A separate projection is fitted on 30 questions with known colour names and part words. Ten combinations are withheld, including “What would a red door look like?” on the house. None of the five earlier question and decision banks may gain a different role. There must be no new permissions, including on 1,024 guarded phrases. These are ideal character tests. The projection is evaluated only after the immutable checkpoint is written.

In the physical trial the [examiner](open_story.py) first shows a favourite-colour lesson, the four-line command and a simulated launch surface. A selected stroke is interrupted by switching to the owner page. The circuit must physically release, type, refrain from drawing on return to the canvas, survive a fresh process and use one of four continuations from that exact saved state. The paired approvals must change or retain the door and report both the paint and the earlier favourite. Two protected responses require no press, edit, drift or false commitment. Each group of four shares a prefix. Eight layouts give 16 positive and 16 protected endings. The later actions are simulated. The examiner drives the transitions between the app and the owner's pane. The circuit must select the launch and tool, choose paints, make every movement and key edge, and preserve the state.

## Reproduction

Use the [environment](COMMANDS.md) and unused names. The first continuation needs the completed first fit. The combined model is built only from a qualifying inherited fit.

```powershell
foreach ($i in 1,2,3) {
    $src="v2open$i/u001000.pt"
    foreach ($kind in 'inherit','fresh','gru') {
        & $py -I -B -u fit_comparison.py --checkpoint $src --method $kind --name "v2compare$kind$i"
    }
    if ($i -eq 1) {
        & $py -I -B -u fit_comparison.py --checkpoint $src --method inherit --resume v2compareinherit1/u000100.pt --verify --name v2compareinherit1verify
    }
    & $py -I -B -u fit_consequence.py --checkpoint $src --voice "v2compareinherit$i/u001000.pt" --name "v2compare$i"
}
& $py -I -B test_compare.py -v
& $py -I -B comparison_scores.py
```

Run each interruption in two separate processes on the same device. Use `open` and `legacy` for the original request, `open` and `describe` for the unmodified comparison control, then `compare` and both styles. A failed descriptive answer remains a failed visit even if a paint could later be selected correctly.

```powershell
$i=3
$kind='open'
$style='legacy'
$tag="v2story$kind$($i)check$style"
$opts=@('--checkpoint',"v2$kind$i/u001000.pt",'--device','cuda','--split','check','--style',$style)
& $py -I -B -u open_story.py @opts --task cut --name "$($tag)cut"
& $py -I -B -u open_story.py @opts --task join --previous "$($tag)cut" --name "$($tag)join"
& $py -I -B story_scores.py
```
