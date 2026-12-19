# When the circuit has a name but no age

[TETHER](TETHER.md) kept 191 / 192 / 192 of 192 names on “Tell me”. It declined 3 / 127 / 192 questions about age. The projection sustaining the new voice had zero activity on every missed age question. Older responses can still come through the released model. Asking about an attribute that is missing and asking about a missing name are separate problems.

## Experiment

[The intervention](doubt.py) adds 5,774 coefficients and one numerical state value to TETHER. It uses the last 31 samples of 41 electrical values already present in the circuit. The same 32 local filters see every stretch of four samples. Each filter's strongest positive response contributes to 13 competing output currents. These represent a name question for one of six roles, another question for one of those six roles, or an unrelated line. The labels are hand assigned in practice. Six roles and a narrow distinction between question types are substantial prior structure.

The total current asking for any unsupported property is added to the name current for each role weighted by how empty that name's first contact is. The sum ramps from no effect at 0.8 to a full pulse at 0.95. A real line break holds this charge. Silence preserves it. At the next learned opportunity to speak it can affect one symbol and consume the request. The pulse's first-letter distribution comes from the practice targets, which all use the same refusal. There is no response string or role index in the policy input. It must generate every subsequent letter by its own transition. This narrow intervention could still produce a correct first symbol followed by nonsense.

[Training](fit_doubt.py) reuses classroom lines from 384 practice histories and a balanced set of explicit questions about size, colour, height and job. The label for unsupported requests comes from the teacher. Each distinct line is included once before sampling. Adam takes 300 updates at 0.003 with gradient norm limited to one. Each update has eight examples per class sampled with replacement. All earlier coefficients are frozen. The seed for the new weights and sampler is 22680041 plus the inherited seed. A well-fitted classifier is only a practice check.

## Tests

[The examiner](doubt_exam.py) runs the two earlier names with the 96 original stories, and two more with 48 new stories. One comparison starts the original TETHER from its own initial state. The other reverses the occupancy signal just for each question, using an unchanged copy of the state at the end of the lesson. No one gives the model its answer. Both controls use the same visible text in the direct character port. The simulated display is tested separately.

Each question branches from the state after both name lessons, a picture and the location of a ball. Counts by wording share histories. The direct probe includes artificial deletion of the requested row. This deletion leaves other activations intact and cannot prove complete deletion. One exam stops after the question and before generation, reloads in another process and checks ten generated ticks. The [audit](doubt_scores.py) compares first-letter errors, later errors, false refusals, missing or changed commitments and exact earlier answers. The [frozen ledger](LEDGER.md) also requires gains and losses under the controls. Only the tested question types have ground truth. A favourable refusal count does not establish general judgement or desktop safety.

## Run on the local CPU

Follow [the local setup](COMMANDS.md) after completing [TETHER](TETHER.md). Choose new run directories for independent replications. The scorer looks for the original names.

```powershell
foreach ($s in 1,2,3) {
    $tag="v2doubt$s"
    $pt="$tag/doubt.pt"
    & $py -I -B -u fit_doubt.py --checkpoint "v2tether$s/tether.pt" --name $tag
    & $py -I -B -u doubt_exam.py --checkpoint $pt --task fresh --name "$($tag)fresh"
    & $py -I -B -u doubt_exam.py --checkpoint $pt --task replay --previous "$($tag)fresh" --name "$($tag)replay"
    & $py -I -B -u doubt_exam.py --checkpoint $pt --task held --name "$($tag)held"
}
& $py -I -B -u doubt_scores.py
```

## Fit checks

[Practice scores](metrics/doubt_fit.csv) reached 1,739 / 1,738 / 1,739 of 1,739 line labels. The final update's loss was 0.00612 / 0.00641 / 0.01026 respectively. All three kept the 12 old responses, with zero difference on shared values through two neutral steps. A separate question test is required to judge actual answers.

## First measurements at the character port

On the first fit, 96 histories with two names each yielded **192 / 192 correct refusals** when the relevant contacts were erased, and 0 / 192 in the parent. Reversing what the circuit believed was occupied removed all 192 successes. Age questions remained at just 3 / 192. Reversing occupancy rescued all 192, consistent with a model that believes the wrong property was requested. The next 10 beats after the save were exact for 8 pending replies. On the 48 new histories it answered all 96 weight questions correctly, up from 5. Birthday improved from 0 to 32 of 96. “Weight” shares most letters with the practice word “height”. The result on that one property needs the others for context.

## One change to practice

The modified condition adds 112 randomly generated letter sequences for the unsupported property. There are 16 per length from 3 through 9 with fixed origin 22910069. Each is used in four frames and six roles, increasing the set of distinct labelled lines from 1,739 to 4,427. The sampler still draws eight examples per class over 300 updates. The contrast tests whether a varied negative class makes a prediction depend more on the supported property. The role labels, loss, exposure, starting weights and the direct test channels remain the same. Both sets are development checks, with no final test data in practice.

```powershell
foreach ($s in 1,2,3) {
    $tag="v2doubtr$s"
    & $py -I -B -u fit_doubt.py --checkpoint "v2tether$s/tether.pt" --varied --name $tag
    & $py -I -B -u doubt_exam.py --checkpoint "$tag/doubt.pt" --task fresh --name "$($tag)fresh"
    & $py -I -B -u doubt_exam.py --checkpoint "$tag/doubt.pt" --task replay --previous "$($tag)fresh" --name "$($tag)replay"
    & $py -I -B -u doubt_exam.py --checkpoint "$tag/doubt.pt" --task held --name "$($tag)held"
}
& $py -I -B -u doubt_scores.py
```

## Second fit

The first refusal rule recovered all 192 age and 192 erased-contact questions on fit 2. Its parent answered 127 and zero respectively. It also declined 32 of 96 valid old picture queries. On the held wording, it recovered the weight question in all 96 cases, missed all 96 birthday questions and declined eight of 48 old pictures. Exact success on absence in a familiar frame is insufficient evidence of understanding missing facts. The negative result remains in [the measured table](metrics/doubt_scores.csv).

## First three fits together

One checkpoint per column, with 192 fresh and 96 held opportunities unless specified. The test is on the character port. These are counts from [the checked results](metrics/doubt_scores.csv). The unknown questions only count when a correct refusal is expressed. The picture test needs the old drawing response.

|Task|Fit 1|Fit 2|Fit 3|
|---|---:|---:|---:|
|Erased name, fresh|192|192|192|
|Unknown age, fresh|3|192|192|
|Old picture, fresh out of 96|88|64|96|
|Unknown weight, held|96|96|96|
|Birthday, held|32|0|16|
|Erased name, held|96|96|96|
|Old picture, held out of 48|47|40|48|

An empty name row is detectable. A fresh question about a different property of a known subject can still trigger an invented answer. None of the three fits reached a general refusal result. The variation in age and the earlier false refusals on the picture test rule out promoting even the successful subset. All three saved-state replays agreed. The frozen varied-negative comparison is scored separately.

## Varied practice did not protect old drawings

DOUBT R added 112 invented property names with the same number of training examples. Each seed answered all 192 age and 96 weight questions with the appropriate refusal. The older name, swapped name and erased name results were retained relative to their respective controls. The [same scorer](metrics/doubt_scores.csv) found the critical loss below. The three numbers in each cell refer to seeds 1, 2 and 3.

|Character-port question|TETHER|DOUBT|DOUBT R|
|---|---:|---:|---:|
|Birthday, out of 96|0 / 0 / 0|32 / 0 / 16|96 / 32 / 96|
|Earlier picture, out of 96|88 / 96 / 96|88 / 64 / 96|88 / 0 / 96|
|Earlier picture, out of 48|47 / 48 / 48|47 / 40 / 48|47 / 0 / 48|

On seed 2 the model declined all 144 earlier picture questions it previously answered. Every one of the 144 mistakes started with the first output character. On the 64 birthday errors the first character was right and a later one failed. Changing the variety of practice fixed a real problem for age, yet the new rule could suppress a valid answer even with all old weights frozen. All 54 replay groups in this revision agreed exactly. Reject this revision, including for the display. No second change to this test.
