# Can a writer tell in advance when a look will help?

[Ledger](LEDGER.md) · [Writing parents](FORELEAF.md) · [Earlier cost test](CHECKGAIN.md) · [Display reading](NEARLINE.md) · [Cases](storyglass_cases.py) · [Current](storyglass_cell.py) · [Replays](storyglass_run.py) · [Tests](test_storyglass.py) · [Tables](storyglass_scores.py)

The companion is asked to add one more sentence to its own story. It receives no instruction to read, no candidate names and no text prefix. Two further questions ask about the job and object in the owner's earlier request. The writer may err by taking a name from a page that does not answer that question.

## What the circuit has

Return to each completed SCRIPTORIUM numerical state through its verified ENDPAPER and FORELEAF receipts. This is a frozen reading and language test. It uses the earlier learned marked-page simulator calibration and the typed question as text, with no movement or physical typing. The first-word trace is reconstructed from the writer's actual emitted pieces, as in FORELEAF. Its 64 sign currents and one rate are bounded. They update strongly on early words and rapidly stop changing. Current text is visible to the decision. The manuscript remains hidden until a positive decision.

For each question the writer makes a private forecast of at most twelve of its own pieces. The pre-access current uses two learned question readings, five masked next-piece confidence measurements, similarity of the first forecast word to that trace, seven products with the similarity and a bias. Standardise on practice only. Fit 16 coefficients by ridge regression with penalty one except the bias. The training target is change in answer correctness on the two forks from identical state, minus 0.1 for a look. This is supervised by the future examiner during practice. The deployed test choice sees neither branch's final answer nor that target.

A look uses the rendered first 288 characters, a learned glyph sensor, fixed word boundaries and the same signed spelling alphabet. Within the first 16 observed words the 32-weight NEARLINE projection selects currents from the active view. The eye was taught to select the opening name. It was never trained to find the job or object. Its electrical influence is intentionally strong and stops at the word boundary. The same writer then continues, using its own pieces. There is no supplied answer text or token sequence. This is a specialised way to restore an opening and carries a substantial positional bias. The first-position control and the older learned display read are compulsory inspection diagnostics.

## Which outcomes matter

Practise on carry and fresh, two sets of twelve prompts drawn twice. Test on return and single, another two sets of twelve drawn twice. The two draws may invent different names. Two continuation questions on each history provide 96 scored attempts per split, with another 48 each for jobs and objects. The held continuations use different wording. Earlier work examined these histories and the two fact questions. The test cannot establish generalisation to entirely new stories. The 52M open and early writers, small circuit and smaller GRU are separate fits per available seed. No matched 52M GRU exists here.

A name success is a new, stopped sentence of four or more words containing the chosen opening name and excluding the other manuscript's different name. Repeating a sentence anywhere in either document fails. A coherent continuation can use a pronoun instead. This test cannot judge literary quality. Count new sentences and initial pronouns separately, and track whether the job or item appears. The strict exchange requires a repair over the denied view, a loss when blank and a response containing the rival name instead when shown the other legible paper. No credit on identical names. The blank must exactly reproduce direct output.

Allow 64 pieces on continuations and 12 for facts. Compare against the unchanged choice and read, never, always, only question, only agreement, confidence plus question, shuffled rewards and exchanged trace. At test the actual selective branch runs first. Its freely generated answers must equal the corresponding matched alternatives exactly. Neither the job nor item score may decline by more than one against never. Require 24 names, eight net repairs, two spoils at most, six strict repairs across at least three prompt positions with three long manuscripts over 1,024 pieces. After the inspection charge require two net points over each of never, always, wording, confidence, shuffled and swapped. The first held wording gets an exact timing test. Exchange choices within each pair, flipping both repeated panels together by job and item group. Enumerate all 4,096 assignments, retain ties and require one-sided p ≤ 0.05. Count invalid starts. Require independent replay before any decision.

## First practice block

The initial attempt in the smaller CPU installation stopped on a parent framework settings check before any score. The original software environment ran on CPU. The first 12 large open histories include 11 valid names. The two requests produced one and four name successes without the displayed opening. Compulsory NEARLINE supplied ten and eight, the earlier inspection eleven and five and the position shortcut eleven and eight. Nine of twelve object answers were correct without inspection and zero when looking. No correct jobs in this block. These are training comparisons. No credit for deciding to inspect yet.

```powershell
& $py -I -B -u test_storyglass.py
foreach ($stage in 'pilot','all','restart') {
    & $py -I -B -u storyglass_run.py $h onceballadlarge 1 open $stage
    if ($LASTEXITCODE) { throw 'storyglass' }
}
& $py -I -B -u storyglass_scores.py
```

Use the earlier environment and private data root. Substitute each parent family, seed 1 through 3, and `early` for the second course. Rows without a completed receipt are partial. Files retain hashes and aggregate evidence. No story text or checkpoint is published. No rental.

## First 52M open writer

The first result is a useful choice and a failed combined test. Ordinary requests asked for one more sentence with no reference to a name or to reading. When it decided for itself, **54 of 96** requests caused an inspection. There were 69 new sentences with its own opening name, against 37 with no access and 66 with a compulsory read. The choice repaired 32 and spoiled zero relative to denial. A stronger positional shortcut reached 73 on 96 compulsory looks. It knows which position to read by construction. The earlier compulsory eye got 61.

|Choice|Looks|Correct of 96|Repaired|Spoiled|Strict exchanges|
|---|---:|---:|---:|---:|---:|
|Learned|54|69|32|0|28|
|Agreement alone|54|69|32|0|28|
|Question with output confidence|90|65|31|3|28|
|Same read every time|96|66|32|3|28|
|No read|0|37|0|0|0|

In 28 specific cases the name repair failed on blank paper and the rival manuscript caused the rival name. These cover 12 prompt positions. In 23 cases the writer had produced over 1,024 pieces. There are 66 eligible long observations. They repeat the histories. At the first question, 10 of 24 pairs made different decisions. The observed allocation gained eight successes over exchange, with 64 of 4,096 assignments as good or better. This is a local comparison. It cannot demonstrate conscious uncertainty. The simpler agreement result is especially relevant. A long story may already have been poorly written. Only 41 of 96 selected sentences also met a word-based topic check. There is no score for character development, planning or a coherent plot.

On object questions the writer looked 48 times and destroyed **all eleven** correct answers. On jobs both methods scored zero, with ten voluntary looks. A useful cue for recovering the hero's name can be destructive elsewhere. These questions concern the owner's earlier instructions, distinct from the name the writer invented. The historical study threshold allowed a loss of one per task. See [the current comparison](metrics/storyglass_paired_01.csv) for replay status and [the revision](STORYGLASSR.md) for a question-specific test.

## Which writer benefited?

These counts come from [the summary](metrics/storyglass_summary_01.csv) and [its replay flags](metrics/storyglass_settings_01.csv) at snapshot 64. Each row has 96 held continuations using 12 assignment indices with repeated wordings, histories and draws. Strict means the display supplied its chosen name and the paired manuscript changed the answer as predicted. No key presses are required in this comparison.

| Open writer | Chose to look | Blocked correct | Own correct | Always look correct | Strict | Strict on long histories | Correct items lost out of 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large circuit 1 |54|37|69|66|28|23|11|
| Large circuit 2, first process |84|22|63|63|32|22|0|
| Small circuit 1 |19|5|5|5|0|0|0|
| Small GRU 1 |38|0|1|3|1|1|0|

No row passes. The second large writer checked less often than a compulsory read while matching its 63 hits, but saved only 1.2 units of the required 2 on the cost-adjusted test. The one-sided sign randomization over the twelve assignment indices gave 512 of 4,096 at least as large as observed. Only three indices affected that statistic. Its simpler agreement contact chose zero looks, leaving 22 hits. For the first large writer the same kind of contact replicated the full choice count and score. The small models started from much less successful drafts. This is weak evidence about size in isolation, since the large model also has different training and banks. The first seed's three independent model replays matched. The second large run awaited replay at the table cutoff.

[Controls that exchange confidence and the remembered opening](SECONDGLANCE.md) and [role-dependent reading](STORYGLASSR.md) ask more specific questions. [A simulated editor](DESKGLASS.md) requires actual contact and typing. The scores cannot be combined.

## All three open writers at 52M

Twenty-four assignments, two drafts each, two questions from each ending. Values count repeated outcomes out of 96, rather than independent stories. Each object and occupation question has 48 attempts.

| Seed | Direct | Optional | Looks | Always | Fixed first position | Repairs and spoils | Strict repairs | Strict after long story | Objects direct → optional |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37 | 69 | 54 | 66 | 73 | 32 and 0 | 28 | 23 | 11 → 0 |
| 2 | 22 | 63 | 84 | 63 | 66 | 41 and 0 | 32 | 22 | 10 → 10 |
| 3 | 35 | 44 | 60 | 42 | 51 | 10 and 1 | 5 | 4 | 16 → 1 |

A strict repair requires an initial failure, legible distinct names, success with the real document, failure with a blank and use of the other name on substitution. All three improved on the name test, none passed the full check. The supplied first-position reader did better on this particular question in all three. Job answers were zero with and without the optional read. The third writer fell short of six strict repairs, lost 15 object answers and had the same 512 of 4,096 randomisation tail count as seed two. Seeds one and two have repeated exactly. Third result from its first process here. This test rewards a new sentence with a name. It cannot establish that the writer attends when uncertain or follows its plot.
