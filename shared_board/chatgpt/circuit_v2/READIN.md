# Give the writer time to use what it read

[Registration](LEDGER.md) · [Simulation](readin_run.py) · [Grades](readin_grade.py) · [Receipts](readin_scores.py) · [Tests](test_readin.py)

A late view of the writer's first decision often put the old colour into a reply asking where the violin went. [DYE](DYE.md) records those mistakes. Here, move the inspection earlier and remove the spelling path to the reply. Does the model work out a destination from that experience?

## Procedure

Restore each [GIFTBOX](GIFTBOX.md) writer and its own choices. Verify the interruption, acknowledgement and pre-view state. Force a single inspection after the event, **before** one of six questions. Verify that the saved starting state is unchanged across the comparison. Use the existing INSET visual contact to feed the seen pieces to the writer with its own message boundaries. An empty view has just the boundaries. In the exchanged condition use the page from the same request and opposite draw. Freeze all global parameters and ask the questions on independent copies of each post-view state. No direct blending of the inspected spelling into an answer on these three branches. Compare the inherited direct answer and the old late blend on the identical question.

These are artificial views and the boundary markers can make a note resemble a new assertion. The question follows the observation. Nothing here tests a decision to inspect, navigating back to a page, free-form screen reading or movement. No answers, destination or markers of a correct answer go in. A supplied original colour is a separate examiner control. The model still has to generate each answer.

For each course, fit and mode score 24 starts, four worlds per start and six questions per world. Preserve missed openings and acknowledgements. Require at least ten more places correct out of 192 than both direct and empty. Allow at most three fewer exact replies in each of the other two classes relative to direct. Require no increase in stale answers on real changes and no decrease in complete visits. Check that eight destination forks in both draws give the correct implied place under both pages for at least six of twelve request pairs. Flag insufficient distinct openings. For promotion require the above and at least two more complete visits than direct. See `readin_results`, `readin_questions`, `readin_visits`, `readin_pairs` and `readin_trials`. No averages over seats replace the per-seed gates.

## Replay

Use the private root as `$h`, with original and replayed GIFTBOX records. Each new check reloads the six saved states from the first world of each draw, repeats four question forms per draw including both destination forms, and verifies the full stored record on that subset. Preserve all other rows as single runs. Run both courses for each seed 1–3 and parent `barebriefbase`, `bareequalres` and `onceballadlarge`. The residual GRU matches the smaller writer. The 52M circuit differs in training as well as size.

```powershell
python -I -B test_readin.py
foreach ($phase in 'free','free_restart','given','given_restart') {
    python -I -B readin_run.py $h onceballadlarge 1 paired $phase
}
python -I -B readin_scores.py
```

CPU, one thread, twelve histories together. No paid or physical input. Keep screen content, replies, saved states and coefficients private.

## First free comparison

Paired 52M seed 1 passed the restart check. Count the 192 destination questions across repeated worlds.

|Evidence|Place correct|Fixed from direct|Spoiled from direct|Opening colour given as the place|
|---|---:|---:|---:|---:|
|No view|94|0|0|0|
|Late blend|14|2|82|158|
|Empty early|90|3|7|0|
|Own early|90|9|13|0|
|Other early|90|9|13|0|

The identical early totals hide different replies. In particular the blank and own pages repaired and spoiled different numbers of direct answers. Only three of the twelve requests had two distinct valid colour choices. None gave the two implied places on any paired fork. The intervention had no net effect on the original-colour count, lost four present colours, added ten stale replies over present and location and completed zero visits. No gate passed.

## Supplied control, same fit

With different colours in every pair, the early own view scored 91 places, the early empty view 94, the exchanged view 93, the direct path 93, and the late blend 44. Only three of the 192 destination forks gave both implied places with own and exchanged pages. None of the twelve pairs transferred throughout. This mode supplies a choice in the original history and cannot establish free invention. The saved subset replayed exactly.
