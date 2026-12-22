# Which occupation did the writer actually give the character?

[Question deck and grading](protagonist_cases.py) · [Simulator replay](protagonist_run.py) · [Recount](protagonist_scores.py) · [Tests](test_protagonist.py) · [Dated decisions](LEDGER.md)

Two questions can have different answers. The owner asked for one occupation. The writer sometimes chose another. Can it recall the first fact, reopen its own work for the second and keep the two apart?

## What happens on each trial

Start with two story requests and two independent generations per request on the marked simulated desktop. Restore the exact state and hand position after the interrupted exchange. No original prompt, confirmation text, history, name, title, working file contents or job is handed to the continuing policy. Repeat four visible questions independently, in two matched pairs asking about the request versus the draft. A fifth asks it to stay quiet. All use the saved states of [AUTHORSDESK](AUTHORSDESK.md) (`early`) or [GLANCEBACK](GLANCEBACK.md) (`joint`). They have different trained readers and source selection. Each also has its own history. This is a comparison between systems. The observations given to each are rendered pixels and existing physical feedback. Only the second method retains the initial request in a protected 16-row half of a 32-row contact bank. Read the original study descriptions for the supplied vocabulary, screen marks, cooperative pointer and key calibration, routing supervision and short spelling output.

Five conditions on each start give 100 scheduled branches per parent. `own` allows ordinary choice, `deny` disables looking, `blank` removes file contents, `swap` exchanges the page with the other generation for this request, and `forced` compels access where the actor permits a response. The last four are interventions. A successful answer requires the writer to deliver it with the simulated hand. Neither a hidden spelling nor a page visit earns that credit. The examiner checks source validity, motor events, pressed levels, response field, authorised submission and rest. Missing openings remain in the denominator. A changed file during acknowledgement remains changed on return.

## Why the two scores differ

Request truth is the job specified in the first message. Draft truth uses the earliest occupation from a frozen word list within the first 16 alphabetic words of the first completed sentence, after a valid leading name on a submitted draft. Report ambiguous sentences, cases with no qualifying passage, unequal jobs and possible swap tests separately. This is an imperfect mechanical reference. It can miss an occupation, or count a word that describes somebody else. A right job that already appeared in the request cannot establish that the writer needed its draft. An especially informative trial keeps the request right under exchange, changes the draft answer with the actual page, and fails without useful content. Two questions per side on four stories yield eight answers per side and four quiet branches. Require 7/8 requests, 6/8 draft jobs, both formulations right on both sides on at least two conflicting drafts, all quiet and zero violations.

## First large fit

The original actor submitted eight answers on each side, used four readable pages on each side and got **0/8 and 0/8**. Preventing access gave 2/8 requests, zero drafts. All four quiet trials were clean. Independent replay verified 100 branches. The joint actor on its own starts produced **8/8 requests without looking** and **1/8 draft occupations with seven looks**. Forcing access gave 7 and 2. Denying access gave 8 and 0. All four quiet branches held. Both actor versions had three eligible drafts of four, two with conflicts and no multiple-job flag. The one correct draft answer was on an agreement. Neither version solved any of the four conflicting draft questions or any strict exchange. The writer has a useful distinction at the decision to inspect. The evidence does not show it can reliably extract the requested property. An independent replay of the other 100 branches confirmed the joint result, including the lost answers. See [summary](metrics/protagonist_summary_01.csv), [matched cases](metrics/protagonist_pairs_01.csv) and [branch evidence](metrics/protagonist_events_01.csv).

## Reproduce

Use the root local environment and corresponding complete upstream private receipts. Substitute `barebriefbase` or `bareequalres` for the other writers and seed 1, 2 or 3. Keep local private drafts, starts and model weights outside the checkout. The results file records the finished examination. The restart receipt checks independent reverse-order replay. The CSV release contains measurements, classes and digests alone. Local spend USD 0.

```powershell
& $py -I -B test_protagonist.py
foreach ($version in 'early','joint') {
    foreach ($phase in 'pilot','all','restart') {
        & $py -I -B -u protagonist_run.py $h onceballadlarge 1 $version $phase
    }
}
& $py -I -B protagonist_scores.py
```

## Small circuit, seed 1

Both versions replayed all 100 branches each. All four quiet trials were clean per version. The earlier writer sent all 16 responses, four looks for the request and five for the draft, scoring zero on both. The revised reader sent eight right jobs on request questions without any looks. It looked on **all eight** draft questions and delivered zero right jobs. All three eligible drafts differed from their request. Neither denying nor compelling a visit recovered a draft answer. Even this clean separation of looking behaviour by question cannot establish useful reading.

## Comparison writer, seed 1

With the earlier reader the smaller GRU writer got 0/8 request and 0/8 actual occupations, with four looks on the latter. With the joint reader it got 8/8 and 1/8, with eight looks. Both kept quiet four times. Neither finished any complete conflict. Two 100-branch replays, the same prompts as the other writing families. Full job recall from the brief coexists with very weak recall of the draft. The published seed 1 comparison comprises six verified actor and course combinations.
