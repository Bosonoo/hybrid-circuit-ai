# Can the writer decide to look back without another message?

[Register](LEDGER.md) · [No page baseline](MIDSTREAM.md) · [Practice](sidelight_lessons.py) · [Learned contact](sidelight_cell.py) · [Fitting](sidelight_fit.py) · [Writing](sidelight_open.py) · [Replays](sidelight_run.py) · [Examiner](sidelight_grade.py) · [Counters](sidelight_scores.py)

In [INKWELL](INKWELL.md) the writer may go to Files when a new owner turn arrives. Here it can request one inspection of its own opening while generating a single response. This is a **direct text port with simulated visual inspection**. The host renders the page on a request. It positions the viewer, as in FOLDBACK. No movement, GUI typing or real file search is being graded.

### How the contact works

* The frozen writer produces ordinary next-piece voltages. After each emitted piece until one inspection, a new learned scalar can ask to view. No document, answer label or time index goes into that decision. Its fourteen inputs are aggregates of the masked distribution at temperature 1. They cover spelling classes, stop, strength, margin, entropy and competition. These features, including a preference for capitals following spaces, are supplied. A linear drive and a sigmoid add fifteen fitted coefficients. One extra held value records use. The 32 by 72 numerical contacts of the original question are held for the visual query. The INSET bank has 6,144 values plus a short spelling and gating state. Device service and access limit are conventional simulator rules.
* Fit the new projection only. The teacher supplies 144 practice paragraphs, 48 for threshold selection and 48 with different subject words for checking. Each split balances a previous submission, the presence of a second name and whether a later protagonist reference is due. Every practice prefix is supplied. The positive teaching pulse is just before that reference, with amplitude one minus the writer's probability of the intended first piece. These are additional labels. The observer sees no correct proposal at test time. Use L2-penalised logistic likelihood with fractional targets, standardisation, ridge one and a free intercept. Choose the threshold maximising the first useful pulse less one for every false inspection. Prefer fewer errors then the higher threshold on ties. Threshold one means no look can occur. Keep that result.
* The denied control is the exact full [MIDSTREAM](MIDSTREAM.md) response. In the active run, the simulated document holds the submitted opening if there is one, followed by text actually produced so far. A request exposes the first 288 displayed characters to the earlier optics. Only that light can charge the spelling contacts. Every visible word is encoded for a position after a space. The learned keys are the same as before. Use the inherited +10 spelling permission and [release 40](marginaliar_release.py). The writer receives its own resulting choices next. It is allowed to stop early and abstain. The two follow-up questions use the unaided language state, with the extra page held aside.
* Collect the numerical states immediately before contact, aligned into twelve rows without changing their identities. In another process reproduce sixteen steps from these same states and time-aligned samples. Denied, blank, own, unspaced and opposite-page conditions get the same random stream. The other page contains only what could have been written up to the matched time. For every inspection require the denied replay to equal the control suffix, the own replay to equal the real suffix and the empty replay to equal denial. No contact is an empty comparison. Count it explicitly. The primary decision has no access to these diagnostic continuations.
* Strict evidence needs an already established, valid opening name, at least 32 emitted pieces, a correctly separated name within 16 more pieces, absence under denial, and transfer to the distinct other opening when the page alone changes. Also require a natural finish and the correct name in follow-up. Count earlier or incomplete changes separately. The full test and per-seed marks are in the register. A name inserted in the wrong sentence might still pass a word screen. No claim of plot coherence or spontaneous initiative outside writing follows from it.

### Running it

Use the private V2 root, confirmed Independent AUTOGRAPH and MARGINALIA setup, and the same local CPU environment as MIDSTREAM. Repeat for all three seeds and `onceballadlarge`, `barebriefbase` and `bareequalres`. The large model has no scale-matched GRU.

```powershell
python -I -B test_sidelight.py
python -I -B test_sidelight_open.py
python -I -B sidelight_fit.py $h onceballadlarge 1
python -I -B sidelight_fit.py $h onceballadlarge 1 --restart
foreach ($part in 'carry','fresh') {
    python -I -B sidelight_run.py $h onceballadlarge 1 $part
    python -I -B sidelight_run.py $h onceballadlarge 1 $part --restart
}
```

The first seed of every family chose threshold 1, catching no requested names in the 48 guided passages. Each had 24 opportunities labelled positive. Replaying them after restart matched. [LAMPMARK](LAMPMARK.md) separates timing, spelling and threshold choice under examiner control. Other seeds and actual story comparisons are pending.

## All nine held timing exams

24 reference opportunities in 48 paragraphs per fit. None of the nine found a single marked site. False requests per seed were 0/0/0 for small, 0/0/0 for GRU and 0/3/0 for large. Learned cutoffs were 1/.25/1, 1/.06/1 and 1/.08/.10 respectively. All nine repeated exactly. Thresholds under one can still emit requests in free writing. The first large seed had no requests across 3,118 and 20,098 opportunities. Its second seed requested twice on its continuations and neither earned a strict pass. [SIDELIGHTR](SIDELIGHTR.md) changes only the inputs to that decision.
