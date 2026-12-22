# Does it matter which detail comes first?

[Registration](LEDGER.md) · [Original contrast](INTENTLINER.md) · [Paired accounts](twinclause_cases.py) · [State exchanges and replay](twinclause_run.py) · [Checks](test_twinclause.py) · [Published counts](twinclause_scores.py)

The first 52M INTENTLINER writer put both details into 17/24 story starts in one group and 2/24 in a group that put the object first. Surrounding words also changed. This test puts the exact same words in two orders and asks three different questions about the same account. It also compares wording with the order held fixed.

## Inputs and outcomes

Each of 12 earlier held occupations is paired with the object seven places further around the held list. The four frames are shared across all pairs. The first two use a conjunction and a repeated existential phrase. The last two identify the roles more explicitly and are the primary test. The registered shift defines the assignments for the examiner only. It never supplies a candidate answer. Names are free. No additional fitting or adjustment by example.

For each frame and order the writer sees one statement. From the same saved electrical state, three branches continue the turn by asking for a story, a job or an object. The actor sees each entire request as an ordinary single utterance. The short questions carry their original speaker boundary. The old mask and temperature 0.8 apply throughout. We compare two draws per case and use the same random sequence on corresponding branches. Every order pair has an identical multiset of tokenizer pieces in these trials, including punctuation. Job and object word lengths can differ. There is no intermediate reset or second model.

Exact short answers are case-sensitive after stripping surrounding spaces and require a stop by 16 pieces. From a story we take the first 160 pieces or earlier stop, score whether the two exact words occur in the first hundred words, and separately count both in a complete first sentence, a plausible initial name and repeated four-word sequences. A mention does not show that a person did the right thing with an object. This is an opening test. No credit for long coherence, reading a page or using a desktop. Twelve independent assignments appear repeatedly under the different frames, orders and draws.

## Why exchange activity?

Exchange voltages between the same assignment in opposite orders **after the request and before the assistant contact**. Ordinary uses a clone. The core exchange omits request and self-writing traces and, if available, both large banks. The 52M case also tests just RIVET (6,144 entries and a speaker signal), just the rolling bank (6,144 entries and 32 delays), and everything except RIVET. A whole-state exchange must equal the opposite ordinary reply through each sampled piece, stopping, blocking and terminal state. The vocabulary and generated text remain private, with digests enabling repeat checks.

A clean switch counts when exactly one ordering succeeded and switching the signal **both ways** makes success follow its source. Losing a jointly successful pair also counts. A component that only spoils an answer receives no repair credit. The frozen ledger defines minimum support on both held frames and the relative lead over rolling storage. Small circuit and small GRU cover all applicable arms. The 52M study lacks a size-matched GRU. Only the measurement harness exchanges numerical states. The acting model never receives a donor.

## Commands

Use the same private local environment and guarded GPU as INTENTLINE. First test the real vocabulary and the bookkeeping on synthetic states. The first writer also has a smoke trial. Keep stopped attempts and resume with the next unused attempt number. The numerical samples include timings and heat cutoffs. Earlier reply files are reused only after configuration and text verification.

```powershell
& $py -I -B test_twinclause.py $h
foreach ($i in 1,2,3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        if ($a -eq 'onceballadlarge' -and $i -eq 1) {
            & $py -I -B -u twinclause_run.py $h $a $i smoke 1
            if ($LASTEXITCODE) { throw 'smoke' }
        }
        foreach ($p in 'all','repeat') {
            & $py -I -B -u twinclause_run.py $h $a $i $p 1
            if ($LASTEXITCODE) { throw 'twinclause' }
        }
    }
}
& $py -I -B twinclause_scores.py
```

Use the `twinclause_*` tables. Order 0 gives the occupation first. Order 1 gives the object first. `paired` compares requests, `pairs` preserves individual changes, `complete` requires every response and both orders on the same draw. Check `replayed` before interpreting a finished fit. Initial vocabulary, state and score fixtures passed. The model results depend on the actual attempts.
