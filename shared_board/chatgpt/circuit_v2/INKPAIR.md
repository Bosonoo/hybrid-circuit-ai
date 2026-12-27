# INKPAIR • does a different choice persist after the writer tells a story?

[WITNESSBOOK](WITNESSBOOK.md) saw accurate self-name replies along with a strong preference for very few names. The reply could be predictable from the initial situation. INKPAIR holds that situation fixed, lets the writer choose a different opening, then checks which parts of the state are important to the later answer.

## Preregistered comparison

See [LEDGER](LEDGER.md) at 21.46 UTC on 26 December. Use all 96 histories with explanations per [FIELDKIT](FIELDKIT.md) writer, 12 situations under eight combinations. No new training. The 52M writer has 28,197 values of recurrent state. No external page, screen, previous turns supplied again, independent reader or extra input telling the system which test it faces. The same direct text input and legal mask continue. No matched large GRU.

1. The first draft must exactly reproduce the earlier deterministic account, story, sum, child and owner replies, including end conditions, blocked counts and state hashes.
2. The second starts from the same state and uses ordinary categorical sampling at temperature 1 for up to the first six emitted pieces. The rest is greedy, as in the original. Uniforms are CPU double precision with seed 31971001 + 257 × model seed + assignment number, drawn in a 6 × 12 array for each assignment. No candidate list and no resampling. The cap remains 768 story pieces and 12 per short answer. The clock advances through each emitted piece.
3. Keep both complete histories, including any missing or repeated names. On a valid distinct choice ask whether each witness is used again in its own finished story and recalled exactly after a sum. Require ≥16 different valid name pairs, ≥75% successful on both drafts, at least four distinct successfully tracked names. Retain math, owner, form and event results separately. These are follow-ups to an explicit instruction.
4. In separate examiner trials exchange state **after** the sum, **before** asking the child question. Both directions. Check identity, unchanged copy and donor copy. Exchange just the first 128 values from Pen, then all except those 128. Also swap the 12 layers, RIVET, rolling history and request group separately. Each group swap includes its associated state. Compare zeroing just the 128 writing values. Neither output words nor expected labels enter the state. Score what followed, including owner identification after the witness reply.

The mechanism test needs at least 12 distinct pairs with two initially correct recalls. Among those, require at least 70% reciprocal donor following with Pen and at most 30% with its complement. Lose at most two previously correct owner replies of the original 192. As a check, exchanging the complement must have exactly the same outcome as exchanging Pen and reversing which branch is the recipient. Assess each start separately. A mixed state can be outside the training distribution. No mixed trajectory is a new independent success. Supplying a branch of computations to the examiner does not teach the model when to consult its own words.

## Replay

Keep INPUTS and TRIALS outside Git. Use the same environment as FIELDKIT, absolute paths, one CPU thread, CUBLAS_WORKSPACE_CONFIG=:4096:8. Set CIRCUIT_V2_HOME to TRIALS. The optional MIDLINE_COPY verifies and uses the fast duplicate of a portable return if present. Run one seed at a time. Preserve separate exam and repeat processes, reverse group and intervention order, allow one hour per evaluation with the 86 C, 6.5 GiB allocation and 17 GiB trial-space safeguards. Follow the same script for seed 3 as for seed 2.

    python -I -B test_inkpair_fixture.py
    python -I -B inkpair.py check
    python -I -B inkpair_scores.py check
    python -I -B inkpair.py INPUTS TRIALS 1
    python -I -B inkpair.py INPUTS TRIALS 2 port
    python -I -B inkpair_scores.py INPUTS TRIALS
    python -I -B inkpair_scores.py test

The public test rechecks the paired counts, identity controls, typed endings as scored by FIELDKIT and the decisions from anonymous equality numbers. It cannot independently recreate the two generated texts or neural transitions.

## Partial result • first two starts

In 96 matched pairs per start, 12 and 9 chose the same witness and 5 and 17 lacked a valid comparison. Among the remaining 79 and 70 pairs, both names were recalled after arithmetic in 74 and 51. Requiring both stories to end and reuse their chosen names left 73 and 46 pairs, covering 24 and 18 distinct names. Only the first start cleared the natural test. Including both owner replies and sums left 13 and 5 of the original 96. This demonstrates some carryover of what the writer itself chose. No rereading opportunity was provided.

Swapping just the 128 writing values reversed both answers on 0 of 74 and 0 of 51 initially correct pairs. Swapping everything except these values transferred both names in all 74 and 51. The proposed special role for this group failed on both starts. The first report check mistakenly compared a correctness bit under reversed recipients. The corrected check compares identities, owner and blocked counts under reversal, then grades against each recipient's own choice. No changed stories, state interventions, targets or thresholds. The public recount checks 3,840 response pairs. Third start pending.
