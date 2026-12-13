# MT: maths and time, the circuit against a GRU (13 December 2026)

Written 13 December, 08:15 UTC (7:15 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_mt_maths_time.txt` (07:36 UTC). Code: `mt_bench.py`
(sha256 989b8471..., after the import-order fix noted below). Ran on one Modal H100, 07:31-07:53 UTC.
`digest.txt` was made on Modal and copied here with its sha256 checked (db9982b8..., 1,681 bytes).

## The question

The owner asked at 07:15 UTC whether it is worth "teaching it maths and time in particular to see if it has
advantages learning that". The circuit's nodes are capacitors with time constants of 2 ms to 2 s, stepped in
physical time. This asks whether that gives it anything a GRU lacks, from scratch, on three clean tasks in one stream
of 20 ms ticks, where a silent tick carries no input at all:

- **ADD:** "a+b=" and then the sum, a and b of 1-3 digits.
- **DUR:** "s", then k silent ticks (0.1-2 s), then "?": say how many fifths of a second the pause lasted.
- **WAIT:** "w" and a digit n: say "!" exactly 10n ticks (0.2-1.8 s) later, with nothing in between.

Both networks have about 1.77M numbers (L2 width 262; the GRU matched), 4,000 updates of 64 windows of 512 ticks,
two seeds each. Tests: 500 cases a task, greedy, from rest.

## Result

| | ADD | DUR | DUR within one | WAIT (within one tick) | WAIT exact |
|---|---|---|---|---|---|
| GRU seed 1 | 19.0 | 10.0 | 45.0 | 22.4 | 22.4 |
| GRU seed 2 | 68.8 | 5.0 | 40.0 | 22.4 | 11.2 |
| Circuit (L2) seed 1 | 16.6 | **100.0** | 100.0 | **77.6** | 22.2 |
| Circuit (L2) seed 2 | 15.4 | **100.0** | 100.0 | **100.0** | 44.4 |

- **MT2 (how long was the pause): YES.** The circuit times every pause exactly on both seeds; the GRU gets 5-10%.
- **MT3 (say it after a set time): YES.** The circuit waits the right time for every delay on seed 2, and for seven
  of nine on seed 1. The GRU manages only the two shortest delays (0.2 and 0.4 s).
- **MT1 (sums, the GRU ahead by 5 points): NO.** On seed 2 the GRU leads by 53 points, but on seed 1 by only 2.4.
  Neither network adds four-digit numbers (0%, never practised).
- Neither times pauses longer than any it practised (DUR_long: 0% exact on both).

My predictions were MT1 60%, MT2 30%, MT3 30%. I expected the GRU to learn to count silent ticks; it did not.

## What it means

- This is the first clean timing result the GRU cannot match. The circuit learns durations and delays from its own
  physics, within 1,000 updates (DUR 80-85%, WAIT 100% already then).
- It does not change v1's core (the v1 gate's item 1 failed on conversation). The time-aware GRU (H-dt) reads the
  length of each silence as an input, so it does not need to count. What H-dt cannot do is act on its own in a
  silence, since it takes no steps then; v1's runtime handles that with a timer.
- For the circuit as the hardware line, timing is now its clearest strength.

## Notes

- The first launch failed at import (`lang.baselines` imported before `scaling_check`); the import order was fixed
  and the run relaunched at 07:30 UTC. Nothing had trained. This is not a revision of the method.
- The marks are yes/no answers to the owner's question; none was required to pass.
