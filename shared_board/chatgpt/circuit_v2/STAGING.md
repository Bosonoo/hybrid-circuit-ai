# Can we spend less of a tick moving observations?

The target is 20 ms from having a complete frame to having a usable device proposal, including state checks. On previous development clocks, meeting that threshold on average still left many late proposals during concurrent local work. The simulator also spends time on rendering, which has to be measured separately.

[The baseline](device_clock.py) runs the recurrent transition in a CUDA graph. [The alternative](pinned_graph.py) includes the copies from pinned input storage into the same graph and returns the command and health check to pinned CPU buffers. State still advances one tick at a time. Neither method skips a frame, batches independent visits into one user or stores an answer.

[The paired evaluation](staging_clock.py) requires the previous ROUNDTRIP transfer and eager-model checks at both sizes. The first step is ten identical ticks at both sizes. At each size and for each fit, time the old and new paths in both orders. Each measurement covers 1,000 motion steps or two 1,886-step full-size visits. Then perform the full tensor comparison separately so its work cannot inflate either timing. No other circuit GPU job during timed comparisons. Record concurrent CPU use independently.

[The decision](staging_scores.py) is based on average p95 improvement of at least 5% with no individual regression over 2% at that size. The 20 ms p95 and 40 ms p99 engineering screen and [four-hour test](endurance_scores.py) remain separate. There is no Windows capture or actual hardware input.

## Local commands

Use [the environment](COMMANDS.md), exclusive output directories and a free GPU. A command here describes an experiment. Check its measured files for completion.

```powershell
& $py -I -B -u round_clock.py --test both --large-name v2wallround --name v2clockround
& $py -I -B -u staging_clock.py --check --name v2stagecheck
& $py -I -B -u staging_clock.py --name v2stageclock
& $py -I -B -u staging_scores.py
```
