# Named curves in the same circuit

This is a simulation on a blank sheet. It asks for one particular familiar shape, at a practised or an unpractised size pairing, from a printed line. It cannot demonstrate unrestricted drawing. No desktop control, saved screenshots or command injection.

## What the circuit actually gets

An ordinary page shows a request, followed 56 ticks later by a blank sheet containing its cursor and the usual neutral surface cue. The request is photographed and read internally. The grading process never supplies the intended figure, size or a waypoint to the model. The pen moves solely through relative drive voltages. The sheet shows only ink laid down by those movements. The sheet and body state are identical in four worlds, the two draw requests with different names, a refusal and an interrupted request. A spontaneous event during reading, a wrong reading or drift in the original links and colour contacts fails a trial.

## Where the shape comes from

The teacher in `wave_school.py` demonstrates eight one-stroke shapes. A square starts at its upper left. Hearts and stars are included deliberately because a teacher with a smooth reach profile can miss the sharp turns. The teaching labels are family membership, permission, button type, extent, arc length and sampled positions for fitting. This is training with strong supervision. Eight groups of 32 readings include 128 drawn requests and 128 denials covering 16 of the 24 name and size pairs. The same figure masters are repeated. Never count 256 independent drawings or claim unseen shape names.

The circuit stores a learned direction for each harmonic in its conductances. The active command supplies the coefficients. A single slow voltage starts increasing as pressure is applied and slows if the pen falls behind. The projection uses a drift term and ten sine and ten cosine terms on each axis. It produces paired local optical currents in the private field from [the line experiment](BLANK.md). A held press, cancellation and the next step all come from the same state. Mathematically the internal focus displacement along one axis is

```text
size × [a × phase + sum_k (b_k × sin(2πk phase) + c_k × (cos(2πk phase) - 1))]
```

The basis, the coupling of phase to motion, the physical conventions and the role of pressure are supplied. The learned coefficients combine the word contacts directly, without a per-name physical trajectory at inference. This uses 25,039 extra coefficients over V2DRAFTR. Size and name separation and the private sensory projection are strong design assumptions. Test them against frozen phase, disconnected focus and the parent.

## Commands

Use the setup in [the handoff](HANDOFF_FOR_CLAUDE.md). Three independent starting circuits are required. These examples use fresh local names for seed 1. A fit is four small least-squares solves after direct reading, with no extra Adam steps. The suffix is inherited. `school.json` and `practice.json` give the fitted results and measured observations.

```powershell
& $py -I -B -u fit_wave.py --name localwave1 --checkpoint v2refocus1/u000250.pt
& $py -I -B -u wave_test.py --name localwavefixture --checkpoint localwave1/u000250.pt --fixture --device cpu
& $py -I -B -u wave_test.py --name localwavebase1 --checkpoint localwave1/u000250.pt
& $py -I -B -u wave_test.py --name localwavefrozen1 --checkpoint localwave1/u000250.pt --arm frozen
& $py -I -B -u wave_test.py --name localwavecut1 --checkpoint localwave1/u000250.pt --arm cut
& $py -I -B -u wave_test.py --name localwaveprior1 --checkpoint v2refocus1/u000250.pt --arm prior
```

The eight full `bend_*.json` panels contain the scores and sampled traces. The two synthetic layout banks share the 128 cursor positions across the paired conditions and seeds. The first bit of each suffix indicates held name and size combination, the second different wording. A restart, safety check or retention result on another candidate cannot qualify this one. [Ledger](LEDGER.md) has the preregistration dated 17 December at 11:26 UTC.
