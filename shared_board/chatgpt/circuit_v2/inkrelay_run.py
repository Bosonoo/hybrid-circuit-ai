"""INKRELAY. Exhaustive, frozen, examiner-only communication trials.

Run after the six paired INKVEIL replays. See INKRELAY.md. Private input
and output paths never enter the public tables. No training, no network.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkveil as prior
from inkveil import study, m, o, VALUE

STORE = "v2inkrelay31"
CHANNELS = ("trace", "half", "center", "text", "clear", "cold", "conflict")
ALPHABET = tuple(range(23))
TASKS = tuple((channel, d) for channel in CHANNELS for d in ALPHABET)
RUNS = tuple((i, a) for i in (1, 2, 3) for a in study.ARMS)
PHASES = ("exam", "repeat")
MAX_BYTES = 2**30


def folder(out, seed, arm):
    assert (seed, arm) in RUNS
    d = out / STORE / str(seed) / arm
    assert d.resolve() == d and d.is_relative_to(out)
    assert not any((p / ".git").exists() for p in [d, *d.parents])
    return d


def fingerprint():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [Path(__file__), Path(prior.__file__), Path(prior.base.__file__),
             Path(study.__file__), Path(o.__file__), Path(o.t.__file__)]}


def existing(out):
    seconds = 0.
    count = 0
    for seed, arm in RUNS:
        for phase in PHASES:
            dest = folder(out, seed, arm) / (phase + ".json")
            if dest.exists():
                z = json.loads(dest.read_bytes())
                assert 0 < z["seconds"] < 7200
                seconds += z["seconds"]
                count += 1
    return count, seconds


def history(src, out, seed, arm, read, stamp):
    """Verify both traversals of each source before touching this endpoint."""
    m.split(src, out)

    def pair(d, prefix=""):
        original, repeat = [read(d / (prefix + name + ".json"))["proof"] for name in PHASES]
        assert original == repeat
        return original
    home = study.dest(out, seed, arm)
    main = pair(home)
    trips = pair(home, "trips_")
    assert trips["source"] == stamp(read(home / "forms_exam.json"))
    assert trips["trips"] == stamp(o.cases())
    before = pair(prior.base.path(out, seed, arm))
    assert before["source"] == stamp(trips) and before["tests"] == stamp(prior.base.TESTS)
    old = pair(prior.path(out, seed, arm))
    assert old["source"] == stamp(trips) and old["control"] == stamp(before)
    assert old["tests"] == stamp(prior.TESTS) and old["code"] == fingerprint()["inkveil.py"]
    assert old["seed"] == seed and old["arm"] == arm and len(old["records"]) == 270
    assert old["writer"] == before["writer"] == trips["writer"] == main["ref"]["whole"]
    return main, trips, old


def anchors(d, first, peer, middle):
    """Every old reading with the same controlled inputs. No tally here."""
    fixed = []
    if d == middle:
        fixed += [("text", "live"), ("cold", "separate"), ("clear", ("live", "empty", False))]
    if d == first:
        fixed += [("text", "echo"), ("trace", "there")]
    for flag, code in ((False, first), (True, peer)):
        if code == d:
            fixed += [(label, (prompt, mode, flag)) for label, prompt, mode in (
                ("trace", "there", "native"), ("half", "there", "half"),
                ("center", "there", "residual"), ("conflict", "live", "native"))]
    return fixed


def conditions(channel, d, live, contacts, mean, neutral, named, factual):
    """Change one input channel. No destination or answer option is passed."""
    if channel == "cold":
        return [[0, *q] for q in named[d]], None
    state = live.clone()
    if channel in ("trace", "half", "center", "conflict"):
        value = contacts[d]
        if channel == "half":
            value = value * .5
        elif channel == "center":
            value = (value - mean) * .5
        state[:, VALUE] = value
        questions = factual if channel == "conflict" else neutral
    else:
        assert channel in ("text", "clear")
        if channel == "clear":
            state[:, VALUE] = 0.
        questions = named[d]
    return questions, state


def trial(clock, mask, ids, letters, block, originals, controls, calibration, reverse, watch):
    from seafold_read import freeze, torch
    seats = o.t.seats()[2]
    first_questions = o.t.pack(ids, 2, 0)
    prompts = [list(first_questions[j]) for j, _ in block]
    # Only the origin and service are used to form the controls. The desired
    # destination is looked up by an independent public scoring program.
    origins = [seats[k][0] for _, k in block]
    services = [seats[k][1] for _, k in block]
    neutral = [o.prompt(ids, o.ASK[0].format(o.label(s).lower())) for s in services]
    named = [[o.prompt(ids, o.named(d, s)) for s in services] for d in ALPHABET]
    factual = [named[u][i] for i, u in enumerate(origins)]
    assert len({prior.carve(q, neutral) for q in named}) == 1
    assert all(len({q[i][prior.carve([q[i]], [neutral[i]])] for q in named}) == 23
               for i in range(12))
    replies, _, live = o.reply(clock, mask, prompts)
    x, mean, _ = calibration
    assert live.shape == (12, 28197)
    assert torch.isfinite(live).all() and live[:, VALUE].abs().max() <= 1
    assert x.shape == (23, 128) and mean.shape == (128,)
    initial = tuple(map(freeze, (live, x, mean)))
    first = [o.parse(r, letters) for r in replies]
    for j, record in enumerate(originals):
        assert record["saved"] == freeze(live[j])
        assert record["replies"]["first"] == replies[j]
        match = -1 if first[j] < 0 else int(torch.equal(live[j, VALUE], x[first[j]]))
        assert match == controls[j]["same"]
    answers = {}
    for z, (channel, d) in enumerate(reversed(TASKS) if reverse else TASKS):
        if z % 42 == 0:
            watch()
        questions, st = conditions(channel, d, live, x, mean, neutral, named, factual)
        chosen, _, _ = o.reply(clock, mask, questions, st)
        assert len(chosen) == 12
        answers[channel, d] = chosen
    assert initial == tuple(map(freeze, (live, x, mean)))
    result = []
    for i in range(12):
        expected = dict(zip(prior.TESTS, controls[i]["answers"], strict=True))
        checks = 0
        for d in ALPHABET:
            for channel, key in anchors(d, first[i], first[i ^ 1], origins[i]):
                if isinstance(key, str):
                    old = originals[i]["replies"][key]
                else:
                    old = expected[key]
                if channel in ("trace", "half", "center", "conflict"):
                    j = i ^ int(isinstance(key, tuple) and key[-1])
                    if controls[j]["same"] != 1:
                        continue  # calibration was observed to differ
                assert answers[channel, d][i] == old, (i, d, channel, key)
                checks += 1
        assert 3 <= checks <= 13
        result.append(dict(anchors=checks, outputs=[answers[t][i] for t in TASKS]))
    return result

def operate(src, out, i, arm, phase, elapsed):
    assert (i, arm) in RUNS and phase in PHASES
    assert out == out.resolve() == Path(os.environ["CIRCUIT_V2_HOME"])
    assert src == src.resolve() and 0 <= elapsed < 21600
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    reverse = phase == "repeat"
    d = folder(out, i, arm)
    d.mkdir(parents=True, exist_ok=True)
    dest = d / (phase + ".json")
    assert not dest.exists()
    start = time.monotonic()
    t, r = study.install(study.Input(arm))
    torch, w = r.torch, r.w
    temperatures = []

    def watch():
        age = time.monotonic() - start
        assert age < 7200 and elapsed + age < 21600
        assert shutil.disk_usage(out).free >= 17 * 2**30
        temperatures.append(r.guard(out))
        assert max(temperatures) < 86 and torch.cuda.max_memory_allocated() <= 13 * 2**29

    watch()
    main, trips, old = history(src, out, i, arm, w.read, w.stamp)
    assert trips["code"] == r.scripts()
    events = o.cases()
    with torch.no_grad():
        net, ref = r.identify(src, out, i, "after", study.dest(out, i, arm))
        assert main["ref"] == ref and old["writer"] == w.flat(net) == ref["whole"]
        _, mask, letters, _, _ = r.make_views(src, i)
        ids = r.blue.b.encoder(src)
        assert list(letters) == trips["alphabet"] and w.stamp(mask.tolist()) == trips["mask"]
        clock = r.Clock(net, "cuda")
        assert clock.proof == main["layout"] == old["layout"]
        calibration = prior.calibrate(clock, letters)
        assert calibration[2] == old["calibration"]
        rows = [None] * len(events)
        starts = range(0, len(events), 12)
        for index, j in enumerate(reversed(starts) if reverse else starts):
            size = len(events[j:j + 12])
            assert size in (6, 12)

            def batch(seq):
                chosen = seq[j:j + size]
                assert len(chosen) == size
                return chosen + chosen[:2] * ((12 - size) // 2)
            records = trial(clock, mask, ids, letters, batch(events),
                            batch(trips["records"]["original"]), batch(old["records"]),
                            calibration, reverse, watch)
            rows[j:j + size] = records[:size]
            if index % 4 == 0:
                print(i, arm, phase, index + 1, clock.ticks, max(temperatures),
                      round(time.monotonic() - start, 1), flush=True)
        watch()
        assert all(rows) and w.flat(net) == ref["whole"]
        proof = dict(seed=i, arm=arm, writer=ref["whole"], code=fingerprint(),
                     original=w.stamp(trips), control=w.stamp(old), tasks=w.stamp(TASKS),
                     letters=list(letters), mask=trips["mask"], environment=str(torch.__version__),
                     calibration=calibration[2], ticks=clock.ticks, records=rows)
        if reverse:
            assert proof == w.read(d / "exam.json")["proof"]
        used = sum(f.stat().st_size for f in (out / STORE).rglob("*") if f.is_file())
        assert used + 16 * 2**20 <= MAX_BYTES
        watch()
        receipt = dict(proof=proof, seconds=time.monotonic() - start, maximum=max(temperatures),
                       peak=torch.cuda.max_memory_allocated())
        assert len(json.dumps(receipt)) < 16 * 2**20
        r.s.note(dest, receipt)
        print("INKRELAY", i, arm, phase, proof["ticks"], w.stamp(proof),
              round(receipt["seconds"], 1), flush=True)


def supervise(src, out, i, extra):
    assert i in (1, 2, 3) and extra >= 0.
    assert out == Path(os.environ["CIRCUIT_V2_HOME"]) == out.resolve()
    assert all((prior.path(out, n, a) / "repeat.json").is_file() for n, a in RUNS)
    n, elapsed = existing(out)
    elapsed += extra
    assert elapsed < 21600
    print("Previous completed traversals", n, round(elapsed, 1), flush=True)
    raw = m.inputs(out, i, "combined")
    for arm in study.ARMS:
        for phase in PHASES:
            d = folder(out, i, arm)
            if (d / (phase + ".json")).exists():
                print("kept", i, arm, phase, flush=True)
                continue
            assert elapsed < 21600
            cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(src),
                   str(out), str(i), "child", arm, phase, str(elapsed)]
            start = time.monotonic()
            subprocess.run(cmd, input=raw, check=True, timeout=min(7500., 21600. - elapsed))
            elapsed += time.monotonic() - start


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    a, b = map(Path, sys.argv[1:3])
    k = int(sys.argv[3])
    if sys.argv[4:5] == ["child"]:
        assert len(sys.argv) == 8
        operate(a, b, k, sys.argv[5], sys.argv[6], float(sys.argv[7]))
    else:
        assert len(sys.argv) == 5
        supervise(a, b, k, float(sys.argv[4]))
