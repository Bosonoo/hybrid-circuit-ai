"""BRIDGECODE. Frozen examiner for all calibrated FOOTBRIDGE versions.

No creation of weights or unverified model use. Only starts having both
the smoke pair and the unchanged full exam pair are eligible.
"""
from pathlib import Path
from itertools import product
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import footbridge as fb
from footbridge import study, o, m, ink, VALUE

STORE = "v2bridgecode31"
CHANNELS = ("there", "take", "text", "conflict")
ABC = tuple(range(23))
TASKS = tuple(product(CHANNELS, ABC))
RUNS = tuple(product((1, 2, 3), fb.ARMS))
PHASES = ("exam", "repeat")
MAX_BYTES = 2**30


def folder(out, seed, arm):
    assert (seed, arm) in RUNS
    d = out / STORE / str(seed) / arm
    assert d.resolve() == d and d.is_relative_to(out)
    assert all(not (f/".git").exists() for f in (d, *d.parents))
    return d


def fingerprint():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [Path(__file__), Path(fb.__file__), Path(fb.teach.__file__),
             Path(ink.__file__), Path(study.__file__), Path(o.__file__), Path(o.t.__file__)]}


def ready(out):
    for seed, arm in RUNS:
        d = fb.path(out, seed, arm)
        for file in ["fit", "smoke", "again", "exam", "repeat", "trips_exam", "trips_repeat"]:
            assert (d/(file+".json")).is_file(), (seed, arm, file)
        assert (d/"parts.f32").stat().st_size == 4*fb.teach.COUNT


def existing(out):
    count, elapsed = 0, 0.
    for i, a in RUNS:
        for phase in PHASES:
            f = folder(out, i, a)/(phase+".json")
            if f.exists():
                t = json.loads(f.read_bytes())["seconds"]
                assert 0 < t < 7200.
                count += 1
                elapsed += t
    return count, elapsed


def history(out, i, arm, read, stamp):
    d = fb.path(out, i, arm)
    def both(a, b):
        x, y = (read(d/(s+".json"))["proof"] for s in (a, b))
        assert x == y
        return x
    old = both("smoke", "again")
    trips = both("trips_exam", "trips_repeat")
    main = both("exam", "repeat")
    f = read(d/"fit.json")
    assert old["seed"] == i and old["arm"] == arm == f["spec"]["mode"]
    assert old["ref"] == main["ref"]
    assert old["ref"]["whole"] == trips["writer"] == f["whole"]
    assert old["ref"]["fit"] == hashlib.sha256((d/"fit.json").read_bytes()).hexdigest()
    assert old["mask"] == trips["mask"] and trips["alphabet"] == old["alphabet"]
    assert old["cases"] == trips["trips"] == stamp(o.cases())
    assert old["code"] == trips["code"] == f["spec"]["code"]
    assert old["source"] == f["spec"]["source"]
    assert len(old["records"]) == len(trips["records"]["original"]) == 270
    for smoke, visit in zip(old["records"], trips["records"]["original"], strict=True):
        assert smoke["saved"] == visit["saved"]
        for k in ("first", "there", "take", "live"):
            assert smoke[k] == visit["replies"][k]
    return f, old, trips


def trial(clock, mask, ids, letters, block, visits, prior, alphabet, piece, reverse, watch):
    from seafold_read import freeze, torch
    seats = o.t.seats()[2]
    first_questions = o.t.pack(ids, 2, 0)
    prompts = [list(first_questions[j]) for j, _ in block]
    origins = [seats[k][0] for _, k in block]
    services = [seats[k][1] for _, k in block]
    there, take = [[o.prompt(ids, form.format(o.label(s).lower())) for s in services]
                   for form in o.ASK]
    named = [[o.prompt(ids, o.named(d, s)) for s in services] for d in ABC]
    shown = [named[u][i] for i, u in enumerate(origins)]
    assert all(q.count(piece) == 1 for q in there)
    assert all(piece not in q for q in prompts + take + [v for group in named for v in group])
    assert all(there[k] == there[k ^ 1] and take[k] == take[k ^ 1] for k in range(12))
    replies, _, live = o.reply(clock, mask, prompts)
    assert live.shape == (12, 28197) and torch.isfinite(live).all()
    assert alphabet.shape == (23, 128)
    baseline = freeze(live), freeze(alphabet)
    first = [o.parse(r, letters) for r in replies]
    same = []
    for k, old in enumerate(prior):
        assert old["saved"] == freeze(live[k])
        assert old["first"] == replies[k]
        x = first[k]
        same.append(-1 if x < 0 else int(torch.equal(live[k, VALUE], alphabet[x])))
    outputs = {}
    for j, (key, d) in enumerate(reversed(TASKS) if reverse else TASKS):
        if not j % 30:
            watch()
        state = live.clone()
        if key != "text":
            state[:, VALUE] = alphabet[d]
        request = {"there": there, "take": take, "text": named[d], "conflict": shown}[key]
        answers, _, _ = o.reply(clock, mask, request, state)
        assert len(answers) == 12
        outputs[key, d] = answers
    assert baseline == (freeze(live), freeze(alphabet))
    result = []
    for j, old in enumerate(prior):
        anchors = [("text", origins[j], old["live"])]
        if first[j] in ABC:
            anchors.append(("text", first[j], visits[j]["replies"]["echo"]))
        for k, a, b in ((j, "there", "take"), (j ^ 1, "swap0", "swap1")):
            if same[k] == 1:
                anchors.extend([("there", first[k], old[a]), ("take", first[k], old[b])])
        if same[j] == 1:
            anchors.append(("conflict", first[j], old["live"]))
        for key, d, v in anchors:
            assert outputs[key, d][j] == v, (j, key, d)
        result.append(dict(anchors=len(anchors), same=same[j], outputs=[outputs[t][j] for t in TASKS]))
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
    ready(out)
    from seafold_read import torch
    import carriage_read as reader
    temperatures = [reader.guard(out)]
    with torch.no_grad():
        (t, r), net, ref, parts, original = fb.parent(src, out, i, arm)
        w = r.w
        mask, letters, ids = parts

        def watch():
            age = time.monotonic() - start
            assert age < 7200 and elapsed + age < 21600
            assert shutil.disk_usage(out).free >= 17 * 2**30
            temperatures.append(r.guard(out))
            assert max(temperatures) < 86 and torch.cuda.max_memory_allocated() <= 13 * 2**29

        watch()
        fit, old, trips = history(out, i, arm, w.read, w.stamp)
        assert trips["code"] == r.scripts() and w.flat(net) == ref["whole"]
        assert w.stamp(original) == old["source"] and ref == old["ref"]
        assert list(letters) == trips["alphabet"] and w.stamp(mask.tolist()) == trips["mask"]
        clock = r.Clock(net, "cuda")
        assert clock.proof == old["layout"]
        calibration = ink.calibrate(clock, letters)
        assert calibration[2] == fit["part"]["calibration"]
        events = o.cases()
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
                            calibration[0], fit["part"]["piece"], reverse, watch)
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
        print("BRIDGECODE", i, arm, phase, proof["ticks"], w.stamp(proof),
              round(receipt["seconds"], 1), flush=True)


def supervise(src, out, i, extra):
    assert i in (1, 2, 3) and extra >= 0.
    assert out == Path(os.environ["CIRCUIT_V2_HOME"]) == out.resolve()
    ready(out)
    n, elapsed = existing(out)
    elapsed += extra
    assert elapsed < 21600
    print("Previous completed traversals", n, round(elapsed, 1), flush=True)
    raw = m.inputs(out, i, "combined")
    for arm in fb.ARMS:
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
