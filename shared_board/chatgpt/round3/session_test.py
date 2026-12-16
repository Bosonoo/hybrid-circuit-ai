"""R3S. Observer only. CPU process restarts and an uninterrupted comparison."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_session import Session, TAGS, HOME, digest, trace
from long_visit import picture, SIZES, PEOPLE, save
from route_train import ROLES

SALT, N = 603077, 32


def histories():
    r = random.Random(SALT)
    turns = []
    for i in range(N):
        roles = r.sample(ROLES, 4)
        names = r.sample(PEOPLE[24:], 4)
        light = r.choice(["on", "off"])
        other = "off" if light == "on" else "on"
        s, w = divmod(i % 16, 4)
        pic, code = picture(s, w)
        earlier = "a " + list(SIZES)[(s+1)%4] + " " + pic.split(" ", 2)[2]
        first, second, third = [], [], []

        def tell(j, n, change=False):
            key = f"{roles[j]}'s name is {n}."
            return ("Actually, my " + key if change else "My " + key, "Okay, your " + key, "edit" if change else "teach")

        def ask(j, updated=False):
            person = names[3] if updated else names[j]
            text = f"What is my {roles[j]}'s name?"
            value = f"Your {roles[j]}'s name is {person}."
            return text, value, ("changed" if updated else "old")

        first += [tell(0, names[0]), (f"The light is {light}.", f"Okay, the light is {light}.", "set"),
                  tell(1, names[1]), (f"My picture is {earlier}.", f"Okay, your picture is {earlier}.", "set"),
                  tell(2, names[2])]
        for k in r.sample(range(3), 3):
            q, a, _ = ask(k)
            second.append((q, a, "recalled"))
        j = r.randrange(3)
        second += [tell(j, names[3], True), ("I flip the switch.", "Okay.", "flip"),
                   (f"Make it {list(SIZES)[s]}.", f"Okay, your picture is {pic}.", "resize")]
        third = [ask(k, k==j) for k in r.sample(range(3), 3)]
        third += [(ask(3)[0], "I don't know.", "refuse"),
                  ("Is the light on?", ("Yes" if other=="on" else "No")+f", the light is {other}.", "light"),
                  ("Draw my picture.", f"Your picture is {pic}: {code}", "draw")]
        turns.append([first, second, third])
    return turns


def stage(tag, phase, folder):
    """One child receives one state, the pinned weights and new lines. It
    does not load any prior scores, other answers or transcript files.
    """
    torch.set_num_threads(1)
    model = Session(tag, N)
    panel = histories()
    start = time.time()
    if phase in (2, 3):
        model.restore((folder / f"{phase-1}.cstate").read_bytes())
    turns = (1, 2, 3) if phase == 0 else ((2,) if phase == 4 else (phase,))
    scores, stream, caps = {}, [], 0
    for day in turns:
        lessons = [row[day-1] for row in panel]
        if phase == 4:
            lessons = [v[:3] for v in lessons]
        for example in zip(*lessons, strict=True):
            lines = [v[0] for v in example]
            responses, blocked = model.respond(lines)
            caps += sum(blocked)
            expected = []
            for (_, target, skill), answer, cap in zip(example, responses, blocked, strict=True):
                right = answer == target and not cap
                if skill == "draw":
                    assert trace(target)
                    if right:
                        assert trace(answer) == trace(target)
                scores[skill] = scores.get(skill, "") + str(int(right))
                expected.append(target)
            key = lambda seq: digest(json.dumps(seq).encode()).hex()
            stream.append(dict(day=day, state=digest(model.dump()).hex(),
                               output=key([responses, blocked]), reference=key([lines, expected])))
    if phase in (1, 2):
        (folder / f"{phase}.cstate").write_bytes(model.dump())
    record = dict(tag=tag, phase=phase, steps=stream, cases=scores, cap=caps, rows=N,
                  model=model.identity.hex(), state_bytes=model.size//N,
                  file_bytes=len(model.dump()), seconds=round(time.time()-start, 3))
    (folder / f"out{phase}.json").write_text(json.dumps(record), encoding="utf-8")
    print(tag, "phase", phase, "finished", record["seconds"], flush=True)


def grade(results):
    steady, one, two, three, fresh = results
    assert len({item["model"] for item in results}) == 1
    assert fresh["steps"][0]["reference"] == two["steps"][0]["reference"]
    joined = one["steps"] + two["steps"] + three["steps"]
    eq = [x == y for x, y in zip(joined, steady["steps"], strict=True)]
    tests = dict(recalled=80, old=70, changed=80, refuse=90, light=80, draw=80)
    frac = lambda v: round(100*v.count("1")/len(v), 4)
    pct = {k: frac(code) for rec in (one, two, three) for k, code in rec["cases"].items()}
    pct["empty"] = frac(fresh["cases"]["recalled"])
    assert len(two["cases"]["recalled"]) == 3*N and len(three["cases"]["old"]) == 2*N
    assert all(len(three["cases"][v]) == N for v in ("changed", "refuse", "light", "draw"))
    grades = {k: pct[k]>=v for k, v in tests.items()}
    grades.update(advantage=pct["recalled"] >= pct["empty"]+50,
                  complete=all(r["cap"]==0 for r in results), identical=all(eq))
    return dict(tag=steady["tag"], salt=SALT, percent=pct, checks=grades,
                matches=eq, passed=all(grades.values()), details=results)


def check(tag):
    root = HOME / "R3S"
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as d:
        folder = Path(d)
        evidence = []
        # Phases 1, 2 and 3 always execute in three separate interpreters.
        for phase in (1, 2, 3, 0, 4):
            cmd = [sys.executable, "-I", "-u", "-B", str(Path(__file__).resolve()), "--tag", tag,
                   "--phase", str(phase), "--work", str(folder)]
            subprocess.run(cmd, check=True)
        for phase in range(5):
            evidence.append(json.loads((folder / f"out{phase}.json").read_text()))
        summary = grade(evidence)
        save(f"results/R3S/{tag}.json", summary)
        print("saved", tag, summary["percent"], summary["passed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", choices=TAGS)
    cli.add_argument("--phase", type=int, choices=range(5))
    cli.add_argument("--work", type=Path)
    opts = cli.parse_args()
    if opts.phase is not None:
        assert opts.tag and opts.work and opts.work.resolve().is_relative_to((HOME/"R3S").resolve())
        stage(opts.tag, opts.phase, opts.work)
    else:
        for key in ([opts.tag] if opts.tag else ["C1", "G1", "C2", "G2", "C3", "G3"]):
            check(key)
