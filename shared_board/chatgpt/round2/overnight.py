"""N1. Night and morning run in separate Python processes. Weight-only archives."""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, load_json, save_json, ans
from train import setup, clock
from pulse import State, count
from speak import restore, Stream
from consolidate import SlowPulse
from reserve import held


def path(name, owner, day):
    return WORK / f"N1_{name}_{owner}_{day}.pt"


def load(name, owner, day, c):
    net = SlowPulse(name[0], c)
    if day == 0:
        base, _ = restore(name, "mixed", c, "cpu", prefix="L1R")
        diff = net.load_state_dict(base.state_dict(), strict=False)
        assert diff.missing_keys == ["slow"] and not diff.unexpected_keys
        assert not net.slow.any()
    else:
        state_dict = torch.load(path(name, owner, day), weights_only=True, map_location="cpu")
        assert set(state_dict) == set(net.state_dict())
        net.load_state_dict(state_dict, strict=True)
    assert all(not x.any() for x in net.start(1))
    return net.eval()


def exams(d):
    return [q for s in range(8) for q in d["slots"][s]["ask"] + [d["extra"][s][-1]] + held(s, 1)[0]]


def rehearsal(d):
    # The handwritten generic questions carry no information about today's owner.
    qs = [q for s in range(8) for q in d["slots"][s]["ask"] + d["extra"][s][:3]]
    other = sorted({x[0] for x in d["ordinary"]})
    ix = np.random.default_rng(88441).permutation(len(other))[:128]
    assert len(qs) == 40 and len(ix) == 128
    return qs, [other[i] for i in ix]


def ask(model, questions, matrix=None):
    state = model.net.start(len(questions))
    if matrix is not None:
        state = State(state.voltage, matrix.expand(len(questions), -1, -1, -1))
    return model.live(questions, state)[0]


@torch.inference_mode()
def night(name, day, d, c):
    # This process does not open day_labels.json or the conversation tests.
    messages = load_json(WORK / "day_inputs.json")
    prompts, guard = rehearsal(d)
    started = clock()
    rows = []
    for owner in range(4):
        net = load(name, owner, day-1, c)
        model = Stream(net, c)
        inputs = messages[f"{name[1]}_{owner}"][day-1]
        state = None
        for q in inputs:
            _, state, _ = model.live([q], state)
        # Controls are read-only branches. No generated answers enter sleep.
        before = ask(model, exams(d))
        live = ask(model, exams(d), state.matrix)
        old = net.slow.clone()
        report = net.sleep(state.matrix, model.tensor(prompts), model.tensor(guard))
        assert not torch.equal(net.slow, old)
        torch.save(net.state_dict(), path(name, owner, day))
        rows.append(dict(owner=owner, count=len(inputs), prior=before, live=live, report=report))
    save_json(WORK / f"N1_{name}_night{day}.json",
              dict(started=started, run=name, day=day, rows=rows, ended=clock()))
    print(clock(), name, "night", day, "weight archives complete", flush=True)


def score(d, answers, owner, day):
    from assess import pct, has, whole
    targets = owner["one" if day == 1 else "two"]
    out = {k: [] for k in ("direct", "sixth", "blind", "exact", "new", "obsolete", "kept", "changed")}
    assert len(answers) == 56
    for i, reply in enumerate(answers):
        s, f = divmod(i, 7)
        target = targets[str(s)]
        right = has(reply, target)
        if f < 2:
            out["direct"].append(right)
            out["exact"].append(whole(d, s, target) == reply)
            if day == 1 and s in owner["correct"]:
                out["new"].append(right)
                out["obsolete"].append(has(reply, owner["first"][str(s)]))
            if day == 2:
                out["changed" if s in owner["changed"] else "kept"].append(right)
        else:
            out["sixth" if f == 2 else "blind"].append(right)
    return {k: [sum(v), len(v)] for k, v in out.items() if v}


@torch.inference_mode()
def morning(name, day, d, c):
    # This fresh process constructs inference solely from static weights.
    from assess import conversation, short_line
    p = load_json(WORK / "panels.json")
    owners = load_json(WORK / "day_labels.json")
    controls = load_json(WORK / f"N1_{name}_night{day}.json")
    ordinary = load_json(WORK / f"L1R_{name}_result.json")
    started = clock()
    records = []
    for owner in range(4):
        net = load(name, owner, day, c)
        model = Stream(net, c)
        reply = ask(model, exams(d))
        gold = owners[f"{name[1]}_{owner}"]
        ctl = controls["rows"][owner]
        assert ctl["owner"] == owner
        row = dict(owner=owner, turns=ctl["count"], cold=score(d, reply, gold, day),
                   live=score(d, ctl["live"], gold, day), prior=score(d, ctl["prior"], gold, day),
                   fit=ctl["report"])
        if day == 1:
            baseline = conversation(model, p, {})
            h0 = short_line(model, d, p[name[1]]["short"]["held0"],
                            set(p["legacy_value_overlap"]), "held0")
            row["ordinary"] = {k: baseline[k] for k in ("M2_paired", "T1", "bpc", "held")}
            row["override"] = h0["hits"]
        records.append(row)
    saved = {k: ordinary["mixed"][k] for k in ("M2_paired", "T1", "bpc", "held")}
    saved["override"] = ordinary["short"]["held0"]["hits"]
    result = dict(run=name, started=started, ended=clock(), day=day, owners=records,
                  night_start=controls["started"], night_end=controls["ended"],
                  baseline=saved, parameters=count(net), new_parameters=net.slow.numel())
    save_json(WORK / f"N1_{name}_day{day}_result.json", result)
    print(clock(), name, "morning", day, "scored", flush=True)


@torch.inference_mode()
def check(d, c):
    q = ["I have a question.", "Can a crane swim?"]
    for arm in ("C", "G"):
        from pulse import build
        net = SlowPulse(arm, c).eval()
        old = build(arm, c, 9, "cpu").eval()
        net.load_state_dict(old.state_dict(), strict=False)
        a, b = Stream(old, c), Stream(net, c)
        x = a.step(q)
        y = b.step(q)
        assert torch.equal(x.context, y.context) and torch.equal(x.spelling, y.spelling)
        assert torch.equal(x.state.matrix, y.state.matrix)
        assert torch.equal(x.state.voltage, y.state.voltage)
        prompts, guards = rehearsal(d)
        info = net.sleep(y.state.matrix[:1], b.tensor(prompts), b.tensor(guards))
        assert info["rms_after"] < info["rms_before"]
        x1 = b.step(q, x.state)
        z = b.net.hear(torch.cat((b.tensor(q), b.tensor(q)), 1), weights=b.fixed, save=True)
        y1 = b.step(q, b.step(q).state)
        assert torch.allclose(z.state.matrix, y1.state.matrix, atol=1e-5, rtol=1e-5)
        assert not torch.equal(x1.spelling, x.spelling)
        print(arm, count(net), "parameters. Zero-prior parity, ridge and online updates passed.")
    assert len(exams(d)) == 56


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("check", "night", "morning"))
    ap.add_argument("day", type=int, nargs="?", choices=(1, 2))
    ap.add_argument("runs", nargs="*")
    args = ap.parse_args()
    setup("cpu")
    practice = load_json(WORK / "practice.json")
    codec = Codec(practice)
    if args.command == "check":
        check(practice, codec)
    else:
        assert args.runs and args.day
        for run in args.runs:
            (night if args.command == "night" else morning)(run, args.day, practice, codec)
