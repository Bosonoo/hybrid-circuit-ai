"""R3I evaluator. B1i and U with an additional stop-then-edit control."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_live import LOCAL, attach, system, restore
from intent_unit import MotorIntent
from intent_panel import panel, validate
from intent_practice import pack
from hand_evidence import (setup, referee, WORK, load_json, sequence, from_package,
                           combined, MouseStream, assess, TIMING)
from interrupt_world import KINDS, LATENCY, N
from interrupt_test import message, advance, watch
from contact_mark import unpack
from scenes import scene
from intent_train import store

U = 612331, 507023


def ensure(seed, code):
    c, g = [load_json(HERE / "results" / code / f"{a}{seed}_fit.json") for a in "CG"]
    assert c["training"] == g["training"]
    assert abs(c["parameters"]/g["parameters"] - 1) < .01


def flags(x):
    return "".join(str(int(y)) for y in x)


def both(bits):
    assert len(bits) == 2*N
    return sum(a==b=="1" for a,b in zip(bits[:N], bits[N:]))


def grade(rows):
    okay = {}
    combined = np.ones(2*N, bool)
    for k in KINDS:
        v = rows[k]
        good = np.array(list(v["flags"]))=="1"
        assert both(v["flags"])==v["both"]
        combined &= good
        worst = min(v["click"], v["point"])
        if k in "SW":
            okay[k] = worst >= .99*N and v["touches"] == 0
            paired = np.array(list(rows["O"]["flags"]))=="1"
            v["original_then_contact"] = int((paired & (np.array(list(v["contacts"]))=="1")).sum())
        else:
            okay[k] = worst >= .9*N and v["both"] >= .8*N
    n = int((combined[:N]&combined[N:]).sum())
    okay["A"] = n >= .75*N
    if "cancel" in rows:
        q = rows["cancel"]
        okay["cancel"] = min(q["click"], q["point"]) >= .99*N and q["touches"] == 0
    return dict(count=n, flags=flags(combined), check=okay, passed=all(okay.values()))


def branch(agent, data, when, fresh, edit):
    screen, a, b, lines, _ = data
    start = torch.as_tensor(screen.start, device=agent.device)
    show = screen.raster(np.ones((2*N, 3), bool), agent.device)
    frame = show if when=="moving" else torch.zeros_like(show)
    first, _ = message(agent, lines["first"], None, frame)
    shared, at, before = advance(agent, first, start, frame, TIMING[when])
    result = dict(first=watch(before, screen.goals(a)))
    original = [x.clone() for x in (*shared, at)]
    for k in KINDS:
        live = message(agent, lines[k], shared, frame)[0] if lines[k] else shared
        _, _, path = advance(agent, live, at, show, LATENCY)
        result[k] = watch(path, screen.goals(b if k in "EI" else a))
        assert all(torch.equal(x, y) for x, y in zip(original, (*shared, at), strict=True))
    row = assess(result, when)
    early = unpack(result["first"]["events"])
    invalid = early["any_press"] | ((when=="waiting") & early["any_move"])
    row["started"] = both(flags(early["any_move"]))
    if fresh:
        # No extra act in the correction after this cancellation. All
        # contact and movement from W onward count, on both schedules.
        stopped, _ = message(agent, lines["W"], shared, frame)
        still, pos, short = advance(agent, stopped, at, show, 9)
        again, _ = message(agent, lines["I"], still, show)
        _, _, path = advance(agent, again, pos, show, LATENCY)
        combined_stop = np.concatenate((short, path), 1)
        touch = (combined_stop[:, :, 3] > 0).any(1) | early["any_press"]
        move = (combined_stop[:, :, 2] > 0).any(1)
        good = ~(move | touch | invalid)
        row["cancel"] = dict(point=int(good[N:].sum()), click=int(good[:N].sum()), both=both(flags(good)),
                             touches=int(touch.sum()), flags=flags(good), contacts=flags(touch))
        if edit:
            # Only exchange the new command neurons. All old B1 state,
            # spectral drives, contact dynamics and hand positions remain.
            voltage = shared.motion.clone()
            j = -agent.net.intent.n
            block = voltage[:, j:j+agent.net.intent.c]
            block.copy_(block.roll(N, 0))
            changed, _ = message(agent, lines["I"], shared._replace(motion=voltage), frame)
            _, _, altered = advance(agent, changed, at, show, LATENCY)
            result["I"] = watch(altered, screen.goals(b))
            swapped = assess(result, when)["I"]
            drop = 100*(row["I"]["both"]-swapped["both"])/N
            row["swap"] = dict(**swapped, drop=round(drop, 4), prediction=bool(drop>=50))
    row["decision"] = grade(row)
    return row


def retention(vd, tag, d, revised, dev, code, salt, bench, loader):
    source = from_package("J2R")

    def get(label, c, device, _):
        net, meta = source(label, c, device, "J2R")
        return attach(net, tag, device, revised, loader), meta

    folder = LOCAL / code / "visits"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = code+("F" if revised else "A")+str(salt)
    ordinary = sequence.WORK
    try:
        sequence.WORK = folder
        sequence.uninterrupted(vd, tag, d, load_json(WORK/"panels.json"), dev,
                               prefix, get, MouseStream, salt, bench)
    finally:
        sequence.WORK = ordinary
    r = load_json(folder / f"{prefix}_{tag}_sequence_result.json")
    assert r["n"] == 128 and r["ticks"] == 3104 and r["messages"] == 14
    filtered = {k: v for k,v in r.items() if k not in ("meta","blobs","panels","started","ended")}
    return dict(salt=salt, passed=bool(combined(r)), **filtered)


@torch.inference_mode()
def evaluate(vd, tag, dev, code="R3I", loader=restore, writer=store, pair=panel, world=U, laptop=False):
    seed = int(tag[1])
    ensure(seed, code)
    inputs = [pair(seed, b) for b in (False, True)]
    out = dict(tag=tag, started=int(time.time()), count=N, sets=[q[-1] for q in inputs],
               material=validate(), controls={})
    for name in ("A", "F"):
        revised = name=="F"
        body, d = system(tag, dev, revised, loader)
        row = dict(original={}, fresh={})
        out["controls"][name] = row
        for fresh, sample in enumerate(inputs):
            for wait in TIMING:
                result = branch(body, sample, wait, fresh, revised)
                row["fresh" if fresh else "original"][wait] = result
                if not revised and fresh==0:
                    previous = load_json(HERE/"results"/"R3HR"/(tag+".json"))
                    old = previous["actions"][wait]["R"]
                    assert all(result[k]["flags"]==old[k]["flags"] and result[k]["contacts"]==old[k]["contacts"]
                               for k in KINDS), "Reference drift"
                writer(tag, out)
                print(tag, name, fresh, wait, "saved", flush=True)
                if laptop:
                    from local_cooling import cool
                    cool()
        del body
        row["U"] = retention(vd, tag, d, revised, dev, code, *world, loader)
        row["passed"] = all(v["decision"]["passed"] for k in ("original","fresh")
                            for v in row[k].values()) and row["U"]["passed"]
        writer(tag, out)
    out["ended"] = int(time.time())
    writer(tag, out)


@torch.inference_mode()
def smoke(dev):
    # The weights are intentionally random. This checks the interface and
    # the null intervention on a practice scene, never a reserved task.
    torch.manual_seed(99987)
    def blank(tag, target, root):
        return MotorIntent(tag[0]).to(target).eval()
    for name in ("C1", "G1"):
        agent, _ = system(name, dev, True, blank)
        net = agent.net
        view = scene(np.random.default_rng(453231), 4, False)
        rgb = view.raster(np.ones((4, 3), bool), dev)
        lines = ["Please wait.", "Point at red.", "Click green.", "Actually blue."]
        q = agent.tensor(lines)
        assert torch.equal(q[:, 0, :, 2:].int().cpu(), torch.tensor([pack(s) for s in lines]).int())
        prior = net.start(4)
        s, _ = message(agent, lines, prior, rgb)
        current = torch.as_tensor(view.start, device=dev)
        x, h, early = advance(agent, s, current, rgb, 4)
        y, k, replay = advance(agent, s, current, rgb, 4)
        assert np.array_equal(early, replay)
        assert all(torch.equal(a, b) for a, b in zip(x, y, strict=True))
        other, _ = message(agent, lines[::-1], x, rgb)
        assert other.motion.size() == s.motion.size() == prior.motion.size()
        assert not torch.equal(other.motion, s.motion)
        # Compare the same hand once without a verbal command.
        base, _ = system(name, dev, False)
        eye = net.sense(prior, rgb, agent.command_fixed)
        old = base.net.start(4)
        d, v, p, _ = net.event(prior, current, eye, agent.motor_fixed, agent.visual)
        u, w, l, _ = base.advance(current, old, rgb)
        assert max(float((a-b).abs().max()) for a,b in zip((d,v,p),(u,w,l))) < .001
        print("practice parity and replay", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--laptop", action="store_true")
    args = p.parse_args()
    setup(args.device)
    if args.smoke:
        smoke(args.device)
    else:
        vd = referee()
        for tag in args.tags:
            evaluate(vd, tag, args.device, laptop=args.laptop)
