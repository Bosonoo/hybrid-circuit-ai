"""R3HR. Learn how fast pressure dissipates under ongoing retinal evidence."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PRIVATE = Path(os.environ.get("CIRCUIT_WORK", Path.home() / "Documents/data/chatgpt-v1/round3")) / "R3HR"
assert not PRIVATE.resolve().is_relative_to(HERE.parents[2].resolve())
from hand_release import (Release, prepare, load_agent, Carry, B, WORK, NAMES, judge,
                          MouseStream, load_json, PANELS, setup, referee, build, TIMING, assess, session)
import sequence
from candidate_extra import from_package
from integrated_report import combined

SCHEDULES = [(31322, 41509), (1006451, 622931), (147953, 536723)]
RATES = [0, 12, 6, 3]


class Evidence(Release):
    half = 0

    def event(self, state, hand, eye, motor_weights=None, visual=None):
        if self.half:
            # A release current proportional to remaining pressure while
            # the same model's visual drive is active. No simulator input.
            v = state.motion.clone()
            k = state.age[:, 0].gt(0).float()
            v[:, self.field] *= 1 + k * (0.5**(1 / self.half) - 1)
            state = state._replace(motion=v)
        return super().event(state, hand, eye, motor_weights, visual)


def change(net, half):
    net.__class__ = Evidence
    net.mode, net.half = "A", int(half)
    return net


def write(doc):
    p = HERE / "results/R3HR"
    p.mkdir(exist_ok=True, parents=True)
    (p / (doc["name"] + ".json")).write_text(json.dumps(doc, allow_nan=False, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")


def calibrate(vd, system, name, c, d):
    st = prepare(system, name, c, d, 896431)[0]["A"]
    state = type(st)(*(x[:24] for x in st))
    curve = []
    for half in RATES:
        change(system.net, half)
        run = Carry(system, state)
        row = vd.run_bench(run, B=24, T=360, seed=491223)
        results = [x for shape, x in row["by_shape"].items() if shape != "ring" and x["n"]]
        n = sum(x["n"] for x in results)
        wins = sum(round(x["n"] * x["start_finish_pct"] / 100) for x in results)
        curve.append(dict(half=half, hits=wins, n=n))
    # With no completed or timed-out trials in the short practice
    # horizon there was no success. It earns zero, without extending it.
    best = max(curve, key=lambda x: x["hits"] / max(1, x["n"]))
    change(system.net, best["half"])
    return curve, best["half"]


def run_u(vd, name, d, half, device, salt, bench):
    get = from_package("J2R")

    def load(label, c, dev, _):
        base, meta = get(label, c, dev, "J2R")
        return change(base, half), meta

    # Route only the result files to a new private directory. Inputs and
    # the reference simulator remain the original, sealed round-two data.
    PRIVATE.mkdir(exist_ok=True, parents=True)
    original = sequence.WORK
    code = f"R3HR{salt}"
    try:
        sequence.WORK = PRIVATE
        sequence.uninterrupted(vd, name, d, load_json(WORK / "panels.json"), device,
                               code, load, MouseStream, salt, bench)
    finally:
        sequence.WORK = original
    row = load_json(PRIVATE / f"{code}_{name}_sequence_result.json")
    assert row["ticks"] == 3104 and row["messages"] == 14 and row["n"] == 128
    keep = {k: v for k, v in row.items() if k not in {"meta", "blobs", "panels", "started", "ended"}}
    return dict(salt=salt, passed=bool(combined(row)), **keep)


@torch.inference_mode()
def evaluate(vd, name, dev):
    prior = load_json(HERE / f"results/R3H/{name}.json")
    system, c, d = load_agent(name, dev)
    curve, half = calibrate(vd, system, name, c, d)
    out = dict(name=name, fit=curve, half=half, trace=[], actions={}, visits=[])
    write(out)
    for i, (salt, bench) in enumerate(PANELS):
        inputs, _, _ = prepare(system, name, c, d, salt)
        run = Carry(system, inputs["A"])
        outcome = vd.run_bench(run, B=B, T=900, seed=bench)
        assert run.t == 900 and prior["trace"][i]["bench"] == bench
        ceiling = prior["trace"][i]["runs"]["Z"]
        out["trace"].append(dict(salt=salt, bench=bench, runs=dict(R=outcome, Z=ceiling)))
        write(out)
        print(name, bench, "recorded", flush=True)
    args = build(int(name[1]))
    for when in TIMING:
        candidate = assess(session(system, args, when), when)
        out["actions"][when] = dict(A=prior["actions"][when]["A"], R=candidate)
    judge(out, "R")
    write(out)
    for salt, bench in SCHEDULES:
        out["visits"].append(run_u(vd, name, d, half, dev, salt, bench))
        write(out)
    out["trace_ok"] = all(t["runs"]["R"]["pass"] for t in out["trace"])
    out["action_ok"] = all(v["R"]["retained"] for v in out["actions"].values())
    out["stop_ok"] = all(v["R"]["stop"] for v in out["actions"].values())
    out["u_ok"] = all(v["passed"] for v in out["visits"])
    write(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=NAMES)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup(args.device)
    bench = referee()
    for item in args.names:
        evaluate(bench, item, args.device)
