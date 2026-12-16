"""R3IR. Use the frozen R3I trajectory grader and score a third panel."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from reuse_live import LOCAL, install, load, system
from reuse_train import store, CODE, build
from reuse_panel import inspect, new, panel
from intent_test import (ensure, branch, N, setup, referee, WORK, load_json, sequence,
                         from_package, combined, MouseStream, TIMING, scene, pack,
                         message, advance)
from interrupt_world import KINDS

U = (289567, 853337)


def retention(vd, tag, d, revised, dev, code, salt, bench, loader):
    source = from_package("J2R")

    def get(label, c, device, _):
        net, meta = source(label, c, device, "J2R")
        return install(net, tag, device, revised, loader), meta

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
def evaluate(vd, tag, dev, laptop=False):
    seed = int(tag[-1])
    ensure(seed, CODE)
    course = dict(original=panel(seed,False),fresh=panel(seed,True),colour=new(seed))
    previous = load_json(HERE/"results"/"R3I"/(tag+".json"))
    out = dict(tag=tag, started=int(time.time()), count=N, sets=[q[-1] for q in course.values()],
               material=inspect(), controls={})
    assert previous["sets"]==out["sets"][:2]
    for name in ("A","F"):
        revised = name=="F"
        body, d = system(tag,dev,revised)
        row = {k:{} for k in course}
        out["controls"][name] = row
        for section, sample in course.items():
            for when in TIMING:
                result = branch(body,sample,when,section!="original",revised)
                row[section][when] = result
                if not revised and section!="colour":
                    old = previous["controls"]["A"][section][when]
                    assert result==old, "reference drift"
                store(tag,out)
                print(tag,name,section,when,flush=True)
                if laptop:
                    from local_cooling import cool
                    cool()
        del body
        row["U"] = retention(vd,tag,d,revised,dev,CODE,*U,load)
        row["motor"] = all(v["decision"]["passed"] for k in course for v in row[k].values())
        row["loss"] = revised and all(v["swap"]["prediction"] for k in ("fresh","colour")
                                       for v in row[k].values())
        row["passed"] = row["motor"] and row["U"]["passed"] and row["loss"]
        store(tag,out)
    out["ended"] = int(time.time())
    store(tag,out)


@torch.inference_mode()
def smoke(dev):
    # The weights are intentionally random. This checks the interface and
    # the null intervention on a practice scene, never a reserved task.
    torch.manual_seed(99987)
    def blank(tag, target, root):
        return build(tag)(tag[0]).to(target).eval()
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


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags",nargs="*")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--laptop",action="store_true")
    opt = parser.parse_args()
    setup(opt.device)
    if opt.smoke:
        smoke(opt.device)
    if opt.tags:
        vd=referee()
        for name in opt.tags:
            evaluate(vd,name,opt.device,laptop=opt.laptop)
