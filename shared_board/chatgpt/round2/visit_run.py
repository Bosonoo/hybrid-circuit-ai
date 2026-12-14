"""B1c. One agent at a time. No score is available during either visit."""
from pathlib import Path
import argparse
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_model import Desk,NAMES,identity,WORK,Continuous
from project import Spoken
from lessons import load_json,save_json
from visit_cases import generate,seal,LENS,PAIRS
from contact_panel import Hidden
from paper import step,Paper
from train import setup,clock
from silent_night import unchanged

ROOT = WORK/"visits"
PACKAGE = WORK/"preview"/"B1"
CHECKS = [
    "3b6506b0e0e48dec89e52b8322287a40",
    "a30793c82cc8ee203842086219cc1cab",
    "9084d633f4169a85e470616ba13228bc",
]


def prepare():
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    pool = set()
    with Hidden() as panel:
        for seed in (1,2,3):
            cases = generate(d,c,seed)
            assert seal(cases)==CHECKS[seed-1]
            for case in cases[:PAIRS]:
                name = case["texts"][0].split()[-1]
                assert name not in pool
                pool.add(name)
                for key in ("before","after"):
                    frame = case[key]
                    panel.set_up(frame["xy"],frame["styles"])
                    for j,p in enumerate(frame["xy"]):
                        panel.press(p)
                        assert panel.release(p)==j
            for when,target,part in (("evening","before",slice(7)),("morning","after",slice(7,None))):
                batch = [dict(screen=r[target],texts=r["texts"][part]) for r in cases]
                if when=="morning":
                    assert batch[:PAIRS]==batch[PAIRS:]
                save_json(ROOT/f"{seed}_{when}.json",batch)
            save_json(ROOT/f"{seed}_key.json",cases)
            print(seed,seal(cases),"verified")
    print("Actual withdrawn controls checked. All morning pairs identical.")


class Visit:
    def __init__(self,device,screen,panel):
        self.device = device
        self.pos = torch.tensor([screen["hand"]],dtype=torch.float32)
        self.panel = panel
        data = panel.set_up(screen["xy"],screen["styles"])
        self.display = torch.tensor(data).float().reshape(1,-1,3)/255.
        self.paper = None
        self.down = False
        self.records = []

    def hear(self,text,idx):
        if idx==4:
            self.paper = Paper(self.pos)
        frame = None if idx<3 else self.display if idx==3 or idx>=7 else self.paper.frame
        words,end = self.device.hear(text,frame)
        record = dict(reply=words,end=end,start=self.pos[0].tolist(),initial_contact=self.down)
        trail,choices = [],[]
        for _ in range(LENS[idx]):
            move,v,press,self.device.state = self.device.network.advance(self.pos,self.device.state,frame)
            xy = step(self.pos,move,v)
            down = bool(press.item()>0)
            action = bool(move.item()>0)
            if self.paper is not None:
                self.paper.add(self.pos,xy,press>0)
            if frame is self.display and down!=self.down:
                if down:
                    self.panel.press(xy[0].tolist())
                else:
                    chosen = self.panel.release(xy[0].tolist())
                    if chosen is not None:
                        choices.append(int(chosen))
            self.pos,self.down = xy,down
            trail.append([*xy[0].tolist(),int(action),int(down)])
        record.update(points=trail,clicked=choices)
        if idx==4:
            record["future"] = bool((self.device.state.program[:,LENS[idx]:,4]>0).any())
        self.records.append(record)


def vector(name,i):
    return ROOT/f"{name}_{i}_slow.pt"


def keep(name,i,net,c):
    # Private storage shares fixed tensors with the main package. A
    # separate fingerprint commits to the entire reconstructed network.
    fn = vector(name,i)
    item = {"slow":net.slow.detach().clone(),"identity":identity(net,c)}
    if not fn.exists():
        with fn.open("xb") as handle:
            torch.save(item,handle)
    actual = torch.load(fn,weights_only=True,map_location="cpu")
    assert set(actual)==set(item) and actual["identity"]==item["identity"]
    assert torch.equal(actual["slow"],item["slow"])
    return item["identity"]


def get(name,i,net,c):
    actual = torch.load(vector(name,i),weights_only=True,map_location="cpu")
    assert set(actual)=={"identity","slow"} and actual["slow"].isfinite().all()
    net.slow.copy_(actual["slow"])
    fingerprint = identity(net,c)
    assert fingerprint==actual["identity"]
    return fingerprint


@torch.inference_mode()
def run(name,when):
    assert name in NAMES
    stamp = clock()
    inputs = load_json(ROOT/f"{name[1]}_{when}.json")
    assert len(inputs)==2*PAIRS
    morning = when=="morning"
    if morning:
        assert inputs[:PAIRS]==inputs[PAIRS:]
    source = PACKAGE/f"{name}.pt"
    device = Desk.open(source)
    net,c = device.network.net,device.network.c
    base = device.id
    fixed = unchanged(net)
    original = net.slow.clone()
    rows = []
    with Hidden() as panel:
        for i,x in enumerate(inputs):
            if morning:
                device.id = get(name,i,net,c)
            else:
                net.slow.copy_(original)
                device.id = base
            device.new()
            assert isinstance(device.state,Continuous)
            assert not device.state.matrix.any() and not device.state.gram.any()
            assert not device.state.coactivity.any()
            session = Visit(device,x["screen"],panel)
            first = device.id
            for j,text in enumerate(x["texts"]):
                session.hear(text,j+7 if morning else j)
            if not morning:
                device.state,record = net.sleep(device.state)
                assert record["sums"]==12288 and not device.state.matrix.any()
                device.id = keep(name,i,net,c)
            else:
                assert identity(net,c)==first
            assert unchanged(net)==fixed
            rows.append(dict(initial=first,final=device.id,outputs=session.records))
            if (i+1)%10==0:
                print(clock(),name,when,i+1,flush=True)
    result = dict(name=name,started=stamp,ended=clock(),base=base,frozen=fixed,
                  when=when,prompts=seal(inputs),records=rows)
    save_json(ROOT/f"{name}_{when}_outputs.json",result,True)
    print(clock(),name,when,"complete")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("prepare","evening","morning"))
    ap.add_argument("names",nargs="*")
    args = ap.parse_args()
    setup("cpu")
    torch.set_num_threads(1)
    if args.stage=="prepare":
        assert not args.names
        prepare()
    else:
        for label in args.names:
            run(label,args.stage)
