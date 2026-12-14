"""Score D1 endpoints with CH3's grader and the existing speech and pointing test panels."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import assess
import world
import ch3world
from lessons import Codec, WORK, load_json, save_json
from scenes import SINGLE, scene, mask
from studio import load_studio, StudioStream
from steady_test import FRESH
from train import setup, clock


def earlier(agent,seed,d,p,examples):
    # Reuse exactly the same screen and prompt streams as the primary revised J1.
    row = {}
    view_rng = np.random.default_rng(810151 + seed)
    sc = scene(view_rng, world.N, True)
    want = view_rng.integers(3,size=world.N)
    q = [SINGLE[0]] * world.N
    h = hashlib.blake2b(digest_size=12)
    world.input_hash(h,sc,want,q)
    row["single_checksum"] = h.hexdigest()
    frame = sc.raster(mask(want,np.ones(world.N,int)),agent.device)
    turn,eye = agent.observe(q,frame=frame)
    agent.generate(turn)
    start, goal = (torch.tensor(x,device=agent.device) for x in (sc.start,sc.goals(want)))
    _,_,di,go = world.run_motion(agent,eye,turn.state,start,goal,120)
    row["single"] = world.grade(di,go)[0]
    ordinary = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    world.discrete(agent,seed,ordinary,row,examples,FRESH)
    return row


def still(agent,seed,p):
    prompts = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
    rng = np.random.default_rng([8625,seed])
    n = 384
    q = world.chat_lines(rng,prompts,n)
    turn,_ = agent.observe(q)
    agent.generate(turn)
    st = turn.state
    pos = torch.tensor(rng.uniform(1.,126.,size=(n,2)),device=agent.device,dtype=torch.float32)
    pen, moved = [torch.zeros(n,device=agent.device,dtype=torch.bool) for _ in range(2)]
    for _ in range(150):
        m,v,z,st = agent.advance(pos,st)
        moved = moved | (m>0)
        pen = pen | (z>0)
        pos = (pos+(m>0)[:,None]*world.clip_speed(v)).clamp(1.,126.)
    return dict(n=n,up=int((~pen).sum()),still=int((~moved).sum()))


@torch.inference_mode()
def score(name,d,p,stage,device,h=None,prefix="D1",loader=load_studio,stream_cls=StudioStream,
          templates=ch3world.RESERVED,bench_seed=7):
    key = f"{prefix}_{name}_{stage}"
    seed = int(name[1])
    c = Codec(d)
    net,meta = loader(name,c,device,prefix=prefix)
    agent = stream_cls(net,c)
    row = dict(name=name,stage=stage,started=clock(),meta=meta)
    print(clock(),key,flush=True)
    examples = {}
    if stage=="language":
        assert device=="cpu"
        row["speech"] = world.speech(agent,p,d,seed,examples)
    elif stage=="retention":
        row["earlier"] = earlier(agent,seed,d,p,examples)
        row["quiet"] = still(agent,seed,p)
    else:
        row["bench"] = ch3world.bench(h,agent,examples,templates=templates,seed=bench_seed)
        for wrong in (False,True):
            label = "changed" if wrong else "words"
            row[label] = ch3world.fixed(h,agent,seed,wrong,templates=templates)
            print(clock(),key,label,flush=True)
    row["ended"] = clock()
    save_json(WORK/f"{key}_examples.json",examples)
    save_json(WORK/f"{key}_result.json",row)
    print(clock(),key,"finished",flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",choices=("bench","language","retention"),default="bench")
    ap.add_argument("--device",default="cpu")
    args = ap.parse_args()
    setup(args.device)
    h = ch3world.referee() if args.stage=="bench" else None
    d,p = [load_json(WORK/f"{f}.json") for f in ("practice","panels")]
    for name in args.runs:
        score(name,d,p,args.stage,args.device,h)


if __name__=="__main__":
    main()
