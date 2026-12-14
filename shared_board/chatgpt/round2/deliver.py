"""K1. Export one vocabulary and one set of weights. Compare against full research inference."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from companion import load,Session,Spoken
from lessons import WORK,load_json,save_json
from train import setup,clock
from local_model import Device,FOLDER,FORMAT,fingerprint
from board_view import Board
from paper import Paper,step
from project_test import stories
from refer_panels import coin
from assemble import digest


def package(name,net,c,prefix,meta):
    directory = FOLDER/prefix
    directory.mkdir(parents=True,exist_ok=True)
    file = directory/(name+".pt")
    identity = fingerprint(net,c)
    if file.exists():
        if Device.open(file).id!=identity:
            raise ValueError("A different model exists in this preview location.")
        return file
    assert digest(net.state_dict())==meta["model_hash"]
    obj = dict(format=FORMAT,name=name,model=net.state_dict(),lex=c.lex,inp=c.inp,fingerprint=identity)
    tmp = file.with_suffix(".part")
    torch.save(obj,tmp)
    assert Device.open(tmp).id==identity
    tmp.replace(file)
    return file


def same(a,b):
    assert a._fields==b._fields
    assert all(torch.equal(x,y) for x,y in zip(a,b))


@torch.inference_mode()
def compare(name,d,p,prefix,loader=load,reference=Session):
    start = clock()
    c = Spoken(d)
    net,meta = loader(name,c,"cpu",prefix)
    master = reference(net,c)
    file = package(name,net,c,prefix,meta)
    device = Device.open(file)
    # Every starting weight, including buffers, is checked separately.
    check = device.network.net.state_dict()
    assert check.keys()==net.state_dict().keys()
    assert all(torch.equal(v,check[k]) for k,v in net.state_dict().items())
    state = net.start(1)
    same(state,device.state)
    seed = int(name[1])
    src = np.random.default_rng([5127,seed])
    v = coin(src).capitalize()
    assert v.lower() not in c.inp and v.lower() not in d["novel"]
    scene = stories("C",seed,p,371555)[1][0]
    prompts = [f"My dog is called {v}."]+scene
    before = device.state
    try:
        device.hear("one "*17)
        raise AssertionError("Too-long input accepted")
    except ValueError:
        pass
    same(before,device.state)
    pos = torch.tensor(src.uniform(0.,127.,(1,2)),dtype=torch.float32)
    paper = Paper(pos)
    screens = [Board(device)]
    screens[0].pos = pos.clone()
    n = 0

    def message(state,q):
        turn,_ = master.observe([q],state,paper.frame)
        answer,aux = master.generate(turn)
        for board in screens:
            assert torch.equal(paper.frame,board.image())
            assert (answer[0],aux["finished"][0])==board.hear(q)
            same(turn.state,board.device.state)
        return turn.state

    for j,q in enumerate(prompts):
        state = message(state,q)
        n += 1
        if j==4:
            continued = Device.open(file)
            continued.restore(device.snapshot())
            same(device.state,continued.state)
            screens.append(Board(continued))
            screens[-1].pos = pos.clone()
    assert len(screens)==2
    contacts = 0
    for _ in range(1424):
        m,v,pen,state = master.advance(pos,state,paper.frame)
        next_pos = step(pos,m,v)
        paper.add(pos,next_pos,pen>0)
        contacts += int(pen.item()>0)
        for board in screens:
            board.advance()
            assert torch.equal(next_pos,board.pos) and (pen.item()>0)==board.contact
            assert torch.equal(paper.frame,board.image())
            same(state,board.device.state)
        pos = next_pos
    last = "What is my dog called?"
    state = message(state,last)
    assert all(digest(state._asdict())==digest(x.device.state._asdict()) for x in screens)
    row = dict(name=name,source=prefix,model=meta["model_hash"],bundle=device.id,
               started=start,ended=clock(),messages=n+1,ticks=1424,bytes=file.stat().st_size,
               words=len(c.lex),inputs=len(c.inp),weights=len(check),contact_ticks=contacts,
               panel=hashlib.sha256("\n".join(prompts+[last]).encode()).hexdigest(),
               exact=True,resume=True,rejected_long=True)
    save_json(WORK/f"K1_{name}_result.json",row)
    print(clock(),prefix,name,"model, replies, state, movement, pixels and resume checked",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",default="I1R")
    args = ap.parse_args()
    setup("cpu")
    torch.set_num_threads(1)
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    for name in args.names:
        compare(name,d,p,args.prefix)
