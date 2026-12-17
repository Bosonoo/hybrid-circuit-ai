"""A full single-state visit in a toy owner window and a gesture simulator.

Resume is simulator-only. Use stateful replay from a saved live state.
No loaded physical level can ever touch the operating system.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

from actuator import ToolVision
import action_eval as ae
import assembly
import checkpoint as ck
import contract as io
import histories
from interleave import transform
from page import PaperState
import paper_window as w
import read_reply as rr
import release
import surface as ui

ORIGINS=(6760027,6850027)
RESUME=18
TOTAL=160


def write(folder,file,data):
    final=folder/(file+".pt")
    tmp=folder/(file+".part")
    if final.exists() or final.with_suffix(".sha256").exists():
        raise FileExistsError(final)
    with tmp.open("xb") as f:
        torch.save(data,f)
        f.flush()
        os.fsync(f.fileno())
    sig=release.digest(tmp.read_bytes())
    tmp.rename(final)
    with final.with_suffix(".sha256").open("x") as f:
        f.write(sig+"\n")
    return ck.reference(final)


def read(item,device):
    p=ck.locate(item)
    if release.digest(p.read_bytes())!=p.with_suffix(".sha256").read_text().strip():
        raise ValueError("Bad state digest")
    with torch.serialization.safe_globals([*ck.RECORDS,ToolVision,PaperState,w.Session,w.Screen]):
        return torch.load(p,weights_only=True,map_location=device)


def score(rows,gestures):
    table=rr.summarize(rows)
    hand=ae.summarize([z for h in gestures for z in h])
    n=table["n"]
    flags=np.array([[x["complete"] for x in r] for r in rows]+[
                      [x["ok"] for x in h] for h in gestures]).all(0)
    completed=int(flags.sum())
    failures=[h.get("first_failure") for col in gestures for h in col if not h["ok"]]
    first=[None]*n
    for index in range(n):
        for num,part in enumerate([*rows[:2],*gestures,rows[2]]):
            e=part[index]
            fail=e.get("failure") or e.get("first_failure")
            if fail:
                first[index]=[num,fail]
                break
    pairs=int((flags[:n//2]&flags[n//2:]).sum())
    return dict(complete=completed,n=n,pairs=pairs,language=table,hand=hand,
                failed_hand=len(failures),first=first,
                passed=bool(table["passed"] and hand["screen"] and completed>=.90*n))


def fp(item):
    return ck.locate(item).with_suffix(".sha256").read_text().strip()


@torch.no_grad()
def run(net,pad,d,checkpoint,folder,origin,arm="base",device="cuda",save=False):
    lesson=rr.conversation()
    n=len(lesson[0][0])
    rng=np.random.default_rng(origin+2079)
    order=np.stack([rng.permutation(8) for _ in range(n//2)])
    state=None
    loop=None
    action=None
    turns=[]
    gestures=[]
    for j,(inputs,expected) in enumerate(lesson):
        if j==2:
            for turn in range(8):
                task=histories.matched(origin+230003,order,turn,device)
                if action is None:
                    action=ae.Loop(net,task)
                before=ui.start(net,task,state)
                trace=action.run(task,before,128)
                state=io.detach(action.state,True)
                gestures.append(ae.analyse(task,trace,0))
            state=rr.effect(net,state,arm)
            if arm=="exchanged":
                expected=expected[n//2:]+expected[:n//2]
            if arm=="erased":
                expected=["I don't know."]*n
        screen=pad.image(inputs,origin+10000*j)
        if loop is None:
            loop=w.Loop(net,pad,screen)
        before=w.initial(net,screen,state)
        if j==2 and save:
            midway,prefix=loop.run(screen,before,RESUME)
            meta=dict(origin=origin,arm=arm,checkpoint=checkpoint,digest=fp(checkpoint),
                      stamp=d["stamp"],seed=net.core.seed,os_input=False,
                      ticks=2*TOTAL+8*128+RESUME,device=device,source=ck.source())
            marker=write(folder,"interrupted",dict(meta=meta,state=midway,screen=screen,
                        random=ck.rng(device),prefix=prefix))
            state,tape=loop.run(screen,midway,TOTAL-RESUME)
            expect=write(folder,"continuous",dict(marker=marker,meta=meta,state=state,
                          tape=tape,random=ck.rng(device)))
            ck.record(folder/"resume_index.json",dict(marker=marker,expected=expect,
                    at=meta["ticks"],held=int(midway.body.keys.sum()+midway.body.buttons.sum()),
                    reading=int(prefix[:,-1,2].sum())))
            h=torch.cat((prefix,tape),1)
        else:
            state,h=loop.run(screen,before,TOTAL)
        scores=rr.analyse(pad,h,inputs,expected)
        for i,r in enumerate(scores):
            r["x"],r["y"]=map(float,before.body.cursor[i].tolist())
        turns.append(scores)
    scores=score(turns,gestures)
    ck.record(folder/f"visit_{origin}_{arm}.json",dict(origin=origin,arm=arm,seed=net.core.seed,
            summary=scores,turns=turns,gestures=gestures,order=order.tolist()))
    a=scores["hand"]
    lang=scores["language"]["turns"][-1]
    print(origin,arm,"complete",scores["complete"],"pairs",scores["pairs"],
          "final read/typed/complete",lang["seen"],lang["typed"],lang["complete"],
          "hand lost",scores["failed_hand"],"early/stuck/wrong",a["early"],a["stuck"],a["wrong"],
          "pass",scores["passed"],flush=True)


@torch.no_grad()
def resume(folder,marker,device):
    state=read(marker,device)
    m=state["meta"]
    assert not m["os_input"] and device==m["device"] and m["digest"]==fp(m["checkpoint"])
    net,d=assembly.load(m["checkpoint"],device)
    assert m["stamp"]==d["stamp"]
    for src in ("page","paper_window","rail_core","visit_full","core","sensor","contract"):
        assert m["source"][src+".py"]==ck.source()[src+".py"]
    pad=w.Pad(device)
    screen=state["screen"]
    loop=w.Loop(net,pad,screen)
    random=transform_random(state["random"])
    ck.restore(random,device)
    after,observed=loop.run(screen,state["state"],TOTAL-RESUME)
    final=ck.rng(device)
    # Only open the answer tape after producing every remaining event.
    ref=read(ck.reference(ck.locate(marker).with_name("continuous.pt")),device)
    assert ref["marker"]==marker
    data=ref["tape"]
    discrete=[i for i,k in enumerate(w.FIELDS) if k not in ("alignment","peak")]
    gap=ck.differences(observed,data)
    out=dict(ticks=TOTAL-RESUME,histories=len(observed),first_ten=ck.differences(observed[:,:10],data[:,:10]),
             events_exact=torch.equal(observed[:,:,discrete],data[:,:,discrete]),tape_gap=gap,
             state_gap=ck.differences(after,ref["state"]),rng=ck.differences(final,transform_random(ref["random"])))
    out["passed"]=bool(out["events_exact"] and max(out["tape_gap"],out["state_gap"],out["rng"])<=1.e-6)
    ck.record(folder/"replay.json",out)
    print(out,flush=True)
    assert out["passed"]


def transform_random(r):
    return {k:(v.cpu() if torch.is_tensor(v) else v) for k,v in r.items()}


def main(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.resume:
        resume(folder,ck.reference(ck.locate(a.resume)),a.device)
        return
    net,d=assembly.load(a.checkpoint,a.device)
    pad=w.Pad(a.device)
    pt=ck.reference(ck.locate(a.checkpoint))
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=pt,arm=a.arm,sources=ck.source(),
                   os_input=False,device=a.device,origins=a.origins,save=a.save))
    for j,o in enumerate(a.origins):
        run(net,pad,d,pt,folder,o,a.arm,a.device,a.save and j==0)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint")
    g.add_argument("--resume")
    p.add_argument("--name",required=True)
    p.add_argument("--origins",nargs="+",type=int,default=ORIGINS)
    p.add_argument("--device",default="cuda")
    p.add_argument("--save",action="store_true")
    p.add_argument("--arm",choices=("base","exchanged","erased"),default="base")
    main(p.parse_args())
