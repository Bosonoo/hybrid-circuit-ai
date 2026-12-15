"""K2. Observe uninterrupted episodes and replay their actions in a withdrawn local app."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
import sys
import argparse

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from project import Spoken
from train import clock
from paper import step
from tap_model import Stream,load,Circuit,MouseStream
from tap_fit import settings
from tap_panels import N,SETS,ACTION,PAUSE,TICKS,SALT,build,validate
from tap_mark import serialize,decode,score,controls


def images(rows,dev):
    if rows.world is None:
        point = torch.full((2*N,2),64.,device=dev)
        return point,None
    point = torch.as_tensor(rows.world.screen.start,device=dev)
    frame = torch.as_tensor(rows.world.pixels,device=dev).float().reshape(2*N,-1,3)/255.
    return point,frame


def run(agent,lines,state,hand,frame,ticks):
    turn,eye = agent.observe(lines,state,frame=frame)
    said,status = agent.generate(turn)
    state = turn.state
    paths,actions = [],[]
    for _ in range(ticks):
        m,v,p,state,keys = agent.net.event(state,hand,eye,agent.motor_fixed,agent.visual)
        hand = step(hand,m,v)
        paths.append(torch.cat((hand,(m>0)[:,None],(p>0)[:,None]),1))
        actions.append(keys.argmax(1))
    return (state,hand,torch.stack(paths,1).cpu().numpy(),
            torch.stack(actions,1).cpu().numpy(),said,status["finished"])


def paired(x):
    return np.arange(len(x))^1


def observe(agent,kind,rows):
    start,frame = images(rows,agent.device)
    hand = start
    state = agent.net.start(2*N)
    opening,paths,replies,complete = [],[],[],[]
    for j,line in enumerate(rows.lines[:-1]):
        display = frame if j>=3 else None
        ticks = PAUSE if j<3 else TICKS
        state,hand,path,taps,said,end = run(agent,line,state,hand,display,ticks)
        opening.append(taps)
        paths.append(path)
        replies.append(said)
        complete.append(end)
    earlier = np.concatenate(opening,axis=1)
    precontact = np.concatenate(paths[:3],axis=1)[:,:,3].any(1)
    results = dict(inputs=rows.fingerprint,targets=rows.values,old=rows.previous,
                   precontact=int(precontact.sum()),opening=serialize(earlier),
                   opening_ticks=earlier.shape[1],prefix=replies,done=complete)
    example = dict(lines=[row[0] for row in rows.lines],goal=rows.values[0])
    decisions = ["live","exchange","empty","disconnect"] if kind=="D" else ["live"]
    for reason in decisions:
        initial = state
        if reason=="exchange":
            take = torch.arange(2*N,device=hand.device)^1
            initial = state._replace(matrix=state.matrix[take])
        if reason=="empty":
            initial = state._replace(matrix=torch.zeros_like(state.matrix))
        agent.net.disconnect = reason=="disconnect"
        try:
            _,_,path,taps,said,stop = run(agent,rows.lines[-1],initial,hand,frame,TICKS)
        finally:
            agent.net.disconnect = False
        record = dict(keys=serialize(taps),said=said,ended=stop,move=int(path[:,:,2].any(1).sum()),
                      contact=int(path[:,:,3].any(1).sum()))
        if kind in ACTION:
            record["marks"] = score(earlier,taps,rows.values)[0]
            if reason=="exchange":
                record["donor"] = score(earlier,taps,np.asarray(rows.values)[paired(rows.values)])[0]
        if kind=="M":
            record["field"] = controls(rows,paths[-1],path,np.concatenate(opening[:3],axis=1),
                                       opening[-1],taps,precontact)
            example.update(click=paths[-1][0].round(4).tolist(),typing=path[0].round(4).tolist(),
                           centres=rows.world.screen.xy[0].tolist(),hue=int(rows.world.hue[0]))
        results[reason] = record
    return results,example


def identity(agent,net,book):
    # Compare all fields with an independent copy of the starting model.
    # Use the same words, hand, display, movement and timing throughout.
    older = MouseStream(net,agent.c)
    i = np.r_[0:8,N:N+8]
    n = len(i)
    start,frame = images(book,agent.device)
    a,b = net.start(n),agent.net.start(n)
    hand = start[i]
    def equal(x,y):
        return all(torch.equal(t,u) for t,u in zip(x,y,strict=True))
    checked,ticks = equal(a,b.body),0
    for j,line in enumerate(book.lines):
        messages = [line[k] for k in i]
        view = frame[i] if j>=3 else None
        t,e = older.observe(messages,a,frame=view)
        u,g = agent.observe(messages,b,frame=view)
        checked &= equal(e,g) and equal(t[:2],u[:2]) and equal(t[3:],u[3:])
        earlier,end = older.generate(t)
        latest,stop = agent.generate(u)
        checked &= (latest==earlier and end==stop)
        a,b = t.state,u.state
        checked &= equal(a,b.body)
        for _ in range(TICKS if j>=3 else PAUSE):
            m,v,d,a = net.event(a,hand,e,older.motor_fixed,older.visual)
            x,y,z,b,_ = agent.net.event(b,hand,g,agent.motor_fixed,agent.visual)
            checked &= equal((m,v,d),(x,y,z)) and equal(a,b.body)
            hand = step(hand,m,v)
            ticks += 1
    return dict(n=n,ticks=ticks,exact=bool(checked))


def parent(name,source,c,device,net,meta):
    from assemble import digest
    item = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    assert item["meta"]["name"]==name
    assert digest(item["model"])==item["meta"]["model_hash"]
    assert digest(net.state_dict())==meta["model_hash"]
    assert all(torch.equal(v,net.state_dict()[k].cpu()) for k,v in item["model"].items())
    old = Circuit(name[0],c,int(name[1]))
    old.load_state_dict(item["model"])
    return old.to(device).eval(),item["meta"]["model_hash"]


@torch.inference_mode()
def evaluate(name,d,p,device,prefix="K2",source="J2",salt=SALT,make=build):
    c = Spoken(d)
    net,meta = load(name,c,device,prefix)
    baseline,stamp = parent(name,source,c,device,net,meta)
    agent = Stream(net,c)
    record = dict(started=clock(),name=name,source=source,meta=meta,
                  original=stamp[:24],salt=salt)
    examples = {}
    for kind in SETS:
        rows = make(d,p,c,int(name[1]),kind,salt)
        if kind=="M":
            record["I"] = identity(agent,baseline,rows)
        record[kind],examples[kind] = observe(agent,kind,rows)
        print(clock(),prefix,name,kind,"completed",flush=True)
    record["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_tap_result.json",record,compact=True)
    save_json(WORK/f"{prefix}_{name}_tap_examples.json",examples,compact=True)


def checks(d,p):
    c = Spoken(d)
    validate(d,p,c)
    rows = build(d,p,c,1,"M")
    from lessons import CODES
    goal = rows.world.screen.goals(rows.world.hue)
    click = np.zeros((2*N,TICKS,4))
    click[:,:,:2] = goal[:,None]
    click[:,22:26,3] = 1.
    writing = click.copy()
    writing[:,:,3] = 0.
    earlier = np.zeros((2*N,PAUSE*3),np.int64)
    before = np.zeros((2*N,TICKS),np.int64)
    prior = np.zeros(2*N,bool)
    taps = np.zeros_like(before)
    for i,x in enumerate(rows.values):
        taps[i,1:2*len(x)+1:2] = [CODES[k] for k in x]
    assert np.array_equal(decode(serialize(taps)),taps)
    assert score(earlier,taps,rows.values)[0]["pairs"]==N
    assert controls(rows,click,writing,earlier,before,taps,prior)["pairs"]==N
    click[0,22,0] += 1.501
    before[1,-1] = 4
    writing[2,2,3] = 1.
    taps[3,1] = CODES[rows.values[3][0].lower()]
    taps[4,-1] = CODES["Z"]
    earlier[5,39] = 2
    prior[6] = True
    click[7,25,3] = 0.
    click[7,26,3] = 1.
    taps[N+8,3] = 0
    writing[9,:,2] = 1.
    fail = controls(rows,click,writing,earlier,before,taps,prior)
    from tap_report import field,grade,QUIET
    z = {k:dict(changed=N,kept=N,pairs=N) for k in ("D","W","L","R","donor")}
    z.update({k:dict(changed=0,kept=0,pairs=0) for k in ("exchange","empty","disconnect")})
    z.update({k:2*N for k in QUIET})
    z["field"] = dict(whole=2*N,pairs=N,premature=3)
    assert all(grade(z,True).values())
    z["D"]["pairs"] = 153
    z["field"]["premature"] = 4
    z["chat"] = 380
    assert all(not grade(z,False)[x] for x in ("D","I","local","A","M","Q"))
    assert field(fail,np.concatenate((earlier,before),axis=1),taps,rows.values,1)==fail
    assert fail["pairs"]==N-9 and fail["whole"]==2*N-9
    assert fail["premature"]==2 and fail["later_move"]==1 and fail["later_press"]==1
    assert score(earlier,taps,rows.values)[0]["pairs"]==N-4
    x = ["Gooose","Billie"]*N
    taps.fill(0)
    for i,s in enumerate(x):
        taps[i,:len(s)] = [CODES[k] for k in s]
    earlier.fill(0)
    assert score(earlier,taps,x)[0]["pairs"]==N
    taps[0,1] = 0
    taps[1,3] = 0
    assert score(earlier,taps,x)[0]["double_wrong"]==2
    print("Case, omission, repeated letters, accidental keys, extra contacts, Tk fields checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--prefix",default="K2")
    ap.add_argument("--source",default="J2")
    a = ap.parse_args()
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    settings(a.device)
    if a.names==["check"]:
        checks(d,p)
    else:
        for name in a.names:
            assert name in [arm+s for arm in "CG" for s in "123"]
            evaluate(name,d,p,a.device,a.prefix,a.source)
