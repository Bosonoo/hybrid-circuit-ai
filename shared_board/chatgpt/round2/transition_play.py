"""YC. Determine whether the individual transitions have been learned."""
from pathlib import Path
import sys
import json
import hashlib
import argparse
from collections import Counter
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,save_json,load_json,words
from orientation import (walk,GROUPS,N,QUIET,NAMES,reference,symbols,load,LayoutStream,
                         Spoken,ANSWER,COLOURS,FAMILIAR,state,digest,clock,setup)
from route_panels import RESERVE

SALT = 192248
ACTIONS = ((),(0,),(1,),(2,),(3,),(4,),(1,0),(0,1))
LABELS = ("start","step","turn","wait","turn-step","step-turn","twoT-S","twoS-T")


def world(seed,kind):
    assert kind in "DWL"
    rng = np.random.default_rng([SALT,seed])
    pick = lambda items:items[int(rng.integers(len(items)))]
    rows,want,positions = [],[],[]
    proof = {}
    for g in range(GROUPS):
        enter = pick(FAMILIAR.opening)
        wait = pick(FAMILIAR.wait)
        reverse = pick(FAMILIAR.reverse)
        additional = rng.integers(0,5,size=32).tolist()
        tail = [pick(FAMILIAR.actions()[i]) for i in additional]
        if kind!="L":
            additional,tail = [],[]
        q = pick(FAMILIAR.question)
        after = pick(FAMILIAR.walk)
        both = []
        for book in (FAMILIAR,RESERVE):
            k = pick(range(len(book.combine)))
            forms = [pick(x) for x in book.actions()[:3]]+[x[k] for x in book.actions()[3:]]
            assert Counter(words(forms[3]))==Counter(words(forms[4]))
            both.append(forms)
        use = both[kind=="W"]
        assert all(a!=b for a,b in zip(*both))
        where = rng.uniform(8,120,size=2).tolist()
        actions = [[use[i] for i in ops]+[after]*j+[q] for ops in ACTIONS for j in (0,1)]
        details = []
        for k in rng.permutation(6).tolist():
            at = k//2
            start = [1 if k%2 else 2]+additional
            opening = [enter.format(v=COLOURS[at]),reverse if k%2 else wait]+tail
            answers = []
            for seq in ACTIONS:
                raw = start+list(seq)
                loc,direction = reference(at,raw)
                pos,face = state(np.array([at]),np.array([raw]))
                assert (pos[0,-1],face[0])==(loc,direction)
                answers += [loc,(loc+direction)%3]
            rows.append((opening,actions))
            want.append(answers)
            positions.append(where)
            details.append(dict(colour=at,actions=start))
        if g==0:
            proof = dict(first=rows[:6],truth=want[:6],initial=details)
    truth = np.array(want,dtype=np.int64).reshape(GROUPS,6,8,2)
    assert np.all(truth[:,:,:,0]!=truth[:,:,:,1])
    assert np.array_equal(truth[:,:,4:6],truth[:,:,6:])
    assert np.all((truth[:,:,4]!=truth[:,:,5]))
    assert np.all(np.sort(3*truth[:,:,:,0]+truth[:,:,:,1],axis=1)==np.array([1,2,3,5,6,7])[None,:,None])
    assert all(len(set(map(tuple,u.reshape(6,-1))))==6 for u in truth)
    assert all(len(r)==(34 if kind=="L" else 2) for r,_ in rows)
    content = json.dumps([rows,positions,want],sort_keys=True)
    key = hashlib.blake2b(content.encode(),digest_size=16).hexdigest()
    return rows,np.array(positions,np.float32),truth.reshape(N,8,2),key,proof

def play(agent,seed,kind):
    rows,hand,_,key,proof = world(seed,kind)
    at = torch.as_tensor(hand,device=agent.device)
    start = agent.net.start(N)
    st,pos,_,_,before = walk(agent,zip(*(r[0] for r in rows),strict=True),start,at)
    saved = tuple(t.clone() for t in (*st,pos))
    trials = []
    for i in range(16):
        _,_,answers,ended,info = walk(agent,zip(*(r[1][i] for r in rows),strict=True),st,pos)
        outcome = np.full(N,3)
        for j,text in enumerate(ANSWER):
            outcome[(answers==text)&ended] = j
        info.update(said=symbols(outcome),end=symbols(ended),first=answers[:6].tolist())
        trials.append(info)
        assert all(torch.equal(a,b) for a,b in zip(saved,(*st,pos),strict=True))
    return dict(inputs=key,example=proof,before=before,branches=trials)


@torch.inference_mode()
def run(name,d,source,device):
    assert name in NAMES and source in ("Y1","Y1R")
    c = Spoken(d)
    net,m = load(name,c,device,source)
    assert digest(net.state_dict())==m["model_hash"]
    assert hasattr(net.think,"product")==(source=="Y1R")
    if source=="Y1R":
        assert not net.think.off
    agent = LayoutStream(net,c)
    r = dict(name=name,meta=m,source=source,started=clock(),quiet=QUIET,salt=SALT)
    for k in "DWL":
        r[k] = play(agent,int(name[1]),k)
        print(clock(),source,name,k,"ready",flush=True)
    assert digest(net.state_dict())==m["model_hash"]
    r["ended"] = clock()
    save_json(WORK/f"YC_{source}_{name}_result.json",r,compact=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+")
    p.add_argument("--source",choices=("Y1","Y1R"),default="Y1")
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    for name in args.names:
        run(name,d,args.source,args.device)
