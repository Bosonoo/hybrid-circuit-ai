"""YX. Same point, different way round. A behavioural test of all six possibilities."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from project import Spoken
from train import clock,setup
from route_book import FAMILIAR,state,COLOURS,ANSWER,OK
from alias_test import speak,QUIET
from spatial_model import load,LayoutStream
from assemble import digest

NAMES = tuple(a+s for s in "123" for a in "CG")
GROUPS = 64
N = GROUPS*6
MODES = ("S","V","M")
SALTS = (972513,975511)
EXTRA = ((),(0,),(3,),(1,0),(4,))


def reference(start,actions):
    """Compute positions without calling the original vectorised rule."""
    spot,forward = int(start),True
    for cmd in actions:
        for atom in ((0,),(1,),(),(1,0),(0,1))[cmd]:
            if atom:
                forward = not forward
            else:
                spot = (spot+(1 if forward else -1))%3
    return spot,1 if forward else -1


def conversation(seed,salt):
    rng = np.random.default_rng([salt,seed])
    pick = lambda a:a[int(rng.integers(len(a)))]
    table = FAMILIAR.actions()
    rows,want,proof,starts,directions = [],[],[],[],[]
    seen = set()
    for g in range(GROUPS):
        at = int(rng.integers(3))
        head = pick(FAMILIAR.opening).format(v=COLOURS[at])
        common = rng.integers(5,size=32).tolist()
        opts = {}
        while len(opts)<6:
            seq = rng.integers(5,size=16).tolist()+common
            point,sign = reference(at,seq)
            if tuple(seq) in seen or (point,sign) in opts:
                continue
            seen.add(tuple(seq))
            opts[point,sign] = seq
        # Choose each slot's wording independently of the history.
        forms = [[pick(q) for q in table] for _ in range(48)]
        question = pick(FAMILIAR.question)
        single = pick(table[0])
        idx = int(rng.integers(len(table[3])))
        tests = [[],[single],[table[3][idx]],[pick(table[1]),single],[table[4][idx]]]
        tests = [u+[question] for u in tests]
        where = rng.uniform(9,119,size=2).tolist()
        group = []
        for i in rng.permutation(3):
            for d in rng.permutation([1,-1]):
                seq = opts[i,d]
                messages = [head]+[forms[k][v] for k,v in enumerate(seq)]
                answers = [reference(at,seq+list(branch))[0] for branch in EXTRA]
                assert answers==[i,(i+d)%3,(i-d)%3,(i-d)%3,(i+d)%3]
                rows.append((messages,tests))
                want.append(answers)
                group.append(seq)
                starts.append(where)
                directions.append(d)
        assert len({tuple(t[0][-32:]) for t in rows[-6:]})==1
        z,s = state(np.full(6,at),np.asarray(group))
        assert s.tolist()==directions[-6:] and z[:,-1].tolist()==[q[0] for q in want[-6:]]
        if not g:
            proof = dict(first=rows[-6:],start=at,direction=s.tolist(),commands=group,goals=want[-6:])
    target = np.asarray(want,dtype=np.int64)
    other = np.arange(N)^1
    assert np.array_equal(target[:,0],target[other,0])
    assert (target[:,1:]!=target[other,1:]).all()
    assert all(len(set(map(tuple,u)))==6 for u in target.reshape(-1,6,5))
    code = hashlib.blake2b(json.dumps([rows,starts,want],sort_keys=True).encode(),digest_size=16)
    return rows,np.asarray(starts,np.float32),target,code.hexdigest(),proof


def replacement(st,mode,idx):
    assert mode in MODES
    if mode=="S":
        return st
    assert all(x.ndim>=1 and x.shape[0]==len(idx) for x in st)
    return type(st)(*[x[idx] if ((key=="voltage")==(mode=="V")) else x
                      for key,x in zip(st._fields,st,strict=True)])


def symbols(v):
    return "".join(str(int(x)) for x in v)


def walk(agent,seq,st,pos):
    moving = torch.zeros((len(pos),2),device=pos.device,dtype=torch.bool)
    acknowledged = 0
    for i,line in enumerate(seq):
        st,pos,answer,ended,trace = speak(agent,list(line),st,pos)
        moving |= (trace[:,:,2:]>0).any(1)
        acknowledged += int(((answer==OK)&ended).sum())
    return st,pos,answer,ended,dict(ack=acknowledged,movement=symbols(moving[:,0].tolist()),
                                    ink=symbols(moving[:,1].tolist()),turns=i+1)


def play(agent,seed,salt):
    rows,start,want,h,proof = conversation(seed,salt)
    hand = torch.as_tensor(start,device=agent.device)
    before = agent.net.start(N)
    st,pos,_,_,intro = walk(agent,zip(*(t[0] for t in rows),strict=True),before,hand)
    del before
    saved = tuple(x.clone() for x in st)+(pos.clone(),)
    idx = torch.arange(N,device=hand.device)^1
    z = dict(want=list(map(symbols,want.T)),inputs=h,before=intro)
    for mode in MODES:
        at = replacement(st,mode,idx)
        assert all(torch.equal(x,y) for x,y in zip(st,replacement(at,mode,idx),strict=True))
        original = tuple(x.clone() for x in at)
        z[mode] = []
        for j in range(5):
            lines = zip(*(r[1][j] for r in rows),strict=True)
            _,_,answer,end,info = walk(agent,lines,at,pos)
            outcome = np.full(N,3)
            for q,label in enumerate(ANSWER):
                outcome[(answer==label)&end] = q
            info.update(choice=symbols(outcome),ended=symbols(end),
                        first=answer[:6].tolist())
            z[mode].append(info)
            assert all(torch.equal(x,y) for x,y in zip(at,original,strict=True))
            assert torch.equal(pos,saved[-1])
        del original,at
    assert all(torch.equal(x,y) for x,y in zip((*st,pos),saved,strict=True))
    return z,proof


@torch.inference_mode()
def evaluate(name,d,source,device,loader=load):
    assert name in NAMES and source in ("Y1","Y1R")
    c = Spoken(d)
    net,meta = loader(name,c,device,source)
    assert meta["model_hash"]==digest(net.state_dict())
    agent = LayoutStream(net,c)
    for j,salt in enumerate(SALTS[:1+(source=="Y1R")]):
        record = dict(started=clock(),name=name,meta=meta,source=source,salt=salt,quiet=QUIET)
        z,ex = play(agent,int(name[1]),salt)
        record.update(payload=z,example=ex,ended=clock())
        assert meta["model_hash"]==digest(net.state_dict())
        save_json(WORK/f"YX_{source}_{name}_{j}_result.json",record)
        print(clock(),source,name,salt,"done",flush=True)


def fixtures(d,device):
    from spatial_model import Spatial
    c = Spoken(d)
    known = set()
    for s in (1,2,3):
        for salt in SALTS:
            rows,start,want,h,proof = conversation(s,salt)
            assert h not in known and start.shape==(N,2)
            known.add(h)
            assert all((np.bincount(x)==128).all() for x in want.T)
            assert len(set(tuple(q[0]) for q in rows))==N
            print("Verified group order",s,salt,h)
    with torch.inference_mode():
        for arm in "CG":
            net = Spatial(arm,c,1).to(device).eval()
            st = net.start(6)
            varied = type(st)(*[torch.arange(6,device=device).reshape(6,*([1]*(t.ndim-1))).expand_as(t)
                                 for t in st])
            for mode in MODES:
                swap = torch.arange(6,device=device)^1
                op = replacement(varied,mode,swap)
                assert len(op)>2
                for k,(x,y) in enumerate(zip(varied,op,strict=True)):
                    assert torch.equal(x,y)==(mode=="S" or (mode=="M")==bool(k==0))
                assert all(torch.equal(x,y) for x,y in zip(replacement(op,mode,swap),varied,strict=True))
            state1 = walk(LayoutStream(net,c),zip(*(t[0][:3] for t in rows[:6])),st,
                          torch.as_tensor(start[:6],device=device))[0]
            for mode in MODES:
                replacement(state1,mode,swap)
    print("Direction and transfer arithmetic passed",device)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="Y1")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.use_deterministic_algorithms(True)
    data = load_json(WORK/"practice.json")
    if a.names==["check"]:
        fixtures(data,a.device)
    else:
        for name in a.names:
            evaluate(name,data,a.source,a.device)
