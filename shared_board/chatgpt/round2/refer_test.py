"""F1. Resolve unstated references without resorting to a topic match score."""
from pathlib import Path
import sys
import hashlib
import json
import argparse
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from train import clock,setup
from project import StudioStream,Spoken
from polish import precise
from refer_panels import pairs,long_version,N,check,held,CHANGED,MORE
from reserve import reword
from project_test import score
import assess
import world

TAGS = ["first","second","anchor","correction","repeat","changed","other"]


def grade(cases,replies,ends,swap):
    gold = np.array([x["expected"] for x in cases])
    ans = np.array(replies).T
    finished = np.array(ends).T
    assert gold.shape==ans.shape==finished.shape==(2*N,7)
    def correct(target):
        ok = (ans==target)&finished
        if swap:
            # Gold for the first three events never changes.
            ok[:,:3] = ((ans==gold)&finished)[:,:3]
        together = ok[:,3:5].all(1)
        used = ok.copy()
        first = np.concatenate((np.ones(N,bool),np.zeros(N,bool)))
        if swap:
            first = ~first
        used[:,5] = np.where(first,ok[:,5],ok[:,6])
        used[:,6] = np.where(first,ok[:,6],ok[:,5])
        all4 = used[:,3:].all(1)
        return dict(n=len(cases),**{k:int(v.sum()) for k,v in zip(TAGS,used.T)},
                    both=int(together.sum()),last4=int(all4.sum()),pairs=int((all4[:N]&all4[N:]).sum()),
                    complete7=int(used.all(1).sum()),finished=int(finished.all(1).sum()))
    if swap:
        # Only these two answers enter the transfer mark. Keep recipient count too.
        out = correct(np.roll(gold,N,0))
        out["original"] = int(((ans[:,3:5]==gold[:,3:5])&finished[:,3:5]).all(1).sum())
        return out
    return correct(gold)


def follow(agent,d,p,seed,row,examples,salt=81204,reserve=(held,CHANGED,MORE)):
    h = hashlib.blake2b(digest_size=12)
    for key in "PBDV":
        swap = key=="V"
        cases,_ = pairs(d,p,"P" if swap else key,seed,salt,reserve)
        h.update(json.dumps(cases,sort_keys=True).encode())
        state = None
        responses,ends = [],[]
        traces = [[],[]]
        quiet = torch.ones(len(cases),device=agent.device,dtype=torch.bool)
        for j,col in enumerate(zip(*(v["lines"] for v in cases))):
            if j==3 and swap:
                state = state._replace(voltage=state.voltage.roll(N,0))
            texts,state,aux = agent.live(list(col),state)
            quiet &= ~state.program[:,:,4].gt(0).any(1)
            if j<5 or j>=len(cases[0]["lines"])-2:
                responses.append(texts)
                ends.append(aux["finished"])
                for k,e in enumerate(traces):
                    e.append([col[k*N],texts[k*N]])
        row[key] = grade(cases,responses,ends,swap)
        row[key]["no_ink"] = int(quiet.sum())
        # First pair fixed before evaluation. Ordinary interruptions omitted.
        examples[key] = traces
    row["panels"] = h.hexdigest()


def exact_follow(agent,p):
    out = {}
    for key in ("new pairing","new subject"):
        rows = [r for r in p["test"] if r["set"]==key and "follow" in r]
        _,st,_ = agent.live([r["other_pattern_q"] for r in rows])
        text,_,aux = agent.live([r["follow"] for r in rows],st)
        out[key] = dict(n=len(rows),same=sum(y==r["answer"] and z for y,r,z in zip(text,rows,aux["finished"])))
    return out


def short(agent,d,p,seed):
    data = p[str(seed)]["short"]
    overlap = set(p["legacy_value_overlap"])
    keys = ["held0","held1","held2","made0","made1","made2","newest","kept","unknown","held6","held12"]
    out = {k:assess.short_line(agent,d,data[k],overlap,k) for k in keys}
    out["erase"] = assess.short_line(agent,d,data["held0"],overlap,"erase","erase")
    return out


def memory(agent,d,p,seed,row,examples,fresh=held,salt=19682):
    assess.MADE = set(p["made"])
    people = p[str(seed)]["long"]
    row["short"] = short(agent,d,p,seed)
    row["old_both"] = assess.long_session(agent,d,reword(people,seed,True,1),examples,"old_both")
    row["fresh"] = assess.long_session(agent,d,long_version(d,people,seed,fresh,salt),examples,"fresh")
    row["exact_follow"] = exact_follow(agent,p)


@torch.inference_mode()
def test(name,d,p,stage,device,prefix="F1",loader=precise,stream=StudioStream,
         reserve=(held,CHANGED,MORE),salt=81204,long_salt=19682):
    if stage not in ("follow","memory"):
        return score(name,d,p,stage,device,prefix,loader,stream)
    seed = int(name[1])
    c = Spoken(d)
    net,meta = loader(name,c,device,prefix)
    agent = stream(net,c)
    row = dict(name=name,stage=stage,meta=meta,started=clock())
    examples = {}
    print(clock(),prefix,name,stage,flush=True)
    if stage=="follow":
        follow(agent,d,p,seed,row,examples,salt,reserve)
    else:
        memory(agent,d,p,seed,row,examples,reserve[0],long_salt)
    row["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_{stage}_examples.json",examples)
    save_json(WORK/f"{prefix}_{name}_{stage}_result.json",row)
    print(clock(),prefix,name,stage,"recorded",flush=True)


def checks(d,p):
    from refer import Conversation
    c = Spoken(d)
    check(d,p,Conversation(d,c),c)
    cases = pairs(d,p,"P",2)[0]
    target = np.array([x["expected"] for x in cases])
    complete = np.ones(target.T.shape,bool)
    ok = grade(cases,target.T,complete,False)
    assert ok["pairs"]==N and ok["complete7"]==ok["changed"]==ok["other"]==2*N
    fail = target.copy()
    fail[:N,5] = ""
    fail[N:,6] = ""
    bad = grade(cases,fail.T,complete,False)
    assert bad["pairs"]==bad["changed"]==0 and bad["other"]==bad["both"]==2*N
    swapped = np.roll(target,N,0)
    good = grade(cases,swapped.T,complete,True)
    assert good["both"]==2*N and good["original"]==0
    print("Verified pair, change, unaffected answer and donor grading on synthetic outputs.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="all")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    stages = dict(all=["sessions","pictures","retention","follow"],cpu=["language","memory"])
    if args.stage=="check":
        checks(d,p)
    else:
        for name in args.runs:
            for stage in stages.get(args.stage,[args.stage]):
                test(name,d,p,stage,args.device)
