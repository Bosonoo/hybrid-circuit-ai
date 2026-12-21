"""SELFREADR. Ask the same natural question across all saved accounts.
Match by both potential outcomes before evaluating any physical menu choice.
"""
from pathlib import Path
import argparse
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import selfread_run as s
from selfread_cases import EXAM
from consult_cases import TEST
from relevance_cases import NEW,ASK

WORDS=(*TEST,*NEW,*ASK)
PRIMARY=len(TEST)+len(NEW)
assert PRIMARY==12 and len(WORDS)==len(set(WORDS))==20
assert not set(WORDS)&set(s.ASK)
assert max(map(len,WORDS))<=68


def task(q):
    # Exact layout recycling across the three earlier variants.
    return dict(check=WORDS[q],index=(q%3)*2,salt=EXAM)


def folder(root,a,i):
    return root/("v2selfreadr"+a+str(i))


def settings(base,stamp):
    return dict(source=s.settings(base,stamp),tasks=s.sig([task(j) for j in range(len(WORDS))]),
       primary=PRIMARY,code={f:s.digest(Path(__file__).with_name(f+".py"))
                       for f in ("selfreadr_run","consult_cases","relevance_cases")})


def session(actor,bank,rows,visits,p,q,loc,cfg):
    loc.mkdir(exist_ok=True)
    file=loc/"result.json"
    salt=s.sig(cfg)
    if file.exists():
        assert s.read(file)["setup"]==salt
        return s.digest(file)
    spec=task(q)
    queue=[]
    traces={}
    probes=[]
    for j,r in enumerate(rows):
        at,doc,key,good=visits[j]
        _,twin,peer,_=visits[j^1]
        probe={}
        if at is not None:
            probe,traces[j]=s.measure(actor,bank,spec,(at[0],None),doc,twin,r)
        else:
            assert not good
        probe_id=s.sig(probe)
        probes.append(probe)
        count=len(actor.port.encode(np.frombuffer(r["origin"].encode("ascii"),
                                         dtype=np.uint8).astype(np.int16)-32))
        queue.append(dict(**s.tally(j,good,probe),pieces=count,old=key,twin=peer,probe=probe_id))
    match=s.pairs(queue)
    pair_rows=[]
    receipts={}
    for a,b in match:
        for j in (a,b):
            at,doc,key,good=visits[j]
            _,twin,peer,_=visits[j^1]
            assert good and at is not None
            tag=dict(old=key,twin=peer,settings=salt,j=j,panel=p,question=q)
            rec,_,code=s.run_one(loc,spec,actor,bank,(at[0],None),doc,twin,rows[j],
                                   "v%02d"%j,tag)
            assert rec==probes[j]
            receipts[str(j)]=code
        x,y=traces[a],traces[b]
        m,p1=s.vary(actor.net,x,y)
        n,p2=s.vary(actor.net,y,x)
        pair_rows.append(dict(a=a,b=b,swap_a=m,swap_b=n,prob_a=p1,prob_b=p2))
    s.save(file,dict(setup=salt,queue=queue,probes=probes,pairs=pair_rows,receipts=receipts))
    print(p,q,sum(z["direct"]*z["eligible"] for z in queue),len(pair_rows),flush=True)
    return s.digest(file)


@torch.no_grad()
def run(root,arm,i):
    home,actor,bank,cfg,trained,exam,_=s.load_actor(root,arm,i,s.VARIANT)
    past=home/"desk"
    base=s.inputs(cfg,trained,s.VARIANT)
    assert s.read(past/"settings.json")==base
    assert s.digest(past/"result.json")==s.read(past/"restart.json")["result"]
    frozen,stamp=s.cases()
    assert exam==frozen
    out=folder(root,arm,i)
    out.mkdir(exist_ok=True)
    config=settings(base,stamp)
    s.save(out/"settings.json",config)
    proofs={}
    for p in s.EXAMS:
        rows=frozen[p]
        visits=[s.load_prior(past/p,actor,bank,base,r) for r in rows]
        for q in range(len(WORDS)):
            name=p+str(q)
            proofs[name]=session(actor,bank,rows,visits,p,q,out/name,config)
    s.save(out/"result.json",dict(setup=s.sig(config),proofs=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=s.MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.arm,a.seed)
