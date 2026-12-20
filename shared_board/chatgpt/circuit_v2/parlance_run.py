"""Cross proposals and final questions after reproducing the original free generation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_load import prepared
from spindle_run import turn,noises,replay,state_distance,TEMP,LIMIT,CAP,code
from spindle_match import ARMS
from book_train import digest,signature,store
from parlance_cases import (contexts,standard,kept,instruction,request,details,lock,
                            SETS,MESSAGES,ASKS,INTENTS)

LOCK="733833d9c522d42f69738190a902214b2f77430869be7ef7d4b46d18479c26f6"


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
        ("parlance_cases","parlance_run","orchard_cases","spindle_load","spindle_match")}


def setup(arm,i,origin):
    return dict(arm=arm,seed=i,origin=origin,lock=LOCK,version=code(),source=source(),
       noise=sha256(noises(i).numpy().tobytes()).hexdigest(),temperature=TEMP,
       cap=CAP,length=LIMIT,engine=str(torch.__version__))


def refpath(arm,i,mode):
    return Path(("v2orchardoriginal" if mode.startswith("x") else "v2spindleafter")+arm+str(i))


def stamp(state):
    h=sha256()
    for layer in state:
        for x in layer:
            h.update(str(tuple(x.shape)).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def clone(s):
    x=replay(s)
    assert state_distance(x,s)==0 and stamp(x)==stamp(s)
    return x


def exact(answers,old,k):
    assert answers==[r[k] for r in old],k


def crossed(reader,mask,seed,mode,old):
    context=contexts(mode)
    frame=standard(mode)
    first,job,_,person=kept(mode)
    signals=noises(seed)
    def question(ask,state):
        statements=[ask]*12 if isinstance(ask,str) else ask
        return turn(reader,mask,statements,signals,state)
    # The reference is read only by assertions, never by turn or net.
    prompt=[d[mode.removeprefix("x")] for d in context]
    answers,s=turn(reader,mask,prompt,signals,draft=True)
    exact(answers,old,"draft")
    for q,key in ((first,"item"),(job,"job")):
        answers,s=question(q,s)
        exact(answers,old,key)
    initial=stamp(s)
    evidence={}
    receipts={}
    for m in MESSAGES:
        for act in INTENTS:
            mkey=m+"_"+act
            line=[instruction(d,m,act) for d in context]
            ack,t=question(line,clone(s))
            a2,t2=question(line,clone(s))
            assert ack==a2 and stamp(t)==stamp(t2) and state_distance(t,t2)==0
            receipts[mkey]=stamp(t)
            if m==frame:
                exact(ack,old,act+"_ack")
            for q in ASKS:
                key=m+"_"+q
                ob,u=question(request(q),clone(t))
                if q==frame:
                    z,u2=question(request(q),clone(t))
                    assert ob==z and state_distance(u2,u)==0 and stamp(u2)==stamp(u)
                name,_=question(person,u)
                if m==q==frame:
                    exact(ob,old,act+"_prop")
                    exact(name,old,act+"_name")
                evidence.setdefault(key,{})[act]=[
                     dict(ack=a,object=b,name=c) for a,b,c in zip(ack,ob,name,strict=True)]
                assert receipts[mkey]==stamp(t) and stamp(s)==initial
    return evidence,dict(initial=initial,**receipts)


@torch.inference_mode()
def run(root,arm,seed,modes):
    assert lock()==LOCK
    tag=arm[4:]+str(seed)
    reader,port,proof=prepared(root,tag,arm[:4])
    cfg=setup(arm,seed,proof)
    folder=root/("v2parlance"+arm+str(seed))
    folder.mkdir(exist_ok=True)
    path=folder/"settings.json"
    if not path.exists():
        store(path,cfg)
    assert json.loads(path.read_bytes())==cfg
    for mode in modes:
        begin=time.monotonic()
        out=folder/(mode+".json")
        target=folder/(mode+".private")
        if out.exists():
            before=json.loads(out.read_bytes())
            assert before["source"]==signature(cfg) and before["raw"]==digest(target)
            continue
        reference=root/refpath(arm,seed,mode)
        original=json.loads((reference/"settings.json").read_bytes())
        assert original["origin"]==proof and original["raw"]==cfg["noise"]
        meta=reference/(mode+".json")
        source=json.loads(meta.read_bytes())
        old=reference/(mode+".private")
        assert source["sha256"]==digest(old) and source["config"]==digest(reference/"settings.json")
        results,receipts=crossed(reader,port.mask,seed,mode,json.loads(old.read_bytes()))
        raw=json.dumps(results,ensure_ascii=True,separators=(",",":")).encode()
        if not target.exists():
            with target.open("xb") as f:
                f.write(raw)
        assert target.read_bytes()==raw
        rows={k:details(mode,block) for k,block in results.items()}
        t=time.monotonic()-begin
        store(out,dict(mode=mode,rows=rows,states=receipts,matched=12,source=signature(cfg),
                      prior=digest(meta),raw=digest(target),seconds=t))
        print(arm,seed,mode,round(t,2),
              [sum(r["passed"] for r in answers) for answers in rows.values()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("--modes",nargs="+",choices=SETS,default=SETS)
    args=p.parse_args()
    run(args.root,args.arm,args.seed,args.modes)
