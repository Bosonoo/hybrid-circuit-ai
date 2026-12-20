"""First greedy responses. Only requests enter the listener. Results stay local."""
import sys
import argparse
from pathlib import Path
import json
import time
from hashlib import sha256
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from place_cases import ARMS,TASKS,deck,seal,contacts,BATCH,LIMIT
from book_train import store,digest
from spindle_load import prepared
from book_reply import where


def code():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in
            ("place_cases","place_run","spindle_cases","spindle_load","book_reply","ribbon_port")}


def directory(root,arm,i):
    assert arm in ARMS and i in (1,2,3)
    return root/("v2place"+arm+str(i))


def generate(reader,mask,requests):
    # Never send an answer, carry or expected target to the policy.
    inp=[contacts(reader.tokens,s,mode) for s,mode in requests]
    assert all(reader.decode(ids)==s for ids,(s,_) in zip(inp,requests,strict=True))
    logits,state=reader.advance([[0,1,*ids,3,2] for ids in inp])
    active=torch.ones(len(inp),dtype=torch.bool)
    result=[dict(ids=[],stop="limit",blocked=0) for _ in inp]
    for _ in range(LIMIT):
        proposed=logits.argmax(-1)
        choice=logits.masked_fill(~mask,-torch.inf).argmax(-1)
        assert mask[choice].all()
        for k,x in enumerate(choice.tolist()):
            if active[k]:
                result[k]["blocked"]+=int(proposed[k]!=x)
                if x==3:
                    result[k]["stop"]="end"
                else:
                    result[k]["ids"].append(x)
        y,candidate=reader.net(choice[:,None],state)
        logits=y[:,0]
        state=where(active,candidate,state)
        active=active&(choice!=3)
        if not active.any():
            break
    return result


@torch.inference_mode()
def run(root,arm,i):
    folder=directory(root,arm,i)
    folder.mkdir(exist_ok=True)
    cfg=folder/"settings.json"
    reader,port,info=prepared(root,arm[4:]+str(i),arm[:4])
    cases=deck()
    plan=dict(arm=arm,seed=i,origin=info,entries=len(cases),limit=LIMIT,batch=BATCH,
              settings=seal(),device="cpu",temperature=0,code=code(),updates=0)
    if cfg.exists():
        assert json.loads(cfg.read_bytes())==plan
    else:
        store(cfg,plan)
    for task in TASKS:
        doc=folder/(task+".json")
        text=folder/(task+".private")
        if doc.exists():
            old=json.loads(doc.read_bytes())
            assert old["responses"]==digest(text) and old["settings"]==digest(cfg)
            continue
        start=time.monotonic()
        queries=[(q["text"],q["split"]) for q in cases if q["task"]==task]
        rows=[]
        for j in range(0,len(queries),BATCH):
            rows.extend(generate(reader,port.mask,queries[j:j+BATCH]))
        raw=json.dumps(rows,sort_keys=True).encode()
        if text.exists():
            assert raw==text.read_bytes()
        else:
            with text.open("xb") as f:
                f.write(raw)
        record=dict(task=task,n=len(rows),responses=sha256(raw).hexdigest(),
                    settings=digest(cfg),seconds=time.monotonic()-start)
        store(doc,record)
        print(arm,i,task,len(rows),round(record["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    run(args.root,args.arm,args.seed)
