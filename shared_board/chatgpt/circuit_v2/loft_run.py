"""LOFT. Alternative read depths, retaining the exact direct DAYBOOK policy."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import json
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store,atomic
from daybook_cases import TYPES,INTRO,BRANCHES,caps,grade_reply,steps,query
from daybook_run import direct,initialize,replay,state_distance,get,TEMPERATURE,sources
from loft_cell import equip,CAPACITIES
from loft_cases import CONDITIONS,SETTINGS,deck,lock
from spindle_train import ALPHABET


def config(root,variant,seed,split):
    assert variant in CONDITIONS and seed in (1,2,3) and split in SETTINGS
    path=root/"v2loftcheck"/("queries"+str(seed)+".json")
    e=json.loads(path.read_bytes())
    assert e["stamp"]["program"]==digest(Path(__file__).with_name("loft_check.py"))
    assert not e["hits"] and e["stamp"]["seed"]==seed and e["stamp"]["cases"]==lock()
    assert e["stamp"]["alphabet"]==ALPHABET
    extra={k:digest(Path(__file__).with_name(k+".py")) for k in
           ("loft_cases","loft_run","loft_cell","book_rivet","book_glint","refrain_cell")}
    k,n=CAPACITIES.get(variant,(0,0))
    return dict(variant=variant,seed=seed,panel=split,base=CONDITIONS[variant],cases=lock(),course=digest(path),
                slots=k,visible=n,temperature=TEMPERATURE,program={**sources(),**extra})


def contacts(reader,st,keys):
    net=reader.net
    n=net.slots
    assert all(8<=x<4096 for x in keys)
    block=st[-1][0].reshape(n,net.lines)
    occupied=min(n,len(keys))
    assert occupied>0 and not bool(block[:-occupied].any())
    assert torch.equal(block[-occupied:,-net.echo_width:],net.grid[keys[-occupied:]])
    return int(occupied)


def predecessors():
    links={k:None for k in (*TYPES,"draft")}
    links["item"]="draft"
    links["job"]="item"
    for k in BRANCHES:
        links[k+"_ack"]="job"
        links[k+"_prop"]=k+"_ack"
        links[k+"_name"]=k+"_prop"
    return links


def sizes(reader,d):
    chains={}
    for part,back in predecessors().items():
        earlier=[] if not back else chains[back]
        chains[part]=earlier+reader.tokens(query(d,"short",part))
    return chains


def run_visit(pair,seed,d,variant):
    reader,_=pair
    chains=sizes(reader,d)
    init=lambda:(None,initialize(seed))
    hold={}
    meta={}
    replies={}
    for part,prev in predecessors().items():
        if prev and not meta[prev]["submitted"]:
            meta[part]=dict(missing=1,submitted=0,correct=0)
            continue
        live=init() if prev is None else replay(hold[prev]) if prev=="job" else hold[prev]
        if prev=="job":
            assert state_distance(hold[prev][0],live[0])==0 and torch.equal(hold[prev][1],live[1])
        q=query(d,"short",part)
        new,text,r=direct(pair,live,q,caps("short",part)[0])
        hold[part]=new
        page=contacts(reader,new[0],chains[part]) if variant in CAPACITIES else 0
        replies[part]=text
        keep=CAPACITIES.get(variant,(0,0))[1]
        at_start=len(chains["draft"]) if part not in TYPES else 0
        origin=max(0,at_start-max(0,len(chains[part])-keep))
        rec=dict(text=text,reason="end" if r["submitted"] else "limit")
        r.update(missing=0,correct=grade_reply(d,"short",part,rec),stored=page,owner=len(chains[part]),
                 original=origin,prompt=sha256(q.encode()).hexdigest())
        meta[part]=r
    assert tuple(meta)==steps("short")
    return replies,meta


def folder(root,variant,seed,split):
    return root/("v2loft"+split+variant+str(seed))


@torch.inference_mode()
def run(root,variant,seed,splits):
    start=time.monotonic()
    (reader,port,model),_=get(root,CONDITIONS[variant],seed,"after")
    if variant in CAPACITIES:
        reader.net=equip(reader.net,variant)
    assert model["count"]==sum(p.numel() for p in reader.net.parameters())
    assert not any(p.requires_grad for p in reader.net.parameters())
    size=sum(x.numel() for pair in reader.net.initial(1) for x in pair)
    for split in splits:
        cfg=config(root,variant,seed,split)
        cfg.update(model=model,state=size)
        dest=folder(root,variant,seed,split)
        dest.mkdir(exist_ok=True)
        settings=dest/"settings.json"
        if settings.exists():
            assert cfg==json.loads(settings.read_bytes())
        else:
            store(settings,cfg)
        for d in deck(split):
            path=dest/("q"+str(d["index"]).zfill(2)+".json")
            home=path.with_suffix(".private")
            stamp=digest(settings)
            if path.exists():
                record=json.loads(path.read_bytes())
                assert record["config"]==stamp and digest(home)==record["private"] and record["index"]==d["index"]
                continue
            t0=time.monotonic()
            answers,rows=run_visit((reader,port),seed,d,variant)
            blob=json.dumps(answers,sort_keys=True,ensure_ascii=True).encode()
            if home.exists():
                assert home.read_bytes()==blob
            else:
                atomic(home,lambda p:p.write_bytes(blob))
            store(path,dict(config=stamp,index=d["index"],private=digest(home),rows=rows,
                            seconds=time.monotonic()-t0))
            print(variant,seed,split,d["index"],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=CONDITIONS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("panel",nargs="+",choices=SETTINGS)
    a=p.parse_args()
    run(a.root,a.arm,a.seed,a.panel)
