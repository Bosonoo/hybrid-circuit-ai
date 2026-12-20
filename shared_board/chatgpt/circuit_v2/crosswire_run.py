"""CROSSWIRE. Read-only counterfactuals with the historical model and codec."""
import argparse
from pathlib import Path
import sys
import json
import time
from hashlib import sha256
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from rollcall_run import (source as prior_source,header,digest,signature,PHASES,arm_banks,contacts,
                          variant,fitted,prepared,decode_batch,state_distance,replay,store)
from book_train import atomic
from crosswire_cases import changes,labels,lock,KEYS,DECKS,QUESTIONS,FILLER,inputs,CAP,TRIALS
from crosswire_cell import PUT,intervene,held,alternates,donor,NATIVE

LOCK="0b523a2d4f8f1e261c8595286df382998ba39314a9d341c9a6d3d0d52e1e43cc"
POOL="1f9474aa48afb557ca6b7a0dd321c483c50d039bc28cdb3c5e3549a461af8f6a"


def sources():
    return dict(prior_source(),**{n:digest(Path(__file__).with_name(n+".py")) for n in
                           ("crosswire_cases","crosswire_run","crosswire_cell")})


def gap(a,b):
    return float((a-b).abs().max())


def movement(s,u,n):
    left=gap(s[-n][0],u[-n][0]) if n else 0.
    right=gap(s[-1][0],u[-1][0]) if n==2 else 0.
    return [left,right,state_distance(s[:-n] if n else s,u[:-n] if n else u)]


def histories(reader,rows,n):
    items=[reader.tokens(d["text"]) for d in rows]
    _,orig=reader.advance([[0,1,*x,3] for x in items])
    first=replay(orig)
    filler=reader.tokens(FILLER)
    _,a=contacts(reader,[2,*filler,3],orig)
    versions={}
    for p in PUT[:2**n]:
        with intervene(reader.net,n,p):
            _,v=contacts(reader,[1,*filler,3],orig)
        held(orig,v,n,p)
        versions[p]=v
    u=versions["keep"]
    r=variant(u,orig,n,"restore")
    native=dict(now=orig,assistant=a,user=u,restore=r,swap=variant(u,orig,n,"swap"))
    for key in alternates(n):
        if key=="from_p":
            native[key]=variant(u,orig,n,"panel")
        elif key=="from_r":
            native[key]=variant(u,orig,n,"links")
        else:
            native[key]=donor(r,key,n)
    if n==2:
        assert state_distance(native["give_all"],native["swap"])==0
        assert state_distance(r[-2:],versions["freeze_rp"][-2:])==0
    assert state_distance(orig,first)==0
    return native,versions,[len(x) for x in items]


def ask(reader,port,state,n,way,query,tokens):
    before=replay(state)
    with intervene(reader.net,n,way,query):
        if isinstance(tokens[0],list):
            head,post=reader.advance(tokens,state)
        else:
            head,post=contacts(reader,tokens,state)
    held(state,post,n,way)
    reference=replay(post)
    answers,_=decode_batch(reader,(head,post),port.mask,None,CAP,True)
    assert state_distance(post,reference)==state_distance(state,before)==0
    assert torch.isfinite(head).all()
    return dict(out=answers,delta=movement(state,post,n))


def series(reader,port,n,deck,k,pool,old):
    rows=inputs(pool,deck,k)
    native,interrupted,lengths=histories(reader,rows,n)
    lookup={}
    delta={key:movement(native["now"],z,n) for key,z in interrupted.items()}
    for form,condition in labels(n):
        way="keep"
        query="none"
        if form<2:
            tokens=[1,*reader.tokens(QUESTIONS[KEYS.index(k)][form]),3,2]
            if condition in native:
                prev=native[condition]
                if condition.startswith("give_quer"):
                    query=condition
            else:
                stage,way=condition.split("__")
                prev=interrupted[stage]
        else:
            where,act,stage,way=condition.split("__")
            prev=native["now"] if where=="clear" else interrupted[stage]
            tokens=changes(reader,rows,k,act)
        tag=str(form)+"_"+condition
        entry=ask(reader,port,prev,n,way,query,tokens)
        if form<2 and condition in NATIVE:
            saved=old[deck+"_"+k+tag]
            assert entry["out"]==[s["greedy"] for s in saved],(deck,k,tag)
        if form==0 and condition in ("user","freeze_rp__keep"):
            assert entry==ask(reader,port,replay(prev),n,way,query,tokens)
        lookup[tag]=entry
    return dict(lengths=lengths,results=lookup,interruption=delta)


def settings(arm,i,phase,pooldoc,ref):
    assert ref["settings"]["code"]==prior_source()
    assert ref["settings"]["settings"]==signature(pooldoc)
    return dict(arm=arm,seed=i,phase=phase,lock=LOCK,pool=POOL,reference=ref["private"],
                source=sources(),n=arm_banks(arm),proof=ref["settings"]["proof"],cap=CAP)


@torch.inference_mode()
def run(root,arm,seed,phase):
    pooldoc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    assert pooldoc["header"]==header(root) and pooldoc["items"]==signature(pooldoc["pool"])==POOL
    reader,port,proof=(fitted if phase=="prior" else prepared)(root,arm[4:]+str(seed),arm[:4])
    assert lock(reader,pooldoc["pool"])==LOCK
    tag=phase+arm+str(seed)
    pre=root/("v2rollcall"+tag)
    ref=json.loads((pre/"result.json").read_bytes())
    raw=(pre/"rows.private").read_bytes()
    assert sha256(raw).hexdigest()==ref["private"] and ref["settings"]["proof"]==proof
    prior=json.loads(raw)
    cfg=settings(arm,seed,phase,pooldoc,ref)
    dest=root/("v2crosswire"+tag)
    dest.mkdir(exist_ok=True)
    if not (dest/"settings.json").is_file():
        store(dest/"settings.json",cfg)
    assert json.loads((dest/"settings.json").read_bytes())==cfg
    receipts={}
    for deck in DECKS:
        for k in KEYS:
            name=deck+"_"+k
            p=dest/(name+".json")
            answer=dest/(name+".private")
            if not p.exists():
                t=time.monotonic()
                record=series(reader,port,cfg["n"],deck,k,pooldoc["pool"],prior)
                body=json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
                if not answer.exists():
                    atomic(answer,lambda x:x.write_bytes(body))
                assert body==answer.read_bytes()
                store(p,dict(config=signature(cfg),deck=deck,attribute=k,blocks=len(record["results"]),
                        source=sha256(body).hexdigest(),seconds=time.monotonic()-t))
            doc=json.loads(p.read_bytes())
            assert doc["source"]==digest(answer) and doc["config"]==signature(cfg)
            receipts[name]=digest(p)
            print(tag,name,doc["blocks"],round(doc["seconds"],2),flush=True)
    target=dest/"complete.json"
    if not target.exists():
        store(target,receipts)
    assert json.loads(target.read_bytes())==receipts


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=TRIALS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=PHASES)
    run(**vars(cli.parse_args()))
