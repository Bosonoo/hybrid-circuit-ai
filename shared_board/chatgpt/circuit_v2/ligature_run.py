"""Frozen direct readers. Assess unprompted spelling after a matched intervention."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature,store,digest
from galley_run import state_distance,replay
from rollcall_cases import header,inputs
from rollcall_run import source
from satchel_run import contacts
from spindle_load import prepared
from spindle_cases import problems,works,TYPES,CAP as LONG
from refrain_run import decode_batch
from ligature_cell import Ligature,exchange,ARMS as TREATMENTS,BODIES
from ligature_cases import (ARMS,POOL,CONDS,QUESTIONS,KEYS,FILLER,CAP,CHECKS,
                            PANELS,OLD,invented,lock)
from ligature_audit import audit


def scripts():
    return {**source(),**{k:digest(Path(__file__).with_name(k+".py"))
                          for k in ("ligature_cell","ligature_run","ligature_cases","ligature_audit")}}


def references(root):
    proof=audit(root,check=True)
    doc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    assert doc["header"]==header(root) and POOL==signature(doc["pool"])==doc["items"]
    return doc,proof


def archive(root,doc,tag):
    home=root/("v2rollcallafter"+tag)
    ref=json.loads((home/"result.json").read_bytes())
    raw=(home/"rows.private").read_bytes()
    assert sha256(raw).hexdigest()==ref["private"]
    cfg=ref["settings"]
    assert cfg["code"]==source() and cfg["settings"]==signature(doc)
    assert cfg["phase"]=="after" and cfg["arm"]+str(cfg["seed"])==tag
    return ref,json.loads(raw)


def lessons(pool,deck,key):
    if deck in OLD:
        return inputs(pool,deck,key)
    assert key=="name"
    return invented(deck)


def other():
    data=list(works())
    for k in CHECKS:
        if k in TYPES:
            yield k,0,[r[k] for r in data]
        else:
            rows=[r["prompt"] for r in problems() if r["task"]==k]
            assert len(rows)==120
            for i in range(0,120,12):
                yield k,i,rows[i:i+12]


def recall(reader,mask,treat,rows,key,expected,locked):
    ids=[[0,1,*reader.tokens(r["text"]),3] for r in rows]
    _,s=reader.advance(ids)
    kept=replay(s)
    if treat=="swap":
        s=exchange(s)
        assert state_distance(kept,exchange(s))==0
    spoken=reader.tokens(FILLER)
    _,a=contacts(reader,[2,*spoken,3],s)
    assert torch.equal(a[-1][0],s[-1][0])
    _,u=contacts(reader,[1,*spoken,3],s)
    variants=dict(now=s,reset=reader.net.initial(12),assistant=a,user=u)
    assert tuple(variants)==CONDS
    answer={}
    repeats=0
    for j,q in enumerate(QUESTIONS[KEYS.index(key)]):
        for scene,prior in variants.items():
            trial=key+str(j)+"_"+scene
            head,state=contacts(reader,[1,*reader.tokens(q),3,2],prior)
            echo,back=replay((head,state))
            if treat=="muted":
                locked[trial]=head
            else:
                assert torch.equal(locked[trial],head),trial
            assert torch.isfinite(head).all()
            out,done=decode_batch(reader,(head,state),mask,None,CAP,True)
            assert torch.equal(head,echo) and state_distance(state,back)==0
            assert torch.equal(done[-1][0],back[-1][0])
            if scene=="reset":
                assert all(u==out[0] for u in out)
            if scene=="user" and j==0:
                again,end=decode_batch(reader,(echo,back),mask,None,CAP,True)
                assert again==out and state_distance(done,end)==0
                repeats+=len(out)
            if expected is not None:
                assert [r["greedy"] for r in expected[trial]]==out,trial
            answer[trial]=out
    assert state_distance(exchange(s) if treat=="swap" else s,kept)==0
    return answer,repeats


def suite(reader,mask,example):
    k,start,prompt=example
    head,state=reader.advance([[0,1,*reader.tokens(p),3,2] for p in prompt])
    out,done=decode_batch(reader,(head,state),mask,None,LONG,True)
    assert torch.equal(done[-1][0],state[-1][0])
    return k+"_"+str(start),head,out


def config(arm,i,aud,ref):
    return dict(arm=arm,seed=i,code=scripts(),case=lock(),proof=ref["settings"]["proof"],
                archive=ref["private"],practised=aud,treatments=list(TREATMENTS),
                cap=CAP,long=LONG)


def save(path,payload):
    raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if path.exists():
        assert path.read_bytes()==raw
    else:
        with path.open("xb") as f:
            f.write(raw)
    return sha256(raw).hexdigest()


@torch.inference_mode()
def run(root,arm,i,doc,aud):
    tag=arm+str(i)
    base=root/("v2ligature"+tag)
    base.mkdir(exist_ok=True)
    gold,old=archive(root,doc,tag)
    cfg=config(arm,i,aud,gold)
    end=base/"result.json"
    if end.exists():
        assert json.loads(end.read_bytes())["settings"]==cfg
        return
    reader,port,proof=prepared(root,arm[4:]+str(i),arm[:4])
    assert proof==cfg["proof"]
    reader.net=Ligature(reader.net,reader.codec).eval()
    assert sum(v.numel() for v in reader.net.parameters())==proof["count"]
    count=sum(t.numel() for x in reader.net.initial(1) for t in x)
    table={x:digest_tensor(v) for x,v in reader.net.named_buffers() if "." not in x}
    secs=time.monotonic()
    for deck,k in PANELS:
        panel=deck+"_"+k
        out=base/(panel+".json")
        if out.exists():
            assert json.loads(out.read_bytes())["settings"]==signature(cfg)
            continue
        start=time.monotonic()
        rows=lessons(doc["pool"],deck,k)
        prior={f.removeprefix(deck+"_"):r for f,r in old.items() if f.startswith(deck+"_")}
        blocks={}
        heads={}
        n=0
        for variant in TREATMENTS:
            reader.net.mode="prefix" if variant=="swap" else variant
            expected=prior if prior and variant=="muted" else None
            more,repeats=recall(reader,port.mask,variant,rows,k,expected,heads)
            blocks[variant]=more
            n+=repeats
        stamp=save(base/(panel+".private"),blocks)
        store(out,dict(settings=signature(cfg),restarts=n,seconds=time.monotonic()-start,private=stamp))
        print(tag,panel,stamp[:12],round(time.monotonic()-secs,1),flush=True)
    extra=base/"other_checks.json"
    if not extra.exists():
        start=time.monotonic()
        outputs={v:{} for v in BODIES}
        for example in other():
            same=None
            for treat in BODIES:
                reader.net.mode=treat
                group,head,trials=suite(reader,port.mask,example)
                if same is None:
                    same=head
                assert torch.equal(same,head)
                outputs[treat][group]=trials
        stamp=save(base/"other_checks.private",outputs)
        store(extra,dict(settings=signature(cfg),restarts=0,seconds=time.monotonic()-start,private=stamp))
    panels=[d+"_"+k for d,k in PANELS]+["other_checks"]
    refs={x:digest(base/(x+".json")) for x in panels}
    store(end,dict(settings=cfg,parts=refs,state=count,wiring=table))
    print(tag,"done",round(time.monotonic()-secs,1),flush=True)


def digest_tensor(v):
    return sha256(v.detach().cpu().numpy().tobytes()).hexdigest()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.arm,a.seed,*references(a.root))
