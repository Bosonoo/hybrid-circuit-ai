"""Replay two crossed sources. Frozen HINGE models. No training or device I/O."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from byline_cases import (MODELS,DOSES,SWAPS,PROMPTS,QUESTIONS,signature,checks,word,
                          prompt,note,answered,grade,measure)
from book_reply import where
from book_train import digest,store
from hinge_run import plan as original,turn,noises,QUESTION,extra,assess,state_distance,replay
from hinge_load import prepared
from refrain_cases import simple,words
from spindle_cases import CAP

SEAL="5d8b990d32fe3c007d8da45bc8c1cac0c5f81c2b3c06d6a9569901e34f211749"


def path(root,arm,seed):
    return root/("v2byline"+arm+str(seed))


def files():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in
       ("byline_run","byline_cases","hinge_load","hinge_run","spindle_run","refrain_run",
        "refrain_cell","book_rivet","book_glint","book_reply","orchard_run","orchard_cases")}


def load(folder,name):
    return json.loads((folder/name).read_bytes())


def commit(p,obj):
    if not p.is_file():
        store(p,obj)
    assert json.loads(p.read_bytes())==obj
    return digest(p)


def source(root,arm,seed,origin):
    base=root/("v2hingeplain"+arm+str(seed))
    cfg=load(base,"settings.json")
    assert cfg==original(arm,seed,"plain",origin)
    doc=load(base,"xlong.json")
    assert doc["config"]==digest(base/"settings.json") and doc["sha256"]==digest(base/"xlong.private")
    data=load(base,"xlong.private")
    assert doc["rows"]==assess("xlong",data)
    return data,dict(arm=arm,seed=seed,parent=origin["sha256"],alphabet=origin["alphabet"],
        parameters=origin["count"],cap=CAP,study=SEAL,code=files(),raw=doc["sha256"],
        source=digest(base/"xlong.json"),config=digest(base/"settings.json"),engine=str(torch.__version__))


def head(reader,questions):
    assert len(questions)==12
    seq=[[0,1,*reader.tokens(q),3,2] for q in questions]
    assert all(min(row[2:-2])>=8 for row in seq)
    return reader.advance(seq)[1]


def bank_changes(first,second):
    # Compare the mutable arrays themselves. The owner flag and word lag
    # are distinct parts of state. A lag may follow the assistant.
    return sum(int(torch.count_nonzero(a[0]!=b[0])) for a,b in zip(first[-2:],second[-2:],strict=True))


def tape(reader,s,seq):
    # Preserve the token history exactly, including the absence of an
    # end contact on a length limit. All rows begin the draft together.
    assert len(seq)==12
    assert all(all(t>=8 for t in row[:-1]) and (not row or row[-1]>=8 or row[-1]==3) for row in seq)
    n=max(map(len,seq))
    x=torch.tensor([row+[0]*(n-len(row)) for row in seq],dtype=torch.long)
    for col in x.unbind(1):
        _,new=reader.net(col[:,None],s)
        s=where(col.ne(0),new,s)
    return s


def cross(current,reference,method):
    assert method in SWAPS and len(current)==len(reference)
    idx=torch.arange(12)^1
    def twin(t):
        return t.index_select(0,idx)
    assert all(torch.equal(a[1],twin(b[1])) for a,b in zip(current[-2:],reference[-2:],strict=True))
    if method=="live":
        return tuple(tuple(twin(t) for t in layer) for layer in reference[:-2])+current[-2:]
    changed=list(current)
    for target,name in ((-2,"rivet"),(-1,"rolling")):
        assert current[target][0].shape==(12,6144)
        if method in (name,"both"):
            changed[target]=(twin(reference[target][0]),current[target][1])
    return tuple(changed)


def ids(record):
    return record["ids"]+([3] if record["reason"]=="end" else [])


def reply(reader,port,s,rng,question):
    return turn(reader,port.mask,[question]*12,rng,s)[0]


def ask_pair(reader,port,s,rng,style):
    backup=replay(s)
    out=[]
    for q in QUESTIONS[style]:
        a=reply(reader,port,s,rng,q)
        b=reply(reader,port,backup,rng,q)
        assert a==b and state_distance(s,backup)==0
        out.append(a)
    return list(zip(*out,strict=True))


def writing(reader,port,rng,record,has_banks):
    assignments=list(extra())
    initial=head(reader,[d["long"] for d in assignments])
    result={}
    for mode in ("own","twin","empty"):
        copies=[ids(record[j^(mode=="twin")]["draft"]) if mode!="empty" else [3] for j in range(12)]
        s=tape(reader,initial,copies)
        count=bank_changes(initial,s) if has_banks else -1
        assert count<=0
        answers=reply(reader,port,s,rng,QUESTION)
        if mode=="own":
            assert answers==[x["item"] for x in record]
        rows=[]
        for j,(a,d) in enumerate(zip(answers,assignments,strict=True)):
            item=answered(a)
            target,foil=d["obj"],d["alt"]
            w=words(record[j]["draft"]["text"])
            v=words(record[j^1]["draft"]["text"])
            if mode=="twin":
                w,v=v,w
            if mode=="empty":
                w=[]
                v=[]
            changed=item!=answered(record[j]["item"])
            rows.append(dict(j=j,correct=int(item==target),opposite=int(item==foil),
                 changed=int(changed),single=int(bool(item and words(item)==[item])),
                 stopped=int(a["reason"]=="end"),blocked=a["blocked"],tokens=len(copies[j]),
                 words=len(w),owner=w.count(target),other=w.count(foil),
                 chosen=w.count(item),alternative=v.count(item),
                 donor=int(item==answered(record[j^1]["item"]) and bool(item)),
                 proof=signature(a)))
        result[mode]=dict(modified=count,rows=rows)
        print("draft",mode,sum(x["correct"] for x in rows),count,flush=True)
    return result


def controlled(reader,port,rng,has_banks,style):
    start=head(reader,[prompt(style,j) for j in range(12)])
    detail=[]
    def report(dose,mode,s,depth):
        trials=ask_pair(reader,port,s,rng,style)
        for j,trial in enumerate(trials):
            r=measure(trial,j) if mode=="empty" else grade(trial,j,mode!="match")
            detail.append(dict(j=j,style=style,dose=dose,mode=mode,depth=depth,proof=signature(trial),**r))
        return trials
    blank=tape(reader,start,[[3]]*12)
    if has_banks:
        assert bank_changes(start,blank)==0
    report("none","empty",blank,1)
    length=None
    for dose in DOSES:
        inject=[reader.tokens(note(style,j,dose))+[3] for j in range(12)]
        if length is None:
            length=len(inject[0])
        assert all(len(u)==length for u in inject)
        a=tape(reader,start,inject)
        opposite=tape(reader,start,[inject[j^1] for j in range(12)])
        report(dose,"match",a,length)
        reference=report(dose,"conflict",opposite,length)
        if has_banks:
            assert bank_changes(start,a)==bank_changes(start,opposite)==0
            for method in SWAPS:
                # Source is opposite owner and same note. Swap on conflict histories.
                mixed=cross(opposite,a,method)
                probes=report(dose,method,mixed,length)
                if method=="sham":
                    assert probes==reference and state_distance(mixed,opposite)==0
    return detail


def run(root,arm,seed):
    reader,port,origin=prepared(root,arm[4:]+str(seed),arm[:4],"plain")
    has_banks=arm==MODELS[0]
    assert checks(reader.tokens)==SEAL
    data,cfg=source(root,arm,seed,origin)
    folder=path(root,arm,seed)
    folder.mkdir(exist_ok=True)
    setup=commit(folder/"settings.json",cfg)
    rng=noises(seed)
    proofs={}
    for name in ("first","second","draft"):
        target=folder/(name+".json")
        if not target.exists():
            begin=time.monotonic()
            if name=="draft":
                readings=writing(reader,port,rng,data,has_banks)
            else:
                readings=controlled(reader,port,rng,has_banks,int(name=="second"))
            doc=dict(setup=setup,part=name,rows=readings,
                     seconds=time.monotonic()-begin)
            commit(target,doc)
        meta=load(folder,target.name)
        assert meta["setup"]==setup and meta["part"]==name
        proofs[name]=digest(target)
        print(arm,seed,name,len(meta["rows"]),round(meta["seconds"],2),flush=True)
    commit(folder/"result.json",dict(settings=setup,parts=proofs))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("arm",choices=MODELS)
    a.add_argument("seed",type=int,choices=(1,2,3))
    q=a.parse_args()
    with torch.inference_mode():
        run(q.root,q.arm,q.seed)
