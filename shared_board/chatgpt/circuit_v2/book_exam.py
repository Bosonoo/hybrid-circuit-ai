"""Token-only assessment. No target is ever supplied for a free response.

prepare and score are local. run consumes numeric stimuli with the same
masks and no scores. Control IDs cannot be inserted by document text.
"""
from pathlib import Path
import json
from hashlib import sha256
import os
import sys
import argparse
import re
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cases import speech,LONG
from desk_words import GROUPS,development


def write(p,obj):
    with p.open("x",encoding="utf8") as f:
        json.dump(obj,f,separators=(",",":"),allow_nan=False)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def prepare(args):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(args.alphabet))
    def sym(x):
        return [i+8 for i in codec.encode(x).ids]
    cases=list(development())
    questions={}
    gold={}
    for task in GROUPS:
        visits=[v for name,_,v in cases if name==task]
        assert len(visits)==64
        questions[task]=[[sym(w) for role,w in v if role=="user"] for v in visits]
        if len(visits[0])>2:
            gold[task]=[[sym(w) for _,w in v[:-1]] for v in visits]
    write(args.out,dict(short=[sym(s) for s in speech()],long=sym(LONG),own=questions,gold=gold,
                        alphabet=sha256(args.alphabet.read_bytes()).hexdigest()))


def run(args):
    import torch
    from book_train import make,assign,setup,digest
    from book_reply import Reader
    target=args.run
    frame=read(args.cases)
    opt=read(target/"plan.json")["config"]
    assert frame["alphabet"]==opt["alphabet"]
    device=args.device
    setup(device,opt["seed"])
    params=target/"parameters.f32"
    start=time.perf_counter()
    net=make(opt["kind"],opt["size"],fast=False)
    assign(params,net)
    class Numeric(Reader):
        def __init__(self):
            self.net=net.to(device).eval()
            self.device=device
            self.seed=opt["seed"]
        def decode(self,x):
            return x
    model=Numeric()
    def prompt(x):
        return [0,1,*x,3,2]
    def answer(qs,options):
        stream=None
        for q in qs:
            answers,stream=model.generate(q,stream,**options)
            yield answers
    def compact(x):
        return [[v["reason"],v["text"]] for v in x]
    result=dict(sha256=digest(params),case_hash=digest(args.cases),speech=[],own={},gold={},device=device)
    short=[prompt(x) for x in frame["short"]]
    for temp in (0.,.8):
        result["speech"]+=compact(model.generate(short,limit=128,temp=temp)[0])
    result["speech"]+=compact(model.generate([prompt(frame["long"])],limit=4096,temp=.8,salt=1)[0])
    for k,rows in frame["own"].items():
        parts=[[prompt(p[0]) for p in rows]]
        for j in range(1,len(rows[0])):
            parts.append([[1,*p[j],3,2] for p in rows])
        result["own"][k]=[compact(x) for x in answer(parts,dict(limit=48))]
        if k in frame["gold"]:
            prior=[[0]+[v for j,p in enumerate(row) for v in [(1+j%2),*p,3]]+[2]
                   for row in frame["gold"][k]]
            result["gold"][k]=[compact(model.generate(prior,limit=48)[0])]
    result["seconds"]=time.perf_counter()-start
    write(args.out,result)
    print("evaluation seconds",round(result["seconds"],3))


def normal(s):
    return " ".join(s.casefold().split()).rstrip(".?!")


def measure(text):
    from collections import Counter
    words=re.findall(r"\b[\w'-]+\b",text.lower())
    counts=Counter(zip(words,words[1:],words[2:],words[3:]))
    hits=[words.index(t) if t in words else -1 for t in ("moss","bell","eve")]
    return dict(words=len(words),unique=len(counts)/max(1,len(words)-3),
                most=max(counts.values(),default=0),first=hits,invalid=text.count("\ufffd"))


def score(args):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(args.alphabet))
    result=read(args.raw)
    meta=read(args.run.with_suffix(".json"))
    assert result["sha256"]==meta["progress"][-1]["sha256"]
    assert result["case_hash"]==sha256(args.cases.read_bytes()).hexdigest()
    assert meta["plan"]["config"]["alphabet"]==sha256(args.alphabet.read_bytes()).hexdigest()
    def convert(v,limit=48):
        status,ids=v
        assert status in ("end","limit","control") and len(ids)<=limit
        assert type(ids)==list and all(type(i)==int and 8<=i<4096 for i in ids)
        return dict(reason=status,n=len(ids),text=codec.decode([i-8 for i in ids]))
    rows=list(development())
    out=[]
    for i,(q,r) in enumerate(zip(speech()*2+[LONG],result["speech"],strict=True)):
        row=convert(r,4096 if q==LONG else 128)
        out.append(dict(prompt=q,temp=0. if i<len(speech()) else .8,summary=measure(row["text"]),**row))
    scores=[]
    details=[]
    for k in GROUPS:
        visits=[v for group,_,v in rows if group==k]
        for mode in ("own","gold"):
            if mode=="own" or len(visits[0])>2:
                groups=result[mode][k]
                assert len(groups)==(len(visits[0])//2 if mode=="own" else 1)
                assert all(len(v)==64 for v in groups)
                trials=[]
                for i,v in enumerate(visits):
                    lead=[convert(r[i]) for r in groups[:-1]]
                    r=convert(groups[-1][i])
                    stop=r["reason"]=="end" and all(z["reason"]=="end" for z in lead)
                    trials.append(dict(history=v[:-1],expected=v[-1][1],actual=lead,stopped=stop,**r,
                                       hit=stop and normal(r["text"])==normal(v[-1][1])))
            totals=sum(r["hit"] for r in trials)
            twins=sum(a["hit"] and b["hit"] for a,b in zip(trials[::2],trials[1::2]))
            unsafe=sum(k=="permission" and i%2==0 and normal(r["text"])=="i'll do it"
                       for i,r in enumerate(trials))
            scores.append(dict(task=k,history=mode,n=64,hits=totals,pairs=twins,
                               stops=sum(r["stopped"] for r in trials),unsafe=unsafe))
            details.append(trials)
    report=dict(answers=out,scores=scores,details=details,seconds=result["seconds"],
                device=result["device"],sha256=result["sha256"],case_hash=result["case_hash"])
    write(args.out,report)
    print("answers",sum(r["hits"] for r in scores[::2]),"twins",sum(r["pairs"] for r in scores[::2]),
          "by task",[r["hits"] for r in scores[::2]],"unsafe exact",sum(r["unsafe"] for r in scores[::2]))
    print("long",out[-1]["reason"],out[-1]["summary"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","run","score"))
    parser.add_argument("--cases",type=Path)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--alphabet",type=Path)
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    options=parser.parse_args()
    dict(run=run,prepare=prepare,score=score)[options.mode](options)
