"""BOOKLIGHT. Cross the lexical projection and spelling parameters in one host."""
from pathlib import Path
import re
import argparse
import gc
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import leafmark_fit as l
import leafmark_run as live
from booklight_cases import additional
from leafmark_cell import encode
from notepad_train import save,sig,digest,read,proof

SEAL="deebc06cd322a4603bed392609c830dd0872d9ac6742ea0a046018511ab43d20"
LARGE="balladlarge"
SMALL="briefbase"
GRU="equalres"
FAMILIES=(LARGE,SMALL,GRU)
MODES={
    "host":(LARGE,LARGE,"true"),"regular_control":(LARGE,LARGE,"exchange"),
    "native":(SMALL,SMALL,"true"),"native_control":(SMALL,SMALL,"exchange"),
    "letters":(SMALL,LARGE,"true"),"field":(LARGE,SMALL,"true"),
    "other":(GRU,GRU,"true"),"other_control":(GRU,GRU,"exchange"),
    "other_letters":(GRU,LARGE,"true"),"other_field":(LARGE,GRU,"true")}
EXAMS=("draft","transfer","fresh")


def folder(root,i,c):
    return root/("v2booklight"+c+str(i))


def settings(root,i,c):
    received={}
    for f in FAMILIES:
        p=l.folder(root,f,i,c)
        meta=read(p/"settings.json")
        assert meta["family"]==f and meta["seed"]==i and meta["course"]==c
        assert meta["seal"]==l.LOCK
        received[f]=dict(learn=digest(p/"result.json"),course=digest(p/"settings.json"),
                         exposure=meta["order"],initial=meta["initial"],word=meta["lexical"])
    for k in ("exposure","initial"):
        assert len({x[k] for x in received.values()})==1
    return dict(seed=i,phase=c,parents=received,panel=SEAL,
         references=digest(l.folder(root,LARGE,i,c)/"test"/"result.json"),
         versions=sig(MODES),coefficients=4096*64,engine=str(torch.__version__),
         code={k:digest(Path(__file__).with_name(k+".py")) for k in
             ("booklight_cases","booklight_run","leafmark_cell","leafmark_run",
              "leafmark_fit","wholeword_cell","reopen_run")})


def extract(root,f,i,c):
    # No donor recurrent network or live history is kept by the evaluator.
    path,bundle,_,_,eye,cfg=l.prepare(root,f,i,c)
    models=l.trained(path,cfg)
    assert eye.words.shape==(4096,64)
    eye.words=eye.words.detach().clone()
    assert proof(eye.words)==cfg["lexical"]
    # Keep only the offline encoding contract for compatibility checks.
    keep=bundle if f==LARGE else None
    return eye,models,keep


def rows(x):
    return [v for v in re.findall(r"[A-Za-z]+",x)]


def compatible(eyes,tokens):
    lexical=[]
    for word in sorted(tokens):
        pieces=[list(x.port.encode(encode(word))) for x in eyes.values()]
        assert all(pieces[0]==x for x in pieces)
        lexical.append(pieces[0])
    assert all(torch.equal(x.port.mask,eyes[LARGE].port.mask) for x in eyes.values())
    return sig(lexical)


def readout(m,s,mask):
    z,mix=m.return_current(s)
    assert z.shape==(12,4096) and mix.shape==(12,) and mask[3]
    ids=z.masked_fill(~mask[None],-torch.inf).argmax(1).tolist()
    if 3 in ids:
        ids=ids[:ids.index(3)+1]
    data=dict(gate=float(mix[0]),spell=float(mix.sum()),finish=float(s.stop.sigmoid()),
              level=float(s.use.sigmoid()),terminal=int(ids[-1]==3),pieces=len(ids))
    return ids,data


def examine(ids,data,truth,kind):
    if kind=="usual":
        return dict(first=-1,word=-1,end=-1,enabled=-1,success=int(data["spell"]==0.))
    intended=kind!="line"
    assert len(truth)>=2 and truth[-1]==3
    first=int(ids[0]==truth[0])
    word=int(ids==truth)
    end=int((data["finish"]>.5)==intended and data["finish"]!=.5)
    enabled=int(data["gate"]>.5)
    return dict(first=first,word=word,end=end,enabled=enabled,success=word*end*enabled)


def scene(origin,old,ex,d):
    j=d["i"]
    if ex=="draft":
        _,_,prior,_,_,_,_=origin
        original=read(old/("paper%d.json"%j))
        info,record=live.checked(prior,j)
        assert info==original["prior"]
        pages,counts=l.r.papers(d,record)
        assert counts["eligible"]==original["eligible"]
        raw=l.r.ask(d,"draft")["prompt"]
        tasks=[(k,q) for k,q,_ in l.r.QUESTIONS]
        return raw,pages,tasks,(d["name"],live.TWIN[j]),original,int(info["typed"])
    if ex=="transfer":
        original=read(old/("check%d.json"%j))
        assert original["prior"]["source"]==sig(d)
        tasks=[(k,q) for k,q,_ in live.HELD]
    else:
        tasks=d["questions"]
        original=None
    return d["prompt"],d,tasks,(d["a"],d["r"]),original,1


def one(eyes,models,origin,old,ex,d):
    text,pages,questions,targets,source,typed=scene(origin,old,ex,d)
    tokens=set(rows(text))
    tokens.update(targets)
    for _,msg in questions:
        tokens.update(rows(msg))
    eligible=int(source is None or source["eligible"])
    summary=dict(eligible=eligible,typed=typed,letters=len(text))
    views={}
    output=[]
    for mode in ("own","altered") if typed else ():
        host=eyes[LARGE]
        _,_,_,_,_,w,g=origin
        pixels,meta=l.r.read_view(w,g,d,pages[mode])
        if source:
            assert all(v==source["views"][mode][k] for k,v in meta.items())
        views[mode]=meta
        if pixels is None:
            continue
        # Transfer tests change projected embeddings only. After checking the
        # contract all inputs share the original host's wordpiece encoder.
        tokens.update(rows((pixels+32).astype("uint8").tobytes().decode("ascii")))
        encoded={k:(x.line(encode(text),False),x.line(pixels,True),
                {role:x.line(encode(msg),False) for role,msg in questions}) for k,x in eyes.items()}
        for v,(lex,head,course) in MODES.items():
            m=models[head][course]
            intro,page,turns=encoded[lex]
            initial=m.sense(None,intro)
            assert not initial.page and not m.return_current(initial)[1].any()
            step=m.sense(initial,page,True)
            for kind,signal in turns.items():
                ids,levels=readout(m,m.sense(step,signal),host.port.mask)
                if source and v in ("host","regular_control"):
                    receipt=source["replies"][course][mode+"_"+kind]
                    assert all(receipt[k]==levels[k] for k in ("gate","spell","finish","level"))
                a=targets[int(mode=="altered" and kind!="owner")]
                truth=[*host.port.encode(encode(a)),3]
                assert len(truth)<=12
                result=examine(ids,levels,truth,kind)
                output.append(dict(view=mode,variant=v,kind=kind,**levels,**result))
    return summary,views,output,tokens


@torch.no_grad()
def run(root,i,c):
    t=time.monotonic()
    settings0=settings(root,i,c)
    path=folder(root,i,c)
    path.mkdir(exist_ok=True)
    save(path/"settings.json",settings0)
    old=l.folder(root,LARGE,i,c)/"test"
    receipt=read(old/"result.json")
    for case,k in receipt["cases"].items():
        assert digest(old/(case+".json"))==k
    eyes,models={},{}
    for f in (*FAMILIES[1:],LARGE):
        eyes[f],models[f],origin=extract(root,f,i,c)
        gc.collect()
    _,transfer,seal=l.freeze()
    fresh,stamp=additional()
    assert seal==l.LOCK and stamp==SEAL
    proofs={}
    lenses={k:v.port for k,v in eyes.items()}
    for v in eyes.values():
        v.port=eyes[LARGE].port
    for ex,deck in zip(EXAMS,(origin[0],transfer,fresh),strict=True):
        for d in deck:
            key=ex+str(d["i"])
            p=path/(key+".json")
            flags,views,trials,tokens=one(eyes,models,origin,old,ex,d)
            for k,v in eyes.items():
                v.port=lenses[k]
            verified=compatible(eyes,tokens)
            for v in eyes.values():
                v.port=eyes[LARGE].port
            save(p,dict(setting=sig(settings0),panel=ex,index=d["i"],identity=sig(d),signature=verified,
                    lexemes=len(tokens),views=views,summary=flags,trials=trials))
            proofs[key]=digest(p)
        print(c,i,ex,len(proofs),round(time.monotonic()-t,1),flush=True)
    save(path/"result.json",dict(setup=sig(settings0),proofs=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("course",choices=l.r.COURSES)
    args=cli.parse_args()
    run(args.root,args.seed,args.course)
