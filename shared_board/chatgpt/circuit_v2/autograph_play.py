"""AUTOGRAPH. Generate on frozen bodies, with and without lessons. No resubmission of drafts."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_fit as training
from autograph_fit import (read,old,data,source,method,verify,network,setup,checksum,signature as conf,
                           folder as fitted,code,torch,STEPS,store,digest)
from autograph_cases import (SEED,N,RESTART,EVENTS,OWNER,NOTES,STAGE,PARENTS,CONDITIONS,COURSES,
                             PANELS,MODES,FRESH,LENGTH,LIMIT,DRAWS,kind,lock,signature,assess,rows,cues)
from longview_run import (fingerprint,decode_batch,TEMP,reply,noises,SETS,paired,singles,assessment,
                          scenes,program,assess as historical)
from selfname_run import rng as prior_signals
from foldback_run import private

OLD=(*SETS,"near","far","untouched")
RESTORE=("direct","natural","pause","order","draft","near","far","untouched")
assert set(OLD)==set(RESTORE) and TEMP==.8
LEVELS=("openings","retention")


def reads(i,k,d):
    if k in MODES:
        return prior_signals(i,k,d)
    g=torch.Generator().manual_seed(SEED+9983*i+919*PANELS.index(k)+d*19)
    return torch.rand(64,N,generator=g,dtype=torch.float64)


def folder(h,a,i,k):
    return h/("v2autographread"+k+a+str(i))


def inherited(h,a,i,k):
    if k=="fade":
        return old.prepared(h,a,i,"fade")
    s,_=source(h,a,i)
    _,c=data(h,i,k)
    cfg=method(h,a,i,k,s,c)
    verified=[]
    for phase in ("pre","fit"):
        p=fitted(h,a,i,k,phase)
        sign=read(p/"approved.json")
        assert read(p/"settings.json")==cfg and conf(cfg)==sign["settings"]
        assert sign["steps"]==digest(p/"steps.jsonl")
        pre=phase=="pre"
        q=read(p/"proof.json")
        record=old.lines(p/"steps.jsonl")
        seal=verify(cfg,record,q,pre)
        assert conf(q)==sign["proof"] and sign["checkpoint"]==seal["sha256"]
        assert seal["flat"]==sign["flat"]
        verified.append(sign)
    assert verified[0]["proof"]==verified[1]["proof"]
    assert verified[0]["flat"]==record[0]["model"]
    setup("cpu",i)
    net=network(a,False)
    bank=training.retrieve(p,cfg,STEPS)
    net.load_state_dict(bank["model"])
    assert checksum(net)==sign["flat"] and training.count(net)==cfg["inherited"]
    del bank
    net.eval().requires_grad_(False)
    path=h/"v2books/edition1/alphabet.json"
    assert digest(path)==cfg["alphabet"]
    reader=old.Reader(path,net,i)
    port=old.SheetAlphabet(path)
    port.audit(reader)
    return reader,port,dict(count=cfg["inherited"],origin=cfg["parent"],sha256=sign["flat"],
               checkpoint=sign["checkpoint"],alphabet=cfg["alphabet"],fit=conf(cfg),updates=STEPS)


def settings(h,a,i,k,info):
    versions={s:digest(Path(__file__).with_name(s+".py")) for s in
           ("autograph_play","selfname_run","foldback_run","book_reply","ribbon_port","refrain_run")}
    signals={p+"_"+str(d):sha256(reads(i,p,d).numpy().tobytes()).hexdigest() for p in PANELS for d in DRAWS}
    return dict(arm=a,seed=i,version=k,parent=info["origin"],count=info["count"],loaded=info["sha256"],
        checkpoint=info["checkpoint"],framework=str(torch.__version__),alphabet=info["alphabet"],
        seal=lock(),level=list(LEVELS),temperature=TEMP,old=list(OLD),restart=[list(b) for b in RESTART],
        caps=LENGTH,short=LIMIT,signals=signals,code=versions,signature=conf(code()),earlier=conf(program()))


def ask(reader,mask,texts,signal,maximum,s=None,greedy=True):
    assert len(texts)==N and len(signal)>=maximum
    start=reader.advance([([0] if s is None else [])+[1,*reader.tokens(text),3,2] for text in texts],s)
    return decode_batch(reader,start,mask,signal,maximum,greedy)


def play(reader,mask,i,k,requested=None):
    supplied=k=="assigned"
    scene=rows(k)
    requests=cues(k)
    columns=lambda key:[d[key] for d in scene]
    tape={}
    links={}
    for d in ((0,) if supplied else DRAWS):
        if requested is not None and d!=requested[0]:
            continue
        x=tape[str(d)]={}
        paths=links[str(d)]={}
        noise=reads(i,k,d)
        size=LIMIT if supplied else LENGTH[kind(k)]
        x["opening"],s=ask(reader,mask,columns("request"),noise,size,greedy=supplied)
        base=fingerprint(s)
        states={"start":s}
        paths["opening"]=base
        for key in NOTES:
            x[key],states[key]=ask(reader,mask,columns(key),noise,LIMIT,s)
            paths[key]=fingerprint(states[key])
        for task in (OWNER if supplied else EVENTS):
            if requested is not None and task!=requested[1]:
                continue
            old_key=STAGE.get(task,"start")
            start=states[old_key]
            limit=64 if task=="continue" else LIMIT
            y,new=ask(reader,mask,[requests[task]]*N,noise,limit,start)
            x[task]=y
            paths[task]=fingerprint(new)
            assert fingerprint(start)==paths["opening" if old_key=="start" else old_key]
        assert fingerprint(s)==base
    return tape,links


def paper(folder,mode,cfg):
    p=folder/(mode+".json")
    raw=p.with_suffix(".private")
    doc=read(p)
    assert doc["proof"]==digest(raw) and doc["method"]==conf(cfg)
    answers=read(raw)
    if mode in PANELS:
        result=assess(mode,answers)
    else:
        result=preservation(mode,answers)
    assert doc["data"]==result and doc["mode"]==mode
    return answers,doc


def history(reader,mask,i,k):
    rng=noises(i)
    if k=="untouched":
        start=reader.advance([[0,1,*reader.tokens(r["long"]),3,2] for r in scenes()])
        answers,_=reply(reader,mask,rng,k,start)
        return answers
    return (paired if k in SETS else singles)(reader,mask,rng,k)


def preservation(k,answers):
    rows=assessment(k,answers) if k=="untouched" else historical(k,answers)
    cols=("through","all_answers") if k=="untouched" else ("complete",) if k in SETS else ("passed",)
    detail=[dict(j=j,**{col:r[col] for col in cols}) for j,r in enumerate(rows)]
    counts=dict(n=len(rows),**{col:sum(r[col] for r in rows) for col in cols})
    assert counts["n"]>0
    return dict(totals=counts,trials=detail)


def sample(h,a,i,k,slot,name,reader,mask,cfg):
    p=slot/(name+".json")
    if not p.exists():
        before=time.monotonic()
        if name in PANELS:
            tape,trace=play(reader,mask,i,name)
            results=assess(name,tape)
        else:
            tape=history(reader,mask,i,name)
            trace={}
            results=preservation(name,tape)
        seconds=time.monotonic()-before
        raw=p.with_suffix(".private")
        private(raw,tape)
        store(p,dict(mode=name,method=conf(cfg),seconds=seconds,proof=digest(raw),
                     trace=trace,data=results))
    tape,doc=paper(slot,name,cfg)
    if k=="fade":
        if name in MODES:
            old=h/("v2selfname"+a+str(i))/"common"/(name+".json")
            if old.exists():
                assert read(old)["text"]==digest(old.with_suffix(".private"))
                prior=read(old.with_suffix(".private"))
                for d,row in tape.items():
                    for first,other in (("opening","opening"),("other","aside"),("replace","change")):
                        assert row[first]==prior[d][other]
                    for key,earlier in (("immediate","choice"),("later","delayed"),
                                      ("change","revision"),("object","object"),("continue","line")):
                        assert row[key]==prior[d][earlier]["direct"]
        elif name in OLD:
            old=h/("v2longviewfade"+a+str(i))/(name+".json")
            if old.exists():
                assert read(old)["sha256"]==digest(old.with_suffix(".private"))
                assert tape==read(old.with_suffix(".private"))
    return doc["data"]["totals"]


def finalize(p,cfg):
    refs={k:digest(p/(k+".json")) for k in PANELS+OLD}
    return dict(settings=digest(p/"settings.json"),receipt=conf(cfg),parts=refs)


@torch.inference_mode()
def run(h,a,i,k,mode):
    r,port,source=inherited(h,a,i,k)
    cfg=settings(h,a,i,k,source)
    p=folder(h,a,i,k)
    if mode=="openings":
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    if mode=="restart":
        done=read(p/"result.json")
        assert done==finalize(p,cfg)
        checks={}
        for panel,d,example in RESTART:
            base,meta=paper(p,panel,cfg)
            t,m=play(r,port.mask,i,panel,(d,example))
            assert len(t)==len(m)==1
            q=str(d)
            assert t[q]=={k:base[q][k] for k in ("opening",*NOTES,example)}
            assert m[q]=={k:meta["trace"][q][k] for k in t[q]}
            checks[panel]=signature([t,m])
        status=dict(result=digest(p/"result.json"),restored=checks,
                    prompts=len(RESTART)*N,confirmed=len(RESTART)*N*(2+len(NOTES)))
        if not (p/"restart.json").exists():
            store(p/"restart.json",status)
        assert read(p/"restart.json")==status
        print(a,i,k,"replayed",status["confirmed"],flush=True)
        return
    for name in PANELS if mode=="openings" else OLD:
        result=sample(h,a,i,k,p,name,r,port.mask,cfg)
        print(a,i,k,name,*([result[u] for u in
            ("valid","immediate","later","item","edit","both_recall","both_whole","passed")]
            if name in PANELS else [result]),flush=True)
    if mode=="retention":
        done=finalize(p,cfg)
        if not (p/"result.json").exists():
            store(p/"result.json",done)
        assert done==read(p/"result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=CONDITIONS)
    parser.add_argument("mode",choices=(*LEVELS,"restart"))
    run(**vars(parser.parse_args()))
