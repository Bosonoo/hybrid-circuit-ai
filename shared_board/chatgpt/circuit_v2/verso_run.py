"""VERSO. Hold the prior page choice fixed and change only the fitted visual word contact."""
from pathlib import Path
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verso_fit as fit
from verso_fit import (base,ex,source,task,read,store,digest,signature,PARENTS,COURSES,N)
from recto_run import c,ending,src,DOUBLES,LIMIT
from midstream_cases import clean
from turnpage_cell import Return

KINDS=("old",*ex.MODES)
PATHS=("own","chosen","direct","other","blank")


def folder(h,a,i,k):
    return h/("v2versoread"+k+a+str(i))


def config(h,a,i,k,get=read):
    p=fit.folder(h,a,i,k)
    cfg=get(p/"settings.json")
    assert cfg==fit.config(h,a,i,k,get)
    old=get(p/"result.json")
    assert old["config"]==signature(cfg)
    assert get(p/"restart.json")==dict(result=digest(p/"result.json"),pairs=old["panels"],n=576)
    return dict(actor=a,seed=i,course=k,practice=digest(p/"settings.json"),
         pairs=digest(p/"result.json"),restored=digest(p/"restart.json"),
         method=ex.lock(),version=digest(Path(__file__)),routes=list(PATHS),kinds=list(KINDS),
         code=[digest(Path(__file__).with_name(f+".py")) for f in base.source.FILES])


def models(h,a,i,k):
    p=fit.folder(h,a,i,k)
    body,light,tiles=fit.world(h,a,i,k)
    return {mode:(source.base.Select(body.reader,body.port,body.pins,
              Return(fit.restore(p,read(p/"settings.json"),mode)),body.polarity),light,tiles)
              for mode in ex.MODES}


def observed(writer,stage,what,permit,display,view):
    # Decisions arrived before the display. Identical views are cached only
    # inside this saved history for paired interventions.
    calls=[]
    def see(j):
        calls.append(j)
        return display.read(view,j)
    boot=writer.admit(stage,torch.tensor(permit,dtype=torch.bool),see)
    assert calls==[j for j,on in enumerate(permit) if on]
    out,_=source.base.decode_batch(writer,boot,writer.port.mask,None,64 if what=="line" else 12,True)
    return out


def sources(h,a,i,k,v,d):
    q=source.folder(h,a,i,k)
    p=ending.original(h,a,i,k)
    r=ending.folder(h,a,i,k)
    previous,block=source.verify(q,p,r,read(q/"settings.json"),v,d)
    z=ending.read_state(ending.at(r,v,d),block["name"]["initial"])
    docs=read(p/(v+".private"))
    pages=[task.texts(v,u,c.cases(v))["own"] for u in docs]
    return block,z,docs,pages,previous


def answer(world,question,stage,flags,display,prior,restore):
    writer=world[0]
    if restore:
        return {"chosen":observed(writer,stage,question,flags,display,"own")}
    replies={"direct":prior["direct"]}
    for key in ("own","other","blank"):
        replies[key]=observed(writer,stage,question,[True]*N,display,key)
    assert replies["blank"]==replies["direct"]
    replies["chosen"]=[replies["own" if on else "direct"][j] for j,on in enumerate(flags)]
    return replies


def score(v,d,docs,block,prior,output):
    data=[]
    by={(y["j"],y["target"]):y for y in prior}
    for what in task.ROLES:
        prev=block[what]
        for j,t in enumerate(c.cases(v)):
            who,twin=(c.named(v,t,docs[side][j]) for side in (d,1-d))
            distinct=bool(who and twin and who!=twin)
            old=c.old(docs[d][j])
            live=bool(prev["contacts"][j]["access"])
            original=by[j,what]
            for mode in KINDS:
                response=prev["answers"] if mode=="old" else output[mode][what]
                votes={path:c.score(t,what,response[path][j],who,twin,old) for path in PATHS}
                direct=votes["direct"][0]
                assert direct==original["direct"]
                for path in PATHS:
                    take=live if path=="chosen" else path!="direct"
                    got,alt,copy=votes[path]
                    strict=int(path in ("chosen","own") and take and distinct and got and not direct
                         and what in c.PRIMARY and not votes["blank"][0] and votes["other"][1]
                         and prev["read"]["own"][j]["exact"] and prev["read"]["other"][j]["exact"])
                    earlier=original["values"][path]
                    if mode=="old":
                        assert (strict,got)==(earlier["strict"],earlier["correct"])
                    r=response[path][j]
                    words=clean(r["text"])
                    named=int(bool(who and who.casefold() in words))
                    mentions_job=int(t["job"] in words)
                    mentions_item=int(t["item"] in words)
                    data.append(dict(panel=v,draw=d,what=what,j=j,kind=mode,path=path,
                        correct=got,strict=strict,repair=got*(1-direct),harm=(1-got)*direct,
                        lost=earlier["strict"]*(1-strict),gain=got*(1-earlier["correct"]),
                        spoiled=earlier["correct"]*(1-got),repeated=copy,visits=int(take),
                        utility10=10*got-int(take),name=named,job=mentions_job,item=mentions_item,
                        all_three=named*mentions_job*mentions_item,stopped=int(r["reason"]=="end"),
                        matched=signature(r)))
    return data


def panel(h,a,i,k,worlds,v,d,restart):
    block,z,docs,pages,prior=sources(h,a,i,k,v,d)
    identity=src.key(z)
    signals=[]
    output={m:{} for m in ex.MODES}
    for mode,world in worlds.items():
        writer,light,tiles=world
        if not restart:
            fields,seen=base.page_signals(world,v,d,docs,block)
            for origin,view in fields.items():
                for what,rows in view.items():
                    for j,r in enumerate(rows):
                        # wrong_name is the old writer's decision. Do not
                        # attribute it to a changed contact.
                        signals.append(dict(panel=v,draw=d,j=j,what=what,kind=mode,
                           source=origin,**{key:val for key,val in r.items() if key!="wrong_name"}))
        display=source.Display(light,tiles,d,pages)
        for what in task.ROLES:
            x,stage=writer.proposed(z[1],[c.prompts(v)[what]]*N)
            assert [signature(y.tolist()) for y in x]==[m["proposal"] for m in block[what]["contacts"]]
            flags=[bool(m["access"]) for m in block[what]["contacts"]]
            output[mode][what]=answer(world,what,stage,flags,display,block[what]["answers"],restart)
            assert identity==src.key(z)
        if not restart:
            for name in ("own","other","blank"):
                assert [display.info[name,j] for j in range(N)]==block["name"]["read"][name]
    if restart:
        return output
    rows=score(v,d,docs,block,prior,output)
    return output,rows,signals


def finish(results,locked,pairs):
    data=[u for r in results for u in r["data"]]
    info=[u for r in results for u in r["contact"]]
    assert len(data)==2880 and len(info)==768 and len(results)==4
    scores=[]
    for mode in KINDS:
        for path in PATHS:
            for what in (*task.ROLES,"all"):
                rows=[r for r in data if what in ("all",r["what"]) and r["kind"]==mode and r["path"]==path]
                assert len(rows)==(192 if what=="all" else 48)
                fields=("correct","strict","repair","harm","lost","gain","spoiled","repeated","visits",
                       "utility10","name","job","item","all_three","stopped")
                scores.append(dict(kind=mode,path=path,what=what,n=len(rows),
                              **{key:sum(r[key] for r in rows) for key in fields}))
    summaries=[]
    for m in ex.MODES:
        for origin in task.SOURCE:
            for w in task.ROLES:
                group=[r for r in info if r["source"]==origin and r["kind"]==m and r["what"]==w]
                assert len(group)==48
                summaries.append(dict(kind=m,source=origin,what=w,n=48,
                   **{key:sum(r[key] for r in group) for key in ("stopped","reader_on",
                        "name_top","spelling","strongest","eligible","light")}))
    return dict(locked=locked,blocks=signature(results),scores=scores,visibility=summaries,
                 preliminary=ex.decision(pairs,scores,0))


def proof(q,doc,pairs):
    return dict(source=digest(q/"result.json"),blocks=doc["blocks"],same={m:192 for m in ex.MODES},
         decision=ex.decision(pairs,doc["scores"],192))


@torch.inference_mode()
def run(h,a,i,k,restart=False):
    dest=folder(h,a,i,k)
    dest.mkdir(exist_ok=True)
    cfg=config(h,a,i,k)
    ref=dest/"settings.json"
    if not restart and not ref.exists():
        store(ref,cfg)
    assert read(ref)==cfg
    worlds=models(h,a,i,k)
    pairs=read(fit.folder(h,a,i,k)/"result.json")["paired"]
    results=[]
    for v in task.SPLIT:
        for d in DOUBLES:
            path=dest/(v+str(d)+".json")
            private=path.with_suffix(".private")
            if restart or not path.exists():
                clock=time.monotonic()
                if restart:
                    prior=read(private)
                    now=panel(h,a,i,k,worlds,v,d,True)
                    for mode,branch in now.items():
                        for what,contact in branch.items():
                            assert contact["chosen"]==prior[mode][what]["chosen"]
                else:
                    new,rows,signals=panel(h,a,i,k,worlds,v,d,False)
                    if not private.exists():
                        source.private(private,new)
                    assert new==read(private)
                    store(path,dict(panel=v,draw=d,proof=digest(private),data=rows,contact=signals))
                print(a,i,k,v,d,restart,round(time.monotonic()-clock,2),flush=True)
            block=read(path)
            assert digest(private)==block["proof"]
            results.append(block)
    doc=finish(results,digest(ref),pairs)
    if not restart and not (dest/"result.json").exists():
        store(dest/"result.json",doc)
    assert read(dest/"result.json")==doc
    if restart:
        p=proof(dest,doc,pairs)
        if not (dest/"restart.json").exists():
            store(dest/"restart.json",p)
        assert read(dest/"restart.json")==p
    print(a,i,k,restart,read(dest/"restart.json")["decision"] if restart else doc["preliminary"],flush=True)


if __name__=="__main__":
    run(**fit.args())
