"""INKSTOP. One learned release choice, without supplying question type to the actor."""
from pathlib import Path
import sys
import time
from collections import defaultdict
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkstop_cell as c
import bookrackr_play as p
import wordlens_run as study
from bookrackr_play import (t,fit,signature,digest,store,read,original,source,N,
                            CHUNKS,PARENTS,fingerprint,WAIT)
from wordlens_run import exact,score

ARMS=c.MODES+c.CONTROLS
FILES=tuple(dict.fromkeys(("inkstop_cell","inkstop_run","wordlens_run","wordlens_cell",
                          *study.FILES,*p.FILES)))
WORD=12
SENTENCE=64


def folder(h,a,i):
    return h/("v2inkstop"+a+str(i))


def protocol():
    return signature([t.lock(),p.revision.lock(),WORD,SENTENCE,c.GAIN,c.RELEASE,
                   ARMS,CHUNKS,[8,2,4,8,8,12,2]])


def spec(h,a,i,get=read):
    q=p.folder(h,a,i)
    cfg=get(q/"settings.json")
    assert cfg==p.settings(h,a,i,get)
    assert get(q/"restart.json")==p.proof(q,get(q/"result.json"))
    fitrec=get(fit.folder(h,a,i)/"result.json")
    return dict(actor=a,seed=i,parent=digest(q/"restart.json"),choice=cfg["learned"],
        version=protocol(),old_idle=fitrec["total"]["ordered"]["idle"],
        new_idle=fitrec["new"]["ordered"]["idle"],torch=str(torch.__version__),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def actor(writer,weights,state,prompts,see):
    # Cue only before the decision. No slots, word labels or endpoint identities.
    x=fit.rows(writer.pins,prompts)
    order,signals=p.cell.policy(x,weights,"ordered")
    assert fit.cell is p.cell
    _,stage=writer.proposed(state,prompts)
    fetch=[]
    def display(j,k):
        fetch.append((j,k))
        return see(j,k)
    observation=c.read(writer,stage,order,display)
    assert fetch==[(j,k) for j,k in enumerate(order) if k!=WAIT]
    return stage,observation,order,signals


def run_trials(h,a,i,world,weights,key,restart):
    root=p.folder(h,a,i)
    ref=root/(key+".private")
    assert digest(ref)==read(root/(key+".json"))["proof"]
    prior=read(ref)
    w=world[0]
    data=[]
    for version,v,r,o,block,state,q,view,terms,meta in study.blocks(h,a,i,world,key):
        record=prior[block]
        start=fingerprint(state)
        stage,context,orders,signals=actor(w,weights,state,q,view.see)
        assert record["stimulus"]==[signature(x) for x in q]
        assert record["actions"]["ordered"]==orders
        assert record["signals"]["ordered"]==[signature(x.tolist()) for x in signals]
        for j,m in enumerate(orders):
            if m!=WAIT:
                z=str(m)+"_"+str(j)
                assert view.receipts[z]==record["screen"][z]
        _,raw,permit=context
        pending=fingerprint(stage[1])
        returns=c.free(raw,"elect").tolist()
        y={}
        hashes={}
        n=SENTENCE if r=="line" else WORD
        for arm in (("elect",) if restart else ("elect","return","finish")):
            # The examiner's maximum response window is the original protocol for
            # this branch. Without an extra instruction there is no visible budget.
            boot=c.deliver(w.field,stage,context,arm)
            y[arm],after=source.base.decode_batch(w,boot,w.port.mask,None,n,True)
            hashes[arm]=fingerprint(after)
            assert pending==fingerprint(stage[1]) and start==fingerprint(state)
        if not restart:
            assert y["return"]==record["output"]["ordered"] and hashes["return"]==record["bodies"]["ordered"]
            assert y["elect"]==[y["return" if back else "finish"][j] for j,back in enumerate(returns)]
            y["reverse"]=[y["finish" if back else "return"][j] for j,back in enumerate(returns)]
            y.update({k:record["output"][k] for k in c.CONTROLS})
        for j in range(N):
            detail=dict(panel=v,version=version,draw=int(key[-1]),j=j,role=r,source=o,
                contact=orders[j],same=int(orders[j]==o),looks=int(permit[j]),back=int(returns[j]),
                release=float(raw.release[j]),level=float(raw.level[j]),
                query=record["stimulus"][j],choice=record["signals"]["ordered"][j],
                body=hashes["elect"],start=start)
            for k,rows in y.items():
                x=rows[j]
                good=exact(x,terms[j]) if meta is None else score(meta[j][0],r,x,*meta[j][1:])[0]
                detail[k]=dict(hit=good,one=exact(x,terms[j]),stop=int(x["reason"]=="end"),
                     length=len(x["ids"]),text=signature(x))
            data.append(detail)
    return data


def roll(rows,cfg):
    assert len(rows)==672
    categories=defaultdict(list)
    joint=defaultdict(dict)
    opposing=defaultdict(list)
    for z in rows:
        assert z["elect"]==z["return" if z["back"] else "finish"]
        assert z["reverse"]==z["finish" if z["back"] else "return"]
        key=z["version"]
        categories[key,z["role"]].append(z)
        if z["panel"]=="conflict":
            opposing[key,z["role"],z["draw"],z["j"]].append(z)
        else:
            joint[key,z["panel"],z["draw"],z["j"]][z["role"]]=z
    assert len(opposing)==144 and len(joint)==96 and all(len(v)==4 for v in joint.values())
    table=[]
    replies=[]
    for (version,r),group in categories.items():
        assert len(group)==48
        for arm in ARMS:
            y=dict(version=version,role=r,arm=arm,n=len(group))
            baseline="return"
            first=[z[baseline]["hit"] for z in group]
            second=[z[arm]["hit"] for z in group]
            both=-1
            if version in ("test","extra"):
                sets=[d for (u,m,_,_),d in opposing.items() if u==version and m==r]
                assert len(sets)==24 and all(len(batch)==2 for batch in sets)
                both=sum(all(y[arm]["hit"] for y in d) for d in sets)
            repairs=sum(b*(1-a) for a,b in zip(first,second,strict=True))
            harm=sum(a*(1-b) for a,b in zip(first,second,strict=True))
            table.append(dict(**y,hit=sum(second),gain=repairs,hurt=harm,paired=both,
                requests=len({z["query"] for z in group}),
                said_one=sum(z[arm]["one"] for z in group),stopped=sum(z[arm]["stop"] for z in group),
                elected_return=sum(z["back"] for z in group),looks=sum(z["looks"] for z in group),
                proper=sum(z["same"] for z in group),ready=sum(z["level"]>0 for z in group)))
    for (v,a,d,j),batch in joint.items():
        for k in ARMS:
            result={r:z[k]["hit"] for r,z in batch.items()}
            replies.append(dict(version=v,panel=a,draw=d,j=j,arm=k,**result,
                  words=sum(result[r] for r in t.ROLES),total=sum(result.values()),all=int(all(result.values()))))
    gates=[]
    for v in ("earlier","new"):
        def count(k,measure):
            return sum(x[measure] for x in replies if x["arm"]==k and x["version"]==v)
        g=dict(version=v,words=count("elect","words")-count("return","words"),
              lines=count("elect","line")-count("return","line"),complete=count("elect","all"),
              over_finish=count("elect","line")-count("finish","line"),
              over_reverse=count("elect","total")-count("reverse","total"))
        gates.append(dict(**g,passed=int(g["words"]>=8 and g["lines"]>=-2 and
                 g["complete"]>=4 and min(g["over_finish"],g["over_reverse"])>=8)))
    other=min(x["paired"] for x in table if x["arm"]=="elect" and x["paired"]>=0)
    idle=min(cfg["old_idle"],cfg["new_idle"])
    grade=int(all(z["passed"] for z in gates) and other>=12 and idle>=22)
    return dict(marks=table,groups=replies,gates=gates,minimum=other,idle=idle,passed=grade)


def replay(rows):
    return [{k:v for k,v in row.items() if k not in ARMS or k=="elect"} for row in rows]


def finish(cfg,parts):
    return dict(settings=signature(cfg),records=signature(parts),
                **roll(sum([part["rows"] for part in parts],[]),cfg))


def receipt(q,result,parts):
    return dict(source=digest(q/"result.json"),rows=672,
        restored=signature([replay(part["rows"]) for part in parts]),decision=result["passed"])


@torch.inference_mode()
def run(h,a,i,restart):
    q=folder(h,a,i)
    q.mkdir(exist_ok=True)
    cfg=spec(h,a,i)
    if not (q/"settings.json").exists() and not restart:
        store(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    weights,_=fit.load(fit.folder(h,a,i),fit.settings(h,a,i))
    world=original.models(h,a,i,"open")["real"]
    parts=[]
    for k in CHUNKS:
        clock=time.monotonic()
        path=q/(k+".json")
        src=p.folder(h,a,i)/(k+".json")
        if restart or not path.is_file():
            rows=run_trials(h,a,i,world,weights,k,restart)
            if restart:
                assert replay(read(path)["rows"])==rows
            else:
                store(path,dict(chunk=k,parent=digest(src),config=signature(cfg),rows=rows))
        part=read(path)
        assert part["chunk"]==k and part["parent"]==digest(src) and part["config"]==signature(cfg)
        parts.append(part)
        print(a,i,k,restart,len(part["rows"]),round(time.monotonic()-clock,2),flush=True)
    result=finish(cfg,parts)
    path=q/"result.json"
    if not path.exists() and not restart:
        store(path,result)
    assert read(path)==result
    if restart:
        check=receipt(q,result,parts)
        if not (q/"restart.json").exists():
            store(q/"restart.json",check)
        assert read(q/"restart.json")==check
    print(a,i,restart,result["gates"],result["minimum"],flush=True)


if __name__=="__main__":
    run(**fit.args())
