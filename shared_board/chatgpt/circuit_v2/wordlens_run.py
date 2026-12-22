"""WORDLENS. Reproduce a granted source, then change one read operation at a time."""
from pathlib import Path
import sys
import time
from collections import defaultdict
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordlens_cell as lens
import bookrackr_run as b
import bookrackr_play as deployed
from bookrackr_run import (read,store,digest,signature,original,PARENTS,source,t,revision,
                N,CHUNKS,DRAFT,NOTE,fingerprint,Pages)
from foreleaf_cases import named,score,old
from recto_cases import goal
from midstream_cases import exact

FILES=tuple(dict.fromkeys(("wordlens_cell","wordlens_run","recto_cases",
                    "marginaliar_release","midstream_cases",*b.FILES,*deployed.FILES)))


def folder(h,a,i):
    return h/("v2wordlens"+a+str(i))


def controls(a,i):
    # Only independently forced pages are used. The first trial preserves
    # the receipts of the original examiner. The calibrated execution checks
    # every one of its fixed replies and post-reply states against these.
    return b if (a,i)==("onceballadlarge",1) else deployed


def spec(h,a,i,get=read):
    b=controls(a,i)
    p=b.folder(h,a,i)
    assert get(p/"settings.json")==b.settings(h,a,i,get)
    assert get(p/"restart.json")==b.proof(p,get(p/"result.json"))
    return dict(actor=a,seed=i,baseline=b.__name__,controls=signature([lens.ARMS,lens.REPLAY,CHUNKS,
         t.lock(),revision.lock(),lens.GAIN,lens.RELEASE,lens.LIMIT]),settings=digest(p/"settings.json"),
         receipt=digest(p/"restart.json"),torch=str(torch.__version__),
         code={m:digest(Path(__file__).with_name(m+".py")) for m in FILES})


def blocks(h,a,i,world,key):
    writer,light,tiles=world
    d=int(key[-1])
    v=key[:-1]
    if v in ("test","extra"):
        questions=t.HELD if v=="test" else revision.HELD
        idx=range(d*N,(d+1)*N)
        cases=t.content()
        pages=[[p[j]["page"] for j in idx] for p in cases]
        doc=Pages(light,tiles,pages)
        clues=[[0,1,*writer.reader.tokens(note),3,2,*writer.reader.tokens(story),3]
               for story,note in zip(*pages,strict=True)]
        _,state=writer.reader.advance(clues)
        for role in t.ROLES:
            for who in (DRAFT,NOTE):
                q=[t.ask(questions[j%8],role,who,j) for j in idx]
                terms=[cases[who][j][role] for j in idx]
                yield (v,"conflict",role,who,role+str(who),state,q,doc,terms,None)
        return
    block,z,docs,pages,_=original.sources(h,a,i,"open",v,d)
    tasks=original.c.cases(v)
    spoken=original.task.texts(v,docs[d],tasks)
    assert spoken["own"]==pages[d]
    doc=Pages(light,tiles,[spoken["own"],spoken["request"]])
    names=[named(v,u,x) for u,x in zip(tasks,docs[d],strict=True)]
    rival=[named(v,u,x) for u,x in zip(tasks,docs[1-d],strict=True)]
    meta=list(zip(tasks,names,rival,[old(u) for u in docs[d]],strict=True))
    for mode in t.LABELS:
        for role in t.NATURAL:
            q=[t.natural(v,mode)[role]]*N
            terms=[goal(role,u,name) for u,name in zip(tasks,names,strict=True)]
            yield (mode,v,role,t.source(role),mode+"_"+role,z[1],q,doc,terms,meta)


def test(h,a,i,world,key,restart):
    w=world[0]
    p=controls(a,i).folder(h,a,i)
    k=p/(key+".private")
    assert digest(k)==read(k.with_suffix(".json"))["proof"]
    earlier=read(k)
    data=[]
    for mode,v,r,o,u,state,q,view,goals,meta in blocks(h,a,i,world,key):
        prior=earlier[u]
        before=fingerprint(state)
        _,stage=w.proposed(state,q)
        body=fingerprint(stage[1])
        images=[view.see(j,o) for j in range(N)]
        assert all(view.receipts[str(o)+"_"+str(j)]==prior["screen"][str(o)+"_"+str(j)]
                   for j in range(N))
        assert prior["stimulus"]==[signature(x) for x in q]
        bank,raw,present,target,stats=lens.inspect(w,stage,images,o==DRAFT,goals)
        results=[]
        for j,row in enumerate(stats):
            assert set(row).isdisjoint(lens.ARMS)
            results.append(dict(mode=mode,panel=v,draw=int(key[-1]),role=r,source=o,j=j,
                    exact_eye=view.receipts[str(o)+"_"+str(j)]["exact"],**row))
        for arm in ((lens.REPLAY,) if restart else lens.ARMS):
            what=arm.split("_")[0]
            pick=lens.designate(shares=raw.evidence,goals=target,present=present,which=what)
            if what=="winner":
                assert pick.tolist()==[z["best"] for z in stats]
                assert torch.equal(pick,lens.designate(raw.evidence,~target,present,what))
            if what in ("marked","wrong"):
                selected=pick.ge(0)
                assert torch.equal(selected,target.any(1) if what=="marked" else
                                    target.any(1)&(present & ~target).any(1))
                assert (target[selected,pick[selected]]==(what=="marked")).all()
            reading=lens.replace(raw,bank,pick)
            start=lens.boot(w.field,stage,bank,reading,arm.endswith("_end"))
            text,after=source.base.decode_batch(w,start,w.port.mask,None,64 if r=="line" else 12,True)
            assert before==fingerprint(state) and body==fingerprint(stage[1])
            if arm=="blend":
                assert text==prior["output"]["granted"]
                assert fingerprint(after)==prior["bodies"][("draft","request")[o]]
            proof=fingerprint(after)
            for j,x in enumerate(text):
                good=exact(x,goals[j]) if meta is None else score(meta[j][0],r,x,*meta[j][1:])[0]
                result=dict(correct=good,ended=int(x["reason"]=="end"),length=len(x["ids"]),
                   one=exact(x,goals[j]),output=signature(x),row=int(pick[j]),state=proof)
                results[j][arm]=result
        data.extend(results)
    return data


def summary(rows):
    assert len(rows)==672
    bins=defaultdict(list)
    for z in rows:
        bins[z["mode"],z["role"]].append(z)
    out=[]
    for (mode,role),group in bins.items():
        assert len(group)==48
        y=dict(mode=mode,role=role,n=len(group),
            **{k:sum(x[k] for x in group) for k in ("exact_eye","visible","retained","width",
                       "strongest","first","stopword","valid")})
        for arm in lens.ARMS:
            def count(rule):
                return sum(int(rule(z,z[arm],z["blend"])) for z in group)
            gain=count(lambda z,v,q:v["correct"] and not q["correct"])
            loss=count(lambda z,v,q:q["correct"] and not v["correct"])
            ok=count(lambda z,v,q:v["correct"])
            assert ok==gain-loss+count(lambda z,v,q:q["correct"])
            def paired():
                pairs=defaultdict(list)
                for z in group:
                    pairs[z["draw"],z["j"]].append(z[arm]["correct"])
                assert len(pairs)==24 and all(len(x)==2 for x in pairs.values())
                return sum(all(x) for x in pairs.values())
            out.append(dict(**y,arm=arm,correct=ok,gain=gain,lost=loss,
                paired=paired() if mode in ("test","extra") else -1,
                on_top=count(lambda z,v,q:v["correct"] and z["strongest"]),
                shown=count(lambda z,v,q:v["correct"] and z["retained"]),
                mistakes_before=count(lambda z,v,q:not q["correct"] and not z["stopword"]),
                fails=count(lambda z,v,q:not q["correct"]),one=count(lambda z,v,q:v["one"]),
                stopped=count(lambda z,v,q:v["ended"])))
    return out


def verdict(lines):
    table={(x["mode"],x["role"],x["arm"]):x for x in lines}
    out=[]
    for m in ("test","extra","earlier","new"):
        def total(arm,k="correct",roles=t.ROLES):
            return sum(table[m,r,arm][k] for r in roles)
        n=total("blend","retained")
        reference=total("blend_end")
        eligibility=total("blend","strongest")
        close=total("blend_end","on_top")-total("blend","on_top")
        line=-1
        if m in ("earlier","new"):
            line=table[m,"line","blend"]["correct"]-table[m,"line","blend_end"]["correct"]
        a=total("marked_end","shown")
        z=total("wrong_end","shown")
        lift=total("marked_end")-reference
        out.append(dict(mode=m,present=n,positive=a,negative=z,eligible=eligibility,stop=close,
            loss_lines=line,added=lift,address=int(lift*100>=15*144),
            control=int(a*5>=4*n and z*10<n and n>0),
            stop_loss=int(eligibility>0 and close*10>=eligibility and line>=4) if line!=-1 else -1,
            before=total("blend","mistakes_before",("job","object")),
            failures=total("blend","fails",("job","object"))))
    return out


def replay(rows):
    return [{k:v for k,v in row.items() if k not in lens.ARMS or k==lens.REPLAY} for row in rows]


def result(cfg,parts):
    marks=summary(sum([part["rows"] for part in parts],[]))
    return dict(settings=signature(cfg),parts=signature(parts),marks=marks,decision=verdict(marks))


def proof(q,final,parts):
    return dict(source=digest(q/"result.json"),probe=lens.REPLAY,
       repeated=signature([replay(part["rows"]) for part in parts]),trials=672,settings=final["settings"])


@torch.inference_mode()
def run(h,a,i,restart):
    q=folder(h,a,i)
    q.mkdir(exist_ok=True)
    cfg=spec(h,a,i)
    world=original.models(h,a,i,"open")["real"]
    if not (q/"settings.json").exists() and not restart:
        store(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    parts=[]
    for k in CHUNKS:
        begin=time.monotonic()
        src=controls(a,i).folder(h,a,i)/(k+".json")
        path=q/(k+".json")
        if restart or not path.is_file():
            rows=test(h,a,i,world,k,restart)
            if restart:
                assert replay(read(path)["rows"])==rows
            else:
                store(path,dict(rows=rows,source=digest(src),chunk=k,settings=signature(cfg)))
        part=read(path)
        assert part["source"]==digest(src) and part["chunk"]==k and part["settings"]==signature(cfg)
        parts.append(part)
        print(a,i,k,restart,len(part["rows"]),round(time.monotonic()-begin,2),flush=True)
    final=result(cfg,parts)
    path=q/"result.json"
    if not path.exists() and not restart:
        store(path,final)
    assert read(path)==final
    if restart:
        audit=q/"restart.json"
        rec=proof(q,final,parts)
        if not audit.exists():
            store(audit,rec)
        assert read(audit)==rec
    print(a,i,restart,final["decision"],flush=True)


if __name__=="__main__":
    run(**b.fit.args())
