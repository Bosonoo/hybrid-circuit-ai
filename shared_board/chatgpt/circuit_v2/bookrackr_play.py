"""BOOKRACKR verified execution. A page is visible on request only. The examiner replays extra branches separately."""
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrackr_fit as fit
import bookrack_run as previous
import bookrackr_cases as revision
import bookrack_measure as metrics
import closeread_run as extent
from bookrackr_fit import cell
from bookrack_fit import (t,read,store,signature,digest,PARENTS,source,N,original)
from bookrack_cases import DRAFT,NOTE,WAIT,FITS
from foreleaf_run import fingerprint
from foldback_cases import excerpt

FILES=tuple(dict.fromkeys(("bookrackr_play","bookrackr_run","bookrack_run","bookrack_measure",*fit.CODE)))
CHUNKS=("test0","test1","extra0","extra1","single0","single1","return0","return1")


def folder(h,a,i):
    return h/("v2bookrackrplay"+a+str(i))


def settings(h,a,i,get=read):
    p=fit.folder(h,a,i)
    cfg=fit.settings(h,a,i,get)
    doc=fit.reference(p,cfg,get)
    assert get(p/"restart.json")==fit.proof(p,doc)
    q=extent.folder(h,a,i)
    assert get(q/"restart.json")==extent.proof(q,get(q/"result.json"))
    check=previous.folder(h,a,i)
    assert get(check/"restart.json")==previous.proof(check,get(check/"result.json"))
    return dict(actor=a,seed=i,control=digest(check/"restart.json"),seal=t.lock(),learned=digest(p/"restart.json"),
        baseline=digest(q/"restart.json"),code={j:digest(Path(__file__).with_name(j+".py")) for j in FILES},
        torch=str(torch.__version__),words=8,batch=N,cap=12,sentence=64)


class Pages:
    """Two simulated sheets. Cache measurements inside a single frozen history only."""
    def __init__(self,light,tiles,sheets):
        self.light,self.tiles,self.sheets=light,tiles,sheets
        self.ready={}
        self.receipts={}

    def see(self,j,m):
        assert m in (DRAFT,NOTE)
        key=str(m)+"_"+str(j)
        if key not in self.ready:
            import numpy as np
            chars=excerpt(self.sheets[m][j],"own",j)
            z=source.base.library.observation(self.light,self.tiles,j,chars)
            ok=z is not None
            if not ok:
                z=np.empty(0,dtype=np.int16)
            self.ready[key]=z
            self.receipts[key]=dict(image=signature(chars),signals=signature(z.tolist()),
                        visible=int(ok),exact=int(ok and z.tolist()==[ord(q)-32 for q in chars]))
        return self.ready[key]


def issue(w,start,inputs,order,display,cap):
    calls=[]
    def see(j,m):
        calls.append((j,m))
        return display.see(j,m)
    boot=cell.read(w,inputs,order,see)
    assert calls==[(j,m) for j,m in enumerate(order) if m!=WAIT]
    replies,after=source.base.decode_batch(w,boot,w.port.mask,None,cap,True)
    assert fingerprint(inputs[1])==start
    return replies,fingerprint(after)


def question(w,weights,state,questions,display,cap,granted,restart):
    # The actor receives only the history and the question. The designated source
    # participates only in an isolated examiner branch after the measured answer.
    features=fit.rows(w.pins,questions)
    assert cell is fit.cell
    votes={k:cell.policy(features,weights,k) for k in FITS}
    orders={k:answers for k,(answers,_) in votes.items()}
    prior=fingerprint(state)
    _,start=w.proposed(state,questions)
    stable=fingerprint(start[1])
    output={}
    bodies={}
    def run(key):
        output[key],bodies[key]=issue(w,stable,start,orders[key],display,cap)
        assert fingerprint(state)==prior
    run("ordered")
    if restart:
        return dict(answer=output["ordered"],body=bodies["ordered"],action=orders["ordered"])
    for j,k in enumerate(metrics.FIXED):
        orders[k]=[j]*N
        run(k)
    orders["granted"]=[granted]*N
    orders["opposite"]=[1-z if z!=WAIT else WAIT for z in orders["ordered"]]
    # Once all three granted branches have actually run, use them to score
    # counterfactual decisions on that same list of independent starts.
    for k in ("uniform","shuffled","granted","opposite"):
        output[k]=[output[metrics.FIXED[m]][j] for j,m in enumerate(orders[k])]
    data=dict(signals={k:[signature(x.tolist()) for x in y] for k,(_,y) in votes.items()},
              actions=orders,output=output,bodies=bodies,screen=dict(display.receipts),
              stimulus=[signature(q) for q in questions])
    metrics.check(data)
    return data


def conflict(world,group,restart,fresh):
    w,light,tiles,weights=world
    cases=t.content()
    idx=range(group*N,(group+1)*N)
    pages=[[z[j]["page"] for j in idx] for z in cases]
    doc=Pages(light,tiles,pages)
    # A short, teacher-supplied account in both voices is a separate diagnostic.
    # The stored history for this exercise is never reused by an actual author.
    entries=[[0,1,*w.reader.tokens(note),3,2,*w.reader.tokens(story),3]
             for story,note in zip(*pages,strict=True)]
    _,state=w.reader.advance(entries)
    out={}
    for role in t.ROLES:
        for who in (DRAFT,NOTE):
            frames=revision.HELD if fresh else revision.old.HELD
            q=[t.ask(frames[j%8],role,who,j) for j in idx]
            out[role+str(who)]=question(w,weights,state,q,doc,12,who,restart)
    return out


def reference(h,a,i,v,d,get=read):
    q=source.ending.original(h,a,i,"open")/(v+".json")
    assert get(q)["proof"]==digest(q.with_suffix(".private"))
    stories=read(q.with_suffix(".private"))
    out=[]
    for p in (original.folder(h,a,i,"open"),extent.folder(h,a,i)):
        ref=p/(v+str(d)+".json")
        assert digest(ref.with_suffix(".private"))==get(ref)["proof"]
        out.append(read(ref.with_suffix(".private")))
    return stories,out[0]["real"],out[1]["answers"]


def natural(h,a,i,world,v,d,restart):
    w,light,tiles,weights=world
    block,z,docs,pages,_=original.sources(h,a,i,"open",v,d)
    entry=original.src.key(z)
    first=original.task.texts(v,docs[d],original.c.cases(v))
    assert first["own"]==pages[d]
    view=Pages(light,tiles,[first["own"],first["request"]])
    out={}
    for label in t.LABELS:
        for role in t.NATURAL:
            question_text=t.natural(v,label)[role]
            out[label+"_"+role]=question(w,weights,z[1],[question_text]*N,view,
                                 64 if role=="line" else 12,t.source(role),restart)
            assert entry==original.src.key(z)
    if not restart:
        out["older"]={q:[x["access"] for x in block[q]["contacts"]] for q in t.NATURAL}
    return out



def crosscheck(h,a,i,key,data,get=read):
    """Compare actual opposite routes to calibration. No intervention on the model."""
    if key.startswith(("test","extra")):
        info=get(fit.folder(h,a,i)/"result.json")
        checks=info["extra" if key.startswith("extra") else "checks"]
        index={(x["role"],x["j"],x["version"]):x for x in checks if x["kind"]=="matched"}
        assert len(index)==72
        for role in t.ROLES:
            for source_id,keyname in ((DRAFT,"first"),(NOTE,"second")):
                answers=data[role+str(source_id)]
                for j in range(N):
                    for mode in FITS:
                        v=index[role,(int(key[-1])*N+j)%8,mode]
                        assert answers["actions"][mode][j]==v[keyname]
    # The first deployment attempt was miswired. Its separately executed
    # fixed branches are retained only to verify identical examiner controls.
    import bookrackr_run as earlier
    path=earlier.folder(h,a,i)/(key+".private")
    if path.with_suffix(".json").is_file():
        assert get(path.with_suffix(".json"))["proof"]==digest(path)
        old=read(path)
        assert old.keys()==data.keys()
        for name,item in data.items():
            if name=="older":
                assert old[name]==item
                continue
            other=old[name]
            for prop in ("stimulus","screen"):
                assert item[prop]==other[prop]
            for arm in metrics.FIXED:
                assert item["output"][arm]==other["output"][arm]
                assert item["bodies"][arm]==other["bodies"][arm]
            assert item["output"]["granted"]==other["output"]["granted"]

def verify(h,a,i,key,data,get=read):
    crosscheck(h,a,i,key,data,get)
    k=int(key[-1])
    if key.startswith(("test","extra")):
        return metrics.conflicts(data,k)
    return metrics.transfer(data,key[:-1],k,*reference(h,a,i,key[:-1],k,get))


def finish(blocks,setup,fit_result,baseline,control):
    first,second=[sum([x["rows"] for x in rows],[]) for rows in (blocks[:2],blocks[4:])]
    extra=sum([x["rows"] for x in blocks[2:4]],[])
    a=metrics.conclude(first,second,fit_result)
    b=metrics.conclude(extra,second,dict(total=fit_result["new"]))
    assert a["replies"]==b["replies"]
    def successes(rows,arm):
        return sum(z["both"] for z in rows["contrasts"] if z["arm"]==arm)
    out={}
    for key in ("ordered","uniform"):
        out[key]=int(fit_result["total"]["ordered"]["matched"]>=4+control["total"][key]["matched"]
                    and successes(a,"ordered")>=successes(baseline,key)+2)
    out["all"]=int(a["gate"]["pass"] and b["gate"]["pass"] and all(out.values()))
    return dict(setup=signature(setup),records=signature(blocks),**a,
                unseen=b["contrasts"],additional=b["gate"],difference=out)


def proof(p,result):
    return dict(source=digest(p/"result.json"),rows=(4*6+4*8)*N,
             restored=result["records"],decision=result["difference"])


@torch.inference_mode()
def run(h,a,i,restart):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    setup=settings(h,a,i)
    if not restart and not (p/"settings.json").exists():
        store(p/"settings.json",setup)
    assert setup==read(p/"settings.json")
    weights,course=fit.load(fit.folder(h,a,i),fit.settings(h,a,i))
    world=(*original.models(h,a,i,"open")["real"],weights)
    blocks=[]
    for key in CHUNKS:
        dest=p/(key+".json")
        private=dest.with_suffix(".private")
        if restart or not dest.exists():
            clock=time.monotonic()
            d=int(key[-1])
            data=(conflict(world,d,restart,key.startswith("extra")) if key.startswith(("test","extra")) else
                  natural(h,a,i,world,key[:-1],d,restart))
            if restart:
                frozen=read(private)
                for q,v in data.items():
                    prior=frozen[q]
                    assert v==dict(answer=prior["output"]["ordered"],action=prior["actions"]["ordered"],
                            body=prior["bodies"]["ordered"])
            else:
                rows=verify(h,a,i,key,data)
                if not private.exists():
                    source.private(private,data)
                assert read(private)==data
                store(dest,dict(chunk=key,proof=digest(private),rows=rows))
            print(a,i,key,restart,round(time.monotonic()-clock,2),flush=True)
        record=read(dest)
        assert record["proof"]==digest(private)
        crosscheck(h,a,i,key,read(private))
        blocks.append(record)
    result=finish(blocks,setup,course,read(previous.folder(h,a,i)/"result.json"),
                     read(previous.fit.folder(h,a,i)/"result.json"))
    if not restart and not (p/"result.json").exists():
        store(p/"result.json",result)
    assert read(p/"result.json")==result
    if restart:
        check=proof(p,result)
        if not (p/"restart.json").exists():
            store(p/"restart.json",check)
        assert read(p/"restart.json")==check
    print(a,i,result["gate"],result["additional"],result["difference"],[x for x in result["replies"] if x["arm"]=="ordered"],flush=True)


if __name__=="__main__":
    run(**fit.args())
