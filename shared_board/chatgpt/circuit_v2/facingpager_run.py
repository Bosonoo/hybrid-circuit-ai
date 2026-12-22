"""FACINGPAGER. Keep writer, question inputs and page charge. Change decision practice alone."""
from pathlib import Path
import json
import sys
import time
from shutil import disk_usage
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingpage_run as run
import facingpager_cases as task
from facingpage_run import signature,read,digest,parent,cell,keep,prior
from facingpager_cases import N,PARENTS,ASK,EXTEND,DEV,HELD,ORDER,SEED,LESSONS

LOCK="ef6213104799efe1773eb0cbbbbdfb7558bae98c647004179c11ea5ae76c6713"


def folder(h,a,i):
    return h/("v2facingpager"+a+str(i))


def config(h,a,i,get=read):
    assert task.lock()==LOCK and not sys.flags.optimize
    p=run.folder(h,a,i)
    cfg=get(p/"settings.json")
    assert cfg==run.config(h,a,i,get)
    assert get(p/"restart.json")==run.receipt(p)
    r=get(p/"result.json")
    assert r["settings"]==digest(p/"settings.json")
    assert r["parts"]==[digest(run.destination(p,t)) for t in run.ORDER]
    assert r["fit"]==digest(p/"contact.json") and r["gate"]==digest(p/"choice.json")
    previous=get(p/"choice.json")
    assert previous["seal"]==digest(p/"settings.json") and previous["read"]==r["fit"]
    return dict(actor=a,seed=i,lock=LOCK,code={n:digest(Path(__file__).with_name(n+".py"))
           for n in ("facingpager_run","facingpager_cases")},old=digest(p/"settings.json"),
           replay=digest(p/"restart.json"),results=digest(p/"result.json"),reader=r["fit"],prior=r["gate"],
           ticket=cfg["tickets"],order=signature(ORDER),random=SEED+i,gate_inputs=79,
           cost=cell.gain.COST,ridge=cell.gain.RIDGE,original_count=previous["n"],levels=list(LESSONS))


def old_part(path,meta,order,get=read):
    return run.verify(path,order,meta["old"],meta["reader"],
         meta["prior"] if order[0] in HELD else "",get)


def previous(path,meta,get=read):
    seq=[]
    for order in run.ORDER:
        if order[0] in DEV:
            seq.extend(old_part(path,meta,order,get)["examples"])
    earlier=get(path/"choice.json")
    assert len(seq)==meta["original_count"] and earlier["source"]==signature(seq)
    reference=cell.learn_gate(seq,task.old.SEED+meta["seed"])
    assert reference==earlier["weights"]
    return seq,reference


def exposure(data):
    sets={}
    counts={}
    for name,course in (("varied",ASK),("purpose",task.LEARN)):
        example=[]
        pieces=0
        for panel in DEV:
            for d in (0,1):
                for k in course:
                    z=data[panel,d,k]
                    examples=z["samples"]
                    example.extend(examples)
                    pieces+=sum(t["length"] for t in examples)
        sets[name]=[dict(j=t["j"],pre=t["pre"],gain=t["gain"]) for t in example]
        counts[name]=pieces
    return sets,counts


def fit_gate(initial,reference,data,i):
    sets,costs=exposure(data)
    assert len(initial)==len(sets["varied"])==len(sets["purpose"])
    assert [t["j"] for t in initial]==[t["j"] for t in sets["varied"]]==[t["j"] for t in sets["purpose"]]
    rnd=np.random.default_rng(SEED+i)
    sets["repeat"]=initial
    sets["sham"]=[dict(t,gain=int(s)) for t,s in zip(sets["purpose"],
               rnd.permutation([t["gain"] for t in sets["purpose"]]),strict=True)]
    coefs={}
    audit={}
    costs["repeat"]=sum(z["old_pieces"] for z in data.values())
    costs["sham"]=costs["purpose"]
    for name,extra in sets.items():
        weights=cell.learn_gate(initial+extra,SEED+i)
        coefs[name]=weights["choice"]
        if name=="purpose":
            selected=weights
        audit[name]=dict(n=len(extra),pieces=costs[name],won=sum(t["gain"]>0 for t in extra),
                 spoiled=sum(t["gain"]<0 for t in extra),proof=signature(extra),coeff=signature(weights["choice"]))
    coefs["prior"]=reference["choice"]
    coefs["wording"]=selected["wording"]
    coefs["confidence"]=selected["confidence"]
    assert set(coefs)==set(LESSONS)
    return dict(active=selected,all=coefs,exposure=audit,base=signature(initial))


def voltage(x,model):
    variants=cell.columns(x)
    powers={}
    for name,weights in model["all"].items():
        v=cell.gain.predict(variants.get(name,x),np.asarray(weights))
        assert np.isfinite(v).all()
        powers[name]=v
    return powers


def practice(active,state,panel,d,k,items,earlier,display,reader):
    queries=[t[0] for t in items]
    replies,x,_,_,proof=run.ask(active,state,display,d,queries,reader,None)
    assert set(replies)=={"sweep","direct"}
    tokens=lambda s:len(active[0].reader.tokens(s))
    samples=[]
    old_pieces=0
    for j,(text,labels,_,available,_) in enumerate(items):
        if available:
            a,b=[task.old.exact(replies[u][j],labels[d]) for u in ("direct","sweep")]
            samples.append(dict(j=j,pre=x[j].tolist(),gain=b-a,direct=a,free=b,length=tokens(text)))
            if k in ASK:
                old_pieces+=tokens(earlier[k][j][0])
    return dict(samples=samples,old_pieces=old_pieces,proof=signature(proof),
           questions=signature(queries),answers=signature(replies))


def assess(active,state,panel,d,k,items,display,reader,m,prior_obs):
    inputs=[u[0] for u in items]
    answers,x,s,extras,proof=run.ask(active,state,display,d,inputs,reader,m["active"])
    scores=voltage(x,m)
    assert np.array_equal(scores["purpose"],s["choice"])
    results=[]
    for j,item in enumerate(items):
        q=item[0]
        grams=signature(task.bag(q))
        pieces=signature(sorted(map(int,active[0].reader.tokens(q))))
        fields=dict(bag=grams,pieces=pieces,pre=signature(x[j].tolist()),
             views_self=display.info[d,j,"whole"]["frames"],views_peer=display.info[1-d,j,"whole"]["frames"])
        for name,z in scores.items():
            fields["voltage_"+name]=float(z[j])
            fields["choose_"+name]=int(z[j]>0.)
        t=task.old.entry(panel,d,task.goal(k),j,item,answers,fields,{})
        t["row"]["kind"]=k
        assert task.policy(t,"purpose")["scores"]==t["scores"]
        if prior_obs is not None:
            base=prior_obs["rows"][j]
            assert base["row"]["hidden"]==fields["pre"] and base["row"]["ask"]==t["row"]["ask"]
            assert base["row"]["choice"]==fields["choose_prior"]
            repeat=task.policy(t,"prior")
            for u in (*task.old.BASIC,"choice","redirect","denied"):
                assert repeat["scores"][u]==base["scores"][u]
        results.append(t)
    return dict(rows=results,seal=signature(proof),decision=signature(answers))


def verify(path,order,setup,fit,get=read):
    obs=get(run.destination(path,order))
    assert obs["order"]==list(order) and obs["fit"]==fit and obs["settings"]==setup
    v=obs["trial"]
    assert signature(v)==obs["proof"]
    panel,d,k=order
    if panel in DEV:
        assert not fit and len(v["samples"])<=N
        assert all(len(t["pre"])==79 and t["gain"]==t["free"]-t["direct"] for t in v["samples"])
    else:
        assert fit and len(v["rows"])==N
        for j,t in enumerate(v["rows"]):
            row=t["row"]
            assert (row["panel"],row["draw"],row["kind"],row["j"])==(*order,j)
            assert t["scores"]["direct"]==t["scores"]["blank"]==t["scores"]["denied"]
            assert task.policy(t,"purpose")["scores"]==t["scores"]
            for name in LESSONS:
                assert row["choose_"+name]==int(row["voltage_"+name]>0)
    return v


def finish(p,trials):
    return dict(settings=digest(p/"settings.json"),fit=digest(p/"fit.json"),
          measurements=[digest(run.destination(p,o)) for o in ORDER],**task.assess(trials))


def receipt(p):
    return dict(settings=digest(p/"settings.json"),fit=digest(p/"fit.json"),blocks=len(ORDER),
           original=digest(p/"result.json"),rows=2*len(HELD)*N*len(task.ALL))


@torch.inference_mode()
def execute(h,a,i,phase):
    assert phase in ("pilot","fit","all","again") and sys.flags.isolated and not sys.flags.optimize
    assert disk_usage(h).free>=15000000000
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    again=phase=="again"
    p=folder(h,a,i)
    if again:
        assert (p/"result.json").exists()
    p.mkdir(exist_ok=True)
    prior_path=run.folder(h,a,i)
    cfg=config(h,a,i)
    keep(p/"settings.json",cfg)
    seal=digest(p/"settings.json")
    initial,w=previous(prior_path,cfg)
    contact=read(prior_path/"contact.json")["fit"]
    active=parent.load(h,a,i,"open",read(parent.folder(h,a,i,"open")/"settings.json"))
    fit=""
    source=None
    train={}
    evaluated=[]
    for order in ORDER:
        panel,d,k=order
        if panel in HELD and not fit:
            model=fit_gate(initial,w,train,i)
            keep(p/"fit.json",dict(setup=seal,fit=model))
            fit=digest(p/"fit.json")
            print(a,i,"supplementary decisions",[(x,r["n"],r["won"],r["spoiled"]) for x,r in
                                         model["exposure"].items()],flush=True)
            if phase=="fit":
                return
        loc=run.destination(p,order)
        if again or not loc.exists():
            if again:
                assert loc.exists()
            if source!=(panel,d):
                state,books,_=prior.roots(h,a,i,"open",panel,d)
                display=run.Sweep(active,books)
                base=run.records(h,a,i,panel,books)
                menu=task.vary(panel,base)
                source=panel,d
            start=time.monotonic()
            if panel in DEV:
                result=practice(active,state,panel,d,k,menu[k],base,display,contact)
            else:
                origin=old_part(prior_path,cfg,order) if k in ASK else None
                result=assess(active,state,panel,d,k,menu[k],display,contact,model,origin)
            if again:
                assert result==verify(p,order,seal,fit)
            else:
                keep(loc,dict(order=list(order),settings=seal,fit=fit,trial=result,
                    seconds=time.monotonic()-start,proof=signature(result)))
        out=verify(p,order,seal,fit)
        if panel in DEV:
            train[order]=out
        else:
            evaluated.extend(out["rows"])
        if k==("qjob" if panel in DEV else "inverse"):
            print(phase,panel,d,len(train),len(evaluated),flush=True)
            if phase=="pilot":
                return
    keep(p/"result.json",finish(p,evaluated))
    if again:
        keep(p/"restart.json",receipt(p))
    summary=read(p/"result.json")
    print(phase,"passed",summary["passed"],"gain",summary["gain"],
          [(v["kind"],v.get("chosen"),v.get("full")) for v in summary["assessments"] if v["rule"]=="purpose"],flush=True)


if __name__=="__main__":
    execute(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
