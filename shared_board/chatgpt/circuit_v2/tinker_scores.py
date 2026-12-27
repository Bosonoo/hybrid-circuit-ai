"""TINKER. Validate local archives and emit only counts, tests, histories and hashes.
python -I -B tinker_scores.py INPUTS OUTPUTS
"""
import sys,math
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_read as r
from briar_read import torch,blue,s,Tokenizer,split,k,d,c,g,w
import tinker_read as extra
from tinker_read import m
from test_tinker_public import grade, ARMS
import report


def fitted(home,t,i,a):
    p=m.target(home,i,a)
    if not(p/"fit.json").is_file():return None
    tag=dict(seed=i,arm=a)
    fit,pre,snap=[w.read(p/(name+".json")) for name in ("fit","pre","step100")]
    plan=fit["spec"]
    assert plan==pre["spec"]==m.plan(i,a,plan["deck"])
    assert plan["deck"]["source"]==m.d.code() and plan["deck"]["exam"]==m.d.EXAM
    assert plan["deck"]["across"]==2*k.N and plan["deck"]["twice"]==0
    assert pre["end"]==110 and fit["start"]==100 and fit["end"]==k.N
    assert pre["history"]==fit["history"][:110] and fit["durations"][:100]==pre["durations"][:100]
    assert snap["proof"]==fit["history"][99]["proof"] and snap["history"]==w.stamp(fit["history"][:100])
    assert snap["spec"]==w.stamp(plan) and snap["file"]==w.digest(p/"step100.pt")
    assert all(v["control"]["parity"]==1 and v["control"]["eligible"]==w.AMOUNT for v in (pre,fit))
    for z in (pre,fit):
        proof=z["earlier"]
        assert proof["whole"]["signal"]==proof["short"]["signal"]
        assert proof["whole"]["loss"]==proof["short"]["loss"]
        assert proof["whole"]["count"]>0 and proof["reset"]["count"]==proof["short"]["count"]==0
        assert 0<z["peak"]<=k.LIMIT and len(z["history"])==len(z["durations"])
    ck=fit["combined"]
    assert ck==w.digest(p/"writer.f32")
    u=pre["earlier"]
    t["fit"].append(dict(**tag,whole=ck,parameters=w.AMOUNT,first=1,last=k.N,
       earlier=w.PARENTS[i-1],plan=plan["receipt"],mask=plan["deck"]["e"],horizon=plan["horizon"],
       action=plan["action"],source=w.digest(p/"fit.json"),start=w.digest(p/"pre.json"),resume=snap["file"],
       restart=fit["restored"],peak=max(fit["peak"],pre["peak"]),max_temp=max(fit["maximum"],pre["maximum"]),
       seconds=pre["elapsed"]+fit["elapsed"],interval=sum(fit["durations"]),exposures=sum(plan["deck"]["sizes"]),
       changed_lower=fit["changes"]["earlier"],changed_upper=fit["changes"]["plain"],
       across=u["whole"]["norm"],request=u["whole"]["request"],cut=u["short"]["count"],
       reset=u["reset"]["count"],request_101=fit["earlier"]["whole"]["request"],
       whole_forward=u["whole"]["signal"],prefix=u["earlier"],script=w.stamp(plan["programs"])))
    for q,secs in zip(fit["history"],fit["durations"],strict=True):
        assert q["lr"]==k.fade(q["step"]) and q["lower"]==k.PART*q["lr"]
        arr=q["source"]
        t["history"].append(dict(**tag,step=q["step"],rate=q["lr"],lower=q["lower"],
            first=arr[0],second=arr[1],short=arr[2],review=arr[3],norm=q["norm"],loss=q["loss"],
            digest=w.stamp(q),seconds=secs))
    return ck


def recount(home,t,i,a,ids,tok,mask):
    tag=dict(seed=i,arm=a)
    writer=w.PARENTS[i-1] if a=="parent" else fitted(home,t,i,a)
    p=home/f"v2tinker_eval{i}"/a
    if not(p/"repeat.json").is_file():return []
    exam,rep=[w.read(p/(v+".json")) for v in ("exam","repeat")]
    doc=exam["proof"]
    assert doc==rep["proof"] and doc["tests"]==d.EXAM==c.audit() and doc["scripts"]==r.stamp()
    assert doc["new_code"]==extra.code()and doc["exam"]==m.d.EXAM
    more=doc["extended"]
    assert more["proof"]==doc["clock"] and more["noise"]==s.RANDOM
    assert len(more["samples"])==6
    for name in extra.c.PANELS:
        for z in (0,1):
            seen=extra.cards(name,z,ids)
            key=name+str(z)
            record=p/(key+"_extra.json")
            doc0=more["samples"][key]
            assert w.digest(record)==doc0["raw"] and w.stamp(seen)==doc0["inputs"]
            rows=extra.recount(name,z,w.read(record),seen,tok,mask)
            assert rows==doc0["rows"]
            t["events"].extend(dict(**tag,**v)for v in rows)
    ref=doc["ref"]
    assert ref["whole"]==writer and ref["seed"]==i and ref["split"]==a
    if a!="parent":assert ref["file"]==t["fit"][-1]["source"]
    n=ref["n"]
    assert n==(0 if a=="parent" else k.N)
    assert doc["mask"]==w.stamp(mask.tolist())
    assert doc["old_file"]==w.digest(p/"old.json")
    old=w.read(p/"old.json")
    assert doc["retained"]==blue.old.totals(old) and len(old["old"])==96
    for v in old["old"]:
        t["old"].append(dict(**tag,task=v["task"],j=v["j"],exact=v["exact"],proof=w.stamp(v)))
    daily=w.read(p/f"ordinary{n}_exam.json")["proof"]
    assert daily==w.read(p/f"ordinary{n}_repeat.json")["proof"] and daily["whole"]==writer
    file=p/f"ordinary{n}_answers.json"
    history=w.read(file)
    assert w.digest(file)==daily["file"] and w.stamp(daily)==doc["daily"] and w.stamp(history)==daily["history"]
    assert daily["summary"]==blue.totals(history) and daily["summary"]["all"]==doc["ordinary"]
    for j in range(16):
        for off,row in enumerate(history[str(j)]["rows"]):
            t["visits"].append(dict(**tag,case=12*j+off,**{v:row[v] for v in
                ("kind","i","twin","attempts","complete","first","final","exact","failure","unwanted")},
                trace=w.stamp(row)))
    route=doc["route"]
    letters=r.prev.c.stations(ids)
    truth=[letters[v] for v in r.prev.c.labels("decay")[2]]
    assert route["passed"]==w.stamp(r.prev.c.pack(ids,2,0))
    assert route["score"]==r.tr.test(route["observed"],truth)
    for j,(obs,target) in enumerate(zip(route["observed"],truth,strict=True)):
        t["routes"].append(dict(**tag,j=j,**r.tr.test([obs],[target]),trace=w.stamp(obs)))
    stories=[]
    for name in g.SETS:
        proof=doc["stories"][name]
        place=p/(name+"_voices.json")
        out=w.read(place)
        assert proof["file"]==w.digest(place) and w.stamp(out)==proof["contents"] and proof["rng"]==s.RANDOM
        cards=r.displayed(name,ids)
        assert proof["passed"]==w.stamp(cards)
        items=g.mark(out,name,cards,tok,mask)
        assert proof["items"]==items and proof["summary"]==g.totals(items)
        for item in items:
            t["items"].append(dict(**tag,set=name,**item))
        for bit in (0,1):
            tales=s.decode(out[str(bit)]["story"][0],tok,mask,s.c.CAP)
            for j,item in enumerate(tales):
                assert items[bit*12+j]["fingerprint"]==w.stamp(item["ids"])
                stories.append((dict(arm=a,set=name,j=j,swap=bit),item["text"]))
    t["runs"].append(dict(**tag,whole=writer,exam=w.digest(p/"exam.json"),repeat=w.digest(p/"repeat.json"),
        opposed=doc["exam"],records=w.stamp(more),more_ticks=more["ticks"],input=doc["tests"],scripts=w.stamp(doc["scripts"]),ticks=doc["ticks"],
        seconds=exam["seconds"]+rep["seconds"],summary=w.stamp(doc),daily=daily["file"],
        old=doc["old_file"],**{v:doc["stories"][v]["file"] for v in g.SETS}))
    return stories


def emit(home):
    assert extra.c.audit()==m.d.EXAM
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=blue.b.encoder(home)
    for i in (1,2,3):
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        for a in ARMS:recount(home,t,i,a,ids,tok,mask)
    t["panels"],t["transfer"]=grade(t)
    assert t["runs"] or t["fit"]
    for name,rows in t.items():
        for n in range(0,len(rows),1000):
            report.output(f"tinker_{name}_{n//1000+1:03d}.csv",rows[n:n+1000])
    for v in t["transfer"]:
        if v["panel"]=="opposed":
            print("TINKER",*[v[k]for k in ("seed","arm","worker","item","form","clean","specific",
                    "all_clean","complete","retained","gate","advantage")])
    print("verified",len(t["runs"]),len(t["fit"]),len(t["events"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(split(*map(Path,sys.argv[1:3])))
