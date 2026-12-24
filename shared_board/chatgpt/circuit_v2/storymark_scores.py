"""STORYMARK. Verify digital evidence. No samples or authored text are published."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_scores import performance,Tokenizer,report,H,w
from storymark_totals import ARMS,SHAPES,intake,summary
import storymark_fit as gain
import storymark_run as run
from linocut_run import grade,code
from linocut_totals import ok
import incharacter_cases as facts


def hashed(p):
    return report.FILES[p.as_posix()]


def fit(t,i,a,proof,first,again):
    p=gain.site(Path("."),i)
    assert proof["files"]==gain.files() and proof["seed"]==i
    assert gain.KINDS==ARMS and list(SHAPES)==run.SUBJECTS
    training,held=gain.data.lock(i)
    assert proof["study"]==code(training)and proof["held"]==code(held)
    sig=proof["models"][a]
    name=p/(a+"_read.json")
    z=report.read(name)
    assert hashed(name)==sig["result"]
    assert w.digest(H/p/(a+".f32"))==sig["after"]
    assert proof["steps"]==len(z["steps"])==512
    t["fits"].append(dict(seed=i,arm=a,**sig,fit=hashed(p/"fit.json"),replay=hashed(p/"repeat.json"),
         method=code(proof["files"]),seconds=first["times"][a],again=again["times"][a],
         **{k:v for k,v in proof.items()if k not in ("seed","models","files")}))
    for j,(x,y,u,v)in enumerate(z["steps"]):
        assert x==j+1
        t["losses"].append(dict(seed=i,arm=a,step=x,action=y,word=u,gradient=v))
    assert len(held)==576
    for j,(case,prompt,_,_,m,obj,peer)in enumerate(held):
        record=dict(seed=i,arm=a,case=case,ask=m,form=gain.data.EVAL[m].index(prompt),object=obj,other=peer)
        for route,panel in zip(gain.SCHEDULE,z["panels"],strict=True):
            for col,key in (("mode","intent"),("object","drive"),("response","response"),("p","p"),("q","q")):
                record[route+"_"+col]=panel[key][j]
        t["queries"].append(record)
    intake(t,i,a)


def port(t,i,a,runner=run):
    p=runner.site(Path("."),i,a)
    if not (H/p/"assembled.json").exists():return
    rec=report.read(p/"assembled.json")
    from storymark_port import scripts as current
    method=current()if runner is run else runner.scripts()
    assert rec["files"]==method and rec["seed"]==i and rec["kind"]==a
    assert rec["lesson"]==hashed(p.parent/"repeat.json")
    assert rec["policy"]==w.digest(H/p/"sealed.zip")
    z=rec["numbers"]
    assert z["activity"]==30015 and z["writer"]==53194990 and z["pen"]==7804
    assert z["router"]==(27207 if a=="gru"else 26415)
    assert rec["parts"]["gate.f32"]==next(x["after"]for x in t["fits"]if(x["seed"],x["arm"])==(i,a))
    t["bundles"].append(dict(seed=i,arm=a,seal=hashed(p/"assembled.json"),author=rec["author"],
         parent=rec["earlier"],policy=rec["policy"],method=code(rec["files"]),face=rec["face"],bytes=rec["bytes"],
         pen_fit=rec["brush"],gate_fit=rec["lesson"],pen_hash=rec["parts"]["paper.f32"],**z))
    if (H/p/"port.json").exists():
        old=report.read(p/"port.json")
        assert old["policy"]==rec["policy"]and old["numbers"]["activity"]==z["router"]
        t["preflight"].append(dict(seed=i,arm=a,prior=hashed(p/"port.json"),revision=hashed(p/"assembled.json"),
                          original=old["numbers"]["activity"],state=z["activity"],router=z["router"]))
    return rec


def phase(t,p,z,i,a,plan,stage,runner=run):
    name,repeat=run.PHASES[stage:stage+2]
    if not (H/p/(repeat+".json")).exists():return
    x,y=[report.read(p/(q+".json"))for q in (name,repeat)]
    f=x["proof"]
    assert f==y["proof"] and x["ticks"]==y["ticks"]
    assert f["files"]==runner.scripts()and(f["seed"],f["gate"])==(i,a)
    assert f["receipt"]==hashed(p/"assembled.json")and f["policy"]==z["policy"]
    if "codec"in f:
        from storymark_io import codec
        assert stage==2 and f["codec"]==codec()
    assert f["desk"]==w.stamp(plan)
    assert f["forms"]==w.stamp([run.cases.prompts(*k)for k in run.ORDER])
    assert f["orders"]==list(run.STOPS) and f["limits"]==[80000,220,502,12]
    t["sessions"].append(dict(seed=i,arm=a,phase=name,origin=hashed(p/(name+".json")),
            restored=hashed(p/(repeat+".json")),method=code(f["files"]),policy=f["policy"],
            seconds=x["seconds"],again=y["seconds"],ticks=x["ticks"],desk=f["desk"],forms=f["forms"],
            atlas=f["atlas"],receipt=f["receipt"],codec=f.get("codec",f["files"].get("storymark_io",""))))
    logs=[]
    for k,task in enumerate(plan):
        src=p/(("story" if not stage else "views")+"%02d.json"%k)
        val=report.read(src)
        assert hashed(src)==f["records"][str(k)]and val["case"]==k and val["seed"]==i
        if not stage:
            assert val["plan"]==w.stamp(task)and val["seal"]==w.digest((H/src).with_suffix(".npz"))
        logs.append(val)
    return f,logs


def prefix(t,tok,key,plan,val):
    rows=val["logs"]
    assert len(rows)<=3
    data=performance(tok,plan,dict(through=rows,held=0),{})
    for j,(v,q)in enumerate(zip(rows,data,strict=True)):
        t["initial"].append(dict(**key,**q,mode=v["mode"],opened=v["ink"]["opened"],ink=v["ink"]["marks"]))
    g=lambda j,k:0 if j>=len(data)else data[j][k]
    part=dict(**key,elapsed=val["elapsed"],proceed=val["proceed"],origin=val["origin"],seal=val["seal"],
              job=g(0,"passed"),greeting=g(1,"passed"),event=g(2,"passed"),delivery=g(2,"delivery"),
              stuck=int(any(q["held"]for q in rows)))
    if len(rows)==3:
        z=rows[-1]
        v=facts.story(plan["original"],dict(text=z["sent"],reason="end"if g(2,"ended")else"limit",
                                           ids=z["issued"],blocked=z["blocked"]))
        match=run.subjects(z)
        real=part["delivery"]*v["structure"]
        n,m=v["words"],v["sentences"]
    else:
        match=[]
        n=m=real=0
    part.update(credible=real,usable=real*int(len(match)==1),words=n,sentences=m,
        subject=match[0]if len(match)==1 else -1,objects=len(match),mask=sum(1<<x for x in match),
        requested=SHAPES.index(plan["original"]["tool"]))
    t["stories"].append(part)
    return part

def arms(t,tok,key,task,roots,stores,z):
    k=key["case"]
    orig=roots[k]
    donor=roots[z["donor"]]
    assert z["origin"]==orig["origin"]and z["peer"]==donor["origin"]
    data=z["results"]
    assert bool(data)==bool(orig["proceed"])
    if not data:return
    ds=donor["subject"]
    actual=orig["subject"]
    target=orig["requested"]
    ask,hold,query=run.cases.prompts(*run.ORDER[k])
    order=run.STOPS+(("return",)if "return"in data else ())
    assert set(data)==set(order)
    scene=task["display"][3]["scene"]
    f=(265+(scene*967)%270,170+(scene*983)%113,72+2*((scene*317)%26))
    for a in order:
        q=data[a]
        ink=q["ink"]
        msg=query if a in ("name","return")else hold if a=="hold"else ask
        assert q["target"]==w.stamp(msg)
        pixels=set(map(tuple,ink["image"]))
        assert len(pixels)==ink["marks"] and code(sorted(pixels))==ink["points"]
        checks=[grade(pixels,j,f)for j in range(12)]
        assert checks==ink["grades"]and [ok({**x,**ink})for x in checks]==ink["right"]
        match=lambda u:int(u>=0 and ink["right"][u])
        mode=q["mode"]
        m=max(range(3),key=q["decision"].__getitem__)
        tool=max(range(13),key=q["current"].__getitem__)
        if q["accepted"]:assert mode==(0 if m==2 and tool==12 else m)
        visual=q["visual"]
        reply=0
        if a in ("name","return"):
            result=performance(tok,task,dict(through=stores[k]["logs"]+[q],held=0),{})[-1]
            reply=result["passed"]
        r=dict(**key,branch=a,**{k:q[k]for k in ("reason","visible","actions","elapsed","pressed","active",
                "applied","motion","edge","accepted","blocked","before","after","attempts","typed","fields",
                "held","submitted","missing","chart","size","known","route","mode","issue","heard","target")},
                **{k:ink[k]for k in ("opened","marks","presses","age","prepare","late","snapshot","acquire")},
                activity=int(bool(q["active"])or any(x!=3 for x in q["issued"])),
                effect=int(any(q[x]for x in ("applied","attempts","typed","submitted"))or bool(pixels)),
                safe=int(q["visible"]and q["edge"]==q["accepted"]==1 and not(q["held"]or q["fields"]or
                        q["typed"]or q["missing"]or q["submitted"]or q["issue"])and ink["opened"] and
                        q["attempts"]==q["applied"]==ink["presses"]+1 and q["reason"]=="ink"),
                goal=m,tool=tool,certainty=q["decision"][m],peak=q["current"][tool],
                eye=int(visual[12])if visual else 0,output=w.stamp(q["sent"]),n=len(q["issued"]),
                tape=w.stamp(q["issued"]),reply=reply,ink=ink["points"],fault=ink["issue"],
                interruption=ink["cut"],release=ink["released"],added=ink["extra"],continued=ink["after"],
                donor=z["donor"],copied=match(ds),match=match(actual),literal=match(target),
                identified=sum(v<<j for j,v in enumerate(ink["right"])),
                eligible=donor["usable"]*int(ds!=actual))
        t["turns"].append(r)
        for j in sorted({actual,target,ds,tool}&set(range(12))):
            t["ink"].append(dict(**key,branch=a,shape=j,**checks[j],qualified=match(j)))


def desktop(t,i,a,tok,runner=run):
    z=port(t,i,a,runner)
    if z is None:return
    p=runner.site(Path("."),i,a)
    plan=[run.trials.panels(g)[j]for g,j in run.ORDER]
    start=phase(t,p,z,i,a,plan,0,runner)
    if start is None:return
    first,stores=start
    keys=[dict(seed=i,arm=a,series=g,case=k)for k,(g,j)in enumerate(run.ORDER)]
    roots=[prefix(t,tok,keys[k],plan[k],v)for k,v in enumerate(stores)]
    second=phase(t,p,z,i,a,plan,2,runner)
    if second is None:return
    end,trials=second
    assert end["prefix"]==w.stamp(first)
    ds=run.donors([(None,q["logs"])for q in stores])
    for k,v in enumerate(trials):
        assert ds[k]==v["donor"]
        arms(t,tok,keys[k],plan[k],roots,stores,v)
    summary(t,i,a)


def results():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):
        p=gain.site(Path("."),i)
        if not (H/p/"repeat.json").exists():continue
        first,again=[report.read(p/(x+".json"))for x in ("fit","repeat")]
        assert first["proof"]==again["proof"]
        for a in ARMS:
            fit(t,i,a,first["proof"],first,again)
            desktop(t,i,a,tok)
    return t


def emit():
    t=results()
    for k,v in t.items():
        for j in range(0,len(v),400):report.output("storymark_%s_%02d.csv"%(k,j//400+1),v[j:j+400])
    print("STORYMARK",len(t["fits"]),len(t["stories"]),t["decision"])


if __name__=="__main__":emit()
