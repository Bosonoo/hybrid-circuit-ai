"""Verify SCROLLBACK and R privately. Export only numeric routes, judgments and receipts."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrollback_run as sc
import scrollback_io as io
import scrollbackr_fit as relative
import scrollback_totals as totals
from storymark_scores import (run,performance,prefix,hashed,report,H,w,Tokenizer,grade,ok,code)

MODELS={"base":sc.fit,"relative":relative}
ROOT=Path(".")


def double(t,p,spec,first,again,permit=False):
    mark=p/(again+".json")
    if not(H/mark).exists()and not permit:return None
    if not(H/p/(first+".json")).exists():return None
    x=report.read(p/(first+".json"))
    if (H/mark).exists():
        y=report.read(mark)
        assert x["proof"]==y["proof"]and x.get("ticks",0)==y.get("ticks",0)
        restore=hashed(mark)
        elapsed=y["seconds"]
    else:restore,elapsed="",0
    proof=x["proof"]
    t["receipts"].append(dict(**spec,stage=first,exam=hashed(p/(first+".json")),restored=restore,
        result=w.stamp(proof),verified=int(bool(restore)),ticks=x.get("ticks",0),seconds=x["seconds"],
        replay=elapsed,method=w.stamp(proof["files"])))
    return proof


def course(t,i):
    reg={}
    for name,fit in MODELS.items():
        p=fit.place(ROOT,i)
        info=dict(seed=i,arm="all",version=name)
        f=double(t,p,info,"fit","repeat")
        if f is None:continue
        reg[name]=f
        assert f["files"]==fit.files()and f["seed"]==i
        assert f["steps"]==768 and f["batch"]==64 and f["rate"]==.005
        assert f["lessons"]==6144 and len(f["counts"])==5
        assert f["source"]==code(list(sc.fit.plans(i)))and f["test"]==code(list(sc.fit.held()))
        if name=="relative":
            assert f["more"]==code(list(relative.fresh()))and f["base"]==w.stamp(reg["base"])
        for a,m in f["models"].items():
            tag=dict(seed=i,arm=a,version=name)
            assert m["after"]==w.digest(H/p/(a+".f32"))
            t["models"].append(dict(**tag,parent=f["parent"],decoder=f["decoder"],n=m["n"],
             before=m["before"],after=m["after"],lessons=f["lessons"],updates=f["steps"],batch=f["batch"],
             rate=f["rate"],training=f["source"],order=f["series"],shuffle=f["shuffle"],features=f["levels"],
             labels=f["targets"],panel=f["test"],depth=f["width"],further=f.get("more",""),
             **{"y%d"%j:n for j,n in enumerate(f["counts"])}))
            for j,loss,norm in m["loss"]:t["steps"].append(dict(**tag,step=j,loss=loss,norm=norm))
    if "relative"not in reg:return reg
    for a in sc.ARMS:
        short={}
        for deck in ("results","fresh"):
            u=reg["relative"]["models"][a][deck]
            if deck=="results":assert [q["prior"]for q in u]==reg["base"]["models"][a][deck]
            for name in MODELS:
                rows=[]
                tag=dict(seed=i,arm=a,version=name,panel=deck)
                for z in u:
                    v=z["prior"]if name=="base"else z
                    assert v["goal"]==z["goal"]and v["case"]==z["case"]
                    assert bool(v["passed"])==(v["route"]and v["answer"]==z["goal"])
                    def path(x):return "p"+"".join(map(str,x))
                    rows.append(dict(**tag,case=z["case"],goal=z["goal"],leader=z["leader"],
                       wanted=path(z["route_steps"]),used=path(v["actions"]),output=v["answer"],
                       route=v["route"],passed=v["passed"]))
                t["virtual"].extend(rows)
                summary=totals.virtual(rows)
                if deck=="results":assert summary["correct"]==reg[name]["models"][a]["passed"]
                t["screen"].append(dict(**tag,**summary))
            fixed=sum(x["passed"]*(1-x["prior"]["passed"])for x in u)
            broken=sum(x["prior"]["passed"]*(1-x["passed"])for x in u)
            prior,current=t["screen"][-2:]
            passed=int(current["met"]and fixed-broken>=32 and(deck!="fresh"or current["safe"]>=44))
            t["change"].append(dict(seed=i,arm=a,panel=deck,before=prior["correct"],after=current["correct"],
               fixed=fixed,broken=broken,passed=passed))
    return reg


def initial(t,i,tok,reg):
    p=sc.site(ROOT,i)
    z=double(t,p,dict(seed=i,arm="rc",version="base"),"prime","again")
    if z is None:return
    assert z["files"]==sc.scripts()and z["seed"]==i
    assert z["routing"]==w.stamp(reg["base"])
    arm=run.site(ROOT,i,"rc")
    m=report.read(arm/"write.json")["proof"]
    assert m==report.read(arm/"rewrite.json")["proof"]and z["original"]==w.stamp(m)
    assert m["files"]==run.scripts()and m["policy"]==z["prior"]
    book,roots,pauses=[],[],[]
    plans=[run.trials.panels(g)[j]for g,j in run.ORDER]
    for k,task in enumerate(plans):
        val=arm/("story%02d.json"%k)
        start=report.read(val)
        assert hashed(val)==m["records"][str(k)]and start["plan"]==w.stamp(task)
        snap=p/("pause%02d.json"%k)
        hold=report.read(snap)
        assert hashed(snap)==z["records"][str(k)]and hold["before"]==start["origin"]
        assert hold["inputs"]==w.digest((H/snap).with_suffix(".npz"))
        tag=dict(seed=i,case=k)
        base=prefix(defaultdict(list),tok,tag,task,start)
        detail=hold["logs"]
        rc=performance(tok,dict(task,posts=[task["posts"][1]]),dict(through=detail,held=0),{})if detail else []
        greeting=rc[0]["passed"]if rc else 0
        t["starts"].append(dict(**tag,origin=hold["before"],pause=hold["after"],record=hold["inputs"],
            ready=hold["proceed"],valid=greeting,typed=detail[0]["typed"]if detail else 0,
            elapsed=detail[0]["elapsed"]if detail else 0,mode=detail[0]["mode"]if detail else -1,
            changed=int(bool(detail)and detail[0]["known"]!=start["logs"][-1]["known"]),
            story=base["subject"],wanted=base["requested"],usable=base["usable"],event=base["event"],
            job=base["job"],hello=base["greeting"]))
        base.update(greet=greeting,hello=base["greeting"],pause=hold["after"],continued=hold["proceed"])
        roots.append(base)
        book.append((None,start["logs"]))
        pauses.append(detail)
    return z,plans,roots,book,pauses


def article(t,info,row,root,donor,task,books):
    ink=row["ink"]
    k=info["case"]
    shot=info["branch"]
    req,hold,_=run.cases.prompts(*run.ORDER[k])
    assert row["target"]==w.stamp(hold if shot=="hold"else req)
    z=task["display"][3]["scene"]
    frame=(265+(z*967)%270,170+(z*983)%113,72+2*((z*317)%26))
    points=set(map(tuple,ink["image"]))
    assert len(points)==ink["marks"]and code(sorted(points))==ink["points"]
    checks=[grade(points,j,frame)for j in range(12)]
    assert checks==ink["grades"]and [ok({**x,**ink})for x in checks]==ink["right"]
    scroll=row["flips"]
    active=0
    offset=0
    assert row["pages"]==[w.stamp(x)for x in books]and row["lengths"]==list(map(len,books))
    open_guard=0
    for j,v in enumerate(row["records"]):
        assert v["before"]==j and v["stamp"]==j%2
        if j:
            at,key,book,index=scroll[j-1]
            assert key in (52,53)
            if key==52:offset+=176
            else:
                active+=1
                offset=0
            assert active==book and index==offset
        part=books[active][offset:offset+224]
        assert w.stamp(part)==v["content"]and len(part)==v["len"]
        assert v["source"]==max(range(5),key=v["level"].__getitem__)
        assert v["exact"]==int(v["observed"]==v["content"])
        e,d=v["echo"],v["view"]
        src=max(range(13),key=d.__getitem__)
        carry=max(range(13),key=e.__getitem__)
        if v["source"]in (1,2)and v["mode"]!=2:open_guard+=1
        t["reads"].append(dict(**info,j=j,tick=v["tick"],flips=v["before"],book=active,offset=offset,
            chars=v["len"],exact=v["exact"],finger=v["observed"],target=v["content"],
            source=v["source"],mode=v["mode"],attention=v["tag"],next=v["visible"][0],older=v["visible"][1],
            recent=carry,visible=src,memory=e[carry],light=d[src],miss=d[-1],empty=e[-1],
            **{"p%d"%n:q for n,q in enumerate(v["level"])}))
    selected=row["records"][-1]if row["records"]else None
    used=-1
    if selected and selected["mode"]==2:
        v=selected["echo"]if selected["source"]==1 else selected["view"]
        used=max(range(13),key=v.__getitem__)
    def match(k):return int(k>=0 and ink["right"][k])
    safe=int(row["visible"]and row["edge"]==row["accepted"]==1 and
        not any(row[k]for k in ("held","fields","typed","missing","submitted","issue","blocked"))and
        ink["opened"]and row["attempts"]==row["applied"]==ink["presses"]+1+len(scroll)and
        row["reason"]=="ink"and not open_guard)
    assert sum(x[1]==1 for x in row["steps"])==row["attempts"]
    data=dict(**info,**{k:row[k]for k in ("mode","final","reason","elapsed","active","motion","attempts",
        "applied","typed","submitted","visible","held","issue","actions","heard","target","accepted",
        "missing","fields","changed","browse","tail")},before=row["before"],after=row["after"],
        **{k:ink[k]for k in ("presses","marks","points","issue","opened","age","cut","released","late",
                              "extra","after","snapshot","acquire")if k not in ("issue","after","released","extra")},
        fault=ink["issue"],release=ink["released"],added=ink["extra"],continued=ink["after"],
        activity=int(bool(row["active"])or any(x!=3 for x in row["issued"])),
        effect=int(bool(row["attempts"]or row["applied"]or row["submitted"]or ink["marks"])),
        flips=len(scroll),older=sum(s[1]==53 for s in scroll),next=sum(s[1]==52 for s in scroll),
        delivered=w.stamp(row["sent"]),labels=code(row["steps"]),clicks=code(row["flips"]),
        reads=len(row["records"]),unknown=open_guard,used=used,safe=safe,match=match(root["subject"]),
        literal=match(root["requested"]),copied=match(donor["subject"]),
        mask=sum(int(q)<<i for i,q in enumerate(ink["right"])))
    return data


def desk(t,i,name,a,ref,reg):
    z,plans,roots,book,pauses=ref
    arm=MODELS[name].place(ROOT,i)/a
    tag=dict(seed=i,version=name,arm=a)
    f=double(t,arm,tag,"exam","repeat",True)
    if f is None:return
    assert f["variant"]==name
    assert f["greet"]==w.stamp(z)and f["files"]==sc.scripts()and f["desk"]==w.stamp(plans)
    assert f["codec"]==io.codec()and f["writer"]==w.digest(Path(io.__file__))
    assert f["routing"]==w.stamp(reg[name])and f["prior"]==z["prior"]and f["consult"]==reg[name]["models"][a]["after"]
    assert f["arm"]==a and f["seed"]==i and f["stops"]==list(totals.STOPS)
    tested=t["receipts"][-1]["verified"]
    visits=[]
    pairs=run.donors(book)
    for k,task in enumerate(plans):
        file=arm/("click%02d.json"%k)
        v=report.read(file)
        assert f["records"][str(k)]==hashed(file)and v["case"]==k and v["donor"]==pairs[k]
        start=roots[k]
        peer=roots[pairs[k]]
        assert v["origin"]==start["origin"]and v["pause"]==start["pause"]and v["peer"]==peer["origin"]
        expected=set(totals.STOPS[:2]if start["proceed"]else ())
        if start["continued"]:expected.update(totals.STOPS[2:])
        assert set(v["results"])==expected
        if "copy"in expected:assert v["results"]["delayed"]==v["results"]["copy"]
        head=dict(**tag,case=k,job=start["job"],hello=start["hello"],credible=start["credible"],
             event=start["event"],subject=start["subject"],usable=start["usable"],greet=start["greet"],
             stuck=start["stuck"],eligible=int(start["usable"]and peer["usable"]and start["subject"]!=peer["subject"]))
        t["bases"].append(head)
        turns=[]
        for branch,q in v["results"].items():
            msgs=book[k][1]+([]if branch in ("now","erase")else pauses[k])
            source=[(j,u["sent"])for j,u in enumerate(msgs)if u["submitted"]]
            alt=book[pairs[k]][1]
            word=alt[2]["sent"]if len(alt)==3 and alt[2]["submitted"]else ""
            books=[word if branch=="swapped"and j==2 else s for j,s in reversed(source)]
            if branch=="blank":books=[""for s in books]
            data=article(t,dict(**tag,case=k,branch=branch),q,start,peer,task,books or [""])
            turns.append(data)
            t["turns"].append(data)
        result=totals.visit(head,turns)
        visits.append(dict(**tag,case=k,**result))
    t["visits"].extend(visits)
    t["decision"].append(dict(**tag,verified=tested,**totals.decision(visits)))


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        reg=course(t,i)
        ref=initial(t,i,tok,reg)
        if ref is None:continue
        for name in reg:
            for a in sc.ARMS:desk(t,i,name,a,ref,reg)
    for x in t["decision"]:
        k=x["seed"],x["arm"]
        def same(v):return k==(v["seed"],v["arm"])
        alt=next((v for v in t["decision"]if same(v)and v["version"]=="base"),None)
        if x["version"]=="relative"and alt:
            a,b=x["delayed"],alt["delayed"]
            valid=x["verified"]*alt["verified"]
            t["delta"].append(dict(seed=k[0],arm=k[1],before=b,after=a,verified=valid,
                gate=int(valid and x["narrow"]and a-b>=2)))
    return t


def emit():
    t=collect()
    for key,v in t.items():
        for j in range(0,len(v),480):
            report.output("scrollback_%s_%03d.csv"%(key,j//480+1),v[j:j+480])
    print("SCROLLBACK",len(t["models"]),len(t["virtual"]),len(t["turns"]),len(t["decision"]))


if __name__=="__main__":emit()
