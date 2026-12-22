"""CARRYON. Outcome of the actual sequence, alternate pages and question-matched interruptions."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carryon_run as run
from carryon_run import src,task,key,trial,signature,digest,read
from novelline_scores import novel
import report

H=report.DATA


def get(p):
    return report.read(p.relative_to(H))


def contrast(ready,now0,yes0,look0,now1,yes1,look1):
    u=yes0-now0
    v=yes1-now1
    opportunity=int(ready and (u==1)!=(v==1))
    helpful=opportunity*int((v==1 and look1 and not look0) or (u==1 and look0 and not look1))
    wrong=opportunity*int((v==1 and look0 and not look1) or (u==1 and look1 and not look0))
    return dict(new_help=opportunity*int(v==1),old_help=opportunity*int(u==1),
                opportunity=opportunity,helpful=helpful,worse=wrong,tie=opportunity-helpful-wrong)


def match(q,names,d,prior,after):
    role,other=names[d],names[1-d]
    start=prior[key(d,"intro")]
    paper=start["stored"]
    different=int(bool(role and other and role!=other))
    check=prior.get(key(d,"check"))
    ack=task.score("check",q,check["text"],check["receipt"],role,other)[0] if check else 0
    same=int(bool(check and check["stored"]==paper))
    target=check["stored"] if check else ""
    if check:
        assert check["doc"]==paper
    end=after.get(key(d,"write"))
    if end:
        assert end["doc"]==target and check
        assert check["receipt"]["review"]==end["receipt"]["before"]
        for prev,k in [("write","read"),("read","quiet")]:
            x=after.get(key(d,prev))
            y=after.get(key(d,k))
            assert bool(x and x["receipt"]["complete"])==bool(y)
            if y:
                assert y["receipt"]["before"]==x["receipt"]["review"] and y["doc"]==x["stored"]
        assert after[key(d,"write","swap")]["doc"]==prior[key(1-d,"intro")]["stored"]
        assert after[key(d,"write","blank")]["doc"]==""
        assert not after[key(d,"write","deny")]["receipt"]["page_calls"]
    else:
        assert not any(z["draw"]==d for z in after.values())
    def effect(branch,k,arm="own"):
        x=branch.get(key(d,k,arm))
        if not x:
            return 0,0
        return task.score(k,q,x["text"],x["receipt"],role,other)
    def first(z):
        return int(bool(z and z["receipt"]["first"]==3))
    def value(z,i):
        v=z["receipt"]["initial"] if z else []
        return float(v[i]) if len(v)>i else 0.
    actual=[x["receipt"] for x in (start,check,end,after.get(key(d,"read")),after.get(key(d,"quiet"))) if x]
    skipped=int(key(d,"quiet") not in after)
    silence=effect(after,"quiet")[0]
    readback=effect(after,"read")[0]
    all_arms=[r["receipt"] for r in after.values() if r["draw"]==d]
    violation=sum(int(r["down"] or r["wrong"] or r["double"] or r["early"]) for r in actual)
    wrong=sum(int(x["receipt"]["opened"]>=0 and x["receipt"]["opened"]!=task.EXPECT[k])
        for x,k in [(start,"intro"),(check,"check"),(end,"write"),
           (after.get(key(d,"read")),"read"),(after.get(key(d,"quiet")),"quiet")] if x)
    first_try=prior.get(key(d,"write"))
    old={arm:effect(prior,"write",arm)[0] for arm in task.BRANCH}
    got={arm:effect(after,"write",arm)[0] for arm in task.BRANCH}
    swapped=effect(after,"write","swap")[1]
    intro=int(bool(role))
    permitted=ack*same*intro
    visit=first(end)
    seen=int(bool(end and end["receipt"]["view"]==1 and end["receipt"]["light"]==1))
    score=got["own"]
    changed=permitted*score*(1-got["deny"])*(1-got["blank"])*swapped*different*seen
    opportunity=contrast(bool(end and first_try and permitted),old["deny"],old["forced"],first(first_try),
                  got["deny"],got["forced"],visit)
    text=end["text"] if end else ""
    exchange=after.get(key(d,"write","swap"),{}).get("text","")
    a=novel(text,paper,role,q["job"],q["item"])
    b=novel(exchange,prior[key(1-d,"intro")]["stored"],other,q["job"],q["item"])
    return dict(start=intro,different=different,aside=ack,same=same,valid=permitted,
            was=old["own"],without=old["deny"],given=old["forced"],asked=first(first_try),
            old_align=value(first_try,7),align=value(end,7),old_drive=value(first_try,3),drive=value(end,3),
            called=visit,seen=seen,forced_call=first(after.get(key(d,"write","forced"))),
            reached=int(end is not None),**got,acknowledged=score*permitted,followed=swapped*different,
            repaired=score*(1-got["deny"]),spoiled=(1-score)*got["deny"],strict=changed,
            pattern=score*a["exact"],fresh=score*a["unfamiliar"],
            new_pair=changed*a["unfamiliar"]*b["unfamiliar"],sentence=int(q["mode"]=="sentence"),
            quiet_reached=1-skipped,silent=silence,quiet_bad=(1-skipped)*(1-silence),
            remembered=readback,history=permitted*score*readback*silence*int(not (violation or wrong)),
            wrong_target=wrong,violations=violation,alt_violations=sum(
               int(r["down"] or r["wrong"] or r["double"] or r["early"]) for r in all_arms),
            attempts=sum(r["presses"] for r in actual),ticks=sum(r["ticks"] for r in actual),
            switched=int(bool(end and first_try and first(first_try)!=visit)),**opportunity)


def summary(rows):
    n=len(rows)
    assert n==len({(r["j"],r["draw"]) for r in rows}) and n%2==0 and n<=24
    skip={"actor","seed","j","draw","drive","old_drive","old_align","align"}
    z={k:sum(x[k] for x in rows) for k in rows[0] if k not in skip}
    by={(x["j"],x["draw"]):x for x in rows}
    z["both"]=sum(x["strict"]*by[x["j"],1]["strict"] for x in rows if x["draw"]==0)
    z["full_start"]=sum(x["strict"]*x["sentence"] for x in rows)
    z["new_full"]=sum(x["new_pair"]*x["sentence"] for x in rows)
    assert z["opportunity"]==z["helpful"]+z["tie"]+z["worse"]
    assert z["own"]==z["deny"]+z["repaired"]-z["spoiled"]
    z.update(n=n,benefit10=10*(z["own"]-z["deny"])-z["called"],
        over_forced10=10*(z["own"]-z["forced"])-z["called"]+z["forced_call"])
    safe=not (z["violations"] or z["wrong_target"] or z["quiet_bad"])
    delivery=int(n==24 and safe and z["different"]>=16 and
                   min(z[k] for k in ("start","aside","own","remembered","history"))>=20)
    switching=int(n==24 and z["opportunity"]>=4 and z["helpful"]*2>=z["opportunity"]
                  and z["helpful"]>=z["worse"]+2)
    recall=int(n==24 and z["strict"]>=4 and z["full_start"]>=2 and z["both"]>=1 and z["spoiled"]<=1
             and min(z["benefit10"],z["over_forced10"])>=20)
    fresh=int(n==24 and z["new_pair"]>=2 and z["new_full"]>=1)
    return dict(**z,clean=int(safe),sequence=delivery,choice=switching,benefit=recall,novel=fresh)


def inspect(t,h,a,i):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=run.spec(h,a,i,get)
    assert get(p/"settings.json")==cfg
    t["settings"].append(dict(actor=a,seed=i,settings=signature(cfg),parent=cfg["parent"],actor_code=signature(cfg["files"]),
              hand=cfg["hand"],protocol=cfg["protocol"],temperature=src.TEMPERATURE))
    checks=[]
    units=[]
    q=src.folder(h,a,i)
    original=get(q/"settings.json")
    for j in task.VISITS:
        path=p/("pair"+str(j)+".json")
        if not path.exists():
            break
        meta=dict(actor=a,seed=i,j=j)
        base,prior=trial.extract(h,a,i,j,original,get,src)
        current,after=trial.extract(h,a,i,j,cfg,get,run)
        assert current["earlier"]==digest(q/path.name)
        for d in task.SAMPLES:
            name="aside"+str(j)+"_"+str(d)
            assert base["checkpoints"].get(name)==current["parents"].get(str(d))
            assert (str(d) in current["parents"])==(key(d,"write") in after)
            unit=match(task.row(j,d),[task.author(task.row(j,c),prior[key(c,"intro")]["text"],
                    prior[key(c,"intro")]["receipt"]) for c in task.SAMPLES],d,prior,after)
            units.append(dict(**meta,draw=d,**unit))
        for x in after.values():
            m=x["receipt"]
            t["events"].append(dict(**meta,draw=x["draw"],phase=x["part"],arm=x["condition"],
                  reused=int("shared" in x),**{k:m[k] for k in
                  ("before","visible","owner","first","choice","view","page_calls","appeared","light",
                   "opened","raw","total_raw","presses","applied","dropped","misses","wrong","double",
                   "early","submitted","ticks","ink","down","complete","review","output","moved")}))
        checks.append(digest(path))
        t["sources"].append(dict(**meta,source=checks[-1],prior=current["earlier"],n=len(after),
              start=signature(current["parents"]),later=signature(current["checkpoints"]),
              movement_hash=current["movement"],answers=current["text"]))
    if units:
        t["cases"].extend(units)
        restored=complete=0
        if len(checks)==12:
            for name in ("result","restart"):
                if not (p/(name+".json")).exists():
                    break
                restored=int(name=="restart")
                complete=1
                assert get(p/(name+".json"))==dict(config=digest(p/"settings.json"),checks=checks,restored=restored)
        total=summary(units)
        passed=restored*total["sequence"]*total["choice"]*total["benefit"]*total["novel"]
        t["summary"].append(dict(actor=a,seed=i,restart=restored,complete=complete,passed=passed,**total))


def emit():
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            inspect(t,H,a,i)
    for k,rows in t.items():
        for j in range(0,len(rows),650):
            path="carryon_"+k+"_%02d.csv"%(1+j//650)
            report.output(path,rows[j:j+650])
            assert (report.HERE/"metrics"/path).stat().st_size<940000
    print("CARRYON",len(t["settings"]),len(t["cases"]),len(t["events"]))


if __name__=="__main__":
    emit()
