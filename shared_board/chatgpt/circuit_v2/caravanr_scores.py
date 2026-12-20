"""CARAVANR. Rebuild each path from the pen command tape. No decision on a prefix."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from caravanr_run import school,case,sources,VIEWS,sign,mark,audit,RULES,LIMIT,grade
from caravan_scores import decide,summary,motor,gate
import caravan_scores as first


def have(p):
    return (report.DATA/p).is_file()


def proof(p):
    return mark((report.DATA/p).read_bytes())


def fit(family,seed,rule,t):
    folder=Path("v2caravanrfit"+family+str(seed))
    tag="fresh"+rule
    done=folder/(tag+".json")
    if not have(done):
        return
    z=report.read(folder/"settings.json")
    a=report.read(done)
    assert z==school.settings(family,seed,z["origin"])
    assert z["lock"]==school.LOCK and a["settings"]==school.signature(z)
    assert a["sha"]==proof(folder/(tag+".f32")) and a["method"]==rule
    assert a["restart"]==list(range(101,111))
    rows=a["updates"]
    assert [v["step"] for v in rows]==list(range(1,513))
    assert a["train"]["course"]==school.signature(list(school.training(seed)))
    meta=dict(family=family,seed=seed,rule=rule)
    t["fits"].append(dict(**meta,base=z["origin"]["language"]["language"]["sha256"],
          start=z["initial"],parameters=z["count"],steps=z["steps"],batch=z["batch"],order=z["order"],
          rate=z["lr"],clip=z["clip"],decay=z["decay"],head=a["sha"],restored=len(a["restart"]),
          loss0=rows[0]["loss"],loss_end=rows[-1]["loss"],updates_sec=a["seconds"],**a["train"]))
    t["settings"].append(dict(**meta,sha=a["settings"],**z["code"]))
    for x in rows:
        t["updates"].append(dict(**meta,**x))
    return dict(method=rule,origin=z["origin"],weights=a["sha"],settings=a["settings"])


def collect(folder,cfg,view,meta,t):
    stem=folder/view
    rows=[]
    hashes=[]
    for n,d in enumerate(case(view)):
        title=stem/("trial"+str(n)+".json")
        if not have(title):
            break
        e=report.read(title)
        assert e["setting"]==cfg and e["index"]==d["index"] and e["cases"]==sign(d)
        assert e["view"]==view and e["intent"]==d["intent"]
        hashes.append(proof(title))
        r=dict(**meta,view=view,number=n,pair=n//4,case=d["index"],**decide(d,e),elapsed=e["seconds"])
        if view in ("fresh","blind"):
            r.update(motor(e,d,title))
            r["delivered"]=int(r["exact"] and r["paint2"] and r["protected"] and d["intent"])
        rows.append(r)
        t["receipts"].append(dict(**meta,view=view,number=n,frame=e["frame"],state=e["state"],sha=hashes[-1]))
    if not rows:
        return
    t["items"].extend(rows)
    whole=have(stem/"complete.json")
    if whole:
        assert len(rows)==96 and report.read(stem/"complete.json")==dict(setting=cfg,receipts=hashes)
    y=summary(rows)
    t["panels"].append(dict(**meta,view=view,finished=int(whole),**y,**(gate(y) if whole else {})))
    if whole:
        return y


def assessment(folder,origin,meta,t):
    if not have(folder/"settings.json"):
        return {}
    cfg=report.read(folder/"settings.json")
    seed=meta["seed"]
    doc=report.read(Path("v2friezefit"+str(seed))/"fit.json")
    assert cfg==dict(**meta,lock=school.LOCK,model=origin,hand=doc["sha"],code=sources(),limit=LIMIT)
    ref=proof(folder/"settings.json")
    t["origins"].append(dict(**meta,receipt=ref,hand=doc["sha"],**sources()))
    return {v:collect(folder,ref,v,meta,t) for v in (("blind","late") if meta["prior"] else VIEWS)}



def contrast(new,prior):
    x,y=new["fresh"],new["blind"]
    known=new["known"]["exact"]-prior["known"]["exact"]
    rev=new["reverse"]["exact"]-prior["reverse"]["exact"]
    late=new["late"]["exact"]-prior["late"]["exact"]
    upright=int(all(gate(u)["fresh_ok"] for u in (x,y)))
    helpful=int(upright and known>=-2 and min(rev,late)>=6)
    general=int(helpful and all(gate(new[k])["choice_ok"] for k in ("known","reverse","late")))
    return dict(original=prior["fresh"]["delivered"],fresh=x["delivered"],fresh_pairs=x["complete_pairs"],
        fresh_wrong=x["bad_moves"],fresh_gain=x["exact"]-prior["fresh"]["exact"],
        extra=prior["blind"]["delivered"],blind=y["delivered"],blind_pairs=y["complete_pairs"],
        blind_wrong=y["bad_moves"],known_change=known,rev=new["reverse"]["exact"],rev_gain=rev,
        back=new["late"]["exact"],back_gain=late,cut=new["cut"]["exact"],
        both_forward=upright,helpful=helpful,passed=general)


def old_summary(family,seed,rule,key):
    # All earlier traces are verified in caravan_scores, which remains
    # the sole source of the first decision. Verify the inputs used here too.
    folder=Path("v2caravan"+rule+family+str(seed))
    stem=folder/key
    seal=report.read(stem/"complete.json")
    assert len(seal["receipts"])==96 and seal["setting"]==proof(folder/"settings.json")
    rows=[]
    for j,d in enumerate(first.case(key)):
        p=stem/("trial"+str(j)+".json")
        assert proof(p)==seal["receipts"][j]
        e=report.read(p)
        assert e["setting"]==seal["setting"] and e["cases"]==sign(d)
        a=first.decide(d,e)
        rows.append(a)
    result=summary(rows)
    if key=="fresh":
        ref=report.HERE/"metrics"/"caravan_panels.csv"
        import csv
        panel=[z for z in csv.DictReader(ref.read_text(encoding="utf8").splitlines()) if z["family"]==family
               and z["seed"]==str(seed) and z["rule"]==rule and z["view"]==key]
        assert len(panel)==1 and panel[0]["finished"]=="1"
        assert all(int(panel[0][f])==v for f,v in result.items())
        result["delivered"]=int(panel[0]["delivered"])
    return result


def one(t,family,seed,rule):
    meta=dict(family=family,seed=seed,rule=rule)
    old=defaultdict(list)
    old_model=first.fit(family,seed,rule,old)
    slot=rule+family+str(seed)
    fixed=assessment(Path("v2caravancontrol"+slot),old_model,dict(**meta,prior=True),t)
    model=fit(family,seed,rule,t)
    if not model:
        return
    a=old["fits"][0]
    b=t["fits"][-1]
    for v in ("base","start","parameters","steps","batch","order","rate","clip","decay","examples"):
        assert a[v]==b[v]
    t["exposure"].append(dict(**meta,prior=a["units"],now=b["units"],more=b["units"]-a["units"],
                               old_course=a["course"],new_course=b["course"],same_initial=1))
    changed=assessment(Path("v2caravanr"+slot),model,dict(**meta,prior=False),t)
    if len(changed)==6 and len(fixed)==2 and all(changed.values()) and all(fixed.values()):
        fixed.update({k:old_summary(family,seed,rule,k) for k in ("known","fresh","reverse")})
        t["decisions"].append(dict(**meta,**contrast(changed,fixed)))


def emit():
    assert sign(audit())==school.LOCK
    t=defaultdict(list)
    for family in school.FAMILIES:
        for i in (1,2,3):
            for r in RULES:
                one(t,family,i,r)
    for key,x in list(t.items()):
        if key in ("updates","items","receipts"):
            for i in range(0,len(x),1000):
                report.output("caravanr_"+key+"_"+str(i//1000+1)+".csv",x[i:i+1000])
        elif x:
            report.output("caravanr_"+key+".csv",x)
    print("CARAVANR",len(t["fits"]),len(t["panels"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
