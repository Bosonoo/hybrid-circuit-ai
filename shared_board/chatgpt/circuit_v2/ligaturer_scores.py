"""Compare the single ending revision against previous free completions and matched controls."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ligaturer_run import parent,block,NATIVE,CHOICES
from ligature_run import (references,ARMS,PANELS,KEYS,CONDS,CHECKS,lessons,signature,
                          digest,LONG,other)
from ligature_scores import examine,inspect,summary,alphabet,SheetAlphabet
from ligature_cases import NEW,OLD
from spindle_cases import control,single,works,problems,TYPES


def answers(meta,now,previous,codec,mask,t):
    counts=defaultdict(list)
    assert set(now)==set(NATIVE)
    exercises=list(works())
    tasks={k:[x for x in problems() if x["task"]==k] for k in CHECKS if k not in TYPES}
    assert now["full"]==previous["prefix"]
    for k,first,questions in other():
        label=k+"_"+str(first)
        for i,msg in enumerate(questions):
            j=i+first
            if k in TYPES:
                assert msg==exercises[j][k]
                def grade(x):
                    return control(exercises[j],k,x)
            else:
                assert msg==tasks[k][j]["prompt"]
                def grade(x):
                    return single(x,tasks[k][j]["expected"])
            zero=previous["muted"][label][i]
            old=previous["prefix"][label][i]
            baseline=grade(zero)
            base=grade(old)
            for v in NATIVE:
                r=now[v][label][i]
                seq=examine(r,codec,mask,LONG)
                valid=grade(r)
                assert seq[0]==(zero["ids"]+[3])[0]
                d=dict(correct=valid,base=base,muted=baseline,
                       lost=int(base and not valid),gained=int(valid and not base),
                       limits=int(r["reason"]=="limit"),blocked=r["blocked"])
                counts[k,v].append(d)
                t["ordinary"].append(dict(**meta,task=k,j=j,variant=v,**d))
    out={}
    for k in CHECKS:
        for v in NATIVE:
            q=counts[k,v]
            assert len(q)==(12 if k in TYPES else 120)
            z=dict(n=len(q),**{x:sum(u[x] for u in q) for x in q[0]})
            out[k,v]=z
            t["controls"].append(dict(**meta,task=k,variant=v,**z))
    return out


def compare(panel,meta,lessons0,now,prev,codec,mask,t,res):
    assert now["full"]==prev["prefix"]
    assert set(now)==set(CHOICES)
    d,k=panel
    versions={**now,"muted":prev["muted"],"last":prev["last"],"wrong":prev["wrong"]}
    for v,table in versions.items():
        assert len(table)==8
        for scene in CONDS:
            sets=[]
            for form in range(2):
                key=k+str(form)+"_"+scene
                records=table[key]
                assert len(records)==12
                if scene=="reset":
                    assert all(x==records[0] for x in records)
                part=[]
                for i,r in enumerate(records):
                    gold=lessons0[i]
                    foil=lessons0[i^1]["expected"]
                    a=inspect(r,prev["muted"][key][i],gold,foil,codec,mask)
                    b=inspect(r,prev["prefix"][key][i],gold,foil,codec,mask)
                    a.update({"vs_full_"+x:b[x] for x in ("gained","lost","new_wrong")})
                    if v in NATIVE or v=="swap":
                        t["details"].append(dict(**meta,deck=d,role=k,variant=v,
                                                scene=scene,form=form,index=i,**a))
                    sets.append(a)
                    part.append(a)
                t["questions"].append(dict(**meta,deck=d,role=k,variant=v,
                                          scene=scene,form=form,**summary(part)))
            res[d,k,scene,v]=sets


def decision(p,c):
    def turn(v):
        return p["joined","name","user",v]
    x=turn("select")
    y=turn("muted")
    full=turn("full")
    gain=x["correct"]-y["correct"]
    def delta(v):
        return x["correct"]-turn(v)["correct"]
    previous=min(delta("last"),delta("wrong"))
    exchange=turn("swap")["opposite"]-x["opposite"]
    old=[p[d,k,"user","select"] for d in OLD for k in KEYS]
    new=[p[d,"name","user","select"] for d in NEW]
    reset=max(p[d,k,"reset","select"]["correct"] for d,k in PANELS)
    loss=max(q["lost"] for q in old)
    drop=max(q["vs_full_lost"] for q in old)
    opposite=max(q["new_wrong"] for q in old+new)
    ctrl=[c[k,"select"] for k in CHECKS]
    lost=max(100*(e["muted"]-e["correct"])/e["n"] for e in ctrl)
    change=max(100*(e["base"]-e["correct"])/e["n"] for e in ctrl)
    damage=loss<=1 and opposite<=1 and lost<=2
    passed=(gain>=8 and previous>=4 and x["pairs"]-y["pairs"]>=4 and damage)
    health=(x["correct"]>=40 and min(q["correct"] for q in old)>=20 and reset<=1)
    revise=(delta("full")>=4 and x["pairs"]-full["pairs"]>=2 and delta("lag")>=4 and
            delta("turned")>=4 and delta("never")>=-2)
    return dict(n=48,first=x["start"],correct=x["correct"],raw=x["raw"],pairs=x["pairs"],
        over_muted=gain,over_full=delta("full"),over_lag=delta("lag"),over_never=delta("never"),
        over_turned=delta("turned"),over_old=previous,pair_change=x["pairs"]-full["pairs"],
        donors=exchange,lost=loss,lost_from_full=drop,added_opposite=opposite,
        retest_loss=lost,retest_from_full=change,reset=reset,minimum=min(q["correct"] for q in old),
        retained=int(damage),spelling=int(passed),practical=int(health),revision=int(revise),
        transferred=int(exchange>=6),passed=int(passed and health and revise and exchange>=6))


def emit():
    t=defaultdict(list)
    h=report.DATA
    if not (h/"v2ligatureaudit/spindle3.json").exists():
        return
    doc,aud=references(h)
    codec=alphabet(h)
    mask=SheetAlphabet(h/"v2books/edition1/alphabet.json").mask
    for i in (1,2,3):
        for v in ARMS:
            path=Path("v2ligaturer"+v+str(i))
            if not (h/path).is_dir():
                continue
            parent_path,prev,cfg=parent(h,v,i,doc,aud)
            complete=(h/path/"result.json").exists()
            m=dict(arm=v,seed=i)
            if complete:
                r=report.read(path/"result.json")
                assert cfg==r["settings"] and r["state"]==prev["state"]+2
                assert r["parts"].keys()==prev["parts"].keys()
            t["settings"].append(dict(**m,parent=cfg["parent"],config=signature(cfg),
                               case=prev["settings"]["case"],complete=int(complete),
                               weight=cfg["body"],state=prev["state"]+2,**cfg["source"]))
            groups={}
            controls=None
            for panel in (*PANELS,("other","checks")):
                title="_".join(panel)
                receipt=path/(title+".json")
                if not (h/receipt).exists():
                    assert not complete
                    continue
                q=report.read(receipt)
                if complete:
                    assert digest(h/receipt)==r["parts"][title]
                assert q["settings"]==signature(cfg)
                data=(h/path/(title+".private")).read_bytes()
                assert sha256(data).hexdigest()==q["private"]
                newer=json.loads(data)
                original=block(parent_path,title,prev)
                t["records"].append(dict(**m,panel=title,seconds=q["seconds"],restarts=q["restarts"],
                    inputs=prev["parts"][title],private=q["private"],receipt=digest(h/receipt)))
                if title=="other_checks":
                    controls=answers(m,newer,original,codec,mask,t)
                    continue
                assert q["restarts"]==72
                compare(panel,m,lessons(doc["pool"],*panel),newer,original,codec,mask,t,groups)
                assert q["counts"]["select"]==q["counts"]["turned"]
                for flag in NATIVE:
                    stats=q["counts"][flag]
                    for step,w in zip(("message","filler","short","long"),stats,strict=True):
                        assert 0<=w["kept"]<=w["terminal"]
                        if flag=="full":
                            assert w["kept"]==w["terminal"]
                        if flag=="never":
                            assert w["kept"]==0
                        t["writes"].append(dict(**m,panel=title,variant=flag,step=step,**w))
            for k0 in (*CHOICES,"muted","last","wrong"):
                for scene in CONDS:
                    if all((d,"name",scene,k0) in groups for d in NEW):
                        groups["joined","name",scene,k0]=[row for d in NEW
                             for row in groups[d,"name",scene,k0]]
            panels={key:summary(s) for key,s in groups.items()}
            for (deck,k,scene,variant),info in panels.items():
                t["panels"].append(dict(**m,deck=deck,role=k,scene=scene,variant=variant,**info))
            if complete:
                t["decisions"].append(dict(**m,**decision(panels,controls)))
    print("LIGATURER",len(t["records"]),len(t["details"]),len(t["decisions"]))
    for key,rows in t.items():
        if not rows:
            continue
        if key in ("questions","ordinary","details"):
            for i in range(0,len(rows),2400):
                report.output("ligaturer_"+key+"_%02d.csv"%(i//2400+1),rows[i:i+2400])
        else:
            report.output("ligaturer_"+key+".csv",rows)


if __name__=="__main__":
    emit()
