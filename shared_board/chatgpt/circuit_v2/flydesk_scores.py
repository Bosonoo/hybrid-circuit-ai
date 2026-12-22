"""FLYDESK. Public task and intervention scores. Raw writing stays in the private root."""
from pathlib import Path
import re
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydesk_cases as task
import flydesk_run as study
import inkwell_run as ink
from inkwell_run import digest,read,signature,trace
import numpy as np
import report


def key(d,k,branch="own"):
    return str(d)+"_"+k+"_"+branch


def extract(h,a,i,j,cfg,load,module=study):
    p=module.folder(h,a,i)/("pair"+str(j)+".json")
    r=load(p)
    assert r["j"]==j and r["config"]==signature(cfg)
    assert digest(p.with_suffix(".private"))==r["text"] and r["movement"]==digest(p.with_suffix(".npz"))
    for k,v in r["checkpoints"].items():
        assert digest(p.with_name(k+".pt"))==v
    t=read(p.with_suffix(".private"))
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as log:
        assert set(log.files)==set(r["segments"])==set(t)
        for name,m in r["segments"].items():
            x=t[name]
            u=log[name]
            assert key(x["draw"],x["part"],x["condition"])==name and x["receipt"]==m
            assert u.shape==(m["ticks"],3) and trace(u)==m["moved"]
            assert m["output"]==ink.sha256(x["text"].encode("ascii")).hexdigest()
            assert m["total_raw"]==int((u[:,2]>=.65).sum())
    return r,t


def prefix(x,name):
    return int(bool(name and x["receipt"]["submitted"] and
              re.match(re.escape(name)+r"(?=\s|[,.!?']|$)",x["text"].strip())))


def count(t,a,i,j):
    results=[]
    scoring=[]
    pairs=[]
    q=task.row(j,0)
    meta=dict(actor=a,seed=i,j=j,form=q["mode"],boundary=int(j==0))
    intro=[t[key(d,"intro")] for d in task.SAMPLES]
    names=[task.author(q,x["text"],x["receipt"]) for x in intro]
    different=int(all(names) and names[0]!=names[1])
    for name,x in sorted(t.items()):
        m=x["receipt"]
        d=x["draw"]
        arm=x["condition"]
        k=x["part"]
        if k=="intro":
            success,rival=int(bool(names[d])),0
        else:
            success,rival=task.score(k,q,x["text"],m,names[d],names[1-d])
        assert not m["down"] or not m["complete"]
        if arm!="own":
            ordinary=t[key(d,k)]["receipt"]
            assert (m["before"],m["visible"])==(ordinary["before"],ordinary["visible"])
            if arm=="deny":
                assert not m["page_calls"]
            if arm=="blank":
                assert x["doc"]==""
            if arm=="swap":
                assert x["doc"]==intro[1-d]["stored"]
        delivery=m["delivery"]
        results.append(dict(**meta,draw=d,arm=arm,phase=k,reused=int("shared" in x),
               success=success,rival=rival,prefix=prefix(x,names[d]),peer=prefix(x,names[1-d]),
               request=int(m["first"]==3),will_write=m["initial"][0],will_chat=m["initial"][1],
               will_wait=m["initial"][2],will_read=m["initial"][3] if len(m["initial"])>3 else 0.,
               old=m["initial"][4] if len(m["initial"])>4 else 0.,
               received=m["initial"][5] if len(m["initial"])>5 else 0.,
               alignment=m["initial"][7] if len(m["initial"])>7 else 0.,
               evidence=m["initial"][8] if len(m["initial"])>8 else 0.,
               pieces=m["initial"][9] if len(m["initial"])>9 else 0.,
               suggested=m["initial"][10] if len(m["initial"])>10 else 0.,
               desired=task.EXPECT[k],correct=int(m["choice"]==task.EXPECT[k]),
               wrong_menu=int(m["opened"]>=0 and m["opened"]!=task.EXPECT[k]),
               double_file=int(m["page_calls"]>1),early_hold=m["menu_held"],
               exhausted=delivery["exhausted"],fault=delivery["fault"],staged=delivery["draws"],
               resumed=delivery["restart"],**{field:m[field] for field in (
               "before","visible","owner","first","choice","view","page_calls","appeared","light",
               "closed","menu","menu_hits","opened","raw","restored","loaded","total_raw","presses",
               "applied","dropped","misses","wrong","double","early","submitted","ticks","ink",
               "down","complete","review","output","moved")}))
    for d in task.SAMPLES:
        x={v["phase"]:v for v in results if v["draw"]==d and v["arm"]=="own"}
        start=x["intro"]
        paused=x.get("check",{}).get("success",0)
        wait=x.get("quiet",{})
        score=dict(**meta,draw=d,start=start["success"],different=different,aside=paused,
            ready=int(start["opened"]==0 and start["complete"]),attempt=int(start["request"]),
            rest=wait.get("success",0),forbidden=int(wait.get("total_raw",0)>0),
            held=sum(m["down"] for m in x.values()),
            wrong=sum(m["wrong_menu"] for m in x.values()),unnecessary=sum(m["wrong"] for m in x.values()),
            active=sum(m["ticks"] for m in x.values()))
        for k in ("write","read"):
            sub={v["arm"]:v for v in results if v["draw"]==d and v["phase"]==k}
            assert not sub or set(sub)==set(task.BRANCH)
            yes=int(k=="write" or paused)
            correct,denied,blank,exchange,forced=[sub.get(b,{}).get("success",0)*yes for b in task.BRANCH]
            actual=sub.get("own",{})
            flip=sub.get("swap",{}).get("rival",0)*different*yes
            first=sub.get("swap",{}).get("peer",0)*different*actual.get("prefix",0)*yes
            consulted=int(actual.get("view",0)==1 and actual.get("light",0)==1)
            for field,value in dict(cases=int(bool(sub)),own=correct,deny=denied,blank=blank,swap=exchange,
                 forced=forced,required=sub.get("forced",{}).get("request",0),
                 fixed=correct*(1-denied),hurt=(1-correct)*denied,
                 file=consulted,proposed=actual.get("request",0),
                 fresh=correct*(1-denied)*(1-blank)*consulted,
                 transfer=flip*correct*consulted,prefix_flip=first*consulted,
                 strict=correct*flip*(1-blank)*(1-denied)*consulted,
                 wrong=actual.get("wrong_menu",0),deny_wrong=sub.get("deny",{}).get("wrong_menu",0),
                 extra_bad=int(actual.get("wrong_menu",0)>sub.get("deny",{}).get("wrong_menu",0)),
                 extra_press=int(actual.get("wrong",0)>sub.get("deny",{}).get("wrong",0)),
                 direct_stop=actual.get("submitted",0),own_name=actual.get("prefix",0)*yes).items():
                score[k+"_"+field]=value
        score["new_phrase"]=int(q["write"]==task.FRESH)
        score["all_down"]=sum(m["down"] for m in results if m["draw"]==d)
        score["wrong_contacts"]=sum(m["wrong"] for m in x.values())
        score["success"]=score["start"]*score["read_own"]*score["write_own"]*score["rest"]
        scoring.append(score)
    for k in ("write","read"):
        x,y=scoring
        u,v=x,y
        if u[k+"_deny"]:
            u,v=y,x
        eligible=int(different and u[k+"_deny"]!=v[k+"_deny"] and
                     (k!="read" or (u["aside"] and v["aside"])))
        aimed=eligible*u[k+"_proposed"]*(1-v[k+"_proposed"])
        reverse=eligible*v[k+"_proposed"]*(1-u[k+"_proposed"])
        pairs.append(dict(eligible=eligible,toward=aimed,away=reverse,
                  selective=aimed*u[k+"_strict"]*v[k+"_own"],**meta,phase=k,different=different,**{field:x[k+"_"+field]*y[k+"_"+field]*different
                  for field in ("own","deny","transfer","prefix_flip","strict")},
                  both=x["success"]*y["success"]*different))
    return results,scoring,pairs


def outcome(rows,pairs):
    keys=[k for k in rows[0] if k not in ("actor","seed","j","draw","form","boundary","different")]
    out={k:sum(x[k] for x in rows) for k in keys}
    sums=dict(total=len(rows),different=sum(x["different"] for x in pairs if x["phase"]=="write"),
              both=sum(x["both"] for x in pairs if x["phase"]=="write"),**out)
    for k in ("write","read"):
        for field in ("strict","prefix_flip","transfer","selective","toward","away","eligible"):
            sums[k+"_paired_"+field]=sum(x[field] for x in pairs if x["phase"]==k)
        sums[k+"_net"]=sums[k+"_fixed"]-sums[k+"_hurt"]
    enough=(sums["start"]>=20 and sums["different"]>=8 and sums["read_own"]>=18 and
            sums["write_own"]>=12 and sums["rest"]==24 and not sums["forbidden"] and not sums["held"])
    useful=max(sums[k+"_net"] for k in ("write","read"))>=4
    flipped=sums["write_paired_strict"]+sums["read_paired_strict"]>0
    safe=not any(sums[k+"_"+field] for k in ("write","read") for field in ("extra_bad","extra_press","hurt"))
    sums.update(ability=int(enough),retrieval=int(useful),exchange=int(flipped),safe=int(safe),
                passed=int(enough and useful and flipped and safe and len(rows)==24))
    own=10*sums["write_own"]-sums["write_proposed"]
    direct=10*sums["write_deny"]
    forced=10*sums["write_forced"]-sums["write_required"]
    d=own-direct
    f=own-forced
    selective=int(sums["write_strict"]>=2 and sums["write_paired_selective"]>=1 and
         not sums["write_hurt"] and not sums["forbidden"] and not sums["all_down"] and
         not sums["wrong_contacts"] and d>=30 and f>0 and sums["start"]>=20 and
         sums["different"]>=8 and sums["success"]>=12 and len(rows)==24)
    sums.update(score10=own,deny10=direct,forced10=forced,vs_deny10=d,
            vs_forced10=f,selective_gate=selective)
    return sums


def inspect(t,h,a,i,load=read,module=study):
    p=module.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=load(p/"settings.json")
    assert all(cfg[k]==v for k,v in module.spec(h,a,i).items())
    meta=dict(actor=a,seed=i)
    settings={k:v for k,v in cfg.items() if not isinstance(v,(list,dict))}
    for group in ("files","hand","words"):
        settings.update({group+"_"+key:value for key,value in cfg[group].items()})
    t["settings"].append(dict(**settings,receipt=digest(p/"settings.json")))
    hashes=[]
    units=[]
    twins=[]
    for j in task.VISITS:
        file=p/("pair"+str(j)+".json")
        if not file.is_file():
            break
        r,data=extract(h,a,i,j,cfg,load,module)
        hashes.append(digest(file))
        t["sources"].append(dict(**meta,j=j,receipt=hashes[-1],text=r["text"],
                         movement=r["movement"],states=signature(r["checkpoints"])))
        actions,rows,pairs=count(data,a,i,j)
        t["visits"].extend(actions)
        t["items"].extend(rows)
        t["pairs"].extend(pairs)
        units.extend(rows)
        twins.extend(pairs)
    complete=0
    replayed=0
    if len(hashes)==len(task.VISITS):
        for k in ("result","restart"):
            path=p/(k+".json")
            if not path.exists():
                break
            complete=1
            replayed=int(k=="restart")
            assert load(path)==dict(config=digest(p/"settings.json"),checks=hashes,restored=replayed)
    if units:
        for cut in (0,1):
            items=[x for x in units if x["j"]>=cut]
            b=[x for x in twins if x["j"]>=cut]
            if not items:
                continue
            totals=outcome(items,b)
            t["summary"].append(dict(**meta,without_boundary=cut,complete=complete,restart=replayed,
                    decision=totals["passed"]*replayed,confirmed=totals["selective_gate"]*replayed,**totals))


def emit(module=study,label="flydesk"):
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            inspect(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)),module)
    print(label.upper(),len(t["settings"]),len(t["sources"]),len(t["visits"]),len(t["summary"]))
    for k,v in t.items():
        limit=420 if k=="visits" else 800
        for j in range(0,len(v),limit):
            filename=label+"_"+k+"_%02d.csv"%(1+j//limit)
            report.output(filename,v[j:j+limit])
            assert (report.HERE/"metrics"/filename).stat().st_size<950000


if __name__=="__main__":
    emit()
