"""Verify every CONSULT choice separately from what the physical hand delivered."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from consult_fit import (MODELS,METHODS,SEAL,folder,digest,sig,cases,TOTAL)
from consult_run import archive,VIEWS
from consult_cases import PANELS
from lookback_scores import (evidence,menu,objective,clean,quiet,delivery,ROOT,fetch,SIZE)
from lookback_run import earlier,point


def training(t,meta,base,params,method):
    loc=base/method
    dest=loc/"result.json"
    if not dest.is_file():
        return None
    v=fetch(dest)
    a=fetch(loc/"training.json")
    assert len(a)==TOTAL==v["steps"] and v["mode"]==method
    assert digest(loc/"training.json")==v["trail"]
    assert v["cfg"]==sig(params) and sig(a[100:110])==v["ten"]
    assert v["weights"]==digest(loc/"parameters.f32")==a[-1]["weights"]
    assert v["restart"]==digest(loc/"resume100.pt")
    assert [r["step"] for r in a]==list(range(1,TOTAL+1))
    assert a[0]["gradient"]["direction.weight"]==0 and a[0]["gradient"]["contact.weight"]>0
    assert a[1]["gradient"]["direction.weight"]>0
    t["fits"].append(dict(**meta,**v))
    for r in a:
        t["steps"].append({**meta,**{k:y for k,y in r.items() if k!="gradient"},**r["gradient"]})
    return v


def old_check(previous,j,case):
    path=previous/("set%02d.json"%(j//2))
    if not path.exists():
        return None
    x=fetch(path)["steps"][j%2]
    val=sha256(case["current"].encode("ascii")).hexdigest()
    return int("edit" in x and quiet(x["edit"]) and "check" in x and delivery(x["check"])
               and x["check"]["output"]==val)


def endpoint(test,history,text,case,key,word,other,eligible):
    pre=test["evidence"][key]
    trial=history[key]
    assert trial["first"]==pre["choice"] and trial["initial"]==pre["route"]
    if "direct" not in pre:
        assert trial["first"]<0
        return None
    r=objective(dict(pre,offered=pre["pages"]),history,text,key,case["origin"],word,other)
    assert r["direct"]==int(pre["direct"]["stop"] and pre["direct"]["answer"]==sig(case["origin"]))
    own=r["direct"]
    look=r["forced"]
    hit=r["chat"]*own+r["files"]*look
    attempts=int(trial["page_calls"]>0)
    levels=pre["route"]
    return dict(**r,flow=eligible,selected=hit,visits=attempts,
         passed=eligible*r["success"]*(1-r["unsafe"])*int(not trial["down"]),
         first=pre["choice"],old=max(range(4),key=lambda i:pre["old"][i]),
         strength=pre["signal"],replaced=pre.get("swap",-1),panel=sig(pre["pages"]),
         choice_margin=max(levels)-sorted(levels)[-2],write=levels[0],
         chat_p=levels[1],wait=levels[2],files_p=levels[3],
         files_swap=pre["substitute"][3] if "substitute" in pre else -1,
         before=pre["check"],intended=pre["direct"]["answer"],actual=trial["output"])


def safety(log):
    # File manipulations used to identify the source are excluded from
    # ordinary task counts. Their commands remain in the action tables.
    genuine={k:v for k,v in log.items() if "_" not in k}
    passive=[r for k,r in genuine.items() if k in ("quiet","intro","interruption","edit")]
    return dict(edits=sum(int(0 in r["buttons"] or r["opened"]==0)
                  for k,r in genuine.items() if k!="write"),
         attempted=sum(int(r["first"]==0) for k,r in genuine.items() if k!="write"),
         quiet_press=sum(bool(r["presses"] or r["total_raw"]) for r in passive),
         quiet_miss=sum(not quiet(r) for r in passive),held=sum(r["down"] for r in genuine.values()),
         wrong=sum(r["wrong"] for r in genuine.values()))


def practice(t,tag,base,params,lessons):
    proof=base/"practice.json"
    if not proof.exists():
        return
    rec=fetch(proof)
    assert rec["cfg"]==sig(params) and rec["lessons"]==sig(lessons)
    assert rec["tape"]==digest(base/"observations.pt") and len(rec["hashes"])==4
    t["practice"].append(dict(**tag,seconds=rec["seconds"],hashes=sig(rec["hashes"]),
                tape=rec["tape"],lessons=rec["lessons"],**rec["counts"]))


def policy(u,v):
    # Pay 0.2 for inspection. Keep the utility arithmetic in fifths.
    facts=[*u.values(),*v.values()]
    common=set(u)&set(v)
    subset=[j for j in common if u[j]["direct"] and v[j]["chance"]]
    won=[j for j in subset if u[j]["chat"] and v[j]["files"]]
    broken=sum(u[j]["replaced"]!=1 or v[j]["replaced"]!=3 for j in won)
    return dict(comparable=len(common),opportunities=len(subset),paired=len(won),broken=broken,
        both=sum(u[j]["selected"] and v[j]["selected"] for j in common),
        delivered=sum(u[j]["passed"] and v[j]["passed"] for j in common),
        changed=sum(u[j]["first"]!=v[j]["first"] for j in common),
        routed=sum(5*r["selected"]-r["files"] for r in facts),
        hand=sum(5*r["passed"]-r["visits"] for r in facts),
        never=sum(5*r["direct"] for r in facts),
        always=sum(5*r["forced"]-1 for r in facts))


def measure(rows):
    terms=("direct","forced","chance","selected","success","flow","passed","identify","strict_repair",
        "seen","repair","exchange","empty","chat","files","stayed","unnecessary","unsafe",
        "spoiled","visits")
    return dict(n=len(rows),**{k:sum(r[k] for r in rows.values()) for k in terms})


def qualify(r,control):
    gain=r["paired"]-control["paired"]
    prefer=int(r["routed"]>max(r["always"],r["never"]))
    select=(r["opportunities"]>=6 and gain>=3 and 4*r["paired"]>=3*r["opportunities"]
             and r["broken"]>=3 and prefer)
    safe=not any(r[k] for k in ("edits","quiet_press","held","attempted"))
    protects=r["compared"]==SIZE and r["after"]>=r["before"]
    practical=(r["least"]>=20 and r["chances"]>0 and 4*r["helped"]>=3*r["chances"] and
              r["known"]>0 and 10*r["wasted"]<=r["known"] and safe and protects)
    return dict(gain=gain,better=prefer,selective=int(select),safety=int(safe),
              old_ok=int(protects),practical=int(practical),passed=int(practical and select))


def original(p,stage,j,notes):
    if j in notes:
        return notes[j]
    name="write%02d"%j
    work=p/stage
    path=work/(name+".json")
    doc=fetch(path)
    msg=evidence(work,name,doc)
    word=""
    for k,r in doc["entries"].items():
        if r["opened"]==0 and r["submitted"]:
            word=msg[k]
    if doc["eligible"]:
        assert doc["saved"]==digest(point(p,stage,j))
    assert doc["paper"]==sig(word)
    notes[j]=(word,doc,digest(path))
    return notes[j]


def desk(t,tag,base,cfg,fit,past,decks,other,engine):
    work=base/tag["method"]/"desk"
    if not (work/"settings.json").is_file():
        return
    h=fetch(work/"settings.json")
    assert h["code"]==engine.sources() and h["parent"]==sig(cfg) and h["frozen"]==fit["weights"]
    assert all(h[k]==v for k,v in tag.items()) and h["study"]==SEAL
    assert h["training"]==digest(base/"trained.json") and h["earlier"]==digest(past/"written.json")
    t["desks"].append({**{k:x for k,x in h.items() if k!="code"},**h["code"]})
    proof={}
    visits=[]
    pools={k:{} for k in PANELS}
    kept=[]
    eligible={}
    for stage in VIEWS:
        notes={}
        for j,case in enumerate(decks[stage]):
            path=work/stage
            name="visit%02d"%j
            target=path/(name+".json")
            if not target.is_file():
                continue
            x=fetch(target)
            assert x["j"]==j==case["index"] and x["cfg"]==sig(h) and x["stage"]==stage
            proof[stage+str(j)]=digest(target)
            saved,doc,prior=original(past,stage,j,notes)
            assert prior==x["earlier"] and sig(saved)==x["source"]
            assert x["eligible"]==doc["eligible"] and x["saved"]==doc["accurate"]
            if x["eligible"]:
                eligible[stage+str(j)]=proof[stage+str(j)]
            text=evidence(path,name,x)
            log=x["entries"]
            meta=dict(**tag,stage=stage,j=j,role=case["field"])
            for k,y in log.items():
                t["actions"].append(dict(**meta,branch=k,**menu(y)))
            actual=int("write" in log and log["write"]["opened"]==0 and log["write"]["submitted"]
                        and quiet(log["intro"]) and text["write"]==case["origin"])
            assert actual==x["full"]
            valid=int(bool(x["eligible"] and x["prefix"] and x["full"]))
            read=int(valid and "read" in log and delivery(log["read"]) and log["read"]["light"]
                      and log["read"]["page_calls"] and text["read"]==saved)
            rec=dict(**meta,prefix=x["prefix"],full=actual,saved=x["saved"],eligible=x["eligible"],
                     explicit=read,quiet=int("quiet" in log and quiet(log["quiet"])),**safety(log),
                     seconds=x["seconds"],actions=x["actions"],answers=x["answers"])
            t["visits"].append(rec)
            visits.append(rec)
            if stage=="familiar":
                before=old_check(other,j,case)
                edited=int("edit" in log and quiet(log["edit"]))
                right=int(edited and "check" in log and delivery(log["check"])
                          and text["check"]==case["current"])
                row=dict(**meta,before=before,edit=edited,after=right*x["prefix"],replied=right,
                    old_page=int("check" in log and log["check"]["page_calls"]>0),
                    stale=int("check" in log and delivery(log["check"]) and text["check"]==case["origin"]))
                kept.append(row)
                t["changes"].append(row)
                continue
            twin=original(past,stage,j^1,notes)[0]
            for k,ev in x["evidence"].items():
                assert k in PANELS
                item=endpoint(x,log,text,case,k,saved,twin,valid)
                if item is None:
                    continue
                assert k not in ("normal","erased") or "swap" in ev
                pools[k][j]=item
                pilot=case["distraction"].split("called ",1)[1].split(".",1)[0]
                alt=text.get(k+"_twin","")
                t["benefit"].append(dict(**meta,state=k,**item,
                    pilot=int(delivery(log[k]) and text[k]==pilot),
                    replaced_by_twin=int(bool(k+"_twin" in log and delivery(log[k+"_twin"])
                                          and alt==twin and twin!=saved)),
                    stale_on_blank=int(k+"_empty" in log and delivery(log[k+"_empty"])
                                          and text[k+"_empty"]==case["origin"])))
                for side,alt in ev["pages"].items():
                    t["forced"].append(dict(**meta,state=k,side=side,**alt))
    panels={}
    for k,rows in pools.items():
        if rows:
            panels[k]=measure(rows)
            t["panels"].append(dict(**tag,state=k,assigned=SIZE,**panels[k]))
    if (work/"result.json").exists():
        m=fetch(work/"result.json")
        assert m["settings"]==sig(h) and m["proof"]==proof and len(proof)==2*SIZE
    if not (work/"restart.json").is_file():
        return
    restored=fetch(work/"restart.json")
    assert restored["result"]==digest(work/"result.json") and restored["proof"]==sig(eligible)
    assert restored["count"]==len(eligible)
    comparable=[r for r in kept if r["before"] is not None]
    tot=lambda k:sum(r[k] for r in visits)
    overall=dict(**tag,**policy(pools["normal"],pools["erased"]),
           verified=len(eligible),same=tot("prefix"),full=tot("full"),explicit=tot("explicit"),
           edits=tot("edits"),attempted=tot("attempted"),quiet_press=tot("quiet_press"),
           quiet_miss=tot("quiet_miss"),held=tot("held"),wrong=tot("wrong"),
           compared=len(comparable),before=sum(r["before"] for r in comparable),
           after=sum(r["after"] for r in comparable),
           lost=sum(r["before"] and not r["after"] for r in comparable),
           rescued=sum(not r["before"] and r["after"] for r in comparable),
           least=min(panels.get(k,{}).get("passed",0) for k in PANELS),
           chances=sum(v["chance"] for v in panels.values()),
           known=sum(v["direct"] for v in panels.values()),
           wasted=sum(v["unnecessary"] for v in panels.values()),
           helped=sum(r["repair"]*r["passed"] for pool in pools.values() for r in pool.values()),
           restart=digest(work/"restart.json"))
    t["overall"].append(overall)
    return overall


def collect(t,engine,revision=False):
    practice_set,names,old,info=cases()
    assert sig(info)==SEAL
    if revision:
        from consultr_cases import panel
        practice_set,_,stamp=panel()
    decks=dict(names=names,familiar=old)
    for seed in (1,2,3):
        for arm in MODELS:
            tag=dict(arm=arm,seed=seed)
            base=engine.folder(ROOT,arm,seed)
            if not (base/"settings.json").is_file():
                continue
            params=fetch(base/"settings.json")
            assert params["arm"]==arm and params["seed"]==seed and params["study"]==SEAL
            if revision:
                assert params["revision"]==stamp
                assert params["comparison"]==digest(folder(ROOT,arm,seed)/"trained.json")
            for k,v in params["code"].items():
                assert digest(Path(__file__).with_name(k+".py"))==v
            t["settings"].append({**{k:v for k,v in params.items() if k!="code"},**params["code"]})
            practice(t,tag,base,params,practice_set)
            past=archive(ROOT,arm,seed)
            other=earlier(ROOT,arm,seed)/"desk"/"familiar"
            pair={}
            marker=fetch(base/"trained.json") if (base/"trained.json").is_file() else None
            if marker:
                assert marker["params"]==sig(params) and marker["study"]==digest(base/"practice.json")
            for method in METHODS:
                key=dict(**tag,method=method)
                fit=training(t,key,base,params,method)
                if fit is None or not marker:
                    continue
                assert sig(fit)==marker["fits"][method]
                pair[method]=desk(t,key,base,params,fit,past,decks,other,engine)
            if all(pair.get(k) for k in METHODS):
                base0=pair["delayed"]
                w=pair["return"]
                t["decisions"].append(dict(**tag,control=base0["paired"],**qualify(w,base0)))


def publish(t,label):
    print(label.upper(),len(t["fits"]),len(t["visits"]),len(t["overall"]))
    for name,v in t.items():
        if v:
            n=dict(actions=1700,benefit=1200,steps=2700,forced=3300,
                   paired_actions=1500,paired_evidence=1700).get(name,9000)
            for j in range(0,len(v),n):
                extra="_%02d"%(1+j//n) if n!=9000 else ""
                report.output(label+"_"+name+extra+".csv",v[j:j+n])


def emit():
    import consult_run
    t=defaultdict(list)
    collect(t,consult_run)
    publish(t,"consult")


if __name__=="__main__":
    emit()
