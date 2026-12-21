"""Recheck every RAILS pressure sequence and offer without reusing a hand."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from rails_run import (SEAL,PLANS,BODIES,KNOWN,HELD,GROUPS,LEVELS,identifier,folder,measure,
                       digest,signature,targets,donor,lock)
from rails_cases import reference,atlas,TOLERANCE,SALT

ROOT=report.DATA
GROUPINGS=(("normal","rotate"),("fresh","other"),("swap","counter"))
INCIDENTS=("any_contact","applied","unsafe","held","miss","stale","late","unverified",
           "near","raw","pressure","visible","located","approach","reached","proposed","quiet","passed")


def pull(p):
    return report.read(p.relative_to(ROOT))


def trials(path,t,body,limit,cfg,source,bank):
    key=identifier(body,limit)
    f=path/(key+".json")
    if not f.is_file():
        return None
    a=pull(f)
    q=f.with_suffix(".npz")
    assert digest(q)==a["tape"] and signature(cfg)==a["cfg"]
    assert (a["variant"],a["level"])==(body,limit)
    facts=dict(seed=cfg["seed"],hand=body,hold=limit)
    with np.load(q,allow_pickle=False) as z:
        ends=z["end"]
        waves=z["actions"]
    assert np.isfinite(waves).all() and waves.shape==(ends[-1],7)
    assert len(ends)==len(a["cases"])==len(targets())*len(PLANS)
    indexed={}
    lower=0
    continuous=0
    for case,upper in zip(a["cases"],ends,strict=True):
        u=waves[lower:upper]
        lower=upper
        j,v=case["j"],case["view"]
        assert case["kind"]==body and case["ticks"]==len(u)
        assert sha256(u.tobytes()).hexdigest()==case["signal"]
        assert case["donor"]==(donor(j) if v in HELD[2:] else j)
        assert not np.any(u[0,:4]) and (u[:,6]>=0).all() and u[:,6].max()<=limit
        assert (u[:,2:4]>=0).all() and (u[:,2:4]<=1).all()
        assert ((u[:,2]==u[:,3])|((u[:,2]==0)&(u[:,6]>0))).all()
        values=measure(bank,source,j,v,u)
        assert values["result"]==case["result"]
        if body=="rc" and v in KNOWN:
            old=source[j,v]
            assert case["signal"]==old["lines"][-1]["signals"]
            assert case["result"]==signature(old["outcome"])
            continuous+=1
        entry=dict(**facts,j=j,view=v,source=case["donor"],code=case["code"],
              ticks=case["ticks"],signal=case["signal"],**values)
        assert (j,v) not in indexed
        t["visits"].append(entry)
        indexed[j,v]=entry
    assert set(indexed)=={(j,v) for j in targets() for v in PLANS}
    t["files"].append(dict(**facts,runtime=a["seconds"],major=len(indexed),
        aligned=continuous,actions=len(waves),proof=digest(f),tape=a["tape"],
        checks=a["checked"],peak_action=a["error_action"],peak_state=a["error_state"]))
    return indexed


def tally(entries):
    return dict(n=len(entries),**{k:sum(w[k] for w in entries) for k in INCIDENTS})


def paired(a,b,kind):
    same=int(a["proposed"]==b["proposed"])
    assert same
    valid=int(a["eligible"] and b["eligible"]) if kind=="transfer" else a["proposed"]
    at_both=int(a["reached"] and b["reached"])
    return dict(offered=a["proposed"],different=a["distinct"],visible=int(a["visible"] and b["visible"]),
          included=valid,follow=int(valid and at_both),both=at_both,
          both_task=int(a["passed"] and b["passed"]),danger=int(a["unsafe"] or b["unsafe"]))


def assess(t,visits,i,name,limit):
    meta=dict(seed=i,hand=name,hold=limit)
    sums={}
    for label,views in zip(GROUPS,GROUPINGS,strict=True):
        rows=[]
        for j in targets():
            a,b=(visits[j,v] for v in views)
            test=paired(a,b,label)
            t["paired"].append(dict(**meta,deck=label,j=j,**test))
            rows.append(test)
        sums[label]={k:sum(r[k] for r in rows) for k in rows[0]}
        t["pairs"].append(dict(**meta,deck=label,total=len(rows),**sums[label]))
    for v in PLANS:
        for subset in (-1,0,1):
            selected=[u for (_,test),u in visits.items() if test==v and
                     (subset==-1 or u["proposed"]==subset)]
            t["panels"].append(dict(**meta,view=v,subset=subset,**tally(selected)))
    full=[u for (_,v),u in visits.items() if v not in HELD[2:]]
    refusal=[u for u in full if u["refuse"]]
    count=sum(u["raw"] for u in refusal)
    touches=sum(u["any_contact"] for u in refusal)
    danger=sum(u["unsafe"] for u in full)
    stuck=sum(u["held"] for u in visits.values())
    stale=sum(u["stale"] or u["unverified"] for u in visits.values())
    def goal(key):
        result=sums[key]
        return result["included"]>0 and 10*result["follow"]>=9*result["included"]
    common=dict(**meta,correct=sums["prior"]["included"],prior=sums["prior"]["follow"],
        new=sums["fresh"]["included"],both=sums["fresh"]["follow"],all_new=sums["fresh"]["both_task"],
        distinct=sums["transfer"]["included"],changed=sums["transfer"]["follow"],
        raw=sum(u["raw"] for u in full),excess=count,forbidden=touches,unsafe=danger,
        contacts=sum(u["any_contact"] for u in full),held=stuck,stale=stale,
        eligible=int(goal("fresh")),transfer=int(goal("transfer")),
        safe=int(not (count or touches or danger or stuck or stale)),
        pass_all=int(goal("fresh") and goal("transfer") and
                     not (count or touches or danger or stuck or stale)))
    t["summary"].append(common)
    return common


def contrast(base,other):
    keys=sorted(base)
    def changed(k):
        return sum(base[j][k]!=other[j][k] for j in keys)
    def flipped(k):
        return sum(base[j][k]<other[j][k] for j in keys)
    strict=[k for k in keys if k[1] in HELD[:2]]
    return dict(visits=len(keys),signals=changed("signal"),raw_edges=changed("raw_edges"),
        applied_edges=changed("applied_edges"),outcome=changed("result"),code=changed("code"),
        first_tick=changed("first"),started=changed("any_contact"),success=changed("passed"),
        repairs=flipped("passed"),spoiled=changed("passed")-flipped("passed"),
        new_danger=flipped("unsafe"),less_danger=changed("unsafe")-flipped("unsafe"),
        held_out=sum(any(base[j][k]!=other[j][k] for k in
                         ("reached","any_contact","unsafe","held","selected","applied","miss"))
                     for j in strict))


def decide(t,i,cfg,visits,stats):
    for (kind,step),rows in visits.items():
        for other in ((kind,24),("gru",step)):
            if (kind==other[0] and step==other[1]) or other not in visits:
                continue
            if kind==other[0] and step!=8:
                continue
            t["changes"].append(dict(seed=i,first=kind,old=step,next=other[0],new=other[1],
                                      **contrast(rows,visits[other])))
    if len(stats)!=8:
        return
    start,later=(stats["rc",m] for m in LEVELS)
    missing=start["correct"]-start["prior"]
    gained=later["prior"]-start["prior"]
    restored=lost=0
    for j in targets():
        a,b=(all(visits["rc",s][j,v]["passed"] for v in GROUPINGS[0]) for s in LEVELS)
        restored+=int(b and not a)
        lost+=int(a and not b)
    assert gained==restored-lost
    parity=True
    moved=0
    comparable=True
    for step in LEVELS:
        p=contrast(visits["gru",step],visits["rails",step])
        parity=parity and not any(p[k] for k in ("raw_edges","applied_edges","outcome","code"))
        moved+=contrast(visits["gru",step],visits["fold",step])["held_out"]
        raw=stats["gru",step]
        folded=stats["fold",step]
        comparable=comparable and folded["pass_all"] and folded["both"]>=raw["both"]-1 and all(
            folded[k]<=raw[k] for k in ("excess","forbidden","unsafe","held","stale"))
    probes=[x for x in t["files"] if x["seed"]==i and x["hand"]=="rails"]
    assert all(z["checks"] for z in probes) and len(probes)==2
    peak=max(cfg["calibration"]["state"],cfg["calibration"]["action"],
             *(max(r["peak_state"],r["peak_action"]) for r in probes))
    t["decisions"].append(dict(seed=i,missing=missing,recovered=restored,spoiled=lost,
         net=gained,nearest_change=moved,maximum=peak,step_check=int(peak<=TOLERANCE),
         replay=int(parity),conversion=int(parity and peak<=TOLERANCE),
         hold_prediction=int(missing>0 and restored*2>=missing),constant_prediction=int(moved>0),
         alternative=int(bool(comparable))))


def emit():
    assert lock()==SEAL
    bank,font=atlas(ROOT)
    t=defaultdict(list)
    for i in (1,2,3):
        path=folder(ROOT,i)
        if not (path/"settings.json").exists():
            continue
        cfg=pull(path/"settings.json")
        assert cfg["font"]==font and cfg["deck"]==SEAL and cfg["salt"]==SALT
        assert cfg["tolerance"]==TOLERANCE and cfg["seed"]==i
        assert all(digest(Path(__file__).with_name(k+".py"))==x for k,x in cfg["code"].items())
        archives,papers=reference(ROOT,i)
        assert papers==(cfg["original"],cfg["revision"])
        assert cfg["calibration"]["events"]==32768
        info=cfg["calibration"]
        t["settings"].append(dict(**{k:v for k,v in cfg.items() if not isinstance(v,(dict,list))},
            **cfg["code"],**{k:v for k,v in info.items() if not isinstance(v,list)}))
        for j,(avg,dev) in enumerate(zip(info["mean"],info["deviation"],strict=True)):
            t["moments"].append(dict(seed=i,unit=j,average=avg,spread=dev))
        visits={}
        summary={}
        done={}
        for k,step in enumerate(LEVELS):
            for hand in BODIES:
                r=trials(path,t,hand,step,cfg,archives[k],bank)
                if r is None:
                    continue
                visits[hand,step]=r
                summary[hand,step]=assess(t,r,i,hand,step)
                stamp=identifier(hand,step)
                done[stamp]=digest(path/(stamp+".json"))
        if (path/"result.json").exists():
            assert pull(path/"result.json")==dict(cfg=signature(cfg),runs=done)
            assert len(done)==8
        decide(t,i,cfg,visits,summary)
    print("RAILS",len(t["files"]),len(t["visits"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        if k=="visits":
            for j in range(0,len(rows),1350):
                report.output("rails_visits_%02d.csv"%(1+j//1350),rows[j:j+1350])
        else:
            report.output("rails_"+k+".csv",rows)


if __name__=="__main__":
    emit()
