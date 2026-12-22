"""POSTLUDE. Attribute missed inspections with the actual applied branch outcomes."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carryon_scores as c
import flydeskr_cell as policy
from carryon_scores import trial,run,src,key,task,report,digest,get

ARMS=("original","echo_off","hold_off","positive","mandatory")
STAGES=("completed","start","aside","page","delivery","spoiled","unavailable",
        "failed_even_with_access","route","drive","correction","echo")


def switches(v,choice):
    assert len(v)==15
    route=max(v[:3])>=policy.THRESHOLD and v.index(max(v[:3]),0,3)!=2
    x=int(v[3]>0.)
    y=int(v[8]<=0.)
    z=int(v[12]<policy.protect.THRESHOLD)
    assert x*y==int(v[11]) and x*y*z==int(v[10])
    out=dict(original=int(route)*x*y*z,echo_off=int(route)*x*y,hold_off=int(route)*x*z,
             positive=int(route)*y*z,mandatory=int(route))
    assert int(choice==3)==out["original"]
    return out,dict(routed=int(route),positive=x,permitted=y,allowed=z,seen=float(v[5]),
          raw=float(v[3]),compare=float(v[7]),held=float(v[8]),present=float(v[12]))


def reason(b,info,lit):
    if b["own"]:
        return "completed"
    if not b["start"]:
        return "start"
    if not b["aside"]:
        return "aside"
    if not b["same"]:
        return "page"
    if not b["reached"]:
        return "delivery"
    if b["deny"] and b["called"]:
        return "spoiled"
    if not info["routed"]:
        return "route"
    if not lit:
        return "unavailable"
    if not b["forced"]:
        return "failed_even_with_access"
    assert not b["called"] and not b["deny"]
    return "drive" if not info["positive"] else "correction" if not info["permitted"] else "echo"


def inspect(h,a,i,t):
    p=run.folder(h,a,i)
    if not (p/"restart.json").is_file():
        return
    r=defaultdict(list)
    c.inspect(r,h,a,i)
    assert len(r["summary"])==1 and r["summary"][0]["restart"]==1
    previous=src.folder(h,a,i)
    config=get(p/"settings.json")
    original=get(previous/"settings.json")
    cases={(z["j"],z["draw"]):z for z in r["cases"]}
    lines=[]
    for j in task.VISITS:
        b,prior=trial.extract(h,a,i,j,original,get,src)
        g,after=trial.extract(h,a,i,j,config,get,run)
        for d in task.SAMPLES:
            u=cases[j,d]
            hit=after.get(key(d,"write"))
            ack=prior.get(key(d,"check"))
            empty={k:0 for k in ARMS}
            if hit:
                m=hit["receipt"]
                actions,info=switches(m["initial"],m["first"])
                chosen=after[key(d,"write","forced" if u["called"] else "deny")]["receipt"]
                for k in ("output","moved","opened","submitted","applied","before","visible"):
                    assert m[k]==chosen[k]
                ref=after[key(d,"write","forced")]["receipt"]
                lit=int(ref["view"]==1 and ref["light"]==1)
                assert actions["mandatory"]==u["forced_call"] and actions["original"]==u["called"]
                assert u["own"]==(u["forced"] if u["called"] else u["deny"])
            else:
                actions=empty
                info=dict(routed=0,positive=0,permitted=0,allowed=0,seen=0.,
                          raw=0.,compare=0.,held=0.,present=0.)
                lit=0
            if ack:
                r0=ack["receipt"]
                intentions,_=switches(r0["initial"],r0["first"])
            else:
                intentions=empty
            stage=reason(u,info,lit)
            assert stage in STAGES
            flags={k:int(stage==k) for k in STAGES}
            item={k:u[k] for k in ("actor","seed","j","draw","was","asked","reached","valid","own",
                  "called","forced","deny","repaired","spoiled","strict","history","remembered","silent")}
            lines.append(dict(**item,**info,forced_view=lit,first=stage,
                    missed=u["valid"]*(1-u["own"])*u["forced"]*(1-u["deny"]),
                    **{"cause_"+k:v for k,v in flags.items()},
                    **{"use_"+k:v for k,v in actions.items()},**{"ack_"+k:v for k,v in intentions.items()},
                    **{"hit_"+k:u["forced"] if v else u["deny"] for k,v in actions.items()},
                    proof=g["movement"],prefix=b["movement"]))
    assert len(lines)==24
    t["items"]+=lines
    for arm in ARMS:
        n=sum(x["hit_"+arm] for x in lines)
        y=sum(x["use_"+arm] for x in lines)
        spoiled=sum(x["own"]*(1-x["hit_"+arm]) for x in lines)
        repaired=sum((1-x["own"])*x["hit_"+arm] for x in lines)
        introduced=sum((1-x["ack_original"])*x["ack_"+arm] for x in lines)
        assert n==r["summary"][0]["own"]+repaired-spoiled
        lost=sum(x["missed"] for x in lines)
        echo=sum(x["missed"]*x["cause_echo"] for x in lines)
        t["summary"].append(dict(actor=a,seed=i,change=arm,missed=lost,majority=int(2*echo>lost),
            hit=n,attempts=y,repaired=repaired,spoiled=spoiled,added_ack=introduced,
            lost_ack=sum(x["ack_original"]*(1-x["ack_"+arm]) for x in lines),
            simple=int(repaired>=4 and spoiled<=1 and not introduced),
            **{"cause_"+k:sum(x["cause_"+k] for x in lines) for k in STAGES},receipt=digest(p/"restart.json")))


def emit():
    table=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            inspect(report.DATA,a,i,table)
    for k,v in table.items():
        report.output("postlude_"+k+"_01.csv",v)
    print("POSTLUDE",len(table["items"]),len(table["summary"]))


if __name__=="__main__":
    emit()
