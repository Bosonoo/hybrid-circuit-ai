"""Separate actual free runs from provably silent references to signed MIDSTREAM runs."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from penlift_scores import collision
import proofword_run as probe
from proofword_run import PARENTS,PANELS,VARIANTS,digest


def evidence(h,take):
    data=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            for k in VARIANTS:
                loc=probe.folder(h,a,i,k)
                if not (loc/"settings.json").exists():
                    continue
                meta=take(loc/"settings.json")
                assert meta==probe.design(h,a,i,k,take)
                pref={key:v for key,v in meta.items() if key!="code"}
                pref.update({"code_"+key:v for key,v in meta["code"].items()})
                data["design"].append(dict(**pref,source=digest(loc/"settings.json")))
                for panel in PANELS:
                    tag=dict(actor=a,seed=i,arm=k,panel=panel)
                    if meta["threshold"]==1.:
                        const=loc/(panel+"_constant.json")
                        if const.exists():
                            baseline,src=probe.control(h,a,i,panel,take)
                            s=take(const)
                            assert s==probe.never(loc,panel,src,baseline)
                            data["constant"].append(dict(**tag,**s,proof=digest(const)))
                            data["local"].append(dict(**tag,looks=0,strict=0,broken=0,word=0,harm=0,
                                name_delta=0,item_delta=0,replay=0,constant=1,passed=0,long=0))
                        continue
                    if not (loc/(panel+".json")).exists():
                        continue
                    trials,items,proof=probe.verified(h,a,i,k,panel,take)
                    restart=loc/(panel+"_restart.json")
                    if restart.exists():
                        assert take(restart)==probe.receipt(loc,panel,trials)
                    data["results"].append(dict(**tag,**proof["score"],prior=proof["prior"],work=proof["work"],
                        items=proof["items"],seconds=proof["seconds"],verified=int(restart.is_file()),
                        repeat=digest(restart) if restart.is_file() else "pending"))
                    data["items"].extend(dict(**tag,**x) for x in items)
                    torn=on_word=0
                    for row in items:
                        j,d=row["j"],row["draw"]
                        x=trials["active"][d]
                        q=x["taps"][j]
                        if not q:
                            continue
                        old=trials["control"][d][j]
                        step=q["step"]
                        assert q["proposed"]==(old["story"]["ids"]+[3])[step]
                        z=collision("".join(old["pieces"][:step]),x["probe"]["denied"][j]["text"],
                                                       x["probe"]["own"][j]["text"])
                        torn+=z["split"]
                        on_word+=z["continuation"]
                        data["position"].append(dict(**tag,j=j,draw=d,step=step,**z,
                                    strict=row["strict"],spoil=row["displaced"],source=proof["work"]))
                    r=proof["score"]
                    n=r["name"]-r["old_name"]
                    o=r["item"]-r["old_item"]
                    data["local"].append(dict(**tag,looks=r["look"],strict=r["strict"],broken=torn,
                        word=on_word,harm=r["displaced"],name_delta=n,item_delta=o,replay=int(restart.is_file()),
                        constant=0,passed=int(r["causal"] and not torn and n>=0 and o>=0),long=r["longer"]))
                    for d,x in enumerate(trials["active"]):
                        data["replay"].append(dict(**tag,draw=d,**x["run"],file=x["proof"],before=x["state"]))
    for i in (1,2,3):
        for a in PARENTS:
            for p in PANELS:
                u={v["arm"]:v for v in data["local"] if (v["actor"],v["seed"],v["panel"])==(a,i,p)}
                if len(u)==3 and all(v["constant"] or v["replay"] for v in u.values()):
                    q=u["attempt"]
                    gain=q["strict"]-max(u["expected"]["strict"],u["shuffled"]["strict"])
                    data["decision"].append(dict(actor=a,seed=i,panel=p,extra=gain,passed=q["passed"],
                                mechanism=q["passed"]*int(gain>=2),whole=q["long"]))
    return data


def emit():
    d=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,v in d.items():
        for j in range(0,len(v),500):
            report.output("proofword_read_"+k+"_%02d.csv"%(1+j//500),v[j:j+500])
    print("PROOFWORD free",len(d["design"]),len(d["results"]),len(d["constant"]),len(d["items"]))


if __name__=="__main__":
    emit()
