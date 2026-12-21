"""Separate actual free runs from provably silent references to signed MIDSTREAM runs."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import sidelightr_run as probe
from sidelightr_run import PARENTS,PANELS,VARIANTS,digest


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
                    for d,x in enumerate(trials["active"]):
                        data["replay"].append(dict(**tag,draw=d,**x["run"],file=x["proof"],before=x["state"]))
    return data


def emit():
    d=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,v in d.items():
        for j in range(0,len(v),500):
            report.output("sidelightr_read_"+k+"_%02d.csv"%(1+j//500),v[j:j+500])
    print("SIDELIGHTR free",len(d["design"]),len(d["results"]),len(d["constant"]),len(d["items"]))


if __name__=="__main__":
    emit()
