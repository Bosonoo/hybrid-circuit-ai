"""Recount paired branch trials, including the strongest negative controls."""
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from diode_scores import per_panel

MODES=("prior","both","newgate","listener")
SPLITS={"replica":678131,"repeat":846371}


def compared(rows):
    for form in ("PD4","GP4"):
        for split in SPLITS:
            for panel in ("old","new"):
                section=[r for r in rows if (r["form"],r["split"],r["panel"])==(form,split,panel)]
                for mode in MODES:
                    tests=[r for r in section if r["mode"]==mode]
                    baselines=[r for r in section if r["mode"]=="prior"]
                    if len(tests)!=3 or len(baselines)!=3:
                        continue
                    assert [r["seed"] for r in tests]==[r["seed"] for r in baselines]==[1,2,3]
                    changes=[r["accepted"]-b["accepted"] for r,b in zip(tests,baselines)]
                    n=sum(r["n"] for r in tests)
                    yield dict(form=form,split=split,panel=panel,mode=mode,n=n,
                               before=sum(r["all_six"] for r in tests),after=sum(r["accepted"] for r in tests),
                               exact=sum(r["no_change"] for r in tests),sweeps=sum(r["pass_all"] for r in tests),
                               gain1=changes[0],gain2=changes[1],gain3=changes[2],points=100*sum(changes)/n,
                               useful=bool(sum(changes)>=.10*n and min(changes)>=0))


def emit():
    outputs={key:[] for key in ("fits","evidence","steps","old","jobs","lengths","gates")}
    panels={}
    for form in ("PD4","GP4"):
        for seed in (1,2,3):
            info=dict(seed=seed,form=form)
            key=form.lower()+str(seed)
            study=Path("v2dioderschool"+key)
            orig=Path("v2diodeschool"+key)
            if not (report.DATA/orig/"future.json").is_file():
                continue
            known=report.read(orig/"settings.json")
            teacher=report.read(orig/"future.json")
            initial=report.read("v2dioderaw"+key+"/score.json")["baseline"]
            old=report.read("v2diodefuture"+key+"/score.json")
            finished=(report.DATA/study/"result.json").exists()
            sha=None
            if finished:
                cfg=report.read(study/"settings.json")
                for field in ("seed","form","source","origin","selection","replies","n","clip","batch","steps"):
                    assert cfg[field]==known[field]
                assert cfg["start"]==teacher["start"] and cfg["local_lr"]==.0006 and cfg["permission_lr"]==.003
                evidence=cfg.pop("evidence")
                outputs["evidence"].extend(dict(**info,**r) for r in evidence)
                trace=report.read(study/"result.json")
                sha=trace["sha"]
                steps=report.read(study/"steps.jsonl",True)
                assert steps==trace["rows"] and trace["program"]==cfg["program"] and steps[-1]["step"]==1200
                assert len(evidence)==6 and sum(r["n"] for r in evidence)==12288
                assert trace["exact"]==sum(r["exact"] for r in evidence)
                assert all(math.isfinite(v) for r in steps for v in r.values())
                outputs["steps"].extend(dict(**info,**r) for r in steps)
                outputs["fits"].append(dict(**cfg,exact=trace["exact"],seconds=trace["elapsed"],
                                           predicted=trace["exact"]>=.98*12288,sha=sha))
            for mode in MODES:
                for split,number in SPLITS.items():
                    path=Path("v2dioder"+split+mode+key)
                    if not (report.DATA/path/"score.json").exists():
                        continue
                    d=report.read(path/"score.json")
                    tags=dict(mode=mode,split=split,**info)
                    assert mode=="prior" or finished
                    assert all(d[k]==v for k,v in tags.items()) and d["origin"]==known["origin"]
                    assert d["listener"]==(sha if mode in ("listener","both") else known["origin"])
                    assert d["permission"]==(sha if mode in ("newgate","both") else teacher["sha"])
                    assert d["case_seed"]==number and panels.setdefault(split,d["masks"])==d["masks"]
                    assert d["masks"]["old"][1]==d["masks"]["new"][1]
                    assert (d["masks"]==old["masks"])==(split=="replica")
                    if mode=="prior" and split=="replica":
                        assert [{**r,"mode":"future"} for r in d["branches"]]==old["branches"]
                        assert d["baseline"]==old["baseline"]
                    assert d["branches"]==report.read(path/"attempts.jsonl",True)
                    outputs["old"].extend(dict(**tags,**r) for r in d["baseline"])
                    for panel,(origins,answers,messages) in d["masks"].items():
                        outputs["jobs"].append(dict(**tags,panel=panel,inputs=origins,answers=answers,noise=messages,
                              **report.subset(d,"case_seed origin listener permission program evaluate elapsed")))
                    outputs["lengths"].extend(dict(**info,split=split,**r) for r in d["branches"])
                    outputs["gates"].extend(dict(**tags,**r) for r in per_panel(d,initial))
    outputs["effects"]=list(compared(outputs["gates"]))
    for name,table in outputs.items():
        if table:
            report.output("dioder_"+name+".csv",table)
    print("DIODER",len(outputs["fits"]),"fits",len(outputs["gates"]),"panels",len(outputs["effects"]),"trios")


if __name__=="__main__":
    emit()
