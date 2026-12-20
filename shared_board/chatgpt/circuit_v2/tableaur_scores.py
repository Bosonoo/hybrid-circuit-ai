"""Reapply every three-axis action and verify shared exposure across the read trials."""
from collections import defaultdict
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tableau_scores import check_group,panel
from tableau_run import mark
from tableau_world import atlas,KIND,stamp
from tableaur_train import BATCH,STEPS,key,panels,decks,expected,SETS,MODES,slug


def proof(code):
    return mark(Path(__file__).with_name(code+".py").read_bytes())


def compare_mode(s,fit):
    assert s["fit"]==fit["sha256"] and s["examples"]==fit["practice"]
    assert s["program"]==proof("tableaur_roundtrip")
    assert len(s["control"])==4
    for r in s["control"]:
        if not r["grad"]:
            assert r["delta"]==r["changed"]==r["samples"]==0


def emit():
    labels,atlas_hash=atlas(report.DATA)
    curves=defaultdict(list)
    practice={}
    init={}
    effects={}
    fingerprint=proof("tableaur_run")
    deck=decks()
    for i in (1,2,3):
        for version in MODES:
            for family in ("PD4","GP4"):
                tag=key(family,i,version)
                folder=Path("v2tableaur"+tag)
                if not (report.DATA/folder/"fit.json").is_file():
                    continue
                meta=dict(arm=tag,seed=i,form=family,mode=version)
                fit=report.read(folder/"fit.json")
                cfg=report.read(folder/"settings.json")
                assert all(fit[k]==v for k,v in cfg.items())
                assert fit["worlds"]==deck and fit["mode"]==version and fit["code"]==expected(fit)
                assert fit["alphabet"]==atlas_hash and fit["seed"]==i and fit["form"]==family
                assert fit["coupling"]==(.0 if version=="free" else .35)
                assert fit["examples"]==BATCH*STEPS and fit["curve"][-1]["step"]==STEPS
                assert sum(r["n"] for r in fit["curve"])==STEPS
                assert all(math.isfinite(r[k]) for r in fit["curve"] for k in ("norm","loss","paired"))
                ref=report.read(Path("v2tableau"+slug(family,True,i))/"fit.json")
                assert fit["practice"]==ref["practice"] and fit["prior"]==ref["prior"]
                practice_key=(fit["practice"],fit["lesson_images"])
                assert practice.setdefault(i,practice_key)==practice_key
                assert init.setdefault((i,family),fit["initial"])==fit["initial"]
                assert mark((report.DATA/folder/"views.npz").read_bytes())==fit["sha256"]
                if (report.DATA/folder/"compare.json").is_file():
                    control=report.read(folder/"compare.json")
                    compare_mode(control,fit)
                    curves["reload"].extend(dict(arm=tag,program=control["program"],**r) for r in control["control"])
                data={k:v for k,v in fit.items() if k not in ("curve","code","surfaces","worlds")}
                for name,prefix in (("code","src"),("surfaces","pixel"),("worlds","panel")):
                    z=fit[name]
                    pairs=z.items() if isinstance(z,dict) else enumerate(z)
                    data.update({prefix+"_"+str(k):v for k,v in pairs})
                curves["fits"].append(dict(arm=tag,**data))
                curves["curve"].extend(dict(arm=tag,**p) for p in fit["curve"])
                all_results=[]
                scores={}
                for which in SETS:
                    rows=[]
                    for d in panels(which):
                        doc=check_group(folder/which,tag,d,fit,labels,fingerprint)
                        if doc is None:
                            continue
                        rows.append(doc)
                        all_results.append(doc["passed"])
                        curves["groups"].append(dict(arm=tag,deck=which,condition=d["condition"],group=d["group"],
                             passed=doc["passed"],elapsed=doc["duration"],scene=doc["scene"],
                             trace=doc["trace"],program=fingerprint))
                        for name in ("takes","tests","trials"):
                            suffix=str(i) if name!="trials" else str(i)+"_"+version
                            curves[name+"_"+suffix].extend(dict(arm=tag,deck=which,**r) for r in doc[name])
                    for cond in KIND:
                        matched=[r for r in rows if r["takes"][0]["condition"]==cond]
                        if not matched:
                            continue
                        s=panel(matched)
                        assert s["contacts_changed"]==0
                        curves["panels"].append(dict(**meta,deck=which,condition=cond,**s))
                        if len(matched)==12:
                            scores[which,cond]=s
                if not (report.DATA/folder/"scores.json").is_file() or len(all_results)<48:
                    continue
                record=report.read(folder/"scores.json")
                assert len(scores)==4 and record["answers"]==all_results and record["arm"]==tag
                assert record["run_code"]==proof("tableau_run") and record["program"]==fingerprint
                assert record["groups"]==deck and record["weights"]==fit["sha256"]
                assert record["hand"]["sight"]==fit["lens"]
                old=record["earlier"]
                assert old["identical"] and old["n"]==120
                for which in SETS:
                    regular=scores[which,"familiar"]
                    new=scores[which,"transfer"]
                    outcome=bool(regular["qualified"] and new["qualified"] and old["identical"])
                    curves["decisions"].append(dict(**meta,deck=which,**old,**record["hand"],
                           familiar=regular["whole"],transfer=new["whole"],passed=outcome))
                    if which=="new":
                        effects[i,family,version]=new["whole"]
    for i in (1,2,3):
        for f in ("PD4","GP4"):
            if all((i,f,v) in effects for v in MODES):
                a,b,c=[effects[i,f,v] for v in MODES]
                curves["effects"].append(dict(seed=i,form=f,free=a,paired=b,rotated=c,
                                           versus_free=b-a,versus_rotated=b-c))
    for k,rows in curves.items():
        report.output("tableaur_"+k+".csv",rows)
    print("TABLEAUR",len(curves["fits"]),"fits",len(curves["groups"]),"groups",
          len(curves["decisions"]),"deck decisions")


if __name__=="__main__":
    emit()
