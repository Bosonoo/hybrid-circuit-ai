"""WINGSPAR. Public step receipts and paired outcomes for signed and GRU trials."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wingspar_run as m
from test_wingspar_public import grade


def sig(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for kind in m.KINDS:
            for arm in m.ARMS:
                p=m.site(Path(),i,kind,arm)
                h=report.DATA/p
                if not(h/"pre.json").is_file():continue
                settings=report.read(p/"config.json")
                parent=m.old.directory(Path(),kind,i)
                prior=report.read(parent/"result.json")
                cfg=m.signature(settings)
                assert sig(parent/"result.json")==settings["previous"]
                assert settings["code"]==m.scripts()and settings["tests"]==m.SEAL
                assert (i,kind,arm)==(settings["seed"],settings["kind"],settings["arm"])
                x=report.read(p/"pre.json")
                assert x["config"]==cfg and x["save"]==m.digest(h/"save100.pt")
                tag=dict(seed=i,kind=kind,arm=arm)
                info=dict(**tag,**{k:settings[k]for k in ("state","batch","lr","engine","budget","initial","hand","previous")},
                     course=prior["course"],model=prior["parameters"],deck=settings["tests"],
                     script=m.signature(settings["code"]),setting=sig(p/"config.json"),pre=sig(p/"pre.json"),
                     snapshot=x["save"],pre_seconds=x["seconds"],fit="",fit_seconds="",recovered=0,exam="",
                     examined="",attempt="",replay="",again="",verified=0)
                learn=x["steps"]
                assert len(learn)==110
                if (h/"fit.json").is_file():
                    y=report.read(p/"fit.json")
                    assert y["config"]==cfg and y["exact"]==list(range(101,111))
                    assert y["pre"]==info["pre"]and y["steps"][:110]==learn
                    learn=y["steps"]
                    assert len(learn)==1600 and y["parameters"]==m.digest(h/"parameters.f32")==learn[-1]["parameters"]
                    assert m.signature([z["course"]for z in learn])==y["course"]==info["course"]
                    if arm=="dense":assert learn==prior["steps"]
                    info.update(fit=sig(p/"fit.json"),fit_seconds=y["seconds"],recovered=10)
                for z in learn:
                    assert z["course"]==prior["steps"][z["step"]-1]["course"]
                    t["steps"].append(dict(**tag,j=z["step"],course=z["course"],parameters=z["parameters"],
                          loss=z["loss"],norm=z["norm"],right=sum(z["correct"])))
                info.update(endpoint=learn[-1]["parameters"],step=len(learn))
                if (h/"exam.json").is_file():
                    b=report.read(p/"exam.json")
                    info.update(exam=sig(p/"exam.json"),examined=b["seconds"],attempt=m.signature(b["proof"]))
                    if (h/"replay.json").is_file():
                        u=report.read(p/"replay.json")
                        v=u["proof"]
                        assert v==b["proof"]and v["config"]==cfg and v["fit"]==info["fit"]
                        info.update(replay=sig(p/"replay.json"),again=u["seconds"],verified=1)
                        for k,r in sorted(v["results"].items()):
                            t["panels"].append(dict(**tag,panel=k,**r["stats"],
                               **{key:r[key]for key in ("card","evidence","world")},
                               **{"bits_"+name:"p"+code for name,code in r["pairs"].items()}))
                t["fits"].append(info)
    grade(t)
    return t


def emit():
    t=collect()
    for name,items in t.items():
        size=300 if name=="panels"else 3200
        for j in range(0,len(items),size):
            report.output("wingspar_%s_%03d.csv"%(name,1+j//size),items[j:j+size])
    print("WINGSPAR",len(t["steps"]),len(t["panels"]),len(t["decisions"]))


if __name__=="__main__":emit()
