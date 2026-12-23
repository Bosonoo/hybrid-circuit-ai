"""Paired acquisition, key events, gesture misses and release travel."""
from pathlib import Path
import sys
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinion_run as p
from foreplan_scores import H,report


def emit():
    t=defaultdict(list)
    for i in range(1,4):
        path=Path("v2pinion"+str(i))
        if not (H/path/"replay.json").is_file():continue
        first,again=[report.read(path/(n+".json")) for n in ("train","replay")]
        a=first["proof"]
        assert a==again["proof"]and a["files"]==p.origin()and a["n"]==p.N and a["seed"]==i
        assert set(a["fits"])==set(p.KINDS)
        for item in a["history"]:
            (x,y),(u,v)=item["after"]
            t["changes"].append(dict(seed=i,step=item["step"],loss=item["loss"],norm=item["norm"],x=x,y=y,u=u,v=v))
        for family,q in a["fits"].items():
            key=dict(seed=i,family=family)
            receipt="v2porthole"+family+str(i)+"/fit.json"
            assert report.read(Path(receipt))["weights"]==q["weights"] and report.FILES[receipt]==q["parent"]
            t["fits"].append(dict(**key,source=q["parent"],state=q["weights"],deck=p.digest(a["fixture"]),
                files=p.digest(a["files"]),recipe=p.digest(a["recipe"]),proof=p.digest(a),
                run=report.FILES[(path/"train.json").as_posix()],again=report.FILES[(path/"replay.json").as_posix()],
                seconds=first["seconds"],reverse=again["seconds"]))
            sets=defaultdict(list)
            for z in q["rows"]:
                sets[z["arm"],z["condition"]].append(z)
                t["blocks"].append(dict(**key,**z))
            assert len(sets)==len(p.motor.ARMS)*len(p.CONDITIONS)
            for (arm,k),blocks in sorted(sets.items()):
                assert [v["start"] for v in blocks]==list(range(0,p.N,p.BLOCK))
                sums=Counter()
                for row in blocks:
                    sums.update({s:int(row[s],16).bit_count()for s in
                        "reached late normal wrong unwanted held caught moved pairs".split()})
                speed=max(v["peak"]for v in blocks)
                joint=(sums["pairs"]*100>=98*p.N and sums["normal"]*100>=99*p.N and speed<=6.0001
                       and not any(sums[s]for s in ("held","caught","late","unwanted")))
                t["panels"].append(dict(**key,arm=arm,condition=k,n=p.N,**sums,travel=sum(v["travel"]for v in blocks)/p.N,
                                  peak=speed,ticks=sum(v["ticks"]for v in blocks)/p.N,
                                  original=int(joint and not sums["moved"]),mechanical=int(joint)))
            trials=[v for v in t["panels"]if v["seed"]==i and v["family"]==family]
            for arm in p.motor.ARMS:
                g=[v for v in trials if v["arm"]==arm and v["condition"]in p.CONDITIONS[:3]]
                assert len(g)==3
                t["decision"].append(dict(**key,arm=arm,mechanical=int(all(v["mechanical"]for v in g)),
                    original=int(all(v["original"]for v in g)),unwanted=sum(v["unwanted"]for v in g),
                    ordinary=sum(v["normal"]for v in g),pairing=sum(v["pairs"]for v in g)))
    for k,z in t.items():
        for j in range(0,len(z),900):report.output("pinion_%s_%02d.csv"%(k,1+j//900),z[j:j+900])
    print("PINION",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
