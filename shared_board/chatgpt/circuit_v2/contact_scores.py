"""Causal contrasts on the same visits. Recount attempts before the guard."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read
from mirror_scores import intervention


def descriptors():
    data=[]
    for f in sorted(report.DATA.glob("v2contacttime*/contacttime.json")):
        z=read(f)
        assert z["verified"] and not any(z[k] for k in ("steps","os_input","neutral","usd"))
        expected=[float(z["remove"]!=s) for s in ("modifier","motion","dwell")]
        assert z["strengths"]==expected
        q=read(report.DATA/Path(z["checkpoint_parent"]).parent/"scriber.json")
        assert q["sha256"]==z["source"] and q["seed"]==z["seed"] and q["scores"]["passed"]
        d=z["dimensions"]
        assert d["state"]["priming"]==2 and d["additions"]-q["dimensions"]["additions"]==3
        data.append(dict(run=f.parent.name,**report.subset(z,
                    "seed stage checkpoint sha256 checkpoint_parent source remove strengths neutral steps"),
                    active=d["active_legacy"],added=d["additions"],live=sum(d["state"].values())))
    return data


def series(m,folder,task):
    for origin in m["origins"]:
        if task=="dwell":
            if m["task"]!="join" or m["variant"]!="switch":
                continue
            p=folder/f"join_{origin}.json"
            if not p.is_file():
                continue
            panel=read(p)
            before=read(report.DATA/m["previous"]/f"cut_{origin}.json")
            inputs=tuple(before[k] for k in ("requests","prompt","choices","board"))
            rows=panel["rows"]
            positive=len(rows)//2
            flags=tuple(x["complete"] for x in rows)
            yield origin,inputs,flags,dict(early=sum(x["early"] for x in rows),
                raw=sum(x["travel"]["raw"] for x in rows),
                applied=sum(x["travel"]["held"] for x in rows),
                protected=sum(flags[positive:]),approved=sum(flags[:positive]),
                blocked=sum(x["travel"]["blocked"] for x in rows))
            continue
        if task=="modifier":
            p=folder/f"answers_{origin}_late.json"
            if not p.is_file():
                continue
            panel=read(p)
            flags=tuple(all(x["complete"] for x in line) for line in zip(*panel["rows"],strict=True))
            s=panel["summary"]
            assert sum(flags)==s["visits"]
            yield origin,panel["light"],flags,report.subset(s,"order raw applied overflow refused")
            continue
        if m.get("face",-1)!=-1 or m["control"]!="normal":
            continue
        p=folder/f"strings_{origin}_stale.json"
        if p.is_file():
            panel=read(p)
            rows=panel["rows"]
            s=panel["summary"]
            yield origin,panel["light"],tuple(x["complete"] for x in rows),dict(
                   affected=sum(x["moved"]>0 for x in rows),
                   **report.subset(s,"raw applied moved stale_attempt refused"))


def contrasts():
    data=[]
    for task,pattern in (("modifier","v2proofkeycontacttime*"),("motion","v2prooftextcontacttime*"),
                         ("dwell","v2canvascontacttime*")):
        groups={}
        for folder in sorted(report.DATA.glob(pattern)):
            f=folder/"settings.json"
            if not f.is_file():
                continue
            m=read(f)
            assert not m["os_input"] and not m["usd"]
            which=intervention(m)
            assert which in ("none",task)
            for o,light,flags,extra in series(m,folder,task):
                g=groups.setdefault((m["seed"],o,m["split"]),{})
                assert which not in g
                g[which]=(folder.name,light,flags,extra)
        for (seed,origin,split),g in sorted(groups.items()):
            if set(g)!={"none",task}:
                continue
            run,z,a,s=g["none"]
            control,t,b,e=g[task]
            assert z==t
            changed=[i for i,pair in enumerate(zip(a,b,strict=True)) if pair[0]!=pair[1]]
            data.append(dict(task=task,seed=seed,origin=origin,split=split,run=run,control=control,
                    n=len(a),complete=sum(a),disconnected=sum(b),
                    gained=sum(a[i] for i in changed),lost=sum(b[i] for i in changed),
                    differences=changed,**s,**{"off_"+k:v for k,v in e.items()}))
    return data


def emit():
    for name,data in (("sources",descriptors()),("paired",contrasts())):
        if data:
            report.output("contacttime_"+name+".csv",data)


if __name__=="__main__":
    emit()
