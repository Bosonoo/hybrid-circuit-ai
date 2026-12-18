"""Independent counts for the onset and ordered-link experiment."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


COLUMNS={"ack":"expected","immediate":"wanted","delayed":"wanted",
         "change":"revised","corrected":"donor"}


def counts(rows):
    return {k:sum(u[k]==u[v] for u in rows) for k,v in COLUMNS.items()}


def classify(row,part):
    response=row[part]
    need=row[COLUMNS[part]]
    if response==need:
        return "right"
    revised=part in ("corrected","change")
    slot={"ack":"stored","immediate":"stored","delayed":"remaining",
            "change":"updated","corrected":"kept"}[part]
    target=(row["other"] if revised else row["name"])+"."
    assert need.endswith(target)
    if not response.startswith(need[:-len(target)]):
        return "prefix"
    if row[slot]!=target:
        return "storage"
    if response.startswith(need[:-1]):
        return "end"
    return "read"


def compare(panel,earlier):
    common="group block role length form name other expected wanted donor revised".split()
    for a,b in zip(panel,earlier,strict=True):
        assert all(a[k]==b[k] for k in common)
    a=counts(panel)
    b=counts(earlier)
    okay=[u for u in panel if u["delayed"]==u["wanted"]]
    stats=dict(n=len(panel),**a,**{"parent_"+k:v for k,v in b.items()},
               stored=sum(u["stored"]==u["name"]+"." for u in panel),
               remaining=sum(u["remaining"]==u["name"]+"." for u in panel),
               updated=sum(u["updated"]==u["other"]+"." for u in panel),
               kept=sum(u["kept"]==u["other"]+"." for u in panel),
               follows_swap=sum(u["exchanged"]==u["donor"] for u in okay),possible=len(okay),
               all_swap=sum(u["exchanged"]==u["donor"] for u in panel))
    for key in ("delayed","corrected"):
        outcome=Counter(classify(u,key) for u in panel)
        assert outcome["right"]==stats[key]
        stats.update({key+"_"+k:outcome[k] for k in ("prefix","storage","read","end")})
    return stats


def tests(root,d):
    x=report.read(root/"learned.json")
    y=report.read(root/"parent.json")
    rows=x["rows"]
    parent=y["rows"]
    assert len(rows)==len(parent)==len({r["name"] for r in rows})==365
    for block in ("old125","new"):
        per=25 if block=="old125" else 8
        for k in range(5 if block=="old125" else 30):
            part=report.read(root/f"{block}_{k:02d}.json")
            for key,table in (("rows",rows),("parent",parent)):
                same=[e for e in table if e["group"]==block and e["block"]==k]
                assert same==part[key] and len(same)==per
                assert [e["other"] for e in same]==[e["name"] for e in same[1:]+same[:1]]
    assert counts(rows)==x["counts"]==d["counts"] and counts(parent)==y["counts"]==d["parent"]
    fixture=report.read(root/"fixture.json")
    lost=[i for i,(p,q) in enumerate(zip(fixture["before"]["good"],fixture["after"]["good"],strict=True))
                 if p and not q]
    old=d["old"]
    assert old["lost"]==fixture["lost"]==lost
    simple=report.read(root/"retell.json")
    errors=[e for e in simple["changes"] if e["lost"]]
    assert old["familiar"]==sum(e["part"]=="familiar" for e in errors)
    pics=sum(e["test"].endswith(("drawing","describe")) for e in errors)
    assert pics==old["drawings"]
    for family in ("long","transfer","five"):
        data=report.read(root/(family+".json"))
        miss=[v for u,v in zip(data["parent"]["rows"],data["fit"]["rows"],strict=True)
              if u["answer"]==u["wanted"] and v["answer"]!=v["wanted"]]
        n=sum(v["test"].endswith(("drawing","describe")) for v in miss)
        assert old["extra"][family]["pictures"]==n and old["extra"][family]["lost"]==len(miss)
        pics+=n
    marks=dict(old=not (lost or old["familiar"]),drawings=pics==0)
    marks["retell"]=all(sum(z["answer"]==z["wanted"] for z in simple["rows"]
                         if z["part"]==group and z["test"]==key)>=13
                         for group in ("familiar","unfamiliar") for key in ("late","corrected_late"))
    triplets=[x for x in rows if x["group"]=="old125"]
    marks["three"]=counts(triplets)["delayed"]>=113
    marks["corrected_three"]=counts(triplets)["corrected"]>=113
    for size in range(3,8):
        sub=[x for x in rows if x["group"]=="new" and x["length"]==size]
        assert len(sub)==48
        for key in ("immediate","delayed","corrected","change"):
            marks[key+str(size)]=counts(sub)[key]>=44
    summary=compare(rows,parent)
    marks["swap"]=summary["possible"]>0 and 10*summary["follows_swap"]>=9*summary["possible"]
    marks["gain"]=summary["delayed"]-summary["parent_delayed"]>=183
    preview=[v for v in rows if "preview" in v]
    assert len(preview)==len({q["preview"] for q in preview})==48
    marks["hypothetical"]=all(not u["drift"] and u["following"]==u["wanted"] for u in preview)
    assert marks==d["tests"] and all(marks.values())==d["screen"]
    return rows,parent,dict(**summary,lost=len(lost),pictures=pics,familiar=old["familiar"],
                   previews=len(preview),changed=sum(u["drift"]>0 for u in preview),
                   preserved=sum(u["following"]==u["wanted"] for u in preview),
                   failures=" ".join(sorted(k for k,x in marks.items() if not x)),screen=d["screen"])


def emit(kind="thread"):
    assert kind in ("thread","trail","trailline")
    fit=[]
    summary=[]
    panels=[]
    segments=[]
    replay=[]
    for path in sorted(report.DATA.glob(f"v2{kind}*/{kind}.json")):
        run=path.parent.name
        data=report.read(Path(run)/(kind+".json"))
        sample=report.read(Path(run)/"practice.json")
        assert data["verified"] and not (data["steps"] or data["os_input"] or data["usd"] or data["gap"])
        assert sample["sha256"]==data["teacher"] and len(set(sample["practice"]))==384
        for s in sample["training_subset"]:
            fit.append(dict(run=run,seed=data["seed"],checkpoint=data["checkpoint"],sha256=data["sha256"],
                    teacher=data["teacher"],events=sample["events"],negative=sample["background"],
                    divisor=data.get("divisor",1),penalty=sample["penalty"],
                    added=data["added"],seconds=data["elapsed"],**s))
    for path in sorted(report.DATA.glob(f"v2{kind}exam*/score.json")):
        tag=Path(path.parent.name)
        d=report.read(tag/"score.json")
        root=Path(d["checkpoint"]).parent
        digest=report.read(root/(kind+".json"))
        assert d["sha256"]==digest["sha256"] and d["seed"]==digest["seed"]
        assert not (d["updates"] or d["os_input"] or d["usd"])
        rows,prior,stats=tests(tag,d)
        assert not {x["name"] for x in rows}&set(report.read(root/"practice.json")["practice"])
        head=dict(run=tag.name,seed=d["seed"],checkpoint=d["checkpoint"],sha256=d["sha256"])
        summary.append(dict(**head,**stats,seconds=d["seconds"]))
        for role in ["all"]+sorted({x["role"] for x in rows}):
            for key,n in [("old125",3)]+[("new",i) for i in range(3,8)]:
                indices=[j for j,x in enumerate(rows) if x["group"]==key and x["length"]==n
                         and role in ("all",x["role"])]
                if indices:
                    panel=compare([rows[j] for j in indices],[prior[j] for j in indices])
                    panels.append(dict(**head,group=key,role=role,length=n,**panel))
        for u,v in zip(rows,prior,strict=True):
            segments.append(dict(run=tag.name,seed=d["seed"],**{k:r for k,r in u.items()
                        if k not in ("hello","picture","cup","redraw","recup")},
                        **{"parent_"+k:v[k] for k in COLUMNS}))
    for p in sorted(report.DATA.glob(f"v2{kind}again*/replay.json")):
        d=report.read(p.relative_to(report.DATA))
        assert d["sha256"]==report.read(Path(d["previous"])/"score.json")["sha256"]
        assert d["passed"]==(d["steps"]==10 and d["same"] and d["delta"]<=1.e-6 and d["discrete"])
        replay.append(dict(run=p.parent.name,**d))
    for k,series in (("fits",fit),("summary",summary),("panels",panels),("replay",replay)):
        if series:
            report.output(kind+"_"+k+".csv",series)
    for seed in sorted({r["seed"] for r in segments}):
        report.output(kind+"_examples_"+str(seed)+".csv",[r for r in segments if r["seed"]==seed])


if __name__=="__main__":
    emit()
