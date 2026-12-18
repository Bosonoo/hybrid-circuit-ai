"""Recount the native spelling experiment. Does not import the generating model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


PAIRS=dict(ack="expected",immediate="wanted",delayed="wanted",exchanged="donor",change="revised",corrected="donor")


def scrutinise(record,reference):
    out={}
    cases=record["rows"]
    assert record["n"]==len(cases)==125
    assert len({x["name"] for x in cases})==125
    for i,z in enumerate(cases):
        name=reference[i]["name"]
        assert name==z["name"] and z["wanted"]==reference[i]["wanted"]
        j=i-i%25+(i+1)%25
        assert z["other"]==reference[j]["name"]
        assert z["expected"]==reference[i]["reply"] and z["revised"]==reference[j]["reply"]
        assert z["donor"]==reference[j]["wanted"]
    for key,field in PAIRS.items():
        out[key]=sum(r[key]==r[field] for r in cases)
        right=sum(r[key].startswith(r[field][:-1]) for r in cases)
        out[key+"_letters"]=right
        out[key+"_suffix"]=right-out[key]
    assert {k:out[k] for k in PAIRS}==record["totals"]
    out["old_after_change"]=sum(r["corrected"]==r["wanted"] for r in cases)
    out["old_after_swap"]=sum(r["exchanged"]==r["wanted"] for r in cases)
    out["picture"]=sum(r["picture"]==ref["own_picture"] for r,ref in zip(cases,reference,strict=True))
    out["cup"]=sum(r["cup"]==ref["own_cup"] for r,ref in zip(cases,reference,strict=True))
    return out


def emit():
    fitted=[]
    endfits=[]
    solved=[]
    answers=[]
    panels=[]
    old=[]
    changes=[]
    replays=[]
    for path in sorted(report.DATA.glob("v2linkread*/voice.json")):
        meta=report.read(path.relative_to(report.DATA))
        practice=report.read(Path(path.parent.name)/"practice.json")
        seed=meta["seed"]
        assert not meta["steps"] and meta["solves"]==4 and meta["verified"]
        assert meta["teacher"]==practice["teacher_digest"]
        assert not meta["usd"] and not meta["os_input"] and meta["gap"]==0.
        assert practice["unique"]==len(set(practice["practice"]))==len(practice["practice"])==379
        assert sum(practice["stamps"])==practice["ticks"]
        assert practice["stamps"][1]==sum(r["n"] for r in practice["letters"])
        prefix=dict(run=path.parent.name,**report.subset(meta,"seed checkpoint sha256"))
        fitted.append(dict(**prefix,**report.subset(meta,"source solves ridge batch sampler added columns teacher gap elapsed"),
               **report.subset(practice,"unique ticks penalty"),positive=practice["stamps"][1],
               negative=practice["stamps"][0]))
        for j,p in enumerate(practice["letters"]):
            assert len(set(p["symbols"]))==8
            solved.append(dict(**prefix,position=j+1,**p))
    for path in sorted(report.DATA.glob("v2readend*/follow.json")):
        d=report.read(path.relative_to(report.DATA))
        prior=next(t for t in fitted if t["sha256"]==d["source"] and t["seed"]==d["seed"])
        assert prior["teacher"]==d["teacher"] and d["positive"]*3==prior["positive"]
        assert d["ticks"]==prior["ticks"]==d["negative"]+d["positive"]
        assert d["solves"]==len(d["column"])==1 and not any((d["gap"],d["usd"],d["os_input"],d["steps"]))
        assert d["verified"] and d["dock_sha"]==prior["source"] and d["added"]==874
        endfits.append(dict(run=path.parent.name,parent=prior["run"],**report.subset(d,
            "seed checkpoint sha256 source solves ridge added teacher gap elapsed ticks penalty positive negative column")))
    for path in sorted(report.DATA.glob("v2readtest*/score.json")):
        root=Path(path.parent.name)
        meta=report.read(path.relative_to(report.DATA))
        assert not meta["usd"] and not meta["os_input"] and meta["updates"]==0
        seed=meta["seed"]
        match=next(x for x in fitted+endfits if x["sha256"]==meta["sha256"] and x["seed"]==seed)
        fitted_record=next(z for z in fitted if z["run"]==match.get("parent",match["run"]))
        reference=Path("v2letter"+str(seed))
        assert report.read(reference/"letter.json")["sha256"]==fitted_record["source"]
        novel=[q for q in report.read(reference/"replies.json") if q["held"]]
        used=report.read(Path(fitted_record["run"])/"practice.json")["practice"]
        assert not set(used)&{t["name"] for t in novel}
        prefix=dict(run=root.name,**report.subset(meta,"seed checkpoint sha256"))
        for arm,key in (("learned","learned"),("cutoff","bypassed")):
            full=report.read(root/(arm+".json"))
            measures=scrutinise(full,novel)
            assert all(meta[key][k]==measures[k] for k in PAIRS)
            if arm=="cutoff":
                assert sum(all(a[kk]==b[ff] for kk,ff in (("ack","own"),("immediate","own_immediate"),
                        ("delayed","own_late"))) for a,b in zip(full["rows"],novel,strict=True))==meta["match"]
            panels.append(dict(**prefix,arm=arm,n=len(novel),**measures,seconds=full["seconds"]))
            for item in full["rows"]:
                answers.append(dict(run=root.name,seed=seed,arm=arm,**item))
        fixture=report.read(root/"fixture.json")
        original=meta["original"]
        assert original["lost"]==fixture["lost"]==[j for j,(x,y) in enumerate(zip(
            fixture["before"]["good"],fixture["after"]["good"],strict=True)) if x and not y]
        assert original["fixture"]==sum(fixture["after"]["good"])
        short=report.read(root/"retell.json")
        lost=[r for r in short["changes"] if r["lost"]]
        assert len(lost)==original["missed"] and len(short["changes"])==original["changed"]
        assert sum(r["part"]=="familiar" for r in lost)==original["familiar"]
        assert sum(r["test"].endswith(("drawing","describe")) for r in lost)==original["drawings"]
        old.append(dict(**prefix,**original,prior=fixture["before"]["correct"],matching=meta["match"],
                   preliminary=meta["screen"],checks=meta["checks"],seconds=meta["seconds"]))
        assert meta["screen"]==all(meta["checks"].values())
        for z in short["changes"]:
            changes.append(dict(run=root.name,seed=seed,**z))
    for path in sorted(report.DATA.glob("v2readrestart*/replay.json")):
        m=report.read(path.relative_to(report.DATA))
        pre=report.read(Path(m["previous"])/"cut.json")
        assert m["proof"]==pre["proof"] and m["state"]==pre["digest"]
        assert pre["ticks"]==m["steps"]==10 and not m["usd"] and not m["os_input"]
        assert m["passed"]==(m["delta"]<=1.e-6 and m["discrete"] and m["same"])
        replays.append(dict(run=path.parent.name,**m))
    for label,items in (("fits",fitted),("continuation",endfits),("practice",solved),("answers",answers),("panels",panels),
                        ("legacy",old),("changes",changes),("replay",replays)):
        if items:
            report.output("linkread_"+label+".csv",items)


if __name__=="__main__":
    emit()
