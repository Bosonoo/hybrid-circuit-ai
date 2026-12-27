"""KINSHIPR. Recompute each score against the original source and Order controls."""
from collections import defaultdict, Counter
from pathlib import Path
import csv, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinship_scores as ks
import kinshipr_pairs as pair
from kinship_scores import z,c,plans,reference,summarize,report


def gate(practice, count, old, order):
    n = count["den"]
    assert n == old["den"] == order["den"] == 1944
    ok = dict(
        training=int(100 * practice["hit"] >= 99 * 2 * practice["den"]),
        accuracy=int(10 * count["both"] >= 9 * n),
        teams=int(80 * count["groups"] >= 7 * n),
        above_islands=int(5 * (count["both"] - old["both"]) >= n),
        above_order=int(10 * (count["both"] - order["both"]) >= n),
        short=int(2 * count["short_absent"] < old["short_absent"]),
        event=int(2 * count["event_absent"] < old["event_absent"]),
        actions=int(count["action_item"] + 20 >= old["action_item"]),
        ties=int(count["ties"] <= old["ties"]))
    return dict(**ok, passed=int(all(ok.values())))


def choices(table):
    out=defaultdict(list)
    for line in table:
        if line["panel"]!="independent":continue
        key=int(line["seed"]),line["arm"],line["course"]
        codes=out[key]
        assert int(line["group"])*16==len(codes)
        codes.extend(int(line["u"+str(n)]) for n in range(16))
    return out


def hits(rows, codes):
    result=[int(c.unpack(v)==y) for v,(_,y) in zip(codes,rows,strict=True)]
    return [a*b for a,b in zip(result[::2],result[1::2],strict=True)]


def derive(t):
    out=defaultdict(list)
    baseline={(int(v["seed"]),v["arm"]):v for v in ks.read("runs") if v["course"]=="islands"}
    coded=dict(choices(ks.read("batches")))
    coded.update(choices(t["batches"]))
    fits=[(int(v["seed"]),v["arm"],v["course"]) for v in t["runs"]]
    assert len(set(fits))==len(fits)>0
    known={}
    taught={}
    for g in pair.LESSONS:
        # The original scorer validates the unmodified five panels and the full learning curve.
        tables={k:[dict(r,course="islands") for r in t[k] if r["course"]==g]
                for k in ("runs","steps","batches")}
        if not tables["runs"]:
            assert not tables["steps"] and not tables["batches"]
            continue
        for v in tables["runs"]:
            i,a=int(v["seed"]),v["arm"]
            b=baseline[i,a]
            for field in ("start","timing","course_hash","params","state"):
                assert str(v[field])==b[field]
            assert float(v["coefficient"])==pair.STRENGTH
            assert v["matching"]==c.seal(pair.schedule(i,g))
        recovered=ks.derive(tables)
        for label in ("panels","results"):
            for v in recovered[label]:
                out[label].append(dict(v,course=g))
                if v.get("split")=="trained":
                    taught[v["seed"],v["arm"],g]=v
    for i,a,g in fits:
        rows=reference(i,a,"islands",z.make(i))["independent"]
        key=i,a,g
        count=known[key]=summarize(coded[key],rows)
        now=hits(rows,coded[key])
        for control in ("islands","order"):
            if control==g or (i,a,control) not in coded:continue
            then=coded[i,a,control]
            base=summarize(then,rows)
            flips=Counter(zip(hits(rows,then),now,strict=True))
            assert flips[1,1]+flips[0,1]==count["both"]
            out["changes"].append(dict(seed=i,arm=a,course=g,control=control,
                  n=1944,before=base["both"],after=count["both"],repair=flips[0,1],spoil=flips[1,0],
                  common=flips[1,1],neither=flips[0,0],short_before=base["short_absent"],
                  short_after=count["short_absent"],event_before=base["event_absent"],
                  event_after=count["event_absent"],actions=count["action_item"]-base["action_item"],
                  tie_change=count["ties"]-base["ties"]))
        if g=="partner" and (i,a,"order") in coded:
            old,order=[summarize(coded[i,a,v],rows)for v in ("islands","order")]
            out["decision"].append(dict(seed=i,arm=a,**gate(taught[key],count,old,order)))
    assert len(known)==len(fits)==len(taught)
    return out


def emit():
    import kinshipr_run as r
    t=defaultdict(list)
    for i in (1,2,3):
        task,summary=plans(i)
        assert c.seal(summary)==r.k.PINS[i-1]
        for a in ("rc","gru"):
            for g in pair.LESSONS:
                d=r.site(Path(),i,a,g)
                label=dict(seed=i,arm=a,course=g)
                pilot=d/"pilot.json"
                if not (report.DATA/pilot).is_file():continue
                pre=report.read(pilot)
                t["pilots"].append(dict(**label,config=c.seal(pre["config"]),elapsed=pre["seconds"],
                           projected=pre["projected"],allow=pre["allow"],network=pre["model"],
                           gap=pre["sample"]["gap"]))
                if not pre["allow"]:
                    assert not (report.DATA/d/"fit.json").exists()
                    continue
                exists=lambda f:(report.DATA/d/f).is_file()
                steps=[j for j in c.SAVES if exists(f"step{j}.json")]
                assert steps==list(c.SAVES)[:len(steps)]
                if steps:t["attempts"].append(dict(**label,at=steps[-1],fit=int(exists("fit.json")),
                    exam=int(exists("exam.json")),repeat=int(exists("repeat.json"))))
                if not exists("repeat.json"):continue
                assert len(steps)==8
                fit=report.read(d/"fit.json")
                cfg=fit["config"]
                assert cfg["seed"]==i and cfg["arm"]==a and cfg["version"]=="islands" and cfg["summary"]==summary["islands"]
                assert cfg["lesson"]==g and cfg["matching"]==c.seal(pair.schedule(i,g))
                assert cfg["coefficient"]==pair.STRENGTH and cfg==pre["config"]
                assert pre["mid"]==fit["curve"][1] and pre["initial"]==fit["curve"][0]
                assert fit["tape"][-1]["net"]==pre["model"]
                assert cfg["script"]==r.scripts()==pre["config"]["script"]
                assert fit["pilot"]==report.FILES[pilot.as_posix()] and len(fit["tape"])==10
                assert len(fit["curve"])==321 and len(fit["seconds"])==320
                for j in steps:
                    k=report.read(d/f"step{j}.json")
                    assert k["step"]==j and k["config"]==c.seal(cfg)
                    assert k["curve"]==c.seal(fit["curve"][:1+j//100])
                    assert k["file"]==r.sha(report.DATA/d/f"step{j}.pt")
                    t["snapshots"].append(dict(**label,**k))
                e,b=[report.read(d/(mode+".json"))for mode in ("exam","repeat")]
                proof=e["proof"]
                assert proof==b["proof"]and e["config"]==b["config"]==cfg
                assert proof["original"]==report.FILES[(d/"fit.json").as_posix()]and proof["replay"]==c.seal(fit["tape"])
                checks=proof["checks"]
                sources=reference(i,a,"islands",task)
                for name,x in sources.items():
                    codes=proof["cases"][name]
                    assert proof["counts"][name]==c.tally(x,codes)
                    assert len(x)==len(codes)
                    for j in range(0,len(codes),16):
                        t["batches"].append(dict(**label,panel=name,group=j//16,
                                    **{"u"+str(k):v for k,v in enumerate(codes[j:j+16])}))
                assert proof["decision"]==z.marks(fit["curve"],proof["counts"])
                for j,log in enumerate(fit["curve"]):
                    t["steps"].append(dict(**label,**log,time=fit["seconds"][j-1]if j else 0.))
                t["runs"].append(dict(**label,course_hash=c.seal(summary),groups=summary["islands"]["groups"],
                     params=cfg["params"],state=cfg["state"],config=c.seal(cfg),timing=summary["islands"]["order"],
                     coefficient=cfg["coefficient"],matching=cfg["matching"],
                     start=cfg["net"],final=k["net"],code=c.seal(cfg["script"]),train=proof["original"],
                     replay=proof["replay"],offset=fit["offset"],seconds=sum(fit["seconds"]),
                     elapsed=fit["elapsed"],tested=e["elapsed"]+b["elapsed"],gap=checks["gap"],
                     exam=report.FILES[(d/"exam.json").as_posix()],repeat=report.FILES[(d/"repeat.json").as_posix()]))
    if t["runs"]:t.update(derive(t))
    for name,ls in t.items():
        for j in range(0,len(ls),540):
            report.output(f"kinshipr_{name}_{1+j//540:03d}.csv",ls[j:j+540])
    print("KINSHIPR",len(t["runs"]),len(t["attempts"]),"attempts and",len(t["batches"]),"numeric groups")


def read(field):
    rows=[]
    for p in sorted((report.HERE/"metrics").glob(f"kinshipr_{field}_???.csv")):
        with p.open(newline="",encoding="utf8")as f:rows.extend(csv.DictReader(f))
    return rows


def fixture():
    for i in (1,2,3):
        src=reference(i,"rc","islands",z.make(i))
        codes=lambda rows:[c.serial(y) for x,y in rows]
        rows=src["independent"]
        perfect=codes(rows)
        fake=[v+(x[0]+x[2]-2*y[0]) for v,(x,y) in zip(perfect,rows,strict=True)]
        assert sum(hits(rows,perfect))==1944 and not sum(hits(rows,fake))
        teach=summarize(codes(src["trained"]),src["trained"])
        count=summarize(perfect,rows)
        old=dict(summarize(fake,rows),short_absent=20,event_absent=20)
        assert gate(teach,count,old,old)["passed"]
        assert not gate(teach,count,old,count)["passed"]
        for f,v in dict(short_absent=10,event_absent=10,action_item=1923,
                        ties=1,both=1749,groups=170).items():
            assert not gate(teach,dict(count,**{f:v}),old,old)["passed"]
    print("KINSHIPR gate, harmful and tied controls verified")


def test():
    t={n:read(n) for n in ("runs","steps","batches")}
    assert 1<=len(t["runs"])<=12
    tables=derive(t)
    for k in ("panels","results","changes","decision"):
        assert [{key:str(v) for key,v in r.items()}for r in tables.get(k,[])]==read(k)
    print("KINSHIPR",len(t["runs"]),"fits",len(tables.get("decision",[])),"comparisons")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["emit"]:emit()
    elif sys.argv[1:]==["test"]:test()
    else:assert sys.argv[1:]==["check"]; fixture()
