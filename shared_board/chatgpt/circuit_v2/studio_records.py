"""Audit the CPU package, synthetic serial prompts and process replays, with no transcripts."""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c
from loom_counts import rows,buckets
from report import output

STUDIES={"brocade":("coupled","detached"),"bobbin":("focus","field"),"patchwork":("late","mixed")}
EXAMPLES={"familiar":0,"values":15,"wording":23,"goal":0,"updates":49}
read=lambda path:json.loads(path.read_bytes())


def digest(path):
    assert path==path.resolve()and path.is_file()
    with path.open("rb")as src:return hashlib.file_digest(src,"sha256").hexdigest()


def scripts(i):
    for k,j in EXAMPLES.items():
        start,ask,_,follow,_=c.exam(i,k)[j]
        yield k,[*start,ask["holder"],ask["place"],ask["note"],ask["story"],follow,ask["stop"]]


def trace(i,study,a,d):
    path=d/"companion.pt"
    mark=read(d/"companion.json")
    profile=mark["profile"]
    assert (profile["seed"],profile["arm"])==(i,a)and profile["state"]==44581
    for k,v in profile["source"].items():assert v==digest(Path(__file__).with_name(k+".py"))
    assert path.stat().st_size==mark["size"] and digest(path)==mark["hash"]
    x,y=[read(d/(mode+".json"))for mode in ("exam","repeat")]
    data=x["evidence"]
    assert data==y["evidence"]and data["run"]==mark["hash"]and data["script"]==c.pin(list(scripts(i)))
    assert len(data["signatures"])==36
    common=dict(seed=i,study=study,arm=a)
    selfcheck=dict(**common,weights=profile["weights"],parameters=profile["coefficients"],
        state=profile["state"],package=mark["hash"],size=mark["size"],parent=profile["exam"],
        deck=data["script"],ticks=data["ticks"],clock=c.pin(data),
        first=digest(d/"exam.json"),repeat=digest(d/"repeat.json"),source=c.pin(profile["source"]))
    log=[]
    for row,t,v in zip(data["signatures"],x["durations"],y["durations"],strict=True):
        log.append(dict(**common,**dict(row,ended=int(row["ended"])),exam_us=round(t*1e6),repeat_us=round(v*1e6)))
    return selfcheck,log


def totals(table,trials):
    packs=buckets(table,"study","arm","seed")
    sets=buckets(trials,"study","arm","seed")
    assert packs and sets.keys()==packs.keys()
    results=[]
    for (k,a,i),rec in sorted(packs.items()):
        x,=rec
        prior,=[r for r in rows("runs",k)if r["seed"]==i and r["arm"]==a]
        assert x["parameters"]==prior["parameters"] and x["weights"]==prior["model"] and x["parent"]==prior["exam"]
        v=sets[k,a,i]
        index=[(kind,j)for kind,script in scripts(i)for j in range(len(script))]
        assert [(r["kind"],r["j"])for r in v]==index and len(v)==36
        check=[]
        for row in v:
            assert 0<row["pieces"]<=128 and (row["ended"]or row["pieces"]==128)
            assert row["exam_us"]>0 and row["repeat_us"]>0
            assert len(row["stamp"])==len(row["state"])==64
            check.append({z:bool(row[z]) if z=="ended"else row[z]
                          for z in ("attempts","ended","j","kind","length","pieces","stamp","state")})
        assert c.pin(dict(signatures=check,script=x["deck"],run=x["package"],ticks=x["ticks"]))==x["clock"]
        for kind,entries in buckets(v,"kind").items():
            quiet=entries[:-6]+entries[-1:]
            pos=entries[-6:-1]
            results.append(dict(seed=i,study=k,arm=a,panel=kind[0],n=len(entries),
                quiet=len(quiet),unexpected=sum(y["pieces"]!=1 or not y["ended"]for y in quiet),
                muted=sum(y["pieces"]==1 and y["ended"]for y in pos),
                limited=sum(not y["ended"]for y in entries),blocked=sum(y["attempts"]for y in entries),
                words=sum(y["length"]for y in entries),story=entries[-3]["length"],
                exam_us=sum(y["exam_us"]for y in entries),repeat_us=sum(y["repeat_us"]for y in entries)))
    return results


def collect(home):
    table=[]
    trials=[]
    for study,arms in STUDIES.items():
        family="brocade"if study=="brocade"else "mixing"
        for a in arms:
            for i in (1,2,3):
                d=home/("v2"+family+"studio")/(a+str(i))
                if not (d/"repeat.json").exists():continue
                assert d==d.resolve()
                x,v=trace(i,study,a,d)
                table.append(x)
                trials.extend(v)
    for kind,items in [("runs",table),("trials",trials),("panels",totals(table,trials))]:
        output("studio_"+kind+"_001.csv",items)


def verify():
    data=list(rows("runs","studio"))
    tests=list(rows("trials","studio"))
    tab=totals(data,tests)
    assert tab==list(rows("panels","studio"))
    print("CPU packages",len(data),"fresh-process comparisons",len(tests),"visits",len(tab))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]:collect(Path(sys.argv[1]))
    verify()
