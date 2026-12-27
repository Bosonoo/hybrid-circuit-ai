"""Read the exact proposal flags from HEMSTITCH. Pure Python, no training dependencies."""
from pathlib import Path
import sys,csv,io,hashlib
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitch_cases as study

QUIET=1+8+128
ANSWER=2+4+16+32+64
ROUTE=1<<8
VISIT=QUIET+ANSWER+ROUTE
ROOT=Path(__file__).resolve().parent/"metrics"
assert VISIT==511


def dump(data):
    buf=io.StringIO(newline="")
    out=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(data)
    return buf.getvalue().encode("ascii")


def proof(rows):
    return hashlib.sha256(dump(rows)).hexdigest()


def counts(rows):
    grouped=defaultdict(list)
    for u in rows:
        i,a,k=u["seed"],u["arm"],u["panel"]
        assert i in (1,2,3) and a in study.ARMS and k in study.VIEWS
        assert 0<=u["exact"]<=VISIT
        assert 0<=u["single"]<=VISIT and 0<=u["zero"]<=VISIT
        assert not u["zero"]&ANSWER and not (u["exact"]^u["single"])&(QUIET|ROUTE)
        assert u["sham"]==u["exact"]
        assert (u["exact"]&u["route"])==u["exact"]
        assert u["exact"]&QUIET==u["route"]&QUIET
        key=i,a,k
        assert u["j"]==len(grouped[key])
        grouped[key].append(u)
    results=[]
    for (i,a,k),v in sorted(grouped.items()):
        assert len(v)==192
        def complete(col="exact",mask=VISIT):
            return sum((r[col]&mask)==mask for r in v)
        def together(col="exact",mask=VISIT):
            return sum((x[col]&y[col]&mask)==mask for x,y in zip(v[::2],v[1::2]))
        assert all((x["exact"]&7)==(y["exact"]&7) for x,y in zip(v[::2],v[1::2]))
        miss=sum(((~r["route"])&QUIET).bit_count() for r in v)
        denied=sum(((~r["route"])&ANSWER).bit_count() for r in v)
        speech=sum((r["quiet"]&ANSWER).bit_count()for r in v)
        assert speech<=denied
        results.append(dict(seed=i,arm=a,panel=k,n=192,pairs=96,paired=together(),complete=complete(),
             sham=together("sham"),single=together("single"),blank=together("zero"),
             implied=together(mask=32),pending=complete(mask=6),transfer=sum(
                 (x["exact"]&y["exact"])==VISIT for x,y in zip(v[2::4],v[3::4])),
             withdrawal=192-complete(mask=128),unwanted=miss,denied=denied,suppressed=speech,
             tell=complete(mask=ROUTE),all_routes=complete("route"),tied=sum(int(bool(r["tie"])) for r in v),
             altered=sum((q["exact"]&32)>0 for q in v[1::2]),
             considered=sum((q["exact"]&32)>0 for q in v[::2]),
             untouched=complete(mask=64),write_effects=sum(r["different"]for r in v[::2])))
    comparisons=[]
    decisions=[]
    for i in sorted(set(r["seed"] for r in results)):
        tab={(r["arm"],r["panel"]):r for r in results if r["seed"]==i}
        assert len(tab)==12
        for k in study.VIEWS:
            for other in ("line","gru"):
                local=grouped[i,"local",k]
                vs=grouped[i,other,k]
                aa=[(u["exact"]&v["exact"])==VISIT for u,v in zip(local[::2],local[1::2])]
                bb=[(u["exact"]&v["exact"])==VISIT for u,v in zip(vs[::2],vs[1::2])]
                repaired=sum(x<y for x,y in zip(aa,bb))
                lost=sum(x>y for x,y in zip(aa,bb))
                damage=sum((x["exact"]&64)>(y["exact"]&64)for x,y in zip(local,vs))
                assert sum(bb)-sum(aa)==repaired-lost
                comparisons.append(dict(seed=i,arm=other,panel=k,n=96,origin=sum(aa),now=sum(bb),
                                       repaired=repaired,lost=lost,net=repaired-lost,
                                       harmed_other=damage))
        m={r["panel"]:r for r in comparisons if r["arm"]=="line" and r["seed"]==i}
        gain=m["old_far"]["net"]>=16
        close=all(m[k]["net"]>=-3 for k in study.VIEWS if k.endswith("_near"))
        hold=all(m[k]["harmed_other"]<=3 for k in ("old_far","new_far"))
        cancel=all(tab["line",k]["withdrawal"]==0 for k in study.VIEWS)
        factual=m["old_far"]["now"]>=80 and m["new_far"]["now"]>=64
        decisions.append(dict(seed=i,gain=int(gain),near=int(close),preserve=int(hold),
                              cancel=int(cancel),distant=int(factual),qualified=int(gain and close and hold and cancel and factual)))
    return dict(summary=results,comparisons=comparisons,decision=decisions)


def dest(kind):
    assert kind in ("items","runs","summary","comparisons","decision")
    return ROOT/("hemstitch_"+kind+"_001.csv")


def save_tables(items,runs):
    data=dict(items=items,runs=runs,**counts(items))
    for k,v in data.items():
        path=dest(k)
        if path.exists():
            assert path.read_bytes().replace(b"\r\n",b"\n")==dump(v)
        else:
            with path.open("xb")as f:f.write(dump(v))


def verify():
    with dest("items").open(encoding="ascii",newline="")as f:
        items=[{k:v if k in ("arm","panel")else int(v)for k,v in r.items()}for r in csv.DictReader(f)]
    assert len(items)==3*3*4*192
    with dest("runs").open(encoding="ascii",newline="")as f:
        runs=list(csv.DictReader(f))
    assert len(runs)==9
    for i in range(1,4):
        cases=study.pin({k:study.cases(i,k)for k in study.VIEWS})
        subset=[r for r in runs if r["seed"]==str(i)]
        assert len(subset)==3
        assert len(set(r["prior"]for r in subset))==1 and len(set(r["lessons"]for r in subset))==1
        for row in subset:
            seq=[x for x in items if x["seed"]==i and x["arm"]==row["arm"]]
            assert len(seq)==4*192 and proof(seq)==row["evidence"]and cases==row["deck"]
    out=counts(items)
    for k,rows in out.items():assert dump(rows)==dest(k).read_bytes().replace(b"\r\n",b"\n")
    print("HEMSTITCH",len(items),"histories across",len(runs),"examined fits",out["decision"])


if __name__=="__main__":
    assert not sys.flags.optimize
    verify()
