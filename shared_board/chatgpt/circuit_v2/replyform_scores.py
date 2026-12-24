"""REPLYFORM. Publish verified numbers only, with frozen origins."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from replyform_totals import count,ARMS,PRIOR


def code(table):
    return all(sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()==v for k,v in table.items())


def digest(p):return report.FILES[p.as_posix()]


def study(t,i):
    dest=Path(f"v2replyform{i}")
    if not (report.DATA/dest/"repeat.json").exists():return
    a,b=[report.read(dest/(name+".json"))for name in ("fit","repeat")]
    proof=a["proof"]
    assert proof==b["proof"]and proof["spec"]["seed"]==i
    s=proof["spec"]
    assert code(s["files"])and s["groups"]==1024 and s["positive"]==3072 and s["rate"]==.003
    for arm in ARMS[2:]:
        data=proof["arms"][arm]
        assert len(data["trace"])==512 and data["trace"][0][1]>0
        assert data["initial"]!=data["final"]and (arm=="unrelated")==bool(data["shuffle"])
        assert sha256((report.DATA/dest/(arm+".f32")).read_bytes()).hexdigest()==data["final"]
        t["fits"].append(dict(seed=i,mode=arm,fit=digest(dest/"fit.json"),repeat=digest(dest/"repeat.json"),
               course=s["course"],questions=s["questions"],examples=s["examples"],held=proof["held"]["deck"],
               shuffle=data["shuffle"],params=data["params"],entry=data["initial"],trained=data["final"],
               total_seconds=a["seconds"],again=b["seconds"]))
        for k,(loss,norm,right,n)in enumerate(data["trace"],1):
            assert math.isfinite(loss)and math.isfinite(norm)and 0<=right<=n
            t["learning"].append(dict(seed=i,mode=arm,step=k,loss=loss,norm=norm,right=right,n=n))
    for row in proof["held"]["scores"]:
        one,two,three=row["gold"]
        assert 0<one<two<three and len(row["turns"])==3
        for m in ARMS:
            x,y,z=[v[m]for v in row["turns"]]
            t["openings"].append(dict(seed=i,mode=m,j=row["j"],to_name=one,to_title=two,to_line=three,
                                        name=x,title=y,line=z))
    for source in ("linked","twice"):
        p=dest/source
        if not (report.DATA/p/"replay.json").exists():continue
        x,y=[report.read(p/(name+".json"))for name in ("exam","replay")]
        d=x["proof"]
        assert d==y["proof"]and d["seed"]==i and d["parent"]==source and code(d["files"])
        assert d["fit"]==digest(dest/"fit.json") and d["repeated"]==digest(dest/"repeat.json")
        root=Path(f"v2writelink{i}")/source
        first,second=[report.read(root/(key+".json"))["proof"]for key in ("exam","replay")]
        assert d["prior"]==digest(root/"exam.json") and d["restored"]==digest(root/"replay.json")
        assert first==second and d["net"]==first["net"]and d["panels"]==first["panels"]and d["deck"]==first["deck"]
        assert set(d["rows"])==set(first["panels"]) and len(d["rows"])==14
        identity=dict(seed=i,parent=source)
        t["cases"].append(dict(**identity,exam=digest(p/"exam.json"),replay=digest(p/"replay.json"),
               prior=d["prior"],repeated=d["restored"],checked=d["fit"],writer=d["net"],deck=d["deck"],
               seconds=x["seconds"],again=y["seconds"]))
        for key,block in sorted(d["rows"].items()):
            report.read(root/(key+".json"))
            assert digest(root/(key+".json"))==first["panels"][key]and len(block)==12
            kind,k=key.split("_")
            idx=int(k)
            for j,steps in enumerate(block):
                assert set(steps)==(set(PRIOR)if kind=="retained"else
                        {"job","hello","story","name"}if kind=="return"else{"story","name"})
                for slot,rec in steps.items():
                    assert set(rec["tries"])==set(ARMS)
                    for m in ARMS:
                        out=rec["tries"][m]
                        t["turns"].append(dict(**identity,kind=kind,d=idx,j=j,slot=slot,mode=m,cut=out["cut"],
                            before=rec["driver"],query=rec["question"],valid=rec["supplied"],word=rec["word"],
                            blocked=rec["blocked"],right=out["right"],after=out["after"],stop=out["stop"],
                            out=out["fingerprint"]))
    count(t,i)


def results(seeds=(1,2,3)):
    t=defaultdict(list)
    for i in seeds:study(t,i)
    return t


def emit():
    t=results()
    for key,items in t.items():
        for j in range(0,len(items),1500):
            report.output(f"replyform_{key}_{1+j//1500:02d}.csv",items[j:j+1500])
    print("REPLYFORM",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
