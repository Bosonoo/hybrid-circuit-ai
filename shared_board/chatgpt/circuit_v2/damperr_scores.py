"""Verify the private revision with its original calibrated measurements."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damperr_run as run
import damper_scores as earlier
from damperr_totals import KINDS,ARMS,recount,choice
import report

w=run.w


def study(t,i):
    p=report.DATA/f"v2damperr{i}"
    if not (p/"replay.json").is_file():return
    raw=defaultdict(list)
    earlier.study(raw,i)
    previous,=raw["study"]
    q,r=[report.read((p/(a+".json")).relative_to(report.DATA))for a in ("exam","replay")]
    key=q["proof"]
    assert key==r["proof"] and key["seed"]==i and key["files"]==run.stamp()
    assert key["parent"]==previous["replay"]
    path=report.DATA/f"v2damper{i}"/"cases.json"
    # The fit recorded exact file bytes. The previous table hashes the decoded rows.
    assert key["cases"]==w.digest(path)
    assert w.stamp(report.read(path.relative_to(report.DATA)))==previous["cases"]
    assert key["rim"]["images"]==previous["layout"]and key["rim"]["n"]==400
    assert key["rim"]["context"]==w.stamp([1]*400)
    assert set(key["runs"])=={k+"_"+a for k,a in product(KINDS,ARMS)}
    serial={k:key[k]for k in ("seed","parent","cases","old","extra","rate","steps","batch")}
    serial.update(file_cases=key["cases"],cases=previous["cases"])
    t["study"].append(dict(**serial,**key["rim"],source=w.stamp(key["files"]),
                           exam=w.digest(p/"exam.json"),replay=w.digest(p/"replay.json"),
                           seconds=q["seconds"],repeat=r["seconds"]))
    held=[row for row in raw["notices"]if row["arm"]=="start"and row["kind"]=="rc"]
    assert len(held)==400
    t["earlier"].extend(row for row in raw["decisions"]if row["arm"]=="notice")
    packed={}
    for kind in KINDS:
        for arm in ARMS:
            label=kind+"_"+arm
            sig=key["runs"][label]
            file=p/(label+".json")
            rec=report.read(file.relative_to(report.DATA))
            assert w.digest(file)==sig
            old,=[row for row in raw["fits"]if row["arm"]=="notice"and row["kind"]==kind]
            a=rec["training"]
            b=rec["held"]
            assert a["original"]==old["start"]
            assert all(a[k]==old[k]for k in ("inputs","labels","order"))
            assert a["context"]==run.freeze(run.contexts(i,arm))
            item=dict(seed=i,kind=kind,arm=arm)
            if arm=="start":assert a["exposure"]==0 and not a["steps"] and a["trained"]==a["initial"]
            else:
                assert a["exposure"]==old["exposure"]and len(a["steps"])==512
                assert a["initial"]!=a["trained"]==w.digest(p/(label+".f32"))
                for k,(loss,norm,first,last)in enumerate(a["steps"],1):
                    t["steps"].append(dict(**item,step=k,loss=loss,norm=norm,first=first,last=last))
            t["fits"].append(dict(**item,**{k:v for k,v in a.items()if k!="steps"},fit=sig,
                elapsed=q["elapsed"][label],again=r["elapsed"][label],
                gap=max(v["logits"]for v in b.values()),diff=sum(v["diff"]for v in b.values())))
            for row,x in zip(held,b["new"]["outputs"],strict=True):
                t["notices"].append(dict(row,**item,pause=x[0],talk=x[1],story=x[2],decision=choice(x)))
            start=[row["decision"]for row in raw["notices"]if row["kind"]==kind and row["arm"]=="start"]
            if arm=="start":assert start==[choice(x)for x in b["new"]["outputs"]]
            for suffix in ("","_active"):
                packed[label+suffix]=[choice(x)for key0 in ("old","more")for x in b[key0+suffix]["outputs"]]
                assert len(packed[label+suffix])==6768
    for v in raw["votes"]:
        j=v["offset"]+(0 if v["collection"]=="old"else 2880)
        row={k:"d"+"".join(map(str,arr[j:j+144]))for k,arr in packed.items()}
        for k in KINDS:assert row[k+"_start"]==v[k+"_start"]
        t["votes"].append(dict(**{k:v[k]for k in ("seed","collection","offset","truth")},**row))
    recount(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for name,rows in t.items():
        for j in range(0,len(rows),700):
            report.output("damperr_%s_%02d.csv"%(name,j//700+1),rows[j:j+700])
    print("DAMPERR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    emit()
