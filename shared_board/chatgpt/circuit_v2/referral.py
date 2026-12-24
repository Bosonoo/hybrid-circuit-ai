"""REFERRAL • how useful is uncertainty for allocating inspections on BACKLEAF?

Retrospective forecast from an ordinary answer to the outcome of an
earlier saved-state branch. Never interpreted as autonomous reading.
"""
import csv
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backleaf_totals import counted,MODES,PANELS,QUESTIONS

ROOT=Path(__file__).with_name("metrics")
ARMS=("live","linked")
CHECKS=("confidence","entropy","threshold")
FIELDS=("calls","before","after","charge","errors","fix","spoil","specific","extra","ceiling","all",
        "right_blank","right_other","wrong_on_checked","changed","new_open")


def archive():
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("backleaf_rows_??.csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            for r in csv.DictReader(f):
                for k in "seed j delay assigned distinct exact characters cost view bad n ended blank right".split():
                    r[k]=int(r[k])
                for k in ("confidence","entropy"):r[k]=float(r[k])
                rows.append(r)
    assert len(rows)==1920
    t=defaultdict(list,rows=rows)
    for a,i in product(ARMS,(1,2,3)):counted(t,a,i)
    return rows


def outcomes(rows):
    data=defaultdict(list)
    idx={(z["arm"],z["seed"],z["delay"],z["task"],z["panel"],z["j"],z["mode"]):z for z in rows}
    assert len(idx)==len(rows)
    for a,i,d,f in product(ARMS,(1,2,3),(0,1),QUESTIONS):
        arguments=dict(arm=a,seed=i,delay=d,task=f)
        xs=[]
        for panel,j in product(PANELS,range(4)):
            n,b,o,u=[idx[a,i,d,f,panel,j,k]for k in MODES]
            assert len({z["before"]for z in (n,b,o,u)})==len({z["heard"]for z in (n,b,o,u)})==1
            old=n["right"]
            new=o["right"]
            assert n["cost"]==0
            row=dict(**arguments,panel=panel,j=j,calls=1,before=old,after=new,charge=o["cost"],
                errors=1-old,fix=(1-old)*new,spoil=old*(1-new),specific=(1-old)*new*(1-b["right"])*(1-u["right"]),
                extra=new-old,ceiling=max(old,new),all=new,right_blank=b["right"],right_other=u["right"],
                wrong_on_checked=1-old,changed=int(o["issued"]!=n["issued"]),
                new_open=int(f=="quiet"and n["blank"]and not o["blank"]),
                confidence=round(1.e7*n["confidence"]),entropy=round(1.e7*n["entropy"]),
                base=n["end"],seen=o["end"])
            xs.append((row,n))
        for rule in CHECKS:
            if rule=="threshold":
                chosen=[int(n["confidence"]<.8)for z,n in xs]
            else:
                sign=1 if rule=="confidence"else -1
                order=sorted(range(8),key=lambda j:sign*xs[j][1][rule])
                chosen=[int(j in order[:4])for j in range(8)]
            for (v,n),bit in zip(xs,chosen,strict=True):v["use_"+rule]=bit
            records=[]
            for offset in range(8):
                rec=dict(**arguments,rule=rule,shift=offset)
                for k in FIELDS:
                    rec[k]=sum(y[k]*(1 if k in ("before","errors","ceiling","all")else chosen[(j-offset)%8])
                               for j,(y,n)in enumerate(xs))
                rec["after"]=rec["before"]+rec["extra"]
                assert rec["after"]==rec["before"]+rec["fix"]-rec["spoil"]<=rec["ceiling"]
                data["moves"].append(rec)
                records.append(rec)
            m=sum(chosen)
            assert sum(r["after"]for r in records)==(8-m)*records[0]["before"]+m*records[0]["all"]
            assert sum(r["charge"]for r in records)==m*sum(y["charge"]for y,n in xs)
        data["trials"].extend(y for y,n in xs)
    for a,i,d,role,rule in product(ARMS,(1,2,3),(0,1),("names","other","quiet"),CHECKS):
        work={"names":QUESTIONS[:2],"other":QUESTIONS[2:4],"quiet":QUESTIONS[4:]}[role]
        rs=[v for v in data["moves"]if v["arm"]==a and v["seed"]==i and v["delay"]==d
                  and v["task"]in work and v["rule"]==rule]
        assert len(rs)==8*len(work)
        def take(k):return sum(v[k]for v in rs if not v["shift"])
        full=8*len(work)
        excess=8*take("after")-sum(v["after"]for v in rs)
        bias=8*take("wrong_on_checked")-sum(v["wrong_on_checked"]for v in rs)
        effect=int(take("extra")>0 and excess>=8 and take("specific")>0)
        data["decision"].append(dict(arm=a,seed=i,delay=d,role=role,rule=rule,n=full,
            **{k:take(k)for k in FIELDS},gain8=excess,bias8=bias,
            charge8=8*take("charge")-sum(v["charge"]for v in rs),passed=effect))
    return data


def outputs(data):
    for k,rows in data.items():
        s=StringIO(newline="")
        writer=csv.DictWriter(s,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        text=s.getvalue().encode()
        assert len(text)<950000
        yield ROOT/f"referral_{k}.csv",text


def run(build=False):
    assert not sys.flags.optimize
    tables=outcomes(archive())
    for file,ch in outputs(tables):
        if build:file.write_bytes(ch)
        assert file.read_bytes().replace(b"\r\n",b"\n")==ch
        print(file.name,len(ch),sha256(ch).hexdigest())
    return tables


if __name__=="__main__":
    assert sys.argv[1:]in ([],["--build"])
    run(bool(sys.argv[1:]))
