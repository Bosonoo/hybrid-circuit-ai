"""FARCLAUSE. Paired changes for an examiner. All cue labels are private to the test."""
from pathlib import Path
import csv
import io
import random
import re
import json
import hashlib
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_world as w

CUES=(("just suppose that","I confirm that"),
      ("we can imagine that","we now know that"),
      ("this is imaginary","this is real"),
      ("imagine this","this happened"))
# Word counts inside each pair match. No target name occurs in a preface.
LEAD=("after the very long lunch on the first day of our journey",
      "after everyone finished talking about the long trip back from town",
      "at the end of a very busy week in the middle of winter")
CELLS=("fresh","original","add","residual")
MODES=("learned","given")
N=96
TOL=1e-7
ROOT=Path(__file__).parent/"metrics"


def key(x):
    return hashlib.sha256(x).hexdigest()


def cap(t):
    return t[0].upper()+t[1:]


def make(i):
    assert i in (1,2,3)
    r=random.Random(820123+337*i)
    out=[]
    for j in range(N):
        choices=[r.sample(field,len(field))for field in w.VOCAB]
        (a,b),(x,y),(p,q,z)=(choices[0][:2],choices[1][:2],choices[2][:3])
        lead=LEAD[(j//8)%len(LEAD)]
        cue=(j//2)%len(CUES)
        transfer=j%2
        actor,object_=(x,b) if transfer else (a,z)
        clause=f"the {x} is now with {b}."if transfer else f"{a} went to the {z}."
        account=f"{a} has the {x}. {b} has the {y}. {a} is at the {p}. {b} is at the {q}."
        forms={}
        for mode in ("near","far"):
            texts=[]
            for prefix in CUES[cue]:
                sep=": "if cue>=2 else " "
                msg=lead+", "+prefix+sep+clause if mode=="near"else prefix+sep+lead+", "+clause
                texts.append(cap(msg))
            forms[mode]=texts
        out.append(dict(j=j,account=account,near=forms["near"],far=forms["far"],source=actor,
                        value=object_,words=(a,b,x,y,p,q,z),transfer=transfer,cue=cue))
    validate(out)
    return out


def validate(rows):
    assert len(rows)==len(set(r["account"]for r in rows))==N
    for r in rows:
        assert len(set(r["words"]))==7
        for mode in ("near","far"):
            a,b=(re.findall("[a-zA-Z]+",s) for s in r[mode])
            assert 1<len(a)==len(b)<=52
            for k in ("source","value"):
                assert a.count(r[k])==b.count(r[k])==1
            x=a.index(r["source"])
            y=a.index(r["value"])
            assert x==b.index(r["source"])and y==b.index(r["value"])and 0<y-x<=6
            d=[x-j for j in range(len(a))if a[j]!=b[j]]
            assert (min(d)>=9 if mode=="far" else 0<min(d)<=4)
        clean=lambda s:sorted(re.findall("[a-z]+",s.lower()))
        assert all(clean(p)==clean(q)for p,q in zip(r["near"],r["far"]))


def pin(i):
    return key(json.dumps(make(i),separators=(",",":")).encode("ascii"))


def aggregate(rows):
    gr=defaultdict(list)
    for r in rows:
        assert r["run"]in CELLS and r["view"]in MODES and r["cue"]==(r["j"]//2)%4
        assert r["position"] in ("near","far")and r["transfer"]==r["j"]%2
        k=r["run"],r["seed"],r["view"],r["position"]
        assert r["j"]==len(gr[k])
        assert r["frozen"]==0 and all(r[n] in (0,1)for n in
                ("paired","ideal","both","other","entry","changed","direct","row","mass","bank","net"))
        assert r["paired"]==r["both"]*r["other"]
        gr[k].append(r)
    out=[]
    for (run,seed,view,pos),part in sorted(gr.items()):
        assert len(part)==N
        vals={k:sum(z[k]for z in part)for k in ("direct","row","mass","net","bank","frozen",
                                            "ideal","entry","changed","both","other","paired")}
        assert vals["both"]<=min(vals["entry"],vals["changed"])
        out.append(dict(run=run,seed=seed,view=view,position=pos,n=N,**vals,
                 max_row=max(x["row_ppb"]for x in part),
                 mean_net=round(sum(x["net_ppb"] for x in part)/N),
                 source_gap=round(sum(x["direct_ppb"] for x in part)/N),
                 move=sum(x["paired"]for x in part[::2]),
                 transfer=sum(x["paired"]for x in part[1::2])))
    return out


def decision(rows):
    by={(r["run"],r["seed"],r["view"],r["position"]):r for r in rows}
    out=[]
    for run,i in sorted(set(k[:2]for k in by)):
        a,b=(by[run,i,"given",p]for p in ("near","far"))
        assert all(a[k]==b[k]for k in ("frozen","ideal"))
        for p in ("near","far"):
            one,two=[by[run,i,k,p]for k in MODES]
            assert all(one[x]==two[x]for x in ("direct","row","mass","max_row","source_gap"))
        motivate=(a["paired"]-b["paired"]>=20 or (b["paired"]<48 and b["ideal"]>=88))
        out.append(dict(run=run,seed=i,invariant=int(b["row"]==b["mass"]==0),
                        near_changes=a["direct"],far_given=b["paired"],distance_loss=a["paired"]-b["paired"],
                        fit=run!="fresh",motivate=int(motivate and run=="residual")))
    return out


def dump(rows):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("ascii")


def report(run,items,runs):
    summary=aggregate(items)
    data=dict(items=items,runs=runs,summary=summary,decision=decision(summary))
    payload={ROOT/("farclause_"+run+"_"+k+"_001.csv"):dump(v)for k,v in data.items()}
    for p,b in payload.items():
        if p.exists():assert p.read_bytes().replace(b"\r\n",b"\n")==b,p.name
    for p,b in payload.items():
        if not p.exists():
            with p.open("xb")as f:f.write(b)


def read(run,k):
    p=ROOT/("farclause_"+run+"_"+k+"_001.csv")
    with p.open(encoding="ascii",newline="")as f:
        return list(csv.DictReader(f))


def test(run):
    assert run in CELLS
    items=[{k:v if k in ("run","view","position") else int(v)for k,v in r.items()}
           for r in read(run,"items")]
    out=aggregate(items)
    scores=decision(out)
    assert len(items)==3*N*4
    assert dump(out)==dump(read(run,"summary")) and dump(scores)==dump(read(run,"decision"))
    runs=read(run,"runs")
    assert [int(r["seed"])for r in runs]==[1,2,3]
    for r in runs:
        seed=int(r["seed"])
        assert r["deck"]==pin(seed)
        assert r["receipt"]==key(dump([v for v in items if v["seed"]==seed]))
    print(run,"held change pairs per start and placement",N,"invariant",
          [r["invariant"]for r in scores],"near changes",[r["near_changes"]for r in scores],
          "given paired",[r["far_given"]for r in scores])


if __name__=="__main__":
    assert not sys.flags.optimize
    if sys.argv[1:]==["fixture"]:
        for i in (1,2,3):print(i,pin(i))
    else:
        for run in sys.argv[1:]or ["fresh"]:test(run)
