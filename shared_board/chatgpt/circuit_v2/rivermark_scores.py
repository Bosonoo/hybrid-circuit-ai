"""RIVERMARK. No new model calls. Grade matched anonymous outputs and optional reading."""
import csv
from hashlib import sha256
import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
import rivermark as r
from rivermark import c
import report

SEAL="14d535fd0aa5d7ae4d6fc686219ce3e833c15b9662f79ab7c08fe3da45e9c80c"
PAIRS=("hold","work","owner")
FIELDS=("structure","role","detail","tool","signal","success","answer_job","answer_tool",
        "answer_effect","short_all","instant","delayed","complete","strict","concurrent","coherent")


def source(label):
    for path in sorted((report.HERE/"metrics").glob("seafold_"+label+"_*.csv")):
        with path.open("r",encoding="utf-8-sig",newline="")as f:
            for z in csv.DictReader(f):
                if z["origin"]=="trained" and (label=="comparison" or z["mode"]=="course"):yield z


def ids(record,j):
    v=record["ids"][j]
    assert all(type(k)==int and -1<=k<4096 for k in v)
    if 3 in v:
        last=v.index(3)
        assert all(w==-1 for w in v[last+1:])
        return v[:last]
    return v


def items():
    from tokenizers import Tokenizer
    root=report.DATA.resolve()
    marks={(int(z["seed"]),z["arm"]):z for z in source("runs")}
    load=lambda p:report.read(p.relative_to(root))
    receipts={}
    doc={}
    arrays={}
    result={}
    for row in source("items"):
        i=int(row["seed"])
        arm=row["arm"]
        base=root/("v2seafoldcourse"+str(i))
        k=i,arm
        if i not in arrays:
            setup=load(base/"manifest.json")
            file=root/"v2books/edition1/alphabet.json"
            assert setup["alphabet"]==sha256(file.read_bytes()).hexdigest()
            tok=Tokenizer.from_file(str(file))
            batch=base/"queries.json"
            prompts=load(batch)
            assert sha256(batch.read_bytes()).hexdigest()==setup["data"]["queries.json"]
            assert len(prompts["noise"])==192 and all(len(y)==24 for y in prompts["noise"])
            arrays[i]=r.digest(prompts["noise"]),tok
        rolls,tok=arrays[i]
        stage=base/("course_"+arm)
        if k not in receipts:
            assert marks[k]["seed"]==row["seed"] and marks[k]["batch"]==row["batch"]
            assert marks[k]["setup"]==sha256((base/"manifest.json").read_bytes()).hexdigest()
            for name in ("exam","replay"):
                z=stage/(name+".json")
                control=marks[k]["raw_exam" if name=="exam"else "raw_repeat"]
                assert sha256(z.read_bytes()).hexdigest()==control
                proof=load(z)["proof"]
                if k in receipts:assert proof==receipts[k]
                receipts[k]=proof
        j,d=int(row["j"]),int(row["change"])
        f=row["form"]
        s,o=c.DIRECTIONS[d]
        expected=c.trial(f,j,s,o)
        path=stage/f"{f}_{d}_{j//12}.json"
        if path not in doc:
            assert sha256(path.read_bytes()).hexdigest()==receipts[k]["results"][path.name]
            doc[path]=load(path)
        ix=j%12
        story=ids(doc[path]["story"],ix)
        text=tok.decode([n-8 for n in story])
        words=c.words(text)
        assert len(words)==int(row["words"])
        assert len(story)==int(row["tokens"])
        full=set(words)
        data=c.story(expected,dict(text=text,ids=story,reason="end" if len(story)<c.BUDGET else "limit",
                                   blocked=int(row["blocked"])))
        assert all(v==int(row[key])for key,v in data.items())
        more={b:int(row[b])for b in ("short_all","instant","delayed","complete","reset",
            "answer_job","answer_tool","answer_effect","valid_name","overlap","sixgrams","same_sentences","lines",
            "exact_copy","train_name","early")}
        for b in ("job","tool","effect"):
            seq=ids(doc[path][b],ix)
            assert more["answer_"+b]==int(len(seq)<c.BRIEF and
                   c.short(tok.decode([z-8 for z in seq]))==expected[b].casefold())
        wrong_item=int(expected["other"]in full)
        wrong_job=int(expected["rival"]in full)
        wrong_effect=int(expected["wrong"]in full)
        marks0=tuple(sum(v[ix]in full for v in sets)for sets,ix in
              ((c.JOBS,0),(c.JOBS,1),(c.DEVICES,0),(c.DEVICES,1)))
        strict=int(data["success"] and max(marks0)==1)
        simultaneous=int(data["success"] and more["short_all"])
        event=dict(seed=i,arm=arm,form=f,j=j,change=d,role_id=expected["j"],item_id=expected["d"],
            **data,**more,other_job=wrong_job,other_item=wrong_item,other_effect=wrong_effect,
            jobs=marks0[0],materials=marks0[1],devices=marks0[2],effects=marks0[3],
            strict=strict,concurrent=simultaneous,coherent=int(strict and simultaneous and more["delayed"]),
            text_hash=r.digest(story),word_hash=r.digest(words),draws=rolls,
            source=row["receipt"])
        key=i,arm,f,j,d
        assert key not in result
        result[key]=event
    return result


def analyse(records):
    edges=[]
    totals=[]
    cells=[]
    by={}
    trials=sorted({k[:3]for k in records})
    for i,arm,f in trials:
        a=[records[i,arm,f,j,d]for j in range(24)for d in range(4)]
        assert len({z["draws"]for z in a})==1
        key=dict(seed=i,arm=arm,form=f)
        for j in range(24):
            q=[records[i,arm,f,j,d]for d in range(4)]
            assert len({(z["role_id"],z["item_id"])for z in q})==4
            summary={k:int(all(z[k]for z in q))for k in FIELDS}
            cells.append(dict(**key,j=j,distinct=len({z["text_hash"]for z in q}),
                variants=len({z["word_hash"]for z in q}),**summary))
            for u,v in itertools.combinations(range(4),2):
                l,t=q[u],q[v]
                same_j=l["role_id"]==t["role_id"]
                same_d=l["item_id"]==t["item_id"]
                tag={1:"work",2:"owner",3:"hold"}[u^v]
                assert same_j==(tag=="hold") and same_d==(tag=="owner")
                out={k:int(l[k]and t[k])for k in FIELDS}
                edges.append(dict(**key,j=j,a=u,b=v,change=tag,
                     same_text=int(l["text_hash"]==t["text_hash"]),**out))
        for tag in PAIRS:
            e=[z for z in edges if z["seed"]==i and z["arm"]==arm and z["form"]==f and z["change"]==tag]
            assert len(e)==48
            counts={k:sum(z[k]for z in e)for k in (*FIELDS,"same_text")}
            entry=dict(**key,change=tag,n=len(e),**counts)
            totals.append(entry)
            by[i,arm,f,tag]=entry
    gates=[]
    compare={(int(z["seed"]),z["form"]):int(z["passed"]) for z in source("comparison")}
    for i,f in sorted({(k[0],k[2])for k in trials}):
        if any((i,k,f) not in trials for k in c.ARMS):continue
        assert len({v["draws"] for (seed,_,form,_,_),v in records.items() if seed==i and form==f})==1
        base,aligned,shuf=c.ARMS
        prev=compare[i,f]
        # Require no additional individual instant or delayed failures versus frozen.
        vector=lambda arm,k:sum(records[i,arm,f,j,d][k]for j in range(24)for d in range(4))
        keep=int(all(vector(aligned,k)>=vector(base,k)for k in ("instant","delayed")))
        groups=[]
        for tag in ("owner","work"):
            b,a,u=[by[i,k,f,tag]["concurrent"]for k in c.ARMS]
            groups.append(int(a>=24 and a>=4+max(b,u)))
        gates.append(dict(seed=i,form=f,original=prev,names=keep,owner=groups[0],work=groups[1],
                          passed=int(prev and keep and all(groups))))
    return cells,edges,totals,gates


def emit():
    assert not sys.flags.optimize
    records=items()
    if not records:return
    groups,edges,totals,gates=analyse(records)
    for k,rows in (("stories",list(records.values())),("groups",groups),("edges",edges),("totals",totals),("gates",gates)):
        for j in range(0,len(rows),760):
            report.output(f"rivermark_{k}_{1+j//760:02d}.csv",rows[j:j+760])
    p=r.board(report.DATA,1)
    if (p/"scores.json").is_file():
        marks=report.read((p/"scores.json").relative_to(report.DATA))
        assert marks["seal"]==SEAL
        order=r.order(p)
        assert len(marks["ratings"])==18
        rows=[]
        for z in marks["ratings"]:
            f,j,d=r.SITES[z["group"]]
            arm=order[z["group"]][z["blind"]]
            note=records[1,arm,f,j,d]
            assert note["text_hash"]==z["story"]
            rows.append(dict(**z,arm=arm,seal=SEAL,j=j,form=f,change=d,
                total=sum(z[n] for n in r.SCALES)))
        report.output("rivermark_reading.csv",rows)
    print("stories",len(records),"edges",len(edges),"sets",len(groups),"gates",gates)


if __name__=="__main__":emit()
