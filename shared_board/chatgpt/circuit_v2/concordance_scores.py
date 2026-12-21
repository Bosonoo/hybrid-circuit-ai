"""CONCORDANCE. Receipt checks, exact correspondence and paired identity transfers."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from concordance import documents,transfer
from scriptorium_cases import lock,audit,PANEL,ROWS,N,PARENTS,COURSES,signature,STEPS


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def take(p):
    return report.read(p.relative_to(report.DATA))


def lessons(h,i,read):
    path=h/f"v2scriptoriumdata{i}"
    c=read(path/"settings.json")
    f=path/"stream.u16"
    assert c["stream"]==digest(f) and c["lock"]==lock() and c["seed"]==i
    assert c["rows"]==list(ROWS) and c["steps"]==STEPS and c["batch"]==16
    alphabet=h/"v2books/edition1/alphabet.json"
    assert digest(alphabet)==c["alphabet"]
    codec=Tokenizer.from_file(str(alphabet))
    data=np.fromfile(f,dtype="<u2").reshape(c["batch"],c["steps"]*c["ticks"]+1)
    groups=[[],[]]
    ends=[0,0]
    for j,row in enumerate(data):
        group=int(j not in ROWS)
        ids=row&4095
        edges=np.flatnonzero(ids<8)
        for a,b in zip(edges,edges[1:]):
            if ids[a]==2:
                # Exclude incomplete turns including any cut by an episode reset.
                if ids[b]!=3:
                    ends[group]+=1
                    continue
                groups[group].append(codec.decode((ids[a+1:b].astype(np.int32)-8).tolist()))
        if len(edges) and ids[edges[-1]]==2:
            ends[group]+=1
    meta=dict(seed=i,settings=digest(path/"settings.json"),stream=c["stream"],
              paired=len(groups[0]),retained=len(groups[1]),skip_paired=ends[0],skip_retained=ends[1])
    return groups,meta


def validate(p,read):
    stamp=p/"settings.json"
    cfg=read(stamp)
    assert cfg["hold"]==lock() and cfg["seed"] in (1,2,3)
    a,i,e,k=[cfg[s] for s in ("actor","seed","engine","course")]
    assert a in PARENTS and k in ("prior",*COURSES) and e in ("graph","cpu","eager")
    assert p.name==f"v2scriptoriumroll{e}{k}{a}{i}"
    tags=dict(actor=a,seed=i,course=k,engine=e)
    sub={}
    proofs={}
    restored=(p/"restart.json").is_file()
    for part in cfg["parts"]:
        rec=p/(part+".json")
        if not rec.exists():
            assert not restored
            continue
        doc=read(rec)
        assert doc["settings"]==digest(stamp) and doc["part"]==part
        src=p/(part+".private")
        assert doc["proof"]==digest(src)
        books=json.loads(src.read_bytes())
        rows,stats=audit(part if part in PANEL else "return",books)
        assert signature(rows)==doc["items"] and stats==doc["score"]
        for d,r in enumerate(doc["replay"]):
            assert digest(p/f"{part}{d}.state")==r["snapshot"]
        proofs[part]=dict(source=digest(rec),matches=[signature(x["witness"]) for x in doc["replay"]])
        sub[part]=books
    if restored:
        assert read(p/"restart.json")==dict(setup=digest(stamp),parts=proofs)
    return dict(**tags,restart=int(restored),settings=digest(stamp)),sub,proofs


def assess_seed(h,i,t,read):
    sources=sorted(h.glob("v2scriptoriumroll*"+str(i)))
    if not sources:
        return
    metadata=[]
    drafts=[]
    for p in sources:
        if not (p/"settings.json").exists():
            continue
        tag,sub,proof=validate(p,read)
        if tag["restart"] and tag["course"]!="prior":
            swapped=transfer(sub)
            t["pairs"].extend(dict(**tag,**row) for row in swapped)
            totals={k:sum(r[k] for r in swapped) for k in swapped[0] if k!="j"}
            t["transfer"].append(dict(**tag,n=N,**totals,passed=int(totals["bilateral"]>=4)))
        for part,books in sub.items():
            for j in range(N):
                group=[]
                for d in (0,1):
                    x=books[d][j]
                    story=x["story"]["text"]
                    group.append((x.get("opening",x["story"])["text"],story))
                    metadata.append(dict(**tag,part=part,j=j,draw=d,proof=proof[part]["source"],
                        book=signature(x),stopped=int(x["story"]["reason"]=="end")))
                drafts.append(group)
    if not drafts:
        return
    groups,meta=lessons(h,i,read)
    t["packs"].append(meta)
    panels=defaultdict(list)
    for record,row in zip(metadata,documents(*groups,drafts),strict=True):
        t["items"].append(dict(**record,**row))
        key=tuple(record[s] for s in ("actor","course","engine","part","restart"))
        panels[key].append(row)
    for (a,k,e,p,ok),r in panels.items():
        assert len(r)==2*N
        summary={}
        for width,name in ((4,"four"),(8,"eight"),(16,"sixteen")):
            summary[name+"_n"]=sum(max(0,x["n"]-width+1) for x in r)
        for name in ("four","eight","sixteen","extensive","covered","paired_open",
                "retained_open","has_first","twin_covered","twin_extensive"):
            summary[name]=sum(x[name] for x in r)
        for name in ("longest","repeats","twin_longest"):
            summary[name]=max(x[name] for x in r)
        t["panels"].append(dict(actor=a,seed=i,course=k,engine=e,part=p,restart=ok,
            starts=len(r),words=sum(x["n"] for x in r),long=sum(x["n"]>=1200 for x in r),**summary))


def evidence(h,read):
    t=defaultdict(list)
    for i in (1,2,3):
        assess_seed(h,i,t,read)
    return t


def emit():
    t=evidence(report.DATA,take)
    for name,items in t.items():
        for j in range(0,len(items),700):
            report.output("concordance_"+name+"_%02d.csv"%(1+j//700),items[j:j+700])
    print("CONCORDANCE",len(t["panels"]),len(t["items"]),len(t["pairs"]))


if __name__=="__main__":
    emit()
