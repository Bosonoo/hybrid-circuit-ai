"""Reconcile TIDEWAY partitions. Use only the published tables."""
import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tideway_grade as g


def groups(name,keys,anchors):
    proofs=g.read(name+"cases")
    count=sum(int(r["leaves"]) for r in proofs)
    records=[g.expand(q) for k in range((count+4999)//5000)
             for q in g.read(name+"part_"+str(k+1))]
    assert count==len(records)
    result={}
    where=0
    for r in proofs:
        k=int(r["seed"]),r["arm"],int(r["j"])
        assert k not in result and 0<int(r["probes"])<=16000
        stop=where+int(r["leaves"])
        block=result[k]=records[where:stop]
        where=stop
        unknown=sum("u" in q["right"] for q in block)
        assert unknown==int(r["unknown"])
        assert 0<=int(r["checks"])<=anchors and (unknown or int(r["checks"])==anchors)
        assert block and block[0]["low"]==6 and block[-1]["high"]==0
        for j,t in enumerate(block):
            assert (t["seed"],t["arm"],t["j"])==k
            if j+1<len(block):
                assert t["low"]<=t["high"]==block[j+1]["low"]-1
        raw=json.dumps(block,separators=(",",":"),sort_keys=True).encode()
        assert sha256(raw).hexdigest()==r["seal"]
    assert set(result)==keys
    return result


def combine(k,*walks):
    # Compare on the common refinement rather than requiring the same
    # search tree. Every gap is retained. Adjacent equal words can merge.
    cuts=[[row["low"] for row in q] for q in walks]
    left=sorted(set().union(*cuts))
    result=[]
    for i,x in enumerate(left):
        hi=left[i+1]-1 if i+1<len(left) else 0
        words=[]
        for segment,ranges in zip(cuts,walks,strict=True):
            j=bisect_right(segment,x)-1
            assert j>=0
            row=ranges[j]
            assert row["low"]<=x and (row["high"]==0 or x<=row["high"])
            words.append(row["right"])
        answer=""
        for vals in zip(*words,strict=True):
            known=set(vals)-{"u"}
            if len(known)>1:
                raise ValueError((k,x,words))
            answer+=next(iter(known),"u")
        if result and result[-1]["right"]==answer:
            result[-1]["high"]=hi
        else:
            result.append(dict(seed=k[0],arm=k[1],j=k[2],low=x,high=hi,right=answer))
    return result


def run(group,write):
    deck=g.make()
    seeds=range(1,4) if group=="dev" else range(101,113)
    plans=[(i,a) for i in seeds for a in g.ARMS]
    name="tide_"+group+"_"
    prev=g.earlier(group,deck)
    spans=g.pieces(name,plans,prev)
    targets={k for k,v in spans.items() if any("u" in row["right"] for row in v)}
    if not targets:
        print(len(spans),"complete. No auxiliary tables required.")
        return
    reverse=groups(name+"mirror_",targets,3)
    extra=groups(name+"slope_",targets,8)
    updates=[]
    for k in sorted(targets):
        spans[k]=parts=combine(k,spans[k],reverse[k],extra[k])
        updates+=parts
    for (*where,n),pattern in prev.items():
        word=g.get(spans[tuple(where)],n)
        assert all(b=="u" or b==a for a,b in zip(pattern,word,strict=True))
    # The next summaries are supplementary, even if they cover all widths.
    result=[]
    for i,a in sorted({k[:2] for k in targets}):
        bands,rates,t=g.summarize(dict(seed=i,arm=a),deck,[spans[i,a,j] for j in g.J])
        result.append(t)
    g.table(name+"merged",updates,write)
    g.table(name+"additional",result,write)
    print(len(targets),"followed up",len(updates),"intervals",
          sum("u" in r["right"] for r in updates),"unresolved")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Require assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("dev","rep"))
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    run(args.group,args.write)
