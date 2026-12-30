"""MASSWIRE. Public recounts of decisions, phase perturbations and interval coverage."""
from pathlib import Path
import argparse
from collections import defaultdict
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import BASE,table
import csv

ABC = "abcdefx"
FULL = 4095
NAMES = ("open","first","second")
R = range(4096)
WORLD = 19


def path(q, j):
    return "".join(q[k][j] for k in NAMES)


def read(k):
    with (BASE/f"pairwire_{k}_001.csv").open(encoding="ascii",newline="") as f:
        return [{name:(int(s) if s.lstrip("-").isnumeric() else s)
                 for name,s in r.items()} for r in csv.DictReader(f)]


def top(cases, q):
    assert len(q)==36
    return sum((u==v)<<j for j,(u,v) in enumerate(zip(cases,q)))


def masks(choices, truth):
    # Case bits track complete history, separately from final success.
    ok, final, provisional = [],[],[]
    for k in R:
        y = [x["open"][k%16]+x["first"][k%256]+x["second"][k] for x in choices]
        ok.append(top(truth,y))
        final.append(top([t[2] for t in truth], [t[2] for t in y]))
        provisional.append(top([t[1] for t in truth], [t[1] for t in y]))
    return ok,final,provisional


def bits(x):
    return (x>>WORLD)&1


def stats(tag,k,old,new,final,early):
    return dict(**tag,mask=k,opening=k&15,first=(k>>4)&15,second=(k>>8)&15,
                joint=new.bit_count(),ending=final.bit_count(),
                repairs=(new & ~old).bit_count(),spoils=(old & ~new).bit_count(),
                full19=bits(new),first19=bits(early),final19=bits(final))


def minimal(tag,q,active):
    # active=True means changes from the wide baseline to 6 (repair).
    dist = [(m if active else FULL^m) for m in R if bits(q[m])==int(active)]
    if not dist:
        return []
    least = min(map(int.bit_count, dist))
    out = []
    for change in sorted(d for d in dist if d.bit_count()==least):
        k, b = (change,0) if active else (FULL^change,FULL)
        out.append(dict(**tag,repair=int(active),count=least,edits=change,mask=k,
                        total=q[k].bit_count(),won=(q[k]&~q[b]).bit_count(),
                        lost=(q[b]&~q[k]).bit_count()))
    return out


def time_test(key,trial,truth,s,out):
    i,a,n = key
    tag = dict(seed=i,arm=a,n=n)
    assert len(trial)==36 and set(trial)==set(range(36))
    q = [trial[k] for k in range(36)]
    for j,t in enumerate(q):
        for name,length in zip(NAMES,(16,256,4096)):
            tape=t[name]
            assert len(tape)==length and set(tape)<=set(ABC)
            for k,which in ((0,n),(-1,6)):
                assert tape[k]==s[which][name][j]
    ok,last,early=masks(q,truth)
    for x in range(8):
        k=sum(15<<(4*r) for r in range(3) if x & (1<<r))
        out["periods"].append(stats(tag,k,ok[0],ok[k],last[k],early[k]))
    for j in range(12):
        bit = 1<<j
        pairs = [(k,k|bit) for k in R if k&bit==0]
        add = [(ok[l]&~ok[k]) for k,l in pairs]
        loss = [(ok[k]&~ok[l]) for k,l in pairs]
        out["ticks"].append(dict(**tag,tick=j,
            alone=bits(ok[bit]),without=bits(ok[FULL^bit]),
            joint=ok[bit].bit_count(),won=(ok[bit]&~ok[0]).bit_count(),
            lost=(ok[0]&~ok[bit]).bit_count(),total=len(pairs)*36,
            repairs=sum(x.bit_count() for x in add),spoils=sum(x.bit_count() for x in loss),
            plus19=sum(map(bits,add)),minus19=sum(map(bits,loss))))
    edits = minimal(tag,ok,True)
    reverse = minimal(tag,ok,False)
    out["edits"].extend(edits+reverse)
    out["timing"].append(dict(**tag,before=ok[0].bit_count(),after=ok[FULL].bit_count(),
        before19=bits(ok[0]),after19=bits(ok[FULL]),count=sum(map(bits,ok)),
        ending=sum(map(bits,last)),opening_first=bits(ok[255]),later=bits(ok[3840]),
        last_only=bits(last[3840]),smallest=edits[0]["count"] if edits else -1,
        number=len(edits),ruin=reverse[0]["count"] if reverse else -1,
        reverse=len(reverse),best=max(v.bit_count() for v in ok),
        perfect=sum(x.bit_count()==36 for x in ok),
        only5=bits(ok[32]),except5=bits(ok[FULL^32]),
        alone5=ok[32].bit_count(),lost5=(ok[0]&~ok[32]).bit_count()))


def buckets(prefix):
    corpus=defaultdict(list)
    for row in read(prefix):
        corpus[row["seed"],row["arm"]].append(row)
    return corpus


def grade(with_bound=True):
    scan=buckets("mass_scan")
    raw=buckets("history")
    old=buckets("decision")
    full={}
    for i in range(1,4):
        for k,v in buckets("mass_gates_"+str(i)).items():
            assert k[0]==i and k not in full
            full[k]=v
    assert len(scan)==6 and set(scan)==set(old)==set(full)==set(raw)
    tables=defaultdict(list)
    for key,suite in sorted(scan.items()):
        i,a=key
        tag=dict(seed=i,arm=a)
        s={u["n"]:u for u in suite}
        bases={(q["sites"],q["case"]):q for q in raw[key] if q["sites"]>=6}
        assert sorted(s)==[*range(6,65),96] and len(suite)==len(s)
        for (n,j), r in bases.items():
            assert path(s[n],j)=="".join(ABC[r[x]]for x in ("opened","interim","ended"))
        truth=["a"+ABC[bases[6,j]["first"]]+ABC[bases[6,j]["final"]] for j in range(36)]
        assert truth[WORLD]=="aab"
        old_label=old[key][0]
        bits6=top(truth,[path(s[6],j) for j in range(36)])
        earliest=k19=-1
        solo=0
        before=None
        for n in sorted(s):
            r=s[n]
            cur=top(truth,[path(r,j) for j in range(36)])
            name=path(r,WORLD)
            if n>6 and cur.bit_count()<36 and earliest==-1:
                earliest=n
                solo=int((cur^(2**36-1))==1<<WORLD)
            if name!=truth[WORLD] and k19==-1:
                k19=n
            if n==6 or before!=name:
                tables["turns"].append(dict(**tag,n=n,answer=name,gap=r["margin19"]))
            before=name
        historical=int(old_label["original_96"]==128)
        tables["scan_grade"].append(dict(**tag,old=historical,
            at_six=bits6.bit_count(),first_bad=earliest,unique19=solo,break19=k19,
            initial=path(s[6],WORLD),twelve=path(s[12],WORLD),endpoint=path(s[96],WORLD)))
        groups=defaultdict(dict)
        for record in full[key]:
            j=record["case"]
            assert j not in groups[record["n"]]
            groups[record["n"]][j]=record
        assert sorted(groups)==sorted({12}|({k19} if 6<k19<=64 else set()))
        for n in sorted(groups):
            time_test((i,a,n),groups[n],truth,s,tables)
    if with_bound:
        intervals(scan,tables)
    return tables


def intervals(scan,tables):
    proofs=buckets("mass_proof")
    allrows=defaultdict(list)
    for j in range(1,100):
        name="mass_bounds_"+str(j)
        if not (BASE/f"pairwire_{name}_001.csv").exists():
            break
        for key,cells in buckets(name).items():
            allrows[key].extend(cells)
    assert set(allrows)==set(proofs)==set(scan)
    for (i,a),r in sorted(allrows.items()):
        proof,=proofs[i,a]
        assert proof["proof"]==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        seen={x["n"]:path(x,WORLD) for x in scan[i,a]}
        nxt=6
        assert r[-1]["high"]==0 and r[-1]["kind"]=="range"
        assert len(r)==proof["point_cells"]+proof["leaves"]
        assert proof["unresolved"]==sum("u" in x["answer"] for x in r)
        prev=None
        for v in r:
            u=v["answer"]
            low,high=v["low"],v["high"]
            if v["kind"]=="point":
                assert low==high and low in seen
                assert "u" in u or u==seen[low]
                if low==96:
                    continue
            else:
                assert v["kind"]=="range" and low>=65
                if low<=96 and (high==0 or high>=96):
                    assert "u" in u or u==seen[96]
            assert low==nxt
            nxt=high+1
            if "u" not in u:
                assert min(v[k] for k in ("open_gap","first_gap","last_gap"))>=10000
            if prev!=u:
                tables["theorem"].append(dict(seed=i,arm=a,start=low,end=high,answer=u))
            else:
                tables["theorem"][-1]["end"]=high
            prev=u
        assert nxt==1


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    data=grade()
    for tag,items in data.items():
        table("mass_"+tag,items,a.write)
    for r in data["scan_grade"]+data["timing"]:
        print(r)
