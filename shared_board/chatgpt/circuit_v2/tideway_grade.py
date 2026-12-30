"""TIDEWAY. Public grader for n-dependent history weights and correct margins."""
import argparse
import csv
import hashlib
from collections import Counter
from fractions import Fraction as F
import itertools as it
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import BASE,table

ROLES="abcdef"
WIDTHS=(6,7,8,9,10,11,12,16,24,48,96,192,384,768,1536)
ARMS=("slots","tied")
J=range(36)


def read(name):
    with (BASE/("pairwire_"+name+"_001.csv")).open("r",encoding="ascii") as h:
        return list(csv.DictReader(h))


def category(first,last):
    # Lexicographic labeling via encounter times and indicator of dual use.
    # An opening site is always label 0. Others in both trades can take
    # the first free labels, then those in the first trade alone.
    labels=sorted(set(first+last)-{0},key=lambda i:(i not in first,i not in last,i))
    remap={0:0,**{v:j+1 for j,v in enumerate(labels)}}
    return tuple(tuple(sorted(remap[i] for i in p)) for p in (first,last))


def make():
    c=list(it.combinations(range(5),2))
    out=[]
    for a,b in sorted(set(category(f,l) for f,l in it.product(c,repeat=2))):
        for r,s in it.product((0,1),repeat=2):
            pieces=list(range(5))
            targets=[0]
            for (i,j),real in ((a,r),(b,s)):
                if real:pieces[i],pieces[j]=pieces[j],pieces[i]
                targets.append(pieces.index(0))
            m=len(set(a+b)-{0})
            count=Counter((j in a,j in b) for j in range(1,m+1))
            divisor=math.prod(math.factorial(v) for v in count.values())
            out.append(dict(j=len(out),a=a[0],b=a[1],c=b[0],d=b[1],real=r,second=s,
                         labels=m,div=divisor,truth="".join(ROLES[z] for z in targets),
                         moved=int(any(targets)),both=r*s,disjoint=int(not set(a)&set(b))))
    assert len(out)==36 and out[19]["truth"]=="aab"
    return out


def copies(t,n):
    q=math.prod(n-j for j in range(1,t["labels"]+1))
    a,b=divmod(q,t["div"])
    assert not b and a>0
    return a


def joins(x):
    # [first,last] with zero as the upper endpoint meaning no finite limit.
    spans=[]
    for a,b in x:
        if spans and a==spans[-1][1]+1:
            spans[-1]=(spans[-1][0],b)
        else:
            spans.append((a,b))
    return spans


def judge(word,actual):
    return "".join("1" if a==b else "0" for a,b in zip(word,actual,strict=True))


def earlier(group,deck):
    # The original wider probe saved a numeric site and the later scans
    # saved character codes. A tie is always a miss.
    data={}
    def add(i,a,j,n,s):
        if a not in ARMS or n<6:return
        q=judge(deck[j]["truth"],s)
        assert q==data.setdefault((i,a,j,n),q)
    if group=="dev":
        for v in read("history"):
            n,j=int(v["sites"]),int(v["case"])
            if n<6:continue
            m=deck[j]
            assert all(int(v[k])==m[k] for k in ("a","b","c","d","real","second"))
            assert int(v["multiplicity"])==copies(m,n)
            s="".join(ROLES[int(v[k])] if 0<=int(v[k])<6 else "x"
                      for k in ("opened","interim","ended"))
            add(int(v["seed"]),v["arm"],j,n,s)
    for v in read("mass_scan" if group=="dev" else "mid_ordinary"):
        for j in J:
            s="".join(v[k][j] for k in ("open","first","second"))
            add(int(v["seed"]),v["arm"],j,int(v["n"]),s)
    return data


def expand(row):
    v=dict(row)
    for k in ("seed","j","low","high","opening","first","last"):
        v[k]=int(v[k])
    assert len(v["right"])==3
    for a,k in zip(v["right"],("opening","first","last"),strict=True):
        # A positive margin may round down to the threshold in the
        # public display units. Strict signs were checked at full precision.
        if a=="1":assert v[k]>=10**6
        elif a=="0":assert v[k]<=10**6
        else:assert a=="u" and v[k]==0
    return v


def pieces(name,plans,old):
    proof=read(name+"cases")
    assert len(proof)==len(plans)*36
    total=sum(int(t["leaves"]) for t in proof)
    data=[expand(u) for k in range(math.ceil(total/5000)) for u in read(name+"part_"+str(k+1))]
    assert len(data)==total
    ranges={}
    seen=set()
    pos=0
    for v in proof:
        key=(int(v["seed"]),v["arm"],int(v["j"]))
        size=int(v["leaves"])
        assert key not in ranges and size and int(v["checks"])==3
        part=ranges[key]=data[pos:pos+size]
        pos+=size
        assert int(v["unknown"])==sum("u" in t["right"] for t in part)
        verify=hashlib.sha256(json.dumps(part,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert verify==v["seal"]
        left=6
        for t in part:
            assert (t["seed"],t["arm"],t["j"])==key and t["low"]==left and left>=6
            assert t["high"]==0 or t["high"]>=left
            left=t["high"]+1
        assert left==1
    assert set(ranges)=={(*p,j) for p in plans for j in J}
    for key,value in old.items():
        *p,n=key
        stored=get(ranges[tuple(p)],n)
        assert all(y=="u" or x==y for x,y in zip(value,stored,strict=True))
        seen.add(key)
    assert len(seen)==len(old)
    return ranges


def get(sections,n):
    if n==0:
        return sections[-1]["right"]
    row,=(t for t in sections if t["low"]<=n and (not t["high"] or n<=t["high"]))
    return row["right"]

def finite(deck,codes,n):
    weights=[copies(t,n) for t in deck]
    total=sum(weights)
    assert total==4*math.comb(n,2)**2
    def full(t):return codes[t["j"]]=="111"
    def unknown(t):
        c=codes[t["j"]]
        return "u" in c and "0" not in c
    def measure(f):
        return sum(w for t,w in zip(deck,weights,strict=True) if f(t))
    m=measure(lambda t:t["moved"])
    z=measure(lambda t:t["moved"]*t["both"])
    assert m==(2*n-1)*(n-1)**2 and z==(n-1)**3
    ok=measure(full)
    partial=measure(unknown)
    moved=measure(lambda t:t["moved"] and full(t))
    real=measure(lambda t:t["moved"] and t["both"] and full(t))
    return dict(n=n,full=sum(full(t) for t in deck),right=ok,total=total,
                active=moved,moves=m,two=real,twobase=z,unclear=partial)


def limit(deck,words):
    # Highest powers of n in the complete sums are 4, 3, 3.
    def measure(predicate):
        return sum((F(1,t["div"]) for t in deck if predicate(t)),F(0))
    assert measure(lambda t:t["labels"]==4)==1
    assert not any(t["moved"] and t["labels"]==4 for t in deck)
    assert measure(lambda t:t["labels"]==3 and t["moved"])==2
    assert measure(lambda t:t["labels"]==3 and t["moved"] and t["both"])==1
    if any("u" in s for s in words):return -1,-1,-1,-1
    whole=lambda t:words[t["j"]]=="111"
    a=measure(lambda t:t["labels"]==4 and whole(t))
    b=measure(lambda t:t["labels"]==3 and t["moved"] and whole(t))/2
    c=measure(lambda t:t["labels"]==3 and t["moved"] and t["both"] and whole(t))
    d=measure(lambda t:t["labels"]==3 and not whole(t)) if a==1 else -1
    assert b<=F(3,4) and c<=F(1,2) and (a<1 or d>=F(1,2))
    return a,b,c,d


def summarize(tag,deck,labels):
    # Merge adjacent subintervals with equal three-bit decision sequences.
    starts=sorted(set(x["low"] for q in labels for x in q))
    stable=[]
    for i,l in enumerate(starts):
        end=starts[i+1]-1 if i+1<len(starts) else 0
        seq=[get(a,l) for a in labels]
        word="".join(seq)
        if stable and stable[-1]["pattern"]==word:
            stable[-1]["high"]=end
        else:
            stable.append(dict(**tag,low=l,high=end,
                     perfect=int(all(z=="111" for z in seq)),wrong=sum("0" in v for v in seq),
                     unknown=sum("u" in v for v in seq),pattern=word))
    spans=joins([(p["low"],p["high"]) for p in stable if p["perfect"]])
    back=0
    past=set()
    for p in stable:
        for j in J:
            word=p["pattern"][j*3:j*3+3]
            if "0" in word:past.add(j)
            if word=="111" and j in past:
                back+=1
                past.remove(j)
    sized=[]
    for n in WIDTHS:
        sized.append(dict(**tag,**finite(deck,[get(q,n) for q in labels],n)))
    a,b,c,d=limit(deck,[get(q,0) for q in labels])
    summary=dict(**tag,cells=len(stable),unclear=sum(p["unknown"] for p in stable),
                 all36=len(spans),first=spans[0][0] if spans else 0,
                 last=spans[-1][1] if spans else 0,restored=back,start=stable[-1]["low"],
                 ordinary=str(a),active=str(b),tworeal=str(c),first_error=str(d),
                 disparity=int(a==1 and 0<=b<1))
    return stable,sized,summary


def grade(group,write=False):
    assert group in ("dev","rep")
    deck=make()
    seeds=range(1,4) if group=="dev" else range(101,113)
    plans=list(it.product(seeds,ARMS))
    name="tide_"+group+"_"
    old=earlier(group,deck)
    data=pieces(name,plans,old)
    all_ranges=[]
    counted=[]
    final=[]
    for i,a in plans:
        parts,table_rows,row=summarize(dict(seed=i,arm=a),deck,[data[i,a,j] for j in J])
        all_ranges+=parts
        counted+=table_rows
        final.append(row)
    table("tide_frame",deck,write)
    table(name+"rates",counted,write)
    table(name+"students",final,write)
    for block in range(0,len(all_ranges),4000):
        table(name+"bands_"+str(1+block//4000), all_ranges[block:block+4000],write)
    for a in ARMS:
        rows=[t for t in final if t["arm"]==a]
        count=sum(t["disparity"] for t in rows)
        print(a,count,"of",len(rows),"gate",int(count>=9) if group=="rep" else -1,
              "unresolved",sum(t["unclear"] for t in rows))
    print("prior three-answer records",len(old))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=("dev","rep"))
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    grade(a.group,a.write)
