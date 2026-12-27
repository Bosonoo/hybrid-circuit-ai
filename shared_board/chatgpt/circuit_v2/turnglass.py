"""TURNGLASS. Fixed, retrospective contrasts on the two named questions.

python -I -B turnglass.py write
python -I -B turnglass.py test

The 24 base sets are reused. Never add overlapping sources as independent data.
An output code of neither or unfinished counts as zero in the signed sum.
"""
from collections import defaultdict,Counter
from itertools import product
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_swatchbook_public as sw
from test_propername_public import table
import test_redress_public as rd
import report

# A = assignment, O = speaker appears first, Q = ask for speaker.
BITS=list(product((1,-1),repeat=3))
COLUMNS=("lexical","speaker","order","first","name","binding","order_name","all_three")
DIRECTIONS=("always_a","always_b","speaker_only","friend_only","first_only","last_only",
            "right","reversed","mixed","missing")


def basis(a,o,q):
    return (1,a,o,a*o,q,a*q,o*q,a*o*q)


def analyse(y):
    # A complete correct reader has y == A*Q at all eight points.
    assert len(y)==8 and set(y)<={-1,0,1}
    z=[sum(a*b for a,b in zip(y,v))for v in zip(*(basis(*b)for b in BITS))]
    n=sum(k!=0 for k in y)
    assert sum(k*k for k in z)==8*n
    kind="mixed"if n==8 else "missing"
    for i,j in enumerate((0,1,3,5)):
        if abs(z[j])==8:kind=DIRECTIONS[2*i+int(z[j]<0)]
    pairs=[(y[i],y[i+1])for i in range(0,8,2)]
    equal=sum(u==v!=0 for u,v in pairs)
    pair=sum(u==a and v==-a for (u,v),(a,o,q)in zip(pairs,BITS[::2]))
    assert (kind=="right")== (pair==4)
    return kind,n,equal,pair,z


DECK=sw.deck()
def collect():
    # Record public answer indices only, with deduplication cross-checks below.
    arrays=defaultdict(dict)
    scores={}
    def add(tag,j,d,k,val):
        if k not in ("owner","other"):return
        hit=(j,d,k)
        assert hit not in arrays[tag] and val in range(4)
        arrays[tag][hit]=val
    for name in ("swatchbook","calico","calicor"):
        for t in table(name,"outcomes"):
            tag=(name,t["seed"],t["arm"],"original")
            add(tag,t["case"],t["delay"],t["ask"],t["result"])
        for row in table(name,"counts"):
            tag=(name,row["seed"],row["arm"],"original")
            scores[tag]=scores.get(tag,0)+row["names_both"]
    for t in table("redress","items"):
        assert t["native"]==t["sham"]
        for mode in rd.LABELS:
            tag=("redress",t["seed"],t["origin"],mode)
            s=t[mode]
            assert re.fullmatch("x[01]{3}[0123]{5}",s)
            for k,v in zip(("owner","other"),s[5:7]):add(tag,t["case"],t["delay"],k,int(v))
    for row in table("redress","scores"):
        scores["redress",row["seed"],row["origin"],row["arm"]]=row["names_both"]
    assert set(arrays)==set(scores)
    for tag,v in arrays.items():
        name,i,a,m=tag
        assert len(v)==768
        if name=="redress" and m in ("native","sham"):
            original="calico"if a=="parent"else "swatchbook"
            assert v==arrays[original,i,a,"original"]
        if name=="calicor"and a in ("parent","plain"):
            assert v==arrays["calico",i,a,"original"]
    return arrays,scores


def groups(v):
    by=defaultdict(dict)
    for (j,d,k),r in sorted(v.items()):
        row=DECK[j]
        key=(row["set"],row["style"],d)
        a=1-2*row["flip"]
        point=(a,1-2*row["order"],1 if k=="owner"else -1)
        assert point not in by[key]
        # Output 0 in the source is the owner's colour under this assignment.
        by[key][point]=a*(1-2*r)if r<2 else 0
    assert len(by)==96
    return {k:tuple(row[p]for p in BITS)for k,row in by.items()}


def totals(tag,data):
    study,i,origin,mode=tag
    head=dict(study=study,seed=i,origin=origin,mode=mode)
    count=Counter()
    summary=Counter()
    ties={}
    energy=[]
    for full in (0,1):
        s=Counter()
        n=0
        for key,y in data.items():
            kind,known,equal,pair,z=analyse(y)
            if full and known<8:continue
            if not full:
                count[kind]+=1
                summary.update(dict(valid=known,same=equal,both=pair))
                ties[key]=kind
            n+=1
            for label,x in zip(COLUMNS,z):
                s["sum_"+label]+=x
                s["square_"+label]+=x*x
            s["divisor"]+=8*known
        assert sum(s["square_"+k]for k in COLUMNS)==s["divisor"]
        out={k:s[k]for k in ("divisor",*(p+k for p in ("sum_","square_")for k in COLUMNS))}
        energy.append(dict(**head,full=full,groups=n,**out))
    assert sum(count.values())==96 and len(ties)==96
    assert energy[1]["groups"]==96-count["missing"]
    samecolour=lambda k:ties[k]in ("always_a","always_b")
    # Count the *same lexical answer* over two delays AND the two wordings.
    steady=sum(len({v for k,v in ties.items()if k[0]==j})==1 and
               all(samecolour(k)for k in ties if k[0]==j) for j in range(24))
    lexical=count["always_a"]+count["always_b"]
    hits=dict(**head,groups=96,**dict(summary),**{k:count[k]for k in DIRECTIONS},lexical=lexical,
              stable_sets=steady,covered=4*lexical,
              answers=sw.b.digest([list(key)+list(y)for key,y in sorted(data.items())]))
    assert hits["covered"]<=hits["same"]and hits["stable_sets"]*4<=hits["lexical"]
    return hits,energy


def build():
    arrays,scores=collect()
    summary=[]
    energy=[]
    for tag,v in sorted(arrays.items()):
        counts,comp=totals(tag,groups(v))
        assert counts["both"]==scores[tag]
        summary.append(counts)
        energy+=comp
        if tag==("swatchbook",1,"bluelift","original"):assert counts["same"]==306
    return dict(summary=summary,energy=energy)


def verify(t):
    for k,v in t.items():assert v==list(table("turnglass",k)),k
    print("TURNGLASS",len(t["summary"]),"sets of replies including replayed sources")
    for r in t["summary"]:
        if r["study"]=="swatchbook"or (r["study"]=="calico"and r["origin"]=="parent"):
            print(r["seed"],r["origin"],*(r[k]for k in
                  ("same","both","lexical","speaker_only","friend_only","first_only","last_only","mixed","missing")))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:]in (["write"],["test"])
    t=build()
    if sys.argv[1:]==["write"]:
        for k,rows in t.items():report.output(f"turnglass_{k}_001.csv",rows)
    verify(t)
