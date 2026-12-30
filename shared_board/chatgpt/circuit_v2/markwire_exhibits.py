"""Recompute tables and numeric figure sources for the noisy exchange study.

Use only the standard library and verified result CSVs. This is an
independent reduction, not the verifier for the decision trees.
"""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent / "metrics"


def read(tag):
    with (HERE / f"pairwire_{tag}_001.csv").open(encoding="ascii") as f:
        return [{k:int(v) if k not in ("digest","tree") and v.lstrip("-").isdigit() else v
                 for k,v in row.items()} for row in csv.DictReader(f)]


def line(*args):
    return [str(x) for x in args]


def total(rows,k):
    return sum(v[k] for v in rows)


def aggregate(tag,keys,join):
    data=read(tag)
    result=[]
    for label,spec in keys:
        sample=[r for r in data if spec(r)]
        assert sample
        result.append(line(label,len(sample),*(f"{total(sample,k):,}" for k in join.split())))
    assert sum(int(r[1]) for r in result)==len(data)
    assert all(sum(int(spec(r)) for _,spec in keys)==1 for r in data)
    return result


def root(k,m):
    value=1<<k
    lo=1
    hi=value+1
    while hi>lo+1:
        z=(hi+lo)//2
        if z**m<=value:
            lo=z
        else:
            hi=z
    assert lo**m<=value<hi**m
    return lo


def verdict(k,m):
    p=root(k,m)
    return "No" if p==1 else "Yes" if k%m==0 or p>=7 or p in (3,5) else "Open"


def laws(t,f):
    levels=read("mark_levels")
    for r in levels:
        k,m=r["t"]-1,r["m"]
        p=root(k,m)
        assert r["clique"]==(1<<k)+1
        assert r["L"]==r["varying_upper_den"]==p
        assert r["exact_den"]==2*p and r["noisy_zero_den"]==6*p+1
        assert r["noisy_half_den"]==4*p+1
    assert len({(w["t"],w["m"])for w in levels})==120
    t["gridcost"]=[line(k,k+1,f"{(1<<k)+1:,}",*(root(k,m) for m in (1,2,3,4,5,6)))
                   for k in range(12)]
    f["gridregion"]=[[verdict(k,m)for m in range(1,15)]for k in range(29)]
    f["costcurve"]=[[str(F(1,2*root(k,m))) for k in range(13)] for m in (1,2,3,6)]
    t["bounds"]=[]
    for k,m in [(0,1),(1,1),(3,2),(4,2),(5,3),(5,2),(7,3),(8,3),
                (7,2),(10,3),(31,11)]:
        p=root(k,m)
        t["bounds"].append(line(k,m,p,F(1,2*p),F(1,p),verdict(k,m),
                                F(1,6*p+1),F(1,4*p+1)))
    t["orbit"]=[line(r["t"],f'{r["worlds"]:,}',f'{r["sites"]:,}')
                for r in read("mark_base")]
    t["strict"]=[]
    for tag,summary in [("mark_prefix","Silent"),("mark_color","Multiple"),("mark_idle","Idle"),
                        ("grid_strict","Vector"),("grid_edge","Divisible")]:
        table=read(tag)
        t["strict"].append(line(summary,len(table),max(r["t"]for r in table),
                f'{total(table,dict(mark_idle="arrangements",grid_edge="worlds",grid_strict="worlds").get(tag,"histories")):,}',
                f'{total(table,"scores"):,}'))
    t["packing"]=[]
    for tag,key,label in [("mark_pairs","allpairs","Distinct record pairs"),
                          ("mark_pairs","adjacent","Scalar neighbors"),
                          ("mark_pairs","digit","Digit endpoints"),
                          ("mark_twins","contrasts","Repeated alphabet"),
                          ("grid_mix","pairs","Mixed alphabet")]:
        tab=[r for r in read(tag) if r[key]]
        t["packing"].append(line(label,len(tab),max(r["t"]for r in tab),f"{total(tab,key):,}"))
    t["ridgetest"]=[]
    for r in read("ridge_book"):
        k,m,p=r["k"],r["m"],r["P"]
        assert p==root(k,m) and r["ordinary"]==1<<k
        a=[v for v in read("ridge_scores") if (v["k"],v["m"])==(k,m)]
        assert sorted(v["variable"] for v in a)==[0,1]
        t["ridgetest"].append(line(k,m,p,f'{r["ordinary"]:,}',f'{r["book"]:,}',
                        *(f"{total(a,j):,}" for j in ("worlds","receipts","scores"))))
    g=read("ridge_gaps")
    assert total(g,"cases")==18522
    s=read("ridge_space")
    assert total(s,"spacings")==36144 and total(s,"tents")==74592


def regimes(t,f):
    nms={"half":"Half","near":"Near","small":"Near","past":"Excess",
         "beyond":"Excess","closed":"Limit","clean":"Clean"}
    for name,keys in [("crest","histories entries singles partners scores equal"),
                      ("crown","histories gaps unanimous partners scores equal"),
                      ("verge","runs scores equal")]:
        col="mode" if name=="verge" else "regime"
        tests=[(label,lambda r,condition=label:nms[r[col]]==condition)
               for label in ("Clean","Half","Near","Limit","Excess")]
        t[name+"test"]=aggregate(name+"_scores",tests,keys)
    t["ternary"]=[]
    for r in read("crown_books"):
        k,m=r["k"],r["m"]
        c=(1<<(k-m))+1
        assert root(k,m)==5 and c==r["prefixes"]<=3**m
        assert r["left"]+r["middle"]+r["right"]==c*m
        t["ternary"].append(line(k,m,k-m,f"{c:,}",f"{3**m:,}",
                                 *(f"{r[z]:,}" for z in ("left","middle","right"))))
    for r in read("verge_pairs"):
        x=F(1,r["n"])
        b=min(F(1,2),r["K"]*x)/(1+r["p"])
        v={"near":F(1,10**35),"half":F(1,2),"closed":F(0),"past":-b/2}[r["mode"]]
        assert F(r["gap_numerator"],r["gap_denominator"])==x*(v+b)
    def scores(n):
        x=F(1,n)
        t=x/9
        return [x*(s+t)/2 for s in (F(1,2),x,F(0),-t/2)]
    t["crossover"]=[line(n,*scores(n))for n in (8,16,32,64,128,256)]
    f["rate"]=[[str(b)for b in scores(1<<e)]for e in range(3,16)]
    t["a3proof"]=[]
    for state in range(9):
        subset=[v for v in read("plane_cases") if v["setting"]==state]
        r=subset[0]
        assert len({(v["a"],v["b"],v["c"],v["holder"])for v in subset})==1
        assert r["a"]+r["b"]+r["c"]>=0
        t["a3proof"].append(line(*(r[j]for j in ("a","b","c","holder")),
                                len(subset),total(subset,"tight")))
    p=read("plane_converse")
    assert total(p,"distinct")==174251 and total(p,"copies")==1022
    t["a3full"]=[line(r["extra"] if r["extra"]<1000 else "10²⁷",r["worlds"],
                      r["runs"],f'{r["scores"]:,}',r["equalities"])for r in read("plane_full")]


def multiple(t,f):
    def charge(q,s):
        if not s:
            return 2*q-1
        if q==3 and s==2:
            return 3
        if q==4 and s>=2:
            return 7-s
        if q==5 and s>=3:
            return 7
        return 2*q-2

    def positive(q,s):
        return (q,s) not in ((3,2),(4,3),(5,3),(5,4))

    cells=read("two_book")
    assert {(v["q"],v["s"]) for v in cells}=={(q,s)for q in range(2,19)for s in range(q)}
    assert len(cells)==170
    for r in cells:
        q,s=r["q"],r["s"]
        assert r["P"]==charge(q,s)
        assert r["records"]==2*q-r["merged"]<=r["P"]+1
        assert r["closed"]==positive(q,s)
    t["expense"]=[line(q,*[str(charge(q,s))+("" if positive(q,s)else "*")
                             if s<q else "–" for s in range(8)])
                  for q in range(2,9)]
    f["twocharge"]=[[q,q,charge(q,q-1),int(positive(q,q-1))]for q in range(2,19)]
    t["finitetree"]=[]
    allnodes=read("two_proofs")
    for q in range(5,14):
        for kind in (("ordinary","square") if q==5 else ("ordinary",)):
            a=[r for r in allnodes if r["q"]==q and r["kind"]==kind]
            assert len(a)==q*q//4
            assert {v["bound"]for v in a}=={(7 if kind=="ordinary" and q==5 else 2*q-2)}
            t["finitetree"].append(line(q,kind.capitalize(),a[0]["bound"],len(a),
                               *(f"{total(a,key):,}"for key in ("nodes","leaves")),max(v["depth"]for v in a)))
    assert sum(int(v[3])for v in t["finitetree"])==len(allnodes)
    t["twoaudit"]=aggregate("two_book",[(lab,lambda v,a=lo,b=hi:a<=v["q"]<=b)
                 for lab,lo,hi in [("2–4",2,4),("5",5,5),("6–9",6,9),("10–13",10,13),
                                   ("14–18",14,18)]],"uses unused identical witnessed")
    t["twotrial"]=aggregate("two_trials",[
        (f"{label} {q}",lambda r,u=q,v=mode:r["q"]==u and r["mode"]==v)
        for label,mode,sizes in (("All","full",range(2,6)),("Pad","large",(2,3,4,5,6,9)))
        for q in sizes],"histories trials symbols signs")


def examples(t,f):
    # Heterogeneous digits and omitted levels. A few small exact tables
    # can be inspected directly, independently of the full replay.
    tags=[0,2,3]
    t["missing"]=[]
    for u,v in ((a,b)for a in range(3)for b in range(a,3)):
        n=tags[u]+tags[v]
        l=3+min(set(range(3))-{u,v})
        e=F(1,12)
        result=[d+e*(d if d<l else d-5) for d in range(6)if d!=l]
        assert all(b-a>=1+e for a,b in zip(result,result[1:]))
        t["missing"].append(line(u,v,n,l,*result))
    assert sorted(int(z[2])for z in t["missing"])==[0,2,3,4,5,6]
    t["threebit"]=[]
    for letter,cls,lo,hi in zip(
            [(1,0,0),(1,0,1),(1,1,0),(0,0,0),(0,1,0),(0,1,1),(1,1,1),(0,0,1)],
            ["Lower"]*4+["Upper"]*4,[1,2,3,0,6,5,4,7],[1,2,3,0,10,9,8,11]):
        r=letter[0]+2*letter[1]
        code=(0,1,4,2)[r]
        t["threebit"].append(line("".join(map(str,letter)),r,code,cls,lo,hi))
    t["ambiguities"]=[]
    labels={"00":0,"10":1,"01":4,"11":2,"S":7}
    groups={}
    for i,a in enumerate(labels):
        for b in list(labels)[i:]:
            if a==b=="S":continue
            groups.setdefault(labels[a]+labels[b],[]).append(a+" + "+b)
    for n,pairs in sorted(groups.items()):
        t["ambiguities"].append(line(n,pairs[0],pairs[1] if len(pairs)>1 else "–"))
    assert sorted(k for k,v in groups.items()if len(v)>1)==[2,4,8]
    t["edgeshift"]=[]
    p=4
    x=F(1,8)
    b=x/(p+1)
    for d in range(5):
        f1=d*(1-b) if d<p else p
        f2=d*(1+b) if d<p else "–"
        t["edgeshift"].append(line(d,f1,f2,
                    F(f1,p),F(f2,p) if d<p else "–"))
    t["planesettings"]=[]
    for i in range(9):
        sample=[r for r in read("plane_cases")if r["setting"]==i]
        first=sample[0]
        a,b,c=(first[k]for k in ("a","b","c"))
        j=c-a*b
        h=first["holder"]
        ns=[(1-a)*(1-b),j,2-a-j,0,2-(1-a)*b-j]
        m=sum(ns)
        if h==0:
            r=[F(0),F(-1,2),F(-3,2)][j]
            d=[0,int(j>=1),int(j==2),int(j==2),0]
        elif h==4:
            r=F(3,2)
            d=[0,-1,-1,-1,0]
        else:
            r=F(-1,2)
            d=[0,0,0,0,0]
            d[h]=-1
            d[h+1]=1
        beta=-r/(16*m)
        for q in sample:
            assert q["offset32"]==2*(r+d[q["receiver"]]+d[q["partner"]])
        t["planesettings"].append(line(a,b,c,h,m,r,d[1],d[2],d[3],beta))
    b=F(1,20)
    f["quads"]=[[str(j),str(F(j,1)+b*j if j<2 else F(j,1)+b*(j-4))]for j in range(5)]


def assemble():
    tables={}
    figures={}
    laws(tables,figures)
    regimes(tables,figures)
    multiple(tables,figures)
    examples(tables,figures)
    return tables,figures


def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    data,series=assemble()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        need={name:f["data"] for name,f in figs.items() if "heads" in f}
        assert data.keys()==need.keys()
        for key,t in need.items():assert data[key]==t,key
        for k,v in series.items():assert v==figs[k]["series"],k
        print(len(data),"tables",len(series),"numeric figures match")
    else:
        print(json.dumps([data,series]))


if __name__=="__main__":main()
