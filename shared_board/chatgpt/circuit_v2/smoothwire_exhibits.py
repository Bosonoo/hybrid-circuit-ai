"""SMOOTHWIRE. Recompute manuscript tables, analytic figures and paired comparisons."""
import argparse
import csv
from decimal import Decimal as D,localcontext
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import json
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinwire_grade as grade
from pairwire import BASE as HERE

MODE=("slots","tied")
LABEL={"slots":"Slots","tied":"Tied"}
ORDERS=(1,2,3,4)
W=(6,6,8,10)
POPS=(12,24,48,96,192,384,768,1536)


def rows(name):
    with (HERE/f"pairwire_{name}_001.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def f(x):
    return format(int(x),",")


def vline(*x):
    return [str(a) for a in x]


def sign(x):
    return "−" if int(x)<0 else "+" if int(x)>0 else "0"


def rat(q):
    return str(q).replace("-","−")


def supp(v):
    return str(v).translate(str.maketrans("0123456789-","⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))


def exponent(x,places=2):
    if not x:return "0"
    a,b=format(x,f".{places}E").split("E")
    return a.replace("-","−")+"×10"+supp(int(b))


def theory():
    data={}
    data["exponents"]=[vline(name,*[op(j) for j in range(9)]) for name,op in
           (("Smooth rank",lambda k:k//2),("Smooth sign",lambda k:(k+1)//2),
            ("Lipschitz rank",lambda k:int(k>=2)),("Lipschitz sign",lambda k:int(k>=1)))]
    records=[]
    token="A"
    events=("AB","BC")
    for a,b in events:
        token=b if token==a else a if token==b else token
    for a in ("A","B","C","Other"):
        records.append(vline(a,int(a=="A"),*[int(a in p) for p in events],
                             "1" if a!="Other" else "n − 3",int(a==token)))
    data["records"]=records
    data["raynumbers"]=[[f(row[k]) for k in ("d","worlds","raw","marked","moments","coefficient")]
                          for row in rows("smooth_degree") if int(row["d"]) in (1,2,3,4,6,8)]
    data["affinewords"]=[]
    for z in (0,1):
        records=[]
        pairs=((0,2),(1,3),(2+z,4),(3-z,5))
        for i in range(2,6):
            records.append("".join(str(int(i in p)) for p in pairs))
        data["affinewords"].append(vline(z,*records,"C if the opening is "+str(z)))
    data["markpairs"]=[]
    for b in (0,1):
        for a in (0,1):
            emission=b*(1-a)+Q(1,4)*a*(1-b)
            label={Q(0):"0",Q(1):"a",Q(1,4):"pa / 4"}[emission]
            adjust="Keep first sign score" if b==0 else "Subtract xa" if a==0 else "Add pxa / 4"
            data["markpairs"].append(vline("Yes" if a else "No","Yes" if b else "No",label,adjust))
    data["localwork"]=[]
    names="ABC"
    for U,V in (("AB","BC"),("BC","AB"),("AB","AB"),("BC","BC")):
        initial=[1,-1,-1]
        first=[initial[names.index(U[1-U.index(a)])] if a in U else z for a,z in zip(names,initial)]
        total=sum(z*(Q(1,4) if a in U else 1) for z,a in zip(initial,names) if (a in U)!=(a in V))
        end=[Q(total-(-Q(1,4) if a in U else 1)*z,2) if a in V else Q(y)
             for a,z,y in zip(names,initial,first)]
        # The prior sign used by a site outside V in (26) is the
        # unhalved S_i.
        winner=names[end.index(max(end))]
        show=lambda seq:", ".join(map(rat,seq))
        data["localwork"].append(vline(U,V,show(first),rat(total),show(end),winner))
    data["histcounts"]=[]
    for row in rows("smooth_scale"):
        k,n=int(row["k"]),int(row["n"])
        assert int(row["placements"])==n*comb(n,2)**k
        values=[Q(int(row[c+"_min"]),int(row[c+"_scale"])) for c in ("sign","rank")]
        for c,u in zip(("sign","rank"),values):
            assert int(row[c+"_power"])==(k+int(c=="sign"))//2
            p=Q(1,8**(2**(k//2)-1))
            assert u==(p if c=="sign" else 2*p if not k%2 else p*p if k>1 else Q(1,2))
        display=lambda a:f(a.numerator)+(" / "+f(a.denominator) if a.denominator>1 else "")
        data["histcounts"].append([f(row[key]) for key in ("k","types","records","n","placements")]
                                  +[display(a) for a in values])
    data["derivex"]=[]
    for row in rows("ink_identity"):
        r=int(row["r"])
        assert Q(int(row["c_num"]),int(row["c_den"]))==Q((-1)**r*3,2**(8*r-1))
        data["derivex"].append([f(row[k]) for k in ("r","terms","degree","points","histories")]
                                +[("−" if r%2 else "")+"3 / 2"+supp(8*r-1)])
    bits=[[],[]]
    for t in range(1,9):
        r=t//2
        p=3*(2**r-1)
        bits[0].append(6*((t+1)//2)+p)
        bits[1].append(1 if t==1 else 6*r+(2*p if t%2 else p-1))
    return data,{"tradebits":bits}


def read(group,key):
    return grade.read(group,key)


def gather(group):
    seeds=tuple(range(1,4) if group=="dev" else range(101,113))
    out={}
    for cold,pre in ((0,""),(1,"cold_")):
        charts=grade.index(read(group,pre+"contrast"),"seed arm r k")
        nums=grade.index(read(group,pre+"width"),"seed arm r n")
        motions=grade.index(read(group,"cold_finite") if cold else
                            [x for r in ORDERS for x in read(group,"finite_"+str(r))],
                            "seed arm r n j")
        for i in seeds:
            for a in MODE:
                for r in ORDERS:
                    B=charts[i,a,r,-1]
                    C=charts[i,a,r,r]
                    for n in grade.widths(r,cold):
                        panel=nums[i,a,r,n]
                        integer=lambda key:int(panel[key])
                        for k,condition in (("pair","pair"),("through","through"),("final","final")):
                            assert integer(k)==sum(int(motions[i,a,r,n,j][condition]) for j in range(2**r))
                        out[cold,i,a,r,n]=dict(b=int(B["sign"]),c=int(C["sign"]),
                            B=D(B["decimal"]),C=D(C["decimal"]),
                            pair=integer("pair"),final=integer("final"),ok=integer("through"),
                            full=int(integer("through")==2**r),estimate=D(panel["mean"]),
                            ref=D(panel["reference"]),positions=tuple(int(motions[i,a,r,n,j]["through"])
                                                                     for j in range(2**r)))
    return out,seeds


def results(group):
    x,seeds=gather(group)
    scores=[]
    good=[]
    counts=[]
    totals=[]
    effect=[]
    examples=[]
    opp=[]
    shared=[]
    for i in seeds:
        for a in MODE:
            def get(h,n=0):
                return [x[h,i,a,r,n or W[r-1]] for r in ORDERS]
            def sig(v,k):
                return "".join(sign(w[k]) for w in v)
            def nw(n):
                return sum(row["ok"] for row in get(0,n))
            trained=get(0)
            c=get(1)
            scores.append(vline(i,LABEL[a],sig(c,"c"),sig(trained,"c"),sig(trained,"b"),
                                "".join(str(v["full"]) for v in trained),nw(0),nw(12),nw(1536)))
            assert all(not q["ok"] and q["b"] and q["c"] for q in c)
            if group=="rep":
                for r in ORDERS:
                    b=x[1,i,a,r,W[r-1]]
                    q=x[0,i,a,r,W[r-1]]
                    shared.append([a,i,r,format(abs(b["C"]).log10(),".8f"),
                                   format(abs(q["C"]).log10(),".8f"),q["c"],q["ok"],b["c"]])
    for a in MODE:
        model=LABEL[a]
        for r in ORDERS:
            init=[x[1,i,a,r,W[r-1]] for i in seeds]
            z=[x[0,i,a,r,W[r-1]] for i in seeds]
            def p(v,entry):return sum(t[entry]>0 for t in v)
            def m(v,k):return exponent(statistics.median(abs(t[k]) for t in v))
            def d(c,f):return sum(v["c"]==c and w["c"]==f for v,w in zip(init,z))
            effect.append(vline(model,r,p(init,"c"),p(z,"c"),d(-1,1),d(1,-1),
                                m(init,"C"),m(z,"C"),m(z,"B")))
            def sumq(v,k):return sum(t[k] for t in v)
            good.append(vline(model,r,len(z)*2**r,sumq(init,"pair"),sumq(init,"final"),
                              sumq(z,"pair"),sumq(z,"final"),sumq(z,"ok"),sumq(z,"full")))
            levels=[n for n in grade.widths(r,0)]
            if group=="rep":
                for n in levels:
                    panel=[x[0,i,a,r,n] for i in seeds]
                    estimates=[z["estimate"] for z in panel]
                    vals=[z["ref"] for z in panel]
                    examples.append([a,r,n,sumq(panel,"ok"),sumq(panel,"full"),
                                     sum(v>0 for v in vals),sum(v>0 for v in estimates)])
        for tag,n in (("I",0),("F",0),("F",12),("F",1536)):
            candidates=[x[int(tag=="I"),i,a,r,n or W[r-1]] for i in seeds for r in ORDERS]
            totals.append(vline(model,tag,"Matched" if not n else f(n),
                          *[sum(t[k] for t in candidates) for k in ("pair","final","ok","full")]))
        for n in (0,12,1536):
            t=[(x[1,i,a,r,n or W[r-1]],x[0,i,a,r,n or W[r-1]]) for i in seeds for r in ORDERS]
            def changes(k,left,right):return sum(q[k]==left and z[k]==right for q,z in t)
            def dif(k):return sum(abs(q[k])<abs(z[k]) for q,z in t)
            both=sum(z["c"]>0 and z["full"] for q,z in t)
            wrong=sum(z["c"]<0 and z["full"] for q,z in t)
            opp.append(vline(model,"Matched" if not n else f(n),dif("C"),changes("full",0,1),
                             changes("full",1,0),both,wrong,sum(z["c"]>0 for q,z in t)-both))
    for word,index in ((1,"I"),(0,"F")):
        raw=read(group,"precision")
        for a in MODE:
            part=[t for t in raw if int(t["cold"])==word and t["arm"]==a]
            counts.append(vline(LABEL[a],index,len(part),*[sum(int(t[k]) for t in part)
                            for k in ("under","percent","buried","opposite")]))
    return {"starts":scores,"credit":good,"scale":effect,"errors":counts,
            "totals":totals,"opp":opp,"visits":examples,"scatter":shared}



def paired_examples():
    from collections import Counter
    rows=read("rep","finite_4")
    stories=[]
    stamps=[]
    for arm,i in (("slots",109),("tied",107)):
        def w(n):
            return {int(x["j"]):x for x in rows if x["seed"]==str(i)
                    and x["arm"]==arm and int(x["n"])==n}
        p,q=w(10),w(12)
        assert set(p)==set(q)==set(range(16))
        assert all(p[j]["truth"]==q[j]["truth"]==p[j]["top"] for j in p)
        assert all(q[j]["truth"][:7]==q[j]["top"][:7] for j in p)
        assert all(z["top"][-2:]=="ij" for z in q.values())
        assert Counter(z["truth"][-2:] for z in q.values())==Counter(ii=8,gj=4,hj=4)
        stamps.append([z["top"] for z in q.values()])
        for j in (0,1):
            raw=D(q[j]["reference"])
            assert p[j]["truth"] in ("acceeggii","bbddffhhj")
            first=next(s for s,(a,b) in enumerate(zip(q[j]["truth"],q[j]["top"],strict=True)) if a!=b)
            conv=lambda line:" ".join(str(ord(c)-97) for c in line)
            stories.append(vline(LABEL[arm],i,j,conv(q[j]["truth"]),conv(q[j]["top"]),first,
                                 format(raw,".6f").replace("-","−")))
    assert stamps[0]==stamps[1]
    return stories


def at_end():
    out=[]
    for tag,group in (("Dev","dev"),("Rep","rep")):
        data,seeds=gather(group)
        for a in MODE:
            for r in ORDERS:
                raw=read(group,"finite_"+str(r))
                for n in (0,12,1536):
                    size=n or W[r-1]
                    for i in seeds:
                        k=data[0,i,a,r,size]
                        zs=[t for t in raw if t["arm"]==a and t["seed"]==str(i) and t["n"]==str(size)]
                        gaps=[Q(t["reference"])*(-1)**int(t["j"]).bit_count() for t in zs]
                        if n==1536:
                            assert min(gaps)*max(gaps)>0
                            assert min(map(abs,gaps))>Q(1,10**6)
                            if gaps[0]*k["b"]<0:
                                out.append(vline(tag,LABEL[a],i,r,format(k["B"],".8f").replace("-","−"),
                                    *[format(D(x.numerator)/D(x.denominator),".8f").replace("-","−")
                                      for x in (min(gaps),max(gaps))]))
    return out


def bands():
    from turnwire_digest import audit
    status=audit()
    out=[]
    for t in rows("turnjet_ranges"):
        arm=t["arm"]
        examples=[x for k,x in sorted(status.items()) if k[1]==arm]
        assert len(examples)==len(t["word"])
        out.append(vline(LABEL[arm],t["seed"],f(t["start"]),f(t["end"]) if int(t["end"]) else "∞",
                         t["word"],t["close"],t["success"],sum(int(h[-1])for h in examples)))
    return out


def assemble():
    tables,series=theory()
    A=results("dev")
    B=results("rep")
    tables["devscores"]=A["starts"]
    tables["repscores"]=B["starts"]
    tables["credit"]=B["credit"]
    tables["coefscale"]=B["scale"]
    tables["opposed"]=B["opp"]
    tables["bygrid"]=[[code,*x] for code,z in (("Dev",A),("Rep",B)) for x in z["totals"]]
    tables["lasttwo"]=paired_examples()
    tables["reversal"]=at_end()
    tables["bands"]=bands()
    tables["precision"]=[[code,*x] for code,z in (("Dev",A),("Rep",B)) for x in z["errors"]]
    series["orders"]=B["scatter"]
    series["wins"]=B["visits"]
    series["turncounts"]=[[int(t[0]=="Tied"),int(t[2].replace(",","")),
                            int(t[3].replace(",","")) if t[3]!="∞" else 0,
                            int(t[6]),int(t[7]),len(t[4])] for t in tables["bands"]]
    for group in ("dev","rep"):
        fades=rows("fade_"+group+"_summary")
        for v in fades:assert int(v["decided"])==int(v["cases"])
        if group=="rep":
            def pack(v):
                q=Q(int(v["median2"]),2)
                return vline(v["minimum"],str(float(q)).removesuffix(".0"),v["maximum"])
            cases=[]
            for arm in MODE:
                for r in ORDERS:
                    actual=[z for z in fades if z["arm"]==arm and int(z["r"])==r]
                    assert [v["cold"] for v in actual]==["0","1"]
                    fit,before=actual
                    cases.append(vline(LABEL[arm],r,*pack(before),*pack(fit),fit["compared"]))
            tables["popcert"]=cases
    return tables,series


def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    with localcontext() as ctx:
        ctx.prec=78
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
