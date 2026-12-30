"""Rebuild the tables and numerical plot inputs of the local ranking study."""
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from math import comb,perm
from pathlib import Path
import argparse
import csv
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import keelwire as z
import pivotgain as p
import secondwire_opt as opt
import shoalwire_state as state
import wakewire_tail as tail
from pairwire import BASE as HERE

ARMS=("slots","tied")
LABEL={"slots":"Slots","tied":"Tied"}


def rows(key):
    with (HERE/f"pairwire_{key}_001.csv").open(encoding="ascii")as f:
        return list(csv.DictReader(f))


def line(*x):
    return [str(v)for v in x]


def dec(q):
    q=Q(q)
    return D(q.numerator)/D(q.denominator)


def fix(q,n=3):
    return f"{dec(q):.{n}f}".replace("-","−")


def many(n):
    return f"{int(n):,}"


def wins(k,dates,mode):
    a,b,c=dates
    for center in [None,*dates]:
        if not center:
            t=[(a,),(b,),(c,),tuple(dates)]
        else:
            i,j=[x for x in dates if x!=center]
            t=[(i,),tuple(sorted((i,center))),tuple(sorted((j,center))),(j,)]
        t.extend((v,)for v in range(1,k+1)if v not in dates for _ in range(2))
        indices=z.survive(k,tuple(t),mode)
        assert indices and max(indices)<=3
        yield ", ".join(str(u)for u in sorted(indices))


def analytic(data,fig):
    data["sampleC"]=[]
    for r in rows("second_online"):
        k,q=int(r["t"]),Q(r["q"])
        if (k,q)in [(3,Q(1)),(3,Q(1,2)),(12,Q(1,2)),(12,Q(1)),(24,Q(1,4)),(24,Q(1,2))]:
            data["sampleC"].append(line(k,q,*[fix(r[key],4)for key in ("end","advance","loss","whole")]))
    data["sampleC"].sort(key=lambda v:(int(v[0]),Q(v[1])))
    states={0:"Initial empty",1:"Initial opening",2:"Ordinary site",3:"Untouched opener",
            4:"Touched opener",5:"First endpoint",6:"First, hit again"}
    data["seven"]=[line(i,states[i],state.ABSENT[i],state.MARKED[i],
                       [4,2,5,6,3].index(i)+1 if i>=2 else "–")for i in (0,1,3,6,5,2,4)]
    data["finite3"]=[]
    for r in rows("fix_rates"):
        if r["n"]in ("8","12","64")and r["q"]in ("3/4","1"):
            data["finite3"].append(line(r["n"],r["q"],r["switch"],r["decision"].capitalize(),
                                    *[fix(r[k],6)for k in ("last","all","difference")]))
    data["quickfits"]=[]
    for arm in ARMS:
        student=[x for x in rows("mid_students")if x["arm"]==arm]
        tide=[x for x in rows("tide_rep_students")if x["arm"]==arm]
        assert {v['seed']for v in student}=={v['seed']for v in tide}
        n=[int(x["nstar"])for x in student]
        data["quickfits"].append(line(LABEL[arm],len(n),sum(x["errors6"]=="0"for x in student),
            f"{min(n)}–{max(n)}",sum(int(x["event"])for x in student),sum(int(x["disparity"])for x in tide)))
    data["ninecols"]=[line(r["j"],r["start"],r["others"],r["path"][0],r["path"][1],r["w"])
                        for r in rows("fix_types")if r["t"]=="2"]
    data["fourfront"]=[line(r["key"],r["mask"],*[r["d"+str(i)]for i in range(5)])
                        for r in rows("fix_two")if r["maximal"]=="1"]
    data["profile3"]=[line(r["prefix"].capitalize(),r["order"],r["cuts"],
                        ", ".join(r["d"+str(i)]for i in range(7)),r["orders"])for r in rows("fix_best")]
    data["shapes"]=[line("Repeated edge","Two edges",2,2),
                    line("Three-edge star","One leaf per date",8,0),
                    line("Path","Chosen central edge",8,0),
                    line("Two joins","Two chosen pairs of dates",16,0)]
    data["lowcost"]=[]
    for k in range(2,8):
        def c(e,j):return opt.cost(e,j,k)if not j or j<=k else "–"
        data["lowcost"].append(line(k,c(1,0),c(1,2),c(1,3),c(1,k),
                                     c(2,0),c(2,3),c(2,k)if k>=3 else "–"))
    data["rankorders"]=[
        line(70,"At least three marks including 1","At least three including 2 but excluding 1"),
        line(60,"Double 1j with j different from b","Double 2j with j > 2 and different from b"),
        line(50,"Singleton 1","Singleton 2"),
        line(47,"–","Double 12"),
        line(40,"Singleton b","Singleton b, or 3 if no selection"),
        line(35,"Double ending in b without 1","Double ending in b without 2"),
        line(30,"Other singletons","Other singletons"),
        line(10,"Other nonempty columns","Other nonempty columns"),
        line(0,"Empty","Empty")]
    data["pathorig"]=[]
    for k,S,b,title in ((4,[1,2,3],4,"Both high"),(3,[1,2,3],3,"Last low"),
                         (3,[1,2,3],2,"First low, adjacent"),(4,[1,2,4],2,"First low, gap")):
        for m in (["whole","end"]if b==k else ["whole"]):
            values=list(wins(k,S,(m,1,b)))
            if m=="whole":
                assert values==list(wins(k+1,[i+1 for i in S],(m,2,b+1)))
            data["pathorig"].append(line(title,m.capitalize(),*values))
    data["mixedorig"]=[line(title,*wins(5,[1,2,j],("whole",2,b)))
        for j,b,title in ((3,0,"High, preferred"),(3,4,"High, other"),(4,4,"Low"))]


def stopping(data,fig):
    data["branchsums"]=[]
    for m in (2,12,14,15,24,25,40,41):
        q=Q(1,20)
        x,y=(opt.date_sum(i,m,q)for i in (1,2))
        data["branchsums"].append(line(m,fix(x,5),fix(y,5),fix(y-x,5),1+int(y<x)))
    fig["secondchoice"]=[[int(v["left"]),int(10**9*Q(v["delta"]))]
                           for v in rows("second_policy")if v["q"]=="1/20"and int(v["left"])<=55]
    data["signboxes"]=[]
    for k,test in (("small","Two witnesses"),("middle","Except m = 20"),("upper","No new block")):
        r=[v for v in rows("odds_boxes")if v["test"]==k]
        data["signboxes"].append(line(fix(Q(int(r[0]['a']),10**9)),fix(Q(int(r[-1]['b']),10**9)),len(r),test))
    coeff=[int(v["coefficient"])for v in rows("odds_coeff")]
    data["poly20"]=[line(f"{i}–{i+2}",*[str(k).replace("-","−")for k in coeff[i:i+3]])for i in range(0,21,3)]
    data["crossings"]=[line(r["index"],*[fix(Q(int(r[k]),int(r["denom"])),14)for k in ("low","high")],
                          "Rises"if r["up"]=="1"else "Falls")for r in rows("odds_roots")]
    data["gfinite"]=[line(many(r['b']),many(r['end']),
                         many(r["second"])+"–"+many(r["stop"])if int(r["second"])else "–",
                         many(r["left"])+(" and "+many(r["right"])if r["ties"]!="0"else ""),
                         fix(Q(int(r["floor12"]),10**12),6))
                     for r in rows("pivotgain_chances")if r["b"]in ("4","13","20","50","100","400","1000","4096")]
    fig["gainpeak"]=[]
    for i in range(121):
        x=Q(i,20)
        a=min(p.v.BOUND,x)
        y=[16*dec(p.mass(a,2,u)+(x-a)*p.mass(a,1,u))*(-dec(x)).exp()for u in (False,True)]
        assert y[0]<=y[1]and (y[1]-y[0])<D("1e-12")
        fig["gainpeak"].append([i,round((y[0]+y[1])*5*10**8)])
    fig["lattice"]=[]
    for t in [*range(512,1024,32),*range(1024,2048,64),*range(2048,4097,128)]:
        x=(D(t)/2).ln()/D(2).ln()
        h=(t//2).bit_length()-1
        app=8*(h+1)+dec(Q(8*t,2**(h+1)))-28
        true=dec(tail.finite(t,Q(1,2)))
        fg=8*x-12
        fig["lattice"].append([t,round((x-8)*10**7),round((app-fg)*10**7),round((true-fg)*10**7)])
    data["drift"]=[]
    for r in rows("keel_rates"):
        if r["g"]in ("16","32")and r["law"]in ("terminal","complete","drift","one","three"):
            l,u=(int(r[i])for i in ("lo12","upper12"))
            name={"terminal":"Terminal","complete":"Leader 1","drift":"Drift","one":"Unit","three":"Triple"}[r["law"]]
            data["drift"].append(line(r["g"],name,many(r["rank"]),
                fix(Q(l//10**6,10**6),6),fix(Q(-((-u)//10**6),10**6),6),r["limit"].replace("-","−")))
    total,no,all_dates,last=state.fade(False)
    data["fadecontrol"]=[line("Opening unmarked",many(no),0,0),line("Opening marked",many(total-no),many(last),many(all_dates)),
                         line("Total",many(total),many(last),many(all_dates))]


def empirical(data,fig):
    frame=rows("tide_frame")
    assert len(frame)==36
    data["trades"]=[]
    alphabet="ABCDE"
    for j in range(0,36,4):
        u=frame[j+3]
        a,b,c,d=[alphabet[int(u[k])] for k in "abcd"]
        for h in range(4):
            t=frame[j+h]
            assert (int(t["j"]),int(t["real"]),int(t["second"]))==(j+h,h//2,h%2)
            assert all(t[k]==u[k] for k in ["a","b","c","d","labels","div"])
        data["trades"].append(line(j,a+b,c+d,u["labels"],u["div"],
                                   *(frame[j+k]["truth"].upper() for k in range(4))))
    for n in (6,14,96,1536):
        multiplicity=lambda u:perm(n-1,int(u["labels"]))//int(u["div"])
        assert sum(multiplicity(t)for t in frame)==(n*(n-1))**2
        assert sum(multiplicity(t)*int(t["moved"])for t in frame)==(2*n-1)*(n-1)**2
        assert sum(multiplicity(t)*int(t["moved"])*int(t["both"])for t in frame)==(n-1)**3

    short=rows("mid_students")
    with (HERE/"flystitch_panels_001.csv").open(encoding="ascii")as f:
        older={(int(t["seed"]),t["arm"]):(t["answers"],t["complete"],t["unbroken"])
              for t in csv.DictReader(f)if t["arm"] in ARMS and t["mode"]=="linked"and t["length"]=="96"}
    allfits={**older,**{(int(t["seed"]),t["arm"]):(t["correct"],t["complete"],t["continual"])for t in short}}
    assert len(allfits)==30
    data["endpoints"]=[line(i,*allfits[i,"slots"],*allfits[i,"tied"])for i in sorted(set(i for i,a in allfits))]
    data["firstcase"]=[]
    for t in rows("mass_scan_grade"):
        i,a=t["seed"],t["arm"]
        tagged=lambda r:r["seed"]==i and r["arm"]==a
        u=next(r for r in rows("mass_timing")if tagged(r)and r["n"]==t["break19"])
        v=next(r for r in rows("mass_timing")if tagged(r)and r["n"]=="12")
        data["firstcase"].append(line(i,LABEL[a],t["at_six"],u["n"],u["before"],
                                     u["alone5"],u["perfect"],v["before"],v["alone5"]))
    data["devcover"]=[]
    complete=rows("tide_dev_additional")[0]
    for t in rows("tide_dev_students"):
        a,i=t["arm"],t["seed"]
        if t["unclear"]!="0":
            assert (i,a)==("2","tied")== (complete["seed"],complete["arm"])
            t=complete
        data["devcover"].append(line(i,LABEL[a],t["last"] if t["first"]=="6"else "–",t["start"],
             t["ordinary"],t["active"],t["tworeal"],t["first_error"] if t["ordinary"]=="1"else "–"))
    fresh=rows("tide_rep_students")
    for a in ARMS:
        d=[]
        for t in fresh:
            if t["arm"]!=a:continue
            i=t["seed"]
            s=next(v for v in short if v["seed"]==i and v["arm"]==a)
            assert t["unclear"]=="0"and t["all36"]=="1"and t["first"]=="6"
            assert int(t["last"])+1==int(s["nstar"])
            d.append(line(i,s["nstar"],t["cells"],t["restored"],t["start"],t["ordinary"],
                          t["active"],t["tworeal"],t["first_error"] if t["ordinary"]=="1"else "–"))
        data["limits"+a]=d

    groups=Counter()
    ways=Counter()
    for t in rows("tide_rep_bands_1"):
        if t["high"]!="0":continue
        s=next(u for u in fresh if u["seed"]==t["seed"] and u["arm"]==t["arm"])
        right=lambda j:int(t["pattern"][3*j:3*j+3]=="111")
        ordinary="".join(str(right(j))for j in range(32,36))
        mobile="".join(str(right(j))for j in (14,21,15,23))
        assert Q(s["ordinary"])==Q(ordinary.count("1"),4)
        assert Q(s["active"])==Q(mobile.count("1"),4)
        assert Q(s["tworeal"])==Q(mobile[2:].count("1"),2)
        groups[ordinary,mobile,s["arm"]]+=1
        ways[ordinary,mobile]+=1
    data["signatures"]=[line(a,b,Q(a.count("1"),4),Q(b.count("1"),4),
                               *(groups[a,b,c] for c in ARMS))for a,b in sorted(ways)]
    d=rows("tide_rep_rates")
    nvals=sorted({int(q["n"])for q in d})
    fig["tiderates"]=[]
    for n in nvals:
        v=[q for q in d if int(q["n"])==n]
        assert len(v)==24 and all(q["unclear"]=="0" for q in v)
        values=[]
        for a in ARMS:
            for u,k in (("full",None),("right","total"),("active","moves")):
                mean=sum(Q(int(t[u]),int(t[k]) if k else 36) for t in v if t["arm"]==a)/12
                values.append(round(mean*10**8))
        fig["tiderates"].append([n,*values])

    t=rows("mid_timing")
    data["timing"]=[]
    for j in range(12):
        v=[next(z for z in t if z["arm"]==a and int(z["tick"])==j)for a in ARMS]
        data["timing"].append(line(j,*[s[k]for s in v for k in ("through","event","weak","clean")]))
    for a in ARMS:
        d=[]
        for r in short:
            if r["arm"]!=a:continue
            t=next(q for q in rows("mid_effects")if q["arm"]==a and q["seed"]==r["seed"]
                   and q["first"]=="1" and q["tick"]=="5")
            assert t["event"]==r["event"]
            d.append(line(r["seed"],r["nstar"],t["path"].upper(),t["repaired"],t["spoiled"],
                          t["back"].upper(),t["event"],r["bad12"],r["repairs12"],r["losses12"]))
        data["timed"+a]=d


def sensitivity(data,series):
    a=rows("weigh_means")
    starts=rows("weigh_starts")
    units=rows("weigh_changes")
    curves=rows("weigh_curve")
    timing=rows("weigh_steps")
    nms={"first":"First","twelve":"12","fourteen":"14"}
    assert len(starts)==72 and len(units)==216 and len(timing)==2592
    def pp(x):return fix(100*Q(x),3)
    def batch(row,key):return sum(int(z[key])for z in row)
    def pick(t,arm,s):return [z for z in t if z["arm"]==arm and z["size"]==s]
    cells=("types","label","moved","both")
    d=[]
    for cohort in ARMS:
        for which in nms:
            for t in sorted(pick(a,cohort,which),key=lambda z:z["band"]):
                b=int(t["band"])
                if b and which!="first":continue
                d.append(line(LABEL[cohort],nms[which],"All"if not b else str(b),
                    t["win"],t["loss"],*(pp(t[k])for k in cells)))
    data["reversals"]=d
    seq=[]
    for i in range(201,237):
        r=[str(i)]
        for arm in ARMS:
            t=next(z for z in starts if z["arm"]==arm and int(z["seed"])==i)
            u=next(z for z in pick(units,arm,"first")if int(z["seed"])==i)
            assert u["n"]==(t["nstar"]if int(t["nstar"])else "24")
            r+=line(t["nstar"]if int(t["nstar"])else "–",t["bad6"],
                    str(u["before"])+" / "+str(u["after"]),fix(100*Q(u["moved"]),2),
                    t["complete"])
        seq.append(r)
    data["cohort1"]=seq[:18]
    data["cohort2"]=seq[18:]
    d=[]
    for t in range(12):
        cells=[]
        for arm in ARMS:
            part=[v for v in timing if v["arm"]==arm and int(v["tick"])==t]
            assert len(part)==108
            for s in nms:
                u=pick(part,arm,s)
                cells.extend([batch(u,"event"),batch(u,"repaired")-batch(u,"spoiled")])
        d.append(line(t,*cells))
    data["newticks"]=d
    series["dosage"]=[]
    for j in range(9):
        cells=[]
        for arm in ARMS:
            for s in nms:
                u=[r for r in pick(curves,arm,s)if int(r["j"])==j]
                assert len(u)==36
                cells.append(batch(u,"clean"))
        series["dosage"].append([j,*cells])
    d=[]
    for arm in ARMS:
        for s in nms:
            t=pick(units,arm,s)
            u=[z for z in t if int(z["before"])]
            sig=[str(z["joint"])+str(z["opener"])+str(z["rest"]) for z in u]
            d.append(line(LABEL[arm],nms[s],len(u),*(sig.count(f"{k:03b}")for k in range(8))))
    data["pieceeffects"]=d
    d=[]
    for arm in ARMS:
        for s in nms:
            t=pick(units,arm,s)
            u=[z for z in t if int(z["before"])]
            rescued=[z for z in u if int(z["rescued"])]
            d.append(line(LABEL[arm],nms[s],len(u),batch(t,"joint"),batch(t,"any_inner"),
                          len(rescued),*(sum((int(z["interior"])>>k)&1 for z in rescued)
                                         for k in range(7))))
    data["rescues"]=d
    c=rows("tilt_signs")
    d=[]
    for arm in ARMS:
        for s in nms:
            for b in (["0","1","2","3"]if s=="first"else ["0"]):
                keep=[t for t in pick(c,arm,s)if t["block"]==b and t["study"]=="new"]
                assert len(keep)==3
                def sign(r):
                    if r["positive"]=="1":return "+"
                    if r["negative"]=="1":return "−"
                    if r["shape"]=="zero":return "0"
                    if int(r["roots"]):return "Root"
                    if int(r["order_one"]):return "End"
                    raise ValueError(r)
                u,v,m=[next(t for t in keep if t["law"]==k)for k in ("types","label","moved")]
                d.append(line(LABEL[arm],nms[s],b if b!="0" else "All",*(sign(t)for t in (u,v,m)),
                              m["degree"],m["order_zero"],pp(m["one"])))
    data["oddssign"]=d
    results=rows("gap_totals")
    d=[]
    for group,vals in [("First",("early",)),("Second",("1","2","3"))]:
        for arm in ARMS:
            for name,label in [("base","Size"),("switch","Tick"),("levels","Strength")]:
                u=[r for r in results if r["arm"]==arm and r["group"]==name and r["sample"]in vals]
                if name=="levels"and group=="First":
                    assert not u
                    continue
                assert len(u)==len(vals)
                d.append(line(group,LABEL[arm],label,many(batch(u,"programs")),
                              many(batch(u,"decisions")),many(batch(u,"ties")),
                              many(min(int(t["min_slack"])for t in u)),max(int(t["max_spread"])for t in u)))
    data["proofcheck"]=d


def assemble():
    data={}
    series={}
    analytic(data,series)
    stopping(data,series)
    empirical(data,fig=series)
    sensitivity(data,series)
    return data,series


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
