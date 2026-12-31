"""FOURCORNERS. Verify displayed results from public aggregate records.

Requires only standard Python. To reproduce every assignment or regenerate
the decision strings use the larger checks in FOURCORNERS_CHECKS.md.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import json
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourcorners_cases as c
import fourcorners_train as tr
import factortable_layout as io

UNIT=2**149


def read(name):
    return io.load("fourcorners_"+name)


def key(r):
    return (int(r["table"]),int(r["seed"]),int(r["decay"]),r["split"])


def show(t,s):
    return "GHI"[c.TABLES.index(t)]+str(1+c.STARTS.index(s))


def take(r,labels):
    return [int(r[x]) for x in labels.split()]


def gates(t,s,condition,raw,blocks,full):
    ids = [x for x in raw if x[:2]==(t,s) and
           (full or x[3].removesuffix("_reverse") in c.parent.principal_masks())]
    active=t,s,1,"physical"
    main,rr=raw[active],blocks[active+(condition,)]
    controls=[x for x in ids if x!=active]
    cols="F W B" if condition=="paired" else "Fs Ws Bs"
    f,w,b=take(main,cols)
    g,u,v=take(rr,"F4 W4 B4")
    m=max(int(raw[x][cols.split()[-1]]) for x in controls)
    n=max(int(blocks[x+(condition,)]["B4"]) for x in controls)
    return [len(controls),f,w,b,m,f-m,g,u,v,n,g-n]


def read_tables():
    tr.freeze()
    masks=c.principal_masks()
    rows=list(read("bounds"))
    raw={key(r):r for r in rows}
    assert len(rows)==len(raw)==396
    rows=list(read("quads"))
    blocks={(*key(r),r["mode"]):r for r in rows}
    assert len(rows)==len(blocks)==1188
    rows=list(read("gates"))
    groups={(int(r["table"]),int(r["seed"]),r["mode"],int(r["controls"])):r for r in rows}
    assert len(rows)==len(groups)==36
    pattern=defaultdict(Counter)
    for r in read("patterns"):
        g=(*key(r),r["mode"])
        v,j,n=take(r,"pattern complete matches")
        assert v.bit_count()==j and 0<=v<64 and n>0 and v not in pattern[g]
        pattern[g][v]=n
    assert pattern.keys()==blocks.keys()
    totals={}
    for k,r in blocks.items():
        values=pattern[k]
        assert sum(values.values())==totals.setdefault(k[0],sum(values.values()))
        fixed=sum(1<<j for j in range(6) if all(v&(1<<j) for v in values))
        n=[p.bit_count() for p in values]
        assert r["fixed"]=="f"+"".join(str(fixed>>j&1) for j in range(6))
        assert take(r,"F4 W4 B4")==[fixed.bit_count(),min(n),max(n)]
    summary=defaultdict(lambda:[25,-1,115,-1,0])
    for r in read("hist"):
        g=(*key(r),r["mode"])
        x,y,n=take(r,"X Y matches")
        u=summary[g]
        u[:]=[min(u[0],x), max(u[1],x), min(u[2],y), max(u[3],y),u[4]+n]
    assert len(summary)==792
    for k,(w,b,lo,hi,n) in summary.items():
        a=raw[k[:4]]
        cols="W B" if k[-1]=="paired" else "Ws Bs"
        assert take(a,cols)==[w,b] and n==totals[k[0]] and 0<=lo<=hi<=int(a["upper_y"])
    return raw,blocks,groups,pattern,summary,totals


def margin_sets():
    meta={}
    for r in read("gap_radii"):
        k=tuple(take(r,"table seed"))
        assert k not in meta
        a,b,z=take(r,"A B C")
        assert a<=b<=z
        assert take(r,"RA RB RC")==[max(0,x-int(io.GAP*UNIT)) for x in (a,b,z)]
        meta[k]=r
    assert len(meta)==9
    steps=defaultdict(dict)
    for r in read("gap_contrast"):
        k=(*take(r,"table seed"),r["arm"])
        i,x=take(r,"block contrast")
        assert 0<=i<6 and i not in steps[k]
        steps[k][i]=x
    assert len(steps)==18
    costs={}
    for r in read("gap_loss"):
        k=(*take(r,"table seed"),r["arm"])
        assert len(steps[k])==6 and sum(steps[k].values())==int(r["change"])
        delta=int(r["change"])/(300*UNIT)
        assert abs(float(r["loss_R"])-float(r["loss_L"])-delta)<1.e-10
        costs[k]=delta
    assert costs.keys()==steps.keys()
    return meta,steps,costs


def order_counts(output,pattern,totals,summary):
    banks={t:{} for t in c.TABLES}
    for r in io.load("sameorder_weights"):
        t,e,f,n=take(r,"table row_donor col_donor weight")
        assert (e,f) not in banks[t] and 0<=n<=totals[t]
        banks[t][e,f]=n
    for t,b in banks.items():
        edges=[p[:2]for p in c.full(t)[300:415]]
        pairs=sorted({(i,j) for u in c.BLOCKS[t] for i,j in c.sites(u)})
        assert len(pairs)==24
        assert sorted(b)==[(x,y)for x,(i,_) in enumerate(edges) for y,(_,j) in enumerate(edges)
                           if (i,j) in pairs]
        for i,j in pairs:
            assert sum(w for (x,y),w in b.items()
                       if edges[x][0]==i and edges[y][1]==j)==totals[t]
        output["vgeometry"].append([show(t,c.STARTS[0])[0],totals[t],len(b),
                    sum(w>0 for w in b.values()),sum(w==0 for w in b.values())])
    def ident(r):
        return (*key(r),r["mode"])
    raw=defaultdict(dict)
    gross=Counter()
    for r in read("hist"):
        gross[ident(r)]+=int(r["X"])*int(r["matches"])
    for r in io.load("sameorder_orders"):
        k,j=ident(r),int(r["block"])
        n,m,T,L,S,D=take(r,"vertices arcs T L S excess")
        assert sorted(r["order"][1:])==[chr(97+h) for h in range(n)]
        assert L==sum(x for i,x in pattern[k].items() if i&(1<<j))
        assert 0<=L<=S and S-L==D and 4*S<=T<=3*totals[k[0]]+L
        assert 0<=j<6 and j not in raw[k] and m<=n*n//4
        raw[k][j]=[T,L,S,D]
    results={}
    for r in io.load("sameorder_costs"):
        k=ident(r)
        assert k in summary and k not in results and len(raw[k])==6
        T,L,S,D,empty,extra=take(r,"T L S excess zero extra")
        assert T==gross[k] and int(r["matches"])==totals[k[0]]
        assert [T,L,S,D]==list(map(sum,zip(*raw[k].values())))
        assert empty==sum(y==0 and z>0 for _,y,z,_ in raw[k].values())
        assert extra==sum(x[3]>0 for x in raw[k].values()) and int(r["met"])==int(D>0)
        results[k]=[T,L,S,D,empty,extra]
    assert results.keys()==summary.keys()==raw.keys() and len(results)==792
    relevant=list(io.load("sameorder_panels"))
    assert len(relevant)==len({ident(r) for r in relevant})==18
    def ordering(r):
        return (c.TABLES.index(int(r["table"])),c.STARTS.index(int(r["seed"])))
    for r in sorted(relevant,key=ordering):
        k=ident(r)
        t,s,d,h,mode=k
        assert (d,h)==(1,"physical")
        T,L,S,D,empty,extra=results[k]
        N=totals[t]
        assert [T,L,S,D,empty,extra]==take(r,"T L S excess zero extra")
        other=[v[2] for u,v in results.items() if u[:2]==k[:2] and u[-1]==mode and u!=k]
        assert len(other)==43
        m=max(other)
        assert take(r,"other ties equal delta")==[m,other.count(m),other.count(S),S-m]
        g=show(t,s)
        end="s" if mode=="strict" else ""
        output["vorder"+end].append([g,N,T,L,S,D,m,other.count(m),empty,extra])
        output["vaverage"+end].append([g,*["%.4f"%(n/N)for n in (T,L,S,D)],
            *["%.4f"%(100*n/(24*N)) for n in (T,L,S,D)],
            "%.4f"%(100*S/T) if T else "NA"])
        for j in range(6):
            output["vlocal"+end].append([g,j+1,*raw[k][j]])


def partial_tables(output):
    totals=defaultdict(dict)
    for r in io.load("sameorder_partial_orders"):
        t,s,block=take(r,"table seed block")
        v=(show(t,s),r["mode"])
        T,L,S,U,R,E=take(r,"T L S U R E")
        assert 4*L+U==T and L+R+E==S and 0<=4*R<=U and 0<=E<=2*L
        assert 0<=block<6 and block not in totals[v]
        totals[v][block]=[T,L,S,U,R,E]
    assert len(totals)==18
    summary={}
    for r in io.load("sameorder_partial_costs"):
        t,s=take(r,"table seed")
        v=show(t,s),r["mode"]
        assert v not in summary and len(totals[v])==6
        cts=take(r,"T L S U R E")
        assert cts==list(map(sum,zip(*totals[v].values())))
        a,b=take(r,"positive mixed")
        assert [a,b]==[sum(row[j]>0 for row in totals[v].values()) for j in (4,5)]
        summary[v]=[*cts,a,b]
    assert summary.keys()==totals.keys()
    for end,mode in [("","paired"),("s","strict")]:
        for name,n,t,l,s,*_ in output["vorder"+end]:
            k=name,mode
            arr=summary[k]
            assert arr[:3]==[t,l,s]
            output["vpartial"+end].append([name,*arr,"%.4f"%(100*arr[4]/(24*n))])
            for line in output["vlocal"+end]:
                if line[0]==name:
                    _,i,T,L,S,D=line
                    assert totals[k][i-1][:3]==[T,L,S]
                    line.extend(totals[k][i-1][3:])

def arithmetic():
    """Tables derived before any neural outputs. No third-party packages."""
    from contextlib import redirect_stdout
    from io import StringIO
    import sameorder_density as density
    import sameorder_bound as bound
    with redirect_stdout(StringIO()):
        freq,_=bound.check()
    rows=density.run()
    limits=[]
    for d in range(2,7):
        ratio,alpha,pair=density.limiting(d)
        limits.append([str(d),str(alpha),str(pair),str(ratio)])
    data=[]
    for d,e,n,patterns,gap,top,ratio in rows:
        data.append([str(d)+" × "+str(e),n,patterns,gap,top,ratio])
    seeds=[]
    for j,(t,s) in enumerate(zip(c.TABLES,c.STARTS,strict=True)):
        assert t==c.seed("table",j) and s==c.seed("start",j)
        seeds.append(["GHI"[j],t,c.seed("block",j),c.seed("label",j),j+1,s])
    return dict(vseeds=seeds,vbincount=[["Graphs",*[freq[i] for i in range(4)],sum(freq.values())]],
                vlimits=limits,vdense=data)


def build():
    raw,blocks,groups,pattern,summary,totals=read_tables()
    meta,steps,costs=margin_sets()
    output=defaultdict(list,arithmetic())
    ordered=[(on,mask+direction) for on in (1,0) for mask in c.principal_masks()
             for direction in ("","_reverse")]
    for t in c.TABLES:
        name=show(t,c.STARTS[0])[0]
        full=c.full(t)
        idx,a,b,ids=c.assignment(t)
        for i,(q,p) in enumerate(zip(c.BLOCKS[t],ids,strict=True),1):
            output["vbuild"].append([name+str(i),*q,*(full[j][2] for j in p)])
        for s in c.STARTS:
            goal=show(t,s)
            k=t,s,1,"physical"
            main=raw[k]
            pair=(*k,"paired")
            strict=(*k,"strict")
            eligible=(*k,"eligible")
            joint=blocks[pair]
            for mode in ("paired","strict"):
                for n in (35,43):
                    a=groups[t,s,mode,n]
                    x=gates(t,s,mode,raw,blocks,n==43)
                    assert x==take(a,"controls F1 W1 B1 C1 D1 F4 W4 B4 C4 D4")
                    assert int(a["met"])==int(x[5]>0 and x[7]>=1 and a["practice"]=="1")
                    if mode=="paired" and n==35:
                        output["vmain"].append([goal,*x[1:6],*x[6:]])
                    if mode=="strict" and n==35:
                        output["vstrict"].append([goal,*take(main,"never_copy sometimes_copy always_copy"),
                            *take(blocks[eligible],"F4 W4 B4"),*x[1:3],x[4],*x[6:8],x[9]])
            output["vcontrol"].append([goal,*take(groups[t,s,"paired",35],"C1 C4"),
                *take(groups[t,s,"paired",43],"C1 C4"),
                *take(groups[t,s,"strict",35],"C1 C4"),
                *take(groups[t,s,"strict",43],"C1 C4")])
            output["vchoices"].append([goal,*[int(raw[t,s,d,h]["B"]) for d,h in ordered],
                                          *[int(blocks[t,s,d,h,"paired"]["B4"]) for d,h in ordered]])
            part=summary[pair]
            output["vintact"].append([goal,*take(main,"common X0 left_y right_y Y0"),
                                   *part[2:4],int(main["upper_y"])])
            flags=pattern[pair]
            bins=[sum(n for p,n in flags.items() if p.bit_count()==i) for i in range(7)]
            rates=[sum(n for p,n in flags.items() if p&(1<<i)) for i in range(6)]
            assert sum(bins)==totals[t] and sum(i*z for i,z in enumerate(bins))==sum(rates)
            output["vdist"].append([goal,totals[t],*bins])
            output["vfixed"].append([goal,totals[t],*rates])
            for mode in ("paired","strict","eligible"):
                for p,n in sorted(pattern[*k,mode].items()):
                    output["vpattern"].append([goal,mode,p,n])
            margin=meta[t,s]
            assert int(margin["total"])==totals[t]
            assert [z>0 for z in take(margin,"RA RB RC")]==[z>0 for z in take(joint,"F4 W4 B4")]
            x=take(margin,"A B C")
            y=take(margin,"RA RB RC")
            output["vgap"].append([goal,*["%.5f"%(v/UNIT) for v in x],
                                        *["%.5f"%(v/(2*UNIT)) for v in y]])
            output["vexact"].append([goal,*[str(z)for z in x+y]])
            for arm in ("left","right"):
                v=t,s,arm
                output["vcontrast"].append([goal+arm[0].upper(),
                    *["%.2f"%(steps[v][j]/UNIT)for j in range(6)],"%.5f"%costs[v]])
        for mode in ("paired","strict","eligible"):
            sets=[blocks[t,z,1,"physical",mode]["fixed"][1:] for z in c.STARTS]
            across=[j+1 for j,x in enumerate(zip(*sets,strict=True)) if all(v=="1" for v in x)]
            output["vacross"].append([name,mode,*sets,",".join(map(str,across)) or "none"])
    times=list(read("times"))
    assert len(times)==36 and len({(r["table"],r["seed"],r["arm"]) for r in times})==36
    output["vtime"]=[["Four corners",*["%.2f"%math.fsum(float(r[k]) for r in times)
                               for k in ("fit_s","front_s","back_s")]]]
    if list(io.FILES.glob("factortable_sameorder_*.csv")):
        order_counts(output,pattern,totals,summary)
        if list(io.FILES.glob("factortable_sameorder_partial_costs*.csv")):
            partial_tables(output)
    return dict(output)


def check(blocks,displays):
    ok=set()
    def norm(o):
        return [[str(x).replace(",","") for x in line]for line in o]
    for f in displays.values():
        for source,d in f.get("support",{}).items():
            assert d==blocks[source],source
            ok.add(source)
        if "checked" not in f:
            continue
        k=f["checked"]
        records=blocks[k]
        if "project" in f:
            records=[[line[j] for j in f["project"]]for line in records]
        if "where" in f:
            i,val=f["where"]
            records=[q for q in records if q[i]==val]
        assert norm(records)==norm(f["data" if "heads" in f else "values"]),k
        ok.add(k)
    assert set(blocks)==ok,set(blocks)-ok
    return len(ok)


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("run isolated Python with assertions")
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--check",type=Path)
    par.add_argument("--json",action="store_true")
    args=par.parse_args()
    output=build()
    if args.check:
        print("Checked", check(output,json.loads(args.check.read_bytes())), "source blocks")
    if args.json:
        print(json.dumps(output,sort_keys=True))
    else:
        for k,v in output.items():
            print(k,len(v),"rows")
            if k not in ("vchoices","vpattern","vexact"):
                for line in v:
                    print(*line)
