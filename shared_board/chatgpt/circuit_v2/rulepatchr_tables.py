"""Displays and numerical checks for the combined exception study.

Runs from the released source tree with standard-library Python alone. Earlier
comparison cohorts are frozen. This aggregates their original decisions, it
does not train them or count them again as part of the new confirmation.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import exception_tables as first
import factortable_layout as io
import factortable_cases as old
import rulepatchr_cases as study
import rulepatchr_scores as sc


def ident(table, seed):
    return "DEF"[study.TABLES.index(table)] + str(1+study.STARTS.index(seed))


def index(r):
    return (int(r["table"]),int(r["seed"]),int(r["decay"]),r["split"])


def values(row, names):
    return [int(row[k]) for k in names.split()]


def check(actual, names, expected):
    assert values(actual,names)==list(expected), (actual,names,expected)


def percent(ppm):
    return "%.2f" % (round(Fraction(int(ppm),100))/100)


def earlier():
    """Bring the historical comparison into the common F, W, B notation."""
    perm, previous = [], []
    r=first.index("paired","table seed panel step")
    runs=first.index("runs","table seed step arm split")
    t=first.index("trans_scores","table seed arm step split")
    assert len(r)==54 and len(runs)==324
    for table, seed in product(old.TABLES,old.STARTS):
        for arm in old.ARMS:
            z=runs[table,seed,8000,arm,"physical"]
            assert io.decode(z["practice"],300)==[y for x,j,y in old.decks(table,arm)[0]]
        p=r[table,seed,"all",8000]
        check(p,"targets_decay targets_zero practice_decay practice_zero",[300]*4)
        assert int(p["forward"])<200000
        d=t[table,seed,"permute",8000,"physical"]
        assert int(d["discordant"])==int(d["matchings"])
        late=r[table,seed,"all",32000]
        perm.append([first.tag(table,seed),*[percent(p[k])for k in
                     ("clean_decay","clean_zero","random","forward")],
                     *values(d,"p_min r_max"),percent(late["dual"])])
    a=first.build()
    for x,y,z in zip(a["oparts"],a["opair"],a["oceiling"],strict=True):
        tag,end,w,f,ws,*v=x
        assert [tag,end]==y[:2]==z[:2] and w==y[2] and y[-1]==z[2]
        previous.append([tag,end,f,w,y[4],max(v[:3]),ws,v[3],y[5],y[8],z[5]])
    assert len(previous)==18 and len(perm)==9
    t=study.TABLES[0]
    special,left,right,attempt=study.assignment(t)
    grid=study.full(t)
    rows=[]
    for i in (59,179,277,33):
        r,c,f=grid[i]
        y=left[special.index(i)] if i in special else f
        rows.append([i,r,c,f,y])
    assert rows==[[59,16,3,20,3],[179,16,1,7,7],[277,12,1,3,3],[33,12,3,7,7]]
    return dict(uperm=perm,ubefore=previous,ugridold=a["ogrid"],
                uintro=a["oassignment"][:1],udemo=rows)


def key_text(decay, split):
    p,_,rev=split.partition("_")
    k={"physical":"N","random":"0",**{"cut"+str(i):str(i)for i in range(1,8)}}[p]
    return ("D" if decay else "Z")+k+("r" if rev else "f")


def summary_bins(trials):
    """Lower median, extrema and joint pass mass. Same denominator for every X,Y."""
    agg=defaultdict(Counter)
    for row in sc.read("hist"):
        key=(*index(row),row["mode"])
        x,y,w=values(row,"X Y matches")
        assert (x,y) not in agg[key] and 0<=x<=23 and 0<=y<=114 and w>0
        agg[key][x,y]=w
    assert len(agg)==648
    sizes={}
    out={}
    for (t,s,d,k,mode),a in agg.items():
        g=t,s,d,k
        total=sum(a.values())
        assert total==sizes.setdefault(t,total)
        xs,ys=zip(*a)
        assert mode in ("paired","strict")
        check(trials[g],"W B" if mode=="paired" else "Ws Bs",[min(xs),max(xs)])
        assert max(ys)<=int(trials[g]["upper_y"])
        if mode=="paired":
            m=0
            for x in sorted(a):
                m+=a[x]
                if m*2>=total:
                    break
            out[g]=(x[0],max(ys),sum(w for (u,v),w in a.items() if u>=18 and v>=103))
    assert set(out)==set(trials)
    return sizes,out


def witness_table(rows):
    # Collect exactly the printed witness rows, including eligible failures.
    geo=defaultdict(dict)
    cycles=defaultdict(list)
    for r in io.load("bicolor_witness"):
        i,b,a,n,p,other,ok=values(r,"cell rival label length fixed others ok")
        route=tuple(map(int,r["indices"].removeprefix("i").split("-")))
        assert len(route)==n and route[0]==i and int(p and other==n-1)==ok
        k=r["role"],i,b
        assert (a,route)==geo[int(r["table"])].setdefault(k,(a,route))
        cycles[index(r)].append(r)
    assert set(cycles)==set(rows)
    for g,items in cycles.items():
        t=g[0]
        assert Counter((r["role"],int(r["cell"]),int(r["rival"])) for r in items)==Counter(geo[t].keys())
        verified=[]
        for z in ("left","right"):
            passed=[r for r in items if r["role"]==z and int(r["ok"])]
            sites={int(r["cell"])for r in passed}
            verified.append(sites)
            check(rows[g],z+"_cycles "+z+"_min",
                  (len(passed),min((int(r["length"])for r in passed),default=0)))
        l,r=verified
        check(rows[g],"L R union both secondary stronger",
              [len(l), len(r), len(l|r),len(l&r),int(bool(l and r)),int(bool(l&r))])
    return geo,cycles


def amount(panel):
    allrows=list(io.load(panel+"times"))
    assert len(allrows)==36 and len({(x["table"],x["seed"],x["arm"])for x in allrows})==36
    return ["%.1f" % sum(float(r[name])for r in allrows)
            for name in ("fit_s","front_s","back_s")]


def frames():
    """Secondary crossed-start counts. Every frame has an address witness."""
    rows, records = defaultdict(list), {}
    for r in io.load("pivotframe_positions"):
        rows[index(r)].append(r)
    for z in io.load("pivotframe_groups"):
        k=index(z)
        assert k not in records
        records[k]=z
        t,s,d,m=k
        special,left,right,_=study.assignment(t)
        r=rows[k]
        assert len(r)==len(special)==23 and [int(a["cell"]) for a in r]==list(special)
        paired={i:(a,b) for i,a,b in zip(special,left,right,strict=True)}
        raw=study.full(t)
        for case in r:
            i,f,h,n,j,l,u,v,w=values(case,
                "cell fixed pair_count frame_count row_side col_side row_frame col_frame opposite")
            x,y,_=raw[i]
            assert f in (0,1) and 0<=n<=h<=484
            assert (h>0)==(j>=0)==(l>=0) and (n>0)==(u>=0)==(v>=0)==(w>=0)
            for shape in ((j,l),(u,v,w)):
                if shape[0]<0:
                    assert all(b==-1 for b in shape)
                    continue
                a,b=shape[:2]
                assert all(0<=g<300 and g not in paired for g in shape)
                assert raw[a][0]==x and raw[b][1]==y
                if len(shape)==3:
                    assert raw[w][:2]==(raw[b][0],raw[a][1])
                assert len(set(paired[i]+tuple(raw[g][2] for g in shape)))==2+len(shape)
        fixed=[a for a in r if int(a["fixed"])]
        f=len(fixed)
        h,n=list(zip(*[values(a,"pair_count frame_count") for a in fixed])) if f else ([],[])
        j=sum(v>0 for v in n)
        check(z,"F H J sides frames complete any_frame",
            (f,sum(v>0 for v in h),j,sum(h),sum(n),int(f==j>0),int(j>0)))
    assert set(rows)==set(records) and len(rows)==435
    answer=[]
    for t in study.TABLES:
        g=records[t,0,0,"geometric"]
        for s in (*study.STARTS,0):
            z=records[t,s,1,"physical"]
            row=[ident(t,s) if s else "DEF"[study.TABLES.index(t)]+" all"]
            answer.append([*row,int(g["J"]),*values(z,"C F H J frames")])
    return answer


def build():
    data=defaultdict(list,earlier())
    data['uframes']=frames()
    from rulepatchr_walk import walkthrough
    data['uwalk']=walkthrough()
    rows=list(sc.read("bounds"))
    trials={index(z):z for z in rows}
    assert len(trials)==len(rows)==324
    groups={index(z):z for z in io.load("bicolor_groups")}
    assert set(groups)==set(trials)
    counts,dist=summary_bins(trials)
    geo,cycles=witness_table(groups)
    cases=defaultdict(dict)
    for r in sc.read("cases"):
        k=index(r)
        i=int(r["cell"])
        assert i not in cases[k]
        cases[k][i]=r
    assert set(cases)==set(trials)
    by_group=defaultdict(dict)
    for r in sc.read("gates"):
        t,s=values(r,"table seed")
        assert not by_group[t,s]
        by_group[t,s]=r
    assert len(by_group)==9
    for t in study.TABLES:
        name=ident(t,study.STARTS[0])[0]
        special,left,right,attempt=study.assignment(t)
        full=study.full(t)
        g=geo[t]
        avail=[{i for role,i,b in g if role==v}for v in ("left","right")]
        data["udraw"].append([name,t,attempt,counts[t],*map(len,avail),len(avail[0]&avail[1])])
        for s in study.STARTS:
            k=t,s,1,"physical"
            label=ident(t,s)
            z=trials[k]
            gate=by_group[t,s]
            match={h:r for h,r in trials.items() if h[:2]==(t,s)}
            assert len(match)==36
            correct=int(all(int(q["common"])+int(q["X0"])==300 for q in match.values()))
            del match[k]
            f,w,b,fs,ws,bs=values(z,"F W B Fs Ws Bs")
            hi=max(int(q["B"])for q in match.values())
            hs=max(int(q["Bs"])for q in match.values())
            tops=sorted(key_text(d,x)for (_,_,d,x),r in match.items() if int(r["B"])==hi)
            oldkeys=[(1,"random"),(0,"physical"),(0,"random")]
            small=max(int(match[t,s,d,x]["B"])for d,x in oldkeys)
            check(gate,"practice primary F W B best D original best_ties",
                  [correct,int(correct and f>hi),f,w,b,hi,f-hi,small,len(tops)])
            check(gate,"Fs Ws Bs best_strict Ds Hs",[fs,ws,bs,hs,fs-hs,ws-hs])
            assert counts[t]==int(groups[k]["matchings"])
            data["ufresh"].append([label,f,w,b,hi,f-hi,small,len(tops),tops[0]])
            data["ustrict"].append([label,*values(z,"never_copy sometimes_copy always_copy ever_clean"),
                                    fs,ws,bs,hs,fs-hs,ws-hs])
            # Descriptive only, after seeing the primary and strict counts.
            # A copy opportunity somewhere and everywhere are different events.
            chosen=[q for q in cases[k].values() if int(q["always"])]
            assert len(chosen)==f and all(q["paired"]==q["support"] for q in chosen)
            none=sum(q["copied"]=="0" for q in chosen)
            available=sum(q["copied"]==q["support"] for q in chosen)
            eligible=sum(int(q["strict"]) for q in chosen)
            opportunities=sum(int(q["support"]) for q in chosen)
            assert none==fs and eligible==sum(int(q["support"])-int(q["copied"]) for q in chosen)
            data["uaudit"].append([label,f,none,f-none-available,available,f-available,
                                   eligible,opportunities])
            data["ucomparison"].append([label,*values(gate,"reverse random zero original best")])
            # Separate like-for-like summaries for the explanatory comparison.
            for h,r in sorted(match.items()):
                data["ualt_support"].append([label,key_text(h[2],h[3]),
                    *values(r,"F W B Fs Ws Bs"),*values(groups[h],"L R both")])
            data["uordinary"].append([label,*values(z,"left_x right_x X0 left_y right_y Y0"),
                                      dist[k][1],int(z["upper_y"]),dist[k][2]])
            data["ualternative"].append([label,*values(groups[k],"F left_clean right_clean L R union both left_min right_min")])
            for v,q in [(k,z),*sorted(match.items())]:
                assert set(cases[v])==set(special)
                assert sum(int(x["always"])for x in cases[v].values())==int(groups[v]["F"])==int(q["F"])
                assert sum(int(x["always_clean"])for x in cases[v].values())==int(q["Fs"])
                for i,x,y in zip(special,left,right,strict=True):
                    check(cases[v][i],"row col rule left right",[*full[i],x,y])
            data["ucuts"].append([label]+[int(trials[t,s,d,x]["B"]) for d in (1,0)
                    for x in sc.control_set()])
            # Each mark identifies a specific index, not the rank of an outcome.
            data["upattern"].append([label]+[int(cases[k][i]["always"])+
                               int(cases[k][i]["always_clean"]) for i in special])
            for u in cycles[k]:
                data["uwitness"].append([label,u["role"],*values(u,"cell label rival"),
                                          u["indices"],*values(u,"fixed others ok")])
    data["utime"]=[[label,*amount(prefix)] for label,prefix in
                   (("Permuted",""),("First","rulepatch_"),("Fresh","rulepatchr_"))]
    return dict(data)

def reconcile(data, meta):
    complete=set()
    for obj in meta.values():
        for source, wanted in obj.get("support",{}).items():
            assert first.norm(data[source])==first.norm(wanted),source
            complete.add(source)
        source=obj.get("checked")
        if source:
            subset=data[source]
            if "project" in obj:
                subset=[[r[i] for i in obj["project"]]for r in subset]
            if "where" in obj:
                col,val=obj["where"]
                subset=[r for r in subset if r[col]==val]
            actual=obj["data" if "heads" in obj else "values"]
            assert first.norm(subset)==first.norm(actual),source
            complete.add(source)
    assert complete==set(data),sorted(set(data)-complete)
    return len(complete)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--earlier",action="store_true",help="historical comparisons alone")
    p.add_argument("--json",action="store_true")
    p.add_argument("--check",type=Path,help="article's figures.json if available")
    args=p.parse_args()
    data=earlier() if args.earlier else build()
    if args.check:
        print("Matched",reconcile(data,json.loads(args.check.read_bytes())),"source blocks")
    if args.json:
        print(json.dumps(data,sort_keys=True))
    else:
        for field,rows in data.items():
            if field in ("uwitness","ucuts","upattern"):
                print(field,len(rows),"rows")
                continue
            print(field)
            for row in rows:
                print(*row)


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python and enable assertions")
    main()
