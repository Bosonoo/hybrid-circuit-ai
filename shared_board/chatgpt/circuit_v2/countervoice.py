"""COUNTERVOICE. Secondary comparison of reply and quiet logits on exact speaker exchanges."""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from speechmark_counts import (rows,buckets,ARMS,VARY,design,cards,BLOCKS,rates,pin,CHANGES)
from voiceprint import KEYS,measure,right
from report import output


def ceiling(intervals):
    # Use a half unit above each lower bound. Strict inequalities disallow a tie.
    # This suffices because the intersection of open intervals opens at an endpoint.
    starts=Counter();ends=Counter()
    for lo,hi in intervals:
        if lo<hi:
            starts[lo]+=1
            ends[hi]+=1
    live=best=0
    for p in sorted(set(starts)|set(ends)):
        live+=starts[p]-ends[p]
        best=max(best,live)
    assert live==0
    return best


def bound(points):
    return max(x for t,x in points if t<0),min(x for t,x in points if t>0)


def inspect(g,slot):
    z=measure(g)
    both=[]
    ids={}
    for (s,x,y),v in g.items():
        a=x if slot else y
        relevant=(s==1)==bool(slot)
        both.append((right(s,x,y),v[2]))
        if x!=y:
            assert right(s,x,y)==(a if relevant else -a)
            ids[a,relevant]=v
    assert len(ids)==4
    lo,hi=bound(both)
    assert (lo,hi)==(z["greatest"],z["smallest"])
    wrong,good=bound([(a if live else -a,v[2])for (a,live),v in ids.items()])
    r,t=ids[-1,False],ids[-1,True]
    h,l=ids[1,True],ids[1,False]
    assert int(r[2]>t[2]and h[2]>l[2])==z["both"]
    assert (good>wrong)<=z["both"] and (hi>lo)<=(good>wrong)
    pair=(r[0],t[0])
    return dict(lower=lo,upper=hi,first=wrong,last=good,eight=z["exact"],ranks=z["both"],
             four=z["opposed"],alts=z["other"],right=int(pair==(0,1)),silence=int(pair==(1,1)),
             speak=int(pair==(0,0)),other=int(pair not in ((0,1),(1,1),(0,0))),no=t[2],rival_no=r[2],
             yes=h[2],rival_yes=l[2],neg_gap=r[2]-t[2],pos_gap=h[2]-l[2])


def group(sets):
    values={name:sum(x[name]for x in sets.values())for name in
               ("eight","four","ranks","alts","right","silence","speak","other")}
    assert sum(values[k]for k in ("right","silence","speak","other"))==len(sets)==160
    for a,b,k in (("lower","upper","all"),("first","last","conflict")):
        all_bounds=[(g[a],g[b])for g in sets.values()]
        cases=defaultdict(list)
        for (f,q,sep,slot),g in sets.items():cases[f,q].append((g[a],g[b]))
        assert len(cases)==40 and all(len(v)==4 for v in cases.values())
        whole=[(max(t[0]for t in v),min(t[1]for t in v))for v in cases.values()]
        for n,spans in ((k,all_bounds),(k+"_whole",whole)):
            values[n+"_individual"]=sum(y>x for x,y in spans)
            values[n+"_near"]=sum(abs(y-x)<=2 for x,y in spans)
            values[n+"_single"]=ceiling(spans)
            assert values[n+"_single"]<=values[n+"_individual"]
    return values


def paired(before,after,col):
    live=[];rival=[];excess=[]
    for k,g in before.items():
        other="rival_"+col
        x=after[k]
        live.append(x[col]-g[col])
        rival.append(x[other]-g[other])
        excess.append(live[-1]-rival[-1])
    record=dict(n=len(live))
    for v,z in (("target",live),("rival",rival),("difference",excess)):
        record.update({v+"_lower":sum(t<0 for t in z),v+"_higher":sum(t>0 for t in z),
                       v+"_twice_median":int(2*median(z))})
    return record


def total():
    by=buckets(list(rows("commands","speechmark")),"seed","arm")
    expect={(z["seed"],z["arm"],z["variant"]):z for z in rows("summary","speechmark")}
    data=defaultdict(list)
    for run in rows("runs","speechmark"):
        i=run["seed"]
        # SPEECHMARK interleaves arms at each message index.
        trial=sorted((r for a in ARMS for r in by[i,a]),key=lambda r:(r["j"],r["index"],ARMS.index(r["arm"])))
        assert pin(trial)==run["commands"]
        for a in ARMS:
            decisions=rates(by[i,a])
            tag=dict(seed=i,arm=a)
            lookup={}
            for version in VARY:
                cases=defaultdict(dict)
                for j in range(len(BLOCKS)):
                    for (pos,n),key,signs,p,b in design(j):
                        assert signs not in cases[key]
                        cases[key][signs]=decisions[j,cards(j)[version,pos,n]]
                results={}
                for key,x in cases.items():
                    f,o,sep,slot=key
                    assert set(x)==set(KEYS)
                    z=inspect(x,slot)
                    results[key]=z
                    data["intervals"].append(dict(**tag,variant=version,f=f,opening=o,sep=sep,first_pair=slot,**z))
                lookup[version]=results
                tally=group(results)
                check=expect[i,a,version]
                for key,name in (("ranks","both"),("four","opposed"),("eight","exact"),("alts","other")):
                    assert tally[key]==check[name]
                data["bounds"].append(dict(**tag,variant=version,**tally))
            for b,v in CHANGES:
                term="yes"if VARY[b][0]!=VARY[v][0]else "no"
                data["effects"].append(dict(**tag,base=b,variant=v,term=term,**paired(lookup[b],lookup[v],term)))
                unchanged="no"if term=="yes"else "yes"
                for key,x in lookup[b].items():
                    for col in (unchanged,"rival_"+unchanged):
                        assert x[col]==lookup[v][key][col]
    return data


def main():
    t=time.monotonic()
    assert sys.argv[1:]in (["collect"],["verify"])
    assert ceiling([(1,3),(2,4),(3,5),(4,5),(2,2)])==2 and ceiling([(4,1)])==0
    for k,v in total().items():
        if sys.argv[1]=="collect":
            for j in range(0,len(v),960):output(f"countervoice_{k}_{1+j//960:03d}.csv",v[j:j+960])
        assert list(rows(k,"countervoice"))==v
    for r in rows("bounds","countervoice"):
        if r["arm"]=="linked":print("COUNTERVOICE",*r.values())
    assert time.monotonic()-t<300


if __name__=="__main__":main()
