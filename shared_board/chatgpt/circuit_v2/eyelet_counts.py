"""EYELET. Exact contributions of four word and contextual pathways on a fixed contrast."""
from pathlib import Path
import itertools,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stencil_meaning import deck, ARMS, pin, words, rows, verify_one

SWAPS=(("instant","immediate"),("urgent","immediate"),("early","immediate"),("brief","pause"))
TERMS=("word","shape","local","suffix")
IDS=tuple(range(16))
FIRST=2


def contrasts():
    examples=deck()
    positions={}
    for n,(term,form,j,y,line) in enumerate(examples):
        positions[term,form,j,y]=n
    out=[]
    for low,high in SWAPS:
        for form,j,y in itertools.product(("skip","over"),range(4),range(2)):
            idx=positions[low,form,j,y]
            ref=positions[high,form,j,y]
            p,q=[words(examples[t][-1])for t in (idx,ref)]
            diff=[k for k,(x,z)in enumerate(zip(p,q,strict=True))if x!=z]
            site=diff[-1]
            if low=="brief":
                assert diff==[site-1,site]and (p[site-1],q[site-1])==("a","an")
            else:assert diff==[site]
            assert (p[site].lower(),q[site].lower())==(low,"immediate")
            out.append((low,form,j,y,idx,ref,site))
    assert len(out)==64
    return out


def parts(margins):
    # Integer units of 1/24 of one millionth, no cancellation from floating roundoff.
    values=[0]*4
    for order in itertools.permutations(range(4)):
        old=0
        for k in order:
            new=old|(1<<k)
            values[k]+=margins[new]-margins[old]
            old=new
    assert sum(values)==24*(margins[15]-margins[0])
    return values


def group(i,a,label,items):
    assert len(items)==16 and [r["y"]for r in items]==[0,1]*8
    take=lambda mask,key:[r[key+str(mask)]for r in items]
    base,full=take(0,"c"),take(15,"c")
    swung={j for j in IDS if base[j]!=FIRST and full[j]==FIRST}
    indices=lambda m:{j for j,c in enumerate(take(m,"c"))if c==FIRST}
    sign=lambda k:sum(take(k,"r"))
    delta=(sign(15)-sign(0))*24
    attrib=parts([sign(j)for j in IDS])
    summary=[]
    for k,channel in enumerate(TERMS):
        alone=indices(1<<k)
        minus=indices(15^(1<<k))
        add=len(swung & alone)
        undo=len(swung-minus)
        extra=len(alone-indices(0)-swung)
        good=(len(swung)>=8 and 4*min(add,undo)>=3*len(swung) and
              not extra and delta>0 and 2*attrib[k]>delta)
        summary.append(dict(seed=i,arm=a,change=label,channel=channel,total=len(items),first=len(indices(0)),
                         last=len(indices(15)),flips=len(swung),reverse=len(indices(0)-indices(15)),
                         added=add,undone=undo,stray=extra,delta=delta,credit=attrib[k],ok=int(good)))
    by_mask=[]
    for m in IDS:
        got=take(m,"c")
        before=[p==j%2 for j,p in enumerate(base)]
        after=[p==j%2 for j,p in enumerate(got)]
        by_mask.append(dict(seed=i,arm=a,change=label,mask=m,
                   speak=got.count(0),quiet=got.count(1),first=got.count(2),last=got.count(3),
                   correct=sum(after),pairs=sum(after[j] and after[j+1]for j in range(0,16,2)),
                   repairs=sum(int(y and not x)for x,y in zip(before,after)),
                   spoiled=sum(int(x and not y)for x,y in zip(before,after)),
                   direction=sign(m),permission=sum(take(m,"d"))))
    return summary,by_mask


def total(runs,items):
    table=dict(scores=[],paths=[],decisions=[])
    base={(r["seed"],r["arm"],r["n"]):r for r in rows("cases","stencilmeaning")}
    originals={r["seed"]:r for r in rows("runs","stencilmeaning")}
    assert len(set(r["seed"]for r in runs))==len(runs)>0 and len(items)==len(runs)*64*len(ARMS)
    for run in runs:
        i=run["seed"]
        block=[r for r in items if r["seed"]==i]
        assert len(block)==64*len(ARMS)and pin(block)==run["items"]
        assert run["source"]==originals[i]["trace"] and run["test"]==pin(contrasts())
        checked={}
        for a in ARMS:
            values=[r for r in block if r["arm"]==a]
            for j,(r,entry)in enumerate(zip(values,contrasts(),strict=True)):
                assert j==r["j"] and entry==tuple(r[k]for k in ("change","form","op","y","low","high","site"))
                for m in IDS:
                    choice=r["c"+str(m)]
                    logs=[r[f"l{m}_{k}"]for k in range(4)]
                    assert logs[choice]==max(logs) and choice in range(4)
                    assert r["r"+str(m)]==logs[2]-max(logs[:2]+logs[3:])
                    assert r["d"+str(m)]==logs[0]-logs[1]
                for mask,name in ((0,"low"),(15,"high")):
                    ref=base[i,a,r[name]]
                    assert r["c"+str(mask)]==ref["choice"]
                    assert ref["quiet"]==r["y"]
            for change,_ in SWAPS:
                score,detail=group(i,a,change,[r for r in values if r["change"]==change])
                table["scores"].extend(score)
                table["paths"].extend(detail)
                if change=="instant":checked[a]={r["channel"]for r in score if r["ok"]}
        for channel in TERMS:
            table["decisions"].append(dict(seed=i,channel=channel,
                    primary=int(all(channel in checked[a]for a in ("parent","choice"))),
                    all_arms=int(all(channel in z for z in checked.values()))))
    return table


def verify():
    table=total(*[list(rows(k,"eyelet"))for k in ("runs","items")])
    for k,group in table.items():assert group==list(rows(k,"eyelet")),k
    for v in table["scores"]:
        if v["arm"] in ("parent","choice") and v["change"]=="instant":
            print("EYELET",*[v[k]for k in ("seed","arm","channel","flips","added","undone","stray","ok")])
    for v in table["decisions"]:
        if v["primary"]:print("Primary",v["seed"],v["channel"])


if __name__=="__main__":verify()
