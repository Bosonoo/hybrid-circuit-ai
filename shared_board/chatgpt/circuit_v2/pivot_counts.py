"""PIVOT. Replay from public hashes, scalar receipts and regenerated paired prompts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlamp_counts import (BASE,SCALE,SETS,SIZES,GROUPS,POST,OFF,
                    rows,buckets,batches,N,B,STEPS,result)
from pivot_cases import exam,ARMS,PANEL,course,c,pin

ORDER=tuple("standard"if p=="syntax"else p for p in SETS)
EXTRA=(*PANEL[1:],"same","switch","quiet")
SHAPE=dict(zip(ORDER,zip(SIZES,GROUPS,strict=True),strict=True))
SHAPE.update({p:(48,4) for p in EXTRA})
PAIRS=dict(original=("standard","flipped"),unseen=("bridge","reserved"),
           both=PANEL,revised=("after","same","switch","quiet"))
PICKS=("after","delay","switch","same",*PANEL)
LIMITS={("standard"if p=="syntax"else p):n for p,n in BASE.items()}
LIMITS.update(original=30,unseen=30,both=24,same=36,switch=30,quiet=46,revised=24)


def strict(v):
    if v["panel"]=="quiet":return int(5*v["first"]<=SCALE)
    return result(v)


def selected(v,prompt):
    if v["panel"]not in PICKS:return -1
    _,_,text,target,other=prompt
    assert target and other and target!=other
    second=int(text.index(target)>text.index(other))
    want,avoid=(v["read1"],v["read0"])if second else (v["read0"],v["read1"])
    return int(2*want>SCALE>2*avoid)


def joined(col,tags):
    return [int(all(part))for part in zip(*(col[p]for p in tags),strict=True)]


def total(fits,steps,runs,items):
    data=exam()
    assert len(data)==3096
    receipts=buckets(fits,"seed","arm")
    run=buckets(runs,"seed","arm")
    series=buckets(steps,"seed","arm")
    traces=buckets(items,"seed","arm")
    seeds=sorted(set(v["seed"]for v in fits))
    assert seeds and len(fits)==len(runs)==4*len(seeds)
    assert set(receipts)==set(run)==set(series)==set(traces)
    assert len({v["scripts"]for v in fits})==len({v["scripts"]for v in runs})==1
    frozen=buckets((v for v in rows("items","staystitch") if v["arm"]=="full"),"seed")
    earlier=buckets((v for v in rows("revisions","staystitch")if v["arm"]=="full"),"seed")
    sources={v["seed"]:v for v in rows("fits","staystitch")if v["arm"]=="full"}
    panels=[];changes=[];gate=[];groups=[];compare=[]
    for i in seeds:
        old=frozen[i,]
        assert len(old)==len(c.deck())
        before={}
        for k in SETS:
            parts=buckets((x for x in old if x["panel"]==k),"group")
            before["standard"if k=="syntax"else k]=[int(all(result(x)for x in v)) for v in parts.values()]
        assert [v["j"]for v in earlier[i,]]==list(range(48))
        for branch,k in (("same","same"),("switch","switch"),("quiet","quiet"),("revised","complete")):
            before[branch]=[v[k]for v in earlier[i,]]
        assert before["revised"]==joined(before,PAIRS["revised"])
        scores={"full":before}
        reference,=receipts[i,"old_line"]
        for a in ARMS:
            mode=a.split("_")[0]
            s,=receipts[i,a]
            run0,=run[i,a]
            for key in ("order","first","examples","start","parameters","total","steps","batch",
                     "rate","vocabulary","model","lexicon","body","surface","origin","version","clip","ticks"):
                assert s[key]==reference[key]
            twin,=receipts[i,mode+"_line"]
            assert all(s[k]==twin[k]for k in ("tape","observed","course"))
            assert s["course"]==pin(course(i,mode))and s["order"]==pin(list(batches(i)))
            assert s["origin"]==sources[i]["final"]and s["body"]==sources[i]["last"]
            assert s["parameters"]==1122 and s["rate"]==10000 and s["start"]==2847911+71*i and s["replay"]==10
            assert s["steps"]==STEPS and s["total"]==N and s["batch"]==B
            progress=series[i,a]
            assert len(progress)==STEPS and pin(progress)==s["updates"]and progress[-1]["net"]==s["last"]
            assert all(q["j"]==t+1 and 0<=q["exact"]<=B for t,q in enumerate(progress))
            assert run0["final"]==s["final"]and run0["deck"]==pin(data)and 0<=run0["delta"]<=2000
            paths=traces[i,a]
            assert len(paths)==len(data)and run0["items"]==pin(paths)and run0["tokens"]==sum(x["length"]for x in paths)
            for j,(v,t)in enumerate(zip(paths,data,strict=True)):
                assert (v["index"],v["panel"],v["group"],v["case"])==(j,t[0],t[1],pin(t[2]))
                assert 0<=v["second"]<=v["first"]<=SCALE and 0<=v["strongest"]<=v["mass"]<=v["total"]
                assert 0<=v["read0"]<=SCALE and 0<=v["read1"]<=SCALE and v["delta"]<=200
                source=old[j]if j<len(old)else traces[i,"old_line"][j]
                assert all(v[k]==source[k]for k in ("length","case","write","hold","memory"))
            ok={}
            picked={}
            for k,(n,size)in SHAPE.items():
                sub=[v for v in paths if v["panel"]==k]
                parts=list(buckets(sub,"group").values())
                assert len(parts)==n and all(len(v)==size for v in parts)
                if k in (*PICKS,"quiet"):assert [v[0]["group"]for v in parts]==list(range(n))
                ok[k]=[int(all(strict(v)for v in block))for block in parts]
                pick=[selected(v,data[v["index"]]) for v in sub]
                if k in PICKS:
                    picked[k]=[int(all(selected(v,data[v["index"]])for v in block))for block in parts]
                panels.append(dict(seed=i,arm=a,panel=k,n=n,size=size,items=len(sub),
                     read_groups=sum(picked[k])if k in PICKS else -1,
                     read=sum(pick)if k in PICKS else -1,correct=sum(strict(v)for v in sub),
                     complete=sum(ok[k]),right=sum(v["winner"]==1 for v in sub),
                     other=sum(v["winner"]==2 for v in sub),cosine=round(sum(v["cosine"]for v in sub)/len(sub))))
            for k,combo in PAIRS.items():
                ok[k]=joined(ok,combo)
                if k!="revised":picked[k]=joined(picked,combo)
            for j in range(48):
                groups.append(dict(seed=i,arm=a,j=j,**{k:ok[k][j]for k in (*PICKS,"quiet",*PAIRS)},
                        **{"read_"+k:v[j]for k,v in picked.items()}))
            scores[a]=ok
            values={k:sum(v)for k,v in ok.items()}
            decline=max(sum(before[k])-values[k]for k in before)
            earlier_ok=all(values[k]>=LIMITS[k] for k in ORDER if k not in PICKS)
            core=all(values[k]>=LIMITS[k]for k in (*PAIRS,"after","delay","cancelled","same","switch","quiet"))
            gate.append(dict(seed=i,arm=a,**values,read_original=sum(picked["original"]),
                      read_unseen=sum(picked["unseen"]),read_both=sum(picked["both"]),
                      core=int(core),earlier=int(earlier_ok),decline=decline,
                      passed=int(core and earlier_ok and decline<=2)))
        for a,b in (*(("full",a)for a in ARMS),("old_line","cross_line"),("old_mix","cross_mix"),
                    ("old_line","old_mix"),("cross_line","cross_mix")):
            for k,x in scores[a].items():
                y=scores[b][k]
                row=dict(seed=i,control=a,arm=b,panel=k,n=len(x),old=sum(x),new=sum(y),
                  repaired=sum(u<v for u,v in zip(x,y,strict=True)),spoiled=sum(u>v for u,v in zip(x,y,strict=True)))
                changes.append(row)
                if k=="both":compare.append(dict(**row,gain=sum(y)-sum(x),passed=int(sum(y)-sum(x)>=6)))
    return dict(gate=gate,panels=panels,changes=changes,groups=groups,compare=compare)


def verify():
    result=total(*(list(rows(k,"pivot"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"pivot"))for k,v in result.items())
    for t in result["gate"]:
        print("PIVOT",*(t[k]for k in "seed arm after original unseen both read_both same switch quiet revised passed".split()))
    return result


if __name__=="__main__":verify()
