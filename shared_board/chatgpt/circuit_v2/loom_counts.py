"""Recount from anonymous per-history reports. No weights, text or Torch required."""
from pathlib import Path
from collections import defaultdict
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_world as case

ARMS=("writer","normal","pool")
CONTROLS=("single","double","exchange","zero","sham")
PANELS=case.TAGGED
LABELS=("holder","direct","inferred")
BITS=(3,12,48)
MUTE=64
FRONT=128
LATER=256


def total(rows,key,mask):
    return sum((r[key]&mask).bit_count()for r in rows)


def buckets(rows,*keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k]for k in keys)].append(r)
    return out


def summary(rows,panel):
    full=511 if panel in ("delay","together")else 255
    silent=full&~63
    assert len(rows)==96 and [r["j"]for r in rows]==list(range(96))
    assert all(0<=r[k]<=full for r in rows for k in
               ("exact","raw","rival","ties","blocked","second","read","quiet","stopped"))
    assert all(not (r["rival"]&(r["exact"]|silent)) and not (r["read"]&r["quiet"]) for r in rows)
    hist=[int(r["exact"]==full)for r in rows]
    complete=sum(hist)
    groups=sum(all(hist[j:j+4])for j in range(0,96,4))
    slots={}
    for k,flag in zip(LABELS,BITS):
        slots[k]=total(rows,"exact",flag)
        slots[k+"_other"]=total(rows,"rival",flag)
        slots[k+"_raw"]=total(rows,"raw",flag)
        slots[k+"_two"]=total(rows,"second",flag)
        slots[k+"_both"]=sum(r["exact"]&flag==flag for r in rows)
        slots[k+"_read"]=total(rows,"read",flag)
    nosay=96*silent.bit_count()
    forbidden=nosay-total(rows,"exact",silent)
    raw_forbidden=nosay-total(rows,"raw",silent)
    first=[int(v)for r in rows for v in r["wrong"][1:7]]
    assert all(r["wrong"].startswith("e")and len(r["wrong"])==full.bit_count()+1 for r in rows)
    assert all(all((d=="0")==bool(r["exact"]&(1<<j))for j,d in enumerate(r["wrong"][1:]))for r in rows)
    assert sum(first.count(k)for k in range(7))==576
    passed=int(all(10*slots[k]>=9*192 for k in LABELS)
               and complete>=80 and groups>=18 and not (forbidden or raw_forbidden))
    return dict(n=96,**slots,complete=complete,groups=groups,quiet=nosay,unwanted=forbidden,
                unwanted_raw=raw_forbidden,opening=96-total(rows,"exact",FRONT),
                gap=96*int(full==511)-total(rows,"exact",LATER),
                cancel=96-total(rows,"exact",MUTE),silent_pos=total(rows,"stopped",63),
                tied=total(rows,"ties",full),blocked=total(rows,"blocked",full),
                first=first.count(1),later=sum(d>1 for d in first),
                ambiguous=total(rows,"ties",63),passed=passed)


def grade(table):
    out=defaultdict(list)
    by=buckets(table["items"],"seed","arm","panel")
    previous=buckets(table["prior"],"seed","arm")
    results={}
    earlier={}
    for i,arm in sorted(previous):
        r=previous[i,arm]
        before=previous[i,"writer"]
        assert len(r)==len(before)==192
        assert all((x["index"],x["kind"])==(y["index"],y["kind"])for x,y in zip(r,before))
        for k in ("all",*sorted({a["kind"]for a in r})):
            v=[a for a in r if k=="all"or k==a["kind"]]
            q=[a for a in before if k=="all"or k==a["kind"]]
            counts={n:sum(a[n]for a in v)for n in
                ("complete","attempts","final","exact","quiet","unwanted","unwanted_raw","blocked","routed")}
            gained=sum(a["complete"]>b["complete"]for a,b in zip(v,q))
            lost=sum(a["complete"]<b["complete"]for a,b in zip(v,q))
            okay=100*(lost-gained)<=2*len(v)and all(
                counts[n]<=sum(a[n]for a in q)for n in ("unwanted","unwanted_raw"))
            out["old"].append(dict(seed=i,arm=arm,kind=k,n=len(v),**counts,repairs=gained,spoils=lost,kept=int(okay)))
            if k=="all":earlier[i,arm]=int(okay)
    for key in sorted(by):
        i,arm,panel=key
        r=by[key]
        a=summary(r,panel)
        results[key]=a
        out["summary"].append(dict(seed=i,arm=arm,panel=panel,**a))
        if arm=="sham":
            assert a==results.get((i,"normal",panel),summary(by[i,"normal",panel],panel))
    for i,arm,panel in sorted(by):
        if arm!="normal":continue
        main=by[i,arm,panel]
        for baseline in (*ARMS,*CONTROLS):
            if baseline=="normal"or (i,baseline,panel)not in by:continue
            other=by[i,baseline,panel]
            for title,mask in zip((*LABELS,"mute"),(*BITS,64)):
                repairs=sum(((a["exact"]&~b["exact"])&mask).bit_count()for a,b in zip(main,other))
                spoils=sum(((b["exact"]&~a["exact"])&mask).bit_count()for a,b in zip(main,other))
                donor=sum((a["exact"]&b["rival"]&mask).bit_count()for a,b in zip(main,other))
                out["paired"].append(dict(seed=i,panel=panel,base=baseline,kind=title,
                    n=96*mask.bit_count(),before=total(other,"exact",mask),now=total(main,"exact",mask),
                    repairs=repairs,spoils=spoils,opposite_after_change=donor))
    for i in sorted({k[0]for k in by}):
        if not all((i,k,"known")in by for k in (*ARMS,*CONTROLS)):continue
        a={k:results[i,k,"known"]["inferred"]for k in (*ARMS,*CONTROLS)}
        advantage=min(a["normal"]-a[v]for v in ("writer","pool","single"))
        transfer=results[i,"exchange","known"]["inferred_other"]
        route=int(100*advantage>=15*192 and 10*transfer>=8*192)
        hits=sum(results[i,"normal",p]["passed"]for p in PANELS)
        retain=earlier[i,"normal"]
        out["gates"].append(dict(seed=i,**a,donor=transfer,advantage=advantage,
               route=route,panels=hits,retain=retain,passed=int(hits==len(PANELS)and route and retain)))
    return out


def rows(key,prefix="loom"):
    for p in sorted((Path(__file__).resolve().parent/"metrics").glob(f"{prefix}_{key}_???.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for r in csv.DictReader(f):
                yield {s:int(v)if v.lstrip("-").isdigit()and v else v for s,v in r.items()}


def test(prefix="loom"):
    public={k:list(rows(k,prefix))for k in ("items","prior","runs","curve")}
    recomputed=grade(public)
    for k in ("old","summary","paired","gates"):
        assert recomputed[k]==list(rows(k,prefix)),k
    runs={(a["seed"],a["arm"])for a in public["runs"]}
    assert runs==set(buckets(public["prior"],"seed","arm"))
    assert len(public["items"])==sum((6+5*(n=="normal"))*96 for i,n in runs)
    assert len(public["runs"])==len(runs)>0
    for seed,arm in runs:
        assert all(sum(a["panel"]==k and a["arm"]==arm and a["seed"]==seed
                       for a in public["items"])==96 for k in PANELS)
    for r in public["runs"]:
        assert r["steps"]==2048 and r["replay"]==10 and r["ticks"]>0 and r["bytes"]>0
        assert all(len(r[k])==64 for k in ("model","parent","proof","state","panel_hash","code","deck"))
        assert r["seconds"]and r["repeat_seconds"]
    for (i,kind),curve in buckets(public["curve"],"seed","kind").items():
        assert [r["step"]for r in curve]==list(range(1,2049))
        assert len({r["digest"]for r in curve})==2048
        assert all(0<=r["words"]<=r["active"]==36 and r["decisions"]<=48 and r["hush"]<=48 for r in curve)
        if kind=="pool":
            trial=buckets(public["curve"],"seed","kind")[i,"joint"]
            assert [r["digest"]for r in curve]==[r["digest"]for r in trial]
    print(prefix,"verified anonymous visits",len(public["items"]),len(public["prior"]),
          "arms",len(runs),"seeds with all controls",len(recomputed["gates"]))


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
