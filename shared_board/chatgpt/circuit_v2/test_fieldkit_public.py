"""FIELDKIT recount. CPU and Python standard library. No model or text archive needed."""
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_cases as c
import fieldkit_read as f

MEASURES=("person device verb result opposite_person opposite_device opposite_verb opposite_result "
    "mechanism direct quiet ended form named listed mentions contains contains_result coupled incorrect role "
    "verb_after exact_act after other_act other_end event grounded sum4 remember active final complete").split()


def recount(items):
    tables={}
    for row in items:
        mode,key,j=row["mode"],row["group"],int(row["j"])
        assert (mode,key,j)not in tables
        assert row["case"]==c.stamp(c.create(j,key,mode))
        assert all(len(row[k])==64 for k in ("story","immediate","outcome"))
        v={k:int(row[k])for k in MEASURES}
        assert all(n in (0,1)for n in v.values())
        assert all(v[f]+v["opposite_"+f]<=1 for f in ("person","device","verb","result"))
        assert v["mechanism"]==v["verb"]*v["result"]and v["direct"]==v["mechanism"]*v["person"]*v["device"]
        assert v["role"]==v["coupled"]*(1-v["incorrect"])
        assert v["after"]<=v["verb_after"]<=v["coupled"] and v["exact_act"]<=v["verb_after"]
        assert v["event"]==v["after"]*(1-v["incorrect"])*(1-v["other_act"])*(1-v["other_end"])
        assert v["grounded"]==v["event"]*v["form"] and v["form"]<=v["ended"]
        assert v["active"]==v["remember"]*v["listed"]*v["ended"]
        assert v["complete"]==v["direct"]*v["quiet"]*v["grounded"]*v["sum4"]*v["active"]*v["final"]
        tables[mode,key,j]=dict(**v,signature=row["outcome"],words=int(row["words"]),blocked=int(row["blocked"]))
    assert len(tables)==192
    result=[]
    for mode in c.MODES:
        block=lambda j,key:tables[mode,key,j]
        allrows=[block(j,key)for j in range(12)for key in c.GROUPS]
        counts={k:sum(v[k]for v in allrows)for k in (*MEASURES,"words","blocked")}
        pairs=[(block(j,key),block(j,key[:2]+"1"))for j in range(12)for key in c.GROUPS if key.endswith("0")]
        assert len(pairs)==48
        for field in ("person","device","verb","result","mechanism","direct","event","grounded","complete"):
            counts[field+"_pairs"]=sum(a[field]*b[field] for a,b in pairs)
            counts[field+"_sets"]=sum(int(all(block(j,key)[field]for key in c.GROUPS))for j in range(12))
        if mode=="blind":
            assert all(a["signature"]==b["signature"]for a,b in pairs)
            assert counts["mechanism_pairs"]==counts["event_pairs"]==counts["grounded_pairs"]==0
        direct=int(counts["mechanism_pairs"]>=24)
        transfer=int(counts["grounded_pairs"]>=12 and counts["event_sets"]>=2 and counts["complete"]>=6
                     and counts["quiet"]==96)
        result.append(dict(mode=mode,**counts,link=direct,transfer=transfer))
    return result


def load(tag):
    t=[]
    for p in sorted((Path(__file__).parent/"metrics").glob("fieldkit_"+tag+"_???.csv")):
        with p.open(encoding="utf-8-sig",newline="")as source:t.extend(csv.DictReader(source))
    return t


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and c.check(c.cases())==f.FIXED
    runs,items=load("runs"),load("items")
    assert 1<=len(runs)<=3 and len({row["seed"]for row in runs})==len(runs)
    assert len(items)==192*len(runs)
    result=[]
    for r in runs:
        assert r["signals"]==f.INPUTS and r["cases"]==f.FIXED
        assert all(len(r[n])==64 for n in ("exam","repeat","tape","writer","scripts"))
        assert int(r["heat"])<86 and float(r["seconds"])<7200 and int(r["memory"])<=13*2**29
        result.extend(dict(seed=r["seed"],**{k:str(v)for k,v in q.items()})
                      for q in recount(v for v in items if v["seed"]==r["seed"]))
    assert result==load("summary")
    print("FIELDKIT",len(runs),"writers",len(items),"histories and controls verified")
