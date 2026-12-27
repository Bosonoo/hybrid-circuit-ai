"""Public audit of the monitor age counts. The oldest piece of a span sets its required depth."""
from pathlib import Path
import sys,csv,math
from collections import defaultdict

def recount(records):
    fields=("worker","other","tool","bad")
    groups=defaultdict(list)
    uniques={}
    for v in records:
        kind,when,k=v["family"],v["when"],int(v["slots"])
        assert k in (32,64,128)and int(v["verified"])==(k==32)
        base=(kind,when,k)
        groups[base].append(v)
        n,a=int(v["length"]),int(v["initial"])
        assert 1<=a<=n and int(v["initial_left"])==max(0,a-max(0,n-k))
        key=(kind,when,int(v["j"]),int(v["swap"]))
        assert len(v["original"])==64
        assert uniques.setdefault(key,v["original"])==v["original"]
        for f in fields:
            oldest=int(v["age_"+f])
            newest=int(v["end_"+f])
            assert n>=oldest>=newest>=n-a+1
            assert int(v[f])==(oldest<=k)
            assert int(v["partial_"+f])==(newest<=k<oldest)
        assert int(v["both"])==int(v["worker"])*int(v["tool"])
        assert int(v["all"])==int(all(int(v[f])for f in fields))
    assert len(uniques)==24*19 and len(groups)==19*3
    rows=[]
    for (kind,when,k),q in sorted(groups.items()):
        assert len(q)==len({(int(v["j"]),int(v["swap"]))for v in q})==24
        assert {int(v["swap"])for v in q}=={0,1}
        fieldsums={f:sum(int(v[f])for v in q)for f in fields+("both","all")}
        rows.append(dict(family=kind,when=when,slots=k,n=24,min_n=min(int(v["length"])for v in q),
          max_n=max(int(v["length"])for v in q),zero=sum(int(v["initial_left"])==0 for v in q),**fieldsums))
    return rows


def get(field):
    f=Path(__file__).resolve().parent/"metrics"/f"remnant_{field}_001.csv"
    with f.open(encoding="utf8",newline="")as a:return list(csv.DictReader(a))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    data=get("places")
    assert [{k:str(v)for k,v in row.items()}for row in recount(data)]==get("coverage")
    check=get("ages")
    assert [int(q["emitted"])for q in check]==[1,32,128,256,512]
    for v in check:
        assert float(v["unchanged"])==1 and math.isclose(float(v["multiplier"]),math.exp(-int(v["emitted"])/32),rel_tol=3e-5)
    print("REMNANT",len(data)//3,"cell checks",len(check),"generation lengths")
