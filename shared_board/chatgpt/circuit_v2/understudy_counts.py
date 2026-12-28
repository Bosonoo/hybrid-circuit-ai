"""UNDERSTUDY. Recount from per-history tables without weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matinee_cases import deck,pin,seal,SOURCES,PANELS
from loom_counts import rows,buckets
from farshore_counts import change

READERS=("practice","deploy")
RANK=("n","leading","correct","raw","original","complete","lead","tied","top","stop","direct",
        "unmasked","open_ok","later","valid")
FREE=("mentions","problem","action","result","full","ended","excess","invalid","quiet","follow","eligible","exact")
FLOAT=("margin","entropy","end","likelihood","other_like","family","norm")


def total(src,runs,items):
    assert src in SOURCES and runs
    source={(r["seed"],r["arm"]):r for r in rows("runs","matinee"+src)}
    actual={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("items","matinee"+src)}
    judged={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("judgments","matinee"+src)}
    data=buckets(items,"seed","arm","reader","panel")
    sheets=[];flags=[];pairs=[];changes=[]
    assert len(items)==len(runs)*2*3*48
    assert len(runs)==len(set((v["seed"],v["arm"])for v in runs))
    for v in runs:
        i=v["seed"];a=v["arm"]
        assert v["snapshot"]==source[i,a]["exam"]and seal()==v["deck"]
        assert pin([t for t in items if t["seed"]==i and t["arm"]==a])==v["items"]
        for panel in PANELS:
            panel_rows={}
            for mode in READERS:
                group=data[i,a,mode,panel]
                q=dict(seed=i,arm=a,panel=panel,reader=mode)
                assert [r["j"]for r in group]==list(range(48))
                for j,r in enumerate(group):
                    assert r["prompt"]==pin(deck(i)[j])
                    if mode=="deploy":
                        old=actual[i,a,panel,j]
                        assert all(r[k]==w for k,w in old.items()if k!="card")
                    if panel=="cancel":continue
                    assert r["count"]==r["n"] and r["leading"]==r["prefix"]
                    assert r["complete"]==r["exact"]==int(r["prefix"]==r["n"])
                    assert r["correct"]>=r["leading"]and r["correct"]<=r["n"]
                    assert 0<r["at"]<r["n"]and r["choice"]!=r["alternative"]
                t=dict(**q,count=48,**{k:sum(u[k]for u in group)for k in FREE})
                if panel!="cancel":
                    record=[]
                    for j in range(0,48,2):
                        left,right=group[j:j+2]
                        assert left["choice"]==right["alternative"]and left["alternative"]==right["choice"]
                        assert left["at"]==right["at"]
                        z=dict(**q,j=j//2,swap=left["swap"])
                        for name in ("lead","top","direct","unmasked","open_ok","full","complete","follow"):
                            z[name]=left[name]*right[name]
                        for name in ("family","norm","margin"):
                            z[name+"_shift"]=left[name]+right[name]
                            z[name+"_direction"]=int(z[name+"_shift"]>2)
                            z[name+"_sides"]=int(min(left[name],right[name])>1)
                        record.append(z)
                        pairs.append(z)
                    t.update({k:sum(v[k]for v in group)for k in (*RANK,*FLOAT)})
                    t.update({"pair_"+key:sum(w[key]for w in record)for key in
                              ("lead","top","direct","unmasked","open_ok","full","complete",
                               "family_direction","family_sides","norm_sides","margin_direction")})
                    blind=[judged.get((i,a,panel,j))for j in range(48)]if mode=="deploy"else []
                    t["read_n"]=len([r for r in blind if r])
                    t["read_full"]=sum(r["complete"]for r in blind if r)
                    assert t["read_n"]in (0,48)
                    t["strong"]=int(t["pair_lead"]>=18 and t["pair_top"]>=12)
                    panel_rows[mode]=record
                (flags if panel=="cancel"else sheets).append(t)
            z=dict(seed=i,arm=a,panel=panel)
            u,vv=[data[i,a,m,panel]for m in READERS]
            for k in FREE:
                # Count a change in the number of invalid proposals, even when
                # one history already had several of them.
                delta=[x[k]-y[k]for x,y in zip(vv,u,strict=True)]
                z[k+"_up"]=sum(max(d,0)for d in delta)
                z[k+"_lost"]=sum(max(-d,0)for d in delta)
            if panel!="cancel":
                for k in ("top","lead","family_sides","complete"):
                    field="paired_"+k
                    z[field+"_up"],z[field+"_lost"]=change(
                        [x[k]for x in panel_rows["deploy"]],[x[k]for x in panel_rows["practice"]])
                loss=z["full_lost"]-z["full_up"]
                dx=z["paired_top_lost"]-z["paired_top_up"]
                z["substantial"]=int(dx>=6 or loss>=8)
                changes.append(z)
    return dict(summary=sheets,cancel=flags,pairs=pairs,changes=changes)


def verify(src):
    p="understudy"+src
    t=total(src,list(rows("runs",p)),list(rows("items",p)))
    for k,v in t.items():assert v==list(rows(k,p)),k
    for r in t["summary"]:
        print("UNDERSTUDY",*(r[k]for k in ("seed","arm","panel","reader","correct","n",
              "pair_lead","pair_top","pair_family_sides","full","read_full","strong")))


if __name__=="__main__":verify(sys.argv[1])
