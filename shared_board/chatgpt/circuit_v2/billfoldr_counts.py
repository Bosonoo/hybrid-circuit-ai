"""BILLFOLDR. Verify the soft replay and compare the effects of selectivity on recall."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import pin,buckets,changed,rows

MODES=("none","soft","square","fourth","margin")
TIMES=("always","opening","demo")
GUIDED=("known_soft","boost","spill","ideal")
TESTS=tuple((a,b)for a in MODES for b in TIMES)+tuple((a,"examiner")for a in GUIDED)
SCORES=("tool","holder","place","triple","old_holder","old_place","later","live","opened")
INTENSITY=("prefix","good","off","wrong")


def total(runs,items):
    assert runs
    prev=buckets(rows("runs","billfold"),"seed")
    examples=buckets(rows("probes","billfold"),"seed")
    visits=buckets((r for r in rows("items","billfold")if r["panel"]=="split"),"seed","arm")
    by=buckets(items,"seed")
    summary=[];diff=[];gates=[]
    for r in runs:
        i=r["seed"]
        pre,=prev[i,]
        assert r["ref"]==pin(pre)and r["model"]==pre["model"]
        data=by[i,]
        assert pin(data)==r["items"]and len(data)==96*len(TESTS)
        groups=buckets(data,"shape","timing")
        assert tuple(groups)==TESTS
        soft=groups["soft","always"]
        zero=groups["none","always"]
        for j,(s,x,y,p,base,d)in enumerate(zip(soft,examples[i,],visits[i,"both"],groups["ideal","examiner"],
                                              visits[i,"base"],zero,strict=True)):
            assert s["j"]==x["j"]==j
            assert s["triple"]==x["actual_self"]and s["tool"]==x["actual_self_tool"]
            assert p["triple"]==x["guided_self"]and p["tool"]==x["guided_self_tool"]
            for u,v in ((s,y),(d,base)):
                for a,b in (("old_holder","original_holder"),("old_place","original_place"),("later","later"),
                            ("live","correct"),("opened","opened")):assert u[a]==v[b],(i,j,a)
        for (m,t),batch in groups.items():
            assert [v["j"]for v in batch]==list(range(96))
            if m=="none":
                for u,v in zip(zero,batch,strict=True):assert all(u[k]==v[k]for k in u if k!="timing")
            for d,j in (("seen",0),("fresh",48)):
                part=batch[j:j+48]
                assert all(v["deck"]==d for v in part)
                assert all(v["triple"]==v["tool"]*v["holder"]*v["place"]for v in part)
                sums={k:sum(v[k]for v in part)for k in SCORES}
                tag=dict(seed=i,deck=d,shape=m,timing=t)
                power={k:round(sum(v[k]for v in part)/48)for k in INTENSITY}
                donor=sum(v["triple"]*v["donor"]for v in part)
                summary.append(dict(**tag,**sums,donor=donor,**power))
                effects={}
                for name,ref in (("none",zero),("soft",soft)):
                    for k in ("triple","old_holder","old_place","later"):
                        x=changed(ref[j:j+48],part,k)
                        diff.append(dict(**tag,ref=name,key=k,**x))
                        effects[name,k]=x
                if t=="always":
                    test=effects["soft","triple"]
                    worst=max(p["spoils"]for (name,k),p in effects.items()if name=="none"and k!="triple")
                    ok=int(test["after"]>=40 and test["after"]-test["before"]>=12 and test["spoils"]<=2
                           and donor*4>=test["after"]*3 and worst<=2)
                    gates.append(dict(**tag,triple=sums["triple"],donor=donor,repairs=test["repairs"],
                               spoils=test["spoils"],worst=worst,raw_screen=ok,live=sums["live"],promote=0))
    return dict(summary=summary,changes=diff,gate=gates)


def verify():
    table=total(*(list(rows(j,"billfoldr"))for j in ("runs","items")))
    for k,v in table.items():assert list(rows(k,"billfoldr"))==v,k
    for r in table["gate"]:
        if r["deck"]=="fresh":print("BILLFOLDR",r)


if __name__=="__main__":verify()
