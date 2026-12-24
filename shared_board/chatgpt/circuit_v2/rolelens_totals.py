"""ROLELENS. Count a recovered role, all facts and all four permutations."""
from collections import defaultdict

SITES=("first","pair","mixture","pulse")
KINDS=("job","tool","effect")
GROUPS=("common","far","return")
CONDITIONS=tuple((a,b)for a in SITES for b in ("matched","blind"))+(("direct","question"),)


def tally(t,i):
    obs={(z["form"],z["j"],z["d"]):z for z in t["drafts"]if z["seed"]==i}
    assert len(obs)==144
    allrows=[z for z in t["reads"]if z["seed"]==i]
    assert len(allrows)==len(obs)*len(CONDITIONS)
    sums={}
    for g in GROUPS:
        for place,role in CONDITIONS:
            xs=[z for z in allrows if (z["form"],z["site"],z["mode"])==(g,place,role)]
            assert len(xs)==48 and {(z["j"],z["d"])for z in xs}=={(j,d)for f,j,d in obs if f==g}
            info=dict(seed=i,form=g,site=place,mode=role)
            good=defaultdict(list)
            for k in KINDS:
                assert all(1<=z[k+"_rank"]<=131 and -1<=z[k]<131 for z in xs)
                win=margin=tie=high=0
                for z in xs:
                    target=obs[g,z["j"],z["d"]][k+"_id"]
                    hit=z[k]==target
                    good[z["j"]].append(hit)
                    win+=hit
                    margin+=float(z[k+"_gap"])>1.e-9
                    tie+=z[k]<0
                    high+=z[k+"_rank"]<=5
                    if hit:assert z[k+"_rank"]==1
                info[k]=win
                info[k+"_ahead"]=margin
                info[k+"_tie"]=tie
                info[k+"_five"]=high
            assert len(good)==12 and all(len(values)==12 for values in good.values())
            info["four"]=sum(all(ok)for ok in good.values())
            info["three"]=sum(all(z[k]==obs[g,z["j"],z["d"]][k+"_id"]for k in KINDS)for z in xs)
            sums[g,place,role]=info
            t["panels"].append(info)
        n=[z for key,z in obs.items()if key[0]==g]
        job=sum(z["story"]for z in n)
        pulse=sums[g,"pulse","matched"]["job"]
        loss=sums[g,"pair","matched"]["job"]-sums[g,"mixture","matched"]["job"]
        device=sums[g,"pair","matched"]["tool"]-sums[g,"mixture","matched"]["tool"]
        more=sums[g,"direct","question"]["job"]-pulse
        t["decision"].append(dict(seed=i,form=g,loss=loss,device=device,writing=job,pulse=pulse,
               gain=more,changed=sum(z["changed"]for z in n)if g=="return"else -1,
               different=sum(float(z["shift"])>0 for z in n)if g=="return"else -1,
               compressed=int(loss>=12),expression=int(pulse>=36 and pulse-job>=12),question=int(more>=12)))
