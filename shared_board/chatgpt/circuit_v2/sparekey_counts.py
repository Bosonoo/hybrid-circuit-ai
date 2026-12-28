"""SPAREKEY. Anonymous case matching and retention screen."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from billfoldr_counts import pin,rows,buckets,changed,SCORES,INTENSITY

SHAPES=("soft","share","redundant","conflict","global","sham")


def total(runs,items):
    assert runs
    prev=buckets(rows("runs","billfoldr"),"seed")
    original=buckets((r for r in rows("items","billfoldr")if r["timing"]=="always"),"seed","shape")
    by=buckets(items,"seed")
    summary=[];changes=[];gates=[]
    for r in runs:
        i=r["seed"]
        earlier,=prev[i,]
        assert r["ref"]==pin(earlier)and r["model"]==earlier["model"]
        data=by[i,]
        assert pin(data)==r["items"]and len(data)==96*len(SHAPES)
        cases=buckets(data,"shape")
        assert tuple(k for k, in cases)==SHAPES
        for a,b in zip(cases["soft",],original[i,"soft"],strict=True):
            assert all(a[k]==b[k]for k in b if k!="timing")
        for x,y in zip(cases["conflict",],cases["sham",],strict=True):
            assert all(x[k]==y[k]for k in x if k!="shape")
        for d,j in (("seen",0),("fresh",48)):
            ctrl=cases["global",][j:j+48]
            for mode in SHAPES:
                tag=dict(seed=i,deck=d,shape=mode)
                arm=cases[mode,][j:j+48]
                assert [v["j"]for v in arm]==list(range(j,j+48))
                assert all(v["deck"]==d and v["article"]<=v["additional"]for v in arm)
                sums={k:sum(v[k]for v in arm)for k in (*SCORES,"additional","article")}
                donor=sum(v["triple"]*v["donor"]for v in arm)
                summary.append(dict(**tag,**sums,donor=donor,
                            **{k:round(sum(v[k]for v in arm)/48)for k in INTENSITY}))
                track={}
                for name in ("soft","none"):
                    for k in ("triple","old_holder","old_place","later"):
                        q=changed(original[i,name][j:j+48],arm,k)
                        track[name,k]=q
                        changes.append(dict(**tag,ref=name,key=k,**q))
                test=track["soft","triple"]
                worst=max(v["spoils"]for (n,k),v in track.items()if n=="none"and k!="triple")
                gain=changed(ctrl,arm,"triple")
                delta=gain["after"]-gain["before"]
                raw=int(test["after"]>=40 and test["after"]-test["before"]>=12 and test["spoils"]<=2
                        and donor*4>=test["after"]*3 and worst<=2)
                gates.append(dict(**tag,repairs=test["repairs"],spoils=test["spoils"],worst=worst,delta=delta,
                         passed=raw,selective=int(mode=="conflict"and raw and delta>=4),deploy=0))
    return dict(summary=summary,changes=changes,gate=gates)


def verify():
    table=total(*(list(rows(j,"sparekey"))for j in ("runs","items")))
    for k,v in table.items():assert list(rows(k,"sparekey"))==v,k
    for r in table["gate"]:
        if r["deck"]=="fresh"and r["shape"]=="conflict":print("SPAREKEY",r)


if __name__=="__main__":verify()
