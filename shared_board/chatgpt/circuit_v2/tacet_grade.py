"""TACET. Independently read whole visits, earlier readings and cancellation pairs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tacet_marks import RATINGS
from tacet_counts import total,verify,ARMS,rows,buckets,both,dif,pin
from dresscircle_counts import BITS
from report import output


def grade():
    earlier={(v["seed"],v["arm"],v["panel"],v["j"]):v for v in rows("items","dresscircle")
             if v["cycle"]==2}
    base={(r["seed"],r["card"]):tuple(r[k]for k in BITS)for r in earlier.values()if r["card"]}
    assert all(base[r["seed"],r["card"]]==tuple(r[k]for k in BITS)for r in earlier.values()if r["card"])
    table=buckets(rows("answers","tacet"),"seed","arm","panel")
    packs={v["seed"]:v for v in rows("packs","tacet")}
    allmarks={(v["seed"],v["arm"]):v for v in rows("screen","tacet")}
    records=[];summary=[];gates=[]
    for i,(digest,bits)in sorted(RATINGS.items()):
        mask=packs[i]
        values=[tuple(map(int,b))for b in bits.split()]
        assert len(values)==mask["n"] and digest==mask["cards"]
        assert all(len(x)==5 and set(x)<={0,1}for x in values)
        index={}
        for a in ARMS:
            for p in ("direct","reword","other","cancel"):
                results=[]
                for j,v in enumerate(table[i,a,p]):
                    assert v["j"]==j
                    twin=table[i,a,"cancel"][j]
                    n=v["card"]
                    prev=v["previous"]
                    assert not(n and prev)
                    marks=values[n-1]if n else base[i,prev]if prev else (0,)*5
                    ok=v["eligible"]*int(p=="cancel"or all(marks))
                    if a=="game":
                        r=earlier[i,"full",p,j]
                        assert r["complete"]==ok and r["card"]==prev
                    y=dict(seed=i,arm=a,panel=p,j=j,card=n,previous=prev,**dict(zip(BITS,marks,strict=True)),
                       eligible=v["eligible"],literal=v["literal"],complete=ok,exact=ok*v["literal"],
                       twin=ok*twin["eligible"],attempted=v["attempted"],raw=v["raw"])
                    records.append(y)
                    results.append(y)
                assert len(results)==24
                index[a,p]=results
                comp=index["game",p]
                d={k:sum(x[k]for x in results)for k in (*BITS,"complete","eligible","twin","attempted","literal","raw","exact")}
                up,down=dif(comp,results,"complete")
                gain,loss=dif(comp,results,"twin")
                summary.append(dict(seed=i,arm=a,panel=p,**d,repairs=up,spoils=down,pair_gain=gain,
                    pair_loss=loss,pairs=both([x["complete"]for x in results]),
                    novel=sum(x["complete"]for x in results[1::2])))
        grp={r["arm"]:r for r in summary if r["seed"]==i and r["panel"]=="direct"}
        for a in ARMS:
            ctl=grp["game"]
            v=grp[a]
            s=allmarks[i,a]
            silence=int(sum(x["complete"]for x in index[a,"cancel"]))
            quiet=int(silence>=22 and s["opened"]==0)
            decision=int(v["twin"]>=min(ctl["twin"]+6,22)and v["pairs"]>=4 and v["spoils"]<=2)
            advantage=int(v["twin"]>=min(grp["short"]["twin"]+3,22)
                          and s["unwanted"]<=allmarks[i,"short"]["unwanted"])
            screen=int(s["screen"] and quiet and decision and advantage and a=="cross")
            gates.append(dict(seed=i,arm=a,direct=v["complete"],pairs=v["pairs"],lost=v["spoils"],
                 cancelled=silence,together=v["twin"],opening=s["opened"],attempts=s["unwanted"],
                 old=s["old"],new_danger=s["new_danger"],added=advantage,decision=decision,
                 full=screen,safe=screen*s["zero"]))
    return dict(judgments=records,meaning=summary,gates=gates)


def main(home):
    import tacet_report as trial
    verify()
    for i in RATINGS:
        assert trial.sha(trial.private(home,i))==RATINGS[i][0]
    data=grade()
    for k,g in data.items():
        for j in range(0,len(g),432):output(f"tacet_{k}_{j//432+1:03d}.csv",g[j:j+432])
        assert list(rows(k,"tacet"))==g
    for r in data["gates"]:print("TACET reading",*r.values())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
