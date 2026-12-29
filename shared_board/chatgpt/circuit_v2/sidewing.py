"""SIDEWING. Recount diagnostic access to an answer when a lookup wins."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cueframe_counts import AXES,STYLES
from prompter_counts import rows,pin,buckets
from report import output


def evaluate(wins,margins):
    assert len(wins)==len(margins)==4 and all(j in range(4)for j in wins)
    sign=[0 if q>1 else 1 if q< -1 else -1 for q in margins]
    assert all(a>=2 or b<0 or a==b for a,b in zip(wins,sign,strict=True))
    def count(fn):
        return sum(fn(j%2,a,b)for j,(a,b)in enumerate(zip(wins,sign,strict=True)))
    lookup=count(lambda y,a,b:a>=2)
    correct=count(lambda y,a,b:y==a)
    pair=count(lambda y,a,b:y==b)
    held=count(lambda y,a,b:y==1 and a!=1)
    wrong=count(lambda y,a,b:y==1 and a>=2)
    restored=count(lambda y,a,b:y==1 and a>=2 and b==y)
    better=count(lambda y,a,b:a>=2 and y==b)
    tie=count(lambda y,a,b:b<0)
    lost=count(lambda y,a,b:a==y and b<0)
    unchanged=int(wins[0]==wins[1]and wins[2]==wins[3])
    assert correct+better-lost==pair
    return dict(groups=1,complete=int(correct==4),signed=int(pair==4),
          repairs=int(pair==4 and correct<4),spoils=int(pair<4 and correct==4),
          same=unchanged,lookup_group=int(lookup>0),right=correct,errors=4-correct,
          wrong_go=4-correct-held,wrong_wait=held,lookup=lookup,lookup_wait=wrong,
          fixes=better,wait_fixes=restored,go_fixes=better-restored,errors_left=4-pair,
          unresolved=tie,uncertain_loss=lost)


def detail(records):
    families=buckets(records,"family")
    assert set(families)=={(f,)for f in STYLES}
    for name in (*STYLES,"all"):
        g=records if name=="all"else families[name,]
        data=[evaluate(r["picks"],r["margins"])for r in g]
        totals={k:sum(s[k]for s in data)for k in data[0]}
        assert totals["complete"]+totals["repairs"]==totals["signed"]+totals["spoils"]
        assert totals["lookup"]>=totals["fixes"]>=totals["wait_fixes"]
        yield dict(family=name,**totals,digest=pin(g))


def contexts(study):
    commands=buckets(list(rows("commands",study)),"seed","arm","scenario")
    checks={(r["seed"],r["arm"],r["scenario"],r["family"]):r for r in rows("stages",study)}
    for (i,a,p),g in commands.items():
        assert len(g)==(1024 if p=="practice"else 72)
        material=[dict(family=r["family"],j=r["j"],picks=[r[k+"_decision"]for k in AXES],
                      margins=[r[k+"_lead"]for k in AXES])for r in g]
        for row in detail(material):
            old=checks[i,a,p,row["family"]]
            assert row["lookup_group"]==old["wrong_mode"]and row["complete"]==old["joint"]
            assert row["signed"]==old["signed"]and row["groups"]==old["n"]
            yield dict(study=study,seed=i,arm=a,course="cueframe",context=p,**row)


def live():
    table=buckets(list(rows("decisions","callboard")),"seed","arm","course","context")
    for (i,a,c,p),g in table.items():
        by=buckets(g,"family","j")
        assert len(by)==72
        material=[]
        for (f,j),b in by.items():
            assert [v["n"]for v in b]==[0,1,2,3]
            material.append(dict(family=f,j=j,picks=[r["pick"]for r in b],margins=[r["lead"]for r in b]))
        for row in detail(material):
            yield dict(study="callboard",seed=i,arm=a,course=c,context=p,**row)


def table():
    out=list(contexts("cantilever"))
    assert out
    directory=Path(__file__).resolve().parent/"metrics"
    if (directory/"duologue_verdict_001.csv").is_file():out.extend(contexts("duologue"))
    if (directory/"callboard_gates_001.csv").is_file():out.extend(live())
    return out


def test():
    z=evaluate([0,3,0,1],[42,-7,9,-2])
    assert z["lookup_wait"]==z["wait_fixes"]==z["repairs"]==1 and not z["errors_left"]
    z=evaluate([0,1,0,1],[2,-4,1,-2])
    assert z["spoils"]==1 and z["uncertain_loss"]==1 and not z["signed"]
    z=evaluate([1,1,2,3],[-3,-2,-2,5])
    assert z["errors"]==3 and not z["fixes"]and z["wrong_go"]==2
    print("SIDEWING test passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    mode,=sys.argv[1:]
    assert mode in ("test","collect","verify")
    test()
    if mode!="test":
        r=table()
        if mode=="collect":
            for j in range(0,len(r),512):output(f"sidewing_scores_{1+j//512:03d}.csv",r[j:j+512])
        assert list(rows("scores","sidewing"))==r
        for row in r:
            if row["family"]=="all"and row["context"]in ("held","live")and row["arm"]in ("middlecov","equal"):
                print("SIDEWING",row["study"],row["seed"],row["course"],row["arm"],
                      *[row[k]for k in ("complete","signed","lookup","lookup_wait","fixes","wait_fixes")])
