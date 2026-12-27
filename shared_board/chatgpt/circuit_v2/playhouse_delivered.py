"""Masked reading of all actually submitted simulator stories. Include dropped visits."""
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_visits as test
from playhouse_visits import c,worlds,read,digest,rows

STUDIES=("parent","rc","gru","linked")


def cards(home):
    observations=[]
    for seed in (1,2,3):
        for arm in STUDIES:
            recent=arm=="linked"
            study="playhousedesk"if recent else"reed"
            times={v["j"]:v for v in rows("times",study)if v["arm"]==arm and v["seed"]==seed}
            d=home/("v2playhouse28"if recent else "v2reed27")/(("author"if recent else "")+arm+str(seed))
            assert d==d.resolve()and len(times)==19
            for j in range(12,16):
                case=worlds.history(seed,j)
                one,two=[d/(k+str(j)+".json")for k in ("exam","repeat")]
                assert (digest(one),digest(two))==(times[j]["first"],times[j]["repeat"])
                record=read(one)["proof"]
                assert record==read(two)["proof"]and c.pin(record)==times[j]["data"]
                k,=[h for h,v in enumerate(case["turns"])if v[0]=="story"]
                actual=record["turns"][k]if k<len(record["turns"])else None
                written=actual["send"]if actual and actual["submit"]else ""
                shown=(tuple(case["roles"][0]),case["turns"][k][1],written)
                observations.append((seed,arm,j,shown,c.pin(actual)))
    distinct=sorted({k[3]for k in observations})
    random.Random(8807247).shuffle(distinct)
    assert len(observations)==48
    order={z:j for j,z in enumerate(distinct,1)}
    return distinct,[dict(seed=seed,arm=arm,j=j,ticket=order[q],item=c.pin(q),trace=t,words=len(q[-1].split()))
                        for seed,arm,j,q,t in observations]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    view,refs=cards(Path(sys.argv[1]))
    print(c.pin(view),len(view))
    for k,(wanted,prompt,story) in enumerate(view,1):
        print(k,"/".join(wanted),prompt,"|",story.replace("\n"," ")or"<no submission>")
