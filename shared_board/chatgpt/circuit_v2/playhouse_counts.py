"""PLAYHOUSE. Paired training receipts, autonomous scores and clean-room totals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,TESTS,pair,delta
from playhouse_cases import ARMS,DEPTH
STUDY="playhouse"
COMPARE=(("linked","named"),)
DOSES=((786783,1171456,244797,52951),(788070,1170688,244789,53082),
       (787782,1172480,245581,53393))


def training(fits,steps):
    data=buckets(steps,"seed","arm")
    assert len(data)==len(fits)and fits
    pairs={}
    for r in fits:
        i,a=tag=r["seed"],r["arm"]
        assert a in ARMS and i in (1,2,3)
        x=data[tag]
        assert r["layer"]==DEPTH[a] and r["first"]==ARMS.index(a)
        assert r["total"]==52631190 and r["adjust"]==4653009 and r["replay"]==10
        assert [v["j"]for v in x]==list(range(1,641))
        assert all(v["ticks"]%256==0 and v["live"]<=v["ticks"]for v in x)
        assert pin(x)==r["series"]
        assert [v["j"]for v in x if v["probe"]]==[1,100,110,320,640]
        ref,=[u for u in rows("writers","bookcloth")if u["seed"]==i and u["arm"]=="rc"]
        assert ref["model"]==r["anchor"]
        assert tuple(sum(s[k]for s in x)for k in ("live","ticks","pieces","marked"))==DOSES[i-1][:4]
        pairs[tag]=r
    for (i,a),r in pairs.items():
        for b in ARMS:
            if (i,b)not in pairs:continue
            s=pairs[i,b]
            assert all(r[k]==s[k]for k in ("start","prior","fixed","placement","alpha","package","material"))
            assert [u["ticks"]for u in data[i,a]]==[u["ticks"]for u in data[i,b]]
            if a==b:
                assert (r["course"],r["tokens"])==(s["course"],s["tokens"])
                assert [u["sample"]for u in data[i,a]]==[u["sample"]for u in data[i,b]]
                assert data[i,a][0]["loss"]==data[i,b][0]["loss"]
            else:
                assert (r["course"],r["tokens"])!=(s["course"],s["tokens"])
                for key in ("live","pieces","marked"):
                    assert [u[key]for u in data[i,a]]==[u[key]for u in data[i,b]]
    return pairs


def total(fits,steps,writers,answers):
    paired=training(fits,steps)
    assert pin(deck())==PIN
    runs=buckets(writers,"seed","arm")
    tests=buckets(answers,"seed","arm")
    assert len(runs)==len(tests)==len(writers)
    tables=[]
    changes=[]
    for (i,a),single in runs.items():
        r,=single
        fit=paired[i,a]
        assert r["base"]==fit["anchor"]
        assert r["n"]==52631190 and r["deck"]==PIN and r["learned"]==fit["model"] and r["last"]==fit["final"]
        x=tests[i,a]
        assert pin(x)==r["items"]and [v["j"]for v in x]==list(range(48))
        assert all(v["mode"]=="both"for v in x)
        values={k:sum(v[k]for v in x)for k in KEYS}
        for k in ("prior","fields","story","complete"):
            values[k+"_pairs"]=sum(pair([v[k]for v in x]))
        tables.append(dict(seed=i,arm=a,**values))
    for i in range(1,4):
        for new,old in COMPARE:
            if (i,new)not in tests or (i,old)not in tests:continue
            left=tests[i,old]
            right=tests[i,new]
            assert [r["ask"]for r in left]==[r["ask"]for r in right]
            assert all(runs[i,new][0][k]==runs[i,old][0][k]for k in ("carry","read","purpose","source"))
            for key in TESTS:
                field=key.removesuffix("_pairs")
                x,y=([v[field]for v in q]for q in (left,right))
                if key.endswith("_pairs"):x,y=pair(x),pair(y)
                changes.append(delta(i,"automatic",old,new,key,x,y))
    return dict(summary=tables,changes=changes)


def verify():
    fits=list(rows("fits",STUDY))
    steps=list(rows("steps",STUDY))
    training(fits,steps)
    print("PLAYHOUSE",len(fits),"fits",len(steps),"updates")
    if (Path(__file__).with_name("metrics")/"playhouse_writers_001.csv").exists():
        result=total(fits,steps,list(rows("writers",STUDY)),list(rows("answers",STUDY)))
        for k,v in result.items():
            if v:assert list(rows(k,STUDY))==v
        print("verified",len(result["summary"]),"writers")


if __name__=="__main__":verify()
