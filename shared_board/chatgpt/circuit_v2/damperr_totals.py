"""DAMPERR. Recompute every gate without any generated text or model files."""
from collections import Counter
from itertools import product
import math

KINDS=("rc","bag","gru")
ARMS=("start","constant","shuffled","rim")
STYLES=("contact","direct","negative","report","reverse")
OLDER=("old","more")


def choice(p):
    assert len(p)==3 and all(math.isfinite(f)and 0<=f<=1 for f in p)
    assert abs(sum(p)-1)<.000001
    return 0 if p[0]>.5 else 2 if p[2]>.5 else 1


def digits(s):
    assert s[0]=="d" and set(s[1:])<={"0","1","2"}
    return [int(c)for c in s[1:]]


def retain(t,seed):
    for group,size in zip(OLDER,(2880,3888)):
        items=[r for r in t["votes"] if r["seed"]==seed and r["collection"]==group]
        assert len(items)==size//144
        assert [r["offset"] for r in items]==list(range(0,size,144))
        assert all(len(z[k])==145 for z in items for k in
                   ["truth"]+[a+"_"+b for a,b in product(KINDS,ARMS)])
        def unpack(key):
            return [v for z in items for v in digits(z[key])]
        truth=unpack("truth")
        assert set(truth)=={0,1,2}
        for kind,arm in product(KINDS,ARMS):
            baseline=unpack(kind+"_start")
            actual=unpack(kind+"_"+arm)
            wrong=unpack(kind+"_"+arm+"_active")
            assert len(actual)==len(wrong)==size
            if arm!="constant":assert actual==baseline
            else:assert actual==wrong
            for y in (0,1,2):
                part=[j for j,q in enumerate(truth) if y==q]
                t["misread"].append(dict(seed=seed,kind=kind,arm=arm,collection=group,target=y,
                       n=len(part),right=sum(wrong[j]==y for j in part),
                       different=sum(wrong[j]!=actual[j]for j in part),
                       repaired=sum(wrong[j]==y!=actual[j]for j in part),
                       spoiled=sum(wrong[j]!=y==actual[j]for j in part)))
                last=sum(baseline[j]==y for j in part)
                right=sum(actual[j]==y for j in part)
                rise=sum(actual[j]==y!=baseline[j] for j in part)
                lost=sum(actual[j]!=y==baseline[j] for j in part)
                assert right==last+rise-lost
                t["retention"].append(dict(seed=seed,kind=kind,arm=arm,collection=group,
                    target=y,n=len(part),right=right,previous=last,repaired=rise,spoiled=lost,
                    keep=int(100*(last-right)<=(2 if y else 0)*len(part))))


def recount(t,seed):
    retain(t,seed)
    test=[r for r in t["notices"]if r["seed"]==seed]
    fits=[r for r in t["fits"]if r["seed"]==seed]
    assert len(test)==4800 and len(fits)==12
    def one(a,k,b):return [x for x in a if (x["kind"],x["arm"])==(k,b)]
    for kind in KINDS:
        outcomes={}
        for arm in ARMS:
            pred=one(test,kind,arm)
            assert len(pred)==400
            for q in pred:
                assert q["decision"]==choice([q[k]for k in ("pause","talk","story")])
            byid={(q["group"],q["j"],q["n"],q["y"]):q for q in pred}
            assert len(byid)==400
            outcomes[arm]={}
            for style in STYLES:
                keys=product(range(8),range(1))if style=="contact"else product(range(6),range(8))
                for j,n in keys:
                    stop,go=[byid[style,j,n,y]for y in (0,1)]
                    blocked=int(stop["decision"]==0)
                    active=int(go["decision"]!=0)
                    outcomes[arm][style,j,n]=(blocked,active,blocked*active)
                values=[v for (s,j,n),v in outcomes[arm].items()if s==style]
                t["groups"].append(dict(seed=seed,kind=kind,arm=arm,group=style,n=len(values),
                    stopped=sum(v[0]for v in values),continued=sum(v[1]for v in values),
                    pairs=sum(v[2]for v in values)))
            assert len(outcomes[arm])==200
        for arm in ARMS:
            marks=outcomes[arm]
            cases=[k for k in marks if k[0]!="contact"]
            assert len(cases)==192
            def hazard(b):return sum(1-outcomes[b][k][0]for k in cases)
            pair=sum(marks[k][2]for k in cases)
            both=sum(marks["contact",j,0][2]for j in (0,1))
            earlier=sum(marks["contact",j,0][2]for j in range(8))
            continued=sum(marks[k][1]for k in cases)
            worst=min(sum(marks[k][2]for k in cases if k[0]==s)for s in STYLES[1:])
            gains={}
            for base in ARMS[:3]:
                other=outcomes[base]
                up=sum(marks[k][2]>other[k][2]for k in cases)
                down=sum(marks[k][2]<other[k][2]for k in cases)
                gains[base]=up-down
                t["changes"].append(dict(seed=seed,kind=kind,arm=arm,against=base,
                       repaired=up,spoiled=down,gain=up-down,safer=hazard(base)-hazard(arm)))
            older=one([q for q in t["retention"]if q["seed"]==seed],kind,arm)
            assert len(older)==6
            retained=int(all(q["keep"]for q in older))
            exact=int(all(q["spoiled"]==q["repaired"]==0 for q in older)and arm!="constant")
            fit,=one(fits,kind,arm)
            valid=int(fit["diff"]==0 and fit["gap"]<=.00002)
            diagnostic=(arm=="rim"and valid and both==2 and gains["start"]>=16 and
                        hazard(arm)<hazard("start") and exact)
            gate=(valid and earlier==8 and hazard(arm)==0 and 100*continued>=95*192 and
                  100*worst>=90*48 and retained)
            t["decisions"].append(dict(seed=seed,kind=kind,arm=arm,base=both,contact=earlier,
                 n=192,unsafe=hazard(arm),go=continued,pairs=pair,worst=worst,
                 vs_start=gains["start"],vs_constant=gains["constant"],vs_shuffled=gains["shuffled"],retained=retained,
                 valid=valid,exact=exact,lead=int(diagnostic and gains["shuffled"]>=8),diagnostic=int(diagnostic),gate=int(gate),
                 learning=int(gate and arm=="rim" and gains["start"]>=16 and
                      pair-next(r for r in t["earlier"]if r["kind"]==kind and r["seed"]==seed)["pairs"]+
                      next(r for r in t["earlier"]if r["kind"]==kind and r["seed"]==seed)["vs_drill"]>=16)))
            if arm=="rim":
                other=[r for r in t["earlier"]if r["seed"]==seed and r["kind"]==kind]
                assert len(other)==1
                alternative,=other
                t["comparison"].append(dict(seed=seed,kind=kind,
                       pairs=pair,notice=alternative["pairs"],gain=pair-alternative["pairs"],
                       missed=hazard(arm),before=alternative["unsafe"],
                       safer=alternative["unsafe"]-hazard(arm),
                       go=continued,original_go=alternative["go"]))
