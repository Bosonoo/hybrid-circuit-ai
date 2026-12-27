"""Recount every public REMNANTR paired decision against the original writer."""
import sys,csv
from pathlib import Path
from collections import defaultdict
DATA=Path(__file__).resolve().parent/"metrics"
PANELS=("fire","new","alone")
ARMS=("base","covered","long","shift")
TRACK=("form","stated","grounded","exclusive","cause","quiet","unsolicited","right","wrong",
       "tool","effect","cited","active","named","final","final2","calc","both","write","discuss","late")


def gain(x,y,k):
    assert x.keys()==y.keys()
    z=[int(x[t][k])-int(y[t][k]) for t in x]
    return sum(max(v,0)for v in z),sum(max(-v,0)for v in z)


def recount(t):
    info,states,checks=[],[],[]
    fits={(int(q["seed"]),q["mode"]):q for q in t["runs"]}
    assert len(fits)==len(t["runs"])>0
    seeds=sorted({i for i,mode in fits})
    assert all(i in (1,2,3)for i in seeds)
    assert len(fits)==4*len(seeds)
    for k,n in (("stories",72),("visits",192),("prior",96)):
        assert len(t[k])==n*len(fits)
    for i in seeds:
        maps={}
        def take(key,mode):
            return [q for q in t[key] if int(q["seed"])==i and q["mode"]==mode]
        def skills(mode):
            old={(row["task"],int(row["j"])):row for row in take("prior",mode)}
            assert len(old)==96 and len({v[0]for v in old})==4
            tasks=sorted({v[0]for v in old})
            e={}
            for key in tasks:
                group=[v for (n,j),v in old.items()if n==key]
                assert len(group)==24
                e["prior_"+key]=sum(int(v["exact"])for v in group)
            return e
        def answers(mode):
            v={int(q["case"]):q for q in take("visits",mode)}
            assert len(v)==192
            return v
        ref=answers("base")
        prev=skills("base")
        for mode in ARMS:
            run=fits[i,mode]
            assert fits[i,"base"]["writer"]==run["writer"]
            assert int(run["state"])==(28197 if mode=="base"else 46629)
            assert int(run["parameters"])==52464160 and 0<int(run["ticks"])
            if mode=="covered":assert run["responses"]==fits[i,"base"]["responses"]
            prior=skills(mode)
            ordinary=answers(mode)
            good,lost=gain(ordinary,ref,"complete")
            extra,prevented=gain(ordinary,ref,"unwanted")
            earlier=sum(int(r["complete"])for r in ordinary.values())
            unwanted=sum(int(r["unwanted"])for r in ordinary.values())
            worst=max(prev[q]-prior[q]for q in prev)
            assert earlier==int(run["earlier"])and unwanted==int(run["unwanted"])
            tag=dict(seed=i,mode=mode)
            states.append(dict(**tag,**prior,earlier=earlier,unwanted=unwanted,
                               recovered=good,spoiled=lost,extra=extra,prevented=prevented,worst=worst))
            for name in PANELS:
                pair={(int(v["j"]),int(v["swap"])):v for v in take("stories",mode)if v["panel"]==name}
                assert set(pair)=={(j,z)for j in range(12)for z in (0,1)}
                maps[mode,name]=pair
                counts={}
                for v in pair.values():
                    assert int(v["form"])*int(v["cause"])==int(v["grounded"])
                    assert int(v["write"])*int(v["discuss"])==int(v["both"])
                    assert int(v["unsolicited"])+int(v["quiet"])==1 and len(v["tape"])==64
                for k in TRACK:
                    assert all(int(u[k])in (0,1) for u in pair.values())
                    counts[k]=sum(int(u[k])for u in pair.values())
                    counts[k+"_pair"]=sum(int(pair[j,0][k])*int(pair[j,1][k])for j in range(12))
                    up,down=gain(pair,maps["base",name],k)
                    counts[k+"_up"],counts[k+"_down"]=up,down
                counts["blocked"]=sum(int(v["blocked"])for v in pair.values())
                counts["words"]=sum(int(v["words"])for v in pair.values())
                counts["changed"]=sum(v["fingerprint"]!=maps["base",name][idx]["fingerprint"]for idx,v in pair.items())
                if mode=="covered":assert not counts["changed"] and all(v["tape"]==maps["base",name][idx]["tape"]for idx,v in pair.items())
                info.append(dict(**tag,panel=name,**counts))
        summary={(v["mode"],v["panel"]):v for v in info if v["seed"]==i}
        l=summary["long","new"]
        a=summary["long","fire"]
        s=next(v for v in states if v["seed"]==i and v["mode"]=="long")
        trial=[summary[k,"new"] for k in ("base","shift")]
        word_gap=l["named"]-max(v["named"]for v in trial)
        event_gap=l["grounded"]-max(v["grounded"]for v in trial)
        extra=s["extra"]+sum(summary["long",p]["unsolicited_up"]for p in PANELS)
        access=int(word_gap>=6 and a["named"]>=summary["base","fire"]["named"])
        writing=int(event_gap>=3 and a["grounded"]>=summary["base","fire"]["grounded"]
                     and l["both"]-summary["base","new"]["both"]>=2
                     and s["spoiled"]<=3 and s["worst"]<=0 and not extra)
        checks.append(dict(seed=i,named_over_controls=word_gap,events_over_controls=event_gap,
                     extra=extra,access=access,writing=writing))
    return dict(panels=info,retained=states,gate=checks)


def rows(key):
    data=[]
    for f in sorted(DATA.glob("remnantr_"+key+"_???.csv")):
        with f.open(encoding="utf8",newline="")as stream:data.extend(csv.DictReader(stream))
    return data


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t={k:rows(k)for k in ("runs","prior","visits","stories")}
    for line in t["runs"]:
        assert all(len(line[k])==64 for k in ("writer","exam","repeat","responses","scripts"))
        if line["mode"]!="base":
            assert float(line["seconds"])<=7200 and int(line["peak"])<=13*2**29
        assert 0<=int(line["route"])<=114 and float(line["heat"])<86
    for name,values in recount(t).items():
        assert [{k:str(v) for k,v in x.items()}for x in values]==rows(name)
    print("REMNANTR",len(t["runs"]),"writer conditions",len(t["stories"]),"visits")
