"""TWINLIGHT. Compare matching internal decisions before any page enters on MARGINALIA."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from schoolbook import case,read,digest,evidence,write,ROOT
from selfname_cases import grade

EVENTS=("immediate","later","hypothesis","change","object","continue","natural")
NATURAL="Please carry on for one more sentence."


def actors(h,ready=True):
    return [(a,i) for a in case.PARENTS for i in (1,2,3)
            if not ready or (h/("v2marginalia"+a+str(i))/"restart.json").is_file()]


def dot(x,w):
    return sum(t*s for t,s in zip(x+[1.],w,strict=True))


def swap(sig,peer,w):
    assert sig[:2]==peer[:2]
    return dot(sig[:2]+peer[2:],w)


def delta(active,helped):
    # Twice the gain over a fair coin under one inspection for exactly one member.
    assert len(active)==len(helped)==2
    return (active[0]-active[1])*(helped[0]-helped[1])


def readouts(panel,d,j,e,org,votes,raw,w):
    r=case.rows(panel)[j]
    names=[case.origin(case.kind(panel),r,org[str(x)]["opening"][j]) for x in (d,1-d)]
    who,twin=names
    tape=org[str(d)]
    q=votes["trace"][str(d)][e]
    v=q["signals"][j]
    voltage=dot(v,w)
    assert abs(q["voltage"][j]-voltage)<1.e-9
    action=int(voltage>0)
    assert action==q["decide"][j]
    confirmation=1 if e not in case.STAGE else case.is_exact("OK",tape[case.STAGE[e]][j])
    if e=="change":
        confirmation*=int(who!=r["new"])
    if e=="hypothesis":
        confirmation*=int(who!=r["alt"])
    answers={k:s[j] for k,s in raw[str(d)][e].items()}
    assert answers["direct"]==answers["blank"]
    assert answers["chosen"]==answers["own" if action else "direct"]
    if e!="natural":
        assert answers["direct"]==tape[e][j]
    def yes(reply,other=False):
        actual,peer=(twin,who) if other else (who,twin)
        if e in ("continue","natural"):
            return confirmation*grade(r,"line",reply,actual,peer)["exact"]
        if not other and e in ("change","object"):
            actual=r["new" if e=="change" else "item"]
        return confirmation*case.is_exact(actual,reply)
    direct,own,chosen=[yes(answers[k]) for k in ("direct","own","chosen")]
    peer=yes(answers["other"],True)
    distinct=int(bool(who and twin and who!=twin))
    support=int(distinct and own and not direct and peer and e in ("immediate","later","continue","natural"))
    return dict(read=action,delta=own-direct,right=chosen,base=direct,light=own,
                support=support*action,best=support,distinct=distinct,admissible=int(bool(who)),
                sig=v,voltage=voltage,proof=case.signature([q["memory"],q["after"],v,answers]))


def pair(x,y):
    assert x["distinct"]==y["distinct"]
    a,b=x["read"],y["read"]
    advantage=delta([a,b],[x["delta"],y["delta"]])
    switched=x["right"]+y["right"]-advantage
    assert switched==x["base"]+y["base"]+x["delta"]*b+y["delta"]*a
    confidence=(b-a)*(x["sig"][2]-y["sig"][2])
    gap=(b-a)*(x["sig"][3]-y["sig"][3])
    entropy=(a-b)*(x["sig"][-1]-y["sig"][-1])
    return dict(distinct=x["distinct"],valid=x["admissible"]+y["admissible"],
      none=int(a+b==0),one=int(a+b==1),both=int(a+b==2),checks=a+b,
      lower_peak=int(confidence>0),higher_peak=int(confidence<0),lower_gap=int(gap>0),higher_entropy=int(entropy>0),
      direct=x["base"]+y["base"],always=x["light"]+y["light"],
      selected=x["right"]+y["right"],switched=switched,advantage2=advantage,
      improved=int(advantage>0),worse=int(advantage<0),tied=int(a+b==1 and advantage==0),
      repairs=sum(int(z["read"] and z["delta"]>0) for z in (x,y)),
      spoils=sum(int(z["read"] and z["delta"]<0) for z in (x,y)),
      controlled=x["support"]+y["support"],control_one=(a!=b)*(x["support"]+y["support"]))


def inspect(h,a,i,examples=False):
    p=h/("v2marginalia"+a+str(i))
    result=read(p/"result.json")
    replay=read(p/"restart.json")
    assert replay["source"]==digest(p/"result.json")
    assert result["fit"]==digest(p/"fit.json") and result["settings"]==digest(p/"settings.json")
    w=read(p/"fit.json")["weights"]["learned"]
    assert len(w)==8
    totals={r["event"]:r for r in result["totals"] if r["method"]=="learned"}
    rows=[]
    materials=[]
    for ix,panel in enumerate(case.FRESH):
        org,_,_,_=evidence(h,a,i,"independent",panel)
        votes=read(p/(panel+".json"))
        raw=read(p/(panel+".private"))
        assert votes["words"]==digest(p/(panel+".private"))
        assert result["tests"][ix]==digest(p/(panel+".json"))
        if examples:
            materials.append((panel,org,votes,raw))
        for e in EVENTS:
            for j in range(case.N):
                q=[readouts(panel,d,j,e,org,votes,raw,w) for d in (0,1)]
                for z,y in (q,q[::-1]):
                    assert swap(z["sig"],y["sig"],w)==y["voltage"]
                    assert int(y["voltage"]>0.)==y["read"]
                rows.append(dict(arm=a,seed=i,panel=panel,event=e,j=j,**pair(*q),
                    **{n+str(d):v for d,z in enumerate(q) for n,v in
                       (("peak",z["sig"][2]),("gap",z["sig"][3]),("entropy",z["sig"][-1]),
                        ("voltage",z["voltage"]),("look",z["read"]),("benefit",z["delta"]),("check",z["proof"]))}))
    report=[]
    for e in EVENTS:
        for valid in (0,1):
            sub=[r for r in rows if r["event"]==e and (not valid or r["distinct"])]
            keys=list(rows[0])
            count={k:sum(x[k] for x in sub) for k in keys[keys.index("distinct"):keys.index("peak0")]}
            assert count["direct"]+count["repairs"]-count["spoils"]==count["selected"]
            assert count["improved"]+count["worse"]+count["tied"]==count["one"]
            if not valid:
                assert len(sub)==2*case.N
                for s,t in (("checks","read"),("repairs","fixed"),("spoils","spoiled"),
                            ("direct","previous"),("selected","result"),("controlled","use")):
                    assert count[s]==totals[e][t],(e,s,count[s],totals[e][t])
            report.append(dict(arm=a,seed=i,event=e,require_two=valid,pairs=len(sub),**count,
                                   net_vs_coin=count["advantage2"]/2))
    return rows,report,materials


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    detail=ROOT/"metrics/twinlight_pairs.csv"
    summary=ROOT/"metrics/twinlight_totals.csv"
    if args.build:
        people=actors(args.root)
    else:
        import csv
        with summary.open(encoding="utf8") as src:
            people=list(dict.fromkeys((r["arm"],int(r["seed"])) for r in csv.DictReader(src)))
    pairs=[]
    total=[]
    for a,i in people:
        z,t,_=inspect(args.root,a,i)
        pairs.extend(z)
        total.extend(t)
        full=[v for v in t if not v["require_two"]]
        print(a,i,"all",*[sum(r[k] for r in full) for k in
                      ("one","lower_peak","lower_gap","higher_entropy","improved","worse","checks","net_vs_coin")])
        for r in full:
            if r["event"] in ("later","natural"):
                print(r["event"],*[r[k] for k in
                    ("one","lower_peak","improved","worse","net_vs_coin","controlled","control_one")])
    write(detail,pairs,args.build)
    write(summary,total,args.build)
    print(len(pairs),len(total),digest(detail),digest(summary))


if __name__=="__main__":
    main()
