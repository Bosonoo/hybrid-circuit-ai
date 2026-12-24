"""FLYBIND. Compare states with owner permutations generated independently of the reader."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybind_cases as d

HOLDERS=("slots","tied")
KINDS=("rc","gru","ideal")
ARMS=("private","crossed","within","compact","full")
MAIN=("standard","spaced")
EVENTS=("opening","kind","people","both","extra","baglost","coatlost")


def score(t):
    # Use both halves of the same history. An oracle chooses the second task.
    tests=defaultdict(dict)
    observations=defaultdict(dict)
    groups=defaultdict(dict)
    targets={n:[tuple(d.target(p,w)for w in d.WORDS)for p in d.histories(n)]for n in d.PANELS}
    clocks={}
    for v in t["reports"]:
        key=(v["seed"],v["arm"],v["panel"],v["reader"])
        rr=observations[key]
        j=v["j"]
        assert j not in rr
        rr[j]=v
        assert 0<=v["opening"]<=12 and 0<=v["both"]<=min(v["kind"],v["people"])<=144
        assert max(v["kind"],v["people"])<=144 and v["extra"]>=0
        assert v["baglost"]+v["coatlost"]==144-v["people"]
        for z in ("judge","seen","ticks"):
            assert clocks.setdefault((v["panel"],j,z),v[z])==v[z]
        if v["reader"]=="ideal":
            assert v["opening"]==12 and v["both"]==144 and not v["extra"]
    for v in t["answers"]:
        idx=(v["seed"],v["arm"],v["panel"],v["reader"],v["holder"])
        side=v["side"]
        key=v["j"],side
        assert key not in tests[idx] and re.fullmatch("[abcdefx]{168}",v["values"])
        tests[idx][key]=v["values"]
    for run in t["runs"]:
        i,a=run["seed"],run["arm"]
        assert i in (1,2,3)and a in ARMS
        prefix=(i,a)
        for n in d.PANELS:
            total=len(targets[n])
            for k in KINDS:
                name=prefix+(n,k)
                vis=observations.pop(name)
                assert set(vis)==set(range(total))
                obs={f:sum(q[f]for q in vis.values())for f in EVENTS}
                for holder in HOLDERS:
                    result=tests.pop((*name,holder))
                    assert len(result)==2*total
                    correct=defaultdict(int)
                    for j,truth in enumerate(targets[n]):
                        final=True
                        entire=True
                        for side,want in zip(d.WORDS,truth,strict=True):
                            v=result[j,side]
                            if n=="hidden"and k!="ideal":
                                assert all(v[o:o+6]==v[o+6:o+12]for o in range(0,168,12))
                            solved=[v[z]==want[z]for z in range(168)]
                            correct[side+"_groups"]+=all(solved[-12:])
                            correct[side+"_answers"]+=sum(solved[-12:])
                            correct[side+"_always"]+=sum(all(solved[t0::12])for t0 in range(12))
                            correct[side+"_all"]+=all(solved)
                            correct[side+"_ties"]+=v[-12:].count("x")
                            final &= all(solved[-12:])
                            entire &= all(solved)
                        correct["final"]+=final
                        correct["entire"]+=entire
                    if n=="hidden"and k!="ideal":assert not correct["final"]
                    row=dict(seed=i,arm=a,panel=n,reader=k,holder=holder,n=total,**obs,**correct)
                    t["panels"].append(row)
                    key=i,k,holder
                    assert (a,n)not in groups[key]
                    groups[key][a,n]=row
    assert not tests and not observations
    for (i,k,h),records in sorted(groups.items()):
        if k=="ideal":continue
        if not all((a,n)in records for a in ARMS for n in d.PANELS):continue
        worst={a:min(records[a,n]["entire"]for n in MAIN)for a in ARMS}
        people={a:sum(4608-records[a,n]["people"]for n in MAIN)for a in ARMS}
        kinds={a:sum(4608-records[a,n]["kind"]for n in MAIN)for a in ARMS}
        noise={a:sum(records[a,n]["extra"]for n in MAIN)for a in ARMS}
        delta=lambda a:worst["private"]-worst[a]
        fam=records["private","familiar"]["entire"]
        familiar=records["full","familiar"]["entire"]
        peoplegain=people["crossed"]-people["private"]
        kindgain=kinds["crossed"]-kinds["private"]
        noisegain=noise["crossed"]-noise["private"]
        pd=int(peoplegain>=100 and kindgain>=0 and noisegain>=0)
        lead=delta("crossed")
        within=delta("within")
        passfit=int(worst["private"]>=28 and fam>=31 and fam>=familiar-1 and lead>=8
                    and delta("full")>=4 and delta("compact")>=4 and abs(within)<=4)
        assert not records["private","hidden"]["final"]
        forecast=int(worst["private"]>=28 and lead>=8 and not people["private"])
        t["decision"].append(dict(seed=i,reader=k,holder=h,**worst,familiar=fam,
           change=fam-familiar,advantage=lead,tolerance=within,saved=peoplegain,
           extra=noisegain,kinds=kindgain,pairs=pd,forecast=forecast,passed=passfit))
